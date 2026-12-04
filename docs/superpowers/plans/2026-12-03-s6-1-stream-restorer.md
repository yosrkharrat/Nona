# S6.1 Stream Restorer Implementation Plan (#130)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Superseded in part (2026-12-03, review of #134):** the left context is a fixed 322 characters, and a
> placeholder next to a run of more than 256 soft characters is left as written (the user's choice). The "no upper
> bound" context of Task 2 below caused quadratic time. See the spec, §5.1, "Decided 2026-12-03".

**Goal:** A pure-core `StreamRestorer` whose output, for any way an answer is cut into chunks, is exactly what the
batch `restore()` gives for the whole answer, while holding back only what could still turn out to be a placeholder.

**Architecture:** The batch restorer's per-match decision (`restore()`'s inner `replace`) moves into one
`_Decider` that both restorers use, and learns to count unknown placeholders. `StreamRestorer` keeps two strings:
a bounded **context** (original text already sent, for left-boundary checks) and the **pending** text not yet
sent. On each chunk it finds where future text could still change a decision, restores and sends everything
before that point, and keeps the rest.

**Tech Stack:** Python 3.11+, `re`, `unicodedata`, pytest, hypothesis. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-03-s6-streaming-design.md` §5.1, §5.2 (this PR also merges the spec).

## Global Constraints

- `nona.core` stays pure: no web library, no I/O, no metrics library (spec §3).
- The invariant, exactly: `feed(c1) + … + feed(cn) + flush() == restore(t, mapping)` for every text `t` and every
  split, and the unknown counts equal the batch counts for `t` (spec §5.1).
- Never write a value the batch restorer wouldn't (spec §2 anti-goal). If exactness ever looks like it needs a cap
  on buffering, stop and ask the user (spec §5.1).
- Unknown = a placeholder of a type **present in the mapping** whose number wasn't issued (spec §5.1).
- Nothing that holds text or values may show it in `repr`/`str` (spec §5.2, deep dive G).
- ruff (line length 110), `ruff format`, pyright: clean. Commits authored by the user only, no co-author trailer.
- Run Python through `uv run --frozen`; never re-resolve `uv.lock`.

## Review Focus

1. Ordinary words that start like a type (`personne`, `phone`, `Emailing`): sent as soon as a character rules the
   placeholder out, and never lost or doubled. → Task 2, `test_words_that_start_like_a_type_are_released`.
2. An Arabic answer where tatweels, marks or a ZWJ after `PERSON_1` arrive in later chunks: never restored where
   batch wouldn't. → Task 2, `test_right_boundary_waits_for_soft_characters`.
3. A long answer streamed one token at a time: linear time. → Task 3, `test_long_answer_one_char_at_a_time_is_linear`.
4. A value that itself looks like a placeholder (a user-typed `PERSON_2` stored as a literal entity): never
   rescanned after it is written. → Task 2, `test_written_values_are_not_rescanned`.
5. An unknown placeholder cut across chunks (`PERS` | `ON_9`): counted once, when it is sent. → Task 2,
   `test_unknown_counted_once_across_chunks`.

---

### Task 1: One decision for both restorers, with unknown counts

**Files:**
- Modify: `src/nona/core/pseudonymize.py:277-325` (`restore`, `_NormalizedView`)
- Test: `tests/core/test_pseudonymize.py`

**Interfaces:**
- Produces (in `nona.core.pseudonymize`):
  - `@dataclass(frozen=True, slots=True) class Restored: text: str; unknown: AbcMapping[EntityType, int]`
    (only types with a count > 0; empty when none).
  - `def restore_counted(text: str, mapping: Mapping) -> Restored`
  - `def restore(text: str, mapping: Mapping) -> str` — unchanged signature and behaviour,
    `return restore_counted(text, mapping).text`.
  - `class _Decider` (private, used by Task 2):
    - `__init__(self, mapping: Mapping) -> None` — sets `self.types: frozenset[EntityType]` (types present in the
      mapping) and `self.regex = placeholder_regex(self.types)`; keeps the per-value multi-word cache.
    - `value(self, m: re.Match[str], view: _NormalizedView) -> str | None` — the value to write, or `None` to
      leave `m.group(0)` as written. Increments `self.unknown: collections.Counter[EntityType]` when the
      placeholder's type is present but its number wasn't issued.

- [ ] **Step 1: Write the failing tests** in `tests/core/test_pseudonymize.py`

```python
def test_restore_counted_counts_unissued_numbers_of_issued_types() -> None:
    mapping = Mapping({"PERSON_1": "Sami", "PHONE_1": "22 123 456"})
    result = restore_counted("PERSON_1, PERSON_9, person 7, PHONE_2, EMAIL_3, XPERSON_4", mapping)
    assert result.text == "Sami, PERSON_9, person 7, PHONE_2, EMAIL_3, XPERSON_4"
    assert dict(result.unknown) == {EntityType.PERSON: 2, EntityType.PHONE: 1}  # EMAIL not issued: not seen


def test_restore_counted_with_nothing_unknown_is_empty() -> None:
    assert dict(restore_counted("PERSON_1", Mapping({"PERSON_1": "Sami"})).unknown) == {}
    assert dict(restore_counted("PERSON_1", Mapping({})).unknown) == {}


def test_restore_counted_does_not_count_glued_issued_placeholders() -> None:
    # issued but refused at its boundary: left as written, and not "unknown"
    assert dict(restore_counted("PERSON_1abc", Mapping({"PERSON_1": "Sami"})).unknown) == {}
```

Import `restore_counted` from `nona.core.pseudonymize` at the top of the file.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run --frozen pytest tests/core/test_pseudonymize.py -q -k counted`
Expected: FAIL (ImportError: cannot import name `restore_counted`)

- [ ] **Step 3: Implement `_Decider`, `Restored`, `restore_counted`; make `restore` delegate**

Move the body of `restore`'s inner `replace` into `_Decider.value`, unchanged except the unknown count; keep
`restore`'s docstring on `restore_counted` and give `restore` a one-line one pointing to it. `XPERSON_4` is not
a match at all (`LOOSE_LEFT`), so it isn't counted.

- [ ] **Step 4: Run the core tests**

Run: `uv run --frozen pytest tests/core -q`
Expected: PASS, including every existing restore test (behaviour of `restore` unchanged).

- [ ] **Step 5: Commit**

```bash
git add src/nona/core/pseudonymize.py tests/core/test_pseudonymize.py
git commit -m "feat(core): count unknown placeholders when restoring (#130)"
```

---

### Task 2: `StreamRestorer`

**Files:**
- Modify: `src/nona/core/pseudonymize.py` (new class after `restore`, plus `AnonymizedConversation.stream_restorer`)
- Create: `tests/core/test_stream_restore.py`

**Interfaces:**
- Consumes: `_Decider`, `_NormalizedView`, `restore_counted` (Task 1); `placeholder_regex`, `LOOSE_LEFT`,
  `PROCLITICS` from `nona.core.boundaries`; `DROPPED` from `nona.core.normalize`.
- Produces (in `nona.core.pseudonymize`):
  - `class StreamRestorer`:
    - `__init__(self, mapping: Mapping) -> None`
    - `feed(self, chunk: str) -> str` — restored text that is now final (possibly `""`).
    - `flush(self) -> str` — everything still held, restored as at the end of the text. Afterwards the restorer
      starts a new text (context and pending cleared); `unknown` keeps accumulating.
    - `unknown` (property) `-> dict[EntityType, int]` — a copy of the counts so far, types with a count > 0 only.
    - `__repr__` → `"<StreamRestorer>"` (no text, no values, no lengths).
  - `AnonymizedConversation.stream_restorer(self) -> StreamRestorer` — `StreamRestorer(self.mapping)`.
  - Module constant `_CONTEXT = 64` (characters of sent text kept for boundary checks; longer than the longest
    match, `ORGANIZATION` + separator + 6 digits = 19).

**The algorithm** (the signatures don't determine it). With no issued types, `feed` returns its chunk and holds
nothing. Otherwise, on `feed(chunk)`: `window = context + pending + chunk`, `base = len(context)`.

1. **Hold point** `hold` = the smallest of these positions ≥ `base` (or `len(window)` if none):
   - the start of `self._prefix.search(window, base)`, where `_prefix` is compiled once per restorer:
     `LOOSE_LEFT + "(?:" + "|".join(prefix(t) for t in types) + r")\Z"` with `re.IGNORECASE` (the same flag as
     `placeholder_regex`, so the same case folding), and `prefix(t)` nests each character of `t.value` (`_` →
     `[ _]`) so every prefix matches: `P(?:E(?:R(?:S(?:O(?:N(?:[ _]?\d{0,6})?)?)?)?)?)?`. This is the longest tail
     that could still grow into a match, a complete one at the very end included;
   - the start of the first `decider.regex` match from `base` whose remaining text `window[m.end():]` is all
     "soft": every character in `DROPPED` or of Unicode category `Mn`, `Mc`, `Me` or `Cf` (its right boundary,
     `RIGHT`, `composes_after` and the normalized view's cluster, can still change).
   Then, if a match starts before `hold` and ends after it, `hold` moves to that match's start.
2. **Send** `window[base:hold]` with each `decider.regex.finditer(window, base)` match that **starts before `hold`**
   replaced by `decider.value(m, view)` when not `None`, where `view = _NormalizedView(window)`. Decisions read the
   whole `window`, so the characters after `hold` count for the right boundary of a match that ends before it.
3. **Keep:** `pending = window[hold:]`; `context` = the last `_CONTEXT` characters of `window[:hold]`, extended
   leftwards while its first character is "soft" or in `PROCLITICS` (so `strict_at`'s walk back over dropped
   characters and proclitics ends on the same character it would in the whole text). No upper bound: these runs
   only cost memory, never delay output.

`flush()` is step 2 with `hold = len(window)` on `context + pending`, then clears both.

- [ ] **Step 1: Write the failing tests** in `tests/core/test_stream_restore.py`

```python
MAPPING = Mapping({"PERSON_1": "Sami", "PERSON_2": "Ahmed Ben Salem", "PHONE_1": "+216 22 123 456"})


def stream(chunks: Iterable[str], mapping: Mapping = MAPPING) -> tuple[list[str], dict[EntityType, int]]:
    r = StreamRestorer(mapping)
    out = [r.feed(c) for c in chunks]
    return [*out, r.flush()], r.unknown


def test_placeholder_cut_like_ollama_is_restored() -> None:
    out, _ = stream(["PERSON", "_", "1", " will call"])
    assert "".join(out) == "Sami will call"
    assert out[:3] == ["", "", ""]  # nothing could be sent while the placeholder was incomplete


def test_complete_placeholder_waits_for_one_more_character() -> None:
    out, _ = stream(["PERSON_1", "2 ans", "."], Mapping({"PERSON_1": "Sami", "PERSON_12": "Rim"}))
    assert out[0] == "" and "".join(out) == "Rim ans."


def test_text_that_cannot_start_a_placeholder_is_sent_at_once() -> None:
    out, _ = stream(list("hello world"))
    assert out[:-1] == list("hello world") and out[-1] == ""


def test_words_that_start_like_a_type_are_released() -> None:
    for text in ("personne", "Phones", "person 2a", "PERSONNE"):
        out, _ = stream(list(text))
        assert "".join(out) == restore(text, MAPPING)
    out, _ = stream(list("personne "))
    assert "".join(out[:-1]) == "personne " and out[-1] == ""  # all sent once the space rules it out


def test_right_boundary_waits_for_soft_characters() -> None:
    for tail in ("ـ", "َ", "́", "‍"):  # tatweel, fatha, acute, ZWJ
        for nxt in ("ة", " "):
            text = "PERSON_1" + tail + nxt
            assert "".join(stream(["PERSON_1", tail, nxt])[0]) == restore(text, MAPPING)


def test_left_boundary_sees_sent_text() -> None:
    for text in ("لPERSON_1", "ـلـPERSON_1", "abcPERSON_1", "كككPERSON_1"):
        assert "".join(stream([text[:-8], *text[-8:]])[0]) == restore(text, MAPPING)


def test_multi_word_value_checked_on_the_normalized_view() -> None:
    text = "سَـلPERSON_2 et PHONE_1٢"
    assert "".join(stream(list(text))[0]) == restore(text, MAPPING)


def test_written_values_are_not_rescanned() -> None:
    mapping = Mapping({"PERSON_1": "PERSON_2 Corp", "PERSON_2": "Rim"})
    assert "".join(stream(["PERSON_", "1 ok"], mapping)[0]) == "PERSON_2 Corp ok"


def test_unknown_counted_once_across_chunks() -> None:
    _, unknown = stream(["PERS", "ON_9", " et PERSON_9."])
    assert unknown == {EntityType.PERSON: 2}


def test_flush_restores_a_placeholder_at_the_end_and_starts_a_new_text() -> None:
    r = StreamRestorer(MAPPING)
    assert r.feed("merci PERSON_1") == "merci "
    assert r.flush() == "Sami"
    assert r.flush() == ""
    assert r.feed("PERSON_1 ") == "Sami "  # no context left from the first text


def test_empty_mapping_and_empty_chunks() -> None:
    r = StreamRestorer(Mapping({}))
    assert r.feed("PERSON_1") == "PERSON_1" and r.flush() == ""
    r = StreamRestorer(MAPPING)
    assert r.feed("") == "" and r.flush() == ""


def test_repr_shows_nothing() -> None:
    r = StreamRestorer(MAPPING)
    r.feed("Sami PERSON")
    assert repr(r) == "<StreamRestorer>" and "Sami" not in str(r)


def test_conversation_makes_a_stream_restorer() -> None:
    conversation = Nona().anonymize_messages(["Appelle Ahmed Ben Salem au +216 22 123 456"])
    r = conversation.stream_restorer()
    assert r.feed("PHONE") + r.feed("_1.") + r.flush() == restore("PHONE_1.", conversation.mapping)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run --frozen pytest tests/core/test_stream_restore.py -q`
Expected: FAIL (ImportError: cannot import name `StreamRestorer`)

- [ ] **Step 3: Implement `StreamRestorer` and `AnonymizedConversation.stream_restorer`** as described above.

- [ ] **Step 4: Run the tests**

Run: `uv run --frozen pytest tests/core/test_stream_restore.py tests/core/test_pseudonymize.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/nona/core/pseudonymize.py tests/core/test_stream_restore.py
git commit -m "feat(core): StreamRestorer, restoring placeholders cut across chunks (#130)"
```

---

### Task 3: The random-split property and the linear-time guard

**Files:**
- Modify: `tests/core/test_stream_restore.py`

**Interfaces:**
- Consumes: `StreamRestorer`, `restore_counted` (Tasks 1–2).

- [ ] **Step 1: Write the property tests**

A strategy `answers` builds a text from a list of pieces drawn from:
- issued placeholders in every spelling the batch regex accepts (`PERSON_1`, `person 2`, `Person1`, `PHONE_1`,
  `phone 1`, `IP_ADDRESS_1`, `ip address 1`), unissued ones (`PERSON_9`, `PHONE_7`, `EMAIL_3`), and
  near-misses (`PERSON_1234567`, `PERSON-1`);
- glue: ASCII letters and digits, Arabic letters, Arabic-Indic digits (`٢`), `_`, ` `, `*`, `'s`, `.`, `\n`;
- soft characters: tatweel `ـ`, Arabic marks `ً-ْ`, `́`, ZWJ `‍`, ZWNJ `‌`;
  proclitics `و ف ب ل ك`; the letters `İ ı ſ K` (case-folding edge cases);
- `st.text(max_size=5)` for anything else.

`MAPPING_ALL` holds a single-word name (`PERSON_1`), a multi-word name (`PERSON_2`), a multi-word phone
(`PHONE_1`), and `IP_ADDRESS_1`. Cuts are a sorted `st.lists(st.integers(0, len(text)))` turned into chunks.

```python
@settings(max_examples=500, deadline=None)
@given(answers_and_cuts())
def test_any_split_restores_like_the_whole_text(text_and_chunks: tuple[str, list[str]]) -> None:
    text, chunks = text_and_chunks
    expected = restore_counted(text, MAPPING_ALL)
    out, unknown = stream(chunks, MAPPING_ALL)
    assert "".join(out) == expected.text
    assert unknown == dict(expected.unknown)


@settings(max_examples=200, deadline=None)
@given(answers())
def test_one_character_per_chunk(text: str) -> None:
    out, unknown = stream(list(text), MAPPING_ALL)
    expected = restore_counted(text, MAPPING_ALL)
    assert "".join(out) == expected.text and unknown == dict(expected.unknown)


@settings(max_examples=200, deadline=None)
@given(st.text(), st.lists(st.integers(min_value=0, max_value=200)))
def test_arbitrary_text_any_split(text: str, cuts: list[int]) -> None:
    chunks = split_at(text, cuts)
    assert "".join(stream(chunks, MAPPING_ALL)[0]) == restore(text, MAPPING_ALL)
```

Add `@example`s for every case in Task 2's tests that the strategy might miss, and for a match straddling a
prefix hold (`"PERSON_1 PERS"` cut after `PERSON_1`).

- [ ] **Step 2: Write the linear-time guard**

```python
def test_long_answer_one_char_at_a_time_is_linear() -> None:
    text = "Sami et PERSON_1, person 2 a appelé PHONE_1ـ. personne " * 1_000  # ~57k chars
    started = time.perf_counter()
    out, _ = stream(list(text), MAPPING_ALL)
    assert time.perf_counter() - started < 10  # quadratic would take minutes
    assert "".join(out) == restore(text, MAPPING_ALL)
```

- [ ] **Step 3: Run them**

Run: `uv run --frozen pytest tests/core/test_stream_restore.py -q`
Expected: PASS. A failure is a real mismatch: fix the restorer (never the oracle); if the only fix is a buffering
cap, stop and ask the user (Global Constraints).

- [ ] **Step 4: Run them again three times** (hypothesis explores new examples each run)

Run: `for i in 1 2 3; do uv run --frozen pytest tests/core/test_stream_restore.py -q -p no:cacheprovider || break; done`
Expected: PASS every time.

- [ ] **Step 5: Commit**

```bash
git add tests/core/test_stream_restore.py
git commit -m "test(core): any split of an answer restores like the whole answer (#130)"
```

---

### Task 4: Public API, docs, and shipping

**Files:**
- Modify: `src/nona/core/__init__.py` (export `StreamRestorer`, `restore_counted`)
- Modify: `docs/design/02-api.md` §3 (`stream_restorer()` is implemented; `restore_counted`), 
  `docs/design/03-architecture.md` §7 line "holds back only … (≤ 16 chars)", `docs/design/04-deep-dives.md` §D
- Already committed: `docs/superpowers/specs/2026-12-03-s6-streaming-design.md`; add this plan.

- [ ] **Step 1: Export and document**

`nona.core.__all__` gains `"StreamRestorer"` and `"restore_counted"`. In 02 §3, replace "`Nona.from_config` and
the stream restorer come with S5 and S6." with a sentence saying both exist (S5, S6) and that
`restore_counted` also returns the unknown-placeholder counts. In 03 §7, the held tail is "what could still become
a placeholder, plus a finished one until the next character that isn't a dropped or combining character". In
04 D, add: a finished placeholder waits for its right boundary; unknown = issued type, unissued number, counted by
both restorers; the invariant includes the counts.

- [ ] **Step 2: Full verification**

Run: `uv run --frozen ruff check && uv run --frozen ruff format --check && uv run --frozen pyright && uv run --frozen pytest -q`
Expected: all clean, every test passes.

- [ ] **Step 3: Commit, push, open the PR**

```bash
git add src/nona/core/__init__.py docs/design docs/superpowers/plans/2026-12-03-s6-1-stream-restorer.md
git commit -m "docs: stream restorer in the API, architecture and deep dive D (#130)"
git push -u origin feat/130-stream-restorer
gh pr create --title "feat(core): stream restorer (#130)" --body "Closes #130 …"
```

PR body: what landed, the invariant, the test counts, and that the S6 design doc merges here.

- [ ] **Step 4: Review**, per the project's flow: `/code-review high` on the PR, then `/security-review`; fix
  findings in new commits and re-review the fix commits; if rounds keep finding bugs in the previous fix's own
  code, narrow the design or ask the user instead of patching again.

- [ ] **Step 5: Merge** once all required checks are green: `gh pr merge <N> --squash --delete-branch`, remove the
  worktree, tick #130 in #22.
