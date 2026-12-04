# S6.3 Restoration Failure Rate Implementation Plan (#132)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `nona bench` reports, for `nona` and `nona-ner`, the share of placeholders a model wrote in its answer
that the end user still sees after Nona restores it, through the JSON path and the streamed path, from answers
Claude agents recorded for the 277 dev conversations.

**Architecture:** A pure module `nona.bench.restoration` holds the measuring: which request gets an answer, the
fingerprint, a wider placeholder matcher than the restorer's, a seeded stream splitter, the SSE build/assembly and
the scoring. `ProxySystem` gains `exchange()`: one request through the in-process proxy whose mock upstream
answers with a given text, as JSON or as SSE, returning what the upstream received and what the client got back.
`nona.bench.answers` loads and writes `bench/data/answers/<split>.jsonl` and is the `export` / `import` CLI the
recording uses. The runner runs a restore pass for every system that can `exchange`, after the existing scoring.

**Tech Stack:** Python 3.11+, httpx 0.28 (`ASGITransport`, `MockTransport`), the proxy's own `nona.proxy.sse`
decoder, pytest, hypothesis. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-03-s6-streaming-design.md` §6 (and the §8 lines on 04 §F and the
datasheet). The proxy streaming it measures is merged (#130, #131).

**Branch:** `feat/132-restoration-rate`, in the worktree `.claude/worktrees/s6`, from `origin/main` at 9295a6d.

## Global Constraints

- Answers: one per dev conversation, to its **last request that ends with a user turn** (spec §6.1). 277 dev
  conversations; 44 end with an assistant turn and get the request before it.
- Fingerprint: sha256 hex of the `messages` array exactly as the upstream received it, serialized
  `json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))`, UTF-8.
- Answers file line, keys in this order: `id`, `fingerprint`, `system`, `answer`, `author`. File sorted by `id`.
  Recorded against `nona-ner` only (`RECORDED_SYSTEM = "nona-ner"`).
- Failure rate = placeholders still seen by the end user / placeholders the model wrote that refer to something
  issued in that request, both counted with the **wide** matcher (Task 1). Unknown placeholders and stream
  mismatches are reported apart; stream mismatches must be 0.
- `identity`, `nona-lib`, `nona-ner-lib` report the restoration as `null` / `n/a`: they aren't on the wire.
- The summary JSON stays deterministic: the splitter's seed comes from the conversation id
  (`zlib.crc32(id.encode())`), never from time or `random` global state.
- No personal value in error messages: `BenchError` and CLI errors name the conversation id, never its text.
- The recording agents see only anonymized synthetic text (the export file). Nothing in this flow calls an API.
- `test` answers wait for S7 (spec §6.4): no code path records or reads `test` answers specially; a missing
  answers file just means coverage 0.
- ruff (line length 110), `ruff format`, pyright: clean (`uv run --frozen ruff format --check . && uv run
  --frozen ruff check . && uv run --frozen pyright`). Python through `uv run --frozen`; never re-resolve
  `uv.lock`.
- Commits authored by the user only, no co-author trailer. Conventional Commits ending in `(#132)`.

## Review Focus

1. An answer with a placeholder glued to letters (`MonsieurPERSON_1`), which the restorer refuses on purpose:
   counted as written and as still seen, with reason `restorable_spelling`. → Task 1,
   `test_glued_placeholder_counts_as_restorable_spelling`.
2. Near-miss spellings the restorer doesn't accept (`Person #1`, `PERSON-1`, `ip-address 2`): counted, reason
   `other_spelling`; a number that was never issued is `unknown`, not a failure. → Task 1,
   `test_near_misses_count_as_other_spelling` and `test_unissued_number_is_unknown_not_a_failure`.
3. A conversation that ends with an assistant turn: its answer goes to the request before that turn, and export
   and the restore pass fingerprint that same request. → Task 1, `test_last_request_skips_a_final_assistant_turn`;
   Task 3, `test_export_uses_the_last_user_ended_request`.
4. A stale answer (the dataset or detection changed since recording): not used, listed as stale for the system
   that recorded it and not for another; `import` refuses it and writes nothing. → Task 2,
   `test_stale_answer_is_listed_for_its_own_system_only`; Task 3, `test_import_refuses_a_stale_fingerprint`.
5. An answer holding `\r\n`, a quote, an emoji and no placeholder: it streams through the SSE path and assembles to
   the same text as the JSON path (0 mismatches, 0/0 written). → Task 2,
   `test_awkward_answer_streams_like_json`.

---

### Task 1: Measuring helpers (`nona.bench.restoration`)

**Files:**
- Create: `src/nona/bench/restoration.py`
- Test: `tests/bench/test_restoration.py`

**Interfaces:**
- Produces (all in `nona.bench.restoration`):
  - `last_request(conversation: Conversation) -> Conversation | None`: the conversation cut after its last
    `user` turn (`dataclasses.replace(conversation, turns=turns[: k + 1])`); `None` if it has no user turn.
  - `fingerprint(messages: Sequence[Mapping[str, Any]]) -> str` (Global Constraints).
  - `issued(messages: Sequence[Mapping[str, Any]]) -> frozenset[tuple[EntityType, int]]`: every
    `TYPED_PLACEHOLDER` (`nona.core.boundaries`) match in the string `content` of each message, as
    (type, int(number)).
  - `WIDE_PLACEHOLDER: re.Pattern[str]`: named groups `type`, `sep`, `number`.
  - `Tally` (frozen dataclass, slots): `refers: int`, `restorable_spelling: int`, `other_spelling: int`,
    `unknown: int`.
  - `tally(text: str, issued: frozenset[tuple[EntityType, int]]) -> Tally`.
  - `stream_pieces(text: str, seed: int) -> tuple[str, ...]`.
  - `Reply` (frozen dataclass, slots): `text: str`, `pieces: tuple[str, ...] | None = None` (`None`: a JSON
    completion; else an SSE stream, one content delta per piece).
  - `completion_json(text: str) -> dict[str, Any]` and `completion_sse(pieces: Sequence[str]) -> bytes`: the mock
    upstream's bodies (model `"bench"`, id `"chatcmpl-bench"`, `created` 0, one choice index 0, role
    `assistant` in the first delta, `finish_reason: "stop"` in the last chunk, then `data: [DONE]`).
  - `Exchange` (frozen dataclass, slots): `messages: list[dict[str, Any]]` (the upstream's `messages`, as
    received), `received: str` (what the client got: `choices[0].message.content`, or the assembled stream).
    It lives here, not in `systems/proxy.py`, so this module never imports the proxy stack.
  - `assembled_content(body: bytes) -> str`: decodes an SSE body with `nona.proxy.sse.EventDecoder` (`feed` then
    `end`) and joins `choices[0].delta.content` over the chunks; raises `ValueError` (message without content) on
    an `error` event, a non-JSON chunk, or no `[DONE]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_last_request_skips_a_final_assistant_turn() -> None:
    c = _conversation(("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"))
    assert [t.text for t in last_request(c).turns] == ["a", "b", "c"]
    assert last_request(_conversation(("assistant", "x"))) is None

def test_fingerprint_is_canonical() -> None:
    a = [{"role": "user", "content": "é PERSON_1"}]
    b = [{"content": "é PERSON_1", "role": "user"}]
    assert fingerprint(a) == fingerprint(b) == hashlib.sha256(
        '[{"content":"é PERSON_1","role":"user"}]'.encode()).hexdigest()

def test_issued_reads_exact_placeholders_only() -> None:
    msgs = [{"role": "user", "content": "PERSON_1 et PHONE_2, pas person 3"}]
    assert issued(msgs) == {(EntityType.PERSON, 1), (EntityType.PHONE, 2)}

ISSUED = frozenset({(EntityType.PERSON, 1), (EntityType.IP_ADDRESS, 2)})

def test_exact_placeholder_counts_as_restorable_spelling() -> None:
    assert tally("Bonjour PERSON_1 !", ISSUED) == Tally(refers=1, restorable_spelling=1, other_spelling=0, unknown=0)

def test_glued_placeholder_counts_as_restorable_spelling() -> None:
    assert tally("MonsieurPERSON_1", ISSUED).restorable_spelling == 1

@pytest.mark.parametrize("text", ["Person #1", "PERSON-1", "ip-address 2"])
def test_near_misses_count_as_other_spelling(text: str) -> None:
    t = tally(text, ISSUED)
    assert (t.refers, t.other_spelling, t.unknown) == (1, 1, 0)

def test_fullwidth_digits_are_a_restorable_spelling() -> None:
    # the restorer's own `\d` accepts them, and `int("１") == 1`: it restores `PERSON_１`
    assert tally("PERSON_１", ISSUED).restorable_spelling == 1

def test_unissued_number_is_unknown_not_a_failure() -> None:
    assert tally("PERSON_9 et EMAIL_1", ISSUED) == Tally(0, 0, 0, 1)  # EMAIL isn't an issued type

def test_three_separators_is_not_a_placeholder() -> None:
    assert tally("PERSON - #1", ISSUED).refers == 0

@given(st.text(), st.integers(0, 2**32 - 1))
def test_pieces_join_back(text: str, seed: int) -> None:
    pieces = stream_pieces(text, seed)
    assert "".join(pieces) == text and all(pieces)
    assert stream_pieces(text, seed) == pieces

def test_pieces_cut_inside_each_placeholder() -> None:
    pieces = stream_pieces("Appelle PERSON_1 au PHONE_2.", seed=7)
    ends = set(itertools.accumulate(len(p) for p in pieces))
    for start in (8, 20):  # "PERSON_1" at 8, "PHONE_2" at 20
        name = 6 if start == 8 else 5
        assert {start + name, start + name + 1} <= ends  # TYPE | _ | n

def test_sse_round_trip() -> None:
    pieces = ("Bon", "jour \r\n", '"PER', "SON_1\" 🙂")
    assert assembled_content(completion_sse(pieces)) == "".join(pieces)

def test_assembled_content_refuses_error_and_missing_done() -> None:
    with pytest.raises(ValueError):
        assembled_content(b'data: {"error": {"message": "x"}}\n\n')
    with pytest.raises(ValueError):
        assembled_content(completion_sse(("a",)).replace(b"data: [DONE]\n\n", b""))
```

`_conversation(*turns)` builds a `Conversation` from the first dev conversation with these turns, like
`tests/bench/test_proxy_system.py::_conversation`.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/bench/test_restoration.py -q`
Expected: FAIL, `ModuleNotFoundError: nona.bench.restoration`.

- [ ] **Step 3: Implement the module**

`WIDE_PLACEHOLDER`: no left boundary (glued forms must count), case-insensitive, Unicode digits:

```python
_NAMES = "|".join(sorted((t.value.replace("_", "[ _-]") for t in EntityType), key=len, reverse=True))
WIDE_PLACEHOLDER = re.compile(rf"(?P<type>{_NAMES})(?P<sep>[\W_]{{0,2}}?)(?P<number>\d{{1,6}})(?!\d)", re.IGNORECASE)
```

`tally`: for each match, type = the `EntityType` whose value equals `type` upper-cased with `[ -]` turned into
`_`, number = `int(number)`. Only types present in `issued` count (like the restorer's unknown counter). In
`issued` → `refers`, and `restorable_spelling` if `placeholder_regex({type}).fullmatch(match.group(0))`
(`nona.core.boundaries`) else `other_spelling`; type issued but number not → `unknown`.

`stream_pieces`: `rng = random.Random(seed)`. Cut points: for every `WIDE_PLACEHOLDER` match, the end of `type`
and the end of `sep` (when non-empty), plus, with probability 1/2, one point strictly inside `type`; and each
position where a non-space character follows whitespace, kept with probability 1/2. Sorted, deduplicated,
inside `(0, len(text))`.

- [ ] **Step 4: Run the tests**

Run: `uv run --frozen pytest tests/bench/test_restoration.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nona/bench/restoration.py tests/bench/test_restoration.py
git commit -m "feat(bench): placeholder matcher, stream splitter and SSE helpers for the restore pass (#132)"
```

---

### Task 2: Exchange through the proxy, the restore pass, and the report

**Files:**
- Modify: `src/nona/bench/systems/proxy.py` (add `exchange`, build `payloads` on it)
- Create: `src/nona/bench/answers.py` (only `Answer`, `AnswersError`, `load_answers`, `answers_path` in this
  task; Task 3 adds the CLI)
- Modify: `src/nona/bench/restoration.py` (add `Exchanger`, `Restoration`, `restore_pass`)
- Modify: `src/nona/bench/runner.py` (`Run.restoration`, `run(..., answers=...)`, `summary`, `format_table`)
- Modify: `src/nona/cli.py` (`_bench` loads the answers, prints mismatches loudly)
- Modify: `docs/design/04-deep-dives.md` §F (the definition), `README.md` (one paragraph under the benchmark)
- Test: `tests/bench/test_proxy_system.py`, `tests/bench/test_restoration.py`, `tests/bench/test_runner.py`

**Interfaces:**
- Consumes: Task 1's `Reply`, `Exchange`, `completion_json`, `completion_sse`, `assembled_content`, `last_request`,
  `fingerprint`, `issued`, `tally`, `stream_pieces`, `Tally`.
- Produces:
  - `ProxySystem.exchange(conversation: Conversation, reply: Reply | None = None) -> Exchange`: posts the
    conversation (`"stream": True` iff `reply.pieces is not None`); the mock upstream answers `completion_json`
    of `reply.text` (or of `"ok"` when `reply` is `None`), or `completion_sse(reply.pieces)` with content type
    `text/event-stream`. Raises `BenchError` (id only) on a non-200, a non-SSE answer to a stream, an
    unassemblable stream, or not exactly one upstream request. `payloads` keeps its checks and returns the
    contents of `exchange(conversation).messages`.
  - `nona.bench.answers.Answer` (frozen dataclass, slots): `id`, `fingerprint`, `system`, `answer`, `author`
    (all `str`); `AnswersError(ValueError)`; `load_answers(path: Path) -> dict[str, Answer]` (missing file →
    `{}`; bad JSON, a missing or non-string key, or a duplicate id → `AnswersError` naming the line number);
    `answers_path(data: Path, split: str) -> Path` = `data / "answers" / f"{split}.jsonl"`.
  - `nona.bench.restoration.Exchanger` (`runtime_checkable` Protocol): `name` property and
    `exchange(conversation, reply=None) -> Exchange`.
  - `nona.bench.restoration.Restoration` (frozen dataclass, slots): `failures: Rate` (hits = still seen,
    total = written, from the JSON path), `restorable_spelling: int`, `other_spelling: int`, `unknown: int`
    (from the answers), `mismatches: tuple[str, ...]`, `used: int`, `recorded: int`, `conversations: int`,
    `stale: tuple[str, ...]`, `authors: tuple[str, ...]` (sorted, distinct, of the answers used).
  - `restore_pass(system: Exchanger, conversations: Sequence[Conversation], answers: Mapping[str, Answer]) ->
    Restoration`.
  - `run(system, split, dataset, answers: Mapping[str, Answer] | None = None) -> Run`; `Run.restoration:
    Restoration | None` (None when the system isn't an `Exchanger`).

- [ ] **Step 1: Write the failing tests**

In `tests/bench/test_proxy_system.py` (uses the module's `LOADED`, NER disabled):

```python
def test_exchange_returns_what_the_client_got_both_ways() -> None:
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Écris à sami.trabelsi@example.tn"))
    plain = system.exchange(c)
    assert plain.received == "ok" and plain.messages[0]["content"] == "Écris à EMAIL_1"
    j = system.exchange(c, Reply("C'est noté, EMAIL_1."))
    s = system.exchange(c, Reply("C'est noté, EMAIL_1.", ("C'est noté, EM", "AIL", "_1.")))
    assert j.received == s.received == "C'est noté, sami.trabelsi@example.tn."
    assert j.messages == s.messages == plain.messages

def test_exchange_refuses_a_broken_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    # completion_sse patched to drop [DONE]: BenchError naming the conversation id, not its text
```

In `tests/bench/test_restoration.py`, with a fake `Exchanger` whose `exchange` returns scripted `Exchange`s and
records the replies it got, plus one real `ProxySystem(LOADED)` test:

```python
def test_restore_pass_counts_what_the_user_still_sees() -> None:
    # real proxy; answer "Merci PERSON_1, et MonsieurPERSON_1 et Person #1." on a conversation
    # where PERSON_1 is issued: written 3, still seen 2 (glued + near miss), restorable 1, other 1, unknown 0

def test_stream_cut_inside_placeholders_matches_json() -> None:
    # real proxy, 20 dev conversations with synthetic answers echoing each issued placeholder: mismatches == ()

def test_awkward_answer_streams_like_json() -> None:
    # answer 'Ligne 1\r\nIl a dit "oui" 🙂' (no placeholder): mismatches == (), failures == Rate(0, 0)

def test_stale_answer_is_listed_for_its_own_system_only() -> None:
    # Answer(system="nona-ner") with a wrong fingerprint: through an Exchanger named "nona-ner" -> stale == (id,),
    # used == 0; named "nona" -> stale == (), used == 0; recorded == 1 both times

def test_answer_for_an_unknown_id_is_stale() -> None: ...

def test_no_answers_gives_empty_coverage() -> None:
    r = restore_pass(fake, conversations, {})
    assert (r.used, r.recorded, r.conversations, r.failures.value) == (0, 0, len(conversations), None)
```

In `tests/bench/test_runner.py`:

```python
def test_summary_restoration_is_null_off_the_wire() -> None:
    assert summary(run(IdentitySystem(), "dev", DEV))["restoration"] is None

def test_summary_restoration_shape() -> None:
    # a Run built with a Restoration: summary(r)["restoration"] == {
    #   "failure_rate": {"rate": ..., "hits": ..., "total": ...},
    #   "misses": {"restorable_spelling": ..., "other_spelling": ...},
    #   "unknown_placeholders": ..., "stream_mismatches": [...],
    #   "coverage": {"used": ..., "recorded": ..., "conversations": ..., "stale": [...]},
    #   "answers_by": [...]}

def test_table_prints_restoration_or_na() -> None:
    # format_table: "Restoration failure rate" line; "n/a" for identity; "STREAM MISMATCH" only when mismatches

def test_bench_cli_exits_1_on_a_stream_mismatch(...) -> None:
    # restore_pass patched to return mismatches=("dev-0001",): outputs still written, stderr names the id, rc 1
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/bench -q`
Expected: the new tests FAIL (`ImportError` / `AttributeError: exchange`); the existing ones still pass.

- [ ] **Step 3: Implement**

- Imports: `restoration.py` imports `Answer` under `TYPE_CHECKING` only (Task 3 makes `answers.py` import
  `restoration`), and never imports `systems/proxy.py`.
- `exchange`: set the reply on the instance before `anyio.run(self._post, body)`; `_upstream` answers from it.
- `restore_pass`, per conversation in order: skip if no answer or `last_request` is `None`;
  `j = system.exchange(req, Reply(a.answer))`; if `fingerprint(j.messages) != a.fingerprint`, add the id to
  `stale` when `a.system == system.name`, and go on; else `s = system.exchange(req, Reply(a.answer,
  stream_pieces(a.answer, zlib.crc32(id.encode()))))`; `ids = issued(j.messages)`; `written = tally(a.answer,
  ids)`, `seen = tally(j.received, ids)`; failures += `Rate(seen.refers, written.refers)`; restorable/other from
  `seen`; unknown from `written`; mismatch if `s.received != j.received`. Answers whose id isn't in
  `conversations` are stale for their own system. `recorded = len(answers)`.
- `run`: `restoration = restore_pass(system, conversations, answers or {}) if isinstance(system, Exchanger)
  else None`.
- `format_table`, after the over-masking lines: `Restoration failure rate        {failures}` (`n/a` when
  `restoration is None`, `— (no answers)` when total is 0), then `  restorable spelling / other     a / b`,
  `Unknown placeholders            n`, `Answers used                    used/recorded of conversations, by
  <authors>`, and `Stale answers: <ids>` when any. Mismatches: `STREAM MISMATCH in n conversations: <ids>`.
- `_bench`: `answers = load_answers(answers_path(args.data, args.split))` (an `AnswersError` → `error: …`,
  rc 1, same as `DatasetError`); after writing a system's outputs, if `result.restoration` has mismatches, print
  the `STREAM MISMATCH …` line to stderr and return 1 once every system ran.
- 04 §F: replace the `Restoration failure rate | Deep dive D` row with the definition (wide matcher, the
  denominator, unknown apart, stream mismatches must be 0, coverage), and a paragraph on the answers'
  provenance (Claude agents, `bench/data/answers/PROMPT.md`, recorded against `nona-ner`, `test` waits for S7).
- README, under the benchmark paragraph: `nona` and `nona-ner` also replay recorded answers through the proxy
  (JSON and streamed) and report the restoration failure rate; **it describes Claude's answers**, not every
  model's.

- [ ] **Step 4: Run the tests and the linters**

Run: `uv run --frozen pytest tests/bench -q && uv run --frozen ruff format --check . && uv run --frozen ruff
check . && uv run --frozen pyright`
Expected: PASS, no findings.

- [ ] **Step 5: Commit**

```bash
git add src/nona/bench src/nona/cli.py tests/bench docs/design/04-deep-dives.md README.md
git commit -m "feat(bench): restore pass with the restoration failure rate, JSON and streamed (#132)"
```

---

### Task 3: `python -m nona.bench.answers export | import`, the prompt, the datasheet

**Files:**
- Modify: `src/nona/bench/answers.py`
- Create: `bench/data/answers/PROMPT.md`
- Modify: `bench/data/DATASHEET.md` (a section "Answers"), `README.md` (the two commands)
- Test: `tests/bench/test_answers.py`

**Interfaces:**
- Consumes: Task 2's `Answer`, `AnswersError`, `load_answers`, `answers_path`, `Exchanger`; Task 1's
  `last_request`, `fingerprint`.
- Produces:
  - `RECORDED_SYSTEM = "nona-ner"`.
  - `to_answer(system: Exchanger, conversations: Sequence[Conversation], answers: Mapping[str, Answer]) ->
    list[dict[str, Any]]`: `{"id", "fingerprint", "messages"}` for each conversation with a last request and no
    answer whose fingerprint matches, in dataset order.
  - `merge(system: Exchanger, conversations: Sequence[Conversation], answers: Mapping[str, Answer], new:
    Sequence[Mapping[str, Any]], author: str) -> dict[str, Answer]`: all-or-nothing; `AnswersError` listing
    every bad id (unknown id, no last request, `answer` not a non-empty string, fingerprint not current, id
    twice in `new`); a good line replaces any older answer for its id, with `system=RECORDED_SYSTEM`.
  - `write_answers(path: Path, answers: Mapping[str, Answer]) -> None`: sorted by id, keys in the Global
    Constraints order, `ensure_ascii=False`, written to a temporary file in the same folder then `replace`d.
  - `main(argv: Sequence[str] | None = None) -> int` and `_recording_system() -> Exchanger` (builds
    `ProxySystem(Builds().loaded("required"), name=RECORDED_SYSTEM)`; tests monkeypatch it).
  - CLI: `export --split dev --out FILE [--data bench/data]` and `import FILE... --author TEXT [--split dev]
    [--data bench/data]`. Errors print `error: …` to stderr and return 1; success prints a count to stderr.

- [ ] **Step 1: Write the failing tests**

```python
def test_export_uses_the_last_user_ended_request() -> None:
    # conversation ending with an assistant turn: exported messages are turns 0..last user, fingerprint matches

def test_export_skips_current_answers_only() -> None:
    # one current answer, one stale: only the stale one and the unanswered ones are exported

def test_import_merges_and_sorts(tmp_path: Path) -> None:
    # merge + write_answers: file sorted by id, each line's keys == ["id","fingerprint","system","answer","author"]

def test_import_refuses_a_stale_fingerprint(tmp_path: Path, monkeypatch) -> None:
    # main(["import", f, "--author", "x", "--data", d]) == 1, file unchanged, stderr names the id, not the answer

def test_import_refuses_unknown_id_empty_answer_and_duplicates() -> None: ...

def test_cli_round_trip(tmp_path: Path, monkeypatch) -> None:
    # _recording_system patched to ProxySystem(LOADED, name="nona-ner"): export 3 conversations of a small
    # dataset copy, answer them, import, export again -> 0 lines
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/bench/test_answers.py -q`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement the functions and the CLI** (`if __name__ == "__main__": raise SystemExit(main())`).

- [ ] **Step 4: Write `bench/data/answers/PROMPT.md` and the DATASHEET section**

PROMPT.md is what each recording agent gets, verbatim, and says: you are a helpful assistant; for each line of
the input file, answer the conversation's last user message as a helpful assistant would, in the conversation's
language (or mix), in 1 to 4 sentences; refer to people and things the way the conversation does; treat every
token as ordinary text; write one JSON line `{"id", "fingerprint", "answer"}` per input line, copying `id` and
`fingerprint`. It does **not** mention placeholders, anonymization or the benchmark.
DATASHEET "Answers": what the file holds, that Claude agents (Claude Code subagents on the user's subscription)
wrote them with PROMPT.md, against `nona-ner`, the date and model (filled in after recording, Task 4), that
they describe Claude's answers only, and that `test` answers wait for S7.
README: the `export` / `import` commands under the benchmark commands.

- [ ] **Step 5: Run the tests and the linters** (as Task 2, Step 4). Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/nona/bench/answers.py tests/bench/test_answers.py bench/data/answers/PROMPT.md bench/data/DATASHEET.md README.md
git commit -m "feat(bench): export and import the recorded answers (#132)"
```

---

### Task 4: Record the dev answers and report (the controller does this, not an implementer)

**Files:**
- Create: `bench/data/answers/dev.jsonl`
- Modify: `bench/data/DATASHEET.md` (date, model, count), `docs/design/06-build-plan.md` (S6 row)

- [ ] **Step 1: Export.** Check `df -h /` first. Run `uv run --frozen python -m nona.bench.answers export --split
  dev --out <scratchpad>/to-answer.jsonl`. Expected: 277 lines. Spot-check 3 lines: anonymized text only.
- [ ] **Step 2: Split** into 5 slices of about 56 lines in the scratchpad.
- [ ] **Step 3: Dispatch 5 agents in one message** (Agent tool, general-purpose, default model). Each prompt:
  the contents of PROMPT.md, the slice's absolute path, the output path, and "write the file with a short Python
  script so the JSON is escaped correctly; run no server, call no API". Nothing else: no word on placeholders or
  the benchmark.
- [ ] **Step 4: Import.** `uv run --frozen python -m nona.bench.answers import <5 files> --author "Claude Code
  subagent (claude-opus-5-5), <date>"`. Expected: 277 imported. Fix any refused line by re-asking that agent.
- [ ] **Step 5: Measure.** `uv run --frozen nona bench --systems nona,nona-ner --split dev`. Expected: stream
  mismatches 0 for both; `nona-ner` coverage 277/277/277. Any mismatch is a bug: stop and debug
  (superpowers:systematic-debugging) before going on.
- [ ] **Step 6: Docs.** DATASHEET date/model/count; 06 S6 row: #132 done, the dev rate for `nona-ner` with its
  coverage, "left: the Ollama e2e test". No headline number in the README (04 §F reporting rules).
- [ ] **Step 7: Commit**

```bash
git add bench/data/answers/dev.jsonl bench/data/DATASHEET.md docs/design/06-build-plan.md
git commit -m "feat(bench): Claude-written answers for the dev split, and the first restoration failure rate (#132)"
```

- [ ] **Step 8:** Add the `test` answers line to #23's checklist (spec §6.4).
