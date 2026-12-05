# S7 Utility Loss on Task 1 (Extraction) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how much worse the model's extraction of an appointment {who, when, phone} gets when the request goes through `nona-ner`, `presidio-fr` or `llmguard` instead of raw, with 95% bootstrap confidence intervals.

**Architecture:** A new package `nona.bench.extraction`: a templated extraction set with gold by construction (reusing `generate.py`'s templates and slots, plus a `when` phrase renderer), per-system requests and "what the user sees" (restored where the system can restore), recorded answers in the existing answers format (one file per system), and a scorer that rebuilds each system one at a time, checks fingerprints, scores exact fields and bootstraps the loss.

**Tech Stack:** Python 3.11–3.13, uv, pytest + Hypothesis, `phonenumbers` (already a dependency), stdlib `random`/`json`/`datetime`. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-05-s7-utility-extraction-design.md` (approved 2026-12-05). Read it first; this plan argues from it.

## Global Constraints

- Synthetic data only; names come from `generate.py`'s pools. `extraction-test` templates use the held-out pools `tn3`/`ar3` only; `extraction-dev` templates never do.
- Reference date: **Monday 7 December 2026**. Day offsets 0–13; times on the quarter hour from 08:00 to 19:45.
- Offsets 0–6: today / tomorrow / a weekday name of this week. Offsets 7–13: an absolute date only, never "next <weekday>". Hours 24-hour or with an explicit part of the day; never a bare ambiguous hour.
- Sizes: `extraction-dev` 12 templates × 5 = 60 conversations, ids `xdev-0001…`; `extraction-test` 18 templates × 5 = 90, ids `xtest-0001…`.
- Files under `bench/data/extraction/`: `dev.jsonl`, `dev.gold.jsonl`, `test.jsonl`, `test.gold.jsonl`, `test.sha256` (two `shasum -a 256` lines), `PROMPT.md`, `answers/<split>/<system>.jsonl`.
- Systems scored: `identity` (shown as `raw`), `nona-ner`, `presidio-fr`, `llmguard`.
- The task instruction, exact (spec 4.3): `Today is Monday 7 December 2026. From the conversation, extract the appointment the user is arranging. Answer with one JSON object and nothing else: {"who": <the person's name as written in the conversation>, "when": "YYYY-MM-DDTHH:MM", "phone": <the person's phone number as written>}. Use null for anything the conversation doesn't give.`
- Bootstrap: 10,000 paired resamples over conversations, seed `20261207`, 95% percentile interval.
- One model in memory at a time (16 GB Mac): systems are built and released one after another (`del system`, as #151 does in `cli._bench`).
- `test` is frozen: every command that reads it refuses without `--published` (the existing `is_frozen` rule).
- Commits: Conventional Commits, authored by the user only, no co-author trailer. PRs: `Closes #n`, squash-merge once CI is green.
- The dependency age rule (`exclude-newer`) is untouched.

## Review Focus

1. An answer with prose or a ```json fence around the object: the first JSON object in the text is parsed and scored (Task 7 test).
2. A phone answered in another format than the gold (`00216…`, `+216 …`, no spaces, Eastern Arabic digits): it is the same number (Task 7 test).
3. `who` answered as the first name only, in other case, or without accents, when the conversation calls the person that way: correct; a different person mentioned in the conversation: wrong (Task 7 test).
4. A restored value that would break the JSON (a `"` or `\` in a pool name): no pool value used by extraction templates contains either (Task 3 test).
5. `when` written `2026-12-08 15:00` or `2026-12-08T15:00:00`: the same minute, correct; any other format: wrong (Task 7 test).

---

## File Structure

| File | Responsibility |
|---|---|
| `src/nona/bench/extraction/__init__.py` | Package docstring only (what the task measures, pointer to the spec). |
| `src/nona/bench/extraction/when.py` | `Moment`, the reference date, canonical form, per-language phrases. |
| `src/nona/bench/extraction/data.py` | `ExtractionTemplate`, `Gold`, generation, gold I/O. |
| `src/nona/bench/extraction/templates.py` | The `EXTRACTION_DEV` and `EXTRACTION_TEST` templates (data, like `generate.py`'s sets). |
| `src/nona/bench/extraction/requests.py` | The instruction, per-system request messages, what the user sees. |
| `src/nona/bench/extraction/recorded.py` | Answer files per system: to-do export, merge, paths. |
| `src/nona/bench/extraction/score.py` | Answer parsing, field normalization, scores, bootstrap, results JSON and table. |
| `src/nona/bench/extraction/__main__.py` | CLI: `generate`, `export`, `import`, `score`. |
| `src/nona/bench/generate.py` | + `render_slots` (render that also returns slot → entity id). |
| `src/nona/cli.py` | `_hash_file` reads every line of a hash file; `is_frozen` accepts any file it names. |
| `src/nona/bench/systems/__init__.py` | + `Restoring` protocol. |
| `src/nona/bench/systems/llmguard.py`, `llmguard_worker.py` | + `restore` (LLM Guard's `Deanonymize`). |
| `bench/data/extraction/*` | The data, gold, prompt and answers. |
| `tests/bench/extraction/test_*.py` | One test file per module. |

Three PRs, one issue each (create them when starting): **PR 1** Tasks 1–4 (data and dev set), **PR 2** Tasks 5–8 (systems, answers, scoring), **PR 3** Tasks 9–11 (dev answers, frozen test set, docs). Each PR: `/code-review high`, plus `/security-review` for PR 2 (subprocess protocol).

---

### Task 1: `when` phrases

**Files:**
- Create: `src/nona/bench/extraction/__init__.py`, `src/nona/bench/extraction/when.py`
- Test: `tests/bench/extraction/__init__.py`, `tests/bench/extraction/test_when.py`

**Interfaces:**
- Produces:
  - `REFERENCE: datetime.date = date(2026, 12, 7)`
  - `@dataclass(frozen=True) class Moment: offset: int; hour: int; minute: int` with `canonical(self) -> str` (`"YYYY-MM-DDTHH:MM"`, REFERENCE + offset days)
  - `pick(rng: random.Random) -> Moment` (offset 0–13, hour 8–19, minute in {0, 15, 30, 45})
  - `phrase(moment: Moment, language: str) -> str` for `language` in `WHEN_LANGUAGES = ("fr", "en", "ar", "aeb-Arab", "aeb-Latn")`; `ValueError` for any other.

- [ ] **Step 1: Write the failing tests**

```python
def test_canonical_counts_days_from_monday_7_december_2026():
    assert Moment(0, 8, 0).canonical() == "2026-12-07T08:00"
    assert Moment(13, 19, 45).canonical() == "2026-12-20T19:45"

@pytest.mark.parametrize("language", WHEN_LANGUAGES)
def test_no_two_moments_read_the_same(language):
    moments = [Moment(d, h, m) for d in range(14) for h in range(8, 20) for m in (0, 15, 30, 45)]
    phrases = [phrase(m, language) for m in moments]
    assert len(set(phrases)) == len(phrases)  # injective: one reading per phrase

@pytest.mark.parametrize("language", WHEN_LANGUAGES)
def test_next_week_is_an_absolute_date(language):
    for d in range(7, 14):
        text = phrase(Moment(d, 10, 0), language)
        assert str(7 + d) in text.translate(EASTERN_TO_ASCII)  # the day of the month is written

def test_examples():  # pins one phrase per language; Yosr validates the Darija/Arabizi ones (Task 3, Step 6)
    assert phrase(Moment(1, 15, 0), "fr") == "demain à 15h"
    assert phrase(Moment(3, 10, 30), "fr") == "jeudi à 10h30"
    assert phrase(Moment(8, 16, 15), "en") == "on 15 December at 4:15 pm"
    assert phrase(Moment(1, 15, 0), "aeb-Latn") == "ghodwa 3al 15h"
```

Add the `ar` and `aeb-Arab` examples to `test_examples` when writing the tables (Arabic: `غدا على الساعة الثالثة بعد الظهر` style; Darija: `غدوة مع الثلاثة متاع العشية` style).

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/bench/extraction/test_when.py -q`
Expected: FAIL (`ModuleNotFoundError: nona.bench.extraction`)

- [ ] **Step 3: Implement `when.py`**

Day words per language for offsets 0–6 (offset 0 = today, 1 = tomorrow, 2–6 = the weekday name: Wednesday … Sunday). For 7–13: `le {day} décembre` / `on {day} December` / Arabic month names; `aeb-Latn` `nhar {day}/12`. Hours: `fr` and `aeb-Latn` 24-hour (`15h`, `15h30`); `en` 12-hour with `am`/`pm`; `ar` and `aeb-Arab` with an explicit part of the day (`الصباح`, `بعد الظهر`/`العشية`, `الليل` not needed before 20:00). Quarter hours: `fr` `10h15`; `en` `10:15 am`; Arabic `و ربع`, `و نص`, `إلا ربع` forms only if injectivity holds; otherwise digits. Write it as small tables plus one `phrase` function.

- [ ] **Step 4: Run the tests to see them pass**

Run: `uv run pytest tests/bench/extraction/test_when.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/nona/bench/extraction tests/bench/extraction
git commit -m "feat(bench): when phrases for the extraction task, read against Monday 7 December 2026 (#<issue>)"
```

---

### Task 2: `render_slots` in the generator

**Files:**
- Modify: `src/nona/bench/generate.py` (`render`)
- Test: `tests/bench/test_generate.py`

**Interfaces:**
- Produces: `render_slots(t: Template, rng: random.Random, conv_id: str) -> tuple[Conversation, dict[str, str]]`: the conversation `render` returns, and slot name → entity id (`"e1"`…) for every entity slot. `render(t, rng, conv_id)` becomes `render_slots(...)[0]`.

- [ ] **Step 1: Write the failing test**

```python
def test_render_slots_names_the_entity_of_each_slot():
    t = _tpl("x", "fr", {"p1": "person:tn", "ph": "phone:tn@p1"}, "Appelle {p1} au {ph}.")
    conv, slots = render_slots(t, random.Random(1), "x-1")
    by_id = {e.id: e for e in conv.entities}
    assert by_id[slots["p1"]].type is EntityType.PERSON
    assert by_id[slots["ph"]].owner == slots["p1"]
```

- [ ] **Step 2: Run it to see it fail** — `uv run pytest tests/bench/test_generate.py -q -k render_slots` → FAIL (ImportError).
- [ ] **Step 3: Implement** by returning `entity_ids` from the existing body; `render` wraps it. The existing pinned-output tests prove the committed splits are unchanged.
- [ ] **Step 4: Run** `uv run pytest tests/bench/test_generate.py -q` → all pass.
- [ ] **Step 5: Commit** `refactor(bench): render_slots returns each slot's entity id (#<issue>)`.

---

### Task 3: Extraction templates, generation and gold (dev set)

**Files:**
- Create: `src/nona/bench/extraction/data.py`, `src/nona/bench/extraction/templates.py`, `src/nona/bench/extraction/__main__.py` (the `generate` command only)
- Create: `bench/data/extraction/dev.jsonl`, `bench/data/extraction/dev.gold.jsonl`
- Test: `tests/bench/extraction/test_data.py`

**Interfaces:**
- Consumes: Task 1 (`Moment`, `pick`, `phrase`), Task 2 (`render_slots`), `generate.Template`, `generate._tpl`, `dataset.dumps_jsonl`.
- Produces:
  - `@dataclass(frozen=True) class ExtractionTemplate: template: Template; who: str; phone: str; when_language: str`. The template's turns contain `{when}` exactly once, outside any slot; `who` names a `person:` slot and `phone` a `phone:…@<who>` slot.
  - `@dataclass(frozen=True) class Gold: id: str; who: tuple[str, ...]; when: str; phone: str`
  - `generate_extraction(count: int, seed: int, prefix: str, templates: Sequence[ExtractionTemplate]) -> list[tuple[Conversation, Gold]]` (every template once per round, shuffled, like `generate.generate`; the `Moment` is drawn from the same rng before rendering).
  - `dumps_gold(golds: Sequence[Gold]) -> str`, `load_gold(path: Path) -> dict[str, Gold]` (sorted by id; `ValueError` naming the line on a bad one).
  - `EXTRACTION_DEV: tuple[ExtractionTemplate, ...]` (12), `EXTRACTION_TEST: tuple[ExtractionTemplate, ...]` (18).
  - CLI: `python -m nona.bench.extraction generate --set {dev,test} --seed N --count N --prefix xdev --out DIR` writes `DIR/<split>.jsonl` and `DIR/<split>.gold.jsonl` (`<split>` = `dev`/`test` from `--set`).

`Gold.who` = every mention text of the `who` entity in the conversation plus the entity's value (the full name), de-duplicated, in order of appearance. `Gold.phone` = the `phone` entity's value. `Gold.when` = `moment.canonical()`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("t", [*EXTRACTION_DEV, *EXTRACTION_TEST], ids=lambda t: t.template.name)
def test_every_template_gives_one_answerable_appointment(t):
    conv, gold = generate_extraction(1, 7, "x", [t])[0]
    assert conv.turns[-1].role == "user"
    assert gold.phone in [e.value for e in conv.entities if e.type is EntityType.PHONE]
    assert all(any(n in turn.text for turn in conv.turns) for n in gold.who[:-1])
    assert sum(phrase_in(conv, gold)) == 1  # the when phrase appears once (helper in the test file)

def test_sets_have_their_sizes_and_held_out_names():
    assert len(EXTRACTION_DEV) == 12 and len(EXTRACTION_TEST) == 18
    assert all(_uses_held_out(t) for t in EXTRACTION_TEST)       # tn3 / ar3 only
    assert not any(_uses_held_out(t) for t in EXTRACTION_DEV)

def test_the_sets_cover_the_languages_and_cases():
    # spec 4.1: languages, phone in a later turn, a distractor person, an order number, relative and absolute
    # days, 24-hour and am/pm hours, Eastern Arabic digits, assistant turns in about a third
    for templates in (EXTRACTION_DEV, EXTRACTION_TEST):
        langs = {lang for t in templates for lang in t.template.languages}
        assert {"fr", "en", "ar", "aeb-Arab", "aeb-Latn"} <= langs
        assert any(len(t.template.languages) > 1 for t in templates)
        assert any(_phone_after_first_turn(t) for t in templates)
        assert any(_has_second_person(t) for t in templates)
        assert any(_has_order_number(t) for t in templates)
        assert any("phone:tn-east" in t.template.slots.values() for t in templates)
        assert 0.25 <= sum(_has_assistant_turn(t) for t in templates) / len(templates) <= 0.45

def test_no_pool_value_can_break_a_json_answer():
    assert not any('"' in v or "\\" in v for v in _all_pool_values())  # Review Focus 4

def test_gold_round_trips_and_the_committed_dev_set_is_the_generated_one():
    pairs = generate_extraction(60, DEV_SEED, "xdev", EXTRACTION_DEV)
    assert dumps_jsonl([c for c, _ in pairs]) == DEV.read_text(encoding="utf-8")
    assert dumps_gold([g for _, g in pairs]) == DEV_GOLD.read_text(encoding="utf-8")
    assert load_gold(DEV_GOLD) == {g.id: g for _, g in pairs}
```

(`DEV_SEED = 20261207`, `DEV`/`DEV_GOLD` the committed paths. The last test fails until Step 5 generates the files.)

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/bench/extraction/test_data.py -q` → FAIL (ImportError).
- [ ] **Step 3: Implement `data.py`** (substitute the `phrase` text for `{when}` in a copy of the template's turns, then `render_slots`; build `Gold` from the slot map) **and `templates.py`** (12 + 18 templates meeting the coverage test, each answerable from the raw text: one appointment person, their one phone, one time; other people and numbers clearly not the appointment).
- [ ] **Step 4: Run** `uv run pytest tests/bench/extraction/test_data.py -q -k "not committed"` → pass.
- [ ] **Step 5: Generate the dev set**: `uv run python -m nona.bench.extraction generate --set dev --seed 20261207 --count 60 --prefix xdev --out bench/data/extraction`, then `uv run python -m nona.bench.dataset check bench/data/extraction/dev.jsonl` → ok, then the full test file passes.
- [ ] **Step 6: Darija and Arabizi check (Yosr).** Show Yosr one rendered conversation per `aeb-Arab`/`aeb-Latn`/mixed template of **both** sets, plus the `aeb-*` `when` phrases for offsets 0, 1, 3, 9 at 09:00, 15:30, 18:45, one line each with a yes/no. Apply her fixes, regenerate, rerun. Do not commit before she answers.
- [ ] **Step 7: Commit** `feat(bench): extraction set for utility loss, dev split, gold by construction (#<issue>)`.

---

### Task 4: Frozen pair (hash file with several lines)

**Files:**
- Modify: `src/nona/cli.py` (`_hash_file`, `is_frozen`)
- Test: `tests/test_cli.py` (or wherever `is_frozen` is tested today: `tests/bench/test_runner.py`)

**Interfaces:**
- Produces: `_hash_files(path: Path) -> list[tuple[str, str]]` (every `shasum -a 256` line: digest, file name; `[]` if unreadable) replacing `_hash_file`; `is_frozen(dataset)` true when a `test.sha256` beside `dataset` names `dataset`'s file name on **any** line, or the bytes match any digest listed there or in `FROZEN_HASH`. Single-line files behave as today.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_hash_file_can_freeze_a_pair(tmp_path):
    (tmp_path / "test.jsonl").write_text("{}\n"); (tmp_path / "test.gold.jsonl").write_text("{}\n")
    (tmp_path / "test.sha256").write_text(f"{'a'*64}  test.jsonl\n{'b'*64}  test.gold.jsonl\n")
    assert is_frozen(tmp_path / "test.jsonl") and is_frozen(tmp_path / "test.gold.jsonl")
    (tmp_path / "dev.jsonl").write_text("{}\n")
    assert not is_frozen(tmp_path / "dev.jsonl")
```

- [ ] **Step 2: Run it to see it fail** → `test.gold.jsonl` isn't frozen.
- [ ] **Step 3: Implement** `_hash_files` and the any-line rule.
- [ ] **Step 4: Run** `uv run pytest -q tests/bench/test_runner.py tests/test_cli.py` → pass (the existing frozen-split tests too).
- [ ] **Step 5: Commit** `feat(cli): a hash file may freeze several files (#<issue>)`. Open **PR 1** (Tasks 1–4).

---

### Task 5: LLM Guard restores its own answers

**Files:**
- Modify: `src/nona/bench/systems/__init__.py`, `src/nona/bench/systems/llmguard.py`, `src/nona/bench/systems/llmguard_worker.py`
- Test: `tests/bench/test_llmguard_system.py`, `tests/baselines/test_llmguard.py`

**Interfaces:**
- Produces:
  - `@runtime_checkable class Restoring(Protocol): def restore(self, conversation: Conversation, answer: str) -> str: ...` in `nona.bench.systems`, exported in `__all__`.
  - Worker protocol: a request may carry `"reply": str`; the reply line then has `"restored": str` besides `"payloads"`: the worker anonymizes the turns, runs LLM Guard's `Deanonymize(vault).scan(<last payload>, reply)` before the next reset, and returns its output text. Errors stay by type only.
  - `LlmGuardSystem.restore(conversation: Conversation, answer: str) -> str`; a reply without a string `restored` is `BenchError("<id>: the LLM Guard worker answered with the wrong shape")`.

- [ ] **Step 1: Write the failing tests**: the fake worker (`FAKE`) answers `"restored": reply.replace("[X]", "Sami")` when given a reply; `test_llmguard_restores_with_its_own_vault` checks `system.restore(conv, "hi [X]") == "hi Sami"` and that `isinstance(system, Restoring)`; `serve` with `FakeScanner` and a fake deanonymizer restores from that conversation's vault and not the previous one's; the real test (`-m llmguard`): `restore(conv, payload)` of an e-mail conversation gives back the e-mail.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** (`serve` gains an optional `deanonymize: Callable[[str, str], str]`; `main` builds it from `Deanonymize(vault)`).
- [ ] **Step 4: Run** `uv run pytest -q tests/bench/test_llmguard_system.py` and `NONA_LLMGUARD_PYTHON=… uv run pytest -q -m llmguard` → pass.
- [ ] **Step 5: Commit** `feat(bench): LLM Guard restores answers with its own Deanonymize (#<issue>)`.

---

### Task 6: Requests and what the user sees

**Files:**
- Create: `src/nona/bench/extraction/requests.py`
- Test: `tests/bench/extraction/test_requests.py`

**Interfaces:**
- Consumes: `Exchanger`, `Reply` (restoration), `System`, `Restoring` (Task 5).
- Produces:
  - `INSTRUCTION: str` (Global Constraints, exact).
  - `with_instruction(conversation: Conversation) -> Conversation` (a `system` turn with `INSTRUCTION` first, no mentions).
  - `request_messages(system: System, conversation: Conversation) -> list[dict[str, str]]`: for an `Exchanger`, `system.exchange(with_instruction(conversation)).messages`; otherwise `[{"role": "system", "content": INSTRUCTION}]` + `{"role": turn.role, "content": payload}` per turn.
  - `shown(system: System, conversation: Conversation, answer: str) -> str`: `Exchanger` → `system.exchange(with_instruction(conversation), Reply(answer)).received`; `Restoring` → `system.restore(conversation, answer)`; otherwise `answer`.

- [ ] **Step 1: Write the failing tests**

```python
def test_raw_sends_the_instruction_then_the_conversation():
    msgs = request_messages(IdentitySystem(), CONV)
    assert msgs[0] == {"role": "system", "content": INSTRUCTION}
    assert [m["content"] for m in msgs[1:]] == [t.text for t in CONV.turns]

def test_through_the_proxy_the_instruction_is_unchanged_and_the_name_is_masked():
    msgs = request_messages(SYSTEMS["nona"](Builds()), CONV)  # no NER: runs in CI
    assert msgs[0]["content"] == INSTRUCTION
    assert "Sami Trabelsi" not in json.dumps(msgs)

def test_nona_shows_the_answer_restored():
    system = SYSTEMS["nona"](Builds())
    placeholder = _placeholder_for(system, CONV, "Sami Trabelsi")  # read from request_messages
    assert "Sami Trabelsi" in shown(system, CONV, f'{{"who": "{placeholder}"}}')

def test_a_system_that_cannot_restore_shows_the_answer_as_is():
    assert shown(_Masking(), CONV, '{"who": "<PERSON>"}') == '{"who": "<PERSON>"}'
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `requests.py`.**
- [ ] **Step 4: Run** `uv run pytest -q tests/bench/extraction/test_requests.py` → pass.
- [ ] **Step 5: Commit** `feat(bench): extraction requests and what each system shows the user (#<issue>)`.

---

### Task 7: Scoring

**Files:**
- Create: `src/nona/bench/extraction/score.py`
- Test: `tests/bench/extraction/test_score.py`

**Interfaces:**
- Consumes: `Gold` (Task 3).
- Produces:
  - `parse_answer(text: str) -> dict[str, object] | None`: the first `{…}` that `json.JSONDecoder().raw_decode` accepts, scanning from each `{`; `None` if none.
  - `@dataclass(frozen=True) class Fields: who: bool; when: bool; phone: bool; parsed: bool` with property `all: bool`.
  - `score_answer(gold: Gold, text: str) -> Fields`.
  - `same_name(answer: str, accepted: Sequence[str]) -> bool` (NFKC, casefold, Latin accents removed, whitespace collapsed).
  - `same_when(answer: str, gold: str) -> bool` (accepts `YYYY-MM-DD[T ]HH:MM` with optional `:00`, surrounding spaces).
  - `same_phone(answer: str, gold: str) -> bool` (Eastern digits to ASCII; `phonenumbers.parse(..., "TN")` both, compare E.164; if either fails, compare digits only).
  - `bootstrap_loss(raw: Sequence[bool], other: Sequence[bool], *, resamples: int = 10_000, seed: int = 20261207) -> tuple[float, float, float]`: (loss, low, high) of mean(raw) − mean(other), paired, 2.5/97.5 percentiles.

- [ ] **Step 1: Write the failing tests** (Review Focus 1, 2, 3, 5):

```python
GOLD = Gold("x", ("Bilel", "Bilel Gharbi"), "2026-12-08T15:00", "+216 98 123 456")

@pytest.mark.parametrize("text", [
    '{"who": "Bilel Gharbi", "when": "2026-12-08T15:00", "phone": "+216 98 123 456"}',
    'Voici :\n```json\n{"who": "bilel", "when": "2026-12-08 15:00", "phone": "0021698123456"}\n```',
    '{"who": "BILEL GHARBI", "when": "2026-12-08T15:00:00", "phone": "٩٨١٢٣٤٥٦"}',
])
def test_a_correct_answer_in_any_reasonable_spelling(text):
    assert score_answer(GOLD, text).all

def test_wrong_fields_and_no_json():
    f = score_answer(GOLD, '{"who": "Sami", "when": "2026-12-09T15:00", "phone": null}')
    assert (f.who, f.when, f.phone, f.parsed) == (False, False, False, True)
    assert score_answer(GOLD, "PERSON_1 at 3pm") == Fields(False, False, False, False)

def test_bootstrap_of_equal_systems_is_zero_and_of_a_clear_loss_excludes_zero():
    same = [True, False] * 30
    assert bootstrap_loss(same, same) == (0.0, 0.0, 0.0)
    loss, low, high = bootstrap_loss([True] * 60, [True] * 30 + [False] * 30)
    assert loss == 0.5 and 0 < low <= 0.5 <= high
    assert bootstrap_loss([True] * 60, [True] * 30 + [False] * 30) == (loss, low, high)  # seeded
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `score.py`** (bootstrap: draw `len(raw)` indices with replacement per resample from `random.Random(seed)`, mean difference, sort, take indices `int(0.025*resamples)` and `int(0.975*resamples) - 1`).
- [ ] **Step 4: Run** `uv run pytest -q tests/bench/extraction/test_score.py` → pass.
- [ ] **Step 5: Commit** `feat(bench): exact extraction scoring and a paired bootstrap (#<issue>)`.

---

### Task 8: Recorded answers and the CLI

**Files:**
- Create: `src/nona/bench/extraction/recorded.py`; extend `src/nona/bench/extraction/__main__.py`
- Create: `bench/data/extraction/PROMPT.md`
- Test: `tests/bench/extraction/test_recorded.py`, `tests/bench/extraction/test_cli.py`

**Interfaces:**
- Consumes: `answers.Answer`, `answers.load_answers`, `answers.write_answers`, `answers.AnswersError`, `restoration.fingerprint`, Task 6, Task 7, `runner.checkout_commit`, `systems.SYSTEMS`, `systems.Described`, `cli.is_frozen`.
- Produces:
  - `SYSTEMS_SCORED = ("identity", "nona-ner", "presidio-fr", "llmguard")`; display name `raw` for `identity`.
  - `answers_file(data: Path, split: str, system: str) -> Path` = `data/answers/<split>/<system>.jsonl`.
  - `to_do(system: System, conversations: Sequence[Conversation], answers: Mapping[str, Answer], seed: int) -> list[dict[str, Any]]`: `{"id", "system", "fingerprint", "messages"}` for each conversation without a matching answer, shuffled with `random.Random(seed)`.
  - `merge(system, conversations, answers, new, author) -> dict[str, Answer]`: as `answers.merge` but for any `System` (fingerprint from `request_messages`), `Answer.system = system.name`; all or nothing; errors name ids, never text.
  - CLI:
    - `export --split S --systems a,b --out DIR [--data D] [--published]` writes `DIR/<system>.todo.jsonl`, building one system at a time.
    - `import --split S --system X --author A FILES… [--published]`.
    - `score --split S [--systems …] [--out results] [--published]`: builds each system in turn; for every conversation, the recorded answer's fingerprint must equal `fingerprint(request_messages(...))` (else exit 1 naming the stale/missing ids); scores `shown(...)` against the gold; writes `results/extraction-<split>.json` with `commit`, per system `versions`, `authors`, per field and all-three accuracy (`hits`, `total`, `rate`), `unparseable`, and for non-raw systems `loss` with `low`/`high` per field and all-three; prints a table.
  - A frozen split (`is_frozen`) without `--published` exits 2 with the same message `nona bench` uses.
- `PROMPT.md`: the answering agents' instructions, per spec 4.3: each line is one independent request; answer as the model behind an API would, from that line's messages only; treat every token as ordinary text; write `{"id", "fingerprint", "answer"}` per line, same order. Nothing about masking or placeholders. Identical for every system.

- [ ] **Step 1: Write the failing tests**: `to_do` skips answered conversations and is shuffled deterministically; `merge` refuses a stale fingerprint, an unknown id, an empty answer, all at once by id; the CLI round trip on a two-conversation fixture with `identity` (export → fake answers file → import → score → JSON has `raw` all-three `rate` 1.0 and no `loss`); `score` with an answer edited after import → exit 1 naming the id; `score --split test` on a frozen fixture without `--published` → exit 2; the committed `PROMPT.md` contains none of `placeholder`, `mask`, `redact`, `PERSON`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `recorded.py` and the CLI** (systems released with `del` before the next is built).
- [ ] **Step 4: Run** `uv run pytest -q tests/bench/extraction` and the full suite → pass; `uv run ruff check . && uv run pyright` clean.
- [ ] **Step 5: Commit** `feat(bench): record extraction answers per system and score utility loss (#<issue>)`. Open **PR 2** (Tasks 5–8), with `/code-review high` and `/security-review`.

---

### Task 9: Dev answers, and the raw gate

**Files:**
- Create: `bench/data/extraction/answers/dev/{identity,nona-ner,presidio-fr,llmguard}.jsonl`

- [ ] **Step 1: Export** (main checkout venv with the `ner` extra and `bench` group; `NONA_LLMGUARD_PYTHON` set): `python -m nona.bench.extraction export --split dev --systems identity,nona-ner,presidio-fr,llmguard --out <scratchpad>/x-dev`. Expected: four files, 60 lines each.
- [ ] **Step 2: Answer**: four fresh subagents, **one per file**, each given only `PROMPT.md` and its own file path; none gets two files. Author string: `Claude Code subagent (<model id>), <date>`.
- [ ] **Step 3: Import** each file with `import --split dev --system <s> --author "<author>" <file>`.
- [ ] **Step 4: Score**: `python -m nona.bench.extraction score --split dev`. Gate: `raw` gets all three fields on 60/60. Every raw miss is investigated (template, gold, normalization) and fixed at its cause before going on; a fix to the data regenerates the dev set and re-records every system's answers.
- [ ] **Step 5: Commit** the answers: `feat(bench): extraction answers on dev, four systems (#<issue>)`.

---

### Task 10: The frozen test set

**Files:**
- Create: `bench/data/extraction/test.jsonl`, `bench/data/extraction/test.gold.jsonl`, `bench/data/extraction/test.sha256`
- Test: `tests/bench/extraction/test_data.py` (committed test set = generated; hash file matches both files)

- [ ] **Step 1: Dry run**: generate 18 conversations with `--set test --seed 1 --prefix xtry` into the scratchpad (never committed), export `identity` only, one subagent answers, score raw against the dry-run gold (a scratch `--data` folder). Every miss → fix the template (Darija/Arabizi changes go back to Yosr), repeat until 18/18.
- [ ] **Step 2: Generate**: `--set test --seed 20261208 --count 90 --prefix xtest --out bench/data/extraction`; `nona.bench.dataset check` ok.
- [ ] **Step 3: Freeze**: `shasum -a 256 bench/data/extraction/test.jsonl bench/data/extraction/test.gold.jsonl > bench/data/extraction/test.sha256` (paths relative to the repo root, like `bench/data/test.sha256`).
- [ ] **Step 4: Tests**: committed test set equals the generated one; both digests match; `is_frozen` holds for both files; `score --split test` without `--published` exits 2.
- [ ] **Step 5: Commit** `feat(bench): frozen extraction test set (#<issue>)`.

---

### Task 11: Docs and tracking

**Files:**
- Modify: `bench/data/DATASHEET.md` (an "Extraction set" section: how it is generated, the reference date, the coverage, the raw gate, frozen test), `README.md` (the three commands), `docs/design/04-deep-dives.md` §F (task 1 as built), `docs/design/06-build-plan.md` (S7 row).

- [ ] **Step 1:** Write the sections, with the dev numbers labeled as dev (not the comparison; `test` is scored once, in the published run).
- [ ] **Step 2:** `uv run pytest -q` → pass.
- [ ] **Step 3: Commit** `docs: utility loss on extraction (#<issue>)`; open **PR 3** (Tasks 9–11); tick the utility item on #23 once merged.
