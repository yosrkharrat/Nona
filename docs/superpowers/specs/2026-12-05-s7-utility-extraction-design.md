# S7: Utility loss on task 1, extraction (design)

Status: draft for approval, 2026-12-05. Tracking issue #23, build plan 06 §S7, deep dive 04 §F (metric "Utility
loss", task 1).

## 1. Intent

The leak rate says how much personal data reaches the model. It says nothing about what masking costs the user:
a system that blanked every message would leak nothing and be useless. The comparison table needs the other
side: **how much worse the model's answer gets** when the request goes through each system instead of raw.

04 §F defines three tasks; v0.1 ships task 1 only (06 §S7): *extract the appointment {who, when, phone}, scored
exactly against gold*, raw vs through each system, with 95% bootstrap confidence intervals. The LLM-judge tasks
(reply, summary) come after v0.1.

## 2. Goals, non-goals, anti-goals

**Goals**
- A small extraction set, generated from templates, whose gold `{who, when, phone}` is exact by construction, in
  the dataset's languages: FR, EN, Arabic, Darija in Arabic script, Arabizi, and mixes.
- Recorded answers (Claude agents, once, like the restoration answers) for `raw`, `nona-ner`, `presidio-fr` and
  `llmguard` on each conversation; each system's answer is shown to the user the way that system would show it
  (restored where the system can restore).
- Per system: accuracy on each field and on all three together, and the utility loss against `raw` with a 95%
  paired bootstrap confidence interval. One results file per split, one table.
- The `test` half is frozen like `bench/data/test.jsonl`, and run once, in the published run.

**Non-goals**
- Tasks 2 and 3 (reply, summary; LLM judge).
- Reusing the leak dataset's conversations (approach B below).
- Calling a model API from the bench: answers are recorded files, as for restoration.
- The leak rate on this set: it isn't built to measure detection (few entity types, one shape).

**Anti-goals** (would make it a failure even if it runs)
- A raw answer that already gets it wrong for reasons unrelated to masking (an ambiguous time, two phone numbers
  for one person): the loss would be noise. Every template must be answerable exactly from the raw text.
- An answering agent that sees the raw conversation and then a masked one: it could fill the placeholders back
  from memory, and masking would look free.
- Gold that only matches one spelling of a correct answer, so that `Bilel` vs `Bilel Gharbi` or `+216 98 123 456`
  vs `98123456` counts as a loss.

## 3. Approaches

- **A. A dedicated templated extraction set (chosen by Yosr, 2026-12-05).** Gold exact by construction, every
  conversation answerable, test half frozen. Costs new templates and a small generator extension (a `when` slot).
- **B. Annotate the existing dev/test conversations.** Same data as the leak rate, but only ~60 of 277 dev
  conversations hold a person, a phone and a time, many aren't appointments, "when" is often vague, and the frozen
  split would need hand labels. Rejected.

## 4. Design

### 4.1 Data

`bench/data/extraction/`:
- `dev.jsonl`, `test.jsonl`: conversations in the dataset format (`parse_conversation` holds them to the same rules,
  `nona.bench.dataset check` works on them), ids `xdev-0001…` and `xtest-0001…`.
- `dev.gold.jsonl`, `test.gold.jsonl`: one line per conversation, sorted by id:
  `{"id", "who": [accepted names], "when": "YYYY-MM-DDTHH:MM", "phone": "<value>"}`.
- `test.sha256`: hashes `test.jsonl` and `test.gold.jsonl` together; `is_frozen` refuses both without
  `--published` (the existing rule, extended to the pair).
- `PROMPT.md`: the task instruction (4.3) and the answering agents' instructions.

**Templates** (`generate.py`, a new set `extraction-dev` and `extraction-test`, distinct templates, `tn3`/`ar3`
held-out names in test only, as today): about 12 dev templates × 5 = 60 conversations, 18 test templates × 5 = 90.
Each has exactly one appointment: one person (`who`), one time (`when`), one phone owned by that person
(`phone:…@p1`). Variety the templates must cover, spread over the languages: the phone given in a later turn;
another person mentioned who isn't the appointment (a distractor for `who`); a second number that isn't a phone (an
order number); the time stated relatively (`demain`, `ghodwa`, `غدوة`, `next Tuesday`) and absolutely (`le 12
décembre`); 24-hour and am/pm hours; Eastern Arabic digits in some Arabic-script templates. Multi-turn with
assistant turns in about a third.

**The `when` slot** (new kind `when`, with per-language surface forms): the generator picks a day offset (0 to 13
days) and a time on the quarter hour from 08:00 to 19:45, renders it in the template's language, and records the
canonical value against a fixed reference date. Surface forms never leave the day or the time ambiguous *(my
call, from the builder check)*:
- offsets 0–6: today, tomorrow or a weekday name of this week (`aujourd'hui`, `demain`, `ghodwa`, `غدوة`, `jeudi`,
  `Thursday`, `نهار الخميس`);
- offsets 7–13: an absolute date only (`le 15 décembre`, `on 15 December`, `15/12`); never `next Tuesday` or `mardi
  prochain`, which readers resolve to different weeks;
- hours in 24-hour form or with an explicit part of the day (`15h`, `4:15 pm`, `الثلاثة متاع العشية`), never a bare
  `à 3`. "Today" is **Monday 7
December 2026**; the reference date is part of the task instruction (4.3), never of the conversation.

**Accepted `who`:** every mention text of the appointment person in the conversation, plus the full name.

Yosr checks each Darija and Arabizi template and its `when` forms (one line each, yes/no), as for the dataset.

### 4.2 Systems

The same conversation goes through four systems:

| system | what the model receives | what the user sees |
|---|---|---|
| `raw` (the `identity` system) | the conversation as is | the answer |
| `nona-ner` | the proxy's upstream body | the answer restored by the proxy (`Exchanger.exchange`, JSON) |
| `presidio-fr` | each turn anonymized | the answer as is: Presidio's default anonymizer isn't reversible |
| `llmguard` | each turn anonymized | the answer restored with LLM Guard's own `Deanonymize` scanner and the conversation's vault |

`llmguard` gains a restore step: the worker protocol adds an optional `reply` to a request; the worker anonymizes
the turns, then runs `Deanonymize(vault).scan(prompt, reply)` before emptying the vault, and returns
`{"payloads": [...], "restored": "..."}`. A system that can restore implements a small protocol
`Restoring.restore(conversation, answer) -> str`; `nona-ner` gets it through its existing `exchange`.

`presidio` (English default) is left out: it would only repeat `presidio-fr`'s structural loss with worse
detection. `nona` (no NER) is left out of the published table but can be scored on dev.

### 4.3 Requests and answers

**Request.** Two messages: a system message with the task instruction, then the conversation's turns as the system
under test sends them (the payloads, in order, with their roles). The instruction is the application's own text and
holds no personal data; it is the same for every system and is not anonymized (through the proxy it passes
unchanged, and a test checks that; *as built: that test runs `nona` without NER; the first dev run found
`nona-ner` masking* user, who *and* person *in it, and #158 fixed that with a real-model test of this
instruction in `tests/model/test_gliner.py`*). It says, in English:

> Today is Monday 7 December 2026. From the conversation, extract the appointment the user is arranging. Answer
> with one JSON object and nothing else: `{"who": <the person's name as written in the conversation>, "when":
> "YYYY-MM-DDTHH:MM", "phone": <the person's phone number as written>}`. Use null for anything the conversation
> doesn't give.

**Recording.** `python -m nona.bench.extraction export --split dev --systems identity,nona-ner,presidio-fr,llmguard`
writes one requests file **per system**, each line `{id, system, fingerprint, messages}`, in a shuffled order
(seeded). Claude agents answer them (subscription, no API): **one agent per system file, and no agent ever gets two
systems' files**, so none has seen the raw conversation behind a masked one. Answers come back as
`{id, system, fingerprint, answer}`; `import` checks every fingerprint, merges and writes
`bench/data/extraction/answers/<split>.jsonl` (sorted by system, then id; with `author`). `test` answers are
recorded right before the published run, with `--published`.

**The answering agents' instructions** (`PROMPT.md`) *(my call, from the builder check)* are word for word the same
for every system and say nothing about masking, placeholders or redaction: each line is one independent request
to answer as the model behind an API would, from that line only, with the request's messages as the whole
context, and "treat every token as ordinary text" (as the restoration prompt says). So `PERSON_1`, `<PERSON>` and
`[REDACTED_PERSON_1]` are all just text the model may copy; what happens to it afterwards is the system's
business. One agent answers one system's file (60–90 lines): it may get used to that system's convention over the
file, as a deployed model gets used to it over a prompt; that is the same for every system.

### 4.4 Scoring

`python -m nona.bench.extraction score --split dev` (or `nona bench --task extraction`: the plan decides which fits
the CLI better) builds each system in turn, one in memory at a time, recomputes its requests, and checks every
recorded answer's fingerprint: a stale or missing answer is an error, never a skipped conversation. Building each
system also gives its versions for the results (#152) *(my call, from the builder check: Presidio loads in a few
seconds, and a live check beats trusting the export)*. It then restores each answer as its system would (4.2),
parses the first JSON object in it, and scores each field exactly after normalization:
- `who`: NFKC, case-folded, accents removed from Latin letters, whitespace collapsed; correct if equal to one of
  the accepted names.
- `when`: correct if it parses as `YYYY-MM-DDTHH:MM` and equals the gold.
- `phone`: both parsed with `phonenumbers` (region TN), compared as E.164; if either doesn't parse, digits only.
- No JSON object, or a missing field: that field (or all) wrong, and counted apart as `unparseable`.

**`raw` misses are reported as they are**, never dropped from any system's score *(my call)*: the loss is
the difference, and a raw miss that the system also misses costs it nothing. The table shows raw accuracy next to
the loss, so a noisy task is visible.

**Before freezing `test`** *(my call, from the builder check)*: the `extraction-test` templates are dry-run on a
throwaway sample (another seed, never committed), answered `raw` by an agent; any template raw misses is fixed or
dropped, then `test` is generated, hashed and frozen. Dev answers go through the same gate: raw should get all
three fields on every dev conversation, and a dev miss is investigated (template, gold or normalization) before
the set is final. Once frozen, `test` answers are recorded once; if a system's answers go stale (its code changed
after recording), that system's whole file is recorded again, never single lines.

**Reported**, per system: accuracy for `who`, `when`, `phone` and `all three`; the **utility loss** = accuracy(raw)
− accuracy(system) for `all three` (and per field), with a 95% confidence interval from a paired bootstrap over
conversations (10,000 resamples, fixed seed, percentile interval). Results go to
`results/extraction-<split>.json` (with the commit, the answer authors and each system's versions, as #152 records
them) and a table on stdout. `report.py` (a later S7 step) puts the `test` numbers in the README.

## 5. Constraints

- Synthetic data only; no real names beyond the generator's pools.
- One model in memory at a time on this Mac: export runs systems one after the other (#151's `del system`), and
  answers are recorded files, so scoring loads only what restores (`nona-ner`'s config, the LLM Guard worker).
- The dependency age rule: no new dependency is needed.

## 6. Left to the builder

- Exact template wording beyond the coverage list in 4.1 (Darija/Arabizi checked by Yosr).
- Whether scoring is a module or a `nona bench` task.
- The file and test layout, following `answers.py`, `restoration.py` and `runner.py`.
