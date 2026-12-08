# Datasheet: the Nona benchmark dataset

Answers to the questions of *Datasheets for Datasets* (Gebru et al.) for `bench/data/`. The rules the data
follows are in [05-dataset.md](../../docs/design/05-dataset.md); this file says what was actually built,
and what it can't tell you.

**In one paragraph.** 630 synthetic chat conversations (1,225 turns) in French, English, Modern Standard
Arabic and Tunisian Darija (in Arabic script and in Latin script, "Arabizi"), often mixed in one message,
with every piece of personal data labelled by hand or by construction. It measures how much personal data a
pseudonymizing proxy lets through to an LLM. Nothing in it comes from a real conversation or a real person.
The `test` split is frozen: its hash is committed, and it is run once, for the published numbers.

## Motivation

- **Why it exists.** No public benchmark measures PII leakage in Tunisian chat as it is really written:
  Darija in two scripts, code-switched with French and English, with names that are also everyday words
  (`Amal` = hope, `Karim` = generous, `Mabrouk` = congratulations). Nona's leak rate (its headline number,
  NFR-11) needs one, and a fair comparison with Presidio and LLM Guard needs the same one.
- **Who made it.** The Nona project, for this repository, between 2026-11-15 and 2026-11-28 (S1 to S4 of
  the [build plan](../../docs/design/06-build-plan.md)). Templates, hard cases and drafts were written by
  Claude, an AI coding assistant, working in the repository at the owner's direction. The repository owner,
  a native speaker of Tunisian Darija, chose the cases and reviewed every Darija, Arabizi and Arabic-script
  item. No funding.

## Composition

| | `dev` | `test` |
|---|---|---|
| Conversations | 277 | 353 |
| Turns (user / assistant) | 611 (422 / 189) | 614 (447 / 167) |
| Conversations of 4+ turns | 88 | 78 |
| Gold entities | 450 | 488 |
| Gold mentions | 763 | 748 |
| Distractors (look like PII, are not) | 155 | 182 |
| `no-pii` controls | 60 (21.7%) | 86 (24.4%) |
| Hand-written / LLM-drafted / templated | 23 / 12 / 242 | 30 / 18 / 305 |

- **One instance** is a conversation: a list of turns (`user` or `assistant`; the schema also allows
  `system` and `tool`, which this release doesn't use), the entities it contains, and each mention's offsets.
  The schema is in [05 §3](../../docs/design/05-dataset.md#3-schema).
- **Entity types and mentions** (`dev` / `test`): PERSON 449 / 407, PHONE 156 / 146, EMAIL 60 / 48,
  LOCATION 30 / 55, IBAN 19 / 26, RIB 20 / 16, NATIONAL_ID (Tunisian CIN) 13 / 24, CARD 10 / 16,
  IP_ADDRESS 6 / 10. There is no ORGANIZATION entity in this release.
- **Languages.** `fr`, `en`, `ar` (MSA), `aeb-Arab` (Darija in Arabic script), `aeb-Latn` (Arabizi). Each
  is in at least 15% of each split's conversations, and 30% of each are code-switched; the exact shares are in
  [05 §7](../../docs/design/05-dataset.md#current-splits-s4-74), and `tests/bench/test_splits.py` checks
  the targets.
- **Difficulty tags** (`dev` / `test`): `multi-turn` 101 / 89, `code-switching` 84 / 106, `arabizi` 83 / 113,
  `common-word-name` 47 / 93, `honorific` 32 / 26, `clitic` 23 / 24, `eastern-digits` 15 / 25,
  `ambiguous-reference` 9 / 10, `spelling-variant` 4 / 5, `context-cue` 2 / 0. Results can be broken down by them.
- **Public figures.** One entity in `test` is marked `public: true` (a public figure named next to a private
  person); it is labelled but left out of the headline. `dev` has none.
- **Splits.** `dev` is for tuning. `test` (56% of conversations) has its own templates (no turn text in
  common with `dev`), its own seed and its own held-out name pools (`tn3`, `ar3`), so tuning on `dev` can't
  learn its sentences or its names. Ids are unique across both files.
- **Is anything confidential or about a real person?** No. See *Collection*.

## Collection

Three sources, all written for this repository:

1. **Templates (547 conversations).** Sentences written by hand with typed slots, filled by a seeded
   generator (`src/nona/bench/generate.py`). Every templated part is reproduced byte for byte by the commands
   in 05 §7, and a test pins each one. Fake values follow [05 §5](../../docs/design/05-dataset.md#5-synthetic-value-rules):
   - names: common Tunisian, French and English first names and surnames, combined at random;
   - e-mails on the reserved `example.com/.org/.net` domains only;
   - phones that libphonenumber accepts, random within the Tunisian and French numbering plans, written in
     every usual format, also in Eastern Arabic digits;
   - IBAN and RIB with valid checksums and random digits;
   - cards from the published test ranges only (they can't be charged);
   - CIN: 8 random digits.
2. **Hand-written hard cases (53).** Written one by one, not from a template, for what templates do badly: common-word names with
   and without a cue, the same words used as words, Eastern Arabic digits next to look-alike numbers, clitics
   glued to names (`لسامي`), Arabizi spellings (`Mo7amed`, `Mou3ez`), one person written in two scripts, a
   street named after a public figure, an ID-card cue next to an order number (#100).
3. **LLM drafts (30).** Realistic requests (reply to, summarise, translate or correct a WhatsApp message or an
   e-mail) drafted by an LLM (Claude, with no external API call) around fake entities it was given, then
   checked by a human
   ([05 D3](../../docs/design/05-dataset.md#8-open-questions-for-review)).

Names in `dev`'s later parts and in all of `test` come from pools that are **not** in Nona's gazetteer
(`tn2`/`ar2` for `dev`, `tn3`/`ar3` for `test`; tests enforce it). A real person may happen to share a
generated name or number; no real person's data was used, and no name is tied to a number outside this file.

## Labelling

- **Templates** are labelled by construction: the generator knows where it put each value.
- **Hand-written cases and LLM drafts** are labelled by hand against the guidelines in
  [05 §4](../../docs/design/05-dataset.md#4-labelling-guidelines). The loader checks that every mention's
  text equals the turn text at its offsets.
- **Gold follows the guidelines, not Nona.** A bare `كريم` that refers to a person is a PERSON, even where
  Nona's rule deliberately leaves it unmasked. Some decoys (`rajel karim`, `sana jet`) are masked by Nona on
  purpose and count as over-masking.
- **Review.** Every Darija, Arabizi and Arabic-script hand-written item and draft was reviewed by the owner
  with `python -m nona.bench.review` on 2026-11-28 and accepted as written.

## Answers

Each answer set holds one recorded model answer per `dev` conversation, to its last request that ends with a
user turn. `nona bench` replays one set through the proxy to measure the restoration failure rate
([04 §F](../../docs/design/04-deep-dives.md)): the default set, or another with `--answers <set>`. Each line
carries a fingerprint of the messages `nona-ner` sent upstream; an answer whose fingerprint no longer
matches is stale and is not used.

**`answers/dev.jsonl`, the default set (Claude).**

- **Who wrote them.** Claude agents (Claude Code subagents on the owner's subscription), each given
  [`answers/PROMPT.md`](answers/PROMPT.md) and the anonymized requests that `nona-ner` sent upstream.
- **Recorded.** 2026-12-04, by five Claude Code subagents on `claude-opus-5-5`: 277 answers, one per `dev`
  conversation, all current. Answers are in the conversation's language or mix (French, English, Arabic,
  Darija in Arabic script and in Arabizi); 210 of them repeat at least one placeholder.
- **Rate.** `nona-ner` 0.0% (0/427).

**`answers/qwen2.5-0.5b/dev.jsonl` (#143).**

- **Who wrote them.** `qwen2.5:0.5b`, a small local model, on Ollama 0.40.17, through
  `python -m nona.bench.ask`: the anonymized messages as `nona-ner` sent them, with no instructions about
  placeholders, at temperature 0, seed 20261205, at most 400 tokens. That is what a client of the proxy sends.
- **Recorded.** 2026-12-05: 277 answers, all current. 10 were cut by the token cap: 8 because the model loops
  (a sentence, a list item or digits repeated), 2 long step-by-step answers.
  Asking the first 30 again gave the same bytes.
- **What they look like.** A weak model's answers: 48 introduce the model (Qwen, by Alibaba Cloud), some
  ignore the request or say they can't read it. Only 57 repeat at least one placeholder. Three placeholders are spelled
  differently (`Email 1` twice, `Person 1`) and restore still finds them; one answer invents a placeholder
  that was never issued (`EMAIL_2`).
- **Rate.** `nona-ner` 0.0% (0/104), 1 unknown placeholder.

**What they describe.** The answers each set holds, nothing more. Neither set has a placeholder in a
spelling restore misses: rarer spellings (`PERSON-1`, a placeholder glued to a word) are covered by the unit
and property tests only.

**`test`.** Recorded once, on 2026-12-08, right before the published run (#167): `answers/test.jsonl`, 353
answers to `nona-ner`'s requests, written by four Claude Code subagents on `claude-opus-5-5`, one per quarter of
the file, with the same [`PROMPT.md`](answers/PROMPT.md). Nothing was scored while they were recorded.

## Extraction set

`bench/data/extraction/` holds a second, smaller dataset for **utility loss** on task 1 of
[04 §F](../../docs/design/04-deep-dives.md): *extract the appointment {who, when, phone}*, scored exactly
against gold, raw against each system (#155, #157, #159).

- **How it is made.** `python -m nona.bench.extraction generate` fills hand-written templates
  (`src/nona/bench/extraction/templates.py`) with the main set's name and phone pools: each conversation names
  the person of the appointment in full, gives exactly one phone number (that person's), and one appointment
  time, and ends on a user turn. Some also name a second person, who isn't the answer (15 on `dev`, 20 on
  `test`, where 10 name both in full). The gold (`<split>.gold.jsonl`, same order) holds the names the person goes by in the
  conversation (full name, first name), the time as `YYYY-MM-DDTHH:MM`, and the phone as written.
- **Times.** Written the way people say them, relative to a fixed *today*, Monday 7 December 2026, which the
  task instruction states: day words up to six days ahead (*demain*, *jeudi*, *بعد غدوة*), absolute dates one
  to two weeks ahead, and times in each language's own style (*15h30*, *3:30 pm*, «مع الخمسة إلا ربع متاع
  العشية», *3al 16h45*). The Darija and Arabizi phrasings were checked by the owner, a native speaker.
- **`dev`.** 60 conversations from 12 templates (seed 20261207, ids `xdev-…`): French 15, English, Arabic,
  Darija in Arabic script and Darija in Arabizi 10 each, Arabizi mixed with French 5; 40 single-turn, 20
  three-turn.
- **`test`, frozen.** 90 conversations from 18 other templates (seed 20261208, ids `xtest-…`): French 20, the
  four others 15 each, Darija mixed with French 10 (5 per script); 65 single-turn, 25 three-turn.
  `extraction/test.sha256` names both files, so `score`, `export` and `import` refuse them without
  `--published`, like `nona bench`. Before the freeze, the test templates were dry-run on a throwaway sample
  (18 conversations, another seed, never committed): raw got all three fields on 18/18.
- **Answers.** One file per system, `answers/<split>/<system>.jsonl`, written by Claude Code subagents on the
  owner's subscription: **one agent per system file**, so no agent sees two systems' versions of a
  conversation. Each gets [`extraction/PROMPT.md`](extraction/PROMPT.md), the same for every system, which
  says nothing about how systems change text. `dev`: 2026-12-05, four subagents on `claude-opus-5-5`, 60
  answers each; `nona-ner`'s were recorded again on 2026-12-08, after #158 changed its requests. `test`: 2026-12-08, right before the published run (#167), four subagents on `claude-opus-5-5`, one
  per system, 90 answers each; nothing was scored while they were recorded.
- **The raw gate.** Raw must get all three fields on every `dev` conversation, so a miss through a system is
  the system's, not the task's. On `dev`: 60/60.
- **Limits.** Short, templated conversations with one appointment and one phone each, and at most one other
  person: a floor for what masking costs, not a ceiling. Exact scoring forgives spelling only (case, accents, spacing, phone format), never a
  different person or minute.

## Uses

- **Intended:** measuring what a pseudonymizing proxy sends upstream (leak, partial leak, over-masking,
  linking), per language and type, with `nona bench`. The method is in
  [05 §6](../../docs/design/05-dataset.md#6-how-leaks-are-counted-input-to-the-leak-rate-script).
- **Rules for `test`:** never tune thresholds, lists, prompts or models on it, and never look at its
  failures to fix them. `nona bench` refuses to score it without `--published`: the file that the
  `test.sha256` beside it names, even edited, and a byte-for-byte copy elsewhere in a checkout. It guards
  against accidents; an edited copy in another folder gets through. A bug found there gets its own `dev`
  case before it is fixed (example: #100).
- **Not suitable for:** training a model (too small, and templated); measuring how often PII appears in real
  chat (the mix of types and languages was chosen to hit targets, not sampled); other Arabic dialects
  (Moroccan, Algerian, Levantine…), which it doesn't contain.

## Limits

Read the numbers with these in mind:

- **Synthetic.** Templates repeat (each `test` template appears 5 times with different values, each `dev`
  S4 template 3 times), so the data is more regular than real chat, and errors cluster by template.
- **One reviewer.** The Darija items were checked by one native speaker. Darija varies by region and age;
  another speaker could find some phrasings unnatural.
- **Built by the system's authors.** The same people and assistant who wrote Nona wrote the templates and hard cases. Held-out
  name pools and a separate `test` template set limit that bias but don't remove it.
- **Small counts for some types.** IP_ADDRESS (6 / 10 mentions), CARD (10 / 16) and CIN (13 / 24) give rates
  with wide uncertainty. Per-language cells in the report can rest on a handful of mentions.
- **Pessimistic leak check.** A gold name found at word boundaries counts as leaked even when the payload
  holds the same word as a word (05 §6, *Known limits*). Homoglyph spellings aren't covered.
- **No ORGANIZATION, almost no public figures.** Those parts of the metrics are untested here.
- **Text only.** No OCR noise, voice transcripts, attachments or very long documents.
- **`test` was scored once before the freeze** (#74, 2026-11-28), to check that it loads and scores.
  Nothing was tuned on it; the one bug it showed is tracked in #100 and needs a `dev` case first.

## Distribution and maintenance

- **Where:** in this repository, under the [Apache-2.0](../../LICENSE) licence like the code.
- **Integrity:** `bench/data/test.sha256` holds the hash of `test.jsonl`; `shasum -a 256 -c
  bench/data/test.sha256` checks it from the repository root, and `tests/bench/test_generate.py` fails in CI
  if the file and the hash disagree. `bench/data/extraction/test.sha256` does the same for the extraction
  test set and its gold (`tests/bench/extraction/test_data.py`).
- **Changes.** `dev` can grow at any time; the report prints each split's hash, so numbers from different
  versions aren't compared by mistake. `test` changes only to fix a labelling error, in a commit that changes
  `test.sha256`, says why, and invalidates every number published before it. An error can be reported as a
  GitHub issue with the label `area:bench`.
