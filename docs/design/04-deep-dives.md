# 04 — Deep dives

> Status: **Draft v0.1** · The hard parts, the options considered for each, and the choice made.

- [A. Detection in mixed French / Arabic / Darija / Arabizi](#a-detection-in-mixed-french--arabic--darija--arabizi)
- [B. Entity linking (consistency)](#b-entity-linking-consistency)
- [C. Placeholder format](#c-placeholder-format)
- [D. Streaming restoration](#d-streaming-restoration)
- [E. Tool calls](#e-tool-calls)
- [F. Benchmark methodology](#f-benchmark-methodology)
- [G. Keeping Nona itself from leaking](#g-keeping-nona-itself-from-leaking)

---

## A. Detection in mixed French / Arabic / Darija / Arabizi

**Why it's hard.** A single WhatsApp message can switch script and language mid-sentence:
`Salam, 3andi rdv m3a Dr. Ben Youssef lundi, ab3athli 3la 98 765 432 wala ميمونة`.
English-trained NER models see `m3a` and `3andi` as noise and mis-tag names next to them.

**Pipeline (ensemble, recall first):**

| Layer | Catches | Notes |
|---|---|---|
| 1. Structured recognizers | email, phone, IBAN, RIB, card, IP, CIN | Regex **plus validation** (mod-97, Luhn, `phonenumbers`). The CIN is "8 digits", which collides with prices and order numbers, so it needs a context word within ±5 tokens (`cin`, `carte d'identité`, `بطاقة`, `ب.ت.و`, `carte`) or it scores low |
| 2. GLiNER (multilingual) | PERSON, LOCATION, ORG | `gliner_multi-v2.1` ([ADR-0008](../adr/0008-ner-model.md)), run on the original text with Arabizi digits replaced letter for letter (the de-Arabizi'd view), in overlapping windows of at most 384 words. Spans are cut at words that are never names (honorifics, stopwords, Darija words, unlisted Arabizi words), typed by listed first names, person cues and known people, and a cue keeps a name the model scores low ([`core/recognizers/ner.py`](../../src/nona/core/recognizers/ner.py), #72 part 2) |
| 3. Gazetteers | Tunisian / Maghrebi first names, surnames, cities | Matched in Latin (several spellings: `Mohamed/Mohammed/Med`), Arabic script, and Arabizi. This layer covers what GLiNER misses in Arabizi |
| 4. Context rules | strong cues (`M.`, `Mme`, `Dr`, `sidi`, `khalti`, `3amm`, `ism-ou`, and Darija kinship words `khouya`, `okhti`, `sa7bi`, `jari`, `mart`, `weld`) start a name on the next capitalized token; speech and contact verbs (`kallamt`, `9olt l`, `b3atht l`, `sa2alt`, `قلت ل`) and a verb agreeing with a person right after the name (`amal 9alli`, `karim ja`) lift any listed name, even lowercase or a common word, but never an unlisted one; weak ones (`si`, `3am`, `m3a`, `ena`, greetings) only lift a gazetteer hit (#56). Fixed expressions rule a common-word name out (`ramdhan karim`, `mabrouk 3lik`, `3andi amal`, `sana sa3ida`) unless a strong cue precedes it (#50) | Raise the score of the following capitalized token or gazetteer hit; drop a common-word name inside a fixed expression |

Layers 3 and 4 are implemented in [`core/recognizers/gazetteer.py`](../../src/nona/core/recognizers/gazetteer.py) (S3, #37): words are compared by canonical token (so one entry covers `Mohamed`/`Med`/`محمد`), names extend into *runs* (`Ahmed Ben Salem`, `Ahmed Karoui`), strong cues (`Mme`, `Dr`, `sidi`, `esmou`) and weak ones (`si`, greetings) set the score, and cities are LOCATION spans. The score table is in the module docstring.

**Tunisian phone numbers** follow the national numbering plan as libphonenumber encodes it: 8 digits, no trunk `0`, written `XX XXX XXX`, country code `+216` or `00216`.
- **Mobile:** `2x`, `5x`, `9x`, `40`–`48`, and a few `3x` ranges.
- **Fixed:** `7x` and `30`–`32`.
- **Fax:** a fax line is an ordinary fixed line, so a fax number is masked like any phone. Only the context (`Fax :`, `فاكس`) says it's a fax.
- **Service numbers are skipped:** toll-free `8010…`, shared cost `8110…`/`8210…` and premium rate `88…` identify a company, not a person (`include_service_numbers=True` masks them anyway).
- **Order numbers aren't phones.** An 8-digit order number is often a valid mobile. An **unbroken** run of digits in national format right after an order cue (`commande`, `réf`, `order`, `facture`, `الطلبية`…, with only `n°`, `#`, `:`, `.` in between, on the same line) gets a score below the threshold. Grouped digits (`22 123 456`) are a phone habit and keep their score, and `suivi`/`colis`/`dossier`/`ticket` aren't cues, since they introduce contact numbers too (#54). The cue must be adjacent: in `envoie la facture au 22 123 456` the number is a phone.
- **`+216 (0)71 234 567` is found.** The `(0)` is a French habit that is wrong for Tunisia, and libphonenumber rejects it, but people write it, and a miss would be a leak.

**Tricky cases to put in tests from day one:**
- Common words that are also names: `Amal` (hope), `Salam`, `Nour`, `Sabri`, `Karim` (generous), `Mabrouk` (congratulations), `Monastir`. The gazetteer only fires if a context rule or capitalization supports it. Arabic script follows the Arabizi rule (owner's decision, #50): a bare `كريم`, like a lowercase `karim`, is masked only with a cue; the accepted cost is that a bare one with nothing around it leaks. The cue and expression lists were validated by a native Darija speaker; some cues also read as ordinary words and were kept knowing it (`rajel karim`, a generous man; `chouft amal`, I saw hope), since a leak costs more than over-masking.
- Phone formats: `+216 22 123 456`, `0021622123456`, `22.123.456`, `٢٢١٢٣٤٥٦` (Eastern Arabic digits, so normalize the digits first).
- Names split by Arabic clitics: `لسامي` = `ل` + `سامي` ("to Sami"). Strip up to two prefix clitics (`و ف ب ل ك`; `للطرابلسي` = `ل` + `الطرابلسي`) on gazetteer misses, for names and for cities (#54).

**v0.2+ lever:** fine-tune GLiNER on synthetic Darija/Arabizi data. Full fine-tuning is feasible (a DeBERTa-sized encoder); QLoRA experience transfers. Only do it once the benchmark shows where layer 2 fails.

## B. Entity linking (consistency)

**Goal:** `Ahmed Ben Salem`, `Ahmed`, `M. Ben Salem`, `ahmed.bs@gmail.com` → one entity, `PERSON_1` (and `EMAIL_1` linked to it, for display).

**Algorithm (deterministic, conservative):**
1. Canonicalize each PERSON mention: strip honorifics, normalize case, diacritics and Arabizi, and map known spelling variants (`Mohamed≈Mohammed≈Med`). Produce a token set. Name particles are glued to the next word (`Ben Salem`, `Ben-Salem`, `Bensalem` → `bensalem`), and common Arabic-script names map to their Latin form (`سامي` → `sami`). Implemented in [`core/canonical.py`](../../src/nona/core/canonical.py).
2. Process messages **causally** ([ADR-0004](../adr/0004-causal-entity-linking.md)): message *i* is linked using only itself and earlier messages, and earlier entities are frozen (never merged, split or renumbered).
3. Before linking, **propagate forward**: mask every occurrence in message *i* of a surface form already linked to an earlier entity. This re-catches names in restored assistant turns that the client sends back.
4. A mention is *compatible* with an entity if their token sets are a **subset or superset** of each other. Exactly one compatible entity → join it, absorbing any new tokens (`Ahmed` then `Ahmed Ben Salem` → both `PERSON_1`). None → new entity.
5. Two or more compatible (`Ahmed` when both `Ahmed Ben Salem` and `Ahmed Karoui` exist) → **ambiguous**: give it its own placeholder rather than guess, and reuse it for the same ambiguous form later.
6. Emails and handles link to a person when the local part decomposes into that person's tokens or initials (`ahmed.bs`, `abensalem`, `a.bensalem`). Implemented in #39 (`canonical.handle_matches`, `Linker.owner`):
   - a part may be a token, a spelling variant (`med`), a surname without its particle (`salem`, only for a surname actually written with one: `Elyes` is not `el` + `yes`), or an initial (`a`, `bs`), each token used at most once and in any order. At least one part must be written in full. Separators, a `+tag` and runs of digits (`sami92`, `92sami`) are ignored, while a single leading Arabizi digit is read (`7amza`);
   - the address may say more than the known name, as linking allows a superset. Separated pieces that aren't the person's are allowed if the rest covers every token: `wassim.ferchichi` fits someone known as `Wassim`, but `sami.jlassi` doesn't fit `Sami Trabelsi`. An exact spelling beats a superset. A superset whose extra piece names another person of the conversation gets no owner (`sami_ahmed` with `Sami` and `Ahmed Karoui`). At most 6 pieces are searched that way, so no address can make it slow;
   - exactly one candidate person, never an ambiguous one, or no owner. It's metadata (`Entity.owner`). It's checked after each message while the email has no owner, so an address given before the name links once the name appears, and once given it never changes;
   - on `dev`, against the gold `owner`: 8 correct, 0 wrong, 2 missed by design (`o.ayari` is only an initial of `Olfa`, and `bilelbenromdhane` says more than `Bilel` with no separator). A test keeps it at zero wrong. Handles have no recognizer yet; the matcher takes any handle.
7. Cross-script: `سامي` ↔ `Sami` through a small transliteration table plus the gazetteer's paired spellings.

**Why conservative:** a wrong *merge* tells the LLM that two people are one person, which corrupts the answer. A wrong *split* only costs some utility. Neither leaks PII, so we optimize for utility without risking the privacy goal.

## C. Placeholder format

See [ADR-0001](../adr/0001-placeholder-format.md). Summary: start with `PERSON_1`-style typed tokens and benchmark realistic fake names as an alternative. French grammatical gender (`il/elle`, `arrivé/arrivée`) is the known weakness of typed tokens. Measure it, don't guess.

## D. Streaming restoration

**Problem:** tokens split placeholders arbitrarily: `"PER" | "SON_" | "1 est"`. Models also mangle them: `Person_1`, `PERSON 1`, `PERSON_1's`, `**PERSON_1**`.

**Finite-state machine:**
- Keep a buffer. After each chunk, find the longest suffix of the buffer that is a prefix of some *issued* placeholder pattern (the case-insensitive regex `(PERSON|PHONE|…)[ _]?\d+`).
- Emit everything before that suffix, after restoring complete matches. Hold back the suffix (≤ 19 chars: `ORGANIZATION`, a separator, 6 digits).
- A finished placeholder waits for the next character too: a digit would extend its number, a letter would fail the
  name boundary, and characters normalization drops, combining marks and joiners can still change the boundary, so
  it is held while only those follow it. Letters that normalize to nothing (`ﹷ`) count as such characters too:
  the normalized view, where multi-word values are checked, doesn't show them. Sent text is kept as left context
  (322 characters), so `لPERSON_1` is judged as in the whole text. Any placeholder next to a run of more than 256
  such characters (on the left, before a name, up to two proclitics count too: `strict_at` walks over two) is left
  as written, whatever its type, even where the run wouldn't change the decision (an e-mail): the stream never
  buffers or rescans the run, so its time stays linear, and it never writes a value there (the user's choice,
  #130). Built in #130
  (`StreamRestorer`).
- On stream end (or a `finish_reason` chunk), flush and restore.
- Only restore numbers that were issued: if the model invents `PERSON_9`, leave it as is and count `nona_restore_unknown_total`.
  Unknown means a type present in the mapping with a number that wasn't issued; both restorers count it
  (`restore_counted`, `StreamRestorer.unknown`), so `EMAIL_3` with no e-mail issued isn't looked for.
- Chunk boundaries in the output stream can change, but the concatenated text is identical. Property test: for any random split of an output string, `concat(feed(chunks)) + flush() == restore(full)`, and the unknown counts are always equal. The one difference: next to a run over the cap (above), the text keeps the placeholder as written.

**Metric:** *restoration failure rate*, the share of placeholders still visible to the end user. It is reported in the benchmark.

## E. Tool calls

- **Down (LLM → client):** `tool_calls[].function.arguments` streams as JSON fragments. Streaming doesn't restore them fragment by fragment: the fragments are held, sent as empty strings, until the call ends (its choice's `finish_reason`, or the end of the stream). The whole arguments are then restored by the non-streaming code and sent as one fragment, so they are byte-identical to a non-streaming answer. Restored values are JSON-escaped (a name containing `"` must not break the JSON). The cost: a client that shows arguments live sees them at the end of the call (#131).
- **Up (client → LLM):** `role: tool` messages are anonymized like any other text. If the content is JSON, walk only its string values.
- **Agent loops:** the agent executes `send_sms(to="PHONE_1")`? No: the client always receives restored arguments, so tools run on real data and the LLM only ever sees placeholders.

## F. Benchmark methodology

This is the most important deliverable after the proxy itself, so the method has to hold up.

![Benchmark harness](../diagrams/nona-benchmark.svg)

**Dataset (`bench/data`, all synthetic):**
- **Templated generation with gold labels by construction**: templates (written by hand, in each language and mix) with typed slots, filled from fake-value generators (Faker `fr_FR`/`ar`, plus Tunisian name, city, phone and CIN generators). The labels are exact because the generator inserted the entities.
- **Free-form generation**: an LLM writes realistic WhatsApp-style messages around supplied fake entities. A human checks every message and fixes the labels where the model paraphrased.
- **A hand-written hard set** (~50 messages): names that are common words, Eastern Arabic digits, clitics, Arabizi variants.
- Split: `dev` (tune thresholds here) and `test` (**frozen**, hash in the repo, never used for tuning). Publish `DATASHEET.md` (how it was made, its limits, and that it is synthetic).
- v0.1 target: 300+ messages, balanced across FR / EN / AR / Darija-Arabizi / mixed.

**Metrics:**

| Metric | Definition |
|---|---|
| **Leak rate** (headline) | Share of gold PII entities whose value, or any normalized variant of it, appears in the **payload actually sent upstream** |
| Partial leak rate | Share where some token of the value leaks (e.g. the surname) |
| Over-masking rate | Share of non-PII tokens that were replaced (this degrades utility) |
| Utility loss | Answer quality, raw vs through Nona, on 3 tasks: (1) extract the appointment {who, when, phone}, scored exactly against gold, (2) draft a reply, scored by an LLM judge comparing pairs with positions swapped, (3) summarize. Reported with 95% bootstrap confidence intervals |
| Re-sent assistant turns | Leak rate on restored answers the client sends back (ADR-0004) |
| Wrong merge / wrong split / ambiguity | Linking consistency over the mentions that got a placeholder: two gold entities under one placeholder, one entity under several, an extra placeholder for a later mention (05 §6, ADR-0004) |
| Restoration failure rate | Placeholders the end user still sees, over the placeholders the model wrote that refer to one issued in that request (deep dive D, #132). Both are found with a wider matcher than the restorer's: an issued type's name in any case with no Latin letter (accented ones too) or digit just before it, the restorer's own left boundary (its own `_` may be written `-` or a space: `ip-address 2`; `لPerson_1` and `سميرPerson_1` are, `smartphone 2` and `téléphone 2` aren't, #140), or glued to a letter or digit when written in upper case exactly as issued (`MonsieurPERSON_1`), then up to two non-alphanumeric characters, then the number, in any Unicode digits (`PERSON_1`, `Person #1`, `PERSON_１`). Issued means held by the request's own mapping: a placeholder the user typed is reserved, never issued. Prose that looks like a placeholder (`the second person, 2 …`) can still match when that number was issued, and a restored value that itself looks like an issued placeholder (an e-mail starting `person1`) is counted as seen: both push the rate up, so it is an upper bound. Misses are split into restorable spellings (at a boundary the restorer refuses) and other spellings. Placeholders with a number never issued are counted apart, not as failures. Only issued types are matched: an `EMAIL_1` when no e-mail was issued isn't counted. Each answer is replayed as JSON and as a stream cut inside its placeholders: the texts must match, so stream mismatches must be 0. Coverage (answers used / recorded / conversations, stale ids) is printed beside it. `identity` and the library systems report n/a |
| Overhead | p50/p95 latency added |

**The answers behind the restoration rate:** the model's answers are recorded once, not asked for at each run. Claude agents in a session answer the last request that ends with a user turn of each dev conversation, as anonymized text only, with the instructions in `bench/data/answers/PROMPT.md`. They are recorded against `nona-ner`, the shipping configuration. Each answer carries the fingerprint of the messages it answers, so `nona` uses the ones that still match and an answer whose request changed shows as stale. Nothing in this calls an API. `test` answers wait for S7's published run: recording them would mean running `nona-ner` on the frozen split first.

**Utility loss, task 1 as built (#155, #157, #159):** a dedicated set in `bench/data/extraction/` (templated, gold by construction; [DATASHEET](../../bench/data/DATASHEET.md#extraction-set)). Each request is a system message with the task instruction, the same for every system, then the conversation as the system under test sends it. Through the proxy (`nona-ner`) the whole request goes through Nona, the instruction included; a baseline (`presidio-fr`, `llmguard`) anonymizes the conversation's turns, as an application calling it would. What is scored is what the user sees: the proxy's restored answer, LLM Guard's answer after its own `Deanonymize`, Presidio's answer as is (its default anonymizer can't be reversed). The first JSON object in it is scored field by field after normalization (case, Latin accents, spacing; the minute; the phone in E.164), and the **loss** is accuracy(raw) − accuracy(system), with a 95% interval from a paired bootstrap over conversations (10,000 resamples, seed 20261207). Answers are recorded once per system by Claude agents, one agent per system's file, and checked by fingerprint at scoring time: a stale or missing answer stops the score. `python -m nona.bench.extraction score` writes `results/extraction-<split>.json` with the commit, each system's versions and the answer authors. On `dev` (60, not the comparison), all three fields right: raw 100%, `nona-ner` 100% (loss 0.0 points, [0.0, 0.0]), `llmguard` 93.3% (6.7, [1.7, 13.3]), `presidio-fr` 0% (it masks every phone for good). The first `dev` run found `nona-ner` masking *user*, *who* and *person* in the instruction and a Darija clock hour (98.3%, its one miss the hour); #158 fixed both, and its answers were recorded again.

**Baselines, fairly configured:**
- Presidio, default (English) **and** with a French spaCy model plus additions for this data, so it gets its best reasonable setup: Tunisia among the phone regions, the credit-card recognizer (shipped for English only) and a Tunisian RIB pattern; IBAN is already recognized. No Tunisian ID card (CIN) recognizer: Presidio has none. Each reads the whole dataset in its one language, without the gold language labels (#145).
- LLM Guard `Anonymize` scanner, default settings (English; its model at the revision LLM Guard pins), in its own environment because it pins transformers 4 ([bench/llmguard](../../bench/llmguard/README.md), #146).
- Every configuration lives in `bench/systems/*.py`. Anyone can rerun it with `nona bench`.

**Reporting rules (NFR-11):** results broken down by language and entity type, failures shown next to wins, model revisions and dataset hash printed in the table footer. **No headline number goes in the README before the test split has been run once, cleanly.**

## G. Keeping Nona itself from leaking

- Structured logging with an **allowlist** of fields (request id, counts, timings). Bodies are never logged.
- CI test: `tests/proxy/test_fr19.py` (mock upstream, `DEBUG` logging) greps every log line for every gold PII value; any hit fails the build. `tests/e2e` repeats the check by hand against the real `nona serve` and a local model.
- Exceptions: a custom handler strips request payloads from tracebacks.
- Be honest about the limits: Python cannot reliably zero memory, and the mapping lives in RAM until garbage collection. Documented in the threat model.
