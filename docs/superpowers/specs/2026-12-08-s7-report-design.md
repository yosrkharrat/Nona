# S7 step 4: report.py and the published run (design)

Status: draft for approval, 2026-12-08 (after a builder check). Tracking issue #23, build plan 06 §S7, deep dive 04 §F (reporting
rules), NFR-11 (honesty).

## 1. Intent

Everything S1–S7 measured ends in **one comparison table**, built by `report.py` from **one clean run on the
frozen `test` split**, run once (06 §2, NFR-11). This is the number a reader of the repository sees first: it has
to be reproducible, impossible to edit by hand, and honest about what it doesn't show.

## 2. Goals, non-goals, anti-goals

**Goals**
- The `test` answers recorded right before the run, by Claude agents as on dev: restoration answers (one per
  conversation, to its last request ending on a user turn, through `nona-ner`) and extraction answers (90
  conversations × raw, `nona-ner`, `presidio-fr`, `llmguard`).
- One published run: `nona bench` on `test` for every system, the extraction score on `test`, and the load test,
  all from **one clean commit**. Its JSON files are committed to `results/published/` as evidence.
- `report.py` renders, from those files only:
  - **`README.md`**: a block between markers holding the headline table (the user's pick, 2026-12-08, option A)
    and its footer;
  - **`results/README.md`**: the full page.
- A test that fails when the README block isn't exactly what `report.py` renders from `results/published/`.
- A dev rehearsal of the whole chain before the `test` run, shown to the user, not committed.

**Non-goals**
- New metrics, new systems, or new answers for systems that had none on dev (`nona` and `presidio` get no
  extraction answers: "not measured").
- The LLM-judge utility tasks (after v0.1).
- Fixing anything the `test` run reveals before publishing it. Findings become issues; the published numbers stay.

**Anti-goals**
- **Running `test` twice**, or tuning anything after seeing a `test` number. **A step that wrote its result
  file is final**, whatever its numbers say (stream mismatches, load errors, a bad rate: findings, published).
  Only a step that wrote nothing (a crash, a refusal such as a stale answer or another commit's input) is redone,
  from the same commit, after fixing the cause outside `src/` and `bench/` or recording the answer it lacked; the
  hand-written README prose and the commit message say so.
- A headline number in the README that isn't in a committed result file.
- A table that hides failures: every rate shows its counts, every n/a says why.

## 3. Facts this design rests on

- `nona bench` writes `<out>/<split>-<system>.json` (`runner.summary`): `leak_rate`, `held_out_person_leak_rate`,
  `over_masking.tokens`, `restoration` (`failure_rate`, coverage, stale), `leak_rate_by_language_and_type`,
  `linking`, `dataset.sha256`, `commit`, `versions`. Per-mention files go to `<out>/raw/`.
- `python -m nona.bench.extraction score` writes `<out>/extraction-<split>.json`: per system, accuracy per field
  and `loss.all` with `low`/`high` (95% paired bootstrap), `commit`, data `sha256`.
- `python -m nona.bench.load` writes `<out>/load-<date>.json`: per target × clients, latency, overhead, errors;
  `meta.commit`, machine, k6, script digests.
- `nona bench` and the extraction CLI refuse the frozen split without `--published`. **`python -m
  nona.bench.answers` refuses the frozen split outright** (no `--published` yet): it needs one (#23).
- `checkout_commit()` is `<sha>+dirty` when `src/` or `bench/` differ from HEAD.
- Recording answers for `test` means running `nona-ner` on `test` first (its anonymized requests are what the
  agents answer). That is part of the published run, not a peek: nothing is scored then.

## 4. Design

### 4.1 The headline table (in `README.md`)

Rows, in this order: No protection (`identity`), **Nona** (`nona-ner`, as shipped), Nona without NER (`nona`),
Presidio as shipped (`presidio`), Presidio French, tuned (`presidio-fr`), LLM Guard defaults (`llmguard`).

| Column | Source |
|---|---|
| Leak rate | `leak_rate`: rate and hits/total (direct identifiers, 05 §4) |
| Held-out names | `held_out_person_leak_rate` |
| Over-masking | `over_masking.tokens` |
| Utility loss [95% CI] | extraction `loss.all`, points; `baseline` for raw; "not measured" where no answers |
| Restoration failures | `restoration.failure_rate` (nona, nona-ner); n/a for the others. `nona`'s is over the answers whose request matches the one they were recorded on (as on dev: 153 of 277), with that count in a footnote |
| Overhead p50 / p95 | load test, 1 client, `nona` and `nona-ner`; n/a for the baselines (libraries, not proxies) |

Every n/a and "not measured" has a footnote saying why. Under the table: a link to the full page, and a footer:
commit, `test` dataset sha256, model revisions, baseline versions, machine and k6 version (from the files).

The prose around the block (limits: reduces exposure, no anonymity guarantee; the main known failure modes,
linked to open issues; the threat model link) is hand-written in `README.md`, outside the markers.

### 4.2 The full page (`results/README.md`, generated whole)

- The headline table again.
- Leak rate by language × entity type, per system.
- Partial, obfuscated, deleted, LOCATION/ORGANIZATION and re-sent assistant-turn leak rates.
- Over-masking: tokens and distractors.
- Linking (wrong merge, wrong split, ambiguity), all types and PERSON.
- Restoration: failure rate, misses by spelling, unknown placeholders, stream mismatches, coverage, answer
  authors.
- Utility: accuracy per field per system and loss per field with intervals.
- Load: the whole table (3 targets × 1/8/32 clients), errors included, with what the traffic is.
- Provenance: every file's commit, dataset hashes, versions, answer authors, machine.

### 4.3 `report.py`

- `src/nona/bench/report.py`, run as `python -m nona.bench.report [--results results/published] [--readme
  README.md] [--page results/README.md] [--check]`.
- Pure rendering: `render_headline(files) -> str`, `render_page(files) -> str`; I/O only in `main`.
- **Checks before rendering, any failure stops it with a message:** every expected file present (6 bench systems,
  extraction, load); all on split `test` (bench, extraction); **one commit across all files, without `+dirty`**;
  one `test` dataset sha256 across the bench files; restoration coverage complete for `nona-ner` (no stale,
  used = recorded = conversations), and for `nona` at least one answer used (answers are recorded against
  `nona-ner`'s requests, so `nona` uses those its own requests match; no second answer set); extraction holds the
  4 systems.
- **Not refused, shown:** stream mismatches, load errors, any rate. They are results (§2 anti-goals).
- `--split dev --results DIR` renders a rehearsal with the same checks except the split (the rehearsal).
- Writes the README block between `<!-- nona:results:start -->` and `<!-- nona:results:end -->`, everything else
  in `README.md` untouched; refuses if the markers are missing or repeated. `--check` writes nothing and exits 1
  if either file differs from what it would render.
- A test runs `--check` against the committed `results/published/` once it exists (skipped, with a reason, before).

### 4.4 Answers for `test`

- `python -m nona.bench.answers export|import --published` on `test` (new flag, same rule as the other CLIs:
  required for a frozen split, refused otherwise unchanged).
- Restoration: export `nona-ner`'s requests for `test`, split into files, one Claude agent per file with
  `bench/data/answers/PROMPT.md`, import with the author line used on dev; answers committed to
  `bench/data/answers/test.jsonl`.
- Extraction: `export --split test --published` for the 4 systems, one agent per system's file (as on dev),
  import, committed under `bench/data/extraction/answers/test/`.
- Agents answer anonymized text only; nothing calls an API; no `test` number is computed while recording.

### 4.5 The published run

1. A clean checkout of `main` at the commit that holds the `test` answers and `report.py` (`git status` clean
   for `src/` and `bench/`).
2. Quiet machine (one heavy process at a time; no other server).
3. `nona bench --split test --published --systems identity,nona,nona-ner,presidio,presidio-fr,llmguard --out
   results/published` (LLM Guard through its environment).
4. `python -m nona.bench.extraction score --split test --published --out results/published`.
5. `python -m nona.bench.load --out results/published`.
6. `python -m nona.bench.report` renders both files; review; commit `results/published/*.json`, `README.md`,
   `results/README.md` (raw per-mention files stay ignored).
7. 06 gets the S7 row with the headline, #23 is closed, README roadmap ticks S7.

### 4.6 The dev rehearsal

Steps 3–6 on `dev` into a scratch folder (dev answers exist already), rendered with `--split dev`, shown to the
user before any `test` answer is recorded. Nothing from it is committed.

## 5. Approaches

1. **`report.py` as a pure renderer of committed result files, with a check test (picked).** Reproducible,
   reviewable, and the README can't drift from the evidence.
2. A templating library (Jinja): a dependency for a few tables.
3. Tables printed by each tool and pasted into the README: not reproducible, can drift.

Where the results go: **a short block in `README.md` plus a generated `results/README.md` (user's pick, A)** over
everything in `README.md` (too long for a landing page).

## 6. Left to the builder

- Markdown layout details of the full page, number formatting (one decimal for rates and milliseconds: the load
  file already rounds to 0.1 ms), footnote wording.
- How the `test` export is split across agents (file size), within the dev precedent.
- Whether `.gitignore` gets `results/**/raw/` or the run writes raw files elsewhere.
