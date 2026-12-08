# S7: k6 load test (design)

Status: draft for approval, 2026-12-08 (after a builder check; the user's answers folded in). Tracking issue #23, build plan 06 §S7, NFR-15, architecture 03 §§ "load/",
"Load testing".

## 1. Intent

NFR-15: throughput is *measured, not assumed*. A k6 load test reports **p50/p95 overhead and requests per second
at 1, 8 and 32 concurrent clients against a mock upstream**. The numbers go in the README table next to the
leak, over-masking and utility numbers (step 4, `report.py`), so a reader can see what Nona costs in time, not
only in detection quality.

The traffic is **real chat** (the user's pick, "B"): each client walks a conversation turn by turn. Every request
carries the whole history (stateless mode, ADR-0002). The detection cache works per message, for every role, so
the history Nona already saw is a cache hit, and **two messages are new** in each request after the first: the
user's new turn and the model's previous reply, which Nona restored but never detected. That is how a chat client
uses Nona (the user's pick, 2026-12-08, over putting a fixed mock reply in the history, which would always hit
the cache and halve the NER work).

## 2. Goals, non-goals, anti-goals

**Goals**
- One command, `python -m nona.bench.load`, runs the whole measurement on the laptop and writes one results file.
- Two proxy configurations, `detection.ner: disabled` and `required`, each at 1, 8 and 32 clients, plus the same
  traffic sent straight to the mock (the baseline the overhead is measured against).
- Per run: requests per second, p50/p95 latency, p50/p95 overhead, error rate by status code.
- The k6 binary is downloaded once and checked against a committed sha256 (user-approved, 2026-12-05).
- A small smoke run in CI so the script and the driver don't rot. CI never produces published numbers.

**Non-goals**
- Streaming (`stream: true`) and time-to-first-token overhead. `nona_stream_ttft_overhead_seconds` already
  exists in `/metrics`; a streamed load scenario can follow v0.1.
- Checking NFR-6's "300-token message" latency target. The load chats have short messages (dev templates,
  ~54 characters a turn); NFR-6 is a separate, single-request measurement. The README states the message sizes
  the load numbers were measured with.
- Tuning the proxy (`max_detections`, `detector_timeout_ms`, uvicorn workers) to look better. Defaults only.
- A real upstream or a real model answer. The mock answers at once; the network to a real provider is not Nona's
  cost.

**Anti-goals** (a failure even if it runs)
- **Numbers that time the cache.** If a "new" message was already seen in the run, it is a cache hit and the NER
  numbers flatter Nona. No user message may be sent twice in a run, and every reply is new (§4.1).
- **Hidden failures.** Under NER at 32 clients **most requests will likely fail closed with 504**: 4 detection
  slots, a 2 s deadline that includes the wait for a slot, ~200 ms per message detected, two new messages per
  request, so ~2.8 s of queue. That is a true finding about the default settings. Errors are reported as a rate
  next to the latency, never dropped silently and never avoided by raising the deadline or the slots.
- Anything from the frozen `test` split or the test templates (`tn3`, `ar3` pools) in the load traffic.
- A second server or a second heavy process left running after the command ends (16 GB laptop, one heavy
  process at a time, 06 "Hardware").

## 3. Constraints and facts this design rests on

- `nona.core.cache.DetectionCache`: per-message spans under `sha256(fingerprint + text)`, 4096 entries, 1 h TTL,
  created in `nona.config.build`, not configurable from `nona.yaml`.
- `nona.proxy.chat.anonymize`: detection in a worker thread, `max_detections = 4` slots, deadline
  `detector_timeout_ms = 2000` covering the wait for a slot; timeout → 504 `nona_detector_timeout`.
- `X-Nona-Overhead-Ms`: server-measured, from after the upload to the response, upstream excluded, **rounded to
  whole milliseconds** (too coarse alone for NER-disabled runs, where the overhead is a few ms).
- The cache key is the message text alone (plus the recognizer fingerprint), whatever its role
  (`Nona._spans`, `src/nona/core/pipeline.py`). The same text in two chats is a hit.
- `bench/data/dev.jsonl`: 277 conversations, 422 user turns, median one user turn per conversation. Too few and
  too short for real-chat traffic that never repeats a message, hence generated chats (§4.1).
- Rendered dev templates repeat themselves: 7 user turns in 5 templates have no slot at all ("Ramdhan karim
  lkol!"), many vary only through a small pool (`{p1.first}`, a `~word`); about 24% of rendered user turns and
  30–40% of assistant turns repeat an earlier render (builder check, 2026-12-08). Asking that no turn repeat
  across 200 renders of a template leaves 39 of 90 templates, all single-turn with **no assistant turn**, so
  generated conversations can't supply the replies. Leaving out only the 16 templates with a fixed user turn
  and redrawing a conversation that would repeat a user message already in the run gives 640 distinct user
  messages from the other 74 with 33 redraws (median 64 characters).
- `nona.bench.generate.generate(count, seed, prefix, templates)` renders conversations from hand-written
  templates with fresh synthetic values from a seeded RNG. Template sets: v0 (`TEMPLATES`), `multi-turn`,
  `dev-s4` (dev) and `test` (frozen split only).
- k6: latest stable at writing is **v2.4.0** (2026-11-12, older than the project's two-week rule for new
  dependencies). Release assets include `macos-arm64.zip`, `linux-amd64.tar.gz` and `k6-v2.4.0-checksums.txt`.

## 4. Design

### 4.1 Load chats

The user's picks (2026-12-08): every message is new to the proxy (over keeping repeats and reporting their
share), and the history carries the model's replies, new to the proxy (over a fixed reply that always hits the
cache). Built like this:

- **User messages**, generated at run time, not committed: rendered with `nona.bench.generate` from the **dev
  template sets only** (v0, `multi-turn`, `dev-s4`; never `test`), fixed default seed (`--seed`, recorded).
  - Templates with a **fixed user turn** (the same text in every render, e.g. "Ramdhan karim lkol!") are left
    out; the driver finds them by rendering each template a few times. 16 of 90 today; the results list the
    templates used.
  - Conversations are rendered in shuffled template order; a conversation with a user message already taken in
    this run is **redrawn** (a fresh render), never cut. Only its user turns are kept, in order.
- **Chats**: the user messages are dealt out in order, **10 per chat**, so every chat is 10 requests. **64 chats
  per run** (640 requests; `--chats`, a multiple of 32 for a full run), the same 64 for every target and client
  count. Clients take whole chats: 64 each at 1 client, 8 at 8, 2 at 32, so no client starts in the middle of a
  chat.
- **Replies come from the mock, as in a real chat.** The mock answers each request with a short reply that quotes
  the last message it received (e.g. `Noted: «<text>»`, wording the builder's). Through Nona, the mock sees
  placeholders and quotes them; Nona restores them, and the client gets the original values back. The k6 client
  **appends the reply it received** to its history before the next user message, as a chat client does. Each
  reply quotes a user message seen nowhere else in the run, so every reply is new to the proxy, carries the same
  personal data as the message it answers, and is detected once when re-sent. The templates' generated
  assistant turns are not used.
- So each request after a chat's first is `[u1, r1, u2, r2, …, uk]`: two new messages (`r(k-1)`, `uk`), the rest
  cache hits. `model: "load"`, no `stream`.
- **Guard**: before the run, the driver checks that no user message appears twice in the run; a repeat fails it.
- Each client sends its chats' requests one after another, waiting for each answer, and carries on after an
  error (k6 `per-vu-iterations` or a loop per VU, data from a `SharedArray` of per-client chats).

### 4.2 Runs

For each target and each client count (1, 8, 32), one **run**:

| Target | What it measures |
|---|---|
| `direct` | k6 → mock. The baseline: k6, the loopback and the mock's own cost. |
| `nona` | k6 → `nona serve` (`detection.ner: disabled`) → mock. |
| `nona-ner` | k6 → `nona serve` (`detection.ner: required`) → mock. |

- **A fresh proxy process per run**, so each run starts with an empty cache and nothing left over from the last
  one. The mock can stay up across runs.
- Each run sends a **fixed number of requests** (64 chats × 10), not a fixed duration, so a slow configuration
  still gets enough samples and a fast one doesn't send a million.
- **Warm-up**: before k6 starts, the driver sends a few requests from separate warm-up chats (not part of the
  run, never reused) so the model and the code paths are loaded. They are not measured.
- The same chats (same seed) for every target and client count, so the runs differ only in what is measured.
- Defaults only: `nona serve` with a generated `nona.yaml` that sets `upstream.base_url` to the mock and
  `detection.ner`; everything else as shipped. Both servers bind `127.0.0.1`, on ports the driver picks free.

### 4.3 Mock upstream

A small ASGI app (served by uvicorn, already a dependency of `nona serve`) answering `POST /v1/chat/completions`
at once with a completion (`nona.bench.restoration.completion_json`) whose text quotes the last message it
received (§4.1), and `GET /v1/models`. It
counts what it received, so the driver can check every request reached it (for `nona` runs: requests − errors).
No artificial delay.

### 4.4 Measurements

From k6's per-run summary (`--summary-export` or `handleSummary`, builder's choice):

- **Requests per second**: successful requests ÷ the run's wall time.
- **Latency p50/p95**: `http_req_duration` of successful requests (200).
- **Overhead p50/p95**: latency percentile of the `nona`/`nona-ner` run minus the same percentile of the
  `direct` run at the same client count. Stated as such in the docs: a difference of percentiles, not a
  percentile of differences.
- **Server overhead p50/p95** (cross-check): a k6 `Trend` of `X-Nona-Overhead-Ms` over successful requests.
- **Errors**: count and rate by status code (504, 503, other), and k6 transport errors. Latency and overhead are
  over successful requests only, and say so.

### 4.5 Results

One file, `results/load-<date>.json` (`results/` is where `nona bench` writes; `results/raw/` is ignored), with:

- per run: target, clients, requests, successes, errors by code, duration, rps, p50/p95 latency, p50/p95
  overhead, p50/p95 server overhead;
- what ran (like #152): Nona's commit (dirty or not), k6 version, Python version, the NER model revision for
  `nona-ner`, the seed, request count, user-turn count and median characters per new message, and the machine:
  CPU model, core count, RAM, OS;
- a printed table on stdout, like `nona bench`.

`report.py` (step 4) reads this file; its README section names the machine and says the k6 client ran on the same
machine as the proxy and the mock.

### 4.6 The k6 binary

- `load/k6.sha256`: the pinned version and the sha256 of the release archive for each supported platform
  (`macos-arm64`, `linux-amd64`; others refused with a clear message), taken from the release's checksums file.
- The driver downloads the archive from the GitHub release to `~/.cache/nona/k6/<version>/` (≈ 30 MB archive,
  ≈ 80 MB binary), checks the archive's sha256 **before** extracting, extracts only the `k6` binary, and reuses
  it on later runs (re-checking a stored digest of the binary). A mismatch deletes the download and stops.
- `--k6 PATH` uses a binary the user provides instead (version printed and recorded, no checksum claim).

### 4.7 Process and hygiene

- Servers are started as child processes and **always** stopped (normal end, error, Ctrl-C), as the e2e test
  does (`tests/e2e/test_ollama.py`). The driver refuses to start if NER is requested and the model is missing,
  with `nona serve`'s own message.
- Runs are sequential: one proxy, one k6 at a time.
- The driver prints progress per run (target, clients, n/N done is not needed; start and end lines are enough).

### 4.8 CI smoke

A `Load smoke` job on `ubuntu-latest`: `uv sync --locked`, download and verify k6 (linux-amd64) through the
driver, then `python -m nona.bench.load --smoke`: targets `direct` and `nona` (no NER, no model in this job),
1 client, 2 chats (20 requests). It fails on any error or a mock count mismatch. Numbers are not uploaded or compared.

### 4.9 Tests (pytest, in the normal suite)

- Chat building: deterministic for a seed; dev templates only (never `test`); a template with a fixed user turn
  is left out; a conversation repeating a user message is redrawn whole; exactly 10 user messages per chat; no
  user message twice in a run; the guard fails on a planted repeat; whole chats per client at 1/8/32.
- Mock reply: quotes the last message; through a real proxy app (in-process, `httpx.MockTransport` is not
  enough here, or the ASGI app directly) a placeholder quoted by the mock comes back restored.
- Mock: answers the completion shape; counts.
- k6 download: checksum match, mismatch (nothing extracted, file removed), unsupported platform, cached binary
  reused — with a local fake archive, no network.
- Summary parsing and overhead arithmetic from a recorded k6 summary fixture.
- Process cleanup on failure (a server that exits early, a k6 that fails).

## 5. Approaches

1. **Python driver + k6 script (picked).** `python -m nona.bench.load` generates the chats, starts the mock and
   `nona serve`, downloads and verifies k6, runs every run, writes the results. The k6 script stays small (read
   requests, post, record the header). Testable with pytest; structured output for `report.py`; same shape as the
   rest of `nona.bench`.
2. **Shell script around k6.** Less code, but no tests, checksum handling per platform in bash, and less
   structured output for `report.py`.
3. **A Python load tool (locust) instead of k6.** Dropped: NFR-15 and 03 name k6.

Data for real-chat traffic: **generated chats from the dev templates (picked)** over replaying `dev.jsonl`, which
has 422 user turns, mostly one per conversation: a run long enough to measure would resend them all, and every
NER request would become a cache hit.

## 6. Layout (proposal; the builder may adjust names)

- `src/nona/bench/load/`: `__main__.py` (CLI), `chats.py`, `mock.py`, `k6.py` (download, verify, run, parse),
  `results.py`.
- `load/script.js` (the k6 script), `load/k6.sha256`, `load/README.md` (how to run, what the numbers mean).
- Docs: 03 (`load/` holds the k6 script and the pin; the mock lives in `nona.bench.load`), 01 NFR-15 unchanged,
  06 §S7 and #23 ticked when merged, `THIRD_PARTY.md` (k6, AGPL-3.0, downloaded at run time, not distributed).

## 7. Left to the builder

- Exact module split, CLI flag names beyond `--chats`, `--seed`, `--smoke`, `--k6`, `--out`.
- What the history holds after a failed request (no reply to append): the builder's call, stated in
  `load/README.md`.
- The reply's wording, and the number of renders used to find fixed turns.
- `--summary-export` versus `handleSummary` for k6 output.
- Warm-up size (a handful of requests).
- Port selection and server readiness checks (`/healthz` for the proxy).
