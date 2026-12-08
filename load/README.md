# Load test (NFR-15)

How much time Nona adds to a request, and how many requests per second it serves, at 1, 8 and 32 concurrent
clients. [k6](https://k6.io) sends the requests; `python -m nona.bench.load` sets up everything around it.
Design: [docs/superpowers/specs/2026-12-08-s7-load-design.md](../docs/superpowers/specs/2026-12-08-s7-load-design.md).

## Run it

```sh
uv sync --extra ner && uv run nona models pull     # once; nona-ner needs the model
uv run python -m nona.bench.load                    # ~minutes; results/load-<date>.json and a table
uv run python -m nona.bench.load --smoke            # 20 requests, no model; what CI runs
```

Options: `--targets direct,nona,nona-ner`, `--clients 1,8,32`, `--chats 64` (a multiple of every client
count), `--seed`, `--out`, `--k6 PATH` (your own k6; recorded as such, no checksum check). Run nothing else heavy
at the same time: the numbers are this machine's, with k6 on it too.

## What runs

Three **targets**, each at each client count, one run at a time:

| Target | Path |
|---|---|
| `direct` | k6 → mock upstream (the baseline) |
| `nona` | k6 → `nona serve` with `detection.ner: disabled` → mock |
| `nona-ner` | k6 → `nona serve` with the NER model → mock |

`nona serve` runs with its default settings (only the upstream and `detection.ner` are set), and a fresh process
starts for each run, so each run begins with an empty detection cache. The mock answers at once.

## The traffic: real chat

- **64 chats of 10 user messages**, rendered at run time from the dev templates of the benchmark generator
  (never the frozen `test` split or its templates), with a fixed seed. No user message appears twice in a run:
  templates with a user turn that is the same in every render are left out, and a conversation that would
  repeat a message is drawn again. The results list the templates used.
- Each client takes whole chats (64 at 1 client, 8 at 8, 2 at 32) and sends a chat's messages one after
  another, each request carrying the chat's history.
- **Replies come from the mock**, which quotes the last message it got (`Noted: «…»`). Through Nona it sees
  placeholders and Nona restores them, so the client gets its own words back, as from a model that repeats a
  name. The client keeps that reply in its history.
- So every request after a chat's first holds **two messages new to Nona**, the previous reply and the new user
  message; the rest of the history is already in the detection cache. That is how a chat app uses Nona.
- After a failed request, the user message stays in the history without a reply, as a chat app would show it.
- Before k6 starts, a separate warm-up chat sends 3 requests. They are not measured.

## What the numbers mean

- **rps**: successful requests per second over the run.
- **p50 / p95**: latency of successful (200) requests, as k6 measures it.
- **overhead p50 / p95**: the target's percentile minus the `direct` percentile at the same client count. A
  difference of percentiles, not a percentile of differences.
- **server overhead** (in the JSON): Nona's own `X-Nona-Overhead-Ms` header, upstream excluded, in whole
  milliseconds. A cross-check.
- **errors**: failed requests by status. With the model at 32 clients, many requests are expected to fail
  closed with `504 nona_detector_timeout`: 4 detections run at once and the 2 s deadline includes the wait for
  one. They are reported, not hidden, and the settings are not raised to avoid them.
- After each run, k6 must have sent every request of the chats and the mock's count must equal the successful
  requests, or the measurement stops: a k6 client that dies partway still exits 0.

The messages are short (median ~65 characters). NFR-6's target is for one 300-token message; this test doesn't
check it.

## The k6 binary

k6 v2.4.0 is downloaded from its GitHub release on first use, checked against [`k6.sha256`](k6.sha256) (the
release's own checksums, `macos-arm64` and `linux-amd64`) before anything is extracted, and kept in
`~/.cache/nona/k6/2.4.0/` (~60 MB). Delete that folder to reclaim the space. Other platforms: install k6 and pass
`--k6 PATH`. k6 is AGPL-3.0 and is not distributed with Nona ([THIRD_PARTY.md](../THIRD_PARTY.md)).

`script.js` is the k6 script; the driver, the mock and the chat builder are in `src/nona/bench/load/`.
