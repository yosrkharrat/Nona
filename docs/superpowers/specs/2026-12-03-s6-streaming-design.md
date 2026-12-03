# S6: Streaming (design)

Status: draft for approval, 2026-12-03. Tracking issue #22, build plan 06 §S6, requirement FR-11, deep dives D
and E.

## 1. Intent

Today `POST /v1/chat/completions` with `stream: true` is refused with `400 nona_stream_not_supported`. Chat UIs,
agents and most SDK users stream, so the proxy isn't usable for them until this lands. S6 makes streaming work
through Nona exactly like the non-streaming path: the request is anonymized as today, the upstream streams its
answer, and the client receives the stream with every issued placeholder restored, even when the model cuts a
placeholder across chunks. A real local model does this: Ollama with `qwen2.5:0.5b` sends `PERSON`, `_`, `1` as
three separate chunks.

S6 also adds a benchmark number, the **restoration failure rate**: the share of placeholders the model wrote that
the end user still sees.

## 2. Goals, non-goals, anti-goals

**Goals**
- The official `openai` SDK streams through `nona serve` with `stream=True`, changing only `base_url` (FR-10,
  FR-11), and the text it assembles is identical to what the non-streaming path would have returned for the same
  answer: the same restored text, and tool-call arguments identical byte for byte.
- Text reaches the client as soon as it can't be part of a placeholder: the restorer holds back only what could
  still turn out to be one.
- The restoration failure rate is measured on real model answers and reported by `nona bench`.
- Time to first token added by restoration is measured (`nona_stream_ttft_overhead_seconds`, ADR-0005).
- An end-to-end test runs the real `nona serve` against a real local model server, by hand, not in CI.

**Non-goals**
- Stateful sessions, `/v1/nona/restore` (v0.2).
- The Responses API, the Anthropic Messages API, or any route other than `/v1/chat/completions`.
- Recording answers for the `test` split (see §6.4: that waits for the clean published run, S7).
- Making models mangle placeholders less (prompting the upstream). Nona restores what comes back; it doesn't
  rewrite the system prompt.

**Anti-goals** (failures even if streaming "works")
- **Writing a value where the non-streaming restorer wouldn't.** Restore only writes a value where forward
  propagation would find it again on the next request (`core/boundaries.py`, #80, #86). A streaming restorer that
  restores more eagerly would send real values back upstream unmasked in the next turn. When in doubt, the
  placeholder stays.
- Buffering the whole answer before sending anything (that is the non-streaming path with extra steps).
- Any personal value in logs, spans, metric labels or error events (FR-19, deep dive G).
- A stream that ends without a sign of failure when the upstream breaks mid-way: the client must be able to tell.

## 3. Constraints

- Core stays free of web libraries and I/O (`nona.core`), as today. The restorer is pure.
- The mapping lives only in the request's frames (ADR-0002): a streaming response keeps it until the stream ends,
  and no longer.
- The middleware observes each request with `call_next`. For a streaming response, `call_next` returns when the
  headers are ready and the body runs afterwards, so the outcome, span and log line must be decided when the
  **stream** ends, not when the headers go out (§5.5).
- The same dependency rules as before: no new runtime dependency is needed (httpx streams, Starlette has
  `StreamingResponse`).
- Ollama is installed locally (v0.40.17 in `~/.local/opt/ollama-0.40.17`, `qwen2.5:0.5b`, 962 MB). The user's cap
  is 1 GB total: no other model gets pulled.
- 16 GB of RAM: the e2e test runs with `detection.ner: disabled`, so the NER model and the Ollama model are never
  loaded at the same time.

## 4. Approaches considered

**Stream restorer**
- **A. Incremental state machine (chosen).** Keep a small window of text already sent for boundary checks, hold
  back only a tail that could still become (or still be extended into) a placeholder, send the rest. Linear in
  the answer's length. This is deep dive D.
- **B. Re-restore the whole text on every chunk and send the new stable part.** Trivially equal to the batch
  restorer, but quadratic: a 4,000-token answer streamed token by token re-runs restore (and the normalized view)
  4,000 times over a growing text. It would hurt time to first token and throughput, which NFR-6 and NFR-15
  measure. Rejected. It stays useful as the **oracle** in tests.

**Where the benchmark's answers come from** (decided by the user)
- Synthetic echoes of the placeholders in known broken forms: CI-friendly, but only tests forms someone thought
  of. Rejected as the measure; kept as unit tests.
- Answers recorded from a small Ollama model: proposed, not chosen.
- **Answers written by Claude agents in this repo's sessions, on the user's subscription (chosen).** No API key,
  no cost per token. They answer the anonymized requests once; the answers are committed and replayed by the mock
  upstream. The rate then describes Claude's answers, and the README must say so.

**End-to-end test** (decided by the user): local Ollama, `qwen2.5:0.5b`, within the 1 GB cap.

## 5. Design

The work splits into four issues, in this order (each one PR):
1. **Stream restorer** in core, with the property test (§5.1, §5.2).
2. **SSE passthrough** in the proxy, with the time-to-first-token metric and contract tests (§5.3–§5.6).
3. **Restoration failure rate** in the benchmark, including recording the dev answers (§6).
4. **e2e test** against Ollama (§7).

The docs listed in §8 change in the PR whose behaviour they describe.

### 5.1 The stream restorer (core)

`StreamRestorer` in `nona.core.pseudonymize` (next to `restore`), made by
`AnonymizedConversation.stream_restorer()` as 02 §3 already shows:

```python
restorer = conversation.stream_restorer()
for chunk in upstream:
    yield restorer.feed(chunk)
yield restorer.flush()
```

It restores **text** (content, refusals, reasoning). Tool-call arguments don't go through it (§5.3).

**The invariant**, for every text `t` and every way of cutting it into chunks `c1..cn`:

```
feed(c1) + … + feed(cn) + flush() == restore(t, mapping)
```

It is the batch restorer's rules, not new ones: only types present in the mapping, only issued numbers, names at
strict boundaries (`strict_at`), multi-word values checked on the normalized view (`_NormalizedView`,
`composes_after`). The implementation should reuse those functions rather than re-derive them.

**What it holds back** after each `feed`:
- the longest tail that is a prefix of something `placeholder_regex(types)` could still match (`PER`, `person `,
  `PHONE_12`); case-insensitive, `[ _]?`, up to 6 digits, as today;
- a **complete** match at the end of the buffer, until the next character arrives: a digit could extend the
  number (`PERSON_1` then `2`), a letter would fail the strict right boundary, a combining mark would compose with
  the value (`composes_after`, which can need several characters);
- enough of the text already sent to judge the **left** boundary of a later match (`strict_at` walks back over
  dropped characters and up to two proclitics; `LOOSE_LEFT` is a lookbehind) and to build the normalized view
  around it. This context is kept, not re-sent.

Usually the held tail is a few characters. It is bounded by the longest placeholder shape plus the boundary
look-ahead, except for runs of combining or dropped characters, which can extend it. 03 §7's "≤ 16 chars" becomes
"the longest placeholder shape plus what the boundary needs to see".

**If exactness would cost unbounded buffering** in a pathological input (say, thousands of tatweels), the builder
may cap the context, but only so that the restorer then **leaves the placeholder** (never writes a value batch
restore wouldn't), and the cap and its effect go in the docstring. That changes the invariant, so the builder
asks the user before doing it.

**Decided 2026-12-03 (#130 review):** exactness did cost that. A run of thousands of tatweels, marks or joiners
next to a placeholder made the restorer quadratic (20,000 characters: 9 to 20 s). The user chose a cap of 256:
a placeholder with more than 256 soft characters right after it, or right before it (counting, before a name, up
to two proclitics, which its boundary walks over), is left as written, whatever its type. Everywhere else the invariant holds exactly. "Soft" also covers letters that normalize
to nothing (Arabic presentation forms of a tatweel with a haraka, `ﹷ`), which the review found.

**Unknown placeholders.** Deep dive D says a placeholder-shaped token whose number wasn't issued (`PERSON_9`) stays
as is and is counted in `nona_restore_unknown_total`. Both the batch and the streaming restorer report that count
(in core as a plain number, so core stays free of metrics). The proxy adds it to the counter with a `type` label.
"Unknown" means a placeholder of a type **present in the mapping** whose number wasn't issued: what the restorer's
regex already matches (`EMAIL_3` when no e-mail was issued isn't seen, and isn't counted). Counting every type
would make the stream restorer hold back prefixes of every type (`PH…` with no phone issued) and cost time to
first token for a counter. It includes placeholders the user typed whose number wasn't issued; the docstring says
so.

**Tests.**
- Hypothesis property test of the invariant over random texts built from issued and unissued placeholders in every
  accepted spelling (`Person_1`, `PERSON 1`, `person1`, `**PERSON_1**`, `PERSON_1's`), glued letters and digits,
  Arabic text with tatweels, marks and proclitics, and random cut points, including one character per chunk and
  cuts inside every placeholder. The oracle is `restore(full)` (approach B).
- Unit tests for each held-back case above and for `flush` on an empty restorer.

### 5.2 Core API notes

- `Nona.restore(text, mapping)` keeps its signature. The count of unknown placeholders comes from a second
  function or a result object; its shape is the builder's call.
- `StreamRestorer` has no `repr` that shows held text or values (the mapping's `repr` rule applies).

### 5.3 SSE passthrough (proxy)

In `nona.proxy.chat.complete`:
- `stream: true` is accepted. Everything up to forwarding is unchanged (body limits, anonymization, dry run,
  entity headers). **Dry run with `stream: true`** still answers the JSON preview, not a stream: it shows what
  would be sent, and nothing is.
- The upstream request is sent with httpx streaming (`client.send(..., stream=True)`). `Upstream` gets a streaming
  method; transport failures before the response starts map to 502/504 as today.
- **Upstream answers that aren't a 2xx event stream** (an error status, or a 2xx with another content type, when
  an upstream ignores `stream`) are read in full and go through today's non-streaming path, restored the same way.
  Errors are still relayed after restoration.
- **A 2xx `text/event-stream`** becomes a `StreamingResponse` with media type `text/event-stream`, the relayed
  headers, `X-Nona-Entities`, and `X-Nona-Overhead-Ms` with the **request-side** overhead only (the headers go out
  before any restoring).

**Parsing and rewriting events.** The upstream body is decoded with an incremental UTF-8 decoder (a multi-byte
character can be cut between network reads) and split into SSE events on blank lines (`\n`, `\r\n` and `\r` line
endings). For each event:
- `data: [DONE]`, comments (`:`) and fields other than `data` pass through as written.
- `data:` JSON with `choices`: for each choice, keyed by its `index`:
  - every string field directly under `delta` (`content`, `refusal`, and provider extras such as `reasoning` or
    `reasoning_content`) gets its own text-mode restorer, keyed by (choice index, field);
  - `delta.tool_calls[]`: each call's `function.arguments` (or `custom.input`) fragments are **held**, keyed by
    (choice index, call `index`), and sent as empty strings meanwhile; `id`, `type` and `function.name` pass
    through at once. When the choice's `finish_reason` arrives (or the stream ends), each held call is assembled
    into a whole call and restored by the **non-streaming** code (`walker._map_tool_call` with `strict=False`, the
    same path `restore_response` uses), and the restored arguments go out as one fragment for that call, in the
    flush event. So arguments are byte-identical to the non-streaming path by construction: JSON is parsed and
    each decoded string restored (an escaped `\u0627` after `PERSON_1` is judged as the letter it is, never as a
    `\` boundary), and unparsable arguments are restored as written, exactly as today. The cost: a client that
    displays arguments live sees them at the end of the call. Clients that run tools need the whole arguments
    anyway;
  - `delta.function_call.arguments` (the legacy field) likewise;
  - `logprobs` token strings are restored one by one, without state, like the non-streaming path does with each
    token;
  - `index`, `finish_reason`, ids, `model`, `created`, `usage` and anything outside `choices` pass through.
  The event is re-serialized with its keys in the same order (`ensure_ascii=False`). An event whose restored
  strings are all empty is still sent: dropping events would change ids and cadence for no gain.
- `data:` JSON with `error` (an upstream error inside the stream): its strings restored statelessly, as the
  non-streaming path restores error bodies (they can echo the prompt).
- `data:` that isn't JSON: restored as text, statelessly.

**Flushing.** When a choice's `finish_reason` arrives, all of that choice's restorers are flushed and what they
held goes into that same event's `delta` (adding the field if the delta lacks it). At `[DONE]`, or when the stream
ends without one, anything still held is flushed into one extra event shaped like the last chunk (same `id`,
`model`, `created`, the choice `index`) sent before `[DONE]`.

### 5.4 Failures and stops during a stream

- **The upstream breaks mid-stream** (read timeout, connection reset, invalid chunking): the restorers are flushed
  (what they hold is at most a placeholder and its boundary, so flushing writes nothing unsafe), then one event
  `data: {"error": {"message": ..., "type": "server_error", "code": "nona_upstream_timeout" |
  "nona_upstream_unavailable"}}` is sent and the stream ends without `[DONE]`. The `openai` SDK raises on an
  `error` event, so the client can tell. Outcome `upstream_error`.
- **A bug in Nona while streaming** (an exception in parsing or restoring): the same error event with
  `nona_internal_error` and the fixed message, and the exception's class name only in the log. Outcome
  `internal_error`. The held text is **dropped**, not flushed (a broken restorer can't be trusted to write safely).
- **The client goes away:** the upstream response is closed, outcome `cancelled`.
- The upstream's own HTTP timeout applies to each read, as httpx does today; no new setting.

### 5.5 Telemetry for streams

- The request's outcome, span status, `nona_requests_total` and log line are decided when the stream ends, using
  the same `outcome()` rules. The narrowest way: the chat route returns a `StreamingResponse` whose body iterator
  is wrapped so a `finally` closes the record; the middleware recognizes a streaming response and leaves closing to
  it. (#128 took 16 review rounds; keep this to one place and one rule.)
- `nona_overhead_seconds` for a stream: the request-side overhead plus the time spent parsing and restoring events,
  observed when the stream ends. The log line's `overhead_ms` is the same number.
- `nona_stream_ttft_overhead_seconds`: from the arrival of the first upstream event that carries non-empty text
  (any restored field) to the moment Nona sends the first event that carries non-empty text. It includes waiting
  for the rest of a held placeholder, which is what the user feels. NFR-6's "≤ 50 ms" applies to this
  response-side delay; anonymizing the request is already covered by the first half of NFR-6.
- `nona_restore_unknown_total{type}`, from both paths.
- New stage `restore` time is summed over the stream, as `nona_stage_duration_seconds{stage="restore"}`.
- FR-19 test extended: a streamed request at DEBUG, with the leak check over logs, spans and metric labels.

### 5.6 Proxy tests

- Contract tests with respx: an SSE upstream split in hostile places (inside `data:`, inside a multi-byte
  character, inside a placeholder, one byte per read), `n=2`, tool calls with arguments streamed in fragments,
  `include_usage` chunk, an `error` event, an upstream that ignores `stream`, an error status, a mid-stream
  disconnect, and `[DONE]` missing.
- For each successful case, the text the client assembles equals the non-streaming restoration of the same
  answer, and assembled tool-call arguments are byte-identical to it, including arguments with escaped non-ASCII
  right after a placeholder (`"PERSON_1\u0627"`) and unparsable arguments.
- The `openai` SDK test, streaming, against the mock upstream.
- `nona_stream_not_supported` is removed from the error codes.

## 6. Restoration failure rate (benchmark)

### 6.1 Answers

- One answer per dev conversation, to its **last request that ends with a user turn** (the most history, so the
  most placeholders). 44 of the 277 dev conversations end with an assistant turn, which a client wouldn't ask the
  model to answer; for those, it is the request before that turn. That request is already one the benchmark sends,
  so nothing new is invented: 277 answers.
- Recorded against `nona-ner`, the shipping configuration, only. `nona` (no NER) sends another payload whenever
  NER would have found something, so few of its fingerprints match; it reports the rate on the conversations that
  do match, with its coverage beside it, and nobody records a second set. Each line carries `system` so a second
  set stays possible later.
- Stored in `bench/data/answers/dev.jsonl`, sorted by conversation id, one object per line: `id`, `fingerprint`,
  `system`, `answer`, `author` (for example `"Claude Code subagent (claude-opus-5-5), 2026-12-0x"`).
- `fingerprint`: sha256 of the `messages` array exactly as the upstream received it, serialized canonically
  (`sort_keys=True`, `ensure_ascii=False`, compact separators).
- The instructions the agents get are committed beside the answers (`bench/data/answers/PROMPT.md`), so a rerun is
  comparable: answer the last user message as a helpful assistant would, in the conversation's language, in 1 to 4
  sentences, referring to people and things as the conversation does, treating every token as ordinary text. They
  are **not** told to repeat or avoid placeholders.
- DATASHEET.md gets a section on the answers: who wrote them, when, with what instructions.

### 6.2 Recording flow

1. `python -m nona.bench.answers export --split dev --out <scratchpad>/to-answer.jsonl` runs `nona-ner` through
   the proxy and writes, for each conversation **without a current answer**, its id, fingerprint and the messages
   as sent upstream (anonymized text only).
2. Claude agents in a session (at most a handful, each with a slice) write `{id, fingerprint, answer}` lines.
3. `python -m nona.bench.answers import <files>` checks each id exists and each fingerprint is current, and merges
   them into `bench/data/answers/dev.jsonl`.

The agents only ever see anonymized synthetic text. Nothing in this flow calls an API.

### 6.3 Measuring

For `nona` and `nona-ner`, after the existing scoring, a restore pass: for each conversation whose last request
has an answer with a **matching** fingerprint, the mock upstream sends that answer back
- as a JSON completion to a non-streaming request, and
- as an SSE stream to a `stream: true` request, cut deterministically (seeded) at word boundaries **and** inside
  each placeholder the way real tokenizers do (`PERSON` | `_` | `1`).

From the text each client receives:
- **Restoration failure rate** = placeholders the end user still sees, over the placeholders the model wrote that
  refer to something issued in that request. Both are found with a **wider** matcher than the restorer's: an issued
  type's name, in any case, with `_`/`-`/space separators, followed within two non-alphanumeric characters by a
  number in ASCII or other Unicode digits (`PERSON_1`, `Person 1`, `PERSON-1`, `PERSON #1`, `PERSON_１`), whose
  type and number appear as a placeholder in the payload sent upstream. So the rate counts both the forms the
  restorer refuses on purpose (glued letters) and the near-misses it doesn't know, which is what users see. The
  JSON summary splits the misses by reason: restorable spelling at a refused boundary vs spelling the restorer
  doesn't accept, so a fix knows where to look.
- **Unknown placeholders**: placeholder-shaped tokens whose number wasn't issued, reported separately (not a
  failure of the restorer).
- **Stream mismatches**: conversations where the streamed text differs from the non-streaming text. Must be 0; a
  non-zero count is a bug and is printed loudly.
- **Coverage**: answers used / answers recorded / dev conversations, and the ids of stale answers (fingerprint no
  longer matching), so they can be re-recorded.

`identity` sends no placeholders, so it reports "n/a". The numbers go in the JSON summary and a line under the
table, with the coverage and the answers' author.

### 6.4 The test split

Recording answers for `test` means running `nona-ner` on it before the one clean published run, which 04 §F and
the `--published` guard exist to prevent. So `test` answers wait for S7's published run, and the failure rate on
`test` is reported there. I'll add that to #23.

## 7. End-to-end test (Ollama)

- `tests/e2e/test_ollama.py`, marked `e2e`, excluded from the default run, skipped unless
  `NONA_E2E_UPSTREAM` (for example `http://127.0.0.1:11434/v1`) and `NONA_E2E_MODEL` (`qwen2.5:0.5b`) are set.
  It doesn't start Ollama; the README of `tests/e2e/` says how (`OLLAMA_HOST=127.0.0.1:11434 ollama serve`,
  stop it afterwards).
- It starts the real `nona serve` as a subprocess on a free local port, with a temporary `nona.yaml`
  (`detection.ner: disabled`, `upstream.base_url` from the env), and logging at DEBUG.
- With the official `openai` SDK, `base_url` pointed at Nona, `stream=True` and then `stream=False`, it asks the
  model to repeat a sentence holding a synthetic name, phone and e-mail address.
- A 0.5B model doesn't always repeat faithfully, so the test compares against what the model really said, not
  against fixed wording: it sends the same anonymized request (from Nona's dry run) straight to Ollama with
  `temperature: 0` and a fixed `seed` to get the raw answer, builds the same mapping in process with `Nona` (it is
  deterministic), and asserts that the text the SDK assembled through Nona equals `restore(raw answer)`, for both
  `stream=True` and `stream=False`. It also asserts the stream completes and the SDK parses every chunk. If Ollama
  turns out not to be deterministic at temperature 0 on this machine, the builder falls back to weaker checks (no
  issued placeholder in its exact shape left at a restorable boundary) and says so in the test.
- Last, the FR-19 check from deep dive G: none of the synthetic values appears in Nona's log output.

## 8. Docs that change

- 02 §1: `stream` supported; the error-event shape for mid-stream failures; `X-Nona-Overhead-Ms` is request-side
  for streams; `nona_stream_not_supported` removed from the table. 02 §3: `stream_restorer()` is implemented.
- 03 §7: the held-back bound (§5.1).
- 04 D: the boundary look-ahead, the unknown counter in both paths. 04 E: streamed tool-call arguments are held
  until the call is complete and restored like the non-streaming ones, instead of "the same state machine over the
  concatenated argument string" (§5.3). 04 F: the failure rate's
  exact definition and the answers' provenance.
- ADR-0005: definitions of `nona_stream_ttft_overhead_seconds` and `nona_restore_unknown_total`; when a stream's
  outcome is decided.
- 01 NFR-6: "time-to-first-token overhead" defined as the response-side delay (§5.5).
- 06: S6 status row; #22's checklist as each issue merges.
- `bench/data/DATASHEET.md`: the answers (§6.1).

## 9. Calls I made (for the user to check)

- One stream restorer per (choice, text field), rather than one per choice.
- Tool-call arguments are held until the call is complete and restored by the non-streaming code (§5.3), not
  streamed through the restorer. This came out of the review: restoring the raw JSON text would judge boundaries on
  escapes (`\u0627` reads as a `\` boundary) and could write a name the non-streaming path keeps masked.
- The unknown-placeholder counter covers only types present in the mapping (§5.1).
- The failure rate uses a wider placeholder matcher than the restorer (§6.3).
- Answers go to the last request that ends with a user turn; `nona` reports only the conversations whose
  fingerprint matches (§6.1).
- Unknown restored delta fields from other providers (`reasoning`, `reasoning_content`) are restored like content.
- Dry run with `stream: true` returns the JSON preview.
- An upstream that ignores `stream: true` gets its JSON relayed as JSON (restored), not converted into a stream.
- Mid-stream upstream failure ends with an `error` event and no `[DONE]`; a Nona bug drops held text.
- NFR-6's TTFT target is read as the response-side delay. (Proposed in the conversation on 2026-12-03, not
  objected to; it changes the requirement's wording, so it is listed here.)
- `test` answers wait for S7 (§6.4).
- Answers are cut into stream chunks by a seeded splitter, not by a real tokenizer.

## 10. Left to the builder

- The shape of the unknown-placeholder count in core (§5.2) and the exact module layout of the SSE code.
- How the restorer keeps its left context, as long as the invariant holds (§5.1).
- Hypothesis strategies and example budgets.
- The splitter's exact rules, as long as it cuts inside placeholders.
- How the agents' slices are sized when recording (a handful of agents, never more than the workflow guideline).
