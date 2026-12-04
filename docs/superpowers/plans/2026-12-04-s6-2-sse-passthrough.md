# S6.2 SSE Passthrough Implementation Plan (#131)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `POST /v1/chat/completions` with `stream: true` streams the upstream's answer to the client, event by
event, with every issued placeholder restored exactly as the non-streaming path would restore the same answer,
and with the request's outcome, span, log line and metrics decided when the stream ends.

**Architecture:** Three pure layers under the route, then the wiring. `nona.proxy.sse` turns bytes into SSE
events and back. `nona.proxy.stream.ChunkRewriter` rewrites one request's events: one `StreamRestorer` per
(choice, delta text field), tool-call arguments held until the call ends and then restored by the non-streaming
walker code. `chat.complete` opens the upstream with httpx streaming and returns a `StreamingResponse` whose
generator owns the upstream response, failures, overhead and the TTFT metric. The request middleware keeps the
root span open past `call_next` for a stream and closes span, counter and log line when the body ends.

**Tech Stack:** Python 3.11+, FastAPI 0.162 / Starlette 1.10 (`BaseHTTPMiddleware` via `@app.middleware`),
httpx 0.28 (`client.send(..., stream=True)`), respx 0.23, openai 3.46, OpenTelemetry, prometheus_client, pytest,
hypothesis. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-03-s6-streaming-design.md` §5.3–§5.6 and §8 (the docs this PR owns).
The stream restorer it builds on (§5.1–5.2) is merged (#130, `nona.core.pseudonymize.StreamRestorer`,
`restore_counted`, `Restored`).

## Global Constraints

- Anti-goal, verbatim: "Writing a value where the non-streaming restorer wouldn't." Every restored string goes
  through `StreamRestorer` (delta text fields) or `restore_counted` / the walker (everything else), never a new
  rule.
- Tool-call arguments in the assembled stream are byte-identical to `restore_response` on the assembled answer
  (spec §5.3), by calling the same walker code on the same joined string.
- No personal value in logs, spans, metric labels or error events (FR-19, deep dive G). Error events use
  `error_body` with fixed messages; exception text never leaves the process, only its class name in the log.
- A stream that fails mid-way ends with one `data: {"error": …}` event and **no** `[DONE]` (spec §5.4).
- Outcome, span status, `nona_requests_total` and the log line of a stream are decided once, when the stream
  ends, in the middleware (spec §5.5: "one place and one rule").
- `nona.core` unchanged except a public wrapper in `walker` (Task 2). No new runtime dependency.
- ruff (line length 110), `ruff format`, pyright: clean (`uv run --frozen ruff format --check . && uv run --frozen
  ruff check . && uv run --frozen pyright`). Python through `uv run --frozen`; never re-resolve `uv.lock`.
- Commits authored by the user only, no co-author trailer. Conventional Commits ending in `(#131)`.

## Review Focus

1. An upstream event split one byte per read, with `\r\n` cut between `\r` and `\n` and a multi-byte character
   cut in two: the client gets the same events as from an unsplit stream. → Task 1,
   `test_any_byte_split_gives_the_same_events`.
2. Two choices (`n=2`) interleaved, each with a placeholder cut across its own chunks: neither choice's held text
   leaks into the other's. → Task 2, `test_two_choices_restore_independently`.
3. A stream that ends without `[DONE]` and without `finish_reason` while a placeholder is held: the held text
   still reaches the client, in one extra event. → Task 2, `test_end_without_done_flushes_held_text`.
4. The client disconnects mid-stream: the upstream response is closed and the request is logged once as
   `cancelled`. → Task 3, `test_client_gone_mid_stream_is_cancelled`; Task 4,
   `test_client_gone_closes_the_upstream`.
5. An upstream that ignores `stream: true` and answers JSON (or an error status): the client gets the
   non-streaming JSON, restored. → Task 4, `test_upstream_ignoring_stream_gets_json`.

---

### Task 1: SSE codec

**Files:**
- Create: `src/nona/proxy/sse.py`
- Test: `tests/proxy/test_sse.py`

**Interfaces:**
- Produces:
  - `Event` (frozen dataclass, slots): `lines: tuple[str, ...]` (the event's lines as received, line endings
    removed, the blank line excluded); property `data -> str | None`: the values of its `data` fields joined
    with `"\n"` (one leading space after `data:` removed, a bare `data` line counts as `""`), `None` when it has
    no `data` line.
  - `Event.with_data(data: str) -> Event`: same non-`data` lines in order, then one `data: <line>` per line of
    `data.split("\n")`.
  - `encode(event: Event) -> bytes`: `"\n".join(lines) + "\n\n"`, UTF-8.
  - `class EventDecoder`: `feed(chunk: bytes) -> list[Event]`; `end() -> list[Event]` (decodes what's left, and
    returns a last event that had no blank line after it, if any).

- [ ] **Step 1: Write the failing tests**

```python
STREAM = (
    b'data: {"a": "PERSON_1 caf\xc3\xa9"}\r\n\r\n'
    b": keep-alive\n\n"
    b"event: ping\rdata: x\rdata: y\r\r"
    b"id: 7\ndata\n\n"
    b"data: [DONE]\n\n"
)

def test_events_and_line_endings() -> None:
    events = EventDecoder().feed(STREAM)
    assert [e.lines for e in events] == [
        ('data: {"a": "PERSON_1 café"}',), (": keep-alive",), ("event: ping", "data: x", "data: y"),
        ("id: 7", "data"), ("data: [DONE]",),
    ]
    assert [e.data for e in events] == ['{"a": "PERSON_1 café"}', None, "x\ny", "", "[DONE]"]

@given(st.lists(st.integers(1, len(STREAM) - 1), unique=True))
def test_any_byte_split_gives_the_same_events(cuts: list[int]) -> None:
    decoder, got, last = EventDecoder(), [], 0
    for cut in sorted(cuts) + [len(STREAM)]:
        got += decoder.feed(STREAM[last:cut]); last = cut
    assert got + decoder.end() == EventDecoder().feed(STREAM)

def test_one_byte_at_a_time() -> None:  # the \r\n and é cuts, explicitly
    decoder = EventDecoder()
    got = [e for i in range(len(STREAM)) for e in decoder.feed(STREAM[i : i + 1])] + decoder.end()
    assert got == EventDecoder().feed(STREAM)

def test_leading_bom_dropped_and_invalid_utf8_replaced() -> None:
    assert EventDecoder().feed(b"\xef\xbb\xbfdata: a\xff\n\n")[0].data == "a�"

def test_last_event_without_blank_line_comes_at_end() -> None:
    decoder = EventDecoder()
    assert decoder.feed(b"data: tail") == []
    assert [e.data for e in decoder.end()] == ["tail"]

def test_with_data_and_encode() -> None:
    event = Event(("event: x", "data: a", "id: 1", "data: b"))
    assert encode(event.with_data("A\nB")) == b"event: x\nid: 1\ndata: A\ndata: B\n\n"
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/proxy/test_sse.py -q -p no:cacheprovider`
Expected: FAIL (`ModuleNotFoundError: nona.proxy.sse`)

- [ ] **Step 3: Implement `nona.proxy.sse`**

`codecs.getincrementaldecoder("utf-8")(errors="replace")`. Split lines on `\r\n`, `\n`, `\r`; a buffer ending in
`\r` keeps that `\r` until the next byte decides (`end()` treats it as a line end). A U+FEFF at the very start of
the stream is dropped (WHATWG). A blank line ends an event; blank lines with no event before them produce
nothing.

- [ ] **Step 4: Run them to see them pass**

Run: `uv run --frozen pytest tests/proxy/test_sse.py -q -p no:cacheprovider`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/nona/proxy/sse.py tests/proxy/test_sse.py
git commit -m "feat(proxy): SSE event codec, any byte split, any line ending (#131)"
```

---

### Task 2: Chunk rewriter

**Files:**
- Create: `src/nona/proxy/stream.py`
- Modify: `src/nona/core/walker.py` (add `restore_tool_call`, `restore_function_call` next to `restore_response`)
- Create: `tests/proxy/sse_answers.py` (helpers shared with Task 4)
- Test: `tests/proxy/test_stream.py`

**Interfaces:**
- Consumes: `Event`, `encode` (Task 1); `StreamRestorer(mapping)`, `restore_counted(text, mapping) -> Restored`
  (`nona.core.pseudonymize`); `restore_response`, `restore_strings` (`nona.core.walker`).
- Produces:
  - `walker.restore_tool_call(call: dict[str, JSON], restore: Callable[[str], str]) -> None`: in place, exactly
    `_map_tool_call(call, restore, strict=False)`; `walker.restore_function_call(message: dict[str, JSON],
    restore) -> None`: exactly `_map_call(message, "function_call", "arguments", restore, strict=False)`.
    `restore_response` calls these two instead of the private ones (no behaviour change).
  - `class ChunkRewriter(mapping: Mapping)`:
    - `event(event: Event) -> Rewritten`
    - `end() -> bytes`: what's still held, as one extra event (`b""` when nothing is held); idempotent.
    - property `unknown -> dict[EntityType, int]`: unknown placeholders over the whole stream, every restore
      path summed.
  - `Rewritten` (frozen dataclass): `data: bytes` (encoded events to send: the event itself, preceded by a
    flush event when it is `[DONE]`; never empty), `text_in: bool` (the upstream event had a non-empty string in a `delta`
    text field), `text_out: bool` (what goes out has one).
  - Test helpers in `tests/proxy/sse_answers.py`: `chunks(completion: dict, cuts: Sequence[int]) -> list[dict]`
    (a non-streaming completion turned into OpenAI chunk dicts, its `content` and each call's `arguments` cut at
    `cuts`); `sse(chunks: list[dict], *, done: bool = True) -> bytes`; `assemble(body: bytes) -> dict` (what an
    SDK assembles: per choice index, `content`/`refusal`/other delta strings concatenated, tool calls by
    `index` with `id`, `type`, `function.name` and `arguments` concatenated, `finish_reason`; returned in the
    non-streaming `choices[].message` shape so it can be compared with `restore_response`).

Rules (spec §5.3, decisions the spec left open are marked *decided*):
- `data` is `[DONE]`: `end()`'s bytes, then the event as written.
- `data` is a JSON object with a `choices` list: per choice, key = its `index` if an `int`, else its position
  (*decided*). In `delta`:
  - each `str` value except under `tool_calls`/`function_call` → `StreamRestorer` keyed by (choice key, field),
    `role` included (it restores to itself);
  - other non-`str` values → `restore_strings` with the counting restore (*decided*: as `restore_response` does
    for message keys);
  - `tool_calls[i]`: `id`, `type`, `function.name` pass through; `function.arguments` / `custom.input` fragments
    appended to a held call keyed by (choice key, call `index`) and replaced by `""`;
  - `function_call.arguments` (legacy) held per choice the same way, `name` passes through.

  Other keys of the choice except `index`, `finish_reason`, `delta` → `restore_strings` (logprobs and anything
  else, as `restore_response` does). Keys outside `choices` pass through.
- When a choice has a non-null `finish_reason`: flush its restorers into this event's delta (`feed(v) + flush()`
  for fields present; add a field only when its flushed text is non-empty), and restore each held call with
  `restore_tool_call` on `{"type": t, t_field_holder: {...joined}}` and put one fragment per call into
  `delta.tool_calls` as `{"index": i, "<function|custom>": {"<arguments|input>": restored}}` (replacing that
  call's entry in this event if it has one, else appended); likewise `function_call: {"arguments": restored}`.
- JSON with `error`, or any other JSON → `restore_strings` with the counting restore. Not JSON → the data
  restored as text with the counting restore. Events without `data` → as written.
- Re-serialize with `json.dumps(obj, ensure_ascii=False, separators=(",", ":"))`; key order kept. An event whose
  restored strings are all empty is still sent.
- `end()`: one event shaped like the last JSON chunk seen: its top-level keys except `choices` and `usage`, and
  `choices: [{"index": k, "delta": {...flushed fields, held calls...}, "finish_reason": None}]` for each choice
  that still holds something. `end()` clears the state: events after it (an upstream that sends more after
  `[DONE]`) are handled as a fresh stream (*decided*).
- The counting restore: `restore_counted(text, mapping)`, its `unknown` added to the rewriter's total.

- [ ] **Step 1: Write the failing tests**

```python
MAPPING = Nona().anonymize("Ahmed Ben Salem, +216 22 123 456, ahmed.bs@gmail.com").mapping
ANSWER = completion("Je contacte PERSON_1 au PHONE_1, PERSON_9.")  # from tests.proxy.test_chat
CALL = {"id": "call_1", "type": "function",
        "function": {"name": "send", "arguments": '{"to": "PERSON_1\\u0627", "mail": "EMAIL_1"}'}}

def run(body: bytes, mapping=MAPPING) -> tuple[bytes, ChunkRewriter]:
    rewriter, decoder, out = ChunkRewriter(mapping), EventDecoder(), b""
    for event in decoder.feed(body) + decoder.end():
        out += rewriter.event(event).data
    return out + rewriter.end(), rewriter

@given(st.lists(st.integers(1, 60), unique=True))
def test_any_cut_assembles_like_the_non_streaming_answer(cuts: list[int]) -> None:
    out, rewriter = run(sse(chunks(ANSWER, cuts)))
    assert assemble(out)["choices"] == restore_response(ANSWER, restore)["choices"]
    assert rewriter.unknown == {EntityType.PERSON: 1}

@pytest.mark.parametrize("arguments", ['{"to": "PERSON_1\\u0627"}', '{"to": "PERSON_1"', "PERSON_1 x"])
def test_tool_call_arguments_are_byte_identical(arguments: str) -> None:
    # escaped non-ASCII right after a placeholder, unparsable JSON, plain text; streamed in 3-char fragments
    answer = tool_completion([{**CALL, "function": {"name": "send", "arguments": arguments}}])
    out, _ = run(sse(chunks(answer, range(3, 60, 3))))
    want = restore_response(answer, restore)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert assemble(out)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == want

def test_held_arguments_are_sent_empty_until_the_call_ends() -> None: ...
    # every event before the finish_reason one carries "arguments": "" for the call; id and name in the first

def test_two_choices_restore_independently() -> None: ...
    # n=2, interleaved chunks, "PERS"|"ON_1" in choice 0 and "PHO"|"NE_1" in choice 1:
    # assembled per choice == restore_response per choice

def test_end_without_done_flushes_held_text() -> None: ...
    # last chunk "… PERSON_1" with finish_reason null, no [DONE]: end() gives one event, same id/model/created,
    # choices[0].delta.content == "Ahmed Ben Salem"

def test_done_comes_after_the_flush() -> None: ...
    # same, with [DONE]: the flush event precedes `data: [DONE]` in the output, and end() then returns b""

def test_error_event_and_non_json_restored_statelessly() -> None: ...
    # data: {"error": {"message": "bad PERSON_1"}} → "bad Ahmed Ben Salem"; data: PERSON_1 → Ahmed Ben Salem

def test_usage_chunk_and_unknown_keys_pass_through() -> None: ...
    # include_usage chunk (choices: []) and system_fingerprint unchanged; logprobs tokens restored one by one

def test_text_in_and_text_out() -> None: ...
    # "PERS" in: text_in True, text_out False; "ON_1 ok": text_in True, text_out True; role-only: both False
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/proxy/test_stream.py -q -p no:cacheprovider`
Expected: FAIL (`ModuleNotFoundError: nona.proxy.stream`)

- [ ] **Step 3: Add the two walker wrappers and `ChunkRewriter`**

- [ ] **Step 4: Run them, and the walker's tests, to see them pass**

Run: `uv run --frozen pytest tests/proxy/test_stream.py tests/core/test_walker.py -q -p no:cacheprovider`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/nona/core/walker.py src/nona/proxy/stream.py tests/proxy/sse_answers.py tests/proxy/test_stream.py
git commit -m "feat(proxy): rewrite a chat completion stream event by event, tool calls held whole (#131)"
```

---

### Task 3: Streams close their request when the body ends

**Files:**
- Modify: `src/nona/proxy/app.py` (`_observed`)
- Modify: `src/nona/proxy/telemetry.py` (`RequestRecord.stream`, `Telemetry.start_span`, `RequestObserver.add`)
- Test: `tests/proxy/test_telemetry.py`

**Interfaces:**
- Produces:
  - `RequestRecord.stream: bool = False`: a route sets it when it returns a body that streams; the route's
    generator then sets `error_code` / `upstream_failed` / `failure` (class name, internal errors only) before
    it ends.
  - `Telemetry.start_span(name: SpanName, attributes: Mapping[str, object] | None = None) -> trace.Span`:
    started, **not** current, allowlisted attributes; the caller ends it.
  - `RequestObserver.add(stage: Stage | ProxyStage, seconds: float) -> None`: adds to the stage's summed time
    without a span; ignored after `finish()`.

The rule (one place): `_observed` starts the root span with `start_span` and makes it current only around
`call_next` (`trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False)`),
so child spans parent as today. All endings go through one local `end(status, result, error_type)` that
annotates, sets ERROR for `FAILED`, calls `close`, then `span.end()`. Non-stream responses end as today. When
`record.stream` is set, `_observed` replaces `response.body_iterator` with an async generator that yields it
through and, in `finally`, ends the request:
- body exhausted → `outcome(status, record.error_code, record.upstream_failed)`, `error_type = record.failure`
  when the code is `nona_internal_error`;
- a stop (`stopped(exc)`) → `Outcome.CANCELLED`, status = the response's status (headers did go out), span status
  unset;
- any other exception → `INTERNAL_ERROR`, `failure_name(exc)`, re-raised.
`X-Nona-Request-Id` is set on the response before it is returned, as today. The existing `except` paths keep
their behaviour (#121, #122, #126 tests stay green unchanged).

- [ ] **Step 1: Write the failing tests**

Tests add a route to an app from `create_app` (`app.add_api_route("/s", route)`; it is labelled `other`) whose
`StreamingResponse` sets `request.state.record.stream = True` and yields a few chunks.

```python
def test_stream_span_and_log_close_when_the_body_ends() -> None:
    # the generator sleeps 0.05 s between chunks and sets record.error_code = "nona_upstream_timeout" last
    # → one log line, outcome upstream_error, status 200, duration_ms >= 100; the nona.request span ended after
    #   the last chunk (span.end_time > time the last chunk was yielded), status ERROR; requests_total
    #   {route="other", outcome="upstream_error"} == 1

def test_stream_internal_error_is_logged_by_class_name() -> None:
    # generator sets record.error_code = "nona_internal_error", record.failure = "KeyError"
    # → log line "internal_error" with error_type "KeyError", outcome internal_error

def test_stream_child_spans_parent_to_the_request() -> None:
    # generator opens record.observer.stage(ProxyStage.RESTORE) once → nona.restore's parent is nona.request

def test_client_gone_mid_stream_is_cancelled() -> None:
    # drive the ASGI app directly (anyio; lifespan via app.router.lifespan_context(app)); `receive` returns
    # http.disconnect once the first body chunk was sent and `send` raises OSError after that; the generator
    # awaits anyio.sleep_forever() after its first chunk and records that its `finally` ran
    # → one log line, outcome cancelled, status 200; span status UNSET; the generator's finally ran

def test_observer_add_sums_without_a_span() -> None:
    # add(RESTORE, 0.1) twice → durations()[RESTORE] == 0.2, no span; after finish(), add is ignored
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/proxy/test_telemetry.py -q -p no:cacheprovider -k "stream or client_gone or observer_add"`
Expected: FAIL (`AttributeError: … 'stream'` / `'add'`)

- [ ] **Step 3: Implement the three telemetry additions and the `_observed` change**

- [ ] **Step 4: Run the whole proxy suite**

Run: `uv run --frozen pytest tests/proxy -q -p no:cacheprovider`
Expected: PASS (the existing middleware tests unchanged)

- [ ] **Step 5: Commit**

```bash
git add src/nona/proxy/app.py src/nona/proxy/telemetry.py tests/proxy/test_telemetry.py
git commit -m "feat(proxy): a streamed response closes its request when the body ends (#131)"
```

---

### Task 4: `stream: true` through the chat route

**Files:**
- Modify: `src/nona/proxy/upstream.py` (`Upstream.open_stream`)
- Modify: `src/nona/proxy/chat.py` (`_body`, `complete`; the non-streaming tail moves into `_relay`)
- Modify: `src/nona/proxy/telemetry.py` (`Metrics.ttft_overhead`, `Metrics.restore_unknown`)
- Modify: `src/nona/proxy/errors.py` (remove `nona_stream_not_supported`)
- Test: `tests/proxy/test_chat_stream.py` (new), `tests/proxy/test_chat.py` (drop `test_stream_rejected`; add the
  unknown counter for the non-streaming path), `tests/proxy/test_openai_sdk.py`, `tests/proxy/test_fr19.py`

**Interfaces:**
- Consumes: `ChunkRewriter`, `Rewritten` (Task 2); `EventDecoder`, `encode`, `Event` (Task 1);
  `RequestRecord.stream`, `RequestObserver.add` (Task 3).
- Produces:
  - `Upstream.open_stream(path: str, body: dict[str, JSON], headers: Mapping[str, str]) -> httpx.Response`:
    `client.send(client.build_request("POST", …), stream=True)`, the same 504/502 mapping as `_send`; the caller
    must `aclose()` it.
  - `Metrics.ttft_overhead`: `Histogram("nona_stream_ttft_overhead_seconds", "Time from the first upstream event
    with text to the first event with text sent to the client.")`; `Metrics.restore_unknown`:
    `Counter("nona_restore_unknown", "Placeholders of an issued type whose number wasn't issued.", ["type"])`.

Route behaviour (spec §5.3–5.5):
- `_body` returns `(body, stream: bool)` and no longer refuses `stream`. Dry run answers the JSON preview whatever
  `stream` says.
- Non-stream requests: unchanged, except `restore` is `restore_counted` and its unknown counts go to
  `restore_unknown.labels(type.value).inc(n)` once per request.
- `stream: true`: `open_stream` under `observer.stage(UPSTREAM)` (headers only). If the reply is not a 2xx with
  mime `text/event-stream`: `await reply.aread()`, `aclose()`, then `_relay` (today's path). Otherwise set
  `record.stream = True` and return `StreamingResponse(gen, media_type="text/event-stream", headers=…)` with the
  relayed headers, `X-Nona-Entities`, and `X-Nona-Overhead-Ms` = request-side overhead (not observed yet).
- The generator, around `reply.aiter_raw()` → `EventDecoder` → `ChunkRewriter`:
  - each event's rewrite timed into `observer.add(RESTORE, s)`; TTFT = first `text_out` yield time minus first
    `text_in` arrival time, observed once;
  - `httpx.TimeoutException` → code `nona_upstream_timeout`, other `httpx.RequestError` / `httpx.StreamError`
    from the read → `nona_upstream_unavailable`: send `rewriter.end()`, then
    `encode(Event(("data: " + json.dumps(error_body(code, msg, "server_error")),)))`, no `[DONE]`;
    `record.error_code = code`, `record.upstream_failed = True`. Messages: the same fixed text as `Upstream`.
  - any other `Exception` → held text dropped (no `end()`), the same error event with `nona_internal_error` and
    "internal error in the proxy"; `record.error_code = "nona_internal_error"`, `record.failure =
    failure_name(exc)`.
  - normal end → decoder `end()` events, then `rewriter.end()`.
  - `finally`: `await reply.aclose()`; overhead = request-side + summed restore time → `metrics.overhead`,
    `record.overhead_ms`; `restore_unknown` from `rewriter.unknown`. (A stop skips nothing: it is a `finally`.)

- [ ] **Step 1: Write the failing tests** (`tests/proxy/test_chat_stream.py`, respx upstream answering
  `httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=<async iterator of byte chunks>)`)

```python
@pytest.mark.parametrize("split", ["whole", "inside_data", "inside_multibyte", "inside_placeholder", "per_byte"])
def test_stream_assembles_like_the_non_streaming_answer(upstream, split) -> None:
    # ANSWER with "é" and PERSON_1/PHONE_1, sent cut per `split`
    # → 200, text/event-stream, X-Nona-Entities present, X-Nona-Request-Id present,
    #   assemble(response.content) == the non-streaming route's answer for the same completion (choices equal),
    #   body ends with b"data: [DONE]\n\n"

def test_n2_tool_calls_and_usage(upstream) -> None: ...
    # n=2, a tool call streamed in fragments with '"PERSON_1\\u0627"', an include_usage chunk
    # → per choice equal to non-streaming; arguments byte-identical; usage chunk unchanged

def test_upstream_error_event_is_restored(upstream) -> None: ...
def test_upstream_ignoring_stream_gets_json(upstream) -> None: ...      # 200 application/json → JSON, restored
def test_upstream_error_status_gets_json(upstream) -> None: ...         # 429 JSON → 429 JSON, restored, upstream_error
def test_dry_run_with_stream_returns_the_preview(upstream) -> None: ...  # JSON preview, upstream not called

@pytest.mark.parametrize(("raised", "code"), [(httpx.ReadTimeout("t"), "nona_upstream_timeout"),
                                              (httpx.RemoteProtocolError("r"), "nona_upstream_unavailable")])
def test_mid_stream_failure_ends_with_an_error_event(upstream, raised, code) -> None:
    # iterator yields "data: …PERS" then raises → body ends with the flushed text event then
    # data: {"error":{"message":…,"type":"server_error","code":code,"param":null}}, no [DONE];
    # log outcome upstream_error

def test_bug_while_restoring_drops_held_text(upstream, monkeypatch) -> None:
    # ChunkRewriter.event patched to raise KeyError("Ahmed") on the 2nd event → error event nona_internal_error
    # with the fixed message; "Ahmed" nowhere in body or logs; log error_type "KeyError"

def test_missing_done_still_flushes(upstream) -> None: ...
def test_client_gone_closes_the_upstream(upstream) -> None: ...  # as Task 3's ASGI driver; the upstream
    # iterator's finally ran (response closed), outcome cancelled
def test_stream_metrics(upstream) -> None:
    # nona_stream_ttft_overhead_seconds_count == 1, nona_restore_unknown_total{type="PERSON"} == 1 (PERSON_9),
    # nona_overhead_seconds_count == 1, nona_stage_duration_seconds_count{stage="restore"} == 1
def test_non_streaming_counts_unknown_placeholders(upstream) -> None: ...  # in test_chat.py
```

`test_openai_sdk.py`: `test_openai_sdk_streams` — `create(..., stream=True)` against a hostile-split SSE upstream;
`"".join(c.choices[0].delta.content or "" for c in stream) == "Ahmed Ben Salem confirme."`; and
`test_openai_sdk_raises_on_a_mid_stream_error` — iterating raises `openai.APIError` with the code.
`test_fr19.py`: the dev conversations replayed once more with `stream: true` (answers echoing the masked prompt,
cut at every 3 characters), haystack unchanged.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --frozen pytest tests/proxy -q -p no:cacheprovider`
Expected: FAIL (streams refused with 400 `nona_stream_not_supported`)

- [ ] **Step 3: Implement `open_stream`, the metrics, the route, and remove the error code**

- [ ] **Step 4: Run the whole suite and the checks**

Run: `uv run --frozen pytest -q -p no:cacheprovider && uv run --frozen ruff format --check . && uv run --frozen ruff check . && uv run --frozen pyright`
Expected: PASS, no findings

- [ ] **Step 5: Commit**

```bash
git add src/nona/proxy tests/proxy
git commit -m "feat(proxy): stream: true, restored event by event, with the TTFT metric (#131)"
```

---

### Task 5: Docs

**Files:**
- Modify: `docs/design/02-api.md` §1, `docs/adr/0005-observability.md`, `docs/design/01-requirements.md` (NFR-6,
  FR-11 status if it has one), `docs/design/04-deep-dives.md` §E, `docs/design/06-build-plan.md` (S6 status row)

- [ ] **Step 1: Write the changes** (spec §8, this PR's part)
  - 02 §1: `stream` supported; non-event-stream upstream answers relayed as JSON; the mid-stream `error` event
    and its codes, no `[DONE]`; `X-Nona-Overhead-Ms` is request-side for streams; `nona_stream_not_supported`
    removed from the error table.
  - ADR-0005: `nona_stream_ttft_overhead_seconds` (from the first upstream event with text in a `delta` text field
    to the first such event sent; tool-call arguments excluded, they are held by design),
    `nona_restore_unknown_total{type}`; a stream's outcome, span and log line are decided when its body ends;
    a stream's `nona_overhead_seconds` = request-side + restore time.
  - 01 NFR-6: TTFT overhead = that response-side delay.
  - 04 E: streamed arguments are held until the call ends and restored by the non-streaming code.
  - 06: S6 row "in progress", #130 and #131 done.

- [ ] **Step 2: Check no doc still says streaming is refused**

Run: `grep -rn "stream_not_supported\|stream: false" docs src README.md`
Expected: only historical mentions (the spec, older plans)

- [ ] **Step 3: Commit**

```bash
git add docs
git commit -m "docs: streaming in the API, ADR-0005, NFR-6 and deep dive E (#131)"
```
