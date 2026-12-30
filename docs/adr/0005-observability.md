# ADR-0005: Observability with OpenTelemetry and Prometheus, PII-free by construction

- Status: **Accepted**
- Date: 2026-11-20
- Related: [NFR-3, FR-19](../design/01-requirements.md), [deep dive G](../design/04-deep-dives.md#g-keeping-nona-itself-from-leaking)

## Context

Nona sits in the path of every LLM request. Someone running it needs to answer, without guessing:

- How much latency does Nona add, and which stage (normalize, detect, link, rewrite, upstream) is responsible?
- How often does it fail closed (ADR-0003), and why?
- What does it mask, per entity type and per recognizer, and is the detection cache working?

Observability is also the easiest place for a privacy tool to leak. Traces and logs that record request bodies,
URLs, headers or "helpful" debug attributes would copy the PII Nona just removed into a third system. Generic
auto-instrumentation and LLM-tracing tools are designed to record prompts.

NFR-3 says Nona sends nothing anywhere except to the configured upstream.

## Options

| Option | Verdict |
|---|---|
| Logs only | Not enough to explain where latency comes from. Logs alone don't produce histograms or per-stage timings |
| LLM-tracing SaaS (Langfuse, LangSmith, Helicone) | Rejected. Recording prompts and completions is what these tools are for, which is the opposite of Nona's job |
| Vendor APM SDK (Datadog, Sentry) | Rejected as the core layer, because it ties Nona to one vendor. These tools can still receive OTLP data |
| **OpenTelemetry (traces) + Prometheus (metrics) + structured logs** | **Chosen.** Vendor-neutral standards that companies already run, and every backend accepts them |

## Decision

1. **Traces: OpenTelemetry SDK, instrumented by hand.** There is one span per pipeline stage: `nona.normalize`,
   `nona.detect` (with child spans `nona.recognize` per recognizer and `nona.ner.inference`, one per model call; a
   request with several new messages has one `nona.detect` more, where the model reads them together, #166), `nona.link`,
   `nona.rewrite`, `nona.upstream` and `nona.restore`, under one `nona.request` span. The core reports its stages
   through a dependency-free hook (`nona.core.observe`) that takes only enums, a recognizer name and a bool; the
   proxy turns it into spans (#113). We do **not** use the FastAPI or httpx auto-instrumentation packages, because they record URLs
   and headers. Manual spans let us decide exactly which attributes exist.
2. **Metrics: a Prometheus `/metrics` endpoint.** Prometheus pulls it, so Nona makes no outbound connection.
   - `nona_requests_total{route, outcome}` with outcome in `ok | fail_closed | upstream_error | client_error |
     internal_error | cancelled`, and route one of Nona's routes or `other` (a path can carry anything a client
     sent). `upstream_error` is the upstream's own failure (transport, 5xx, 429); another 4xx from it (a bad key)
     is `client_error`, and a crash in Nona is `internal_error` even while relaying an upstream error. The
     `nona.request` span gets the ERROR status for `fail_closed`, `upstream_error` and `internal_error`; a
     `cancelled` request leaves it unset. `cancelled` means stopped, not failed: the client went away or the
     server stopped (any `BaseException` that isn't an `Exception`: a cancellation, Ctrl+C, `SystemExit`). A
     task group that ends with a real error among its cancellations is `internal_error`. A stage under its own
     deadline sets ERROR itself: the deadline's cancellation looks like a stop
   - `nona_entities_total{type, source}`, masked mentions, with source the detector's family: `regex | checksum |
     context | phonenumbers | ner | gazetteer | propagated | look_ahead | denylist | piece | other`
   - `nona_stage_duration_seconds{stage}` (summed over a request's messages) and `nona_overhead_seconds` (histograms)
   - `nona_stream_ttft_overhead_seconds` (histogram, S6, #131): from the first upstream event with text in a `delta`
     text field (`content`, `refusal`, `reasoning`, nested delta strings) to the first event sent to the client
     with such text. It includes waiting for the rest of a held placeholder, and text first sent in the
     end-of-stream flush counts. Tool-call arguments are excluded: they are held by design
   - `nona_restore_unknown_total{type}`: placeholders of an issued type whose number wasn't issued, from both
     restorers
   - `nona_detection_cache_requests_total{result}`, `nona_log_lines_dropped_total` (see 3)
   - A stream's outcome, span status, `nona_requests_total` and log line are decided when its body ends (#131),
     by the same rules. Its `nona_overhead_seconds` is the request-side overhead plus the time spent restoring
     events, and the log line's `overhead_ms` is the same number. A client that goes away closes the upstream
     response and the outcome is `cancelled`
3. **Logs: structlog JSON** with the deny-by-default field allowlist from deep dive G. Each line carries `trace_id` so logs and traces line up.
   Writing a line is best effort. A request only hands its rendered line to one writer thread for the whole
   process (#128), so a reader of stderr that stalls never blocks requests, and every app's lines keep the order
   they were logged in. The apps in a process share that writer: a stream that stalls holds back the others'
   lines too (in practice they all write to stderr). A line is dropped and counted in
   `nona_log_lines_dropped_total` when 10 000 lines are already waiting, when writing it fails (stderr closed at
   shutdown, a broken pipe, a full disk) or when there is no stderr at all (roughly: on a stream with a buffer of
   its own, a line whose flush failed may still go out later). stderr is written straight to its descriptor (a
   later redirection of fd 2, such as a log reopened after rotation, is followed), so on POSIX a writer stuck on
   a stalled reader can't hang or abort the process at exit; a non-blocking stderr that's full is waited on, not
   dropped. A partial line already written to stderr by someone else (no newline yet) may end up after a Nona
   line. Any other stream (a log file handed to `Telemetry` in code, stderr wrapped or on Windows) is written
   through itself, from the writer thread, so nothing else should write to it; a caller that closes it flushes
   first, or the lines still queued are dropped. A write that goes out in part before failing (a full disk)
   leaves a fragment the next line is glued to. A process forked after logging gets a writer of its own, but
   forking while the writer holds a stream's lock can hang the child; `nona serve` doesn't fork. At shutdown, and
   again at exit, what's queued gets up to 2 s to go out; with the reader still stalled, those lines are lost.
   Building the line still happens in the request, so a bug there raises, except while a request is being
   stopped, where nothing may replace the stop (#122). uvicorn's own messages (startup, and server errors, which
   Nona's handlers leave rare) still go to stderr directly, through the stdlib handler: they may come out ahead
   of Nona's queued lines, and a long one may interleave with a Nona line.
4. **PII-free by construction:**
   - Every span attribute, metric label and log field comes from a typed allowlist (enums and numbers). The telemetry API does not accept free-form strings.
   - Never recorded: text, entity values, hashes of text, URLs with query strings, headers, the upstream API key, or a raw session id.
   - Label values come from closed enums, so the number of distinct series stays bounded.
   - A field off the allowlist is dropped (a log line counts how many, never naming them). Spans never record an
     exception: OpenTelemetry would copy its message, which can quote the text, into an event and the status
     description; a failed span gets the ERROR status only.
5. **Off by default, opt-in export.** `/metrics` is local. Traces go nowhere unless `observability.otlp_endpoint`
   is set, which keeps NFR-3 true. With the default config, the OTel SDK runs with a no-op tracer provider. Export
   is OTLP/HTTP (the `otlp` extra), not gRPC, to keep grpcio out of the install.
6. **The FR-19 leak test covers telemetry too.** The e2e suite runs with an in-memory span exporter and a metrics
   scrape, then searches spans, metric labels and logs for every gold PII value. Any match fails CI.
7. **Demo stack:** `deploy/compose/observability/` runs Nona with the `grafana/otel-lgtm` image (collector,
   Prometheus, Tempo, Loki and Grafana in one container) and a provisioned "Nona overview" dashboard.

## Consequences

- ➕ The latency budget in [03 §5](../design/03-architecture.md#5-concurrency--performance) can be checked against production-like traces, stage by stage.
- ➕ Works with any OTLP backend (Grafana, Honeycomb, Datadog, Jaeger) without code changes.
- ➕ The "telemetry is PII-free" claim is tested in CI, not just stated.
- ➖ Manual instrumentation is more code than auto-instrumentation, and new stages must remember to add spans. A test checks that each stage emits its span.
- ➖ The OTel SDK adds a dependency and a small overhead per span. When tracing is off, the overhead is close to zero.
- ➖ Entity counts per request are metadata (threat model §6). They are aggregated in metrics and only appear per request in a span when tracing is on.
