"""Telemetry for the proxy (ADR-0005): OpenTelemetry spans, Prometheus metrics, structlog JSON logs.

PII-free by construction (deep dive G, FR-19). Span names, span attributes, metric labels and log fields all
come from closed sets written here:

- span attributes and log fields pass an allowlist: a field whose name or value is not on it is dropped, and
  a log line counts what it dropped (`dropped_fields`), never naming it;
- metric labels are enums (`Outcome`, `Source`, stages) or a route from `ROUTES`, else `other`;
- spans never record an exception: OpenTelemetry would copy its message, which can quote the text, into an
  event and the status description. A failed span gets the ERROR status, nothing more.

Spans go nowhere unless `otlp_endpoint` is set: the default tracer provider is a no-op (NFR-3). Metrics live
in a registry of their own, read through `GET /metrics`.
"""

from __future__ import annotations

import asyncio
import atexit
import io
import logging
import os
import queue
import re
import sys
import threading
import time
from collections import Counter as Tally
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, TextIO

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Status, StatusCode
from prometheus_client import CollectorRegistry, Counter, Histogram

from nona.core.linking import PIECE_DETECTOR
from nona.core.observe import Stage
from nona.core.recognizers import default_recognizers
from nona.core.recognizers.ner import NER
from nona.core.resolver import DENYLIST, PROPAGATION
from nona.core.types import EntityType
from nona.proxy.errors import ERROR_CODES, ErrorCode

if TYPE_CHECKING:
    from nona.core.pseudonymize import AnonymizedConversation
    from nona.proxy.settings import ProxySettings

OTHER = "other"
ROUTES = frozenset(
    {
        "/v1/chat/completions",
        "/v1/models",
        "/healthz",
        "/metrics",
        "/v1/nona/anonymize",
        "/demo",  # the FR-18 page and its two files (nona.proxy.demo)
        "/demo/demo.js",
        "/demo/demo.css",
    }
)
METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
CUSTOM = "custom"
RECOGNIZERS = frozenset({r.name for r in default_recognizers()} | {NER})


class Outcome(StrEnum):
    OK = "ok"
    FAIL_CLOSED = "fail_closed"  # detection failed or ran out of time; nothing was sent (ADR-0003)
    UPSTREAM_ERROR = "upstream_error"  # the upstream failed, or answered with an error
    CLIENT_ERROR = "client_error"
    INTERNAL_ERROR = "internal_error"
    CANCELLED = "cancelled"  # the client went away or the server stopped before an answer


FAILED = frozenset({Outcome.FAIL_CLOSED, Outcome.UPSTREAM_ERROR, Outcome.INTERNAL_ERROR})  # span status ERROR
# Request counters that start at 0 for every outcome (#187): the chat route, always served. A series first
# seen at 1 is invisible to `increase()`; from 0, an outcome counts once Prometheus has scraped the zero.
ZERO_ROUTES = ("/v1/chat/completions",)


class ProxyStage(StrEnum):
    UPSTREAM = "upstream"
    RESTORE = "restore"


STAGES = frozenset({*Stage, *ProxyStage})


class Source(StrEnum):
    """What found a masked mention: the family of its detector."""

    REGEX = "regex"
    CHECKSUM = "checksum"
    CONTEXT = "context"
    PHONENUMBERS = "phonenumbers"
    NER = "ner"
    GAZETTEER = "gazetteer"
    PROPAGATED = "propagated"
    LOOK_AHEAD = "look_ahead"
    DENYLIST = "denylist"
    PIECE = "piece"
    OTHER = "other"


_SOURCES = {
    "regex": Source.REGEX,
    "checksum": Source.CHECKSUM,
    "context": Source.CONTEXT,
    "phonenumbers": Source.PHONENUMBERS,
    NER: Source.NER,
    "gazetteer": Source.GAZETTEER,
    PROPAGATION: Source.PROPAGATED,
    "look-ahead": Source.LOOK_AHEAD,
    DENYLIST: Source.DENYLIST,
    PIECE_DETECTOR: Source.PIECE,
}
_FAIL_CLOSED: frozenset[ErrorCode] = frozenset({"nona_detector_unavailable", "nona_detector_timeout"})
_UPSTREAM: frozenset[ErrorCode] = frozenset({"nona_upstream_timeout", "nona_upstream_unavailable"})


def source(detector: str) -> Source:
    """`regex:email` → `regex`. A detector this table doesn't know (a custom recognizer) is `other`."""
    return _SOURCES.get(detector.split(":", 1)[0], Source.OTHER)


def route_label(path: str) -> str:
    """The path when it is one of Nona's routes, else `other`: a path can carry anything a client sent."""
    return path if path in ROUTES else OTHER


def method_label(method: str) -> str:
    return method if method in METHODS else OTHER


def recognizer_label(name: str) -> str:
    """A built-in recognizer's name; any other (a custom recognizer, named in a config) is `custom`."""
    return name if name in RECOGNIZERS else CUSTOM


def _bare(exc: BaseException) -> bool:
    """Nothing in `exc` can carry text: no arguments, notes, cause or shown context, not a group."""
    return (
        not isinstance(exc, BaseExceptionGroup)
        and not exc.args
        and not getattr(exc, "__notes__", None)
        and exc.__cause__ is None
        and (exc.__context__ is None or exc.__suppress_context__)
    )


def _fresh(stop: BaseException) -> BaseException:
    """A new stop of the same kind, with nothing printable from the old one but `SystemExit`'s integer code.
    The old one stays as its `__context__`, not shown (`__suppress_context__`): anyio walks that chain to
    recognise its own cancellation ("Cancelled via cancel scope …"), and a traceback doesn't print it."""
    if isinstance(stop, BaseExceptionGroup):
        return BaseExceptionGroup("stopped", [_fresh(member) for member in stop.exceptions])
    fresh: BaseException
    if isinstance(stop, SystemExit):
        code = stop.code
        fresh = SystemExit(code if code is None or isinstance(code, int) else 1)  # a message exits with 1
    else:
        try:
            fresh = type(stop)()
        except Exception:  # a stop class that needs arguments
            fresh = asyncio.CancelledError()
    fresh.__context__ = stop
    fresh.__suppress_context__ = True
    return fresh


def stop_part(exc: BaseException) -> BaseException:
    """What of `exc` may go on to the server once Nona has logged it (#121). uvicorn prints it with its
    traceback, and anything in it can quote the request: a failing member's message, a group's message or
    notes, a failure a cancellation interrupted (its `__context__`). So `exc` itself only when bare (a plain
    `CancelledError`), else a fresh copy of its stop members. A group that reaches here with a failure in it
    has at least one stop member, or `except Exception` would have taken it."""
    if _bare(exc):
        return exc
    if isinstance(exc, BaseExceptionGroup) and not stopped(exc):
        rest = exc.split(Exception)[1]
        return _fresh(rest if rest is not None else exc)
    return _fresh(exc)


def stopped(exc: BaseException) -> bool:
    """A stop, not a failure: any `BaseException` that isn't an `Exception` (a cancellation, Ctrl+C,
    `SystemExit`). A group stops only if none of its members failed."""
    if isinstance(exc, BaseExceptionGroup):
        failed, _ = exc.split(Exception)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        return failed is None
    return not isinstance(exc, Exception)


def failure_name(exc: BaseException) -> str:
    """The class name of what failed: in a group, its first `Exception`. Only the name is ever logged."""
    if isinstance(exc, BaseExceptionGroup):
        failed, _ = exc.split(Exception)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        leaf: BaseException = failed if failed is not None else exc  # pyright: ignore[reportUnknownVariableType]
        while isinstance(leaf, BaseExceptionGroup):
            leaf = leaf.exceptions[0]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        return type(leaf).__name__
    return type(exc).__name__


def upstream_failed(status: int) -> bool:
    """The upstream's own failure: a 5xx or a rate limit. Another 4xx (a bad key, an unknown model) is the
    client's."""
    return status >= 500 or status == 429


def outcome(status: int, code: ErrorCode | None, upstream_failed: bool) -> Outcome:
    """Nona's own failures first: a crash while restoring an upstream error is Nona's, not the upstream's."""
    if code in _FAIL_CLOSED:
        return Outcome.FAIL_CLOSED
    if code == "nona_internal_error":
        return Outcome.INTERNAL_ERROR
    if code in _UPSTREAM or upstream_failed:
        return Outcome.UPSTREAM_ERROR
    if status >= 500:
        return Outcome.INTERNAL_ERROR
    if status >= 400:
        return Outcome.CLIENT_ERROR
    return Outcome.OK


# --- allowlists -------------------------------------------------------------------------------------------

Check = Callable[[object], bool]
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX16 = re.compile(r"[0-9a-f]{16}")
_ISO = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_CONFIG_SOURCE = re.compile(r"defaults|/[^\x00-\x1f]{0,1023}")
_ENTITY_TYPES = frozenset(t.value for t in EntityType)


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**31


def _one_of(allowed: frozenset[str]) -> Check:
    return lambda value: isinstance(value, str) and value in allowed


def _matches(pattern: re.Pattern[str]) -> Check:
    return lambda value: isinstance(value, str) and pattern.fullmatch(value) is not None


def _entity_counts(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    items: Mapping[object, object] = value  # pyright: ignore[reportUnknownVariableType]
    return all(k in _ENTITY_TYPES and _count(v) for k, v in items.items())


def _boolean(value: object) -> bool:
    return isinstance(value, bool)


_ROUTE = _one_of(ROUTES | {OTHER})
_METHOD = _one_of(METHODS | {OTHER})
_OUTCOME = _one_of(frozenset(Outcome))
_ERROR_CODE = _one_of(ERROR_CODES)

SPAN_ATTRIBUTES: dict[str, Check] = {
    "nona.route": _ROUTE,
    "http.request.method": _METHOD,
    "http.response.status_code": _count,
    "nona.outcome": _OUTCOME,
    "nona.error.code": _ERROR_CODE,
    "nona.recognizer": _one_of(RECOGNIZERS | {CUSTOM}),
    "nona.messages": _count,
    "nona.entities": _count,
    "nona.dry_run": _boolean,
}
LOG_FIELDS: dict[str, Check] = {
    "event": _one_of(
        frozenset(
            {
                "request",
                "internal_error",
                "startup",
                "ner_disabled",
                "images_unscanned",
                "exposed_host",
                "warmup",
            }
        )
    ),
    "level": _one_of(frozenset({"debug", "info", "warning", "error", "critical"})),
    "timestamp": _matches(_ISO),
    "request_id": _matches(_HEX32),
    "trace_id": _matches(_HEX32),
    "span_id": _matches(_HEX16),
    "route": _ROUTE,
    "method": _METHOD,
    "status": _count,
    "outcome": _OUTCOME,
    "error_code": _ERROR_CODE,
    "error_type": _matches(_IDENTIFIER),  # an exception's class name: code, never the message
    "duration_ms": _count,
    "overhead_ms": _count,
    "messages": _count,
    "entities": _entity_counts,
    "dry_run": _boolean,
    # startup (`nona serve`): the config file loaded (an absolute path the operator chose) or `defaults`
    "config": _matches(_CONFIG_SOURCE),
    "ner": _boolean,
    "profiles": _count,
    "host_loopback": _boolean,
}


def allowed(table: Mapping[str, Check], fields: Mapping[str, object]) -> tuple[dict[str, object], int]:
    """The fields `table` allows, and how many were dropped."""
    kept = {k: v for k, v in fields.items() if (check := table.get(k)) is not None and check(v)}
    return kept, len(fields) - len(kept)


def _allowlist(
    _logger: object, _method: str, event: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """The last processor before rendering: deny by default (deep dive G)."""
    kept, dropped = allowed(LOG_FIELDS, event)
    if dropped:
        kept["dropped_fields"] = dropped
    return kept


# --- metrics ----------------------------------------------------------------------------------------------


class Metrics:
    """Prometheus metrics in a registry of their own (not the process-wide one)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "nona_requests", "Requests by route and outcome.", ["route", "outcome"], registry=self.registry
        )
        for route in ZERO_ROUTES:
            for result in Outcome:
                self.requests.labels(route, result.value)
        self.entities = Counter(
            "nona_entities", "Masked mentions by entity type and source.", ["type", "source"],
            registry=self.registry,
        )  # fmt: skip
        self.stage_duration = Histogram(
            "nona_stage_duration_seconds", "Time per pipeline stage, per request.", ["stage"],
            registry=self.registry,
        )  # fmt: skip
        self.overhead = Histogram(
            "nona_overhead_seconds", "Time Nona adds to a request, upstream excluded.", registry=self.registry
        )
        self.ttft_overhead = Histogram(
            "nona_stream_ttft_overhead_seconds",
            "Time from the first upstream event with text to the first event with text sent to the client.",
            registry=self.registry,
        )
        self.restore_unknown = Counter(
            "nona_restore_unknown", "Placeholders of an issued type whose number wasn't issued.", ["type"],
            registry=self.registry,
        )  # fmt: skip
        self.cache = Counter(
            "nona_detection_cache_requests", "Detection cache lookups by result.", ["result"],
            registry=self.registry,
        )  # fmt: skip
        self.log_dropped = Counter(
            "nona_log_lines_dropped",
            "Log lines dropped: too many waiting, the write failed, or no log stream.",
            registry=self.registry,
        )

    def request(self, route: str, result: Outcome) -> None:
        self.requests.labels(route_label(route), result.value).inc()

    def stage(self, stage: Stage | ProxyStage, seconds: float) -> None:
        self.stage_duration.labels(stage.value).observe(seconds)


def mentions(conversation: AnonymizedConversation) -> Tally[tuple[EntityType, Source]]:
    """Masked mentions by type and source: every pseudonymized and every redacted span."""
    found: Tally[tuple[EntityType, Source]] = Tally()
    for message in conversation.messages:
        found.update((e.type, source(m.detector)) for e in message.entities for m in e.mentions)
        found.update((s.type, source(s.detector)) for s in message.redacted)
    return found


# --- per request ------------------------------------------------------------------------------------------

SpanName = Literal[
    "nona.request",
    "nona.normalize",
    "nona.detect",
    "nona.link",
    "nona.rewrite",
    "nona.upstream",
    "nona.restore",
    "nona.recognize",
    "nona.ner.inference",
]


@dataclass
class RequestRecord:
    """What a request's handlers tell the middleware for its span, metric and log line. Counts and codes."""

    observer: RequestObserver
    request_id: str
    error_code: ErrorCode | None = None
    upstream_failed: bool = False
    messages: int | None = None
    entities: dict[str, int] = field(default_factory=lambda: {})
    dry_run: bool | None = None
    overhead_ms: int | None = None
    # the class of a failure that came with a stop, set below the middleware (`app._CleanStops`), or that a
    # streamed body ran into (only the name is logged)
    failure: str | None = None
    # the route returned a body that streams: the request ends when the body does, and the route's generator
    # sets the codes above before it ends
    stream: bool = False
    # the app was handed an `http.disconnect`: the client went away (`app._CleanStops`)
    disconnected: bool = False


class RequestObserver:
    """The pipeline's observer for one request (`nona.core.observe`): a span per stage, recognizer and NER
    inference, and stage times summed over the messages, recorded once when the request ends. A detection
    abandoned at its deadline may still run: what it reports after `finish` is not recorded, spans
    included."""

    def __init__(self, telemetry: Telemetry) -> None:
        self._telemetry = telemetry
        self._lock = threading.Lock()
        self._durations: dict[Stage | ProxyStage, float] = {}
        self._open = True

    @contextmanager
    def stage(self, stage: Stage | ProxyStage) -> Iterator[None]:
        if not self._open:
            yield
            return
        started = time.perf_counter()
        try:
            with self._telemetry.span(f"nona.{stage.value}"):  # pyright: ignore[reportArgumentType]
                yield
        finally:
            elapsed = time.perf_counter() - started
            with self._lock:
                if self._open:
                    self._durations[stage] = self._durations.get(stage, 0.0) + elapsed

    @contextmanager
    def recognizer(self, name: str) -> Iterator[None]:
        if not self._open:
            yield
            return
        with self._telemetry.span("nona.recognize", {"nona.recognizer": recognizer_label(name)}):
            yield

    @contextmanager
    def ner_inference(self) -> Iterator[None]:
        if not self._open:
            yield
            return
        with self._telemetry.span("nona.ner.inference"):
            yield

    def add(self, stage: Stage | ProxyStage, seconds: float) -> None:
        """Adds to the stage's summed time without a span: work timed piece by piece, as a stream's events
        are. Ignored after `finish`."""
        with self._lock:
            if self._open:
                self._durations[stage] = self._durations.get(stage, 0.0) + seconds

    def cache(self, *, hit: bool) -> None:
        if self._open:
            self._telemetry.metrics.cache.labels("hit" if hit else "miss").inc()

    def durations(self) -> dict[Stage | ProxyStage, float]:
        """Seconds per stage so far, summed over the messages."""
        with self._lock:
            return dict(self._durations)

    def finish(self) -> None:
        with self._lock:
            self._open = False
            durations = dict(self._durations)
        for stage, seconds in durations.items():
            self._telemetry.metrics.stage(stage, seconds)


def _tracer_provider(settings: ProxySettings) -> trace.TracerProvider:
    if settings.otlp_endpoint is None:
        return trace.NoOpTracerProvider()  # NFR-3: no endpoint, nothing leaves
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:
        raise RuntimeError(
            "observability.otlp_endpoint is set but the OTLP exporter is missing: install nona[otlp]"
        ) from None
    endpoint = settings.otlp_endpoint.rstrip("/")
    if not endpoint.endswith("/v1/traces"):
        endpoint += "/v1/traces"
    provider = TracerProvider(
        resource=Resource.create({"service.name": "nona"}),
        sampler=ParentBased(TraceIdRatioBased(settings.sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    return provider


# Log lines go out through ONE writer thread for the whole process (#128): a request only hands its line
# over, so a reader of stderr that stalls never blocks it, and every app's lines keep the order they were
# logged in.
_LOG_QUEUE_LINES = 10_000  # lines not yet written (the one being written included); past that, dropped
_LOG_DRAIN_S = 2.0  # at shutdown, and again at exit, how long what's queued may take to go out


def _stderr_descriptor(stream: TextIO) -> int | None:
    """The descriptor to write `stream` through, if it's stderr-like, on POSIX: a plain text stream over a
    real file that doesn't own its descriptor (`closefd=False`) and holds no more than a partial line
    (line-buffered or write-through), as `sys.stderr` always is, with ASCII written as is (no byte-order
    mark). Anything else (a log file, a gzip file, a socket, a block-buffered stdout, a wrapper such as a
    notebook's output or a tee, a StringIO) is written through itself, keeping its own buffer, encoder,
    newline and compression."""
    if type(stream) is not io.TextIOWrapper or os.linesep != "\n":
        return None
    # Line-buffered, or write-through over a bare FileIO: nothing but a partial line waits in it.
    if not (stream.line_buffering or (stream.write_through and type(stream.buffer) is io.FileIO)):
        return None
    raw = getattr(stream.buffer, "raw", stream.buffer)  # unbuffered (`python -u`): the FileIO itself
    if type(raw) is not io.FileIO or raw.closefd:
        return None
    try:
        if "x".encode(stream.encoding) != b"x":  # a byte-order mark (utf-16, utf-8-sig)
            return None
        return stream.fileno()
    except (OSError, ValueError, LookupError):
        return None


class _Sink:
    """Where one logger's lines go. stderr is written with `os.write` on its live descriptor: a writer stuck
    on a stalled reader then holds no lock of Python's, which at exit would abort the process ("could not
    acquire lock for <stderr>... possibly due to daemon threads"); a full non-blocking stderr is waited on; a
    later redirection of fd 2 (a log reopened after rotation) is followed. Any other stream is written through
    itself; a wrapper around stderr, or stderr on Windows, isn't safe from that abort. A write that goes out
    in part before failing (a full disk) leaves a fragment the next line is glued to."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.fd = _stderr_descriptor(stream)

    def write(self, line: str) -> None:
        # Closed, stderr's descriptor may by now be another file's, or a socket's (the stream path raises).
        if getattr(self.stream, "closed", False):
            raise ValueError("I/O operation on closed file")
        if self.fd is None:
            self.stream.write(line)
            self.stream.flush()
            return
        data = memoryview(line.encode(self.stream.encoding, "backslashreplace"))
        while data:
            try:
                data = data[os.write(self.fd, data) :]
            except BlockingIOError:  # a non-blocking stderr, full: this thread can wait for room
                time.sleep(0.01)


class _Writer:
    """The process's log writer: a queue and the thread that empties it, started on the first line. A
    forked child gets a new one (`_after_fork`): the parent's queue and lock aren't its own."""

    def __init__(self) -> None:
        self._lines: queue.SimpleQueue[tuple[_Sink, str, Counter] | threading.Event] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._pending = 0
        self._thread: threading.Thread | None = None

    def put(self, sink: _Sink, line: str, dropped: Counter) -> None:
        with self._lock:
            if self._pending >= _LOG_QUEUE_LINES:
                dropped.inc()
                return
            if self._thread is None or not self._thread.is_alive():
                # Recorded before it starts: nothing raised in between (Ctrl+C) can leave a second writer.
                previous, self._thread = (
                    self._thread,
                    threading.Thread(target=self._run, name="nona-log-writer", daemon=True),
                )
                try:
                    self._thread.start()
                except RuntimeError:  # at the thread limit, or the interpreter shutting down
                    self._thread = previous
                    dropped.inc()
                    return
            # Under the lock, lines and `flush` markers keep their order; counted once queued.
            self._lines.put((sink, line, dropped))
            self._pending += 1

    def flush(self, timeout: float) -> bool:
        """Waits until every line handed over so far went out (or was dropped); False after `timeout`."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return True
            done = threading.Event()
            self._lines.put(done)
        return done.wait(timeout)

    def _run(self) -> None:
        """One line at a time, in order. A line that fails to go out is dropped and counted, whatever the
        error: nothing may stop the thread, or every later line would pile up unwritten."""
        while True:
            item = self._lines.get()
            if isinstance(item, threading.Event):  # `flush`: everything before it went out
                item.set()
                continue
            sink, line, dropped = item
            try:
                sink.write(f"{line}\n")
            except BaseException:  # whatever a stream raises, even SystemExit: see the docstring
                dropped.inc()
            with self._lock:
                self._pending -= 1
            del item, sink  # nothing held while waiting: a sink whose logger is gone can close its copy


_WRITER = _Writer()


def _after_fork() -> None:
    global _WRITER  # the child's writer replaces the parent's
    _WRITER = _Writer()


if hasattr(os, "register_at_fork"):  # POSIX only
    os.register_at_fork(after_in_child=_after_fork)


@atexit.register
def _drain_at_exit() -> None:
    """A process ending without `Telemetry.shutdown` (the bench, a script), or with loggers already gone,
    still writes what's queued; a stalled reader gets `_LOG_DRAIN_S`, then those lines are lost."""
    _WRITER.flush(_LOG_DRAIN_S)


class _LineLogger:
    """structlog's logger: hands each rendered JSON line to the process's writer (#128). Best effort (#126): a
    line is dropped and counted when too many are waiting, when writing it fails (a broken pipe, a closed
    stream, a full disk...), or when there is no stream (started with stderr closed: `sys.stderr` is None).
    Each line goes out in one write, or one `os.write` loop. Building the line (the processors) runs in the
    caller: a bug there raises."""

    def __init__(self, stream: TextIO | None, dropped: Counter) -> None:
        self._dropped = dropped
        self._sink = _Sink(stream) if stream is not None else None

    def msg(self, message: str) -> None:
        if self._sink is None:
            self._dropped.inc()
            return
        _WRITER.put(self._sink, message, self._dropped)

    def flush(self, timeout: float) -> bool:
        return _WRITER.flush(timeout)

    # Every name a bound logger may call, whatever the level.
    log = debug = info = warn = warning = msg
    fatal = failure = err = error = critical = exception = msg


class Telemetry:
    """Spans, metrics and logs for one app. Tests pass their own tracer provider and log stream."""

    def __init__(
        self,
        *,
        tracer_provider: trace.TracerProvider | None = None,
        log_stream: TextIO | None = None,
        log_level: int = logging.INFO,
    ) -> None:
        self._provider = tracer_provider if tracer_provider is not None else trace.NoOpTracerProvider()
        self.tracer = self._provider.get_tracer("nona")
        self.metrics = Metrics()
        self._lines = _LineLogger(
            log_stream if log_stream is not None else sys.stderr, self.metrics.log_dropped
        )
        self.log: structlog.typing.FilteringBoundLogger = structlog.wrap_logger(
            self._lines,
            wrapper_class=structlog.make_filtering_bound_logger(log_level),
            processors=[
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                _allowlist,
                structlog.processors.JSONRenderer(),
            ],
        )

    @classmethod
    def from_settings(cls, settings: ProxySettings) -> Telemetry:
        level = logging.getLevelNamesMapping()[settings.log_level.upper()]
        return cls(tracer_provider=_tracer_provider(settings), log_level=level)

    def flush(self, timeout: float = 5.0) -> bool:
        """Waits until every log line so far went out (or was dropped); False if that took over `timeout`."""
        return self._lines.flush(timeout)

    def shutdown(self) -> None:
        """Writes out the queued log lines (a stalled reader gets `_LOG_DRAIN_S`, then they're left), then
        flushes and stops the span exporter, if any. Logging goes on after it: an app shuts its telemetry down
        at the end of each lifespan, and a lifespan may start again. Spans don't: a tracer provider shut down
        exports nothing more."""
        self._lines.flush(_LOG_DRAIN_S)
        shutdown = getattr(self._provider, "shutdown", None)
        if callable(shutdown):
            shutdown()

    def begin(self, request_id: str) -> RequestRecord:
        return RequestRecord(RequestObserver(self), request_id)

    @contextmanager
    def span(self, name: SpanName, attributes: Mapping[str, object] | None = None) -> Iterator[trace.Span]:
        """A span with allowlisted attributes, current while the block runs. An exception sets the ERROR
        status, without its message, and is re-raised. A stop (`stopped`: the client went away or the server
        stopped) leaves the status unset. A stage under its own deadline must set ERROR itself: the deadline's
        cancellation looks like a stop here."""
        kept, _ = allowed(SPAN_ATTRIBUTES, attributes or {})
        with self.tracer.start_as_current_span(
            name,
            attributes=kept,  # pyright: ignore[reportArgumentType]
            record_exception=False,
            set_status_on_exception=False,
        ) as current:
            try:
                yield current
            except BaseException as exc:
                if not stopped(exc):
                    current.set_status(Status(StatusCode.ERROR))
                raise

    def start_span(self, name: SpanName, attributes: Mapping[str, object] | None = None) -> trace.Span:
        """A span with allowlisted attributes, started but not made current; the caller ends it. For a span
        that outlives the block that starts it: a streamed request's ends with its body."""
        kept, _ = allowed(SPAN_ATTRIBUTES, attributes or {})
        return self.tracer.start_span(
            name,
            attributes=kept,  # pyright: ignore[reportArgumentType]
            record_exception=False,
            set_status_on_exception=False,
        )

    @staticmethod
    def annotate(current: trace.Span, attributes: Mapping[str, object]) -> None:
        kept, _ = allowed(SPAN_ATTRIBUTES, attributes)
        current.set_attributes(kept)  # pyright: ignore[reportArgumentType]
