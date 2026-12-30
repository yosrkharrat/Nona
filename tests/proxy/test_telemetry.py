"""Telemetry (ADR-0005): a span per stage, Prometheus metrics, allowlisted JSON logs, a request id on every
response. The FR-19 leak test is in `test_fr19.py`."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TextIO

import anyio
import pytest
import respx
from fastapi import Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from nona.core.observe import Stage
from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import AnonymizedConversation
from nona.core.recognizers import default_recognizers
from nona.core.recognizers.ner import NerRecognizer
from nona.proxy import telemetry as telemetry_module
from nona.proxy.app import ProxySettings, create_app
from nona.proxy.telemetry import (
    LOG_FIELDS,
    SPAN_ATTRIBUTES,
    Outcome,
    ProxyStage,
    RequestRecord,
    Source,
    Telemetry,
    source,
    stop_part,
)
from tests.core.test_ner import FakeModel
from tests.core.test_ner_batches import BatchModel
from tests.proxy.asgi_driver import client_gone_mid_stream
from tests.proxy.test_chat import TEXT, UPSTREAM, ask, completion

STAGES = ("normalize", "detect", "link", "rewrite", "upstream", "restore")


class Observed:
    def __init__(self, nona: Nona | None = None, **settings: object) -> None:
        self.spans = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.spans))
        self.logs = io.StringIO()
        self.telemetry = Telemetry(tracer_provider=provider, log_stream=self.logs)
        settings = {"upstream_base_url": UPSTREAM, **settings}
        app = create_app(ProxySettings(**settings), nona or Nona(), ner=False, telemetry=self.telemetry)  # type: ignore[arg-type]
        self.client = TestClient(app)
        self.client.__enter__()  # runs the lifespan: the upstream client
        OPEN.append(self.client)

    def finished(self) -> Sequence[ReadableSpan]:
        return self.spans.get_finished_spans()

    def lines(self) -> list[dict[str, object]]:
        assert self.telemetry.flush()
        return [json.loads(line) for line in self.logs.getvalue().splitlines()]

    def scrape(self) -> str:
        return self.client.get("/metrics").text


OPEN: list[TestClient] = []


@pytest.fixture(autouse=True)
def _close_clients() -> Iterator[None]:
    yield
    while OPEN:
        OPEN.pop().__exit__(None, None, None)


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


def chat_ok(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(json=completion("Done, PERSON_1 will be called."))


def test_every_stage_emits_its_span_in_the_request_trace(upstream: respx.MockRouter) -> None:
    chat_ok(upstream)
    o = Observed()
    assert o.client.post("/v1/chat/completions", json=ask(o.client, TEXT)).status_code == 200
    spans = o.finished()
    names = {s.name for s in spans}
    assert {f"nona.{stage}" for stage in STAGES} | {"nona.request", "nona.recognize"} <= names
    (root,) = [s for s in spans if s.name == "nona.request"]
    assert root.context is not None
    # Detection runs in a worker thread: its spans still belong to the request's trace.
    assert {s.context.trace_id for s in spans if s.context} == {root.context.trace_id}
    detect = next(s for s in spans if s.name == "nona.detect")
    assert detect.context is not None
    parents = {s.parent.span_id if s.parent else None for s in spans if s.name == "nona.recognize"}
    assert parents == {detect.context.span_id}


def test_ner_inference_has_its_span(upstream: respx.MockRouter) -> None:
    chat_ok(upstream)
    model = FakeModel({"Ahmed Ben Salem": ("person", 0.9)})
    o = Observed(Nona([*default_recognizers(), NerRecognizer(model)]))
    o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    recognizers = [s.attributes.get("nona.recognizer") for s in o.finished() if s.attributes]
    assert "ner" in recognizers
    assert "nona.ner.inference" in {s.name for s in o.finished()}


def test_a_batch_has_one_inference_span_under_a_detect_stage(upstream: respx.MockRouter) -> None:
    chat_ok(upstream)
    model = BatchModel({"Ahmed Ben Salem": ("person", 0.9)})
    o = Observed(Nona([*default_recognizers(), NerRecognizer(model)]))
    body = ask(o.client, TEXT)
    body["messages"] = [{"role": "user", "content": TEXT}, {"role": "user", "content": "Merci, à demain."}]
    assert o.client.post("/v1/chat/completions", json=body).status_code == 200
    spans = {s.context.span_id: s for s in o.finished() if s.context}
    (inference,) = [s for s in spans.values() if s.name == "nona.ner.inference"]
    assert inference.parent
    recognize = spans[inference.parent.span_id]
    assert recognize.attributes == {"nona.recognizer": "ner"}
    assert recognize.parent
    assert spans[recognize.parent.span_id].name == "nona.detect"
    assert sum(s.name == "nona.detect" for s in spans.values()) == 3  # the batch, then each message
    scrape = o.scrape()
    assert 'nona_detection_cache_requests_total{result="miss"} 2.0' in scrape
    assert 'nona_stage_duration_seconds_count{stage="detect"} 1.0' in scrape


def test_span_attributes_come_from_the_allowlist(upstream: respx.MockRouter) -> None:
    chat_ok(upstream)
    o = Observed()
    o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    for span in o.finished():
        assert set(span.attributes or {}) <= set(SPAN_ATTRIBUTES), span.name
        assert not span.events, span.name
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert root.attributes == {
        "nona.route": "/v1/chat/completions",
        "http.request.method": "POST",
        "http.response.status_code": 200,
        "nona.outcome": "ok",
        "nona.messages": 1,
        "nona.entities": 3,
        "nona.dry_run": False,
    }


def test_unknown_attribute_is_dropped() -> None:
    telemetry = Telemetry(tracer_provider=TracerProvider())
    with telemetry.span("nona.request", {"nona.route": "/v1/chat/Ahmed", "body": "Ahmed"}) as span:
        assert span.attributes == {}  # type: ignore[attr-defined]


class Failing:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def anonymize_messages(self, messages: Sequence[str]) -> AnonymizedConversation:
        raise self._error


def test_failed_span_has_no_message(upstream: respx.MockRouter) -> None:
    o = Observed(Failing(RuntimeError("Ahmed Ben Salem")))  # type: ignore[arg-type]
    assert o.client.post("/v1/chat/completions", json=ask(o.client, TEXT)).status_code == 500
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert root.attributes
    assert root.attributes["nona.outcome"] == "internal_error"
    for span in o.finished():
        assert not span.events
        assert span.status.description is None
    (line,) = o.lines()
    assert line["event"] == "internal_error"
    assert line["error_type"] == "RuntimeError"
    assert o.telemetry.flush()
    assert "Ahmed" not in o.logs.getvalue()


@pytest.mark.parametrize(
    ("nona", "path", "body", "status", "result"),
    [
        (Failing(DetectorError("gazetteer")), "/v1/chat/completions", None, 503, Outcome.FAIL_CLOSED),
        (None, "/v1/chat/completions", {"messages": "nope"}, 400, Outcome.CLIENT_ERROR),
        (None, "/v1/Ahmed-Ben-Salem", {}, 404, Outcome.CLIENT_ERROR),
    ],
)
def test_outcomes_and_request_id_on_errors(
    upstream: respx.MockRouter,
    nona: Nona | None,
    path: str,
    body: dict[str, object] | None,
    status: int,
    result: Outcome,
) -> None:
    o = Observed(nona)
    reply = o.client.post(path, json=ask(o.client, TEXT) if body is None else body)
    assert reply.status_code == status
    assert len(reply.headers["X-Nona-Request-Id"]) == 32
    route = "other" if path.startswith("/v1/Ahmed") else path
    assert f'nona_requests_total{{outcome="{result}",route="{route}"}} 1.0' in o.scrape()
    (line,) = [line for line in o.lines() if line["route"] == route]
    assert line["outcome"] == result.value
    assert line["request_id"] == reply.headers["X-Nona-Request-Id"]
    assert not upstream.calls


def test_chat_route_counts_every_outcome_from_zero() -> None:
    # #187: a series that first appears at 1 is invisible to `increase()`, so the dashboard showed 0
    # fail-closed after one. The chat route starts every outcome at 0: once Prometheus has scraped those,
    # a first fail-closed counts. Other routes (the inspection one may not even be served) appear on use.
    registry = Telemetry().metrics.registry
    for result in Outcome:
        sample = registry.get_sample_value(
            "nona_requests_total", {"route": "/v1/chat/completions", "outcome": result}
        )
        assert sample == 0
    for route in ("/v1/nona/anonymize", "/healthz"):
        assert registry.get_sample_value("nona_requests_total", {"route": route, "outcome": "ok"}) is None


def test_upstream_error_outcome(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(429, json={"error": {"message": "slow down"}})
    o = Observed()
    assert o.client.post("/v1/chat/completions", json=ask(o.client, TEXT)).status_code == 429
    assert 'nona_requests_total{outcome="upstream_error",route="/v1/chat/completions"} 1.0' in o.scrape()


def test_metrics(upstream: respx.MockRouter) -> None:
    chat_ok(upstream)
    o = Observed()
    for _ in range(2):
        o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    scrape = o.scrape()
    assert 'nona_requests_total{outcome="ok",route="/v1/chat/completions"} 2.0' in scrape
    assert 'nona_entities_total{source="gazetteer",type="PERSON"} 2.0' in scrape
    assert 'nona_entities_total{source="phonenumbers",type="PHONE"} 2.0' in scrape
    assert 'nona_entities_total{source="regex",type="EMAIL"} 2.0' in scrape
    for stage in STAGES:
        assert f'nona_stage_duration_seconds_count{{stage="{stage}"}} 2.0' in scrape
    assert "nona_overhead_seconds_count 2.0" in scrape
    assert 'nona_detection_cache_requests_total{result="miss"} 1.0' in scrape
    assert 'nona_detection_cache_requests_total{result="hit"} 1.0' in scrape


def test_metrics_can_be_turned_off() -> None:
    assert Observed(metrics=False).client.get("/metrics").status_code == 404


def test_log_line(upstream: respx.MockRouter) -> None:
    chat_ok(upstream)
    o = Observed()
    reply = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    (line,) = o.lines()
    assert set(line) <= set(LOG_FIELDS)
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert line["trace_id"] == format(root.context.trace_id, "032x")  # type: ignore[union-attr]
    assert line["entities"] == {"EMAIL": 1, "PERSON": 1, "PHONE": 1}
    assert line["overhead_ms"] == int(reply.headers["X-Nona-Overhead-Ms"])
    assert (line["event"], line["level"], line["status"], line["messages"]) == ("request", "info", 200, 1)


def test_log_allowlist_drops_unknown_fields_and_values() -> None:
    logs = io.StringIO()
    telemetry = Telemetry(log_stream=logs)
    telemetry.log.info("request", route="/v1/Ahmed", body="Ahmed", status=200, entities={"Ahmed": 1})
    telemetry.log.info("Ahmed Ben Salem")
    assert telemetry.flush()
    first, second = (json.loads(line) for line in logs.getvalue().splitlines())
    assert first == {
        "event": "request",
        "level": "info",
        "timestamp": first["timestamp"],
        "status": 200,
        "dropped_fields": 3,
    }
    assert "event" not in second
    assert second["dropped_fields"] == 1
    assert "Ahmed" not in logs.getvalue()


def _dropped(telemetry: Telemetry) -> float | None:
    return telemetry.metrics.registry.get_sample_value("nona_log_lines_dropped_total")


class _FailingStream(io.StringIO):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def write(self, s: str) -> int:
        raise self.error


def _closed() -> io.StringIO:
    stream = io.StringIO()
    stream.close()  # writing raises `ValueError: I/O operation on closed file`
    return stream


@pytest.mark.parametrize(
    "stream",
    [
        _closed(),  # stderr closed at shutdown
        _FailingStream(BrokenPipeError()),  # stderr piped into a process that exited
        _FailingStream(OSError(9, "Bad file descriptor")),  # the descriptor itself closed
        _FailingStream(UnicodeEncodeError("ascii", "é", 0, 1, "no")),  # whatever else writing raises
    ],
)
def test_log_write_failing_drops_the_line(stream: io.StringIO) -> None:
    """#126: a failing log stream is no reason to fail what logs, at any level; each dropped line counts."""
    telemetry = Telemetry(log_stream=stream, log_level=logging.DEBUG)
    log = telemetry.log
    calls = [
        log.debug,
        log.info,
        log.warning,
        log.warn,
        log.error,
        log.critical,
        log.exception,
        log.fatal,
        log.msg,
    ]
    for call in calls:
        call("request", status=200)
    log.log(logging.INFO, "request", status=200)
    assert telemetry.flush()
    assert _dropped(telemetry) == len(calls) + 1


def test_no_stderr_drops_every_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """#126: started with stderr closed (`nona serve 2>&-`), Python sets `sys.stderr` to None. Logging must
    not crash the server or fail its requests."""
    monkeypatch.setattr(sys, "stderr", None)
    telemetry = Telemetry()
    telemetry.log.info("startup", status=200)
    assert telemetry.flush()
    assert _dropped(telemetry) == 1.0


class _FailsOnce(io.StringIO):
    """Fails the second write, before any of it goes out (a broken pipe, EAGAIN, a full disk)."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.writes = 0
        self.error = error

    def write(self, s: str) -> int:
        self.writes += 1
        if self.writes == 2:
            raise self.error
        return super().write(s)


@pytest.mark.parametrize("error", [BrokenPipeError(), RuntimeError("a bug in the stream"), SystemExit(1)])
def test_writer_keeps_going_after_a_failed_write(error: BaseException) -> None:
    """#126/#128: a failed write drops that line only; the writer goes on with the next, and message and
    newline go out in one write (`print` writes them apart), so a failure can't glue two lines together."""
    stream = _FailsOnce(error)
    telemetry = Telemetry(log_stream=stream)
    for status in (200, 201, 202):
        telemetry.log.info("request", status=status)
    assert telemetry.flush()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [200, 202]
    assert _dropped(telemetry) == 1.0


class _Gate(io.StringIO):
    """The first write waits until released: a reader that stopped reading."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()

    def write(self, s: str) -> int:
        if not self.entered.is_set():
            self.entered.set()
            self.release.wait(5)
        return super().write(s)


def _logs_in_time(telemetry: Telemetry, status: int) -> bool:
    """Whether `log.info` returned within 2 s (in a thread, so a blocked call can't hang the test)."""
    call = threading.Thread(target=telemetry.log.info, args=("request",), kwargs={"status": status})
    call.start()
    call.join(2)
    return not call.is_alive()


def test_stalled_reader_doesnt_block_the_caller() -> None:
    """#128: the reader of stderr stopped reading. Logging hands the line over and returns; it goes out once
    the reader is back."""
    stream = _Gate()
    telemetry = Telemetry(log_stream=stream)
    try:
        assert _logs_in_time(telemetry, 200)
        assert stream.entered.wait(5)  # the writer is stuck on the first line
        assert _logs_in_time(telemetry, 201)
    finally:
        stream.release.set()
    assert telemetry.flush()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [200, 201]


def test_full_queue_drops_and_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """#128: with the reader stalled, lines wait, up to a bound on lines not yet written (the one being
    written included); past it, they're dropped and counted."""
    monkeypatch.setattr("nona.proxy.telemetry._LOG_QUEUE_LINES", 2)
    stream = _Gate()
    telemetry = Telemetry(log_stream=stream)
    assert telemetry.flush()  # nothing left from earlier tests
    try:
        telemetry.log.info("request", status=200)
        assert stream.entered.wait(5)  # the writer is stuck on 200
        for status in (201, 202, 203, 204):
            assert _logs_in_time(telemetry, status)
    finally:
        stream.release.set()
    assert telemetry.flush()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [200, 201]
    assert _dropped(telemetry) == 3.0


def test_shutdown_writes_what_is_queued_and_logging_goes_on() -> None:
    """An app shuts its telemetry down at the end of each lifespan, and a lifespan may start again."""
    stream = io.StringIO()
    telemetry = Telemetry(log_stream=stream)
    for status in (200, 201):
        telemetry.log.info("request", status=status)
    telemetry.shutdown()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [200, 201]
    telemetry.log.info("request", status=202)  # the next lifespan
    assert telemetry.flush()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [200, 201, 202]
    assert _dropped(telemetry) == 0.0


def test_flush_gives_up_after_its_timeout() -> None:
    """With the writer stuck on a line, `flush` returns False when its timeout is up; True once through."""
    stream = _Gate()
    telemetry = Telemetry(log_stream=stream)
    try:
        telemetry.log.info("request", status=200)
        assert stream.entered.wait(5)
        telemetry.log.info("request", status=201)
        assert not telemetry.flush(timeout=0.5)
    finally:
        stream.release.set()
    assert telemetry.flush()


_SLOW_LINES = """
import sys, time
from nona.proxy.telemetry import Telemetry

class Slow:  # a reader that takes its time: the lines are still queued when the script ends
    def write(self, s):
        time.sleep(0.05)
        return sys.stderr.write(s)

    def flush(self):
        sys.stderr.flush()

telemetry = Telemetry(log_stream=Slow())
for status in (200, 201, 202, 203, 204):
    telemetry.log.info("request", status=status)
"""


def test_queued_lines_go_out_at_exit() -> None:
    """#128: a process that ends without `shutdown` (the bench, a script) still writes what's queued."""
    command = [sys.executable, "-c", _SLOW_LINES]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)  # noqa: S603
    assert done.returncode == 0, done.stderr
    assert [json.loads(line)["status"] for line in done.stderr.splitlines()] == [200, 201, 202, 203, 204]


_COLLECTED = (
    _SLOW_LINES
    + """
del telemetry  # garbage-collected with its lines still queued
import gc
gc.collect()
"""
)


def test_collected_loggers_lines_go_out_at_exit() -> None:
    """#128: lines queued by a logger that's already gone still go out at exit."""
    command = [sys.executable, "-c", _COLLECTED]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)  # noqa: S603
    assert done.returncode == 0, done.stderr
    assert [json.loads(line)["status"] for line in done.stderr.splitlines()] == [200, 201, 202, 203, 204]


_HEALTHY_EXIT = """
import nona.proxy.telemetry as telemetry_module

telemetry_module._LOG_DRAIN_S = 120  # a drain that waits for nothing would show
telemetry = telemetry_module.Telemetry()
telemetry.log.info("request", status=200)
"""


def test_exit_doesnt_wait_on_a_healthy_stream() -> None:
    """The exit drain only waits for lines still going out; with stderr read, the process ends at once."""
    command = [sys.executable, "-c", _HEALTHY_EXIT]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)  # noqa: S603
    except subprocess.TimeoutExpired:
        pytest.fail("the exit drain waited out its timeout with nothing left to write")
    assert [json.loads(line)["status"] for line in done.stderr.splitlines()] == [200]


def test_closed_log_file_drops_the_line_and_nothing_else_gets_it(tmp_path: Path) -> None:
    """A log file closed under the logger: its descriptor number may already be another file's, or a
    socket's. Its later lines are dropped and counted, never written there."""
    first = (tmp_path / "first.log").open("w")
    telemetry = Telemetry(log_stream=first)
    telemetry.log.info("request", status=200)
    assert telemetry.flush()  # a caller closing its own log file flushes first
    first.close()
    with (tmp_path / "second.log").open("w"):  # takes the lowest free descriptor: likely the one just freed
        telemetry.log.info("request", status=201)
        assert telemetry.flush()
    assert (tmp_path / "second.log").read_text() == ""
    assert json.loads((tmp_path / "first.log").read_text())["status"] == 200
    assert _dropped(telemetry) == 1.0


_NON_BLOCKING_STDERR = """
import os
import nona.proxy.telemetry as telemetry_module

telemetry_module._LOG_DRAIN_S = 20
os.set_blocking(2, False)  # as some supervisors leave it
telemetry = telemetry_module.Telemetry()  # on sys.stderr
for _ in range(3000):  # far more than the pipe holds before the parent starts reading
    telemetry.log.info("request", status=200)
print("queued", flush=True)  # imports done, lines handed over: the parent may start reading
telemetry.shutdown()
"""


@pytest.mark.parametrize("unbuffered", [False, True])  # True: `python -u`, PYTHONUNBUFFERED (Docker images)
def test_full_non_blocking_stderr_loses_nothing(unbuffered: bool) -> None:
    """stderr non-blocking and full until its reader catches up: every line arrives, buffered or not."""
    env = (
        {**os.environ, "PYTHONUNBUFFERED": "1"}
        if unbuffered
        else {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    )
    command = [sys.executable, "-c", _NON_BLOCKING_STDERR]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as process:  # noqa: S603
        assert process.stdout is not None
        assert process.stdout.readline() == b"queued\n"
        time.sleep(0.5)  # the reader is late: the pipe fills
        assert process.stderr is not None
        out = process.stderr.read()
        assert process.wait(timeout=30) == 0
    assert len(out.splitlines()) == 3000


_FORKED = """
import io, os, sys, threading
import nona.proxy.telemetry as telemetry_module

class Stuck(io.StringIO):  # the parent's writer gets stuck on its first line
    def write(self, s):
        threading.Event().wait()

parent = telemetry_module.Telemetry(log_stream=Stuck())
parent.log.info("request", status=200)  # the writer is stuck on it
parent.log.info("request", status=201)  # queued behind it
pid = os.fork()
if pid == 0:  # the child: its own writer, nothing of the parent's queue
    child = telemetry_module.Telemetry(log_stream=sys.stdout)
    child.log.info("request", status=202)
    child.flush(5)
    sys.stdout.flush()
    os._exit(0)
os.waitpid(pid, 0)
os._exit(0)
"""


def test_forked_child_gets_a_writer_of_its_own() -> None:
    """A process forked after logging (a pre-fork server): the child doesn't inherit the parent's queue or
    lock, so its lines go out."""
    command = [sys.executable, "-W", "ignore", "-c", _FORKED]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)  # noqa: S603
    assert [json.loads(line)["status"] for line in done.stdout.splitlines()] == [202]


_STALLED_AT_EXIT = """
import nona.proxy.telemetry as telemetry_module

telemetry_module._LOG_DRAIN_S = 0.2
telemetry = telemetry_module.Telemetry()  # on sys.stderr: a pipe nobody reads
for _ in range(5000):  # far more than a pipe holds
    telemetry.log.info("request", status=200)
telemetry.shutdown()
"""


def test_stalled_reader_at_exit_exits_cleanly() -> None:
    """#128: stderr's reader stalled when the server stops. Shutdown gives up after the drain and the process
    exits: no hang, and no "could not acquire lock for <stderr>" abort from a writer stuck inside stderr."""
    command = [sys.executable, "-c", _STALLED_AT_EXIT]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:  # noqa: S603
        try:
            code = process.wait(timeout=30)  # stderr unread until then: the pipe stays full
        except subprocess.TimeoutExpired:
            process.kill()
            pytest.fail("the process hung with its stderr reader stalled")
        finally:
            assert process.stderr is not None
            process.stderr.read()
    assert code == 0


def test_shutdown_doesnt_wait_forever_on_a_stalled_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    """#128: at shutdown with the reader still stalled, what's queued gets a short while, then is left."""
    monkeypatch.setattr("nona.proxy.telemetry._LOG_DRAIN_S", 0.1)
    stream = _Gate()
    telemetry = Telemetry(log_stream=stream)
    try:
        telemetry.log.info("request", status=200)
        assert stream.entered.wait(5)
        done = threading.Thread(target=telemetry.shutdown)
        done.start()
        done.join(2)
        assert not done.is_alive()
    finally:
        stream.release.set()


def test_two_apps_lines_keep_their_order() -> None:
    """Two apps in one process logging to the same stderr: their lines come out whole and in the order they
    were logged."""
    stream = _Gate()
    first, second = Telemetry(log_stream=stream), Telemetry(log_stream=stream)
    try:
        first.log.info("request", status=200)
        assert stream.entered.wait(5)  # the writer is stuck on 200
        second.log.info("request", status=201)
        first.log.info("request", status=202)
    finally:
        stream.release.set()
    assert first.flush()
    assert second.flush()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [200, 201, 202]


def test_non_blocking_stderr_waits_instead_of_dropping() -> None:
    """A stderr left non-blocking by the parent (some supervisors do) and full: the writer waits for room
    instead of dropping the line, or leaving part of it for the next one to glue onto."""
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)
    with suppress(BlockingIOError):
        while True:  # fill the pipe
            os.write(write_end, b"x" * 4096)
    stream = open(write_end, "w", buffering=1, closefd=False)  # noqa: SIM115 - stands for sys.stderr
    received = bytearray()

    def read_three_lines() -> None:
        while received.count(b"\n") < 3:
            received.extend(os.read(read_end, 65536))

    try:
        telemetry = Telemetry(log_stream=stream)
        for status in (200, 201, 202):
            telemetry.log.info("request", status=status)
        time.sleep(0.2)  # the writer meets a full pipe
        reader = threading.Thread(target=read_three_lines, daemon=True)
        reader.start()
        reader.join(10)
        assert not reader.is_alive(), "the lines never came"
        lines = bytes(received).lstrip(b"x").splitlines()
        assert [json.loads(line)["status"] for line in lines] == [200, 201, 202]
        assert telemetry.flush()
        assert _dropped(telemetry) == 0.0
    finally:
        stream.close()
        os.close(write_end)
        os.close(read_end)


def test_writer_that_cant_start_drops_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """No thread can be started (the process at its thread limit, interpreter shutdown): the line is dropped
    and counted, never raised into the request, and logging works once a thread can start."""
    monkeypatch.setattr("nona.proxy.telemetry._WRITER", telemetry_module._Writer())  # none running yet
    stream = io.StringIO()
    telemetry = Telemetry(log_stream=stream)

    def cant_start(_self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", cant_start)
        telemetry.log.info("request", status=200)
    assert _dropped(telemetry) == 1.0
    telemetry.log.info("request", status=201)
    assert telemetry.flush()
    assert [json.loads(line)["status"] for line in stream.getvalue().splitlines()] == [201]


class _Tee(io.TextIOBase):
    """A wrapper forwarding `fileno()` to stderr's but keeping what's written (a notebook's output, a tee)."""

    def __init__(self) -> None:
        self.kept: list[str] = []

    def fileno(self) -> int:
        return 2

    def write(self, s: str) -> int:
        self.kept.append(s)
        return len(s)


def test_wrapper_that_forwards_fileno_still_gets_the_lines() -> None:
    """Only a plain text file is written through its descriptor; a wrapper sees every line."""
    stream = _Tee()
    telemetry = Telemetry(log_stream=stream)  # type: ignore[arg-type]
    telemetry.log.info("request", status=200)
    assert telemetry.flush()
    assert [json.loads(line)["status"] for line in "".join(stream.kept).splitlines()] == [200]


def test_stderr_redirected_later_is_followed(tmp_path: Path) -> None:
    """stderr doesn't own its descriptor (`closefd=False`); something may later point fd 2 elsewhere
    (a log reopened after rotation, a supervisor). The lines follow it."""
    before, after = (tmp_path / "before.log").open("w"), (tmp_path / "after.log").open("w")
    fd = os.dup(before.fileno())  # stands for fd 2
    try:
        stream = open(fd, "w", buffering=1, closefd=False)  # noqa: SIM115 - stands for sys.stderr
        telemetry = Telemetry(log_stream=stream)
        telemetry.log.info("request", status=200)
        assert telemetry.flush()
        os.dup2(after.fileno(), fd)  # the redirection
        telemetry.log.info("request", status=201)
        assert telemetry.flush()
    finally:
        os.close(fd)
        before.close()
        after.close()
    assert json.loads((tmp_path / "before.log").read_text())["status"] == 200
    assert json.loads((tmp_path / "after.log").read_text())["status"] == 201


def test_log_file_with_a_byte_order_mark_gets_it_once(tmp_path: Path) -> None:
    """A log file whose encoding writes a byte-order mark (utf-8-sig): one at the start, not one per line."""
    with (tmp_path / "nona.log").open("w", encoding="utf-8-sig") as log_file:
        telemetry = Telemetry(log_stream=log_file)
        for status in (200, 201):
            telemetry.log.info("request", status=status)
        assert telemetry.flush()
    lines = (tmp_path / "nona.log").read_text(encoding="utf-8-sig").splitlines()
    assert [json.loads(line)["status"] for line in lines] == [200, 201]


def test_text_already_in_the_stream_comes_first(tmp_path: Path) -> None:
    """What the caller wrote to the log file before handing it over, still in its buffer, comes out first."""
    with (tmp_path / "nona.log").open("w") as log_file:
        log_file.write("# nona\n")  # buffered, not flushed
        telemetry = Telemetry(log_stream=log_file)
        telemetry.log.info("request", status=200)
        assert telemetry.flush()
    header, line = (tmp_path / "nona.log").read_text().splitlines()
    assert (header, json.loads(line)["status"]) == ("# nona", 200)


def _block_buffered(fd: int) -> TextIO:
    return open(fd, "w", closefd=False)  # stands for a piped sys.stdout


def _text_buffered(fd: int) -> TextIO:
    return io.TextIOWrapper(io.FileIO(fd, "w", closefd=False))  # buffers text, over a bare FileIO


@pytest.mark.parametrize("make", [_block_buffered, _text_buffered])
def test_buffered_stream_keeps_its_order(make: Callable[[int], TextIO]) -> None:
    """A stream that doesn't own its descriptor but buffers (stdout into a pipe, or text held by the text
    layer itself): what the program printed before still comes out first, so it's written through itself."""
    read_end, write_end = os.pipe()
    stream = make(write_end)
    try:
        stream.write("printed\n")  # still in its buffer
        telemetry = Telemetry(log_stream=stream)
        telemetry.log.info("request", status=200)
        assert telemetry.flush()
        stream.flush()
        first, second = os.read(read_end, 65536).decode().splitlines()
        assert (first, json.loads(second)["status"]) == ("printed", 200)
    finally:
        stream.close()
        os.close(write_end)
        os.close(read_end)


def test_compressed_log_file_stays_compressed(tmp_path: Path) -> None:
    """A gzip text file reports its file's descriptor; writing there would skip the compressor."""
    with gzip.open(tmp_path / "nona.log.gz", "wt") as log_file:
        telemetry = Telemetry(log_stream=log_file)
        telemetry.log.info("request", status=200)
        assert telemetry.flush()
    with gzip.open(tmp_path / "nona.log.gz", "rt") as log_file:
        assert json.loads(log_file.read())["status"] == 200


def test_log_file_keeps_its_newline(tmp_path: Path) -> None:
    with (tmp_path / "nona.log").open("w", newline="\r\n") as log_file:
        telemetry = Telemetry(log_stream=log_file)
        telemetry.log.info("request", status=200)
        assert telemetry.flush()
    assert (tmp_path / "nona.log").read_bytes().endswith(b"}\r\n")


def test_lifespan_shutdown_error_is_raised_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shutdown itself fails (an exporter's shutdown raising): its error comes out, once."""
    calls: list[bool] = []

    def failing(_self: Telemetry) -> None:
        calls.append(True)
        raise RuntimeError("exporter failed")

    monkeypatch.setattr(Telemetry, "shutdown", failing)
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM), Nona(), ner=False)  # its own telemetry
    with pytest.raises(RuntimeError, match="exporter failed"), TestClient(app):
        pass
    assert calls == [True]


def test_cancelled_lifespan_still_shuts_telemetry_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lifespan torn down by cancellation (a host stopping it hard): telemetry is still shut down, so
    the spans are flushed and the log lines get their drain."""
    shut: list[bool] = []
    monkeypatch.setattr(Telemetry, "shutdown", lambda _self: shut.append(True))
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM), Nona(), ner=False)  # its own telemetry

    async def run() -> None:
        with anyio.CancelScope() as scope:
            async with app.router.lifespan_context(app):
                scope.cancel()

    anyio.run(run)
    assert shut == [True]


def test_answer_goes_out_when_the_log_write_fails(upstream: respx.MockRouter) -> None:
    """#126: a request that finishes while stderr is closed still gets its answer, not a bare 500."""
    chat_ok(upstream)
    o = Observed()
    o.logs.close()
    reply = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert reply.status_code == 200
    assert "X-Nona-Request-Id" in reply.headers
    assert "PERSON_1" not in reply.json()["choices"][0]["message"]["content"]  # restored


def test_clean_500_goes_out_when_the_log_write_fails(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#126: the clean 500 (with its request id) still goes out when its `internal_error` line can't."""
    upstream.post("/chat/completions").respond(400, json={"error": {"message": "PERSON_1 is wrong"}})

    def broken(*_args: object) -> object:
        raise RuntimeError

    monkeypatch.setattr("nona.proxy.chat._restore_json", broken)
    o = Observed()
    o.logs.close()
    reply = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert reply.status_code == 500
    assert "X-Nona-Request-Id" in reply.headers
    assert reply.json()["error"]["code"] == "nona_internal_error"


def test_no_endpoint_means_no_op_tracer() -> None:
    telemetry = Telemetry.from_settings(ProxySettings())
    with telemetry.span("nona.request") as span:
        assert not span.is_recording()


def test_otlp_endpoint_builds_an_exporter() -> None:
    telemetry = Telemetry.from_settings(
        ProxySettings(otlp_endpoint="http://localhost:4318", sample_ratio=0.5)
    )
    with telemetry.span("nona.request") as span:
        assert span.get_span_context().is_valid
    telemetry.shutdown()


def test_span_on_error_sets_status_only() -> None:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    telemetry = Telemetry(tracer_provider=provider)
    with pytest.raises(ValueError, match="Ahmed"), telemetry.span("nona.detect"):
        raise ValueError("Ahmed Ben Salem")
    (span,) = spans.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description is None
    assert not span.events


@pytest.mark.parametrize(
    ("detector", "expected"),
    [
        ("regex:email", Source.REGEX),
        ("checksum:iban", Source.CHECKSUM),
        ("context:cin", Source.CONTEXT),
        ("phonenumbers", Source.PHONENUMBERS),
        ("gazetteer", Source.GAZETTEER),
        ("ner", Source.NER),
        ("propagation", Source.PROPAGATED),
        ("look-ahead", Source.LOOK_AHEAD),
        ("denylist", Source.DENYLIST),
        ("piece", Source.PIECE),
        ("my recognizer", Source.OTHER),
    ],
)
def test_source(detector: str, expected: Source) -> None:
    assert source(detector) is expected


def test_sample_ratio_checked() -> None:
    with pytest.raises(ValueError, match="sample_ratio"):
        ProxySettings(sample_ratio=1.5)


@pytest.mark.parametrize("status", [400, 503])  # 503: the upstream's own failure, the case the order decides
def test_crash_after_an_upstream_error_is_nonas(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    upstream.post("/chat/completions").respond(status, json={"error": {"message": "PERSON_1 is wrong"}})

    def broken(*_args: object) -> object:
        raise RuntimeError

    monkeypatch.setattr("nona.proxy.chat._restore_json", broken)
    o = Observed()
    assert o.client.post("/v1/chat/completions", json=ask(o.client, TEXT)).status_code == 500
    assert 'nona_requests_total{outcome="internal_error",route="/v1/chat/completions"} 1.0' in o.scrape()
    line = next(line for line in o.lines() if line.get("route") == "/v1/chat/completions")
    assert (line["outcome"], line["error_type"]) == ("internal_error", "RuntimeError")
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert root.status.status_code is StatusCode.ERROR


@pytest.mark.parametrize(
    ("status", "result"), [(401, "client_error"), (404, "client_error"), (503, "upstream_error")]
)
def test_upstream_status_outcome(upstream: respx.MockRouter, status: int, result: str) -> None:
    upstream.post("/chat/completions").respond(status, json={"error": {"message": "no"}})
    upstream.get("/models").respond(status, json={"error": {"message": "no"}})
    o = Observed()
    o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    o.client.get("/v1/models")
    scrape = o.scrape()
    assert f'nona_requests_total{{outcome="{result}",route="/v1/chat/completions"}} 1.0' in scrape
    assert f'nona_requests_total{{outcome="{result}",route="/v1/models"}} 1.0' in scrape


@pytest.mark.parametrize(
    ("nona", "status_code"),
    [
        (None, StatusCode.UNSET),
        (Failing(DetectorError("gazetteer")), StatusCode.ERROR),
        (Failing(KeyError()), StatusCode.ERROR),
    ],
)
def test_root_span_status(upstream: respx.MockRouter, nona: Nona | None, status_code: StatusCode) -> None:
    chat_ok(upstream)
    o = Observed(nona)
    o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert root.status.status_code is status_code
    assert root.status.description is None


def test_finished_observer_records_nothing() -> None:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    telemetry = Telemetry(tracer_provider=provider)
    watch = telemetry.begin("0" * 32).observer
    watch.finish()
    with watch.stage(Stage.DETECT), watch.recognizer("gazetteer"), watch.ner_inference():
        watch.cache(hit=True)
    assert not spans.get_finished_spans()
    assert telemetry.metrics.cache.labels("hit")._value.get() == 0  # pyright: ignore[reportAttributeAccessIssue]


class Stop(BaseException):
    """Not an `Exception`, like `SystemExit` or `KeyboardInterrupt`: the server stopping."""


def _group_with_a_failure() -> BaseException:
    return BaseExceptionGroup("task group", [RuntimeError(), asyncio.CancelledError()])


@pytest.mark.parametrize(
    ("error", "result", "status_code"),
    [
        (asyncio.CancelledError(), "cancelled", StatusCode.UNSET),
        (Stop(), "cancelled", StatusCode.UNSET),
        (BaseExceptionGroup("task group", [asyncio.CancelledError()]), "cancelled", StatusCode.UNSET),
        (_group_with_a_failure(), "internal_error", StatusCode.ERROR),
    ],
)
def test_stopped_request_is_counted_and_logged(
    error: BaseException, result: str, status_code: StatusCode
) -> None:
    """Stopped from outside (client gone, Ctrl+C, shutdown): the middleware itself is interrupted
    mid-request. Counted and logged as cancelled, not as a failure; a group with a real error in it is
    Nona's failure."""
    o = Observed()
    app = o.client.app
    dispatch = next(m.kwargs["dispatch"] for m in app.user_middleware)  # type: ignore[attr-defined]

    async def call_next(_request: Request) -> Response:
        raise error

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/healthz",
        "headers": [],
        "query_string": b"",
        "app": app,
    }
    with pytest.raises(type(error)):
        asyncio.run(dispatch(Request(scope), call_next))
    assert f'nona_requests_total{{outcome="{result}",route="/healthz"}} 1.0' in o.scrape()
    line = next(line for line in o.lines() if line["outcome"] == result)
    assert "status" not in line
    assert line.get("error_type") == ("RuntimeError" if result == "internal_error" else None)
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert root.status.status_code is status_code  # a client hanging up isn't a failure (ADR-0005)
    assert root.attributes is not None
    assert root.attributes["nona.outcome"] == result


def test_failed_group_logs_what_failed() -> None:
    """A group of plain errors gets the clean 500, logged under the failing member's class name."""
    o = Observed()
    app = o.client.app
    dispatch = next(m.kwargs["dispatch"] for m in app.user_middleware)  # type: ignore[attr-defined]

    async def call_next(_request: Request) -> Response:
        raise ExceptionGroup("task group", [RuntimeError(), RuntimeError()])

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/healthz",
        "headers": [],
        "query_string": b"",
        "app": app,
    }
    assert asyncio.run(dispatch(Request(scope), call_next)).status_code == 500
    line = next(line for line in o.lines() if line["outcome"] == "internal_error")
    assert line["error_type"] == "RuntimeError"


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (asyncio.CancelledError(), StatusCode.UNSET),
        (Stop(), StatusCode.UNSET),
        (KeyError(), StatusCode.ERROR),
        (_group_with_a_failure(), StatusCode.ERROR),
    ],
)
def test_span_status(error: BaseException, status_code: StatusCode) -> None:
    """Stage spans too: an `Exception` sets ERROR; a stop (any other `BaseException`) leaves it unset."""
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    telemetry = Telemetry(tracer_provider=provider)
    with pytest.raises(type(error)), telemetry.span("nona.upstream"):
        raise error
    (span,) = spans.get_finished_spans()
    assert span.status.status_code is status_code


def _dispatch_raising(o: Observed, error: BaseException) -> BaseException:
    """Runs the middleware with `call_next` raising `error`; what escaped it (#121)."""
    app = o.client.app
    dispatch = next(m.kwargs["dispatch"] for m in app.user_middleware)  # type: ignore[attr-defined]

    async def call_next(_request: Request) -> Response:
        raise error

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/healthz",
        "headers": [],
        "query_string": b"",
        "app": app,
    }
    try:
        asyncio.run(dispatch(Request(scope), call_next))
    except BaseException as escaped:
        return escaped
    pytest.fail("nothing escaped the middleware")


def test_failure_during_cancellation_reraises_only_the_stop() -> None:
    """#121: uvicorn logs what escapes the app with its traceback. A failing member's message can quote the
    request, so only the stop goes on; the failure is logged by class name only."""
    o = Observed()
    failure = RuntimeError("Ahmed Ben Salem 22 123 456")
    escaped = _dispatch_raising(o, BaseExceptionGroup("task group", [failure, asyncio.CancelledError()]))
    assert isinstance(escaped, BaseExceptionGroup)
    assert not escaped.split(Exception)[0]  # no failing member left
    printed = "".join(traceback.format_exception(escaped))
    assert "Ahmed" not in printed
    assert "22 123 456" not in printed
    line = next(line for line in o.lines() if line["outcome"] == "internal_error")
    assert line["error_type"] == "RuntimeError"


@pytest.mark.parametrize("error", [asyncio.CancelledError(), Stop()])
def test_plain_stop_reraised_unchanged(error: BaseException) -> None:
    assert _dispatch_raising(Observed(), error) is error


class _BrokenLog:
    """A log whose every call raises: a bug in the log pipeline, not a gone stream (that one the logger
    drops itself, #126)."""

    def info(self, *_args: object, **_fields: object) -> None:
        raise RuntimeError("log broke")

    error = info


@pytest.mark.parametrize("error", [asyncio.CancelledError(), Stop()])
def test_closed_log_stream_on_a_stop_keeps_the_stop(error: BaseException) -> None:
    """#122 + #126 end to end: stderr closed while the request is stopped. The stop escapes unchanged and the
    line is counted as dropped."""
    o = Observed()
    o.logs.close()
    assert _dispatch_raising(o, error) is error
    assert o.telemetry.flush()
    assert _dropped(o.telemetry) == 1.0


@pytest.mark.parametrize("error", [asyncio.CancelledError(), Stop()])
def test_log_failing_on_a_stop_keeps_the_stop(error: BaseException, monkeypatch: pytest.MonkeyPatch) -> None:
    """#122: writing the log line fails while the request is stopped, but the stop is still what escapes,
    and the request stays a quiet cancel."""
    o = Observed()
    monkeypatch.setattr(o.telemetry, "log", _BrokenLog())
    assert _dispatch_raising(o, error) is error
    root = next(s for s in o.finished() if s.name == "nona.request")
    assert root.status.status_code is StatusCode.UNSET
    counted = o.telemetry.metrics.registry.get_sample_value(
        "nona_requests_total", {"route": "/healthz", "outcome": "cancelled"}
    )
    assert counted == 1.0


def test_annotate_failing_on_a_stop_keeps_the_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """#122: whatever telemetry raises while a request is stopped, the stop is what escapes."""
    o = Observed()

    def broken(*_args: object) -> None:
        raise RuntimeError("telemetry broke")

    monkeypatch.setattr(o.telemetry, "annotate", broken)
    stop = asyncio.CancelledError()
    assert _dispatch_raising(o, stop) is stop
    assert [line["outcome"] for line in o.lines()] == ["cancelled"]  # still counted and logged


def test_telemetry_failing_on_a_failed_group_reraises_only_the_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """#122 on the #121 path: a group with a real failure, and telemetry failing too. Only the stop goes on,
    with neither failure in what uvicorn would print."""
    o = Observed()

    def broken(*_args: object) -> None:
        raise RuntimeError("telemetry broke")

    monkeypatch.setattr(o.telemetry, "annotate", broken)
    monkeypatch.setattr(o.telemetry, "log", _BrokenLog())
    failure = RuntimeError("Ahmed Ben Salem")
    escaped = _dispatch_raising(o, BaseExceptionGroup("task group", [failure, asyncio.CancelledError()]))
    assert isinstance(escaped, BaseExceptionGroup)
    assert not escaped.split(Exception)[0]  # no failing member left
    printed = "".join(traceback.format_exception(escaped))
    assert "telemetry broke" not in printed
    assert "log broke" not in printed
    assert "Ahmed" not in printed
    counted = o.telemetry.metrics.registry.get_sample_value(
        "nona_requests_total", {"route": "/healthz", "outcome": "internal_error"}
    )
    assert counted == 1.0


def _cancelled_while_handling(message: str) -> asyncio.CancelledError:
    """A cancellation raised inside an `except` block: its `__context__` is the error being handled."""
    try:
        try:
            raise RuntimeError(message)
        except RuntimeError:
            raise asyncio.CancelledError  # noqa: B904 - chained on purpose
    except asyncio.CancelledError as stop:
        return stop


@pytest.mark.parametrize(
    "error",
    [
        BaseExceptionGroup("g", [RuntimeError("x"), _cancelled_while_handling("Ahmed Ben Salem")]),
        BaseExceptionGroup("Ahmed Ben Salem", [RuntimeError("x"), asyncio.CancelledError()]),
        _cancelled_while_handling("Ahmed Ben Salem"),
        BaseExceptionGroup("Ahmed Ben Salem", [asyncio.CancelledError()]),
        asyncio.CancelledError("Ahmed Ben Salem"),
    ],
)
def test_what_escapes_carries_no_text(error: BaseException) -> None:
    """#121, review of #123: a kept stop can chain the failure it interrupted, and a group's own message or
    notes can quote anything. What goes on to uvicorn is a fresh stop."""
    if isinstance(error, BaseExceptionGroup):
        error.add_note("Ahmed Ben Salem")
    escaped = _dispatch_raising(Observed(), error)
    assert "Ahmed" not in "".join(traceback.format_exception(escaped))
    assert not isinstance(escaped, Exception)


def _through_the_stack(o: Observed, error: BaseException) -> BaseException:
    """A route raising `error`, called through the whole ASGI app (Starlette's middleware runs the route in a
    task group of its own); what escaped the app."""
    app = o.client.app

    @app.get("/boom")  # type: ignore[attr-defined]
    async def boom() -> None:
        raise error

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
        "path": "/boom", "raw_path": b"/boom", "root_path": "", "query_string": b"", "headers": [],
        "client": ("127.0.0.1", 1), "server": ("testserver", 80),
    }  # fmt: skip
    sent: list[object] = []

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: object) -> None:
        sent.append(message)

    try:
        asyncio.run(app(scope, receive, send))  # type: ignore[arg-type]
    except BaseException as escaped:
        return escaped
    pytest.fail("nothing escaped the app")


def test_group_from_a_route_reaches_the_server_without_text() -> None:
    """Review of #123: a route's group skips the middleware's own `except` (Starlette's task group re-raises
    it from outside), so it is cleaned below the middleware too."""
    o = Observed()
    error = BaseExceptionGroup("g", [RuntimeError("Ahmed Ben Salem 22 123 456"), asyncio.CancelledError()])
    escaped = _through_the_stack(o, error)
    printed = "".join(traceback.format_exception(escaped))
    assert "Ahmed" not in printed
    assert "22 123 456" not in printed
    line = next(line for line in o.lines() if line.get("route") == "other")
    assert line["outcome"] == "internal_error"
    assert line["error_type"] == "RuntimeError"


def test_fresh_stops_stay_anyio_cancellations() -> None:
    """anyio recognises its own cancellation by a message on the CancelledError or one in its `__context__`
    chain; a fresh copy must keep that, or an enclosing cancel scope won't absorb it."""
    from anyio._backends._asyncio import is_anyio_cancellation

    marked = asyncio.CancelledError("Cancelled via cancel scope 10ab")
    rest = stop_part(BaseExceptionGroup("g", [RuntimeError("x"), marked]))
    assert isinstance(rest, BaseExceptionGroup)
    (member,) = rest.exceptions
    assert isinstance(member, asyncio.CancelledError)
    assert is_anyio_cancellation(member)


@pytest.mark.parametrize(("code", "kept"), [("fatal", 1), (3, 3), (None, None)])
def test_fresh_system_exit_keeps_failing(code: object, kept: object) -> None:
    rest = stop_part(BaseExceptionGroup("g", [RuntimeError("x"), SystemExit(code)]))
    assert isinstance(rest, BaseExceptionGroup)
    (member,) = rest.exceptions
    assert isinstance(member, SystemExit)
    assert member.code == kept


# --- streamed responses (#131) -----------------------------------------------------------------------------


def _streamed(o: Observed, body: Callable[[RequestRecord], AsyncIterator[bytes]]) -> None:
    """A route `/s` (labelled `other`) that streams `body`, as the chat route does for `stream: true`."""

    async def route(request: Request) -> StreamingResponse:
        record: RequestRecord = request.state.record
        record.stream = True
        return StreamingResponse(body(record), media_type="text/event-stream")

    o.client.app.add_api_route("/s", route)  # type: ignore[attr-defined]


def test_stream_span_and_log_close_when_the_body_ends() -> None:
    o = Observed()
    last_chunk_ns: list[int] = []

    async def body(record: RequestRecord) -> AsyncIterator[bytes]:
        for chunk in (b"a", b"b", b"c"):
            await anyio.sleep(0.05)
            last_chunk_ns[:] = [time.time_ns()]
            yield chunk
        record.error_code = "nona_upstream_timeout"

    _streamed(o, body)
    reply = o.client.get("/s")
    assert reply.status_code == 200
    assert reply.content == b"abc"
    (line,) = o.lines()
    assert line["outcome"] == "upstream_error"
    assert line["status"] == 200
    assert isinstance(line["duration_ms"], int)
    assert line["duration_ms"] >= 100
    assert reply.headers["X-Nona-Request-Id"] == line["request_id"]
    (root,) = [s for s in o.finished() if s.name == "nona.request"]
    assert root.end_time is not None
    assert root.end_time > last_chunk_ns[0]
    assert root.status.status_code is StatusCode.ERROR
    counted = o.telemetry.metrics.registry.get_sample_value(
        "nona_requests_total", {"route": "other", "outcome": "upstream_error"}
    )
    assert counted == 1.0


def test_stream_internal_error_is_logged_by_class_name() -> None:
    o = Observed()

    async def body(record: RequestRecord) -> AsyncIterator[bytes]:
        yield b"a"
        record.error_code, record.failure = "nona_internal_error", "KeyError"

    _streamed(o, body)
    assert o.client.get("/s").status_code == 200
    (line,) = o.lines()
    assert line["event"] == "internal_error"
    assert line["error_type"] == "KeyError"
    assert line["outcome"] == "internal_error"


def test_stream_child_spans_parent_to_the_request() -> None:
    o = Observed()

    async def body(record: RequestRecord) -> AsyncIterator[bytes]:
        with record.observer.stage(ProxyStage.RESTORE):
            yield b"a"

    _streamed(o, body)
    o.client.get("/s")
    (root,) = [s for s in o.finished() if s.name == "nona.request"]
    (restore,) = [s for s in o.finished() if s.name == "nona.restore"]
    assert root.context is not None
    assert restore.parent is not None
    assert restore.parent.span_id == root.context.span_id


def _hanging(o: Observed, *, second: bool) -> list[str]:
    """`/s` sends one chunk, then waits for ever: after a moment, with `second`, it sends one more first.
    What its `finally` saw."""
    ran: list[str] = []

    async def body(_record: RequestRecord) -> AsyncIterator[bytes]:
        try:
            yield b"a"
            if second:
                await anyio.sleep(0.05)
                yield b"b"
            await anyio.sleep_forever()
        finally:
            ran.append("finally")

    _streamed(o, body)
    return ran


def test_client_gone_mid_stream_is_cancelled() -> None:
    """uvicorn 0.54: the route's `StreamingResponse` sees the disconnect and stops its generator; the body
    then just ends, and what is sent after it is dropped."""
    o = Observed()
    ran = _hanging(o, second=False)
    gone = client_gone_mid_stream(o.client.app, "/s")  # type: ignore[arg-type]
    assert gone.escaped is None
    assert ran == ["finally"]
    (line,) = o.lines()
    assert line["outcome"] == "cancelled"
    assert line["status"] == 200
    assert "error_type" not in line
    (root,) = [s for s in o.finished() if s.name == "nona.request"]
    assert root.status.status_code is StatusCode.UNSET
    counted = o.telemetry.metrics.registry.get_sample_value(
        "nona_requests_total", {"route": "other", "outcome": "cancelled"}
    )
    assert counted == 1.0


def test_client_gone_with_a_raising_send_is_cancelled() -> None:
    """ASGI spec 2.4: nobody listens for the disconnect; the next chunk's `send` raises `OSError`."""
    o = Observed()
    ran = _hanging(o, second=True)
    gone = client_gone_mid_stream(o.client.app, "/s", send_raises=True)  # type: ignore[arg-type]
    assert isinstance(gone.escaped, OSError)
    assert ran == ["finally"]
    (line,) = o.lines()
    assert line["outcome"] == "cancelled"
    assert line["status"] == 200
    (root,) = [s for s in o.finished() if s.name == "nona.request"]
    assert root.status.status_code is StatusCode.UNSET


def test_observer_add_sums_without_a_span() -> None:
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    telemetry = Telemetry(tracer_provider=provider)
    watch = telemetry.begin("0" * 32).observer
    watch.add(ProxyStage.RESTORE, 0.1)
    watch.add(ProxyStage.RESTORE, 0.1)
    assert watch.durations()[ProxyStage.RESTORE] == pytest.approx(0.2)
    assert not spans.get_finished_spans()
    watch.finish()
    watch.add(ProxyStage.RESTORE, 0.1)
    assert watch.durations()[ProxyStage.RESTORE] == pytest.approx(0.2)


def test_stream_failing_on_the_way_is_an_internal_error() -> None:
    """The response's call raises something that isn't a stop or a client gone: Nona's failure, logged by
    class name, and what was raised goes on."""
    o = Observed()
    app = o.client.app
    dispatch = next(m.kwargs["dispatch"] for m in app.user_middleware)  # type: ignore[attr-defined]

    async def chunks() -> AsyncIterator[bytes]:
        yield b"a"

    async def call_next(request: Request) -> Response:
        request.state.record.stream = True
        return StreamingResponse(chunks())

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: object) -> None:
        raise RuntimeError("Ahmed Ben Salem")

    async def run() -> None:
        scope = {
            "type": "http",
            "asgi": {"spec_version": "2.4"},  # no disconnect listener, which would spin on this `receive`
            "method": "GET",
            "path": "/healthz",
            "headers": [],
            "query_string": b"",
            "app": app,
        }
        response = await dispatch(Request(scope), call_next)
        await response(scope, receive, send)

    with pytest.raises(RuntimeError, match="Ahmed"):
        asyncio.run(run())
    (line,) = o.lines()
    assert line["outcome"] == "internal_error"
    assert line["error_type"] == "RuntimeError"
    assert line["status"] == 200
    (root,) = [s for s in o.finished() if s.name == "nona.request"]
    assert root.status.status_code is StatusCode.ERROR
