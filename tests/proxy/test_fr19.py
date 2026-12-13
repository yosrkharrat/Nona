"""FR-19 (ADR-0005, deep dive G): no gold value, nor a hash of one, appears in Nona's telemetry.

Every `dev` conversation goes through the app: answers that echo the masked prompt (so restore runs),
upstream errors that quote it, dry runs; then once more streamed, the echo cut every 3 characters. Then
requests built to provoke a leak: personal data in the path, in a header, in a body the app refuses, and in
the message of a detector's exception. The haystack is every span
(name, attributes, events, status, resource), every log line (Nona's JSON logs, and every stdlib logger at
DEBUG, httpx's included), and a `/metrics` scrape. uvicorn doesn't run here: its access log prints the path
and query string, so `nona serve` (#114) must turn it off.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nona.bench.dataset import Conversation, load_jsonl
from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import AnonymizedConversation
from nona.proxy.app import ProxySettings, create_app
from nona.proxy.telemetry import Telemetry
from tests.proxy.sse_answers import chunks, sse
from tests.proxy.test_chat import UPSTREAM, completion

DEV = Path(__file__).resolve().parents[2] / "bench" / "data" / "dev.jsonl"
BASE = "http://127.0.0.1:8787"  # a local name in `Host`, so the inspection route answers (#180)


def gold_values(conversations: Sequence[Conversation]) -> set[str]:
    values: set[str] = set()
    for c in conversations:
        public = {e.id for e in c.entities if e.public}
        values.update(e.value for e in c.entities if not e.public)
        values.update(m.text for t in c.turns for m in t.mentions if m.entity not in public)
    return values


def needles(values: set[str]) -> list[str]:
    """Each value, and its hex digests (as written and case-folded): a hash of a value is a leak too."""
    out = set(values)
    for value in values:
        for form in {value, value.casefold()}:
            data = form.encode()
            out.update(h(data).hexdigest() for h in (hashlib.md5, hashlib.sha1, hashlib.sha256))
    return sorted(out)


def _recorded(span: ReadableSpan) -> str:
    """Everything a span exports that isn't an id or a time."""
    events = [(e.name, dict(e.attributes or {})) for e in span.events]
    resource = dict(span.resource.attributes)
    status = (span.status.status_code.name, span.status.description)
    return json.dumps([span.name, dict(span.attributes or {}), events, status, resource], ensure_ascii=False)


class Echo:
    """The upstream: answers with the last message it received (placeholders), or an error quoting it."""

    def __init__(self) -> None:
        self.errors = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent = body["messages"][-1]["content"]
        if self.errors:
            return httpx.Response(400, json={"error": {"message": f"bad prompt: {sent}", "type": "x"}})
        answer = completion(f"About {sent}: done.")
        if body.get("stream"):  # cut every 3 characters, so placeholders arrive in pieces
            events = sse(chunks(answer, range(3, len(f"About {sent}: done."), 3)))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=events)
        return httpx.Response(200, json=answer)


class Leaking:
    """A detector whose error message quotes the text."""

    def anonymize_messages(self, messages: Sequence[str]) -> AnonymizedConversation:
        raise DetectorError(messages[-1]) from ValueError(messages[-1])


class Crashing:
    def anonymize_messages(self, messages: Sequence[str]) -> AnonymizedConversation:
        raise KeyError(messages[-1])


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


def test_no_gold_value_in_telemetry(upstream: respx.MockRouter, caplog: pytest.LogCaptureFixture) -> None:
    conversations = load_jsonl(DEV)
    spans = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    logs = io.StringIO()
    telemetry = Telemetry(tracer_provider=provider, log_stream=logs, log_level=logging.DEBUG)
    settings = ProxySettings(upstream_base_url=UPSTREAM)
    echo = Echo()
    upstream.post("/chat/completions").mock(side_effect=echo)
    upstream.get("/models").respond(json={"object": "list", "data": []})
    caplog.set_level(logging.DEBUG)

    requests = 0
    app = create_app(settings, Nona(), ner=False, telemetry=telemetry)
    # loopback, so the inspection route answers (it returns values; its logs and spans must not)
    with TestClient(app, base_url=BASE, client=("127.0.0.1", 50000)) as client:
        for i, c in enumerate(conversations):
            body = {"model": "m", "messages": [{"role": t.role, "content": t.text} for t in c.turns]}
            echo.errors = i % 5 == 0
            headers = {"X-Nona-Dry-Run": "true"} if i % 7 == 0 else {}
            client.post("/v1/chat/completions", json=body, headers=headers)
            assert client.post("/v1/nona/anonymize", json={"text": c.turns[0].text}).status_code == 200
            requests += 2
        for i, c in enumerate(conversations):  # once more, streamed
            body = {
                "model": "m",
                "messages": [{"role": t.role, "content": t.text} for t in c.turns],
                "stream": True,
            }
            echo.errors = i % 5 == 0
            response = client.post("/v1/chat/completions", json=body)
            assert response.status_code == (400 if echo.errors else 200)
            assert response.headers["content-type"].startswith(
                "application/json" if echo.errors else "text/event-stream"
            )
            requests += 1
        # ASCII, so it can go in a header as is
        value = next(
            e.value for c in conversations for e in c.entities if "@" in e.value and e.value.isascii()
        )
        hostile = [
            client.post(f"/v1/{value}", json={}),
            client.get(f"/v1/models?user={value}"),
            client.post("/v1/chat/completions", json={"model": value, "messages": value}),
            client.post("/v1/chat/completions", content=value.encode()),
            client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": value}]},
                headers={"X-Nona-Policy": value, "X-Nona-Dry-Run": value},
            ),
            client.post("/v1/nona/anonymize", json={"text": value, "policy": value}),
            client.post("/v1/nona/anonymize", json={"text": value, value: value}),
        ]
        requests += len(hostile)
        scrape = client.get("/metrics").text
        requests += 1
    for nona in (Leaking(), Crashing()):
        app = create_app(settings, nona, ner=False, telemetry=telemetry)  # type: ignore[arg-type]
        with TestClient(app, base_url=BASE, client=("127.0.0.1", 50000)) as client:
            status = client.post(
                "/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": value}]}
            ).status_code
            assert status in (500, 503)
            assert client.post("/v1/nona/anonymize", json={"text": value}).status_code in (500, 503)
            requests += 2

    finished = spans.get_finished_spans()
    assert telemetry.flush()
    log_lines = logs.getvalue().splitlines()
    assert len(log_lines) == requests  # one line per request, nothing else
    assert sum(s.name == "nona.request" for s in finished) == requests
    haystack = "\n".join(
        [
            *(_recorded(span) for span in finished),
            *log_lines,
            *(
                f"{r.name} {r.levelname} {r.getMessage()} {r.exc_text or ''}"
                for r in caplog.records
                if f"{BASE}/" not in r.getMessage()  # the test client logging its own requests
            ),
            scrape,
        ]
    )
    folded = haystack.casefold()
    leaks = [  # a plain substring search first: thousands of regexes over the haystack are slow
        n
        for n in needles(gold_values(conversations))
        if n.casefold() in folded and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", haystack, re.IGNORECASE)
    ]
    assert not leaks, leaks[:10]
