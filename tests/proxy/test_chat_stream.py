"""`stream: true` through `POST /v1/chat/completions` (spec §5.3 to §5.6): an upstream event stream restored
event by event, whatever its byte split; answers that aren't an event stream go through the non-streaming
path; a stream failing on the way ends with one `error` event and no `[DONE]`."""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anyio
import httpcore
import httpx
import pytest
import respx

from nona.proxy.errors import error_body
from nona.proxy.sse import EventDecoder
from nona.proxy.stream import ChunkRewriter
from tests.proxy.asgi_driver import client_gone_mid_stream
from tests.proxy.sse_answers import assemble, chunks, sse, tool_completion
from tests.proxy.test_chat import TEXT, UPSTREAM, ask, completion
from tests.proxy.test_telemetry import OPEN, Observed

CONTENT = "C'est réglé : PERSON_1 a été appelé au PHONE_1, merci."
ANSWER: dict[str, Any] = completion(CONTENT)
# per event: "C'est réglé : ", "PERSON_1 a été appelé au PHO", "NE_1, merci." (one placeholder whole in an
# event, one cut between two)
CUTS = [CONTENT.index("PERSON_1"), CONTENT.index("NE_1")]
SSE = {"content-type": "text/event-stream"}


@pytest.fixture(autouse=True)
def _close_clients() -> Iterator[None]:
    yield
    while OPEN:
        OPEN.pop().__exit__(None, None, None)


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


class Chunks(httpx.AsyncByteStream):
    """An upstream body sent in `parts`, then raising `then` or hanging for ever if asked. Notes whether its
    iteration ended (`finished`) and whether the response was closed (`closed`); closing raises
    `close_raises` if given (a connection reset while closing, which httpx doesn't map)."""

    def __init__(
        self,
        parts: list[bytes],
        *,
        then: Exception | None = None,
        hang: bool = False,
        close_raises: Exception | None = None,
    ) -> None:
        self.parts, self.then, self.hang, self.close_raises = parts, then, hang, close_raises
        self.finished = self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            for part in self.parts:
                await anyio.sleep(0)
                yield part
            if self.then is not None:
                raise self.then
            if self.hang:
                await anyio.sleep_forever()
        finally:
            self.finished = True

    async def aclose(self) -> None:
        self.closed = True
        if self.close_raises is not None:
            raise self.close_raises


def streamed(parts: list[bytes], **kwargs: Any) -> tuple[httpx.Response, Chunks]:
    body = Chunks(parts, **kwargs)
    return httpx.Response(200, headers=SSE, stream=body), body


def split(body: bytes, how: str) -> list[bytes]:
    """`body` cut into network reads: whole, a byte at a time, or in the middle of every `data:`, every `é`
    or every `PERSON_1`."""
    if how == "whole":
        return [body]
    if how == "per_byte":
        return [body[i : i + 1] for i in range(len(body))]
    marker = {"inside_data": b"data:", "inside_multibyte": "é".encode(), "inside_placeholder": b"PERSON_1"}[
        how
    ]
    cuts, start = [0], body.find(marker)
    assert start >= 0
    while start >= 0:
        cuts.append(start + len(marker) // 2)
        start = body.find(marker, start + 1)
    cuts.append(len(body))
    return [body[a:b] for a, b in itertools.pairwise(cuts) if b > a]


def events(body: bytes) -> list[str]:
    decoder = EventDecoder()
    return [event.data or "" for event in decoder.feed(body) + decoder.end()]


def both_ways(upstream: respx.MockRouter, answer: dict[str, Any], parts: list[bytes]) -> None:
    """The upstream answers `parts` as an event stream to a streamed request, `answer` as JSON otherwise."""

    def reply(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content).get("stream"):
            return streamed(parts)[0]
        return httpx.Response(200, json=answer)

    upstream.post("/chat/completions").mock(side_effect=reply)


@pytest.mark.parametrize(
    "how", ["whole", "inside_data", "inside_multibyte", "inside_placeholder", "per_byte"]
)
def test_stream_assembles_like_the_non_streaming_answer(upstream: respx.MockRouter, how: str) -> None:
    both_ways(upstream, ANSWER, split(sse(chunks(ANSWER, CUTS)), how))
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    whole = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-nona-entities"] == "EMAIL=1,PERSON=1,PHONE=1"
    assert len(response.headers["x-nona-request-id"]) == 32
    assert int(response.headers["x-nona-overhead-ms"]) >= 0
    assert assemble(response.content)["choices"] == whole.json()["choices"]
    assert whole.json()["choices"][0]["message"]["content"] == (
        "C'est réglé : Ahmed Ben Salem a été appelé au +216 22 123 456, merci."
    )
    assert response.content.endswith(b"data: [DONE]\n\n")
    line = o.lines()[0]
    assert line["outcome"] == "ok"
    assert isinstance(line["overhead_ms"], int)


def test_n2_tool_calls_and_usage(upstream: respx.MockRouter) -> None:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "send", "arguments": '{"to": "PERSON_1\\u0627", "tel": "PHONE_1"}'},
    }
    answer = tool_completion([call])
    second = {
        "index": 1,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Appelle PHONE_1."},
    }
    answer["choices"] = [*answer["choices"], second]
    upstream_chunks = chunks(answer, range(3, 60, 3))
    both_ways(upstream, answer, split(sse(upstream_chunks), "per_byte"))
    o = Observed()
    extra = {"n": 2, "stream_options": {"include_usage": True}}
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True, **extra))
    whole = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, n=2)).json()
    assembled = assemble(response.content)
    assert assembled["choices"] == whole["choices"]
    arguments = assembled["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert arguments == whole["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert "Ahmed Ben Salem" not in arguments  # `PERSON_1` glued to a letter: kept masked
    usage = [json.loads(e) for e in events(response.content) if e.startswith("{") and '"usage"' in e]
    assert usage == [upstream_chunks[-1]]


def test_upstream_error_event_is_restored(upstream: respx.MockRouter) -> None:
    failed = {"error": {"message": "refused for PERSON_1", "type": "server_error", "code": None}}
    body = sse(chunks(completion("Je "), [])[:2]) + f"data: {json.dumps(failed)}\n\n".encode()
    upstream.post("/chat/completions").mock(return_value=streamed(split(body, "per_byte"))[0])
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert response.status_code == 200
    error = json.loads(events(response.content)[-1])
    assert error["error"]["message"] == "refused for Ahmed Ben Salem"


def test_upstream_ignoring_stream_gets_json(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("PERSON_1 confirme."))
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json()["choices"][0]["message"]["content"] == "Ahmed Ben Salem confirme."
    assert o.lines()[0]["outcome"] == "ok"


def test_upstream_error_status_gets_json(upstream: respx.MockRouter) -> None:
    failed = {"error": {"message": "slow down, PERSON_1", "type": "rate_limit", "code": None}}
    upstream.post("/chat/completions").respond(429, json=failed, headers={"retry-after": "2"})
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.json()["error"]["message"] == "slow down, Ahmed Ben Salem"
    assert o.lines()[0]["outcome"] == "upstream_error"


def test_dry_run_with_stream_returns_the_preview(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    o = Observed()
    response = o.client.post(
        "/v1/chat/completions", json=ask(o.client, TEXT, stream=True), headers={"X-Nona-Dry-Run": "true"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json()["stream"] is True
    assert response.json()["messages"][0]["content"] == "Appelle PERSON_1 au PHONE_1, mail EMAIL_1"
    assert not route.called


@pytest.mark.parametrize(
    ("raised", "code", "message"),
    [
        (httpx.ReadTimeout("t"), "nona_upstream_timeout", "the upstream did not answer in time"),
        (httpx.RemoteProtocolError("r"), "nona_upstream_unavailable", "the upstream could not be reached"),
    ],
)
def test_mid_stream_failure_ends_with_an_error_event(
    upstream: respx.MockRouter, raised: Exception, code: str, message: str
) -> None:
    first = chunks(completion("Je contacte PERS"), [])[:2]  # the role chunk, then the text, `PERS` held
    reply, body = streamed([sse(first, done=False)], then=raised)
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert response.status_code == 200
    *sent, flushed, error = events(response.content)
    assert json.loads(error) == error_body(code, message, "server_error")  # type: ignore[arg-type]
    assert json.loads(flushed)["choices"][0]["delta"] == {"content": "PERS"}
    assert json.loads(sent[-1])["choices"][0]["delta"] == {"content": "Je contacte "}
    assert b"[DONE]" not in response.content
    assert body.closed
    (line,) = o.lines()
    assert line["outcome"] == "upstream_error"
    assert line["error_code"] == code


def test_bug_while_restoring_drops_held_text(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    original = ChunkRewriter.event
    seen: list[int] = []

    def failing(self: ChunkRewriter, event: Any) -> Any:
        seen.append(1)
        if len(seen) == 2:
            raise KeyError("Ahmed")
        return original(self, event)

    monkeypatch.setattr(ChunkRewriter, "event", failing)
    first = chunks(completion("Bonjour PERS"), [])[1:]  # `Bonjour PERS` (`PERS` held), then the finish
    reply, body = streamed([sse(first)])
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))  # nothing raised
    assert response.status_code == 200
    *sent, error = events(response.content)
    assert json.loads(error) == error_body(
        "nona_internal_error", "internal error in the proxy", "server_error"
    )
    assert [json.loads(s)["choices"][0]["delta"].get("content") for s in sent] == ["Bonjour "]
    assert b"PERS" not in response.content
    assert b"Ahmed" not in response.content
    assert body.closed
    (line,) = o.lines()
    assert line["event"] == "internal_error"
    assert line["outcome"] == "internal_error"
    assert line["error_type"] == "KeyError"
    assert "Ahmed" not in json.dumps(o.lines())
    for span in o.finished():
        assert "Ahmed" not in json.dumps(
            [span.name, dict(span.attributes or {}), [e.name for e in span.events]]
        )
        assert "Ahmed" not in (span.status.description or "")
    assert not any("Ahmed" in f"{r.getMessage()} {r.exc_text or ''}" for r in caplog.records)


def test_missing_done_still_flushes(upstream: respx.MockRouter) -> None:
    # no finish reason, no `[DONE]`: what is held goes out when the upstream body ends
    upstream_chunks = chunks(completion("Merci PERSON_1"), [6])[:-1]
    upstream.post("/chat/completions").mock(return_value=streamed([sse(upstream_chunks, done=False)])[0])
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert assemble(response.content)["choices"][0]["message"]["content"] == "Merci Ahmed Ben Salem"
    assert b"[DONE]" not in response.content
    assert o.lines()[0]["outcome"] == "ok"


def test_client_gone_closes_the_upstream(upstream: respx.MockRouter) -> None:
    reply, body = streamed([sse(chunks(completion("Bonjour"), [])[:1], done=False)], hang=True)
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    request = json.dumps(ask(o.client, TEXT, stream=True)).encode()
    gone = client_gone_mid_stream(
        o.client.app,  # type: ignore[arg-type]
        "/v1/chat/completions",
        method="POST",
        body=request,
        headers=[(b"content-type", b"application/json")],
    )
    assert gone.escaped is None
    assert body.finished
    assert body.closed
    (line,) = o.lines()
    assert line["outcome"] == "cancelled"
    assert isinstance(line["overhead_ms"], int)  # the generator's `finally` ran before the request ended


def test_client_gone_with_a_raising_send_closes_the_upstream(upstream: respx.MockRouter) -> None:
    """ASGI spec 2.4: the next chunk's `send` raises; the generator, left waiting at a `yield`, is closed."""
    first = chunks(completion("Bonjour à tous"), [8])
    reply, body = streamed([sse(first[:1], done=False), sse(first[1:2], done=False)], hang=True)
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    request = json.dumps(ask(o.client, TEXT, stream=True)).encode()
    gone = client_gone_mid_stream(
        o.client.app,  # type: ignore[arg-type]
        "/v1/chat/completions",
        method="POST",
        body=request,
        headers=[(b"content-type", b"application/json")],
        send_raises=True,
    )
    assert isinstance(gone.escaped, OSError)
    assert body.closed
    (line,) = o.lines()
    assert line["outcome"] == "cancelled"  # ended before the stream: no `overhead_ms` (see `_StreamedAnswer`)


def test_stream_metrics(upstream: respx.MockRouter) -> None:
    answer = completion("PERSON_1 et PERSON_9.")
    upstream.post("/chat/completions").mock(
        return_value=streamed(split(sse(chunks(answer, [3])), "per_byte"))[0]
    )
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert response.status_code == 200
    registry = o.telemetry.metrics.registry
    assert registry.get_sample_value("nona_stream_ttft_overhead_seconds_count") == 1.0
    assert registry.get_sample_value("nona_restore_unknown_total", {"type": "PERSON"}) == 1.0
    assert registry.get_sample_value("nona_overhead_seconds_count") == 1.0
    assert registry.get_sample_value("nona_stage_duration_seconds_count", {"stage": "restore"}) == 1.0
    assert "nona_restore_unknown_total" in o.scrape()


def test_request_stopped_while_a_write_is_stuck_closes_the_upstream(upstream: respx.MockRouter) -> None:
    """A client that stops reading, then the server stops the request (a shutdown): the generator is left
    waiting at a `yield`, and the response closes it, and the upstream answer, before its call returns."""
    first = chunks(completion("Bonjour à tous"), [8])
    reply, body = streamed([sse(first[:1], done=False), sse(first[1:3], done=False)], hang=True)
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    app = o.client.app
    request = json.dumps(ask(o.client, TEXT, stream=True)).encode()
    closed_on_return: list[bool] = []

    async def receive() -> dict[str, object]:
        if not closed_on_return:
            closed_on_return.append(False)
            return {"type": "http.request", "body": request, "more_body": False}
        await anyio.sleep_forever()
        raise AssertionError

    async def send(message: dict[str, object]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            await anyio.sleep_forever()  # the client stopped reading: this write never completes

    async def drive() -> None:
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions", "root_path": "", "query_string": b"",
            "headers": [(b"content-type", b"application/json")], "client": ("127.0.0.1", 1),
            "server": ("testserver", 80),
        }  # fmt: skip
        async with app.router.lifespan_context(app):  # type: ignore[attr-defined]
            with anyio.move_on_after(0.3):
                await app(scope, receive, send)  # type: ignore[arg-type]
            closed_on_return[:] = [body.closed]

    anyio.run(drive)
    assert closed_on_return == [True]
    (line,) = o.lines()
    assert line["outcome"] == "cancelled"  # the request ended first: no `overhead_ms` (see `_StreamedAnswer`)


def test_lone_surrogate_streams_through(upstream: respx.MockRouter) -> None:
    upstream_chunks = chunks(completion("PERSON_1 \ud83d"), [9])
    body = b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in upstream_chunks) + b"data: [DONE]\n\n"
    upstream.post("/chat/completions").mock(return_value=streamed(split(body, "per_byte"))[0])
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert assemble(response.content)["choices"][0]["message"]["content"] == "Ahmed Ben Salem \ud83d"
    assert response.content.endswith(b"data: [DONE]\n\n")
    assert o.lines()[0]["outcome"] == "ok"


def test_failed_close_after_a_whole_stream_changes_nothing(upstream: respx.MockRouter) -> None:
    reply, body = streamed([sse(chunks(ANSWER, CUTS))], close_raises=OSError("reset by up.test"))
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))  # nothing raised
    assert response.content.endswith(b"data: [DONE]\n\n")
    assert b'"error"' not in response.content
    assert body.closed
    (line,) = o.lines()
    assert line["outcome"] == "ok"
    assert "up.test" not in json.dumps(line)


def test_failed_close_after_a_bug_keeps_the_internal_error(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(self: ChunkRewriter, event: Any) -> Any:
        raise KeyError("Ahmed")

    monkeypatch.setattr(ChunkRewriter, "event", failing)
    reply, _ = streamed([sse(chunks(ANSWER, CUTS))], close_raises=OSError("reset"))
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))  # nothing raised
    assert json.loads(events(response.content)[-1])["error"]["code"] == "nona_internal_error"
    (line,) = o.lines()
    assert (line["outcome"], line["error_type"]) == ("internal_error", "KeyError")


def test_failed_close_when_the_client_goes_away(upstream: respx.MockRouter) -> None:
    first = sse(chunks(completion("Bonjour"), [])[:1], done=False)
    reply, body = streamed([first], hang=True, close_raises=OSError("reset"))
    upstream.post("/chat/completions").mock(return_value=reply)
    o = Observed()
    gone = client_gone_mid_stream(
        o.client.app,  # type: ignore[arg-type]
        "/v1/chat/completions",
        method="POST",
        body=json.dumps(ask(o.client, TEXT, stream=True)).encode(),
        headers=[(b"content-type", b"application/json")],
    )
    assert gone.escaped is None
    assert body.closed
    assert o.lines()[0]["outcome"] == "cancelled"


def test_failed_close_after_reading_an_error_answer_whole(upstream: respx.MockRouter) -> None:
    failed = json.dumps({"error": {"message": "slow down, PERSON_1", "type": "rate_limit"}}).encode()
    body = Chunks([failed], close_raises=OSError("reset"))
    headers = {"content-type": "application/json"}
    upstream.post("/chat/completions").mock(return_value=httpx.Response(429, headers=headers, stream=body))
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert response.status_code == 429
    assert response.json()["error"]["message"] == "slow down, Ahmed Ben Salem"
    assert body.closed
    assert o.lines()[0]["outcome"] == "upstream_error"


# The non-streaming path reads the answer whole and closes it; httpx doesn't map what closing raises (#137).
CLOSE_ERRORS = [
    OSError("reset by up.test"),
    anyio.BrokenResourceError(),
    httpcore.ReadError("up.test"),
    httpx.ReadError("up.test"),
]


@pytest.mark.parametrize("error", CLOSE_ERRORS, ids=lambda e: type(e).__name__)
def test_failed_close_on_the_non_streaming_path_changes_nothing(
    upstream: respx.MockRouter, error: Exception
) -> None:
    body = Chunks([json.dumps(completion("Bonjour PERSON_1")).encode()], close_raises=error)
    headers = {"content-type": "application/json"}
    upstream.post("/chat/completions").mock(return_value=httpx.Response(200, headers=headers, stream=body))
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Bonjour Ahmed Ben Salem"
    assert body.closed
    (line,) = o.lines()
    assert line["outcome"] == "ok"
    assert "up.test" not in json.dumps(line)


@pytest.mark.parametrize("error", CLOSE_ERRORS, ids=lambda e: type(e).__name__)
def test_failed_close_on_models_changes_nothing(upstream: respx.MockRouter, error: Exception) -> None:
    body = Chunks([b'{"object": "list", "data": []}'], close_raises=error)
    headers = {"content-type": "application/json"}
    upstream.get("/models").mock(return_value=httpx.Response(200, headers=headers, stream=body))
    o = Observed()
    response = o.client.get("/v1/models")
    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}
    assert body.closed
    (line,) = o.lines()
    assert line["outcome"] == "ok"
    assert "up.test" not in json.dumps(line)


@pytest.mark.parametrize("error", CLOSE_ERRORS, ids=lambda e: type(e).__name__)
def test_failed_read_on_the_non_streaming_path_is_still_a_502(
    upstream: respx.MockRouter, error: Exception
) -> None:
    """Only closing is best effort: a body that breaks while being read is still the upstream's failure."""
    body = Chunks([b'{"choices": '], then=httpx.ReadError("up.test"), close_raises=error)
    headers = {"content-type": "application/json"}
    upstream.post("/chat/completions").mock(return_value=httpx.Response(200, headers=headers, stream=body))
    o = Observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "nona_upstream_unavailable"
    assert "up.test" not in response.text
    assert body.closed
    (line,) = o.lines()
    assert (line["outcome"], line["error_code"]) == ("upstream_error", "nona_upstream_unavailable")
    assert "up.test" not in json.dumps(line)


def test_ttft_starts_when_the_text_event_is_processed(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What comes before the first text event in the same read (here a slow role event; on the wire, the
    client taking its time over the events before) isn't counted."""
    original = ChunkRewriter.event

    def slow_role(self: ChunkRewriter, event: Any) -> Any:
        if event.data and '"role"' in event.data:
            time.sleep(0.3)
        return original(self, event)

    monkeypatch.setattr(ChunkRewriter, "event", slow_role)
    upstream_chunks = chunks(completion("Bonjour"), [])  # the role chunk, then the text, in one read
    upstream.post("/chat/completions").mock(return_value=streamed([sse(upstream_chunks)])[0])
    o = Observed()
    o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    registry = o.telemetry.metrics.registry
    assert registry.get_sample_value("nona_stream_ttft_overhead_seconds_count") == 1.0
    ttft = registry.get_sample_value("nona_stream_ttft_overhead_seconds_sum")
    assert ttft is not None
    assert ttft < 0.2
