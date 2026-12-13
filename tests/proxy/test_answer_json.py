"""One rule for upstream JSON answers, streamed or not (#138, #136): every string restored in place, every
number written back as the upstream wrote it, and JSON that can't be read restored as text with each value
escaped, so the client always gets JSON it can parse."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, TypeAlias

import pytest
import respx

from nona.core.jsonio import MAX_ANSWER_DEPTH
from nona.core.pipeline import Nona
from nona.proxy.sse import EventDecoder
from tests.proxy.sse_answers import assemble
from tests.proxy.test_chat import UPSTREAM, ask
from tests.proxy.test_telemetry import OPEN, Observed

QUOTED = 'O"Brien'  # a value JSON must escape
TEXT = f"Appelle {QUOTED} demain"
JSON_TYPE = {"content-type": "application/json"}
Reply: TypeAlias = Any  # what TestClient returns: Starlette's own httpx `Response`, not this module's
SSE_TYPE = {"content-type": "text/event-stream"}


@pytest.fixture(autouse=True)
def _close_clients() -> Iterator[None]:
    yield
    while OPEN:
        OPEN.pop().__exit__(None, None, None)


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


def observed() -> Observed:
    return Observed(Nona(denylist=[QUOTED]))  # `O"Brien` becomes CUSTOM_1


def choice(content: str, stream: bool, **extra: Any) -> str:
    """One choice as raw JSON text, a `delta` when streamed. `extra` values are raw JSON too."""
    body = '"delta": {"content": %s}' if stream else '"message": {"role": "assistant", "content": %s}'
    fields = [body % json.dumps(content), *(f'"{k}": {v}' for k, v in extra.items())]
    return '{"index": 0, ' + ", ".join(fields) + "}"


def answer(choices: str, stream: bool, rest: str = "") -> str:
    kind = "chat.completion.chunk" if stream else "chat.completion"
    return f'{{"id": "c1", "object": "{kind}", "choices": [{choices}]{rest}}}'


def send(upstream: respx.MockRouter, raw: str, *, stream: bool, status: int = 200) -> Reply:
    """`raw` as the whole answer, or as the one event of a stream; the client's response."""
    if stream:
        body = f"data: {raw}\n\ndata: [DONE]\n\n".encode()
        upstream.post("/chat/completions").respond(status, content=body, headers=SSE_TYPE)
    else:
        upstream.post("/chat/completions").respond(status, content=raw.encode(), headers=JSON_TYPE)
    o = observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=stream))
    (line,) = o.lines()
    assert line["outcome"] in ("ok", "upstream_error")  # never nona_internal_error
    return response


def data(response: Reply) -> list[str]:
    decoder = EventDecoder()
    return [e.data for e in decoder.feed(response.content) + decoder.end() if e.data not in (None, "[DONE]")]


def content(response: Reply, *, stream: bool) -> Any:
    if stream:
        return assemble(response.content)["choices"][0]["message"].get("content")
    return json.loads(response.text)["choices"][0]["message"]["content"]


BOTH = pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])


@BOTH
@pytest.mark.parametrize("literal", ["NaN", "-Infinity", "1e999", "1.10", "1E5"])
def test_numbers_written_back_as_sent(upstream: respx.MockRouter, stream: bool, literal: str) -> None:
    """`-Infinity` is a Python server's `-inf` logprob; `1e999` used to come back as `Infinity` when
    streamed, which `JSON.parse` rejects, and sent the whole answer down the text path when not."""
    logprobs = f'{{"content": [{{"token": "a", "logprob": {literal}}}]}}'
    raw = answer(choice("CUSTOM_1", stream, logprobs=logprobs), stream)
    response = send(upstream, raw, stream=stream)
    assert response.status_code == 200
    sep = ":" if stream else ": "
    assert f'"logprob"{sep}{literal}' in response.text
    assert content(response, stream=stream) == QUOTED


@BOTH
def test_lone_surrogate_and_a_value_json_must_escape(upstream: respx.MockRouter, stream: bool) -> None:
    """#136: the non-streaming text fallback wrote `O"Brien` into the JSON unescaped."""
    raw = answer(choice("CUSTOM_1 \ud83d", stream), stream)
    response = send(upstream, raw, stream=stream)
    response.content.decode("utf-8")  # sendable
    assert "\\ud83d" in response.text
    assert content(response, stream=stream) == f"{QUOTED} \ud83d"


@BOTH
def test_message_as_a_string_is_restored(upstream: respx.MockRouter, stream: bool) -> None:
    raw = answer('{"index": 0, "message": "CUSTOM_1", "finish_reason": "stop"}', stream)
    response = send(upstream, raw, stream=stream)
    out = json.loads(data(response)[0] if stream else response.text)
    assert out["choices"][0]["message"] == QUOTED


@BOTH
def test_duplicate_keys_keep_the_last_value(upstream: respx.MockRouter, stream: bool) -> None:
    raw = answer(
        choice("x", stream).replace('"content": "x"', '"content": "x", "content": "CUSTOM_1"'), stream
    )
    response = send(upstream, raw, stream=stream)
    assert content(response, stream=stream) == QUOTED


@BOTH
@pytest.mark.parametrize("depth", [MAX_ANSWER_DEPTH + 1, 2000])
def test_too_deep_is_restored_as_text_with_values_escaped(
    upstream: respx.MockRouter, stream: bool, depth: int
) -> None:
    """Deeper than Nona walks: restored as text, so `O"Brien` is written escaped and the JSON stays valid.
    Past Python's stack (2000), a stream used to end with `nona_internal_error`."""
    raw = answer(choice("CUSTOM_1", stream), stream, rest=', "x": ' + "[" * depth + "]" * depth)
    response = send(upstream, raw, stream=stream)
    assert response.status_code == 200
    assert 'O\\"Brien' in response.text
    assert "nona_internal_error" not in response.text
    assert content(response, stream=stream) == QUOTED


@BOTH
def test_broken_json_is_restored_as_text_with_values_escaped(
    upstream: respx.MockRouter, stream: bool
) -> None:
    raw = '{"error": {"message": "slow down, CUSTOM_1"'  # cut short
    response = send(upstream, raw, stream=stream, status=200 if stream else 429)
    restored = '{"error": {"message": "slow down, O\\"Brien"'
    assert (data(response)[0] if stream else response.text) == restored


@BOTH
def test_text_that_isnt_json_is_restored_as_is(upstream: respx.MockRouter, stream: bool) -> None:
    raw = "slow down, CUSTOM_1"
    if stream:
        response = send(upstream, raw, stream=True)
        assert data(response)[0] == f"slow down, {QUOTED}"
    else:
        upstream.post("/chat/completions").respond(
            429, content=raw.encode(), headers={"content-type": "text/plain"}
        )
        o = observed()
        response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
        assert response.text == f"slow down, {QUOTED}"


def test_text_labelled_json_isnt_escaped(upstream: respx.MockRouter) -> None:
    """Only text shaped like JSON gets its values escaped; an error page labelled JSON is plain text."""
    raw = b"upstream error: CUSTOM_1 not reachable"
    upstream.post("/chat/completions").respond(502, content=raw, headers=JSON_TYPE)
    o = observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert response.text == f"upstream error: {QUOTED} not reachable"


def _stream(upstream: respx.MockRouter, *events: str) -> list[str]:
    body = "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"
    upstream.post("/chat/completions").respond(200, content=body.encode(), headers=SSE_TYPE)
    o = observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=True))
    assert o.lines()[0]["outcome"] == "ok"
    return data(response)


def _delta(events: list[str]) -> list[dict[str, Any]]:
    chunks = [json.loads(e) for e in events if e.startswith("{")]
    return [c["choices"][0]["delta"] for c in chunks if c.get("choices")]


def test_an_event_that_isnt_json_leaves_a_split_placeholder_alone(upstream: respx.MockRouter) -> None:
    """A keep-alive line inside a placeholder: what is held stays held, so the name is restored."""
    events = _stream(
        upstream, answer(choice("Hi CUSTOM_", True), True), "ping", answer(choice("1 !", True), True)
    )
    assert "ping" in events
    assert "".join(d.get("content", "") for d in _delta(events)) == f"Hi {QUOTED} !"


def test_an_event_that_isnt_json_leaves_a_held_tool_call_whole(upstream: respx.MockRouter) -> None:
    def part(arguments: str) -> str:
        call = {"index": 0, "function": {"arguments": arguments}}
        return answer(json.dumps({"index": 0, "delta": {"tool_calls": [call]}}), True)

    events = _stream(upstream, part('{"name": "CUSTOM_1'), "ping", part('", "x": 1}'))
    arguments = "".join(
        call["function"]["arguments"] for d in _delta(events) for call in d.get("tool_calls", [])
    )
    assert json.loads(arguments) == {"name": QUOTED, "x": 1}


def test_json_shaped_json_is_escaped(upstream: respx.MockRouter) -> None:
    """A body typed JSON whose text is shaped like JSON, a leading `"` included."""
    for raw, content_type in [
        ('"error for CUSTOM_1', "application/json"),
        ('{"e": "CUSTOM_1', "application/json"),
    ]:
        upstream.post("/chat/completions").respond(
            502, content=raw.encode(), headers={"content-type": content_type}
        )
        o = observed()
        response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
        assert response.text == raw.replace("CUSTOM_1", 'O\\"Brien')


@BOTH
@pytest.mark.parametrize(
    "depth", [2000, 20_000]
)  # past the walk (3.12+) or the parser (3.11 already at 2000)
def test_tool_arguments_too_deep_are_left_as_written_and_not_counted(
    upstream: respx.MockRouter, stream: bool, depth: int
) -> None:
    arguments = '{"a": ' + "[" * depth + '"CUSTOM_9 CUSTOM_1"' + "]" * depth + "}"
    call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": arguments}}
    holder = (
        {"delta": {"tool_calls": [call]}}
        if stream
        else {"message": {"role": "assistant", "tool_calls": [call]}}
    )
    raw = answer(json.dumps({"index": 0, **holder, "finish_reason": "tool_calls"}), stream)
    body = f"data: {raw}\n\ndata: [DONE]\n\n".encode() if stream else raw.encode()
    upstream.post("/chat/completions").respond(200, content=body, headers=SSE_TYPE if stream else JSON_TYPE)
    o = observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT, stream=stream))
    out = (
        assemble(response.content)["choices"][0]["message"]
        if stream
        else response.json()["choices"][0]["message"]
    )
    assert out["tool_calls"][0]["function"]["arguments"] == arguments
    assert 'nona_restore_unknown_total{type="CUSTOM"}' not in o.scrape()


@pytest.mark.parametrize("content_type", ["text/json", "text/plain"])
@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_json_shaped_text_is_read_as_json_whatever_its_type(
    upstream: respx.MockRouter, content_type: str, bom: bytes
) -> None:
    """The shape decides: a completion labelled `text/json` is walked as one, tool arguments included."""
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"name": "CUSTOM_1"}'}}
    message = {"role": "assistant", "content": "CUSTOM_1", "tool_calls": [call]}
    raw = json.dumps({"id": "CUSTOM_1", "choices": [{"index": 0, "message": message}]}).encode()
    headers = {"content-type": content_type}
    upstream.post("/chat/completions").respond(200, content=bom + raw, headers=headers)
    o = observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    out = json.loads(response.content.decode("utf-8-sig"))
    assert out["choices"][0]["message"]["content"] == QUOTED
    assert json.loads(out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "name": QUOTED
    }
    assert out["id"] == "CUSTOM_1"  # outside the choices, as for any completion
    assert response.headers["content-type"] == f"{content_type}; charset=utf-8"


def test_plain_text_that_only_looks_like_json_shows_escapes(upstream: respx.MockRouter) -> None:
    """The documented cost of deciding by shape (02 §1)."""
    raw = "[gateway] no route for CUSTOM_1"
    upstream.post("/chat/completions").respond(
        502, content=raw.encode(), headers={"content-type": "text/plain"}
    )
    o = observed()
    response = o.client.post("/v1/chat/completions", json=ask(o.client, TEXT))
    assert response.text == '[gateway] no route for O\\"Brien'
