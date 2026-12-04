"""FR-10: the official `openai` SDK works through Nona by changing only `base_url`."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator

import httpx
import openai
import pytest
import respx
from fastapi.testclient import TestClient
from openai import OpenAI

from nona.core.pipeline import DetectorError, Nona
from nona.proxy.app import ProxySettings, create_app
from tests.proxy.sse_answers import chunks, sse
from tests.proxy.test_chat import GOLD, TEXT, UPSTREAM, _Failing, completion


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


def sdk(nona: Nona) -> tuple[OpenAI, TestClient]:
    http = TestClient(create_app(ProxySettings(upstream_base_url=UPSTREAM), nona, ner=False))
    return OpenAI(base_url="http://testserver/v1", api_key="sk-test", http_client=http, max_retries=0), http


def test_openai_sdk_round_trip(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("PERSON_1 confirme."))
    client, http = sdk(Nona())
    with http:
        answer = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": TEXT}]
        )
    assert answer.choices[0].message.content == "Ahmed Ben Salem confirme."
    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer sk-test"
    raw = request.content.decode()
    for value in GOLD:
        assert value not in raw
    assert json.loads(raw)["messages"][0]["content"] == "Appelle PERSON_1 au PHONE_1, mail EMAIL_1"


def test_openai_sdk_surfaces_fail_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    client, http = sdk(_Failing(DetectorError("ner")))
    with http, pytest.raises(openai.InternalServerError) as caught:
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": TEXT}])
    assert caught.value.status_code == 503
    assert caught.value.code == "nona_detector_unavailable"
    assert not route.called


def _event_stream(body: bytes, *, then: Exception | None = None) -> httpx.Response:
    """`body` a byte at a time, then `then` raised if given."""

    class OneByteAtATime(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for i in range(len(body)):
                yield body[i : i + 1]
            if then is not None:
                raise then

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=OneByteAtATime())


def test_openai_sdk_streams(upstream: respx.MockRouter) -> None:
    answer = completion("PERSON_1 confirme.")
    content = answer["choices"][0]["message"]["content"]  # type: ignore[index]
    upstream.post("/chat/completions").mock(
        return_value=_event_stream(sse(chunks(answer, range(1, len(content)))))
    )
    client, http = sdk(Nona())
    with http:
        stream = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": TEXT}], stream=True
        )
        assert "".join(c.choices[0].delta.content or "" for c in stream if c.choices) == (
            "Ahmed Ben Salem confirme."
        )


def test_openai_sdk_raises_on_a_mid_stream_error(upstream: respx.MockRouter) -> None:
    first = chunks(completion("Bonjour PERSON_1"), [8])[:2]
    upstream.post("/chat/completions").mock(
        return_value=_event_stream(sse(first, done=False), then=httpx.ReadTimeout("t"))
    )
    client, http = sdk(Nona())
    with http:
        stream = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": TEXT}], stream=True
        )
        with pytest.raises(openai.APIError) as caught:
            list(stream)
    assert caught.value.code == "nona_upstream_timeout"
