"""FR-10: the official `openai` SDK works through Nona by changing only `base_url`."""

from __future__ import annotations

import json
from collections.abc import Iterator

import openai
import pytest
import respx
from fastapi.testclient import TestClient
from openai import OpenAI

from nona.core.pipeline import DetectorError, Nona
from nona.proxy.app import ProxySettings, create_app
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
