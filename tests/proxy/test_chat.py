"""`POST /v1/chat/completions`, non-streaming: anonymize the whole history, forward, restore
(02 §1, ADR-0002)."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence

import pytest
import respx
from fastapi.testclient import TestClient

from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import AnonymizedConversation
from nona.proxy.app import ProxySettings, create_app

UPSTREAM = "https://up.test/v1"
TEXT = "Appelle Ahmed Ben Salem au +216 22 123 456, mail ahmed.bs@gmail.com"
GOLD = ("Ahmed", "Ben Salem", "22 123 456", "ahmed.bs@gmail.com")


def completion(content: str | None) -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
    }


def client(nona: Nona | None = None, **settings: object) -> TestClient:
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM, **settings), nona or Nona(), ner=False)  # type: ignore[arg-type]
    return TestClient(app)


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


def ask(c: TestClient, *contents: str, **extra: object) -> dict[str, object]:
    roles = ["user", "assistant"]
    messages = [{"role": roles[i % 2], "content": text} for i, text in enumerate(contents)]
    return {"model": "gpt-4o-mini", "messages": messages, **extra}


def sent(route: respx.Route) -> dict[str, object]:
    body: dict[str, object] = json.loads(route.calls.last.request.content)
    return body


def test_upstream_sees_placeholders_only(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT, x_unknown={"k": 1}))
    assert response.status_code == 200
    body = sent(route)
    assert body["messages"] == [{"role": "user", "content": "Appelle PERSON_1 au PHONE_1, mail EMAIL_1"}]
    assert body["model"] == "gpt-4o-mini"
    assert body["x_unknown"] == {"k": 1}
    raw = route.calls.last.request.content.decode()
    for value in GOLD:
        assert value not in raw


def test_answer_is_restored(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("Je contacte PERSON_1 au PHONE_1."))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "Je contacte Ahmed Ben Salem au +216 22 123 456."
    assert data["usage"] == completion("x")["usage"]


def test_whole_history_shares_one_mapping(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        c.post("/v1/chat/completions", json=ask(c, TEXT, "D'accord, Ahmed Ben Salem.", "Rappelle-le"))
    messages = sent(route)["messages"]
    assert isinstance(messages, list)
    assert messages[1] == {"role": "assistant", "content": "D'accord, PERSON_1."}


def test_typed_placeholder_round_trips(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions")
    route.side_effect = lambda request: respx.MockResponse(  # echo every text the upstream received
        200, json=completion(" | ".join(m["content"] for m in json.loads(request.content)["messages"]))
    )
    with client() as c:
        response = c.post(
            "/v1/chat/completions", json=ask(c, "Mon collègue écrit PERSON_1 dans ses notes", "ok", TEXT)
        )
    content = response.json()["choices"][0]["message"]["content"]
    assert content.startswith("Mon collègue écrit PERSON_1 dans ses notes | ok | ")
    assert content.endswith("Appelle Ahmed Ben Salem au +216 22 123 456, mail ahmed.bs@gmail.com")


def test_headers(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
        with_card = c.post("/v1/chat/completions", json=ask(c, "Ma carte 4111 1111 1111 1111"))
    request_id = response.headers["x-nona-request-id"]
    assert len(request_id) == 32
    int(request_id, 16)
    assert response.headers["x-nona-entities"] == "EMAIL=1,PERSON=1,PHONE=1"
    assert int(response.headers["x-nona-overhead-ms"]) >= 0
    assert with_card.headers["x-nona-entities"] == "CARD=1"


def test_dry_run_sends_nothing(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Dry-Run": "TRUE"})
    assert response.status_code == 200
    assert response.json()["messages"] == [
        {"role": "user", "content": "Appelle PERSON_1 au PHONE_1, mail EMAIL_1"}
    ]
    assert not route.called


def test_stream_rejected(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT, stream=True))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_stream_not_supported"
    assert not route.called


@pytest.mark.parametrize("raw", [b"not json", b"[1]", b""])
def test_body_not_an_object(upstream: respx.MockRouter, raw: bytes) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert not route.called


def test_invalid_request_lists_paths_only(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post(
            "/v1/chat/completions", json={"model": "m", "messages": [{"role": "boss", "content": TEXT}]}
        )
    assert response.status_code == 400
    assert "Ahmed" not in response.text
    assert not route.called


def test_image_rejected_before_forwarding(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    image = {"type": "image_url", "image_url": {"url": "https://img.test/a.png"}}
    body = {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": TEXT}, image]}]}
    with client() as c:
        response = c.post("/v1/chat/completions", json=body)
    assert response.status_code == 422
    assert not route.called


def test_upstream_error_restored(upstream: respx.MockRouter) -> None:
    error = {"error": {"message": "bad input near PERSON_1", "type": "invalid_request_error", "code": None}}
    upstream.post("/chat/completions").respond(400, json=error)
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "bad input near Ahmed Ben Salem"


def test_upstream_non_json_restored(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(
        200, text="<p>PERSON_1</p>", headers={"content-type": "text/html"}
    )
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 200
    assert response.text == "<p>Ahmed Ben Salem</p>"
    assert response.headers["content-type"].startswith("text/html")


class _Failing(Nona):
    def __init__(self, error: Exception | None = None, delay_s: float = 0.0) -> None:
        super().__init__()
        self._error = error
        self._delay_s = delay_s

    def anonymize_messages(self, messages: Sequence[str]) -> AnonymizedConversation:
        if self._delay_s:
            time.sleep(self._delay_s)
        if self._error is not None:
            raise self._error
        return super().anonymize_messages(messages)


def test_detector_error_fails_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(DetectorError("ner"))) as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "nona_detector_unavailable"
    assert not route.called


def test_detector_timeout_fails_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(delay_s=0.5), detector_timeout_ms=50) as c:
        started = time.perf_counter()
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
        elapsed = time.perf_counter() - started
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "nona_detector_timeout"
    assert elapsed < 0.4
    assert not route.called


def test_other_detector_crash_fails_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(RuntimeError("Ahmed Ben Salem"))) as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "nona_internal_error"
    assert "Ahmed" not in response.text
    assert not route.called
