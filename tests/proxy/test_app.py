"""The app factory, `/healthz`, `/v1/models` and the error handlers (02 §1)."""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from nona.core.pipeline import Nona
from nona.core.walker import MalformedPayloadError, UnsupportedContentError
from nona.proxy.app import ProxySettings, create_app
from nona.proxy.schema import ChatCompletionRequest

UPSTREAM = "https://up.test/v1"


def _client(*, ner: bool = False) -> TestClient:
    return TestClient(create_app(ProxySettings(upstream_base_url=UPSTREAM), Nona(), ner=ner))


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


@pytest.mark.parametrize("ner", [True, False])
def test_healthz_reports_ner(ner: bool) -> None:
    with _client(ner=ner) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "ner": ner}


def test_models_passthrough(upstream: respx.MockRouter) -> None:
    listing = {"object": "list", "data": [{"id": "gpt-4o-mini", "object": "model"}]}
    route = upstream.get("/models").respond(200, json=listing)
    with _client() as client:
        response = client.get("/v1/models", headers={"Authorization": "Bearer sk-test", "X-Other": "secret"})
    assert response.status_code == 200
    assert response.json() == listing
    sent = route.calls.last.request
    assert sent.headers["authorization"] == "Bearer sk-test"
    assert "x-other" not in sent.headers


def test_models_relays_upstream_error(upstream: respx.MockRouter) -> None:
    body = {"error": {"message": "bad key", "type": "invalid_request_error", "code": "invalid_api_key"}}
    upstream.get("/models").respond(401, json=body)
    with _client() as client:
        response = client.get("/v1/models")
    assert response.status_code == 401
    assert response.json() == body


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (httpx.ConnectError("refused"), 502, "nona_upstream_unavailable"),
        (httpx.ReadTimeout("slow"), 504, "nona_upstream_timeout"),
    ],
)
def test_models_upstream_failure(
    upstream: respx.MockRouter, failure: Exception, status: int, code: str
) -> None:
    upstream.get("/models").mock(side_effect=failure)
    with _client() as client:
        response = client.get("/v1/models")
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["type"] == "server_error"
    assert "up.test" not in response.text  # the upstream URL is not echoed


def test_validation_error_does_not_echo_input() -> None:
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM), Nona(), ner=False)

    @app.post("/_validate")
    def _validate(request: ChatCompletionRequest) -> dict[str, str]:
        return {"ok": "yes"}

    with TestClient(app) as client:
        response = client.post(
            "/_validate",
            json={"model": "m", "messages": [{"role": "boss", "content": "Sami Trabelsi 22 123 456"}]},
        )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "nona_invalid_request"
    assert error["type"] == "invalid_request_error"
    assert "messages.0.role" in error["message"]
    assert "Sami" not in response.text
    assert "22 123 456" not in response.text
    assert "boss" not in response.text


def test_unknown_route_openai_shape() -> None:
    with _client() as client:
        response = client.get("/v1/nothing-here")
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["code"] == "nona_not_found"


def test_wrong_method_openai_shape() -> None:
    with _client() as client:
        response = client.post("/healthz")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "nona_method_not_allowed"


@pytest.mark.parametrize(
    "failure",
    [httpx.DecodingError("bad gzip"), httpx.TooManyRedirects("loop"), httpx.UnsupportedProtocol("ftp")],
)
def test_models_other_httpx_errors_are_502(upstream: respx.MockRouter, failure: Exception) -> None:
    upstream.get("/models").mock(side_effect=failure)
    with _client() as client:
        response = client.get("/v1/models")
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "nona_upstream_unavailable"


def test_models_invalid_upstream_url_is_502() -> None:
    app = create_app(ProxySettings(upstream_base_url="http://[bad"), Nona(), ner=False)
    with TestClient(app) as client:
        response = client.get("/v1/models")
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "nona_upstream_unavailable"


def _raising_app(error: Exception) -> TestClient:
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM), Nona(), ner=False)

    @app.get("/_raise")
    def _raise() -> None:
        raise error

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (MalformedPayloadError("prediction"), 400, "nona_invalid_request"),
        (UnsupportedContentError("input_audio"), 422, "nona_unsupported_content"),
    ],
)
def test_walker_errors_openai_shape(error: Exception, status: int, code: str) -> None:
    with _raising_app(error) as client:
        response = client.get("/_raise")
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unexpected_error_is_a_fixed_openai_500() -> None:
    with _raising_app(RuntimeError("Sami Trabelsi 22 123 456")) as client:
        response = client.get("/_raise")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "nona_internal_error"
    assert "Sami" not in response.text


def test_unexpected_error_is_not_re_raised(caplog: pytest.LogCaptureFixture) -> None:
    """Starlette re-raises after an `Exception` handler, so uvicorn would log the traceback with its text."""
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM), Nona(), ner=False)

    @app.get("/_raise")
    def _raise() -> None:
        raise RuntimeError("Sami Trabelsi 22 123 456")

    with TestClient(app) as client:  # raise_server_exceptions=True: a re-raise would fail the test
        response = client.get("/_raise")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "nona_internal_error"
    assert "Sami" not in caplog.text
