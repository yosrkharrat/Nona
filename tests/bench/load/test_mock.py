"""The load test's mock upstream (#164, spec §4.3): it quotes the last message it got."""

from __future__ import annotations

import json
import logging
from typing import Any

import anyio
import httpx

from nona.bench.load.mock import mock_app, reply_text
from nona.bench.systems.proxy import bench_config
from nona.config import build
from nona.proxy.app import create_app
from nona.proxy.telemetry import Telemetry


def test_reply_quotes_last_message() -> None:
    body = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
    }
    assert reply_text(body) == "Noted: «c»"
    assert reply_text({"messages": []}) == "Noted."
    assert reply_text({}) == "Noted."
    assert (
        reply_text({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}) == "Noted."
    )
    assert reply_text({"messages": "nope"}) == "Noted."


def _post_all(app: Any, requests: list[tuple[str, str, dict[str, Any] | None]]) -> list[httpx.Response]:
    async def go() -> list[httpx.Response]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://mock"
        ) as client:
            out: list[httpx.Response] = []
            for method, path, body in requests:
                out.append(await client.request(method, path, json=body))
            return out

    return anyio.run(go)


def test_mock_counts_completions() -> None:
    app = mock_app()
    body = {"model": "load", "messages": [{"role": "user", "content": "salut"}]}
    responses = _post_all(
        app,
        [
            ("POST", "/v1/chat/completions", body),
            ("POST", "/v1/chat/completions", body),
            ("GET", "/v1/models", None),
            ("GET", "/healthz", None),
            ("GET", "/stats", None),
        ],
    )
    assert responses[0].json()["choices"][0]["message"]["content"] == "Noted: «salut»"
    assert responses[2].json()["data"][0]["id"] == "load"
    assert responses[3].status_code == 200
    assert responses[4].json() == {"received": 2}


def test_mock_reply_comes_back_restored() -> None:
    upstream = mock_app()
    loaded = build(bench_config("disabled"))
    proxy = create_app(
        loaded.settings,
        loaded.profiles,
        ner=loaded.ner,
        telemetry=Telemetry(log_level=logging.WARNING),
        upstream_transport=httpx.ASGITransport(app=upstream),
    )
    text = "Écris à sami.bensalah@example.tn demain."

    async def go() -> httpx.Response:
        async with (
            proxy.router.lifespan_context(proxy),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy), base_url="http://nona") as client,
        ):
            return await client.post(
                "/v1/chat/completions",
                json={"model": "load", "messages": [{"role": "user", "content": text}]},
            )

    response = anyio.run(go)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == f"Noted: «{text}»"
    assert upstream.state.received == 1
    assert "sami.bensalah@example.tn" not in json.dumps(upstream.state.last_body)


def _served_host(monkeypatch: Any, argv: list[str]) -> str:
    import uvicorn

    from nona.bench.load import mock

    seen: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(kwargs))  # pyright: ignore[reportUnknownLambdaType]
    assert mock.main(argv) == 0
    return seen["host"]


def test_main_binds_loopback_by_default(monkeypatch: Any) -> None:
    assert _served_host(monkeypatch, ["--port", "8000"]) == "127.0.0.1"


def test_main_binds_given_host(monkeypatch: Any) -> None:
    assert _served_host(monkeypatch, ["--host", "0.0.0.0", "--port", "8000"]) == "0.0.0.0"  # noqa: S104


def test_mock_last_returns_the_last_body() -> None:
    """The image's smoke check reads what actually went upstream (S8 spec §5.2)."""
    app = mock_app()
    first = {"model": "load", "messages": [{"role": "user", "content": "PERSON_1 a3tih PHONE_1"}]}
    second = {"model": "load", "messages": [{"role": "user", "content": "baad"}]}
    responses = _post_all(
        app,
        [
            ("GET", "/last", None),
            ("POST", "/v1/chat/completions", first),
            ("GET", "/last", None),
            ("POST", "/v1/chat/completions", second),
            ("GET", "/last", None),
        ],
    )
    assert responses[0].json() == {"body": None}
    assert responses[2].json() == {"body": first}
    assert responses[4].json() == {"body": second}


def test_mock_last_answers_loopback_only() -> None:
    """In Compose the mock listens on every interface: another container must not read the last body."""
    app = mock_app()

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=app, client=("172.18.0.5", 40000))
        async with httpx.AsyncClient(transport=transport, base_url="http://mock") as client:
            return await client.get("/last")

    assert anyio.run(go).status_code == 404
