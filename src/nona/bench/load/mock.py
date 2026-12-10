"""The load test's mock upstream (spec §4.3): answers at once, quoting the last message it got.

Through Nona the mock sees placeholders and quotes them; Nona restores them, so the client gets its own words
back, and the reply it keeps in its history is new to the proxy, with the same personal data (spec §4.1).

`python -m nona.bench.load.mock --port P` serves it on 127.0.0.1; `--host 0.0.0.0` is for a container only
(the Compose demo, where the mock is reached by service name and never published). `GET /stats` says how many
completions it answered, so the driver can check every successful request reached it; `GET /last` returns the
last request body it got, to loopback callers only, so the image's smoke check (run inside the mock's
container) sees what Nona actually sent upstream (S8 spec §5.2).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from nona.bench.restoration import completion_json
from nona.proxy.inspect import is_loopback


def reply_text(body: Mapping[str, Any]) -> str:
    """`Noted: «<content>»` for the last message's string content, `Noted.` otherwise."""
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        last: object = messages[-1]  # pyright: ignore[reportUnknownVariableType]
        if isinstance(last, dict):
            content = last.get("content")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if isinstance(content, str):
                return f"Noted: «{content}»"
    return "Noted."


def mock_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.received = 0
    app.state.last_body = None

    @app.post("/v1/chat/completions")
    async def complete(request: Request) -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        body = await request.json()
        app.state.received += 1
        app.state.last_body = body
        return completion_json(reply_text(body if isinstance(body, dict) else {}))  # pyright: ignore[reportUnknownArgumentType]

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        return {"object": "list", "data": [{"id": "load", "object": "model"}]}

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict[str, int]:  # pyright: ignore[reportUnusedFunction]
        return {"received": app.state.received}

    @app.get("/last")
    async def last(request: Request) -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        # Loopback only: in the Compose demo the mock listens on every interface, and the last body is what
        # Nona sent upstream, so a leaked mention would be readable from any container on the network.
        if not is_loopback(request.client.host if request.client else None):
            raise HTTPException(status_code=404)
        return {"body": app.state.last_body}

    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.load.mock", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    import uvicorn

    uvicorn.run(mock_app(), host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
