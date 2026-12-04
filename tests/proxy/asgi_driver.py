"""Drives an app over ASGI in-process, as a server would, with a client that goes away mid-stream. No server,
no socket: the app's lifespan runs around one request."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import anyio
from fastapi import FastAPI
from starlette.types import Message


@dataclass
class Gone:
    """What a request whose client went away left behind: the messages the app sent (those dropped after the
    disconnect included) and what escaped the app, if anything."""

    sent: list[Message] = field(default_factory=lambda: [])
    escaped: BaseException | None = None


def client_gone_mid_stream(
    app: FastAPI,
    path: str,
    *,
    method: str = "GET",
    body: bytes = b"",
    headers: Sequence[tuple[bytes, bytes]] = (),
    send_raises: bool = False,
    timeout_s: float = 5.0,
) -> Gone:
    """Sends the request, then hangs up once the first body chunk went out: from then on `receive` answers
    `http.disconnect`. After the disconnect, `send` drops what it gets, as uvicorn 0.54 does (ASGI spec 2.3,
    so a `StreamingResponse` listens for the disconnect); with `send_raises`, it raises `OSError` instead, as
    a spec 2.4 server does (a `StreamingResponse` doesn't listen then: only its next chunk finds the client
    gone). A request still running after `timeout_s` fails the drive."""
    gone = Gone()
    hung_up = anyio.Event()
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4" if send_raises else "2.3"},
        "http_version": "1.1", "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"", "headers": list(headers), "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }  # fmt: skip
    asked = False

    async def receive() -> Message:
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": body, "more_body": False}
        await hung_up.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        gone.sent.append(message)
        if hung_up.is_set():
            if send_raises:
                raise OSError("client gone")
            return
        if message["type"] == "http.response.body" and message.get("body"):
            hung_up.set()

    async def drive() -> None:
        async with app.router.lifespan_context(app):
            with anyio.fail_after(timeout_s):  # its `TimeoutError` (an `OSError`) is raised out here
                try:
                    await app(scope, receive, send)
                except OSError as exc:  # what a raising `send` raised, come back out of the app
                    gone.escaped = exc

    anyio.run(drive)
    return gone
