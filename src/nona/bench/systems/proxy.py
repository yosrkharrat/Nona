"""`nona` and `nona-ner` on the wire (FR-21, #115): each request goes through the proxy app, built from a
`nona.yaml`-shaped config the way `nona serve` builds it, to a mock upstream that captures what it receives.
That captured payload is what the benchmark scores, so a proxy that dropped, reordered or leaked a message
would show in the numbers.

The proxy runs in this process (`httpx.ASGITransport`, its lifespan included) and the upstream is an
`httpx.MockTransport`: no port is opened and nothing leaves the machine. Each `payloads` call is one stateless
Chat Completions request (ADR-0002), with a mapping of its own, exactly what `nona serve` does with the same
history.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

import anyio
import httpx
from fastapi import FastAPI

from nona.bench.dataset import Conversation
from nona.config import Loaded, NonaConfig
from nona.proxy.app import create_app
from nona.proxy.telemetry import Telemetry

# Long enough for a long conversation under NER on a laptop CPU: a 504 would leave it unscored. The
# benchmark measures detection, not latency (S7 measures that).
BENCH_DETECTOR_TIMEOUT_MS = 600_000

# The answer of the mock upstream: a minimal completion. The proxy restores it; the benchmark ignores it.
_COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-bench",
    "object": "chat.completion",
    "created": 0,
    "model": "bench",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}


class BenchError(RuntimeError):
    """A conversation that can't be scored: the proxy refused it (fail closed) or failed (a 500 can be the
    harness's own mock upstream), or the upstream got something else than the conversation. The message
    names the conversation, the status and Nona's error code, never its text."""


def bench_config(ner: Literal["required", "disabled"]) -> NonaConfig:
    """A default `nona.yaml`, but for `detection.ner`, the detector deadline and an upstream URL that can't
    resolve (the mock transport answers anyway; nothing would reach a real provider by mistake)."""
    return NonaConfig.model_validate(
        {
            "upstream": {"base_url": "http://upstream.invalid/v1"},
            "detection": {"ner": ner, "detector_timeout_ms": BENCH_DETECTOR_TIMEOUT_MS},
        }
    )


class ProxySystem:
    def __init__(
        self,
        loaded: Loaded,
        *,
        name: str,
        on_upstream: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """`loaded` is `nona.config.build(config)`, as `nona serve` makes it. `on_upstream` sees each body
        the upstream receives."""
        self._name = name
        self._captured: list[dict[str, Any]] = []
        self._on_upstream = on_upstream
        # Only warnings: a request log line per turn would bury the table. No spans, no exporter.
        self._app: FastAPI = create_app(
            loaded.settings,
            loaded.profiles,
            ner=loaded.ner,
            telemetry=Telemetry(log_level=logging.WARNING),
            upstream_transport=httpx.MockTransport(self._upstream),
        )

    @property
    def name(self) -> str:
        return self._name

    def _upstream(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content)
        self._captured.append(body)
        if self._on_upstream is not None:
            self._on_upstream(body)
        return httpx.Response(200, json=_COMPLETION)

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        async with (
            self._app.router.lifespan_context(self._app),
            httpx.AsyncClient(  # no client timeout: ASGITransport ignores it; the detector deadline holds
                transport=httpx.ASGITransport(app=self._app), base_url="http://nona.bench"
            ) as client,
        ):
            return await client.post("/v1/chat/completions", json=body)

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        """Runs its own event loop: call it from synchronous code, not from inside a running loop."""
        turns = conversation.turns
        where = f"conversation {conversation.id}"
        self._captured.clear()
        reply = anyio.run(
            self._post, {"model": "bench", "messages": [{"role": t.role, "content": t.text} for t in turns]}
        )
        if reply.status_code != 200:
            # Status and Nona's error code only: the message could, in another version, quote the request.
            try:
                code = reply.json()["error"]["code"]
            except (ValueError, KeyError, TypeError):
                code = None
            raise BenchError(f"the proxy answered {where} with {reply.status_code} {code}")
        if len(self._captured) != 1:
            raise BenchError(f"{where}: {len(self._captured)} upstream requests")
        messages = self._captured[0].get("messages")
        if not isinstance(messages, list) or len(messages) != len(turns):
            raise BenchError(f"{where}: the upstream got another number of messages")
        sent: list[str] = []
        for turn, message in zip(turns, messages, strict=True):
            if not isinstance(message, dict) or message.get("role") != turn.role:
                raise BenchError(f"{where}: the upstream got the messages out of order")
            content = message.get("content")
            if not isinstance(content, str):
                raise BenchError(f"{where}: a message reached the upstream without text")
            sent.append(content)
        return sent
