"""`nona` and `nona-ner` on the wire (FR-21, #115): each request goes through the proxy app, built from a
`nona.yaml`-shaped config the way `nona serve` builds it, to a mock upstream that captures what it receives.
That captured payload is what the benchmark scores, so a proxy that dropped, reordered or leaked a message
would show in the numbers.

The proxy runs in this process (`httpx.ASGITransport`, its lifespan included) and the upstream is an
`httpx.MockTransport`: no port is opened and nothing leaves the machine. Each `payloads` call is one stateless
Chat Completions request (ADR-0002), with a mapping of its own, exactly what `nona serve` does with the same
history.

`exchange` is the same request with the upstream's answer chosen (#132): a JSON completion, or the same text
streamed in pieces. It gives back what the upstream received and what the client got, restored.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import anyio
import httpx
from fastapi import FastAPI

from nona.bench.dataset import Conversation
from nona.bench.restoration import Exchange, Reply, assembled_content, completion_json, completion_sse
from nona.bench.systems import BenchError
from nona.config import Loaded, NonaConfig
from nona.core.types import EntityType
from nona.proxy.app import create_app
from nona.proxy.telemetry import Telemetry

# Long enough for a long conversation under NER on a laptop CPU: a 504 would leave it unscored. The
# benchmark measures detection, not latency (S7 measures that).
BENCH_DETECTOR_TIMEOUT_MS = 600_000

# The answer of the mock upstream when none is given: a minimal completion. The leak scoring ignores it.
_DEFAULT_REPLY = Reply("ok")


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
        versions: Mapping[str, str] | None = None,
    ) -> None:
        """`loaded` is `nona.config.build(config)`, as `nona serve` makes it. `on_upstream` sees each body
        the upstream receives."""
        self._name = name
        self._versions = dict(versions or {})
        self._captured: list[dict[str, Any]] = []
        self._reply = _DEFAULT_REPLY
        self._on_upstream = on_upstream
        # The `Nona` the app answers requests without `X-Nona-Policy` with, as the bench's: its mapping of a
        # request is what the proxy restores from.
        self._nona = loaded.profiles["default"]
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

    def versions(self) -> Mapping[str, str]:
        return self._versions

    def _upstream(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content)
        self._captured.append(body)
        if self._on_upstream is not None:
            self._on_upstream(body)
        if self._reply.pieces is None:
            return httpx.Response(200, json=completion_json(self._reply.text))
        return httpx.Response(
            200, content=completion_sse(self._reply.pieces), headers={"content-type": "text/event-stream"}
        )

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        async with (
            self._app.router.lifespan_context(self._app),
            httpx.AsyncClient(  # no client timeout: ASGITransport ignores it; the detector deadline holds
                transport=httpx.ASGITransport(app=self._app), base_url="http://nona.bench"
            ) as client,
        ):
            return await client.post("/v1/chat/completions", json=body)

    def exchange(self, conversation: Conversation, reply: Reply | None = None) -> Exchange:
        """One request with `conversation`'s turns; the upstream answers `reply`, streamed when it has
        pieces. `issued` is only worked out when a `reply` is given (empty otherwise). Runs its own event
        loop: call it from synchronous code, not from inside a running loop."""
        where = f"conversation {conversation.id}"
        self._reply = reply or _DEFAULT_REPLY
        stream = self._reply.pieces is not None
        body: dict[str, Any] = {
            "model": "bench",
            "messages": [{"role": t.role, "content": t.text} for t in conversation.turns],
        }
        if stream:
            body["stream"] = True
        self._captured.clear()
        try:
            response = anyio.run(self._post, body)
        finally:
            self._reply = _DEFAULT_REPLY
        if response.status_code != 200:
            # Status and Nona's error code only: the message could, in another version, quote the request.
            try:
                code = response.json()["error"]["code"]
            except (ValueError, KeyError, TypeError):
                code = None
            raise BenchError(f"the proxy answered {where} with {response.status_code} {code}")
        if len(self._captured) != 1:
            raise BenchError(f"{where}: {len(self._captured)} upstream requests")
        messages = self._captured[0].get("messages")
        if not isinstance(messages, list):
            raise BenchError(f"{where}: the upstream got no messages list")
        received = self._received(response, stream, where)
        issued = frozenset[tuple[EntityType, int]]() if reply is None else self._issued(conversation)
        return Exchange(messages, received, issued)  # pyright: ignore[reportUnknownArgumentType]

    def _issued(self, conversation: Conversation) -> frozenset[tuple[EntityType, int]]:
        """The placeholders of the request's own mapping, from the same `Nona` (its detection cache answers
        for the texts the proxy just read): the restorer's, not a scan of the payload, which would miss
        `aPHONE_1` and take a `PERSON_3` the user typed."""
        mapping = self._nona.anonymize_messages([t.text for t in conversation.turns]).mapping
        found: set[tuple[EntityType, int]] = set()
        for placeholder in mapping.placeholders:
            kind, _, number = placeholder.rpartition("_")
            found.add((EntityType(kind), int(number)))
        return frozenset(found)

    @staticmethod
    def _received(response: httpx.Response, stream: bool, where: str) -> str:
        """The text the client got: the assembled stream, or the JSON answer's content. Errors name `where`
        and the problem, never the body."""
        mime = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
        if stream:
            if mime != "text/event-stream":
                raise BenchError(f"{where}: the proxy's answer to a stream is not an event stream")
            try:
                return assembled_content(response.content)
            except ValueError as exc:
                raise BenchError(f"{where}: {exc}") from None
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            content = None
        if not isinstance(content, str):
            raise BenchError(f"{where}: the proxy's answer has no message content")
        return content

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        """Runs its own event loop: call it from synchronous code, not from inside a running loop."""
        turns = conversation.turns
        where = f"conversation {conversation.id}"
        messages = self.exchange(conversation).messages
        if len(messages) != len(turns):
            raise BenchError(f"{where}: the upstream got another number of messages")
        sent: list[str] = []
        for turn, message in zip(turns, messages, strict=True):
            if not isinstance(message, dict) or message.get("role") != turn.role:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise BenchError(f"{where}: the upstream got the messages out of order")
            content = message.get("content")
            if not isinstance(content, str):
                raise BenchError(f"{where}: a message reached the upstream without text")
            sent.append(content)
        return sent
