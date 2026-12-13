"""The upstream client: one shared `httpx.AsyncClient`, a short list of forwarded headers, and transport
failures turned into OpenAI-shaped errors (02 §1)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager, suppress

import anyio
import httpx

from nona.core.walker import JSON
from nona.proxy.errors import NonaError

# Only these client headers reach the upstream. The key is passed through, never logged.
FORWARDED_HEADERS = ("authorization", "openai-organization", "openai-project")


# Upstream response headers relayed to the client: retry hints, request ids and quotas, which SDKs and users
# rely on. They carry no request content. Everything else (cookies, encodings, lengths) stays behind.
RELAYED_HEADERS = ("retry-after", "retry-after-ms", "x-should-retry", "x-request-id")
RELAYED_PREFIXES = ("x-ratelimit-", "openai-")

# What a client is told when the upstream fails, before its answer starts or while it streams.
TIMEOUT_MESSAGE = "the upstream did not answer in time"
UNAVAILABLE_MESSAGE = "the upstream could not be reached"


def relayed_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        name.lower(): value
        for name, value in headers.items()
        if name.lower() in RELAYED_HEADERS or name.lower().startswith(RELAYED_PREFIXES)
    }


def _forwarded(headers: Mapping[str, str]) -> dict[str, str]:
    lowered = {name.lower(): value for name, value in headers.items()}
    return {name: lowered[name] for name in FORWARDED_HEADERS if name in lowered}


class Upstream:
    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")

    async def get(self, path: str, headers: Mapping[str, str]) -> httpx.Response:
        return await self._send("GET", path, headers, None)

    async def post_json(self, path: str, body: dict[str, JSON], headers: Mapping[str, str]) -> httpx.Response:
        return await self._send("POST", path, headers, body)

    async def open_stream(
        self, path: str, body: dict[str, JSON], headers: Mapping[str, str]
    ) -> httpx.Response:
        """The upstream's answer once its headers are in, its body not read yet. The caller must close it
        (`close_reply`). Closing it never raises, even where httpx closes it itself (at the end of
        `aiter_bytes` or `aread`): `_send` puts every body in `_QuietClose`."""
        return await self._send("POST", path, headers, body, stream=True)

    @staticmethod
    async def read(response: httpx.Response) -> None:
        """Reads the rest of an answer from `_send` (`open_stream`, or any non-streaming call), failures
        turned into errors as before its headers; closes it either way."""
        try:
            with _mapped():
                await response.aread()
        finally:
            await close_reply(response)

    async def _send(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: dict[str, JSON] | None,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        """The answer, read whole and closed unless `stream`. It is always opened as a stream, so its body is
        `_QuietClose`d: httpx reading it whole itself (`send(stream=False)`) would raise what closing raises,
        turning an answer read in full into a 500 (#137)."""
        with _mapped():
            request = self._client.build_request(
                method, self._base_url + path, headers=_forwarded(headers), json=body
            )
            response = await self._client.send(request, stream=True)
        if isinstance(response.stream, httpx.AsyncByteStream):
            response.stream = _QuietClose(response.stream)
        if not stream:
            await self.read(response)
        return response


class _QuietClose(httpx.AsyncByteStream):
    """An answer's body whose closing is best effort. httpx doesn't map what closing a connection raises
    (httpcore errors, a TLS reset as `OSError`, `anyio.BrokenResourceError`): it would end a stream whose body
    was whole as a failure, or escape after the headers went out, its text naming the upstream."""

    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._stream:
            yield chunk

    async def aclose(self) -> None:
        with suppress(Exception):
            await self._stream.aclose()


async def close_reply(response: httpx.Response) -> None:
    """Closes an answer from `open_stream`, even under a cancellation (the client gone), which would stop any
    other `await` before it starts. Best effort: a connection that fails to close is dropped all the same."""
    with anyio.CancelScope(shield=True), suppress(Exception):
        await response.aclose()


@contextmanager
def _mapped() -> Iterator[None]:
    try:
        yield
    except httpx.TimeoutException:
        # `from None`: the httpx exception holds the URL; keep it out of tracebacks shown to clients.
        raise NonaError(504, "nona_upstream_timeout", TIMEOUT_MESSAGE) from None
    except (httpx.RequestError, httpx.InvalidURL):
        # Connection failures, broken compression, a malformed `upstream.base_url`.
        raise NonaError(502, "nona_upstream_unavailable", UNAVAILABLE_MESSAGE) from None
