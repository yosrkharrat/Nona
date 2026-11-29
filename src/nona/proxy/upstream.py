"""The upstream client: one shared `httpx.AsyncClient`, a short list of forwarded headers, and transport
failures turned into OpenAI-shaped errors (02 §1)."""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from nona.core.walker import JSON
from nona.proxy.errors import NonaError

# Only these client headers reach the upstream. The key is passed through, never logged.
FORWARDED_HEADERS = ("authorization", "openai-organization", "openai-project")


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

    async def _send(
        self, method: str, path: str, headers: Mapping[str, str], body: dict[str, JSON] | None
    ) -> httpx.Response:
        try:
            return await self._client.request(
                method, self._base_url + path, headers=_forwarded(headers), json=body
            )
        except httpx.TimeoutException:
            # `from None`: the httpx exception holds the URL; keep it out of tracebacks shown to clients.
            raise NonaError(504, "nona_upstream_timeout", "the upstream did not answer in time") from None
        except (httpx.RequestError, httpx.InvalidURL):
            # Connection failures, broken compression, a malformed `upstream.base_url`. Redirects aren't followed.
            raise NonaError(502, "nona_upstream_unavailable", "the upstream could not be reached") from None
