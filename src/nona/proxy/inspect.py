"""`POST /v1/nona/anonymize` (02 §2): what Nona would do to one text, with the values it found.

It returns original values, so it answers only a caller on this machine: the peer is `127.0.0.1` or `::1`
(not the rest of `127.0.0.0/8`, where sidecar proxies such as Envoy's sit), the request carries no
forwarding header (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`), which a reverse proxy usually adds, and its one
`Host` header names this machine (`localhost`, a `127.x.x.x` address or `[::1]`, port 1-65535): a web page
whose name was rebound to 127.0.0.1 (DNS rebinding) reaches the proxy from the loopback peer, but sends its
own name. It doesn't exist under `server.inspection_api: false`. To anyone else it is an ordinary 404,
whatever the method. A reverse proxy on this machine that adds none of those headers still makes its clients
look local: turn the inspection API off behind one.
Detection runs like a chat request's: same body limit, slots and deadline, same fail-closed errors.
"""

from __future__ import annotations

import ipaddress
import re
import threading
from collections.abc import Mapping
from typing import Literal

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, ValidationError

from nona.core.observe import Stage
from nona.core.pipeline import Nona
from nona.core.pseudonymize import Anonymized
from nona.proxy.chat import anonymize, entity_counts, json_object, profile
from nona.proxy.errors import NonaError, error_body
from nona.proxy.settings import ProxySettings
from nona.proxy.telemetry import RequestRecord


class AnonymizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str
    policy: str = "default"
    language_hint: Literal["fr", "en", "ar", "aeb"] | None = None  # accepted; every language is detected


INSPECT_PATH = "/v1/nona/anonymize"
_LOCAL = (ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1"))
_FORWARDED = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip")
# A name, or an IPv6 literal in brackets, then an optional port: what a browser sends for http://<host>:<port>.
_HOST = re.compile(r"(?:(?P<name>[A-Za-z0-9.-]+)|\[(?P<v6>[0-9A-Fa-f:]+)\])(?::(?P<port>[0-9]{1,5}))?")


def is_loopback(host: str | None) -> bool:
    """`host` is `127.0.0.1` or `::1` (also `::ffff:127.0.0.1`). A name isn't."""
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    mapped = address.ipv4_mapped if isinstance(address, ipaddress.IPv6Address) else None
    return (mapped or address) in _LOCAL


def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def is_local_host(host: str | None) -> bool:
    """`host`, a `Host` header, is `localhost` (any case), an IPv4 loopback address (`127.0.0.0/8`) or
    `[::1]`, with an optional port from 1 to 65535. An address can't be rebound, unlike a name: `localhost.`,
    `*.localhost` and every other name are refused, as they may resolve elsewhere (#180). IPv4-mapped forms
    (`[::ffff:127.0.0.1]`) are refused too: nothing needs them, and the rule stays short."""
    match = _HOST.fullmatch(host or "")
    if match is None or (match["port"] is not None and not 0 < int(match["port"]) < 65536):
        return False
    if match["v6"] is not None:
        return _address(match["v6"]) == ipaddress.IPv6Address("::1")
    address = _address(match["name"])
    if address is None:
        return match["name"].lower() == "localhost"
    return isinstance(address, ipaddress.IPv4Address) and address.is_loopback


def is_local(request: Request) -> bool:
    """The caller is on this machine, under this machine's name, and the request wasn't forwarded (module
    docstring). Two `Host` headers, or none, aren't local."""
    peer = request.client.host if request.client else None
    hosts = request.headers.getlist("host")
    return (
        is_loopback(peer)
        and len(hosts) == 1
        and is_local_host(hosts[0])
        and not any(h in request.headers for h in _FORWARDED)
    )


def entity_items(anonymized: Anonymized, text: str) -> list[dict[str, object]]:
    """Every mention in `text`, as the inspection API lists it: a pseudonymized one with its placeholder and
    the email's owner, a redacted one with what replaced it (`[CARD]`); in text order."""
    items: list[dict[str, object]] = [
        {
            "placeholder": entity.placeholder,
            "type": entity.type.value,
            "start": span.start,
            "end": span.end,
            "value": text[span.start : span.end],
            "score": span.score,
            "detector": span.detector,
            "owner": entity.owner,
        }
        for entity in anonymized.entities
        for span in entity.mentions
    ]
    items += [
        {
            "placeholder": f"[{span.type.value}]",
            "type": span.type.value,
            "start": span.start,
            "end": span.end,
            "value": text[span.start : span.end],
            "score": span.score,
            "detector": span.detector,
            "owner": None,
        }
        for span in anonymized.redacted
    ]
    return sorted(items, key=lambda item: (item["start"], item["end"]))  # pyright: ignore[reportArgumentType]


_TIMED = (Stage.NORMALIZE, Stage.DETECT, Stage.LINK, Stage.REWRITE)


async def anonymize_route(
    request: Request,
    settings: ProxySettings,
    profiles: Mapping[str, Nona],
    slots: threading.BoundedSemaphore,
) -> Response:
    if not is_local(request):
        raise NonaError(404, "nona_not_found", "Not Found", "invalid_request_error")
    record: RequestRecord = request.state.record
    if request.method != "POST":
        record.error_code = "nona_method_not_allowed"
        body = error_body("nona_method_not_allowed", "Method Not Allowed", "invalid_request_error")
        return JSONResponse(body, status_code=405, headers={"Allow": "POST"})
    body = await json_object(request, settings.max_body_bytes)
    try:
        asked = AnonymizeRequest.model_validate(body)
    except ValidationError as exc:
        # An unknown field's name is the client's text: reported without it.
        errors = [
            {**e, "loc": ("unknown field",)} if e["type"] == "extra_forbidden" else e for e in exc.errors()
        ]
        raise RequestValidationError(errors) from None
    nona = profile(profiles, asked.policy)
    record.messages = 1
    timeout_s = settings.detector_timeout_ms / 1000
    conversation = await anonymize(nona, [asked.text], timeout_s, slots, record.observer)
    record.entities = entity_counts(conversation, [asked.text])
    durations = record.observer.durations()
    anonymized = conversation.messages[0]
    return JSONResponse(
        {
            "text": anonymized.text,
            "entities": entity_items(anonymized, asked.text),
            "timing_ms": {s.value: round(durations.get(s, 0.0) * 1000) for s in _TIMED},
        }
    )
