"""`POST /v1/chat/completions`, non-streaming (02 §1): anonymize the whole history with one mapping, forward,
restore the answer. The mapping lives only in this request's frames and is dropped with them (ADR-0002)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter

import anyio
import anyio.to_thread
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import AnonymizedConversation
from nona.core.walker import JSON, replace_request_texts, request_texts, restore_response, restore_strings
from nona.proxy.errors import NonaError
from nona.proxy.schema import ChatCompletionRequest
from nona.proxy.settings import ProxySettings
from nona.proxy.upstream import Upstream, relayed_headers


def entity_header(conversation: AnonymizedConversation) -> str:
    """`X-Nona-Entities`: `TYPE=n` per type, sorted; placeholders counted by their `TYPE_` prefix, redacted
    spans by their type. Counts only, never values."""
    counts: Counter[str] = Counter(p.rsplit("_", 1)[0] for p in conversation.mapping.placeholders)
    counts.update(str(span.type) for message in conversation.messages for span in message.redacted)
    return ",".join(f"{kind}={n}" for kind, n in sorted(counts.items()))


def _not_json(_literal: str) -> JSON:
    raise ValueError


async def _body(request: Request, max_bytes: int) -> dict[str, JSON]:
    raw = await request.body()
    if len(raw) > max_bytes:
        raise NonaError(413, "nona_body_too_large", "the request body is too large", "invalid_request_error")
    try:
        body: JSON = json.loads(raw, parse_constant=_not_json)  # NaN/Infinity: not JSON, can't be forwarded
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise NonaError(
            400, "nona_invalid_request", "the body must be a JSON object", "invalid_request_error"
        )
    try:
        parsed = ChatCompletionRequest.model_validate(body)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None
    if parsed.stream:
        raise NonaError(
            400,
            "nona_stream_not_supported",
            "streaming arrives in a later version; send stream: false",
            "invalid_request_error",
        )
    return body


class _BusyError(RuntimeError):
    pass


async def anonymize(
    nona: Nona, texts: list[str], timeout_s: float, slots: threading.BoundedSemaphore
) -> AnonymizedConversation:
    """Detection in a worker thread, under a deadline. A detector error or a timeout fails closed: nothing is
    forwarded (ADR-0003). A thread can't be killed, so a timed-out detection finishes in the background and
    its result is dropped; it keeps its slot in `slots` until it really ends, so abandoned work can't pile up
    (when every slot is taken, 503 at once). The detector's own message is never copied (deep dive G)."""

    def detect() -> AnonymizedConversation:
        if not slots.acquire(blocking=False):
            raise _BusyError
        try:
            return nona.anonymize_messages(texts)
        finally:
            slots.release()

    try:
        with anyio.fail_after(timeout_s):
            return await anyio.to_thread.run_sync(detect, abandon_on_cancel=True)
    except _BusyError:
        raise NonaError(
            503, "nona_detector_busy", "the detector is busy; nothing was sent upstream"
        ) from None
    except DetectorError:
        raise NonaError(
            503, "nona_detector_unavailable", "the detector failed; nothing was sent upstream"
        ) from None
    except TimeoutError:
        raise NonaError(
            504, "nona_detector_timeout", "detection took too long; nothing was sent upstream"
        ) from None


async def complete(
    request: Request,
    settings: ProxySettings,
    nona: Nona,
    upstream: Upstream,
    slots: threading.BoundedSemaphore,
) -> Response:
    started = time.perf_counter()
    body = await _body(request, settings.max_body_bytes)
    texts = request_texts(body, on_image=settings.on_image)
    conversation = await anonymize(nona, texts, settings.detector_timeout_ms / 1000, slots)
    outgoing = replace_request_texts(body, conversation.texts, on_image=settings.on_image)
    headers = {"X-Nona-Request-Id": uuid.uuid4().hex}
    entities = entity_header(conversation)
    if entities:
        headers["X-Nona-Entities"] = entities

    if request.headers.get("x-nona-dry-run", "").lower() == "true":
        headers["X-Nona-Overhead-Ms"] = str(round((time.perf_counter() - started) * 1000))
        return JSONResponse(outgoing, headers=headers)

    sent = time.perf_counter()
    reply = await upstream.post_json("/chat/completions", outgoing, request.headers)
    upstream_s = time.perf_counter() - sent

    def restore(text: str) -> str:
        return Nona.restore(text, conversation.mapping)

    headers.update(relayed_headers(reply.headers))
    try:
        answer: JSON = json.loads(reply.content)
    except ValueError:  # not JSON: restored as text, re-encoded and labelled UTF-8
        mime = reply.headers.get("content-type", "text/plain").split(";")[0].strip() or "text/plain"
        content, media_type = restore(reply.text).encode(), f"{mime}; charset=utf-8"
    else:
        choices = answer.get("choices") if isinstance(answer, dict) else None
        if reply.is_success and isinstance(answer, dict) and isinstance(choices, list):
            restored = restore_response(answer, restore)
        else:  # an error, or JSON that isn't a completion: every string value (it can echo the prompt)
            restored = restore_strings(answer, restore)
        content, media_type = json.dumps(restored, ensure_ascii=False).encode(), "application/json"
    headers["X-Nona-Overhead-Ms"] = str(max(0, round((time.perf_counter() - started - upstream_s) * 1000)))
    return Response(content, status_code=reply.status_code, media_type=media_type, headers=headers)
