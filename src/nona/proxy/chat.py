"""`POST /v1/chat/completions` (02 §1): anonymize the whole history with one mapping, forward, restore the
answer, whole or, for `stream: true`, event by event as it arrives (spec §5.3). The mapping lives only in this
request's frames and is dropped with them (ADR-0002)."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Sequence
from collections.abc import Mapping as AbcMapping
from contextlib import suppress
from typing import ParamSpec, TypeVar, cast

import anyio
import anyio.to_thread
import httpx
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.types import Receive, Scope, Send

from nona.core.observe import SILENT, Observer, observing
from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import AnonymizedConversation, restore_counted
from nona.core.types import EntityType
from nona.core.walker import JSON, replace_request_texts, request_texts, restore_response, restore_strings
from nona.proxy.errors import ErrorCode, ErrorType, NonaError, error_body
from nona.proxy.schema import ChatCompletionRequest
from nona.proxy.settings import ProxySettings
from nona.proxy.sse import Event, EventDecoder, encode
from nona.proxy.stream import ChunkRewriter, Rewritten
from nona.proxy.telemetry import (
    Metrics,
    ProxyStage,
    RequestRecord,
    Telemetry,
    failure_name,
    mentions,
    upstream_failed,
)
from nona.proxy.upstream import (
    TIMEOUT_MESSAGE,
    UNAVAILABLE_MESSAGE,
    Upstream,
    close_reply,
    relayed_headers,
)


def _folded(surface: str) -> str:
    """A redacted value without separators or case, so `4111 1111…` and `4111-1111…` count once."""
    return re.sub(r"[\s.\-_/]", "", surface).casefold()


def entity_counts(conversation: AnonymizedConversation, originals: Sequence[str]) -> dict[str, int]:
    """Entities per type, sorted (`X-Nona-Entities`, the log line). Each entity counts once however often it
    appears: a pseudonymized one by its id (a placeholder the user typed is not an entity), a redacted one by
    its text in `originals`. Counts only."""
    seen: set[tuple[str, object]] = set()
    for message, original in zip(conversation.messages, originals, strict=True):
        seen.update((str(entity.type), entity.id) for entity in message.entities)
        seen.update((str(span.type), _folded(original[span.start : span.end])) for span in message.redacted)
    return dict(sorted(Counter(kind for kind, _ in seen).items()))


def _not_json(_literal: str) -> JSON:
    raise ValueError


def _finite(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):  # `1e999`: Python reads it as inf, which isn't JSON
        raise ValueError
    return value


def _loads(raw: bytes) -> JSON:
    """Strict JSON: no NaN, no Infinity, no number too large for a float."""
    loaded: JSON = json.loads(raw, parse_constant=_not_json, parse_float=_finite)
    return loaded


_TOO_LARGE: tuple[int, ErrorCode, str, ErrorType] = (
    413,
    "nona_body_too_large",
    "the request body is too large",
    "invalid_request_error",
)


async def _read(request: Request, max_bytes: int) -> bytes:
    """The body, read chunk by chunk and cut off past `max_bytes`, so a huge body is never held in memory."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_bytes:
        raise NonaError(*_TOO_LARGE)
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise NonaError(*_TOO_LARGE)
        chunks.append(chunk)
    return b"".join(chunks)


async def json_object(request: Request, max_bytes: int) -> dict[str, JSON]:
    """The body as a JSON object that can be sent as UTF-8, else 400 (413 past `max_bytes`)."""
    raw = await _read(request, max_bytes)
    try:
        body = _loads(raw)  # NaN, Infinity, 1e999: not JSON, can't be forwarded
    except (ValueError, RecursionError):
        body = None
    if not isinstance(body, dict):
        raise NonaError(
            400, "nona_invalid_request", "the body must be a JSON object", "invalid_request_error"
        )
    try:
        json.dumps(body, ensure_ascii=False).encode()
    except UnicodeEncodeError:  # a lone surrogate (`\ud83d`): can't be sent as UTF-8
        raise NonaError(
            400,
            "nona_invalid_request",
            "the body holds text that isn't valid Unicode",
            "invalid_request_error",
        ) from None
    return body


def profile(profiles: AbcMapping[str, Nona], name: str) -> Nona:
    """The `Nona` of policy profile `name` (02 §5), else 400. A client asking for a profile that doesn't
    exist must not have its text handled under another one without knowing. The name is never echoed."""
    if name not in profiles:
        raise NonaError(400, "nona_invalid_request", "unknown policy profile", "invalid_request_error")
    return profiles[name]


async def _body(request: Request, max_bytes: int) -> tuple[dict[str, JSON], bool]:
    """The body, and whether it asks for a stream."""
    body = await json_object(request, max_bytes)
    try:
        parsed = ChatCompletionRequest.model_validate(body)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None
    return body, bool(parsed.stream)


async def anonymize(
    nona: Nona,
    texts: list[str],
    timeout_s: float,
    slots: threading.BoundedSemaphore,
    watch: Observer = SILENT,
) -> AnonymizedConversation:
    """Detection in a worker thread, under a deadline that includes waiting for a slot. A detector error or a
    timeout fails closed: nothing is forwarded (ADR-0003). A thread can't be killed, so a timed-out detection
    finishes in the background and its result is dropped; it keeps its slot until it really ends, so at most
    `slots` detections ever run. A request still waiting when its deadline passes gives up without running.
    The detector's own message is never copied (deep dive G). `watch` sees the pipeline's stages
    (ADR-0005)."""
    abandoned = threading.Event()

    def detect() -> AnonymizedConversation | None:
        if not slots.acquire(timeout=timeout_s):
            return None
        try:
            if abandoned.is_set():
                return None
            with observing(watch):
                return nona.anonymize_messages(texts)
        finally:
            slots.release()

    try:
        with anyio.move_on_after(timeout_s):
            result = await anyio.to_thread.run_sync(detect, abandon_on_cancel=True)
            if result is not None:
                return result
    except (DetectorError, TimeoutError):  # a recognizer's own TimeoutError is a failure, not the deadline
        raise NonaError(
            503, "nona_detector_unavailable", "the detector failed; nothing was sent upstream"
        ) from None
    finally:  # on every way out (deadline, error, outside cancellation) a thread still waiting won't run
        abandoned.set()
    raise NonaError(504, "nona_detector_timeout", "detection took too long; nothing was sent upstream")


def _is_json(mime: str) -> bool:
    return mime == "application/json" or mime.endswith("+json")


def _textual(mime: str) -> bool:
    """A body Nona may decode and rewrite. No content type counts as binary: it is relayed as is."""
    return mime.startswith("text/") or _is_json(mime) or mime.endswith(("+xml", "/xml"))


def _restore_json(answer: JSON, success: bool, restore: Callable[[str], str]) -> JSON:
    choices = answer.get("choices") if isinstance(answer, dict) else None
    if success and isinstance(answer, dict) and isinstance(choices, list):
        return restore_response(answer, restore)
    return restore_strings(
        answer, restore
    )  # an error, or JSON that isn't a completion: it can echo the prompt


def _dry_run(request: Request) -> bool:
    """`X-Nona-Dry-Run`: `true` or `false`. Anything else is refused: a client asking for a preview with
    another spelling (`1`, `yes`) must not have its request sent."""
    value = request.headers.get("x-nona-dry-run")
    if value is None or value.lower() == "false":
        return False
    if value.lower() == "true":
        return True
    raise NonaError(
        400, "nona_invalid_request", "X-Nona-Dry-Run must be true or false", "invalid_request_error"
    )


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _mime(headers: httpx.Headers) -> str:
    return (headers.get("content-type") or "").split(";")[0].strip().lower()


def _error_event(code: ErrorCode, message: str) -> bytes:
    return encode(Event(("data: " + json.dumps(error_body(code, message, "server_error")),)))


class _StreamedAnswer:
    """One upstream event stream, restored event by event (spec §5.3 to §5.5). `events` is the body. The
    stream's overhead and unknown placeholders are counted once, when `events` ends: before the response's
    last message, so the request's log line has them, as long as the stream ends there (a client gone on an
    ASGI 2.4 server ends the request first). Its `repr` shows nothing: it holds the model's text and the
    mapping."""

    def __init__(
        self,
        reply: httpx.Response,
        conversation: AnonymizedConversation,
        record: RequestRecord,
        metrics: Metrics,
        request_side_s: float,
    ) -> None:
        self._reply = reply
        self._rewriter = ChunkRewriter(conversation.mapping)
        self._record = record
        self._metrics = metrics
        self._request_side_s = request_side_s
        self._restore_s = 0.0
        self._text_in: float | None = None  # when the first upstream event with text arrived
        self._text_out = False  # the first event with text went out (TTFT observed)
        self._counted = False

    def __repr__(self) -> str:
        return "<_StreamedAnswer>"

    async def events(self) -> AsyncGenerator[bytes, None]:
        """Every `Exception` ends the stream here with an error event: one that escaped would be re-raised by
        Starlette after the request ended, logged as `ok` and with its text. Only stops go on."""
        decoder = EventDecoder()
        failed: tuple[ErrorCode, str] | None = None
        # content-encoding undone, as the non-streaming path reads; an async generator, closed below
        reads = cast("AsyncGenerator[bytes, None]", self._reply.aiter_bytes())
        try:
            while True:
                try:
                    raw = await anext(reads)
                except StopAsyncIteration:
                    break
                except httpx.TimeoutException:
                    failed = ("nona_upstream_timeout", TIMEOUT_MESSAGE)
                    break
                except (httpx.RequestError, httpx.StreamError):
                    failed = ("nona_upstream_unavailable", UNAVAILABLE_MESSAGE)
                    break
                for event in self._timed(decoder.feed, raw):
                    yield self._rewrite(event)
            if failed is None:  # what the end completes (a last `\r`); an event cut off is dropped either way
                for event in self._timed(decoder.end):
                    yield self._rewrite(event)
            # What is held is at most a placeholder and what its boundary needs: flushing writes nothing
            # unsafe.
            flushed = self._timed(self._rewriter.end)
            if flushed.data:
                yield self._sent(flushed, time.perf_counter())
            if failed is not None:
                self._record.error_code, self._record.upstream_failed = failed[0], True
                yield _error_event(*failed)
        except Exception as exc:  # a bug in Nona: what is held is dropped, a broken rewriter can't be trusted
            self._record.error_code, self._record.failure = "nona_internal_error", failure_name(exc)
            yield _error_event("nona_internal_error", "internal error in the proxy")
        finally:
            with anyio.CancelScope(shield=True):  # a stop too: it would stop any other `await` here
                with suppress(Exception):  # closing is best effort; its error would escape after the 200
                    await reads.aclose()
                await close_reply(self._reply)
            self.count()

    def _timed(self, work: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
        started = time.perf_counter()
        try:
            return work(*args, **kwargs)
        finally:
            seconds = time.perf_counter() - started
            self._restore_s += seconds
            self._record.observer.add(ProxyStage.RESTORE, seconds)

    def _rewrite(self, event: Event) -> bytes:
        """`event` restored. The TTFT starts when its processing does, not when its read arrived: the events
        before it in that read may have waited for the client."""
        started = time.perf_counter()
        return self._sent(self._timed(self._rewriter.event, event), started)

    def _sent(self, out: Rewritten, started: float) -> bytes:
        """`out.data`, timing the first text to go out from the first to come in (TTFT)."""
        if out.text_in and self._text_in is None:
            self._text_in = started
        if out.text_out and not self._text_out and self._text_in is not None:
            self._text_out = True
            self._metrics.ttft_overhead.observe(time.perf_counter() - self._text_in)
        return out.data

    def count(self) -> None:
        """The stream's overhead (request side and restoring) and unknown placeholders, once."""
        if self._counted:
            return
        self._counted = True
        seconds = self._request_side_s + self._restore_s
        self._metrics.overhead.observe(seconds)
        self._record.overhead_ms = round(seconds * 1000)
        for kind, n in self._rewriter.unknown.items():
            self._metrics.restore_unknown.labels(kind.value).inc(n)

    async def close(self, events: AsyncGenerator[bytes, None]) -> None:
        """`events` closed, so its `finally` runs if it was left waiting at a `yield`; the upstream answer
        closed and the stream counted, if `events` never started."""
        with anyio.CancelScope(shield=True):
            try:
                await events.aclose()
            finally:
                await close_reply(self._reply)
        self.count()


class _EventStream(StreamingResponse):
    """A `_StreamedAnswer`'s events, closed when this response's call ends however it ends: sent, the client
    gone (the generator may then be left waiting at a `yield`, or never started), or a failure on the way."""

    def __init__(self, answer: _StreamedAnswer, headers: dict[str, str]) -> None:
        self._events = answer.events()
        self._answer = answer
        super().__init__(self._events, media_type="text/event-stream", headers=headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._answer.close(self._events)


async def complete(
    request: Request,
    settings: ProxySettings,
    profiles: AbcMapping[str, Nona],
    upstream: Upstream,
    slots: threading.BoundedSemaphore,
    telemetry: Telemetry,
) -> Response:
    record: RequestRecord = request.state.record
    body, stream = await _body(request, settings.max_body_bytes)
    dry_run = record.dry_run = _dry_run(request)
    nona = profile(profiles, request.headers.get("x-nona-policy", "default"))
    started = time.perf_counter()  # after the upload: a slow client is not proxy overhead
    texts = request_texts(body, on_image=settings.on_image)
    record.messages = len(texts)
    timeout_s = settings.detector_timeout_ms / 1000
    conversation = await anonymize(nona, texts, timeout_s, slots, record.observer)
    outgoing = replace_request_texts(body, conversation.texts, on_image=settings.on_image)
    headers: dict[str, str] = {}
    record.entities = entity_counts(conversation, texts)
    if record.entities:
        headers["X-Nona-Entities"] = ",".join(f"{kind}={n}" for kind, n in record.entities.items())
    for (kind, found_by), n in mentions(conversation).items():
        telemetry.metrics.entities.labels(kind.value, found_by.value).inc(n)

    if dry_run:  # the JSON preview, `stream` or not: it shows what would be sent, and nothing is
        seconds = time.perf_counter() - started
        telemetry.metrics.overhead.observe(seconds)
        record.overhead_ms = round(seconds * 1000)
        headers["X-Nona-Overhead-Ms"] = str(record.overhead_ms)
        return JSONResponse(outgoing, headers=headers)

    sent = time.perf_counter()
    with record.observer.stage(ProxyStage.UPSTREAM):
        if not stream:
            reply = await upstream.post_json("/chat/completions", outgoing, request.headers)
        else:
            reply = await upstream.open_stream("/chat/completions", outgoing, request.headers)
            stream = reply.is_success and _mime(reply.headers) == "text/event-stream"
            if not stream:  # an error, or an upstream that ignores `stream`: read whole, relayed as JSON
                await upstream.read(reply)
    upstream_s = time.perf_counter() - sent
    record.upstream_failed = upstream_failed(reply.status_code)
    headers.update(relayed_headers(reply.headers))
    if not stream:
        return _relay(reply, conversation, headers, record, telemetry.metrics, started, upstream_s)
    request_side_s = sent - started  # the headers go out before anything is restored
    headers["X-Nona-Overhead-Ms"] = str(round(request_side_s * 1000))
    record.stream = True
    return _EventStream(
        _StreamedAnswer(reply, conversation, record, telemetry.metrics, request_side_s), headers
    )


def _relay(
    reply: httpx.Response,
    conversation: AnonymizedConversation,
    headers: dict[str, str],
    record: RequestRecord,
    metrics: Metrics,
    started: float,
    upstream_s: float,
) -> Response:
    """A whole upstream answer, restored: JSON string by string, other text as text, binary as is. Unknown
    placeholders are counted for the way that wins only: the text way restores what the JSON way had."""

    def counting(into: Counter[EntityType]) -> Callable[[str], str]:
        def restore(text: str) -> str:
            restored = restore_counted(text, conversation.mapping)
            into.update(restored.unknown)
            return restored.text

        return restore

    content_type = reply.headers.get("content-type")
    mime = _mime(reply.headers)
    unknown: Counter[EntityType] = Counter()
    with record.observer.stage(ProxyStage.RESTORE):
        try:  # strict JSON only; NaN, 1e999 or nesting deeper than Python's stack go down the text path
            if not _is_json(mime):
                raise ValueError
            restored = _restore_json(_loads(reply.content), reply.is_success, counting(unknown))
            content, media_type = json.dumps(restored, ensure_ascii=False).encode(), "application/json"
        except (ValueError, RecursionError):  # a lone surrogate (`\ud83d`) can't be encoded: a ValueError
            unknown = Counter()
            if reply.content and _textual(mime):  # restored as text, re-encoded and labelled UTF-8
                text = counting(unknown)(reply.text)
                content, media_type = text.encode(), f"{mime or 'text/plain'}; charset=utf-8"
            else:  # empty or binary: relayed byte for byte
                content, media_type = reply.content, content_type
    for kind, n in unknown.items():
        metrics.restore_unknown.labels(kind.value).inc(n)
    seconds = max(0.0, time.perf_counter() - started - upstream_s)
    metrics.overhead.observe(seconds)
    record.overhead_ms = round(seconds * 1000)
    headers["X-Nona-Overhead-Ms"] = str(record.overhead_ms)
    return Response(content, status_code=reply.status_code, media_type=media_type, headers=headers)
