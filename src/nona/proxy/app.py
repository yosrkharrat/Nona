"""The FastAPI app (02 §1). `create_app` takes a ready `Nona`, so this module never loads the NER model.
`ProxySettings` lives in `nona.proxy.settings` and is re-exported here."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from opentelemetry import trace
from opentelemetry.trace import SpanContext, Status, StatusCode
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from nona.core.pipeline import Nona
from nona.core.walker import MalformedPayloadError, UnsupportedContentError
from nona.proxy.chat import complete
from nona.proxy.demo import DEMO_PATHS, add_demo_routes
from nona.proxy.errors import ErrorCode, NonaError, error_body
from nona.proxy.inspect import INSPECT_PATH, anonymize_route, is_local
from nona.proxy.settings import ProxySettings
from nona.proxy.telemetry import (
    FAILED,
    Outcome,
    ProxyStage,
    RequestRecord,
    Telemetry,
    failure_name,
    method_label,
    outcome,
    route_label,
    stop_part,
    stopped,
    upstream_failed,
)
from nona.proxy.upstream import Upstream, relayed_headers

__all__ = ["ProxySettings", "create_app"]

_HTTP_CODES: dict[int, ErrorCode] = {404: "nona_not_found", 405: "nona_method_not_allowed"}


def _record(request: Request) -> RequestRecord:
    record: RequestRecord = request.state.record
    return record


def _failed(request: Request, code: ErrorCode) -> None:
    _record(request).error_code = code


def _validation_message(exc: RequestValidationError) -> str:
    """Which fields are wrong, by path only. Pydantic's errors also carry the offending input, which is user
    text, so it is never copied (deep dive G)."""
    paths: list[str] = []
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", ()) if part != "body"]
        paths.append(".".join(location) or "body")
    return "invalid request: " + ", ".join(dict.fromkeys(paths))


class _CleanStops:
    """Below the request middleware, around the routes: a stop that comes with anything that can carry text
    goes on as a fresh stop (`stop_part`, #121), and a failure that came with it is noted on the request's
    record by class name. `_observed`'s own `except` doesn't see what a route raises that isn't an
    `Exception`: Starlette's middleware runs the route in a task group of its own and re-raises it from
    outside. It also notes on the record a client that went away: a `StreamingResponse` stops its body when
    it receives `http.disconnect`, and the body then just ends, with nothing raised where `_observed` can see
    it (uvicorn drops what is sent after a disconnect)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def noting_receive() -> Message:
            message = await receive()
            if message["type"] == "http.disconnect":
                record = scope.get("state", {}).get("record")
                if isinstance(record, RequestRecord):
                    record.disconnected = True
            return message

        try:
            await self.app(scope, noting_receive, send)
        except Exception:
            raise  # `_observed` answers it with a clean 500
        except BaseException as exc:
            rest = stop_part(exc)
            if rest is exc:
                raise
            record = scope.get("state", {}).get("record")
            if isinstance(record, RequestRecord) and not stopped(exc):
                record.failure = failure_name(exc)
            raise rest from None


class _Streamed(Response):
    """A streamed response that ends its request when its own call does: the body sent, the client gone or a
    failure on the way. Starlette's middleware calls it in the middleware's task once `dispatch` returned, so
    whatever ends the call (a `send` raising, a cancellation) reaches it; the body iterator never sees
    those."""

    def __init__(self, response: Response, ended: Callable[[BaseException | None], None]) -> None:
        # Not `Response.__init__`, which would render a body: this one only passes the call on.
        self.response = response
        self.status_code = response.status_code
        self.raw_headers = response.raw_headers
        self.background = None
        self._ended = ended

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.response(scope, receive, send)
        except BaseException as exc:
            self._ended(exc)
            raise
        self._ended(None)


def create_app(
    settings: ProxySettings,
    nona: Nona | Mapping[str, Nona],
    *,
    ner: bool,
    telemetry: Telemetry | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """`nona` is one `Nona`, or one per policy profile (`nona.config.build`), `default` included;
    `X-Nona-Policy` picks one. `telemetry` defaults to one built from `settings` (ADR-0005), stopped with
    the app. One passed in (tests pass their own exporter) belongs to the caller, who stops it.
    `upstream_transport` replaces the network under the upstream client: the benchmark captures what the
    upstream would receive with an in-process one (FR-21). Code only, never from the config. The app's
    client closes it at each shutdown: pass one that can be reopened (`httpx.MockTransport`) or one per
    lifespan."""
    profiles: dict[str, Nona] = dict(nona) if isinstance(nona, Mapping) else {"default": nona}
    if "default" not in profiles:
        raise ValueError("the profiles need a `default` one")
    owned = telemetry is None
    telemetry = Telemetry.from_settings(settings) if telemetry is None else telemetry

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            async with httpx.AsyncClient(
                timeout=settings.upstream_timeout_s, transport=upstream_transport
            ) as client:
                app.state.upstream = Upstream(client, settings.upstream_base_url)
                yield
        finally:
            if owned:
                # Synchronous, so no cancellation can skip it. On the loop it waits at most 2 s for the log
                # lines, only with a stalled stderr reader, as the span exporter's own shutdown always did.
                telemetry.shutdown()

    # No slash redirects: a 307 from `/v1/nona/anonymize/` would show a caller who isn't local that the
    # inspection route exists.
    app = FastAPI(
        title="Nona",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )
    app.state.settings = settings
    app.state.profiles = profiles
    app.state.ner = ner
    app.state.telemetry = telemetry
    slots = threading.BoundedSemaphore(settings.max_detections)

    @app.exception_handler(NonaError)
    async def _nona_error(request: Request, exc: NonaError) -> JSONResponse:
        _failed(request, exc.code)
        return JSONResponse(error_body(exc.code, str(exc), exc.type), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        _failed(request, "nona_invalid_request")
        body = error_body("nona_invalid_request", _validation_message(exc), "invalid_request_error")
        return JSONResponse(body, status_code=400)

    @app.exception_handler(MalformedPayloadError)
    async def _malformed(request: Request, exc: MalformedPayloadError) -> JSONResponse:
        _failed(request, "nona_invalid_request")
        return JSONResponse(
            error_body("nona_invalid_request", str(exc), "invalid_request_error"), status_code=400
        )

    @app.exception_handler(UnsupportedContentError)
    async def _unsupported(request: Request, exc: UnsupportedContentError) -> JSONResponse:
        _failed(request, "nona_unsupported_content")
        body = error_body("nona_unsupported_content", str(exc), "invalid_request_error")
        return JSONResponse(body, status_code=422)

    app.add_middleware(_CleanStops)  # added first, so it runs inside `_observed`

    @app.middleware("http")
    async def _observed(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Every request: a request id (on every response, errors included), a root span, the request
        counter and one log line, all from closed sets (ADR-0005). A streamed response ends its request when
        its body does (`_Streamed`); any other once its answer is ready."""
        started = time.perf_counter()
        record = telemetry.begin(uuid.uuid4().hex)
        request.state.record = record
        route, method = route_label(request.url.path), method_label(request.method)
        error_type: str | None = None
        span = telemetry.start_span("nona.request", {"nona.route": route, "http.request.method": method})
        context = span.get_span_context()

        def close(status: int | None, result: Outcome, context: SpanContext) -> None:
            """The request's stage times, counter and log line, however it ended."""
            record.observer.finish()
            telemetry.metrics.request(route, result)
            fields: dict[str, object | None] = {
                "request_id": record.request_id,
                "route": route,
                "method": method,
                "status": status,
                "outcome": result.value,
                "duration_ms": round((time.perf_counter() - started) * 1000),
                "error_code": record.error_code,
                "error_type": error_type,
                "messages": record.messages,
                "entities": record.entities or None,
                "dry_run": record.dry_run,
                "overhead_ms": record.overhead_ms,
            }
            if context.is_valid:
                fields["trace_id"] = format(context.trace_id, "032x")
                fields["span_id"] = format(context.span_id, "016x")
            present = {k: v for k, v in fields.items() if v is not None}
            if error_type is not None:
                telemetry.log.error("internal_error", **present)
            else:
                telemetry.log.info("request", **present)

        def end(status: int | None, result: Outcome, failure: str | None) -> None:
            """Every way out of a request, once: the root span annotated (ERROR if it failed), the counter and
            log line, then the span ended. Telemetry failing on the way still counts, logs and ends."""
            nonlocal error_type
            error_type = failure
            try:
                try:
                    telemetry.annotate(
                        span,
                        {
                            "http.response.status_code": status,
                            "nona.outcome": result.value,
                            "nona.error.code": record.error_code,
                            "nona.messages": record.messages,
                            "nona.entities": sum(record.entities.values()),
                            "nona.dry_run": record.dry_run,
                        },
                    )
                finally:
                    if result in FAILED:
                        span.set_status(Status(StatusCode.ERROR))
                    close(status, result, context)
            finally:
                span.end()

        # Current only around `call_next`: the route's task starts in it, so its spans parent to this one.
        # Not an `Exception` handler: Starlette re-raises after those, and uvicorn would log the traceback
        # with the exception's text, which may quote the request (deep dive G). Nothing is forwarded; only
        # the exception's class name is logged.
        try:
            with trace.use_span(
                span, end_on_exit=False, record_exception=False, set_status_on_exception=False
            ):
                response = await call_next(request)
            streamed = record.stream
        except Exception as exc:
            record.error_code, error_type = "nona_internal_error", failure_name(exc)
            body = error_body("nona_internal_error", "internal error in the proxy", "server_error")
            response, streamed = JSONResponse(body, status_code=500), False
        except BaseException as exc:  # stopped (client gone, Ctrl+C, shutdown), or a group that failed
            if stopped(exc) and record.failure is None:  # no answer went out: a failure code set on the
                ended, record.error_code = Outcome.CANCELLED, None  # way isn't the outcome
            else:
                ended = Outcome.INTERNAL_ERROR
                error_type = record.failure or failure_name(exc)
                record.error_code = "nona_internal_error"
            # The stop is what goes on, even if telemetry fails on the way (#122): its error would replace
            # the stop. (A log stream that's gone is already handled by the logger itself, #126.)
            with suppress(Exception):
                end(None, ended, error_type)
            rest = stop_part(exc)
            if rest is exc:
                raise
            # uvicorn logs what escapes with its traceback, and a failing member's message can quote the
            # request (#121): only the stop goes on, without the group it came from.
            raise rest from None
        response.headers["X-Nona-Request-Id"] = record.request_id
        status = response.status_code
        if not streamed:
            end(status, outcome(status, record.error_code, record.upstream_failed), error_type)
            return response

        def body_done(exc: BaseException | None) -> None:
            """The streamed response's call ended. The headers went out, so the status is the response's."""
            if exc is None and not record.disconnected:
                failure = record.failure if record.error_code == "nona_internal_error" else None
                end(status, outcome(status, record.error_code, record.upstream_failed), failure)
                return
            # The client went away: told by `_CleanStops`, by a stop, or by a `send` that raised (servers that
            # raise when the client is gone raise an `OSError`).
            if exc is None or record.disconnected or stopped(exc) or isinstance(exc, OSError):
                result, failure = Outcome.CANCELLED, None
            else:
                result, failure = Outcome.INTERNAL_ERROR, failure_name(exc)
                record.error_code = "nona_internal_error"
            with suppress(Exception):  # what was raised goes on, whatever telemetry does (#122)
                end(status, result, failure)

        return _Streamed(response, body_done)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        local_only = request.url.path == INSPECT_PATH or request.url.path in DEMO_PATHS
        if exc.status_code == 405 and local_only and not is_local(request):
            exc = StarletteHTTPException(404, "Not Found")  # no answer shows an outsider the route exists
        code: ErrorCode = _HTTP_CODES.get(exc.status_code, "nona_http_error")
        _failed(request, code)
        body = error_body(code, str(exc.detail), "invalid_request_error")
        return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)

    @app.get("/healthz")
    async def healthz() -> dict[str, str | bool]:
        return {"status": "ready", "ner": ner}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await complete(request, settings, profiles, request.app.state.upstream, slots, telemetry)

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        upstream: Upstream = request.app.state.upstream
        record = _record(request)
        with record.observer.stage(ProxyStage.UPSTREAM):
            reply = await upstream.get("/models", request.headers)
        record.upstream_failed = upstream_failed(reply.status_code)
        media_type = reply.headers.get("content-type")
        headers = relayed_headers(reply.headers)
        return Response(reply.content, status_code=reply.status_code, media_type=media_type, headers=headers)

    if settings.inspection_api:

        async def inspect_anonymize(request: Request) -> Response:
            return await anonymize_route(request, settings, profiles, slots)

        # The usual methods reach `anonymize_route`, which answers 404 to a caller that isn't local; any other
        # method gets Starlette's 405, turned into the same 404 for them in `_http_error`.
        app.add_api_route(
            INSPECT_PATH,
            inspect_anonymize,
            methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        )
        add_demo_routes(app)  # the FR-18 page, under the same rules (nona.proxy.demo)

    if settings.metrics:

        @app.get("/metrics")
        async def metrics() -> Response:
            """Prometheus text format; local pull, no outbound connection (ADR-0005)."""
            return Response(generate_latest(telemetry.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
