"""The FastAPI app (02 §1). `create_app` takes a ready `Nona`, so this module never loads the NER model.
`ProxySettings` lives in `nona.proxy.settings` and is re-exported here."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from nona.core.pipeline import Nona
from nona.core.walker import MalformedPayloadError, UnsupportedContentError
from nona.proxy.chat import complete
from nona.proxy.errors import NonaError, error_body
from nona.proxy.settings import ProxySettings

__all__ = ["ProxySettings", "create_app"]
from nona.proxy.upstream import Upstream, relayed_headers

_HTTP_CODES = {404: "nona_not_found", 405: "nona_method_not_allowed"}


def _validation_message(exc: RequestValidationError) -> str:
    """Which fields are wrong, by path only. Pydantic's errors also carry the offending input, which is user
    text, so it is never copied (deep dive G)."""
    paths: list[str] = []
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", ()) if part != "body"]
        paths.append(".".join(location) or "body")
    return "invalid request: " + ", ".join(dict.fromkeys(paths))


def create_app(settings: ProxySettings, nona: Nona, *, ner: bool) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(timeout=settings.upstream_timeout_s) as client:
            app.state.upstream = Upstream(client, settings.upstream_base_url)
            yield

    app = FastAPI(title="Nona", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.nona = nona
    app.state.ner = ner
    slots = threading.BoundedSemaphore(settings.max_detections)

    @app.exception_handler(NonaError)
    async def _nona_error(_request: Request, exc: NonaError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, str(exc), exc.type), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        body = error_body("nona_invalid_request", _validation_message(exc), "invalid_request_error")
        return JSONResponse(body, status_code=400)

    @app.exception_handler(MalformedPayloadError)
    async def _malformed(_request: Request, exc: MalformedPayloadError) -> JSONResponse:
        return JSONResponse(
            error_body("nona_invalid_request", str(exc), "invalid_request_error"), status_code=400
        )

    @app.exception_handler(UnsupportedContentError)
    async def _unsupported(_request: Request, exc: UnsupportedContentError) -> JSONResponse:
        body = error_body("nona_unsupported_content", str(exc), "invalid_request_error")
        return JSONResponse(body, status_code=422)

    @app.middleware("http")
    async def _unexpected(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        # Not an `Exception` handler: Starlette re-raises after those, and uvicorn would log the traceback
        # with the exception's text, which may quote the request (deep dive G). Nothing is forwarded.
        try:
            return await call_next(request)
        except Exception:
            body = error_body("nona_internal_error", "internal error in the proxy", "server_error")
            return JSONResponse(body, status_code=500)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "nona_http_error")
        body = error_body(code, str(exc.detail), "invalid_request_error")
        return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)

    @app.get("/healthz")
    async def healthz() -> dict[str, str | bool]:
        return {"status": "ready", "ner": ner}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await complete(request, settings, nona, request.app.state.upstream, slots)

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        upstream: Upstream = request.app.state.upstream
        reply = await upstream.get("/models", request.headers)
        media_type = reply.headers.get("content-type")
        headers = relayed_headers(reply.headers)
        return Response(reply.content, status_code=reply.status_code, media_type=media_type, headers=headers)

    return app
