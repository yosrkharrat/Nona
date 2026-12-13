"""`GET /demo` (FR-18, S8 spec §5.8): the split-screen page. What you type on the left; on the right, what the
LLM would receive, with the placeholders highlighted.

The page calls `POST /v1/nona/anonymize`, which returns original values, so it lives under the same rules: it
exists only with `server.inspection_api` on, answers only a local caller (`is_local`: loopback peer, no
forwarding header, a local name in `Host`), and is an ordinary 404 to anyone else, whatever the method. Three
static files ship in the wheel (`demo_static/`), read once when the page is registered. Nothing is loaded from
another origin, nothing runs inline, and the script inserts the response as text, never as HTML: the headers
below make the browser hold it to that.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import resources

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from nona.proxy.errors import NonaError, error_body
from nona.proxy.inspect import is_local

DEMO_PATHS: Mapping[str, tuple[str, str]] = {
    "/demo": ("index.html", "text/html; charset=utf-8"),
    "/demo/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
    "/demo/demo.css": ("demo.css", "text/css; charset=utf-8"),
}
DEMO_HEADERS: Mapping[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]


def load_files() -> dict[str, bytes]:
    """The page's files from the package, read when the page is registered: a missing file stops
    `nona serve` only when the page is on."""
    folder = resources.files("nona.proxy") / "demo_static"
    return {name: (folder / name).read_bytes() for name, _ in DEMO_PATHS.values()}


def add_demo_routes(app: FastAPI) -> None:
    """Register the page's three paths. Call only when the inspection API is on."""
    files = load_files()

    async def serve(request: Request) -> Response:
        if not is_local(request):
            raise NonaError(404, "nona_not_found", "Not Found", "invalid_request_error")
        if request.method not in ("GET", "HEAD"):
            request.state.record.error_code = "nona_method_not_allowed"
            body = error_body("nona_method_not_allowed", "Method Not Allowed", "invalid_request_error")
            return JSONResponse(body, status_code=405, headers={"Allow": "GET, HEAD"})
        name, media_type = DEMO_PATHS[request.url.path]
        return Response(files[name], media_type=media_type, headers=dict(DEMO_HEADERS))

    for path in DEMO_PATHS:
        app.add_api_route(path, serve, methods=_METHODS, include_in_schema=False)
