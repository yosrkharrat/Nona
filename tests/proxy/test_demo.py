"""`GET /demo` (FR-18, S8 spec §5.8): the split-screen page, under the inspection API's rules."""

from __future__ import annotations

import re
from importlib import resources

import pytest
from fastapi.testclient import TestClient

from nona.core.pipeline import Nona
from nona.proxy.app import ProxySettings, create_app
from nona.proxy.demo import DEMO_HEADERS, DEMO_PATHS
from nona.proxy.telemetry import ROUTES, route_label

LOCAL = ("127.0.0.1", 50000)
BASE = "http://127.0.0.1:8787"  # TestClient's default Host, `testserver`, isn't a local name (#180)
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def _client(*, client: tuple[str, int] = LOCAL, settings: ProxySettings | None = None) -> TestClient:
    app = create_app(settings or ProxySettings(), Nona(), ner=False)
    return TestClient(app, base_url=BASE, client=client)


def _asset(name: str) -> str:
    return (resources.files("nona.proxy") / "demo_static" / name).read_text(encoding="utf-8")


def test_paths_and_headers() -> None:
    assert DEMO_PATHS == {
        "/demo": ("index.html", "text/html; charset=utf-8"),
        "/demo/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
        "/demo/demo.css": ("demo.css", "text/css; charset=utf-8"),
    }
    assert DEMO_HEADERS == {
        "Content-Security-Policy": CSP,
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store",
    }


@pytest.mark.parametrize("path", ["/demo", "/demo/demo.js", "/demo/demo.css"])
def test_local_get_serves_the_file_with_the_headers(path: str) -> None:
    with _client() as client:
        response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"] == DEMO_PATHS[path][1]
    for name, value in DEMO_HEADERS.items():
        assert response.headers[name] == value
    assert "access-control-allow-origin" not in response.headers
    assert response.text == _asset(DEMO_PATHS[path][0])


@pytest.mark.parametrize("peer", [("10.0.0.5", 1), ("192.168.1.2", 1), ("127.0.0.2", 1), ("testclient", 1)])
@pytest.mark.parametrize("path", ["/demo", "/demo/demo.js"])
def test_not_local_is_the_inspection_404(peer: tuple[str, int], path: str) -> None:
    with _client(client=peer) as client:
        response = client.get(path)
        inspect = client.post("/v1/nona/anonymize", json={"text": "x"})
    assert response.status_code == 404
    assert response.json() == inspect.json()


@pytest.mark.parametrize("header", ["X-Forwarded-For", "Forwarded", "X-Real-IP"])
def test_forwarded_is_404(header: str) -> None:
    with _client() as client:
        assert client.get("/demo", headers={header: "127.0.0.1"}).status_code == 404


@pytest.mark.parametrize("path", ["/demo", "/demo/demo.js", "/demo/demo.css"])
def test_foreign_host_is_404(path: str) -> None:
    """DNS rebinding (#180): the loopback peer with another site's name in `Host`."""
    with _client() as client:
        assert client.get(path, headers={"Host": "attacker.example:8787"}).status_code == 404
        assert client.post(path, headers={"Host": "attacker.example:8787"}).status_code == 404
        assert client.get(path, headers={"Host": "localhost:8787"}).status_code == 200


def test_off_with_the_inspection_api() -> None:
    with _client(settings=ProxySettings(inspection_api=False)) as client:
        response = client.get("/demo")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "nona_not_found"


def test_other_methods() -> None:
    with _client(client=("10.0.0.5", 1)) as client:
        assert client.post("/demo").status_code == 404
    with _client() as client:
        response = client.post("/demo")
    assert response.status_code == 405
    assert response.headers["allow"] == "GET, HEAD"


def test_routes_are_labelled() -> None:
    for path in DEMO_PATHS:
        assert path in ROUTES
        assert route_label(path) == path


def test_page_loads_nothing_from_elsewhere_and_runs_no_inline_code() -> None:
    html = _asset("index.html")
    assert "http://" not in html
    assert "https://" not in html
    assert re.search(r"<script[^>]*>\s*[^<\s]", html, re.IGNORECASE) is None  # every <script>: src only
    assert re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE) is None  # no inline event handlers
    assert '<script src="/demo/demo.js" defer></script>' in html
    assert '<link rel="stylesheet" href="/demo/demo.css">' in html
    assert re.search(r'<textarea[^>]*dir="auto"', html, re.IGNORECASE)


def test_script_inserts_text_only_and_never_uses_offsets() -> None:
    """Text nodes only (no HTML from the response), and highlights found from the returned text, never from
    `start`/`end` (Python counts code points, JS counts UTF-16 units: emoji would misalign them)."""
    js = _asset("demo.js")
    for forbidden in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
    ):
        assert forbidden not in js, forbidden
    assert ".start" not in js
    assert ".end" not in js
    assert "http://" not in js
    assert "https://" not in js
    assert "/v1/nona/anonymize" in js


def test_examples_are_synthetic() -> None:
    """Example names come from the benchmark generator's synthetic pools; emails use example domains."""
    js = _asset("demo.js")
    for match in re.finditer(r"[\w.+-]+@((?:[\w-]+\.)+[a-z]+)", js):
        assert match.group(1).startswith("example."), match.group(0)


def test_missing_files_never_stop_the_proxy_with_the_page_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The files are read only when the page is registered, so a packaging slip can't break `nona serve` with
    `inspection_api: false`."""
    from nona.proxy import demo

    def missing() -> dict[str, bytes]:
        raise FileNotFoundError("demo_static")

    monkeypatch.setattr(demo, "load_files", missing)
    with _client(settings=ProxySettings(inspection_api=False)) as client:
        assert client.get("/healthz").status_code == 200
    with pytest.raises(FileNotFoundError):
        create_app(ProxySettings(), Nona(), ner=False)
