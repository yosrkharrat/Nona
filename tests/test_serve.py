"""`nona serve` startup (02 §4, #114): uvicorn options, startup log, stdlib logging without request text."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nona.config import Loaded, build, load_config
from nona.serve import WARMUP_TEXT, SafeFormatter, run, safe_logging


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """`safe_logging` configures the process; put the root and library loggers back afterwards."""
    names = ["", "uvicorn", "uvicorn.error", "httpx", "httpcore"]
    saved = {n: (logging.getLogger(n).handlers[:], logging.getLogger(n).level, logging.getLogger(n).propagate)
             for n in names}  # fmt: skip
    yield
    for n, (handlers, level, propagate) in saved.items():
        logger = logging.getLogger(n)
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


class FakeUvicorn:
    def __init__(self) -> None:
        self.app: FastAPI | None = None
        self.options: dict[str, Any] = {}

    def __call__(self, app: FastAPI, **options: Any) -> None:
        self.app = app
        self.options = options


def _loaded(tmp_path: Path, text: str = "detection:\n  ner: disabled\n") -> Loaded:
    path = tmp_path / "nona.yaml"
    path.write_text(text, encoding="utf-8")
    return build(load_config(path), path)


def _lines(err: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in err.splitlines() if line.startswith("{")]


def test_serve_passes_safe_uvicorn_options(tmp_path: Path) -> None:
    fake = FakeUvicorn()
    run(_loaded(tmp_path), host="127.0.0.1", port=8787, uvicorn_run=fake)
    assert fake.options == {
        "host": "127.0.0.1",
        "port": 8787,
        "access_log": False,
        "log_config": None,
        "server_header": False,
    }
    assert fake.app is not None
    with TestClient(fake.app) as client:
        assert client.get("/healthz").json() == {"status": "ready", "ner": False}


def test_images_passed_through_unscanned_is_a_startup_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(_loaded(tmp_path), host="127.0.0.1", port=8787, uvicorn_run=FakeUvicorn())
    assert not any(line["event"] == "images_unscanned" for line in _lines(capsys.readouterr().err))
    loaded = _loaded(tmp_path, "detection:\n  ner: disabled\non_image: passthrough\n")
    run(loaded, host="127.0.0.1", port=8787, uvicorn_run=FakeUvicorn())
    lines = _lines(capsys.readouterr().err)
    assert any(line["event"] == "images_unscanned" and line["level"] == "warning" for line in lines)


@pytest.mark.parametrize("on_image", ["reject", "passthrough"])
def test_on_image_from_the_config_reaches_the_proxy(tmp_path: Path, on_image: str) -> None:
    """#186 end to end: `nona.yaml` → the served app. The image part goes on as written (URL included),
    text parts are still masked; under `reject`, a 422 and nothing sent."""
    upstream = "https://up.test/v1"
    text = f"upstream:\n  base_url: {upstream}\ndetection:\n  ner: disabled\non_image: {on_image}\n"
    fake = FakeUvicorn()
    run(_loaded(tmp_path, text), host="127.0.0.1", port=8787, uvicorn_run=fake)
    assert fake.app is not None
    image = {"type": "image_url", "image_url": {"url": "https://files.example/scan.png"}}
    content = [{"type": "text", "text": "Appelle le +216 22 123 456"}, image]
    body = {"model": "m", "messages": [{"role": "user", "content": content}]}
    answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
    with respx.mock(base_url=upstream, assert_all_called=False) as router, TestClient(fake.app) as client:
        route = router.post("/chat/completions").respond(200, json=answer)
        response = client.post("/v1/chat/completions", json=body)
    if on_image == "reject":
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "nona_unsupported_content"
        assert not route.called
    else:
        assert response.status_code == 200
        sent = json.loads(route.calls.last.request.content)["messages"][0]["content"]
        assert sent[1] == image
        assert "22 123 456" not in sent[0]["text"]


def test_startup_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(_loaded(tmp_path), host="127.0.0.1", port=8787, uvicorn_run=FakeUvicorn())
    lines = _lines(capsys.readouterr().err)
    startup = next(line for line in lines if line["event"] == "startup")
    assert startup["config"] == str((tmp_path / "nona.yaml").resolve())
    assert startup["ner"] is False
    assert startup["profiles"] == 1
    assert any(line["event"] == "ner_disabled" and line["level"] == "warning" for line in lines)
    assert not any(line["event"] == "exposed_host" for line in lines)
    assert "dropped_fields" not in json.dumps(lines)


def test_defaults_logged_without_file(capsys: pytest.CaptureFixture[str]) -> None:
    loaded = build(load_config(None).model_copy(update={"detection": load_config(None).detection.model_copy(
        update={"ner": "disabled"})}))  # fmt: skip
    run(loaded, host="127.0.0.1", port=8787, uvicorn_run=FakeUvicorn())
    startup = next(line for line in _lines(capsys.readouterr().err) if line["event"] == "startup")
    assert startup["config"] == "defaults"


def test_default_profile_detects_once_before_the_port_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #187: the first detection after the model loads is slow (over the 2 s deadline in the image), so a
    # client's first request failed closed. Serving starts only after one detection. One is enough: the
    # profiles share the recognizers (the model) and the detection cache, so a second would be a cache hit.
    loaded = _loaded(tmp_path, "detection:\n  ner: disabled\npolicies:\n  strict:\n    PERSON: redact\n")
    events: list[str] = []
    for name, profile in loaded.profiles.items():
        original = profile.anonymize
        monkeypatch.setattr(
            profile,
            "anonymize",
            lambda text, name=name, original=original: events.append(name) or original(text),
        )

    def uvicorn_run(app: FastAPI, **options: Any) -> None:
        events.append("serving")

    run(loaded, host="127.0.0.1", port=8787, uvicorn_run=uvicorn_run)
    assert events == ["default", "serving"]
    cache = loaded.profiles["strict"].cache  # shared: the other profile's first detection is already done
    hits = cache.hits
    loaded.profiles["strict"].anonymize(WARMUP_TEXT)
    assert cache.hits == hits + 1


def test_warm_up_logged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(_loaded(tmp_path), host="127.0.0.1", port=8787, uvicorn_run=FakeUvicorn())
    lines = _lines(capsys.readouterr().err)
    warmup = next(line for line in lines if line["event"] == "warmup")
    assert isinstance(warmup["duration_ms"], int)
    assert "dropped_fields" not in warmup


def test_failed_warm_up_stops_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A detector that fails here would fail every request closed: better not to open the port at all.
    loaded = _loaded(tmp_path)

    def broken(text: str) -> None:
        raise RuntimeError("detector broken")

    monkeypatch.setattr(loaded.profiles["default"], "anonymize", broken)
    fake = FakeUvicorn()
    with pytest.raises(RuntimeError):
        run(loaded, host="127.0.0.1", port=8787, uvicorn_run=fake)
    assert fake.app is None


@pytest.mark.parametrize(
    ("host", "exposed"),
    [("0.0.0.0", True), ("::1", False), ("localhost", False), ("127.0.0.2", False)],  # noqa: S104
)
def test_exposed_host_warned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], host: str, exposed: bool
) -> None:
    run(_loaded(tmp_path), host=host, port=8787, uvicorn_run=FakeUvicorn())
    lines = _lines(capsys.readouterr().err)
    assert any(line["event"] == "exposed_host" for line in lines) is exposed


def test_safe_formatter_drops_exception_text() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(SafeFormatter())
    logger = logging.getLogger("uvicorn.error")
    logger.addHandler(handler)
    try:
        try:
            raise RuntimeError("Ahmed Ben Salem")
        except RuntimeError:
            logger.exception("Exception in ASGI application")
    finally:
        logger.removeHandler(handler)
    out = stream.getvalue()
    assert "Exception in ASGI application" in out
    assert "RuntimeError" in out
    assert "Ahmed" not in out


def test_safe_formatter_withholds_other_libraries_messages() -> None:
    record = logging.LogRecord("asyncio", logging.ERROR, __file__, 1, "Task failed: %r", ("Ahmed",), None)
    out = SafeFormatter().format(record)
    assert "Ahmed" not in out
    assert "asyncio" in out


def test_safe_logging_routes_uvicorn_and_root() -> None:
    safe_logging("info")
    for name in ("", "uvicorn"):
        handlers = logging.getLogger(name).handlers
        assert handlers
        assert all(isinstance(h.formatter, SafeFormatter) for h in handlers)
    assert logging.getLogger("uvicorn").propagate is False
    assert logging.getLogger("httpx").level == logging.WARNING
