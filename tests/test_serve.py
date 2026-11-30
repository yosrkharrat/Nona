"""`nona serve` startup (02 §4, #114): uvicorn options, startup log, stdlib logging without request text."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nona.config import Loaded, build, load_config
from nona.serve import SafeFormatter, run, safe_logging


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
