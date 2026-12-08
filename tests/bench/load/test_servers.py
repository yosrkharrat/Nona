"""Child servers for the load test (#164, spec §4.7): started, checked, always stopped."""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from nona.bench.load import LoadError, servers
from nona.bench.load.servers import free_port, start_mock, start_process, stop_process, write_proxy_config
from nona.config import load_config


def test_start_process_reports_early_exit(tmp_path: Path) -> None:
    argv = [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"]
    with pytest.raises(LoadError, match=r"code 3") as caught:
        start_process(argv, tmp_path / "x.log", f"http://127.0.0.1:{free_port()}/healthz", startup_s=10)
    assert "boom" in str(caught.value)


def test_start_process_stops_child_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[Any] = []
    real_popen: Any = subprocess.Popen

    def popen(*args: Any, **kwargs: Any) -> Any:
        proc = real_popen(*args, **kwargs)
        started.append(proc)
        return proc

    def interrupted(*args: object, **kwargs: object) -> httpx.Response:
        raise KeyboardInterrupt

    monkeypatch.setattr(servers.subprocess, "Popen", popen)
    monkeypatch.setattr(servers.httpx, "get", interrupted)
    argv = [sys.executable, "-c", "import time; time.sleep(60)"]
    with pytest.raises(KeyboardInterrupt):
        start_process(argv, tmp_path / "x.log", "http://127.0.0.1:9/healthz", startup_s=10)
    assert len(started) == 1
    assert started[0].returncode is not None


def test_mock_process_starts_and_stops(tmp_path: Path) -> None:
    proc, base = start_mock(tmp_path)
    try:
        assert httpx.get(f"{base}/stats", trust_env=False).json() == {"received": 0}
    finally:
        stop_process(proc)
    assert proc.returncode is not None
    port = int(base.rsplit(":", 1)[1])
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))


def test_proxy_config_round_trips(tmp_path: Path) -> None:
    path = write_proxy_config(tmp_path / "nona.yaml", "http://127.0.0.1:9/v1", "disabled")
    config = load_config(path)
    assert config.upstream.base_url == "http://127.0.0.1:9/v1"
    assert config.detection.ner == "disabled"
    assert config.detection.detector_timeout_ms == 2000
