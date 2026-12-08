"""Child servers for the load test (spec §4.7): `nona serve` and the mock upstream on 127.0.0.1, started as
child processes, ready once their health URL answers, and always stopped, Ctrl-C included. The end-to-end
test (tests/e2e) starts `nona serve` the same way."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import httpx

from nona.bench.load import LoadError

LOG_TAIL_LINES = 20


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tail(log: Path, n: int = LOG_TAIL_LINES) -> str:
    return "\n".join(log.read_text(errors="replace").splitlines()[-n:])


def start_process(
    argv: Sequence[str], log: Path, health_url: str, startup_s: float
) -> subprocess.Popen[bytes]:
    """`argv` as a child process, stdout and stderr merged into `log`; returns once `health_url` answers 200.

    `LoadError` with the exit code and the log's tail if the process exits first, or if it isn't ready after
    `startup_s`. On any way out but success (Ctrl-C included) the child is stopped."""
    with log.open("wb") as sink:
        proc = subprocess.Popen(list(argv), stdout=sink, stderr=subprocess.STDOUT)  # noqa: S603 - our own argv
    try:
        deadline = time.monotonic() + startup_s
        while time.monotonic() < deadline:
            code = proc.poll()
            if code is not None:
                raise LoadError(f"{Path(argv[0]).name} exited with code {code}:\n{_tail(log)}")
            try:
                if httpx.get(health_url, timeout=1, trust_env=False).status_code == 200:
                    return proc
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        raise LoadError(f"not ready after {startup_s:g} s:\n{_tail(log)}")
    except BaseException:
        stop_process(proc)
        raise


def stop_process(proc: subprocess.Popen[bytes]) -> None:
    """Terminate, kill after 10 s."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def write_proxy_config(path: Path, upstream: str, ner: Literal["required", "disabled"]) -> Path:
    """A `nona.yaml` with the defaults but the upstream and `detection.ner` (spec §4.2: defaults only)."""
    path.write_text(
        # json.dumps: a JSON string is a valid YAML double-quoted scalar, so no URL character is misread.
        f"detection:\n  ner: {ner}\nlogging:\n  level: warning\n"
        f"upstream:\n  base_url: {json.dumps(upstream)}\n"
    )
    return path


def start_proxy(
    workdir: Path, upstream: str, ner: Literal["required", "disabled"], startup_s: float = 120
) -> tuple[subprocess.Popen[bytes], str]:
    """A fresh `nona serve` in front of `upstream` (ending in `/v1`); returns it and its base URL."""
    config = write_proxy_config(workdir / f"nona-{ner}.yaml", upstream, ner)
    port = free_port()
    argv = [sys.executable, "-m", "nona.cli", "serve", "--config", str(config), "--port", str(port)]
    base = f"http://127.0.0.1:{port}"
    return start_process(argv, workdir / f"nona-{ner}.log", f"{base}/healthz", startup_s), base


def start_mock(workdir: Path, startup_s: float = 30) -> tuple[subprocess.Popen[bytes], str]:
    """The mock upstream; returns it and its base URL (without `/v1`)."""
    port = free_port()
    argv = [sys.executable, "-m", "nona.bench.load.mock", "--port", str(port)]
    base = f"http://127.0.0.1:{port}"
    return start_process(argv, workdir / "mock.log", f"{base}/healthz", startup_s), base
