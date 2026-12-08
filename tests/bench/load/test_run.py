"""The load driver (#164, spec §4.2, §4.4, §4.7): fresh proxy per run, mock count check, overhead, cleanup."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from nona.bench.load import LoadError, run
from nona.bench.load.k6 import Measured
from nona.bench.load.run import RunResult, measure, with_overhead


def _measured(ok: int = 20, p50: float | None = 2.0, p95: float | None = 5.0) -> Measured:
    return Measured(
        requests=20,
        ok=ok,
        errors={"503": 0, "504": 20 - ok, "other": 0, "transport": 0},
        duration_s=1.0,
        rps=float(ok),
        p50_ms=p50,
        p95_ms=p95,
        server_p50_ms=None,
        server_p95_ms=None,
    )


def test_overhead_subtracts_direct() -> None:
    rows = with_overhead(
        [
            RunResult("direct", 8, _measured(p50=2.0, p95=5.0), None, None),
            RunResult("nona", 8, _measured(p50=4.5, p95=9.0), None, None),
        ]
    )
    assert (rows[0].overhead_p50_ms, rows[0].overhead_p95_ms) == (None, None)
    assert (rows[1].overhead_p50_ms, rows[1].overhead_p95_ms) == (2.5, 4.0)


def test_overhead_is_none_without_successes() -> None:
    rows = with_overhead(
        [
            RunResult("direct", 32, _measured(), None, None),
            RunResult("nona-ner", 32, _measured(ok=0, p50=None, p95=None), None, None),
            RunResult("nona", 8, _measured(), None, None),  # no direct run at 8 clients
        ]
    )
    assert rows[1].overhead_p50_ms is None
    assert rows[1].overhead_p95_ms is None
    assert rows[2].overhead_p50_ms is None


class _Proc:
    def __init__(self, name: str) -> None:
        self.name = name


class _Fakes:
    """Stands in for the child servers, k6 and the mock's counter."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, k6_error: BaseException | None = None) -> None:
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.received = 0
        self.extra_received = 0
        self.requests = 20
        self.k6_error = k6_error
        monkeypatch.setattr(run, "start_mock", self.start_mock)
        monkeypatch.setattr(run, "start_proxy", self.start_proxy)
        monkeypatch.setattr(run, "stop_process", self.stop)
        monkeypatch.setattr(run, "run_k6", self.run_k6)
        monkeypatch.setattr(run, "mock_received", lambda base: self.received)
        monkeypatch.setattr(run, "warm_up", lambda base, messages: None)

    def start_mock(self, workdir: Path) -> tuple[Any, str]:
        self.started.append("mock")
        return _Proc("mock"), "http://127.0.0.1:1"

    def start_proxy(self, workdir: Path, upstream: str, ner: str) -> tuple[Any, str]:
        self.started.append(f"proxy-{ner}")
        return _Proc(f"proxy-{ner}"), "http://127.0.0.1:2"

    def stop(self, proc: Any) -> None:
        self.stopped.append(proc.name)

    def run_k6(
        self, binary: Path, data: Path, target: str, clients: int, summary: Path, log: Path
    ) -> Measured:
        if self.k6_error is not None:
            raise self.k6_error
        measured = dataclasses.replace(_measured(), requests=self.requests)
        self.received += measured.ok + self.extra_received
        return measured


@pytest.fixture
def chats() -> list[list[str]]:
    return [[f"c{c} m{k}" for k in range(10)] for c in range(2)]  # 20 requests, as `_measured` counts


@pytest.mark.parametrize("error", [LoadError("k6 failed"), KeyboardInterrupt()])
def test_measure_stops_servers_when_k6_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chats: list[list[str]], error: BaseException
) -> None:
    fakes = _Fakes(monkeypatch, k6_error=error)
    with pytest.raises(type(error)):
        measure(chats, ["w"], ["nona"], [1], Path("k6"), tmp_path, log=lambda s: None)
    assert sorted(fakes.stopped) == sorted(fakes.started) == ["mock", "proxy-disabled"]


def test_measure_checks_mock_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chats: list[list[str]]
) -> None:
    fakes = _Fakes(monkeypatch)
    fakes.extra_received = 3
    with pytest.raises(LoadError, match=r"23.*20|20.*23"):
        measure(chats, ["w"], ["direct"], [1], Path("k6"), tmp_path, log=lambda s: None)
    assert fakes.stopped == ["mock"]


def test_measure_fresh_proxy_per_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chats: list[list[str]]
) -> None:
    fakes = _Fakes(monkeypatch)
    rows = measure(
        chats, ["w"], ["direct", "nona", "nona-ner"], [1, 2], Path("k6"), tmp_path, log=lambda s: None
    )
    assert fakes.started == ["mock", "proxy-disabled", "proxy-disabled", "proxy-required", "proxy-required"]
    assert sorted(fakes.stopped) == sorted(fakes.started)
    assert [(r.target, r.clients) for r in rows] == [
        ("direct", 1), ("direct", 2), ("nona", 1), ("nona", 2), ("nona-ner", 1), ("nona-ner", 2)
    ]  # fmt: skip
    assert rows[2].overhead_p50_ms == 0.0


def test_measure_rejects_a_run_that_ended_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chats: list[list[str]]
) -> None:
    """k6 exits 0 when a VU's iteration dies on an exception or the run hits maxDuration: fewer requests than
    the chats hold must not pass as a complete run."""
    fakes = _Fakes(monkeypatch)
    fakes.requests = 15
    with pytest.raises(LoadError, match=r"15.*20"):
        measure(chats, ["w"], ["direct"], [1], Path("k6"), tmp_path, log=lambda s: None)
    assert fakes.stopped == ["mock"]
