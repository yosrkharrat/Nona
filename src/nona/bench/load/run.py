"""The load driver (spec §4.2, §4.4, §4.7): one run per target and client count, one at a time.

The mock stays up for the whole measurement; each `nona` and `nona-ner` run gets a fresh `nona serve`, so it
starts with an empty detection cache. Every server is stopped on every way out, Ctrl-C included. After each
run the mock's count must match k6's successful requests, or the numbers aren't trusted.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from nona.bench.load import LoadError
from nona.bench.load.chats import deal
from nona.bench.load.k6 import Measured, run_k6
from nona.bench.load.servers import start_mock, start_proxy, stop_process

TARGETS = ("direct", "nona", "nona-ner")
CLIENTS = (1, 8, 32)
WARMUP_REQUESTS = 3


@dataclass(frozen=True)
class RunResult:
    target: str
    clients: int
    measured: Measured
    overhead_p50_ms: float | None
    overhead_p95_ms: float | None


def mock_received(base: str) -> int:
    return int(httpx.get(f"{base}/stats", timeout=10, trust_env=False).json()["received"])


def warm_up(base: str, messages: Sequence[str]) -> None:
    """The first `WARMUP_REQUESTS` requests of the warm-up chat, history kept like the k6 script; not
    measured. `LoadError` if one fails: the target isn't working."""
    history: list[dict[str, Any]] = []
    with httpx.Client(base_url=base, timeout=120, trust_env=False) as client:
        for text in messages[:WARMUP_REQUESTS]:
            history.append({"role": "user", "content": text})
            response = client.post("/v1/chat/completions", json={"model": "load", "messages": history})
            if response.status_code != 200:
                raise LoadError(f"warm-up request answered {response.status_code}")
            history.append(
                {"role": "assistant", "content": response.json()["choices"][0]["message"]["content"]}
            )


def _difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def with_overhead(results: Sequence[RunResult]) -> list[RunResult]:
    """Overhead = the run's percentile minus the `direct` run's at the same client count (spec §4.4)."""
    direct = {r.clients: r.measured for r in results if r.target == "direct"}
    out: list[RunResult] = []
    for r in results:
        base = direct.get(r.clients)
        if r.target == "direct" or base is None:
            out.append(dataclasses.replace(r, overhead_p50_ms=None, overhead_p95_ms=None))
            continue
        out.append(
            dataclasses.replace(
                r,
                overhead_p50_ms=_difference(r.measured.p50_ms, base.p50_ms),
                overhead_p95_ms=_difference(r.measured.p95_ms, base.p95_ms),
            )
        )
    return out


def measure(
    chats: Sequence[Sequence[str]],
    warmup: Sequence[str],
    targets: Sequence[str],
    clients: Sequence[int],
    k6: Path,
    workdir: Path,
    log: Callable[[str], None] = print,
) -> list[RunResult]:
    data = {}
    for n in clients:
        data[n] = workdir / f"chats-{n}.json"
        data[n].write_text(json.dumps(deal(chats, n), ensure_ascii=False))
    expected = sum(len(chat) for chat in chats)
    results: list[RunResult] = []
    mock, mock_base = start_mock(workdir)
    try:
        for target in targets:
            for n in clients:
                proxy = None
                try:
                    if target == "direct":
                        base = mock_base
                    else:
                        ner = "required" if target == "nona-ner" else "disabled"
                        proxy, base = start_proxy(workdir, f"{mock_base}/v1", ner)
                    warm_up(base, warmup)
                    log(f"run {target} x {n} clients: {expected} requests…")
                    before = mock_received(mock_base)
                    measured = run_k6(
                        k6,
                        data[n],
                        base,
                        n,
                        workdir / f"summary-{target}-{n}.json",
                        workdir / f"k6-{target}-{n}.log",
                    )
                    received = mock_received(mock_base) - before
                    if measured.requests != expected:  # k6 exits 0 when a VU dies or maxDuration hits
                        raise LoadError(f"{target} x {n}: k6 sent {measured.requests} of {expected} requests")
                    if received != measured.ok:
                        raise LoadError(
                            f"{target} x {n}: the mock answered {received} requests, "
                            f"k6 counted {measured.ok} ok"
                        )
                    errors = sum(measured.errors.values())
                    log(
                        f"run {target} x {n} clients: {measured.ok} ok, {errors} errors, "
                        f"{measured.rps:.1f} rps"
                    )
                    results.append(RunResult(target, n, measured, None, None))
                finally:
                    if proxy is not None:
                        stop_process(proxy)
    finally:
        stop_process(mock)
    return with_overhead(results)
