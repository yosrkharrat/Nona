"""The load results (spec §4.5): one JSON file with what ran and every run, and a table on stdout."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from nona.bench.load.chats import USER_TURNS_PER_CHAT, Chats
from nona.bench.load.k6 import PIN_FILE, SCRIPT
from nona.bench.load.run import RunResult
from nona.bench.runner import checkout_commit
from nona.models import PINNED


def _run(*argv: str) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=5, check=True).stdout.strip()  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu() -> str:
    if sys.platform == "darwin":
        return _run("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _ram_gb() -> float | None:
    if sys.platform == "darwin":
        raw = _run("sysctl", "-n", "hw.memsize")
        return round(int(raw) / 2**30, 1) if raw.isdigit() else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 1)
    except (OSError, ValueError):
        pass
    return None


def provenance(
    k6_version: str, k6_pinned: bool, chats: Chats, seed: int, targets: Sequence[str]
) -> dict[str, Any]:
    lengths = [len(text) for chat in chats.chats for text in chat]
    meta: dict[str, Any] = {
        "commit": checkout_commit(),
        "k6": k6_version,
        "k6_source": "pinned" if k6_pinned else "--k6",
        # `commit` is `+dirty` only for src/ and bench/: the k6 script and its pin are recorded by digest.
        "k6_script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "k6_pin_sha256": hashlib.sha256(PIN_FILE.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": _cpu(),
        "cores": os.cpu_count() or 1,
        "ram_gb": _ram_gb(),
        "seed": seed,
        "chats": len(chats.chats),
        "user_messages_per_chat": USER_TURNS_PER_CHAT,
        "median_chars_per_message": statistics.median(lengths) if lengths else 0,
        "templates_used": list(chats.used),
        "templates_left_out": list(chats.left_out),
        "templates_dropped": list(chats.dropped),
        "redrawn": chats.redrawn,
        "note": "k6, the mock and the proxy ran on the same machine",
    }
    if "nona-ner" in targets:
        meta["ner_model"] = f"{PINNED.gliner.repo}@{PINNED.gliner.revision}"
        meta["ner_encoder"] = f"{PINNED.encoder.repo}@{PINNED.encoder.revision}"
    return meta


def _ms(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def _row(r: RunResult) -> dict[str, Any]:
    m = r.measured
    return {
        "target": r.target,
        "clients": r.clients,
        "requests": m.requests,
        "ok": m.ok,
        "errors": dict(m.errors),
        "duration_s": round(m.duration_s, 1),
        "rps": round(m.rps, 1),
        "p50_ms": _ms(m.p50_ms),
        "p95_ms": _ms(m.p95_ms),
        "overhead_p50_ms": _ms(r.overhead_p50_ms),
        "overhead_p95_ms": _ms(r.overhead_p95_ms),
        "server_overhead_p50_ms": _ms(m.server_p50_ms),
        "server_overhead_p95_ms": _ms(m.server_p95_ms),
    }


def write(results: Sequence[RunResult], meta: Mapping[str, Any], out: Path, day: date) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    name = f"load-smoke-{day.isoformat()}.json" if meta.get("smoke") else f"load-{day.isoformat()}.json"
    path = out / name
    payload = {"meta": dict(meta), "runs": [_row(r) for r in results]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return path


def format_table(results: Sequence[RunResult]) -> str:
    def cell(value: float | None) -> str:
        return "—" if value is None else f"{value:.1f}"

    header = ("target", "clients", "rps", "p50 ms", "p95 ms", "overhead p50", "overhead p95", "errors")
    rows: list[tuple[str, ...]] = [header]
    for r in results:
        m = r.measured
        errors = ", ".join(f"{code}: {n}" for code, n in m.errors.items() if n) or "0"
        rows.append(
            (
                r.target,
                str(r.clients),
                f"{m.rps:.1f}",
                cell(m.p50_ms),
                cell(m.p95_ms),
                cell(r.overhead_p50_ms),
                cell(r.overhead_p95_ms),
                errors,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in rows)
