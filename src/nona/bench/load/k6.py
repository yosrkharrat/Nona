"""k6 for the load test (spec §4.6): the pinned release, downloaded once, checked against `load/k6.sha256`
before anything is extracted, and reused while the binary still has the digest recorded when it was extracted.

`load/k6.sha256` holds the release's own checksum lines for the platforms the load test supports. k6 is
AGPL-3.0: it is downloaded at run time and never distributed with Nona (THIRD_PARTY.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform as _platform
import re
import subprocess
import tarfile
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from nona.bench.load import LoadError
from nona.bench.runner import REPO_ROOT

PIN_FILE = REPO_ROOT / "load" / "k6.sha256"
SCRIPT = REPO_ROOT / "load" / "script.js"
RELEASE_URL = "https://github.com/grafana/k6/releases/download/v{version}/{name}"
_PIN_LINE = re.compile(
    r"(?P<sha>[0-9a-f]{64})  "
    r"(?P<name>k6-v(?P<version>\d+\.\d+\.\d+)-(?P<platform>[a-z]+-[a-z0-9]+)\.(?:zip|tar\.gz))"
)
_PLATFORMS = {("Darwin", "arm64"): "macos-arm64", ("Linux", "x86_64"): "linux-amd64"}


@dataclass(frozen=True)
class Pin:
    version: str
    archives: Mapping[str, tuple[str, str]]  # platform -> (archive name, sha256)


def read_pin(path: Path = PIN_FILE) -> Pin:
    versions: set[str] = set()
    archives: dict[str, tuple[str, str]] = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        m = _PIN_LINE.fullmatch(line.strip())
        if m is None:
            raise LoadError(f"{path.name} line {n}: not `<sha256>  k6-v<version>-<platform>.<zip|tar.gz>`")
        versions.add(m["version"])
        archives[m["platform"]] = (m["name"], m["sha"])
    if len(versions) != 1:
        raise LoadError(f"{path.name}: expected one k6 version, found {sorted(versions) or 'none'}")
    return Pin(versions.pop(), archives)


def platform_key(system: str | None = None, machine: str | None = None) -> str:
    system = system or _platform.system()
    machine = machine or _platform.machine()
    key = _PLATFORMS.get((system, machine))
    if key is None:
        raise LoadError(
            f"no pinned k6 for {system} {machine}: install k6 yourself and pass --k6 PATH "
            f"(pinned: {', '.join(sorted(_PLATFORMS.values()))})"
        )
    return key


def default_cache() -> Path:
    return Path.home() / ".cache" / "nona" / "k6"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response, dest.open("wb") as out:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            out.write(chunk)


def _binary_from(archive: Path, name: str) -> bytes:
    """The bytes of the archive's one regular file named `k6`; nothing else is read, no path is written."""
    found: list[bytes] = []
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not info.is_dir() and Path(info.filename).name == "k6":
                    found.append(z.read(info))
    else:
        with tarfile.open(archive, "r:gz") as t:
            for member in t.getmembers():
                if member.isfile() and Path(member.name).name == "k6":
                    f = t.extractfile(member)
                    found.append(f.read() if f is not None else b"")
    if len(found) != 1:
        raise LoadError(f"{name}: expected one k6 binary, found {len(found)}")
    return found[0]


def ensure_k6(
    pin: Pin,
    cache: Path | None = None,
    platform: str | None = None,
    download: Callable[[str, Path], None] = _download,
) -> Path:
    """The pinned k6 binary, downloaded and checked if the cache has no intact copy."""
    key = platform or platform_key()
    if key not in pin.archives:
        raise LoadError(f"no pinned k6 for {key}: pass --k6 PATH")
    name, expected = pin.archives[key]
    folder = (cache or default_cache()) / pin.version
    binary, digest_file = folder / "k6", folder / "k6.sha256"
    if binary.is_file() and digest_file.is_file() and digest_file.read_text().strip() == _sha256(binary):
        return binary
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"{name}.part"
    try:
        download(RELEASE_URL.format(version=pin.version, name=name), part)
        actual = _sha256(part)
        if actual != expected:
            raise LoadError(
                f"{name}: sha256 {actual}, expected {expected} (load/k6.sha256); nothing extracted"
            )
        data = _binary_from(part, name)
    finally:
        part.unlink(missing_ok=True)
    tmp = folder / "k6.tmp"
    tmp.write_bytes(data)
    tmp.chmod(0o755)
    tmp.replace(binary)
    digest_file.write_text(hashlib.sha256(data).hexdigest() + "\n")
    return binary


def k6_version(binary: Path) -> str:
    done = subprocess.run(  # noqa: S603 - the pinned binary, or the one the user named
        [str(binary), "version"], capture_output=True, text=True, timeout=30, check=True
    )
    return done.stdout.strip().splitlines()[0] if done.stdout.strip() else ""


@dataclass(frozen=True)
class Measured:
    """One run as k6 saw it. Latency is over status-200 answers only; `None` when there were none."""

    requests: int
    ok: int
    errors: Mapping[str, int]  # "503", "504", "other", "transport"
    duration_s: float
    rps: float
    p50_ms: float | None
    p95_ms: float | None
    server_p50_ms: float | None
    server_p95_ms: float | None


def parse_summary(path: Path) -> Measured:
    """k6's `handleSummary` data: the script's counters and trends, and the run's wall time. A metric k6
    never saw a sample of is missing from the summary: a count of 0, a percentile of `None`."""
    data: dict[str, Any] = json.loads(path.read_text())
    metrics: dict[str, Any] = data.get("metrics", {})

    def values(name: str) -> dict[str, Any]:
        return metrics.get(name, {}).get("values", {})

    def count(name: str) -> int:
        return int(values(name).get("count", 0))

    def stat(name: str, key: str) -> float | None:
        if count(name) == 0:
            return None
        value = values(name).get(key)
        return None if value is None else float(value)

    ok = count("status_200")
    errors = {
        "503": count("status_503"),
        "504": count("status_504"),
        "other": count("status_other"),
        "transport": count("transport_errors"),
    }
    duration_s = float(data.get("state", {}).get("testRunDurationMs", 0)) / 1000
    return Measured(
        requests=count("http_reqs") or ok + sum(errors.values()),
        ok=ok,
        errors=errors,
        duration_s=duration_s,
        rps=ok / duration_s if duration_s > 0 else 0.0,
        p50_ms=stat("ok_duration", "med"),
        p95_ms=stat("ok_duration", "p(95)"),
        server_p50_ms=stat("server_overhead_ms", "med"),
        server_p95_ms=stat("server_overhead_ms", "p(95)"),
    )


def run_k6(
    binary: Path, data: Path, target: str, clients: int, summary: Path, log: Path, script: Path = SCRIPT
) -> Measured:
    """One k6 run of `script` against `target`; its output goes to `log`. `LoadError` with the log's tail if
    k6 fails."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "K6_NO_USAGE_REPORT": "true",
        "DATA": str(data),
        "TARGET": target,
        "CLIENTS": str(clients),
        "SUMMARY": str(summary),
    }
    with log.open("wb") as sink:
        done = subprocess.run(  # noqa: S603 - the pinned binary, or the one the user named
            [str(binary), "run", "--quiet", "--no-usage-report", str(script)],
            env=env,
            stdout=sink,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if done.returncode != 0 or not summary.is_file():
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
        raise LoadError(f"k6 exited with code {done.returncode}:\n{tail}")
    return parse_summary(summary)
