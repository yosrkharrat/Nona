"""The pinned k6 binary (#164, spec §4.6): downloaded once, checked before it is extracted. No network here:
the download copies a fake archive built in the test."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

from nona.bench.load import LoadError
from nona.bench.load.k6 import SCRIPT, Pin, ensure_k6, k6_version, parse_summary, platform_key, read_pin

FAKE_K6 = b'#!/bin/sh\necho "k6 v2.4.0 (fake)"\n'


def _archive(tmp_path: Path, kind: str, binary: bytes = FAKE_K6) -> tuple[Path, str]:
    folder = "k6-v2.4.0-macos-arm64" if kind == "zip" else "k6-v2.4.0-linux-amd64"
    path = tmp_path / f"{folder}.{'zip' if kind == 'zip' else 'tar.gz'}"
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(f"{folder}/k6", binary)
            z.writestr(f"{folder}/README.md", "readme")
    else:
        with tarfile.open(path, "w:gz") as t:
            for name, data in ((f"{folder}/k6", binary), (f"{folder}/README.md", b"readme")):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755
                t.addfile(info, io.BytesIO(data))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


class _Downloads:
    def __init__(self, source: Path) -> None:
        self.source = source
        self.urls: list[str] = []

    def __call__(self, url: str, dest: Path) -> None:
        self.urls.append(url)
        shutil.copyfile(self.source, dest)


def _pin(name: str, digest: str, platform: str) -> Pin:
    return Pin(version="2.4.0", archives={platform: (name, digest)})


def test_read_pin_from_repo() -> None:
    pin = read_pin()
    assert pin.version == "2.4.0"
    assert pin.archives["macos-arm64"] == (
        "k6-v2.4.0-macos-arm64.zip",
        "5715745adf4e5ebc92965b26b7785e54e685a370466448cb587b383330a24f20",
    )
    assert pin.archives["linux-amd64"] == (
        "k6-v2.4.0-linux-amd64.tar.gz",
        "5a5ecf23529ccf93135bc7e5b0c1cd5126ecf5f2672e22eed1556a0ab74abb87",
    )


def test_read_pin_rejects_mixed_versions(tmp_path: Path) -> None:
    path = tmp_path / "k6.sha256"
    path.write_text(f"{'a' * 64}  k6-v2.4.0-macos-arm64.zip\n{'b' * 64}  k6-v2.3.0-linux-amd64.tar.gz\n")
    with pytest.raises(LoadError, match="version"):
        read_pin(path)


def test_platform_key() -> None:
    assert platform_key("Darwin", "arm64") == "macos-arm64"
    assert platform_key("Linux", "x86_64") == "linux-amd64"


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "x86_64"), ("Windows", "AMD64")])
def test_platform_key_refuses_unsupported(system: str, machine: str) -> None:
    with pytest.raises(LoadError, match="--k6"):
        platform_key(system, machine)


@pytest.mark.parametrize(("kind", "platform"), [("zip", "macos-arm64"), ("tar", "linux-amd64")])
def test_ensure_k6_downloads_verifies_and_extracts(tmp_path: Path, kind: str, platform: str) -> None:
    archive, digest = _archive(tmp_path, kind)
    downloads = _Downloads(archive)
    cache = tmp_path / "cache"
    binary = ensure_k6(
        _pin(archive.name, digest, platform), cache=cache, platform=platform, download=downloads
    )
    assert binary == cache / "2.4.0" / "k6"
    assert os.access(binary, os.X_OK)
    assert k6_version(binary).startswith("k6 v2.4.0")
    assert downloads.urls == [f"https://github.com/grafana/k6/releases/download/v2.4.0/{archive.name}"]
    assert sorted(p.name for p in (cache / "2.4.0").iterdir()) == ["k6", "k6.sha256"]


def test_ensure_k6_rejects_bad_archive(tmp_path: Path) -> None:
    archive, _ = _archive(tmp_path, "zip")
    cache = tmp_path / "cache"
    with pytest.raises(LoadError, match="sha256") as caught:
        ensure_k6(_pin(archive.name, "0" * 64, "macos-arm64"), cache, "macos-arm64", _Downloads(archive))
    assert "0" * 64 in str(caught.value)
    assert not (cache / "2.4.0" / "k6").exists()
    assert not list((cache / "2.4.0").glob("*.part"))


def test_ensure_k6_reuses_cache(tmp_path: Path) -> None:
    archive, digest = _archive(tmp_path, "zip")
    downloads = _Downloads(archive)
    pin = _pin(archive.name, digest, "macos-arm64")
    first = ensure_k6(pin, tmp_path / "cache", "macos-arm64", downloads)
    second = ensure_k6(pin, tmp_path / "cache", "macos-arm64", downloads)
    assert first == second
    assert len(downloads.urls) == 1


def test_ensure_k6_redownloads_when_cached_binary_changed(tmp_path: Path) -> None:
    archive, digest = _archive(tmp_path, "zip")
    downloads = _Downloads(archive)
    pin = _pin(archive.name, digest, "macos-arm64")
    binary = ensure_k6(pin, tmp_path / "cache", "macos-arm64", downloads)
    binary.write_bytes(b"#!/bin/sh\necho tampered\n")
    again = ensure_k6(pin, tmp_path / "cache", "macos-arm64", downloads)
    assert len(downloads.urls) == 2
    assert again.read_bytes() == FAKE_K6


FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_summary() -> None:
    measured = parse_summary(FIXTURES / "summary.json")
    assert measured.requests == 640
    assert measured.ok == 600
    assert measured.errors == {"503": 0, "504": 40, "other": 0, "transport": 0}
    assert measured.duration_s == 20.0
    assert measured.rps == 30.0
    assert (measured.p50_ms, measured.p95_ms) == (12.5, 30.1)
    assert (measured.server_p50_ms, measured.server_p95_ms) == (3, 9)


def test_parse_summary_with_no_success() -> None:
    measured = parse_summary(FIXTURES / "summary-no-success.json")
    assert (measured.requests, measured.ok, measured.rps) == (640, 0, 0.0)
    assert measured.errors["504"] == 640
    assert measured.p50_ms is None
    assert measured.p95_ms is None
    assert measured.server_p50_ms is None


def test_script_reads_its_env() -> None:
    script = SCRIPT.read_text()
    for name in ("DATA", "TARGET", "CLIENTS", "SUMMARY"):
        assert f"__ENV.{name}" in script
    assert "/v1/chat/completions" in script
    for metric in ("ok_duration", "server_overhead_ms", "status_200", "status_503", "status_504"):
        assert f'"{metric}"' in script
    assert "X-Nona-Overhead-Ms" in script
