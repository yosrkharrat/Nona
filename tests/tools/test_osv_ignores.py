"""OSV-Scanner ignore files (#191): each ignored advisory says why and expires, none is ignored for good."""

from __future__ import annotations

import datetime as dt
import os
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKIPPED = {".git", ".venv", ".venv-llmguard", ".claude", "node_modules", ".models"}
MAX_IGNORE = dt.timedelta(days=366)  # renew at least yearly, after looking for a fix


def _configs() -> list[Path]:
    found = []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIPPED]  # pruned while walking: virtualenvs are large
        if "osv-scanner.toml" in files:
            found.append(Path(folder) / "osv-scanner.toml")
    return sorted(found)


CONFIGS = _configs()


def test_the_llm_guard_environment_has_one() -> None:
    assert ROOT / "bench" / "llmguard" / "osv-scanner.toml" in CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_each_ignore_has_a_reason_and_an_expiry(path: Path) -> None:
    # OSV-Scanner reads the file next to the manifest it covers; with none beside it, it ignores nothing.
    assert (path.parent / "requirements.txt").exists()
    entries = tomllib.loads(path.read_text(encoding="utf-8"))["IgnoredVulns"]
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    latest = dt.datetime.now(dt.UTC) + MAX_IGNORE
    for e in entries:
        assert set(e) == {"id", "ignoreUntil", "reason"}, e["id"]
        assert isinstance(e["ignoreUntil"], dt.datetime), e["id"]
        assert e["ignoreUntil"].tzinfo is not None, e["id"]
        assert e["ignoreUntil"] <= latest, e["id"]
        assert len(e["reason"]) > 80, e["id"]
