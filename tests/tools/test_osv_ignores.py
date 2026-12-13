"""OSV-Scanner ignore files (#191): each ignored advisory says why and expires, none is ignored for good."""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKIPPED = {".venv", ".venv-llmguard", ".claude", ".git", "node_modules"}
CONFIGS = sorted(
    p for p in ROOT.glob("**/osv-scanner.toml") if not SKIPPED.intersection(p.relative_to(ROOT).parts)
)


def test_the_llm_guard_environment_has_one() -> None:
    assert ROOT / "bench" / "llmguard" / "osv-scanner.toml" in CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_each_ignore_has_a_reason_and_an_expiry(path: Path) -> None:
    # OSV-Scanner reads the file next to the manifest it covers; with none beside it, it ignores nothing.
    assert (path.parent / "requirements.txt").exists()
    entries = tomllib.loads(path.read_text(encoding="utf-8"))["IgnoredVulns"]
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        assert set(e) == {"id", "ignoreUntil", "reason"}, e["id"]
        assert isinstance(e["ignoreUntil"], dt.datetime), e["id"]
        assert e["ignoreUntil"].tzinfo is not None, e["id"]
        assert len(e["reason"]) > 80, e["id"]
