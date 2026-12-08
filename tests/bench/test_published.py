"""The README's results are exactly what `report.py` renders from the committed evidence (#167)."""

from __future__ import annotations

import pytest

from nona.bench.report import main
from nona.bench.runner import REPO_ROOT

PUBLISHED = REPO_ROOT / "results" / "published"


def test_readme_matches_published() -> None:
    if not any(PUBLISHED.glob("*.json")):
        pytest.skip("no published run yet (S7 step 4)")
    argv = ["--results", str(PUBLISHED), "--readme", str(REPO_ROOT / "README.md")]
    assert main([*argv, "--page", str(REPO_ROOT / "results" / "README.md"), "--check"]) == 0


def test_readme_has_the_results_markers() -> None:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert text.count("<!-- nona:results:start -->") == 1
    assert text.count("<!-- nona:results:end -->") == 1
