"""`results/layers/README.md` shows exactly what its evidence files hold (#223)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from nona.bench.report import interval_cell, rate_cell
from nona.bench.runner import REPO_ROOT

LAYERS = REPO_ROOT / "results" / "layers"
SYSTEMS = ("nona-lib", "gliner", "gliner-structured", "nona-ner-lib")


def _result(system: str) -> dict[str, Any]:
    return json.loads((LAYERS / f"dev-{system}.json").read_text(encoding="utf-8"))


def _rows() -> dict[str, list[str]]:
    """The page's table, by `nona bench` name."""
    lines = (LAYERS / "README.md").read_text(encoding="utf-8").splitlines()
    cells = [[c.strip() for c in line.split("|")[1:-1]] for line in lines if line.startswith("| ")]
    return {row[1].strip("`"): row for row in cells if len(row) == 7 and row[1].strip("`") in SYSTEMS}


def test_the_table_has_one_row_per_system() -> None:
    assert tuple(_rows()) == SYSTEMS


@pytest.mark.parametrize("system", SYSTEMS)
def test_each_row_is_what_its_file_holds(system: str) -> None:
    result, row = _result(system), _rows()[system]
    assert (result["system"], result["split"]) == (system, "dev")
    assert row[3:] == [
        interval_cell(result["leak_rate"]),
        interval_cell(result["held_out_person_leak_rate"]),
        rate_cell(result["over_masking"]["tokens"]),
        rate_cell(result["over_masking"]["distractors"]),
    ]


def test_the_files_are_one_clean_run_on_one_dataset() -> None:
    results = [_result(s) for s in SYSTEMS]
    assert len({r["commit"] for r in results}) == 1
    assert not results[0]["commit"].endswith("+dirty")
    assert len({r["dataset"]["sha256"] for r in results}) == 1
    assert results[0]["commit"][:7] in (LAYERS / "README.md").read_text(encoding="utf-8")


def test_nona_matches_the_image_reference() -> None:
    """The same `Nona` on the same split as `results/reference` (the proxy's run): same counts."""
    reference = json.loads((REPO_ROOT / "results" / "reference" / "dev-nona-ner.json").read_text("utf-8"))
    ours = _result("nona-ner-lib")
    if reference["dataset"]["sha256"] != ours["dataset"]["sha256"]:
        pytest.skip("the reference was made on another dev file")
    assert ours["leak_rate"] == reference["leak_rate"]
    assert ours["over_masking"] == reference["over_masking"]
