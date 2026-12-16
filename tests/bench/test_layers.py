"""`results/layers/README.md` shows exactly what its evidence files hold (#223)."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest

from nona.bench.dataset import dataset_hash, load_jsonl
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


def test_the_files_were_made_on_the_current_dev_file() -> None:
    """A changed `dev.jsonl` makes the page stale: remake the files, as its last section says."""
    current = dataset_hash(load_jsonl(REPO_ROOT / "bench" / "data" / "dev.jsonl"))
    assert {_result(s)["dataset"]["sha256"] for s in SYSTEMS} == {current}


def test_nona_matches_the_image_reference() -> None:
    """The same `Nona` on the same split as `results/reference` (the proxy's run): same counts. Skipped
    while the two folders are being remade one after the other."""
    reference = json.loads((REPO_ROOT / "results" / "reference" / "dev-nona-ner.json").read_text("utf-8"))
    ours = _result("nona-ner-lib")
    if reference["dataset"]["sha256"] != ours["dataset"]["sha256"]:
        pytest.skip("the reference was made on another dev file")
    assert ours["leak_rate"] == reference["leak_rate"]
    assert ours["over_masking"] == reference["over_masking"]


def test_the_prose_repeats_only_what_the_files_hold() -> None:
    page = (LAYERS / "README.md").read_text(encoding="utf-8")
    says = page.split("**What it says.**")[1].split("**What it doesn't say.**")[0]
    says = " ".join(says.split())
    structured, nona, alone = _result("gliner-structured"), _result("nona-ner-lib"), _result("gliner")

    def pct(rate: dict[str, Any]) -> str:
        return f"{100 * rate['rate']:.1f}%"

    leaks = f"it leaks {pct(structured['leak_rate'])} of the direct identifiers"
    takes = f"take that to {pct(nona['leak_rate'])}"
    over = (
        f"over-masking from {pct(structured['over_masking']['tokens'])} of the other tokens to "
        f"{pct(nona['over_masking']['tokens'])}"
    )
    held = (
        f"{structured['held_out_person_leak_rate']['hits']} leaks become "
        f"{nona['held_out_person_leak_rate']['hits']} out of {nona['held_out_person_leak_rate']['total']}"
    )
    hits: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for row in alone["leak_rate_by_language_and_type"].values():
        for kind, rate in row.items():
            hits[kind] += rate["hits"]
            total[kind] += rate["total"]
    bank = ("IBAN", "RIB", "CARD")
    values = (
        f"{hits['PHONE']} of {total['PHONE']} phones, {hits['EMAIL']} of {total['EMAIL']} e-mails, "
        f"{sum(hits[k] for k in bank)} of {sum(total[k] for k in bank)} bank and card numbers, "
        "every ID number"
    )
    assert hits["NATIONAL_ID"] == total["NATIONAL_ID"]
    for sentence in (leaks, takes, over, held, values):
        assert sentence in says, sentence
    # nothing else is a number there
    rest = says
    for sentence in (leaks, takes, over, held, values):
        rest = rest.replace(sentence, "")
    assert not re.search(r"\d", rest), rest
