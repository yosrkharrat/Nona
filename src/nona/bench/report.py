"""`python -m nona.bench.report`: the comparison table, from the result files of one clean run (#167;
design in docs/superpowers/specs/2026-12-08-s7-report-design.md).

Reads `nona bench`'s `<split>-<system>.json` for every row, the extraction score `extraction-<split>.json`
and the load test's `load-<date>.json`, all from one folder (`results/published/` for the published run).
Before it renders anything it checks they are one run: one commit, clean, one dataset, every answer accounted
for. It never refuses a number for being bad: a bad number is a result.

It writes the headline table into `README.md`, between the `nona:results` markers, and the whole page to
`results/README.md`; `--check` only compares (a test runs it against the committed evidence).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

ROWS = ("identity", "nona-ner", "nona", "presidio", "presidio-fr", "llmguard")
# As the extraction scorer names them: the identity system is `raw`, the baseline every loss is from.
EXTRACTION_SYSTEMS = ("raw", "nona-ner", "presidio-fr", "llmguard")
DIRTY = "+dirty"


class ReportError(Exception):
    """The files aren't one clean run, or can't be read. The message names the file."""


@dataclass(frozen=True)
class Run:
    split: str
    bench: Mapping[str, Mapping[str, Any]]
    extraction: Mapping[str, Any]
    load: Mapping[str, Any]
    commit: str
    load_name: str


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ReportError(f"{path.name}: missing from {path.parent}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(f"{path.name}: not readable JSON ({exc.__class__.__name__})") from None
    if not isinstance(data, dict):
        raise ReportError(f"{path.name}: not a JSON object")
    return data  # pyright: ignore[reportUnknownVariableType]


def _load_file(folder: Path) -> Path:
    found = sorted(p for p in folder.glob("load-*.json") if not p.name.startswith("load-smoke-"))
    if len(found) != 1:
        names = ", ".join(p.name for p in found) or "none"
        raise ReportError(f"expected one load-<date>.json in {folder}, found {names}")
    return found[0]


def obj(value: Any) -> dict[str, Any]:
    """`value` if it is a JSON object, else an empty one: a missing part reads as absent, never crashes."""
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _restoration_complete(name: str, restoration: Any, partial: bool) -> None:
    if not isinstance(restoration, dict):
        raise ReportError(f"{name}: no restoration result (were the answers recorded?)")
    coverage = obj(obj(restoration).get("coverage"))
    used, recorded, conversations = (coverage.get(k) for k in ("used", "recorded", "conversations"))
    if partial:
        if not isinstance(used, int) or used < 1:
            raise ReportError(f"{name}: no recorded answer matches this system's requests")
        return
    stale = coverage.get("stale") or []
    if stale or not (used == recorded == conversations):
        raise ReportError(
            f"{name}: answers don't cover the split (used {used}, recorded {recorded}, conversations "
            f"{conversations}, stale {len(stale)})"
        )


def load_run(folder: Path, split: str = "test") -> Run:
    """Every result file of one run, checked: `ReportError` names the first file that doesn't fit."""
    bench = {system: _read(folder / f"{split}-{system}.json") for system in ROWS}
    extraction_path = folder / f"extraction-{split}.json"
    extraction = _read(extraction_path)
    load_path = _load_file(folder)
    load = _read(load_path)

    commits: list[tuple[str, Any]] = [(f"{split}-{s}.json", bench[s].get("commit")) for s in ROWS]
    commits.append((extraction_path.name, extraction.get("commit")))
    commits.append((load_path.name, obj(load.get("meta")).get("commit")))
    for name, commit in commits:
        if not isinstance(commit, str) or not commit:
            raise ReportError(f"{name}: no commit recorded (run from a checkout of the repository)")
        if commit.endswith(DIRTY):
            raise ReportError(f"{name}: ran from a dirty checkout ({commit}): src/ or bench/ had changes")
    first = commits[0][1]
    for name, commit in commits[1:]:
        if commit != first:
            raise ReportError(f"{name}: commit {commit}, but {commits[0][0]} has {first}: not one run")

    for system in ROWS:
        name = f"{split}-{system}.json"
        if bench[system].get("split") != split:
            raise ReportError(f"{name}: split {bench[system].get('split')!r}, expected {split!r}")
    if extraction.get("split") != split:
        raise ReportError(f"{extraction_path.name}: split {extraction.get('split')!r}, expected {split!r}")

    datasets = {s: obj(bench[s].get("dataset")).get("sha256") for s in ROWS}
    for system in ROWS[1:]:
        if datasets[system] != datasets[ROWS[0]]:
            raise ReportError(f"{split}-{system}.json: another dataset than {split}-{ROWS[0]}.json")

    _restoration_complete(f"{split}-nona-ner.json", bench["nona-ner"].get("restoration"), partial=False)
    _restoration_complete(f"{split}-nona.json", bench["nona"].get("restoration"), partial=True)

    scored = {obj(s).get("system") for s in extraction.get("systems") or []}
    missing = [s for s in EXTRACTION_SYSTEMS if s not in scored]
    if missing:
        raise ReportError(f"{extraction_path.name}: no result for {', '.join(missing)}")

    return Run(split, bench, extraction, load, str(first), load_path.name)
