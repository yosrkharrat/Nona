"""`python -m nona.bench.report` (#167, spec docs/superpowers/specs/2026-12-08-s7-report-design.md)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from nona.bench.report import ROWS, ReportError, load_run

COMMIT = "a" * 40
DATASET = "d" * 64


def _rate(hits: int, total: int) -> dict[str, Any]:
    return {"rate": None if total == 0 else round(hits / total, 6), "hits": hits, "total": total}


def _restoration(used: int = 300, recorded: int = 300, conversations: int = 300) -> dict[str, Any]:
    return {
        "failure_rate": _rate(0, 400),
        "misses": {"restorable_spelling": 0, "other_spelling": 0},
        "unknown_placeholders": 1,
        "stream_mismatches": [],
        "coverage": {"used": used, "recorded": recorded, "conversations": conversations, "stale": []},
        "answers_by": ["Claude Code subagent (claude-opus-5-5), 2026-12-09"],
        "answer_set": "default",
    }


def bench_file(system: str, **overrides: Any) -> dict[str, Any]:
    linking = {
        k: _rate(1, 100)
        for k in ("mentions_with_placeholder", "partly_leaking", "wrong_merge", "wrong_split", "ambiguity")
    }
    data: dict[str, Any] = {
        "system": system,
        "split": "test",
        "dataset": {
            "path": "bench/data/test.jsonl",
            "sha256": DATASET,
            "conversations": 353,
            "turns": 800,
            "mentions": 700,
        },
        "nona_version": "0.0.1",
        "commit": COMMIT,
        "python": "3.12",
        "versions": {"ner_model": "urchade/gliner_multi-v2.1@443d", "ner_encoder": "microsoft/mdeberta@a048"}
        if system == "nona-ner"
        else {"presidio-analyzer": "2.2.360"}
        if system.startswith("presidio")
        else {"llm-guard": "0.3.16"}
        if system == "llmguard"
        else {},
        "leak_rate": _rate(500, 500) if system == "identity" else _rate(21, 500),
        "obfuscated_rate": _rate(0, 10),
        "partial_leak_rate": _rate(3, 500),
        "deleted_rate": _rate(0, 500),
        "held_out_person_leak_rate": _rate(5, 100),
        "assistant_turn_leak_rate": _rate(1, 50),
        "location_organization_leak_rate": _rate(10, 40),
        "over_masking": {"tokens": _rate(20, 5000), "distractors": _rate(2, 30)},
        "linking": {"all": linking, "PERSON": linking},
        "restoration": _restoration() if system in ("nona", "nona-ner") else None,
        "leak_rate_by_language_and_type": {"fr": {"PERSON": _rate(2, 50), "PHONE": _rate(0, 40)}},
    }
    data.update(overrides)
    return data


def _fields(rate: float) -> dict[str, Any]:
    return {f: {"hits": round(90 * rate), "total": 90, "rate": rate} for f in ("who", "when", "phone", "all")}


def extraction_file(**overrides: Any) -> dict[str, Any]:
    systems: list[dict[str, Any]] = [
        {
            "system": "raw",
            "versions": {},
            "authors": ["a"],
            "answers_sha256": "x",
            "fields": _fields(1.0),
            "unparseable": 0,
        },
    ]
    for name, rate in (("nona-ner", 1.0), ("presidio-fr", 0.0), ("llmguard", 0.9)):
        loss = {
            f: {"loss": 1.0 - rate, "low": max(0.0, 0.9 - rate), "high": 1.0 - rate + 0.05}
            for f in ("who", "when", "phone", "all")
        }
        systems.append(
            {
                "system": name,
                "versions": {},
                "authors": ["a"],
                "answers_sha256": "x",
                "fields": _fields(rate),
                "unparseable": 0,
                "loss": loss,
            }
        )
    data: dict[str, Any] = {
        "task": "extraction",
        "split": "test",
        "conversations": 90,
        "sha256": {},
        "commit": COMMIT,
        "nona_version": "0.0.1",
        "systems": systems,
    }
    data.update(overrides)
    return data


def _load_row(
    target: str, clients: int, p50: float | None, p95: float | None, errors: int = 0
) -> dict[str, Any]:
    return {
        "target": target,
        "clients": clients,
        "requests": 640,
        "ok": 640 - errors,
        "errors": {"503": 0, "504": errors, "other": 0, "transport": 0},
        "duration_s": 10.0,
        "rps": 64.0,
        "p50_ms": p50,
        "p95_ms": p95,
        "overhead_p50_ms": None if target == "direct" else p50,
        "overhead_p95_ms": None if target == "direct" else p95,
        "server_overhead_p50_ms": None,
        "server_overhead_p95_ms": None,
    }


def load_file(**meta: Any) -> dict[str, Any]:
    runs = [
        _load_row(t, c, p50, p95, errors)
        for t, base in (("direct", 0.1), ("nona", 3.3), ("nona-ner", 116.0))
        for c, p50, p95, errors in (
            (1, base, base + 9.8, 0),
            (8, base * 8, base * 10, 0),
            (32, base * 15, base * 17, 580 if t == "nona-ner" else 0),
        )
    ]
    return {
        "meta": {
            "commit": COMMIT,
            "k6": "k6 v2.4.0",
            "cpu": "Apple M4",
            "ram_gb": 16.0,
            "cores": 10,
            "smoke": False,
            "chats": 64,
            "user_messages_per_chat": 10,
            "median_chars_per_message": 64,
            **meta,
        },
        "runs": runs,
    }


def write_run(folder: Path, split: str = "test", skip: str | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {f"{split}-{s}.json": bench_file(s, split=split) for s in ROWS}
    files[f"extraction-{split}.json"] = extraction_file(split=split)
    files["load-2026-12-09.json"] = load_file()
    for name, data in files.items():
        if name != skip:
            (folder / name).write_text(json.dumps(data), encoding="utf-8")
    return folder


def _edit(folder: Path, name: str, **changes: Any) -> None:
    path = folder / name
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


# --------------------------------------------------------------------------- loading


def test_loads_a_complete_run(tmp_path: Path) -> None:
    run = load_run(write_run(tmp_path / "r"))
    assert run.split == "test"
    assert run.commit == COMMIT
    assert list(run.bench) == list(ROWS)
    assert run.extraction["conversations"] == 90
    assert run.load["meta"]["k6"] == "k6 v2.4.0"


@pytest.mark.parametrize(
    "missing", ["test-nona-ner.json", "test-llmguard.json", "extraction-test.json", "load-2026-12-09.json"]
)
def test_refuses_missing_file(tmp_path: Path, missing: str) -> None:
    with pytest.raises(ReportError, match="load" if missing.startswith("load") else re.escape(missing)):
        load_run(write_run(tmp_path / "r", skip=missing))


def test_refuses_mixed_commits(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-presidio.json", commit="b" * 40)
    with pytest.raises(ReportError, match=re.escape("test-presidio.json")):
        load_run(folder)


def test_refuses_mixed_commits_in_load(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    (folder / "load-2026-12-09.json").write_text(json.dumps(load_file(commit="b" * 40)), encoding="utf-8")
    with pytest.raises(ReportError, match=re.escape("load-2026-12-09.json")):
        load_run(folder)


def test_refuses_dirty_commit(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    for name in [f"test-{s}.json" for s in ROWS]:
        _edit(folder, name, commit=COMMIT + "+dirty")
    _edit(folder, "extraction-test.json", commit=COMMIT + "+dirty")
    (folder / "load-2026-12-09.json").write_text(
        json.dumps(load_file(commit=COMMIT + "+dirty")), encoding="utf-8"
    )
    with pytest.raises(ReportError, match="dirty"):
        load_run(folder)


def test_refuses_no_commit(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-identity.json", commit=None)
    with pytest.raises(ReportError, match=re.escape("test-identity.json")):
        load_run(folder)


def test_refuses_other_split(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "extraction-test.json", split="dev")
    with pytest.raises(ReportError, match=re.escape("extraction-test.json")):
        load_run(folder)


def test_refuses_mixed_datasets(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    other = bench_file("nona")
    other["dataset"]["sha256"] = "e" * 64
    (folder / "test-nona.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ReportError, match=re.escape("test-nona.json")):
        load_run(folder)


@pytest.mark.parametrize(
    "restoration",
    [
        None,
        {**_restoration(), "coverage": {"used": 299, "recorded": 300, "conversations": 300, "stale": []}},
        {
            **_restoration(),
            "coverage": {"used": 300, "recorded": 300, "conversations": 300, "stale": ["t-1"]},
        },
    ],
)
def test_refuses_incomplete_nona_ner_coverage(tmp_path: Path, restoration: dict[str, Any] | None) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-nona-ner.json", restoration=restoration)
    with pytest.raises(ReportError, match=re.escape("test-nona-ner.json")):
        load_run(folder)


def test_nona_partial_coverage_is_accepted(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    partial = _restoration(used=153, recorded=277, conversations=277)
    partial["coverage"]["stale"] = ["t-9"]
    _edit(folder, "test-nona.json", restoration=partial)
    assert load_run(folder).bench["nona"]["restoration"]["coverage"]["used"] == 153


def test_refuses_nona_without_any_answer(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-nona.json", restoration=_restoration(used=0))
    with pytest.raises(ReportError, match=re.escape("test-nona.json")):
        load_run(folder)


def test_refuses_extraction_missing_a_system(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    data = extraction_file()
    data["systems"] = [s for s in data["systems"] if s["system"] != "llmguard"]
    (folder / "extraction-test.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="llmguard"):
        load_run(folder)


def test_refuses_two_load_files(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    (folder / "load-2026-12-10.json").write_text(json.dumps(load_file()), encoding="utf-8")
    with pytest.raises(ReportError, match="load"):
        load_run(folder)


def test_smoke_load_file_is_ignored(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    (folder / "load-smoke-2026-12-09.json").write_text(
        json.dumps(load_file(commit="b" * 40)), encoding="utf-8"
    )
    assert load_run(folder).load["meta"]["commit"] == COMMIT


def test_dev_rehearsal_loads(tmp_path: Path) -> None:
    assert load_run(write_run(tmp_path / "r", split="dev"), split="dev").split == "dev"
