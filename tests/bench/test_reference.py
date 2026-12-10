"""The image's "as shipped" check (S8 spec §5.2): a dev run compared with the committed reference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from nona.bench.reference import ReferenceCheckError, compare, main

NAME = "dev-nona-ner"


def _summary(**hits: int) -> dict[str, Any]:
    def rate(key: str) -> dict[str, Any]:
        return {"rate": 0.1, "hits": hits.get(key, 1), "total": 10}

    return {
        "system": "nona-ner",
        "split": "dev",
        "dataset": {
            "path": "bench/data/dev.jsonl",
            "sha256": "abc",
            "conversations": 1,
            "turns": 2,
            "mentions": 3,
        },
        "nona_version": "0.0.1",
        "commit": "deadbeef",
        "python": "3.12",
        "versions": {"torch": "2.15.0"},
        "leak_rate": rate("leak"),
        "partial_leak_rate": rate("partial"),
        "held_out_person_leak_rate": rate("held_out"),
        "over_masking": {"tokens": rate("tokens"), "distractors": rate("distractors")},
    }


def _mention(
    conversation: str = "dev-0003", turn: int = 1, text: str = "Sami", **over: Any
) -> dict[str, Any]:
    line = {
        "conversation": conversation,
        "turn": turn,
        "role": "user",
        "language": "fr",
        "type": "PERSON",
        "public": False,
        "text": text,
        "outcome": "protected",
        "entity": "e1",
        "ambiguous": False,
        "placeholder": "PERSON_1",
    }
    line.update(over)
    return line


def _write(folder: Path, summary: dict[str, Any], mentions: list[dict[str, Any]], *, raw: bool) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{NAME}.json").write_text(json.dumps(summary), encoding="utf-8")
    outcomes = folder / "raw" / f"{NAME}.jsonl" if raw else folder / f"{NAME}.outcomes.jsonl"
    outcomes.parent.mkdir(parents=True, exist_ok=True)
    outcomes.write_text("".join(json.dumps(m) + "\n" for m in mentions), encoding="utf-8")
    return folder


def _pair(
    tmp_path: Path,
    run_summary: dict[str, Any] | None = None,
    run_mentions: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    reference = _write(
        tmp_path / "reference", _summary(), [_mention(), _mention(text="22 123 456")], raw=False
    )
    run = _write(
        tmp_path / "run",
        run_summary if run_summary is not None else _summary(),
        run_mentions if run_mentions is not None else [_mention(), _mention(text="22 123 456")],
        raw=True,
    )
    return reference, run


def test_identical_runs_have_no_differences(tmp_path: Path) -> None:
    reference, run = _pair(tmp_path)
    assert compare(reference, run) == []


def test_provenance_fields_are_ignored(tmp_path: Path) -> None:
    summary = _summary()
    summary.update(commit=None, python="3.13", nona_version="0.1.0", versions={"torch": "2.15.0+cpu"})
    reference, run = _pair(tmp_path, run_summary=summary)
    assert compare(reference, run) == []


def test_outcome_change_is_reported(tmp_path: Path) -> None:
    reference, run = _pair(tmp_path, run_mentions=[_mention(outcome="leaked"), _mention(text="22 123 456")])
    differences = compare(reference, run)
    assert len(differences) == 1
    assert "dev-0003 turn 1 PERSON 'Sami'" in differences[0]
    assert "protected" in differences[0]
    assert "leaked" in differences[0]


def test_placeholder_change_is_reported(tmp_path: Path) -> None:
    reference, run = _pair(
        tmp_path, run_mentions=[_mention(placeholder="PERSON_2"), _mention(text="22 123 456")]
    )
    differences = compare(reference, run)
    assert len(differences) == 1
    assert "PERSON_1" in differences[0]
    assert "PERSON_2" in differences[0]


@pytest.mark.parametrize("key", ["leak", "partial", "held_out", "tokens", "distractors"])
def test_summary_counts_compared(tmp_path: Path, key: str) -> None:
    reference, run = _pair(tmp_path, run_summary=_summary(**{key: 2}))
    differences = compare(reference, run)
    assert len(differences) == 1
    assert "1 → 2" in differences[0]


def test_dataset_mismatch_is_an_error(tmp_path: Path) -> None:
    summary = _summary(leak=5)
    summary["dataset"]["sha256"] = "other"
    reference, run = _pair(tmp_path, run_summary=summary, run_mentions=[])
    differences = compare(reference, run)
    assert len(differences) == 1
    assert "dataset" in differences[0]


def test_missing_or_extra_mention_reported(tmp_path: Path) -> None:
    reference, run = _pair(tmp_path, run_mentions=[_mention(), _mention(text="Leila")])
    differences = compare(reference, run)
    assert len(differences) == 2
    assert any("22 123 456" in d and "missing" in d for d in differences)
    assert any("Leila" in d and "extra" in d for d in differences)


def test_repeated_mention_counts(tmp_path: Path) -> None:
    """The same name twice in one turn is two mentions: one of them changing is still a difference."""
    reference = _write(tmp_path / "reference", _summary(), [_mention(), _mention()], raw=False)
    run = _write(tmp_path / "run", _summary(), [_mention(), _mention(outcome="leaked")], raw=True)
    assert len(compare(reference, run)) == 1


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reference, run = _pair(tmp_path)
    assert main(["--reference", str(reference), "--run", str(run)]) == 0
    assert "same" in capsys.readouterr().out

    _, changed = _pair(tmp_path / "b", run_mentions=[_mention(outcome="leaked"), _mention(text="22 123 456")])
    assert main(["--reference", str(reference), "--run", str(changed)]) == 1
    assert "leaked" in capsys.readouterr().out

    assert main(["--reference", str(reference), "--run", str(tmp_path / "nowhere")]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_repeated_mention_with_and_without_placeholder(tmp_path: Path) -> None:
    """A repeated key can hold ('leaked', None) next to ('leaked', 'PERSON_2'): listing it must not crash."""
    reference = _write(
        tmp_path / "reference",
        _summary(),
        [_mention(outcome="leaked", placeholder=None), _mention(outcome="leaked", placeholder="PERSON_2")],
        raw=False,
    )
    run = _write(tmp_path / "run", _summary(), [_mention(), _mention()], raw=True)
    differences = compare(reference, run)
    assert len(differences) == 2
    assert all("protected" in d for d in differences)


@pytest.mark.parametrize("missing", [("dataset", "sha256"), ("over_masking", "distractors")])
def test_missing_summary_field_is_an_error(tmp_path: Path, missing: tuple[str, str]) -> None:
    summary = _summary()
    del summary[missing[0]][missing[1]]
    reference, run = _pair(tmp_path, run_summary=summary)
    with pytest.raises(ReferenceCheckError, match=missing[1]):
        compare(reference, run)


@pytest.mark.parametrize(
    "bad", [{"outcome": None}, {"placeholder": 3}, {"text": ["Sami"]}], ids=["outcome", "placeholder", "text"]
)
def test_malformed_mention_is_an_error(tmp_path: Path, bad: dict[str, Any]) -> None:
    reference, run = _pair(tmp_path, run_mentions=[_mention(**bad), _mention(text="22 123 456")])
    with pytest.raises(ReferenceCheckError, match=r"line [0-9]+: malformed mention"):
        compare(reference, run)
