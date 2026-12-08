"""`python -m nona.bench.extraction export | import | score` (#157)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from nona.bench.dataset import dumps_jsonl
from nona.bench.extraction.__main__ import main
from nona.bench.extraction.data import dumps_gold, generate_extraction
from nona.bench.extraction.templates import EXTRACTION_DEV

ROOT = Path(__file__).resolve().parents[3]


def _split(data: Path, split: str = "dev") -> dict[str, str]:
    """Two conversations and their gold; the right answer to each, by id."""
    pairs = generate_extraction(2, 11, "xdev", EXTRACTION_DEV)
    data.mkdir(parents=True, exist_ok=True)
    (data / f"{split}.jsonl").write_text(dumps_jsonl([c for c, _ in pairs]), encoding="utf-8")
    (data / f"{split}.gold.jsonl").write_text(dumps_gold([g for _, g in pairs]), encoding="utf-8")
    return {g.id: json.dumps({"who": g.who[-1], "when": g.when, "phone": g.phone}) for _, g in pairs}


def _answer_all(todo: Path, out: Path, right: dict[str, str]) -> None:
    lines = [json.loads(line) for line in todo.read_text(encoding="utf-8").splitlines()]
    out.write_text(
        "".join(
            json.dumps(
                {
                    "id": i["id"],
                    "system": i["system"],
                    "fingerprint": i["fingerprint"],
                    "answer": right[i["id"]],
                }
            )
            + "\n"
            for i in lines
        ),
        encoding="utf-8",
    )


def _recorded(tmp_path: Path) -> tuple[Path, Path]:
    data, work = tmp_path / "data", tmp_path / "work"
    right = _split(data)
    assert (
        main(["export", "--split", "dev", "--systems", "identity", "--data", str(data), "--out", str(work)])
        == 0
    )
    _answer_all(work / "identity.todo.jsonl", work / "identity.answers.jsonl", right)
    args = ["import", "--split", "dev", "--system", "identity", "--author", "agent-1", "--data", str(data)]
    assert main([*args, str(work / "identity.answers.jsonl")]) == 0
    return data, tmp_path / "results"


def test_export_import_score_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data, results = _recorded(tmp_path)
    recorded = data / "answers" / "dev" / "identity.jsonl"
    assert [json.loads(line)["author"] for line in recorded.read_text(encoding="utf-8").splitlines()] == [
        "agent-1"
    ] * 2
    capsys.readouterr()
    assert (
        main(["score", "--split", "dev", "--systems", "identity", "--data", str(data), "--out", str(results)])
        == 0
    )
    written = json.loads((results / "extraction-dev.json").read_text(encoding="utf-8"))
    (raw,) = written["systems"]
    assert raw["system"] == "raw"
    assert raw["fields"]["all"] == {"hits": 2, "total": 2, "rate": 1.0}
    assert raw["authors"] == ["agent-1"]
    assert raw["unparseable"] == 0
    assert "loss" not in raw
    assert {"commit", "nona_version", "split", "conversations"} <= set(written)
    assert "raw" in capsys.readouterr().out


def test_the_results_record_each_answers_file(tmp_path: Path) -> None:
    data, results = _recorded(tmp_path)
    assert (
        main(["score", "--split", "dev", "--systems", "identity", "--data", str(data), "--out", str(results)])
        == 0
    )
    (raw,) = json.loads((results / "extraction-dev.json").read_text(encoding="utf-8"))["systems"]
    answers = data / "answers" / "dev" / "identity.jsonl"
    assert raw["answers_sha256"] == hashlib.sha256(answers.read_bytes()).hexdigest()


def test_a_request_changed_after_import_stops_the_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, results = _recorded(tmp_path)
    recorded = data / "answers" / "dev" / "identity.jsonl"
    lines = [json.loads(line) for line in recorded.read_text(encoding="utf-8").splitlines()]
    lines[0]["fingerprint"] = "0" * 64
    recorded.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    capsys.readouterr()
    assert (
        main(["score", "--split", "dev", "--systems", "identity", "--data", str(data), "--out", str(results)])
        == 1
    )
    assert lines[0]["id"] in capsys.readouterr().err
    assert not (results / "extraction-dev.json").exists()


def test_a_missing_answer_stops_the_score(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    right = _split(data)
    capsys.readouterr()
    assert (
        main(
            ["score", "--split", "dev", "--systems", "identity", "--data", str(data), "--out", str(tmp_path)]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert all(i in err for i in right)


def test_a_frozen_split_needs_published(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _split(data, "test")
    (data / "test.sha256").write_text(
        f"{'a' * 64}  test.jsonl\n{'b' * 64}  test.gold.jsonl\n", encoding="utf-8"
    )
    for command in (
        ["score", "--split", "test", "--systems", "identity"],
        ["export", "--split", "test", "--systems", "identity", "--out", str(tmp_path / "w")],
        ["import", "--split", "test", "--system", "identity", "--author", "a", str(tmp_path / "x.jsonl")],
    ):
        with pytest.raises(SystemExit) as exited:
            main([*command, "--data", str(data)])
        assert exited.value.code == 2


@pytest.mark.parametrize("name", ["nope", "nona-lib", "nona-ner-lib", "presidio"])
def test_a_system_extraction_does_not_score_is_refused(tmp_path: Path, name: str) -> None:
    """Review of #162: a library system shows its placeholders; nothing would restore them."""
    args = ["export", "--split", "dev", "--systems", name, "--data", str(tmp_path), "--out", str(tmp_path)]
    with pytest.raises(SystemExit) as exited:
        main(args)
    assert exited.value.code == 2


@pytest.mark.parametrize("split", ["../dev", "sub/dev", ""])
def test_a_split_is_a_plain_name(tmp_path: Path, split: str) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["score", "--split", split, "--systems", "identity", "--data", str(tmp_path)])
    assert exited.value.code == 2


def test_no_system_given_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["score", "--split", "dev", "--systems", ",", "--data", str(tmp_path)])
    assert "no system given" in capsys.readouterr().err


def test_import_takes_one_system(tmp_path: Path) -> None:
    args = ["import", "--split", "dev", "--system", "identity,nona", "--author", "a", "--data", str(tmp_path)]
    with pytest.raises(SystemExit) as exited:
        main([*args, "x"])
    assert exited.value.code == 2


def test_the_answering_prompt_says_nothing_about_masking() -> None:
    prompt = (ROOT / "bench" / "data" / "extraction" / "PROMPT.md").read_text(encoding="utf-8")
    assert "PERSON" not in prompt
    for word in ("placeholder", "mask", "redact", "anonymi", "pseudonym"):
        assert word not in prompt.lower()
    assert "Treat every token as ordinary text." in prompt
