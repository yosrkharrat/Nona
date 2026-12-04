"""The recorded answers the restore pass replays (#132): one JSON object per line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nona.bench.answers import Answer, AnswersError, answers_path, load_answers

LINE = {
    "id": "dev-0001",
    "fingerprint": "f" * 64,
    "system": "nona-ner",
    "answer": "Merci PERSON_1.",
    "author": "a",
}


def _write(path: Path, *lines: str) -> Path:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def test_answers_live_beside_the_split() -> None:
    assert answers_path(Path("bench/data"), "dev") == Path("bench/data/answers/dev.jsonl")


def test_a_missing_file_is_no_answers(tmp_path: Path) -> None:
    assert load_answers(tmp_path / "nope.jsonl") == {}


def test_answers_load_by_id(tmp_path: Path) -> None:
    other = {**LINE, "id": "dev-0002", "answer": "D'accord."}
    path = _write(tmp_path / "dev.jsonl", json.dumps(LINE, ensure_ascii=False), json.dumps(other))
    assert load_answers(path) == {
        "dev-0001": Answer("dev-0001", "f" * 64, "nona-ner", "Merci PERSON_1.", "a"),
        "dev-0002": Answer("dev-0002", "f" * 64, "nona-ner", "D'accord.", "a"),
    }


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[1, 2]",
        json.dumps({k: v for k, v in LINE.items() if k != "author"}),
        json.dumps({**LINE, "answer": 3}),
        json.dumps(LINE),  # a duplicate of line 1
    ],
)
def test_a_bad_line_is_refused_with_its_number(tmp_path: Path, bad: str) -> None:
    path = _write(tmp_path / "dev.jsonl", json.dumps(LINE), bad)
    with pytest.raises(AnswersError, match=r":2\b") as raised:
        load_answers(path)
    assert "PERSON_1" not in str(raised.value)  # never the answer's text
