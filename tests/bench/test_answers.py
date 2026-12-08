"""The recorded answers the restore pass replays (#132): one JSON object per line."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from nona.bench.answers import (
    RECORDED_SYSTEM,
    Answer,
    AnswersError,
    answers_path,
    check_set,
    load_answers,
    main,
    merge,
    to_answer,
    write_answers,
)
from nona.bench.dataset import Conversation, Turn, dumps_jsonl, load_jsonl
from nona.bench.restoration import fingerprint, last_request
from nona.bench.systems.proxy import ProxySystem, bench_config
from nona.config import build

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


def test_another_answer_set_lives_in_its_own_folder() -> None:
    assert answers_path(Path("bench/data"), "dev", "qwen2.5-0.5b") == Path(
        "bench/data/answers/qwen2.5-0.5b/dev.jsonl"
    )
    assert answers_path(Path("bench/data"), "dev", "default") == Path("bench/data/answers/dev.jsonl")


@pytest.mark.parametrize(
    "name",
    [
        "",
        "..",
        "../x",
        "a/b",
        "a\\b",
        ".hidden",
        "Qwen",
        "-x",
        "x" * 65,
        "q\n",
        "q.",
        "q..",
        "dev.jsonl",
        "prompt.md",
    ],
)
def test_a_bad_set_name_is_refused(name: str) -> None:
    with pytest.raises(AnswersError):
        check_set(name)
    with pytest.raises(AnswersError):
        answers_path(Path("bench/data"), "dev", name)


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


def test_blank_lines_are_skipped_and_errors_keep_the_file_line(tmp_path: Path) -> None:
    other = json.dumps({**LINE, "id": "dev-0002"})
    path = _write(tmp_path / "dev.jsonl", "", json.dumps(LINE), "   ", "\t", other, "")
    assert sorted(load_answers(path)) == ["dev-0001", "dev-0002"]
    _write(path, json.dumps(LINE), "", " ", "not json")
    with pytest.raises(AnswersError, match=r":4: not JSON"):
        load_answers(path)


ROOT = Path(__file__).resolve().parents[2]
SYSTEM = ProxySystem(build(bench_config("disabled")), name="nona-ner")
BASE = load_jsonl(ROOT / "bench" / "data" / "dev.jsonl")[0]


def _conv(cid: str, *turns: tuple[str, str]) -> Conversation:
    return dataclasses.replace(BASE, id=cid, entities=(), turns=tuple(Turn(r, t, (), ()) for r, t in turns))


A = _conv("c-1", ("user", "Bonjour"), ("assistant", "Salut"))  # ends with an assistant turn
B = _conv("c-2", ("user", "Hello"))
C = _conv("c-3", ("assistant", "Hi"))  # no user turn: no request
RAW = "Écris à jean.test@example.org"
D = _conv("c-5", ("user", RAW))  # the regex layer masks the e-mail


def _print(c: Conversation) -> str:
    request = last_request(c)
    assert request is not None
    return fingerprint(SYSTEM.exchange(request).messages)


def _answer(c: Conversation, text: str = "Ok.", print_: str | None = None) -> Answer:
    return Answer(c.id, print_ or _print(c), RECORDED_SYSTEM, text, "a")


def test_export_uses_the_last_user_ended_request() -> None:
    (item,) = to_answer(SYSTEM, [A, C], {})
    assert item["id"] == "c-1"
    assert [m["role"] for m in item["messages"]] == ["user"]
    assert item["fingerprint"] == fingerprint(item["messages"])


def test_export_sends_and_fingerprints_the_anonymized_request() -> None:
    (item,) = to_answer(SYSTEM, [D], {})
    assert "jean.test@example.org" not in json.dumps(item["messages"])
    assert "EMAIL_1" in item["messages"][0]["content"]
    assert item["fingerprint"] == fingerprint(item["messages"])
    assert item["fingerprint"] != fingerprint([{"role": "user", "content": RAW}])


def test_import_checks_the_anonymized_fingerprint() -> None:
    raw = fingerprint([{"role": "user", "content": RAW}])
    with pytest.raises(AnswersError, match="c-5"):
        merge(SYSTEM, [D], {}, [{"id": "c-5", "fingerprint": raw, "answer": "Ok."}], "x")
    merged = merge(SYSTEM, [D], {}, [{"id": "c-5", "fingerprint": _print(D), "answer": "Ok."}], "x")
    assert merged["c-5"].fingerprint == _print(D)


def test_an_unknown_id_is_quoted_and_cut() -> None:
    long_id = "x" * 100
    with pytest.raises(AnswersError) as raised:
        merge(SYSTEM, [B], {}, [{"id": long_id, "fingerprint": "f", "answer": "Ok."}], "x")
    assert str(raised.value) == f"{'x' * 40!r}: unknown id"


def test_export_skips_current_answers_only() -> None:
    stale = _answer(A, print_="0" * 64)
    current = _answer(B)
    d = _conv("c-4", ("user", "Merci"))
    todo = to_answer(SYSTEM, [A, B, d], {"c-1": stale, "c-2": current})
    assert [i["id"] for i in todo] == ["c-1", "c-4"]


def test_import_merges_and_sorts(tmp_path: Path) -> None:
    old = _answer(B, "Old.")
    new = [
        {"id": "c-2", "fingerprint": _print(B), "answer": "New."},
        {"id": "c-1", "fingerprint": _print(A), "answer": "Là."},
    ]
    merged = merge(SYSTEM, [A, B], {"c-2": old}, new, "me")
    assert merged["c-2"].answer == "New."
    assert merged["c-2"].author == "me"
    path = tmp_path / "dev.jsonl"
    write_answers(path, merged)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["c-1", "c-2"]
    assert all(list(r) == ["id", "fingerprint", "system", "answer", "author"] for r in rows)
    assert "Là." in path.read_text(encoding="utf-8")  # not escaped
    assert list(tmp_path.iterdir()) == [path]


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "dev.jsonl").write_text(dumps_jsonl([A, B, C]), encoding="utf-8")
    monkeypatch.setattr("nona.bench.answers._recording_system", lambda: SYSTEM)
    return data


def test_import_refuses_a_stale_fingerprint(
    small: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = {"id": "c-1", "fingerprint": _print(A), "answer": "Fine."}
    f = _write(
        tmp_path / "in.jsonl",
        json.dumps(good),
        json.dumps({"id": "c-2", "fingerprint": "0" * 64, "answer": "SECRET-TEXT"}),
    )
    target = small / "answers" / "dev.jsonl"
    target.parent.mkdir()
    target.write_text("", encoding="utf-8")
    assert main(["import", str(f), "--author", "x", "--data", str(small)]) == 1
    err = capsys.readouterr().err
    assert "c-2" in err
    assert "SECRET-TEXT" not in err
    assert target.read_text(encoding="utf-8") == ""


def test_import_refuses_unknown_id_empty_answer_and_duplicates() -> None:
    good = {"id": "c-2", "fingerprint": _print(B), "answer": "Ok."}
    new = [
        {**good, "id": "nope"},
        {"id": "c-3", "fingerprint": "x", "answer": "Ok."},
        {**good, "answer": "  "},
        {**good, "answer": "Fine."},
        {**good},
    ]
    with pytest.raises(AnswersError) as raised:
        merge(SYSTEM, [A, B, C], {}, new, "x")
    message = str(raised.value)
    for needle in ("nope", "c-3", "c-2: the answer", "c-2: given twice"):
        assert needle in message
    assert "Fine." not in message


def test_cli_round_trip(small: Path, tmp_path: Path) -> None:
    out = tmp_path / "todo.jsonl"
    assert main(["export", "--out", str(out), "--data", str(small)]) == 0
    items = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [i["id"] for i in items] == ["c-1", "c-2"]
    done = tmp_path / "done.jsonl"
    done.write_text(
        "".join(
            json.dumps({"id": i["id"], "fingerprint": i["fingerprint"], "answer": "Ok."}) + "\n"
            for i in items
        ),
        encoding="utf-8",
    )
    assert main(["import", str(done), "--author", "agent", "--data", str(small)]) == 0
    assert main(["export", "--out", str(out), "--data", str(small)]) == 0
    assert out.read_text(encoding="utf-8") == ""
    assert sorted(load_answers(small / "answers" / "dev.jsonl")) == ["c-1", "c-2"]


def test_export_needs_an_existing_folder(
    small: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["export", "--out", str(tmp_path / "no" / "x.jsonl"), "--data", str(small)]) == 1
    assert "error:" in capsys.readouterr().err


def test_a_model_that_can_not_load_is_an_error_line(
    small: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from nona.models import ModelError

    def broken() -> None:
        raise ModelError("no model here")

    monkeypatch.setattr("nona.bench.answers._recording_system", broken)
    out = tmp_path / "todo.jsonl"
    assert main(["export", "--out", str(out), "--data", str(small)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: no model here")
    assert "Traceback" not in err
    assert not out.exists()


@pytest.mark.parametrize("command", ["export", "import"])
def test_the_frozen_split_is_refused_and_nothing_is_written(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "test.jsonl").write_text(dumps_jsonl([A, B]), encoding="utf-8")
    (data / "test.sha256").write_text(f"{'0' * 64}  bench/data/test.jsonl\n", encoding="utf-8")

    def never() -> None:
        raise AssertionError("the recording system must not be built for the frozen split")

    monkeypatch.setattr("nona.bench.answers._recording_system", never)
    out = tmp_path / "todo.jsonl"
    given = _write(tmp_path / "in.jsonl", json.dumps({"id": "c-1", "fingerprint": "f", "answer": "Ok."}))
    args = ["export", "--out", str(out)] if command == "export" else ["import", str(given), "--author", "x"]
    assert main([*args, "--split", "test", "--data", str(data)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "frozen" in err
    assert "S7" in err
    assert not out.exists()
    assert not (data / "answers").exists()


def test_a_set_round_trip_leaves_the_default_answers_alone(small: Path, tmp_path: Path) -> None:
    out = tmp_path / "todo.jsonl"
    assert main(["export", "--out", str(out), "--data", str(small), "--set", "q"]) == 0
    items = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    done = _write(
        tmp_path / "done.jsonl",
        *(json.dumps({"id": i["id"], "fingerprint": i["fingerprint"], "answer": "Ok."}) for i in items),
    )
    assert main(["import", str(done), "--author", "model", "--data", str(small), "--set", "q"]) == 0
    assert sorted(load_answers(small / "answers" / "q" / "dev.jsonl")) == ["c-1", "c-2"]
    assert not (small / "answers" / "dev.jsonl").exists()
    assert main(["export", "--out", str(out), "--data", str(small), "--set", "q"]) == 0
    assert out.read_text(encoding="utf-8") == ""
    assert main(["export", "--out", str(out), "--data", str(small)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("command", ["export", "import"])
def test_a_bad_set_name_is_an_error_line(
    command: str, small: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    given = _write(tmp_path / "in.jsonl", json.dumps({"id": "c-1", "fingerprint": "f", "answer": "Ok."}))
    if command == "export":
        args = ["export", "--out", str(tmp_path / "o.jsonl")]
    else:
        args = ["import", str(given), "--author", "x"]
    assert main([*args, "--data", str(small), "--set", "../up"]) == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert not (small / "up").exists()


@pytest.mark.parametrize("answer_set", ["default", "qwen2.5-0.5b"])
def test_each_committed_set_answers_every_dev_request_once(answer_set: str) -> None:
    """The files only: whether they are current needs the NER model (`nona bench --systems nona-ner`)."""
    data = ROOT / "bench" / "data"
    answers = load_answers(answers_path(data, "dev", answer_set))
    asked = [c.id for c in load_jsonl(data / "dev.jsonl") if last_request(c) is not None]
    assert sorted(answers) == sorted(asked)
    assert {a.system for a in answers.values()} == {RECORDED_SYSTEM}
    assert all(a.answer.strip() for a in answers.values())


@pytest.fixture
def frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `test` split with a hash file beside it: frozen, as `bench/data/test.jsonl` is."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "test.jsonl").write_text(dumps_jsonl([A, B, C]), encoding="utf-8")
    (data / "test.sha256").write_text(f"{'0' * 64}  bench/data/test.jsonl\n", encoding="utf-8")
    monkeypatch.setattr("nona.bench.answers._recording_system", lambda: SYSTEM)
    return data


def test_published_exports_the_frozen_split(frozen: Path, tmp_path: Path) -> None:
    out = tmp_path / "todo.jsonl"
    assert main(["export", "--out", str(out), "--split", "test", "--published", "--data", str(frozen)]) == 0
    assert [json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()] == ["c-1", "c-2"]


def test_published_imports_into_the_frozen_split(frozen: Path, tmp_path: Path) -> None:
    done = _write(
        tmp_path / "done.jsonl", json.dumps({"id": "c-2", "fingerprint": _print(B), "answer": "Ok."})
    )
    argv = ["import", str(done), "--author", "agent", "--split", "test", "--published", "--data", str(frozen)]
    assert main(argv) == 0
    assert sorted(load_answers(frozen / "answers" / "test.jsonl")) == ["c-2"]
