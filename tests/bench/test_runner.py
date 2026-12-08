from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from nona.bench import runner
from nona.bench.dataset import Conversation, dumps_jsonl, load_jsonl, parse_conversation
from nona.bench.metrics import Rate
from nona.bench.restoration import Restoration
from nona.bench.runner import Run, causal_payloads, format_table, run, summary
from nona.bench.systems import IdentitySystem, NonaSystem
from nona.cli import is_frozen, main
from nona.core import Entity, EntityType, Nona

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "bench" / "data" / "dev.jsonl"
FIXTURE = Path(__file__).parent / "fixtures" / "authoring.jsonl"


# --------------------------------------------------------------------------- the committed dev split


def test_dev_split_is_valid_and_canonical() -> None:
    assert dumps_jsonl(load_jsonl(DEV)) == DEV.read_text(encoding="utf-8")


def test_dev_split_meets_the_v0_shape() -> None:
    """Build plan S1: ~80 conversations in FR, EN and Arabizi, with no-PII controls."""
    convs = load_jsonl(DEV)
    assert len(convs) >= 80
    languages = {lang for c in convs for lang in c.languages}
    assert {"fr", "en", "aeb-Latn"} <= languages
    assert sum("no-pii" in c.tags for c in convs) >= 0.10 * len(convs)
    assert all(c.id.startswith("dev-") for c in convs)


def test_identity_leaks_100_percent_on_dev() -> None:
    """The S1 exit criterion: the control system leaks everything, so the metrics can see a leak."""
    report = run(IdentitySystem(), "dev", DEV).report
    assert report.headline == Rate(report.headline.total, report.headline.total)
    assert report.headline.total > 0
    assert report.masked_tokens.hits == 0


# --------------------------------------------------------------------------- summary and CLI


def test_summary_is_deterministic() -> None:
    assert summary(run(IdentitySystem(), "x", FIXTURE)) == summary(run(IdentitySystem(), "x", FIXTURE))


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    shutil.copy(FIXTURE, tmp_path / "mini.jsonl")
    return tmp_path


def test_bench_prints_a_table_and_writes_results(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results"
    assert (
        main(
            ["bench", "--systems", "identity", "--split", "mini", "--data", str(data_dir), "--out", str(out)]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "Leak rate, direct identifiers   100.0% (9/9)" in printed
    assert "aeb-Arab" in printed

    result = json.loads((out / "mini-identity.json").read_text(encoding="utf-8"))
    assert result["system"] == "identity"
    assert result["leak_rate"] == {"rate": 1.0, "hits": 9, "total": 9}
    assert result["leak_rate_by_language_and_type"]["fr"]["PERSON"]["total"] == 4
    raw = (out / "raw" / "mini-identity.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw) == result["dataset"]["mentions"]
    assert {json.loads(line)["outcome"] for line in raw} == {"leaked"}


RESTORATION = Restoration(
    failures=Rate(2, 40),
    restorable_spelling=1,
    other_spelling=1,
    unknown=3,
    mismatches=(),
    used=20,
    recorded=25,
    conversations=30,
    stale=("dev-0004",),
    authors=("agent a", "agent b"),
)


def _with(restoration: Restoration | None) -> Run:
    return dataclasses.replace(run(IdentitySystem(), "x", FIXTURE), restoration=restoration)


def test_summary_restoration_is_null_off_the_wire() -> None:
    assert summary(run(IdentitySystem(), "dev", DEV))["restoration"] is None


def test_summary_restoration_shape() -> None:
    restoration = dataclasses.replace(RESTORATION, mismatches=("dev-0007",))
    assert summary(_with(restoration))["restoration"] == {
        "failure_rate": {"rate": 0.05, "hits": 2, "total": 40},
        "misses": {"restorable_spelling": 1, "other_spelling": 1},
        "unknown_placeholders": 3,
        "stream_mismatches": ["dev-0007"],
        "coverage": {"used": 20, "recorded": 25, "conversations": 30, "stale": ["dev-0004"]},
        "answers_by": ["agent a", "agent b"],
        "answer_set": "default",
    }


def test_table_prints_restoration_or_na() -> None:
    assert "Restoration failure rate        n/a" in format_table(run(IdentitySystem(), "x", FIXTURE))
    table = format_table(_with(RESTORATION))
    assert "Restoration failure rate        5.0% (2/40)" in table
    assert "  restorable spelling / other   1 / 1" in table
    assert "Unknown placeholders            3" in table
    assert "Answers used                    20/25 of 30, by agent a, agent b" in table
    assert "Answer set                      default" in table
    assert "Stale answers: dev-0004" in table
    assert "STREAM MISMATCH" not in table
    mismatched = format_table(_with(dataclasses.replace(RESTORATION, mismatches=("dev-0007", "dev-0009"))))
    assert "STREAM MISMATCH in 2 conversations: dev-0007, dev-0009" in mismatched


def test_table_says_when_there_is_nothing_to_rate() -> None:
    empty = Restoration(Rate(0, 0), 0, 0, 0, (), 0, 0, 30, (), ())
    table = format_table(_with(empty))
    assert "Restoration failure rate        — (no answers)" in table
    assert "Answers used                    0/0 of 30\n" in table
    assert "Stale answers" not in table
    no_placeholder = format_table(_with(dataclasses.replace(empty, used=1, recorded=1, authors=("a",))))
    assert "Restoration failure rate        — (no placeholders written)" in no_placeholder
    all_stale = format_table(_with(dataclasses.replace(empty, recorded=3, stale=("dev-0001",))))
    assert "Restoration failure rate        — (no current answers)" in all_stale


def test_bench_cli_exits_1_on_a_stream_mismatch(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mismatch is a bug: printed loudly, exit 1, but only once every system ran and wrote its outputs."""
    broken = dataclasses.replace(RESTORATION, mismatches=("dev-0001",))
    monkeypatch.setattr("nona.bench.runner.restore_pass", lambda *_: broken)
    out = tmp_path / "results"
    args = [
        "bench",
        "--systems",
        "nona,identity",
        "--split",
        "mini",
        "--data",
        str(data_dir),
        "--out",
        str(out),
    ]
    assert main(args) == 1
    captured = capsys.readouterr()
    assert "STREAM MISMATCH in 1 conversations: dev-0001" in captured.err
    assert "system=identity" in captured.out
    assert (out / "mini-nona.json").is_file()
    assert (out / "mini-identity.json").is_file()


def test_bench_cli_reads_the_answers_beside_the_split(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (data_dir / "answers").mkdir()
    (data_dir / "answers" / "mini.jsonl").write_text("not json\n", encoding="utf-8")
    args = ["bench", "--systems", "nona", "--split", "mini", "--data", str(data_dir), "--out", str(tmp_path)]
    assert main(args) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "mini.jsonl:1" in err


def test_bench_cli_loads_the_answers_only_for_a_system_on_the_wire(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (data_dir / "answers").mkdir()
    (data_dir / "answers" / "mini.jsonl").write_text("not json\n", encoding="utf-8")
    out = tmp_path / "results"
    args = ["bench", "--split", "mini", "--data", str(data_dir), "--out", str(out)]
    assert main([*args, "--systems", "identity"]) == 0
    assert (out / "mini-identity.json").is_file()
    capsys.readouterr()
    assert main([*args, "--systems", "nona"]) == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert not (out / "mini-nona.json").exists()


def test_bench_rejects_unknown_systems(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["bench", "--systems", "identity,nope"])
    assert exit_info.value.code == 2
    assert "unknown system(s) ['nope']" in capsys.readouterr().err


def test_bench_reports_a_missing_split(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "--split", "nope", "--data", str(tmp_path)]) == 1
    assert "no dataset file" in capsys.readouterr().err


@pytest.mark.parametrize("split", ["test", "./test", "../data/test"])
def test_bench_refuses_the_frozen_split_without_published(
    split: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#75: `test` is never used for tuning, so a run on it has to say it is the published one, however the
    path is written."""
    with pytest.raises(SystemExit) as exit_info:
        main(["bench", "--split", split, "--data", str(ROOT / "bench" / "data"), "--out", str(tmp_path)])
    assert exit_info.value.code == 2
    assert "the test split is frozen" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_the_committed_test_split_is_the_frozen_one() -> None:
    assert is_frozen(ROOT / "bench" / "data" / "test.jsonl")
    assert not is_frozen(DEV)


@pytest.fixture
def frozen_mini(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The `mini` fixture stands for the frozen split, so the flag is tested without scoring the real one."""
    digest = hashlib.sha256((data_dir / "mini.jsonl").read_bytes()).hexdigest()
    elsewhere = tmp_path / "elsewhere"  # not beside it: recognized by its bytes, as a copy would be
    elsewhere.mkdir()
    (elsewhere / "test.sha256").write_text(f"{digest}  bench/data/test.jsonl\n", encoding="utf-8")
    monkeypatch.setattr("nona.cli.FROZEN_HASH", elsewhere / "test.sha256")
    monkeypatch.setattr("nona.cli.FROZEN_EXTRACTION_HASH", tmp_path / "missing.sha256")
    return data_dir


def test_bench_runs_the_frozen_split_only_when_published(
    frozen_mini: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results"
    args = ["bench", "--split", "mini", "--data", str(frozen_mini), "--out", str(out)]
    with pytest.raises(SystemExit) as exit_info:
        main(args)
    assert exit_info.value.code == 2
    assert "the test split is frozen" in capsys.readouterr().err
    assert main([*args, "--published"]) == 0
    assert (out / "mini-identity.json").is_file()


def test_the_file_a_hash_beside_it_names_is_frozen_whatever_its_bytes(tmp_path: Path) -> None:
    """Edited in place before `test.sha256` is, the split is still frozen; with no hash file, it isn't."""
    shutil.copy(FIXTURE, tmp_path / "test.jsonl")
    assert not is_frozen(tmp_path / "test.jsonl")
    (tmp_path / "test.sha256").write_text(f"{'0' * 64}  bench/data/test.jsonl\n", encoding="utf-8")
    assert is_frozen(tmp_path / "test.jsonl")
    (tmp_path / "test.sha256").write_text(f"{'A' * 64} *test.jsonl\n", encoding="utf-8")  # binary mode
    assert is_frozen(tmp_path / "test.jsonl")
    link = tmp_path / "link"
    link.mkdir()
    (link / "t.jsonl").symlink_to(tmp_path / "test.jsonl")
    assert is_frozen(link / "t.jsonl")
    shutil.copy(FIXTURE, tmp_path / "other.jsonl")
    assert not is_frozen(tmp_path / "other.jsonl")


@pytest.mark.parametrize("hash_file", [True, False], ids=["checkout", "no-hash-file"])
def test_bench_reports_an_unreadable_dataset(
    hash_file: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    if not hash_file:  # as in an install from a wheel: the dataset is first read by the run itself
        monkeypatch.setattr("nona.cli.FROZEN_HASH", tmp_path / "missing.sha256")
        monkeypatch.setattr("nona.cli.FROZEN_EXTRACTION_HASH", tmp_path / "missing.sha256")
    dataset = tmp_path / "x.jsonl"
    shutil.copy(FIXTURE, dataset)
    dataset.chmod(0)
    try:
        if os.access(dataset, os.R_OK):
            pytest.skip("running as root: every file is readable")
        assert main(["bench", "--split", "x", "--data", str(tmp_path)]) == 1
        assert "Permission denied" in capsys.readouterr().err
    finally:
        dataset.chmod(0o644)


def test_another_test_file_is_not_frozen(tmp_path: Path) -> None:
    """A `test.jsonl` of one's own, with no hash file beside it, runs without the flag."""
    shutil.copy(FIXTURE, tmp_path / "test.jsonl")
    out = tmp_path / "results"
    assert main(["bench", "--split", "test", "--data", str(tmp_path), "--out", str(out)]) == 0


def test_bench_reports_an_invalid_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "bad.jsonl").write_text('{"id": "x"}\n', encoding="utf-8")
    assert main(["bench", "--split", "bad", "--data", str(tmp_path), "--out", str(tmp_path / "r")]) == 1
    assert "missing field" in capsys.readouterr().err


def test_bench_passes_the_recorded_answers_into_the_run(data_dir: Path, tmp_path: Path) -> None:
    from nona.bench.answers import Answer, answers_path, write_answers
    from nona.bench.restoration import fingerprint, last_request
    from nona.bench.systems.proxy import ProxySystem, bench_config
    from nona.config import build

    system = ProxySystem(build(bench_config("disabled")), name="nona")
    conversation = next(c for c in load_jsonl(data_dir / "mini.jsonl") if last_request(c) is not None)
    request = last_request(conversation)
    assert request is not None
    digest = fingerprint(system.exchange(request).messages)
    answer = Answer(conversation.id, digest, "nona", "Merci, c'est noté.", "tester")
    answers_path(data_dir, "mini").parent.mkdir()
    write_answers(answers_path(data_dir, "mini"), {conversation.id: answer})
    out = tmp_path / "results"
    args = ["bench", "--systems", "nona", "--split", "mini", "--data", str(data_dir), "--out", str(out)]
    assert main(args) == 0
    coverage = json.loads((out / "mini-nona.json").read_text(encoding="utf-8"))["restoration"]["coverage"]
    assert coverage["recorded"] == 1
    assert coverage["used"] == 1


def _record(data_dir: Path, answer_set: str, text: str) -> None:
    from nona.bench.answers import Answer, answers_path, write_answers
    from nona.bench.restoration import fingerprint, last_request
    from nona.bench.systems.proxy import ProxySystem, bench_config
    from nona.config import build

    system = ProxySystem(build(bench_config("disabled")), name="nona")
    conversation = next(c for c in load_jsonl(data_dir / "mini.jsonl") if last_request(c) is not None)
    request = last_request(conversation)
    assert request is not None
    digest = fingerprint(system.exchange(request).messages)
    path = answers_path(data_dir, "mini", answer_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_answers(path, {conversation.id: Answer(conversation.id, digest, "nona", text, answer_set)})


def test_bench_replays_the_answer_set_it_is_given(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _record(data_dir, "default", "Merci, c'est noté.")
    _record(data_dir, "q", "D'accord.")
    out = tmp_path / "results"
    args = ["bench", "--split", "mini", "--data", str(data_dir), "--out", str(out)]
    assert main([*args, "--systems", "nona,identity", "--answers", "q"]) == 0
    assert "Answer set                      q" in capsys.readouterr().out
    restoration = json.loads((out / "mini-nona.q.json").read_text(encoding="utf-8"))["restoration"]
    assert restoration["answer_set"] == "q"
    assert restoration["answers_by"] == ["q"]
    assert not (out / "mini-nona.json").exists()
    assert (out / "mini-identity.json").is_file()  # off the wire: no answers, so no set in its name
    assert (out / "raw" / "mini-nona.q.jsonl").is_file()
    assert main([*args, "--systems", "nona"]) == 0
    default = json.loads((out / "mini-nona.json").read_text(encoding="utf-8"))["restoration"]
    assert default["answer_set"] == "default"
    assert default["answers_by"] == ["default"]


def test_bench_refuses_a_bad_answer_set_name(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["bench", "--systems", "nona", "--split", "mini", "--data", str(data_dir), "--out", str(tmp_path)]
    with pytest.raises(SystemExit) as exit_info:
        main([*args, "--answers", "../up"])
    assert exit_info.value.code == 2
    assert "argument --answers: " in capsys.readouterr().err


def test_a_set_with_no_file_for_the_split_is_an_error_not_an_empty_run(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _record(data_dir, "q", "D'accord.")
    out = tmp_path / "results"
    args = ["bench", "--systems", "nona", "--split", "mini", "--data", str(data_dir), "--out", str(out)]
    assert main([*args, "--answers", "q.5"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "q.5" in err
    assert not out.exists()
    assert main(args) == 0  # the default set may be missing: the run says "no answers"
    off_wire = [
        "bench",
        "--systems",
        "identity",
        "--split",
        "mini",
        "--data",
        str(data_dir),
        "--out",
        str(out),
    ]
    assert main([*off_wire, "--answers", "q.5"]) == 0  # no system replays answers


# --------------------------------------------------------------------------- the nona system (S2)

STRUCTURED = {"EMAIL", "PHONE", "IBAN", "RIB", "CARD", "IP_ADDRESS", "NATIONAL_ID"}


def test_nona_leaks_no_structured_value_on_dev() -> None:
    """S2 exit criterion: the structured leak rate on dev drops from 100% to 0%."""
    report = run(NonaSystem(), "dev", DEV).report
    structured = [m for m in report.mentions if m.type.value in STRUCTURED]
    assert structured
    # Partial leaks remain possible: `bilel.me@…` is masked, but the unmasked name `Bilel` matches it.
    assert [m.text for m in structured if m.outcome.value == "leaked"] == []


def test_nona_over_masks_little_on_dev() -> None:
    report = run(NonaSystem(), "dev", DEV).report
    tokens = report.masked_tokens.value
    assert tokens is not None
    assert tokens < 0.01


def test_bench_runs_several_systems(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results"
    args = [
        "bench",
        "--systems",
        "identity,nona",
        "--split",
        "mini",
        "--data",
        str(data_dir),
        "--out",
        str(out),
    ]
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "system=identity" in printed
    assert "system=nona" in printed
    assert (out / "mini-nona.json").is_file()


def test_nona_links_people_consistently_on_dev() -> None:
    """ADR-0004: on the mentions Nona masks, no two people share a placeholder and no one gets two."""
    r = run(NonaSystem(), "dev", DEV)
    people = r.report.linking((EntityType.PERSON,))
    assert people.placed.hits > 0
    assert people.wrong_merge.hits == 0
    assert people.wrong_split.hits == 0
    linking = summary(r)["linking"]
    assert set(linking) == {"all", "PERSON"}
    assert set(linking["PERSON"]) == {
        "mentions_with_placeholder", "partly_leaking", "wrong_merge", "wrong_split", "ambiguity",
    }  # fmt: skip


def _touching(
    entities: tuple[Entity, ...], start: int, end: int, etype: EntityType
) -> list[tuple[str, str | None]]:
    return [
        (e.placeholder, e.owner)
        for e in entities
        if e.type is etype and any(s.start < end and start < s.end for s in e.mentions)
    ]


def test_nona_never_gives_an_email_the_wrong_owner_on_dev() -> None:
    """Deep dive B, step 6: owners are conservative. Checked against the gold `owner` of each email."""
    correct = 0
    nona = Nona()  # the owner is metadata, not in the payload the bench sees, so this calls Nona directly
    for conv in load_jsonl(DEV):
        result = nona.anonymize_messages([t.text for t in conv.turns])
        people: dict[str, set[str]] = {}
        for i, turn in enumerate(conv.turns):
            for m in turn.mentions:
                for placeholder, _ in _touching(
                    result.messages[i].entities, m.start, m.end, EntityType.PERSON
                ):
                    people.setdefault(m.entity, set()).add(placeholder)
        for i, turn in enumerate(conv.turns):
            for m in turn.mentions:
                gold = conv.entity(m.entity)
                for _, owner in _touching(result.messages[i].entities, m.start, m.end, EntityType.EMAIL):
                    if owner is None:
                        continue
                    assert gold.owner is not None, (conv.id, m.text)
                    assert owner in people.get(gold.owner, set()), (conv.id, m.text, owner)
                    correct += 1
    assert correct >= 8


# --------------------------------------------------------------------------- harness validity (#58)


def test_a_system_that_looks_ahead_gains_nothing() -> None:
    """Turn `i` is computed from turns `0..i` only (ADR-0004): a system that masks `Sami` because a *later*
    turn says it's a name can't use that for the earlier turn."""

    class LooksAhead:
        name = "looks-ahead"

        def payloads(self, conversation: Conversation) -> list[str]:
            told = any("NAME:" in t.text for t in conversation.turns)
            return [t.text.replace("Sami", "PERSON_1") if told else t.text for t in conversation.turns]

    conv = parse_conversation(
        {
            "id": "c", "languages": ["fr"], "source": "handwritten", "tags": [],
            "entities": [{"id": "e1", "type": "PERSON", "value": "Sami"}],
            "turns": [
                {"role": "user", "text": "Sami arrive.",
                 "mentions": [{"text": "Sami", "entity": "e1", "start": 0, "end": 4}]},
                {"role": "user", "text": "NAME: Sami",
                 "mentions": [{"text": "Sami", "entity": "e1", "start": 6, "end": 10}]},
            ],
        }
    )  # fmt: skip
    assert LooksAhead().payloads(conv)[0] == "PERSON_1 arrive."  # what it would send with hindsight
    assert causal_payloads(LooksAhead(), conv) == ["Sami arrive.", "NAME: PERSON_1"]


def test_the_summary_does_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    r = run(IdentitySystem(), "dev", DEV)
    s = summary(r)
    assert s["dataset"]["path"] == "bench/data/dev.jsonl"
    assert s["python"].count(".") == 1  # major.minor only


def test_bench_lets_go_of_each_system_before_building_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A baseline can hold a model or a worker process (#146): two at once is the peak memory of both."""
    import weakref

    from nona.bench import systems

    built: list[weakref.ref[IdentitySystem]] = []

    def make(_: systems.Builds) -> IdentitySystem:
        assert all(ref() is None for ref in built), "the previous system is still alive"
        system = IdentitySystem()
        built.append(weakref.ref(system))
        return system

    monkeypatch.setitem(systems.SYSTEMS, "first", make)
    monkeypatch.setitem(systems.SYSTEMS, "second", make)
    args = ["bench", "--systems", "first,second", "--data", str(FIXTURE.parent), "--split", FIXTURE.stem]
    assert main([*args, "--out", str(tmp_path)]) == 0
    assert len(built) == 2


def test_a_hash_file_can_freeze_a_pair(tmp_path: Path) -> None:
    """The extraction test split (#155) freezes its conversations and their gold with one `test.sha256`."""
    (tmp_path / "test.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "test.gold.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "dev.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "test.sha256").write_text(
        f"{'a' * 64}  bench/x/test.jsonl\n{'b' * 64}  bench/x/test.gold.jsonl\n", encoding="utf-8"
    )
    assert is_frozen(tmp_path / "test.jsonl")
    assert is_frozen(tmp_path / "test.gold.jsonl")
    assert not is_frozen(tmp_path / "dev.jsonl")


def test_a_copy_of_any_listed_file_is_frozen(tmp_path: Path) -> None:
    (tmp_path / "frozen").mkdir()
    gold = b'{"id": "x"}\n'
    digest = hashlib.sha256(gold).hexdigest()
    (tmp_path / "frozen" / "test.sha256").write_text(f"{'a' * 64}  test.jsonl\n{digest}  test.gold.jsonl\n")
    (tmp_path / "frozen" / "elsewhere.jsonl").write_bytes(gold)
    assert is_frozen(tmp_path / "frozen" / "elsewhere.jsonl")


# --------------------------------------------------------------------------- what each system ran (#152)


class _Described(IdentitySystem):
    def versions(self) -> dict[str, str]:
        return {"model": "org/m@abc123", "lib": "1.2.3"}


def test_a_run_records_what_the_system_ran() -> None:
    """NFR-11: a number without the model revision and library versions behind it can't be reproduced."""
    result = run(_Described(), "authoring", FIXTURE)
    assert result.versions == {"model": "org/m@abc123", "lib": "1.2.3"}
    assert summary(result)["versions"] == {"model": "org/m@abc123", "lib": "1.2.3"}
    assert "ran with: lib=1.2.3, model=org/m@abc123" in format_table(result)


def test_the_versions_line_is_in_the_footer() -> None:
    """04 §F: model revisions and the dataset hash go in the table footer (NFR-11)."""
    lines = format_table(run(_Described(), "authoring", FIXTURE)).splitlines()
    assert lines[-1].startswith("ran with: ")


def test_the_commit_is_head_and_says_whether_the_code_had_changes() -> None:
    """`nona_version` is the same for every commit: the commit says which code produced a number."""
    import subprocess

    head = subprocess.run(  # noqa: S603
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert runner.checkout_commit() in {head, f"{head}+dirty"}


def _fake_git(
    monkeypatch: pytest.MonkeyPatch, *, toplevel: Path, status: str = "", error: Exception | None = None
) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []

    def git(*args: str) -> str:
        calls.append(args)
        if error is not None:
            raise error
        if args == ("rev-parse", "--show-toplevel"):
            return f"{toplevel}\n"
        if args == ("rev-parse", "HEAD"):
            return "abc\n"
        if args[0] == "status":
            return status
        raise AssertionError(args)

    monkeypatch.setattr(runner, "_git", git)
    return calls


@pytest.mark.parametrize(("status", "expected"), [("", "abc"), ("?? src/nona/new_rule.py\n", "abc+dirty")])
def test_a_change_to_the_code_or_the_data_marks_the_commit_dirty(
    status: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Untracked files count (a new module wired in but not committed); results/ doesn't (the bench writes
    there)."""
    calls = _fake_git(monkeypatch, toplevel=runner.REPO_ROOT, status=status)
    assert runner.checkout_commit() == expected
    (status_call,) = [c for c in calls if c[0] == "status"]
    assert "--untracked-files=no" not in status_call
    assert status_call[-3:] == ("--", "src", "bench")


def test_outside_a_checkout_of_this_repository_there_is_no_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    _fake_git(monkeypatch, toplevel=tmp_path)
    assert runner.checkout_commit() is None  # another repository's checkout
    _fake_git(monkeypatch, toplevel=tmp_path, error=subprocess.CalledProcessError(128, "git"))
    assert runner.checkout_commit() is None  # not a checkout
    _fake_git(monkeypatch, toplevel=tmp_path, error=FileNotFoundError("git"))
    assert runner.checkout_commit() is None  # no git


def test_bench_reads_the_commit_once_before_any_system_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Later in the run the bench has written results, and a long run gives time to switch branches."""
    from nona.bench import systems

    reads: list[int] = []
    built: list[str] = []

    def commit() -> str:
        reads.append(len(built))
        return "abc"

    def make(_: systems.Builds) -> IdentitySystem:
        built.append("x")
        return IdentitySystem()

    monkeypatch.setattr(runner, "checkout_commit", commit)
    monkeypatch.setitem(systems.SYSTEMS, "first", make)
    monkeypatch.setitem(systems.SYSTEMS, "second", make)
    args = ["bench", "--systems", "first,second", "--data", str(FIXTURE.parent), "--split", FIXTURE.stem]
    assert main([*args, "--out", str(tmp_path)]) == 0
    assert reads == [0]
    written = json.loads((tmp_path / f"{FIXTURE.stem}-identity.json").read_text(encoding="utf-8"))
    assert written["commit"] == "abc"


def test_a_library_run_runs_no_git() -> None:
    assert run(IdentitySystem(), "authoring", FIXTURE).commit is None


def test_a_system_with_nothing_beyond_nona_records_no_versions() -> None:
    result = run(IdentitySystem(), "authoring", FIXTURE)
    assert summary(result)["versions"] == {}
    assert "ran with" not in format_table(result)
