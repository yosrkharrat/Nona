"""`python -m nona.bench.report` (#167, spec docs/superpowers/specs/2026-12-08-s7-report-design.md)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from nona.bench.report import (
    ROWS,
    ReportError,
    escape,
    interval_cell,
    load_run,
    loss_cell,
    main,
    rate_cell,
    render_headline,
    render_page,
    wilson,
    write_block,
)

COMMIT = "a" * 40
# The frozen split's own digests: a `test` run must be on exactly these files.
DATASET = "1a0347c981f2b8a21d3ceb0488b8a33dabbf8fe16e596d8d37fb13ad3d6d5f6f"
EXTRACTION_SHA = {
    "test.jsonl": "fbc3b44c9a569e7a2291703340eedd6b71715cd083d41200f1169cf51be5dd9f",
    "test.gold.jsonl": "7581cb12abc6f969e0800897f6362dc4429828c0c48372a5f8761f0c9bee7b3f",
}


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
        "sha256": dict(EXTRACTION_SHA),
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
            "k6_source": "pinned",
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


# --------------------------------------------------------------------------- rendering


def _table_rows(markdown: str) -> list[list[str]]:
    """The first table's body rows, split into cells."""
    lines = [line for line in markdown.splitlines() if line.startswith("|")]
    return [[c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]] for line in lines[2:]]


def _headline(tmp_path: Path) -> str:
    return render_headline(load_run(write_run(tmp_path / "r")))


def test_headline_rows_in_order(tmp_path: Path) -> None:
    rows = _table_rows(_headline(tmp_path))
    names = [r[0] for r in rows]
    assert names == [
        "No protection (raw)",
        "**Nona** (with NER, as shipped)",
        "Nona without NER",
        "Presidio (English, as shipped)",
        "Presidio (French, tuned)",
        "LLM Guard (defaults)",
    ]
    assert all(len(r) == 7 for r in rows)


def test_rate_cell_shows_counts() -> None:
    assert rate_cell({"rate": 0.0409, "hits": 21, "total": 514}) == "4.1% (21/514)"
    assert rate_cell({"rate": None, "hits": 0, "total": 0}) == "n/a (0/0)"
    assert rate_cell(None) == "n/a"


def test_wilson_interval() -> None:
    low, high = wilson(41, 487)
    assert (round(low, 4), round(high, 4)) == (0.0627, 0.1122)
    assert wilson(0, 50)[0] == 0.0
    assert 0.0 < wilson(0, 50)[1] < 0.08  # no leak seen is not no leak: the upper bound stays above zero
    assert wilson(50, 50)[1] == 1.0
    assert 0.92 < wilson(50, 50)[0] < 1.0


@pytest.mark.parametrize(("hits", "total"), [(0, 0), (3, 2), (-1, 5), (1, -5)])
def test_wilson_interval_needs_counts_that_make_a_rate(hits: int, total: int) -> None:
    with pytest.raises(ValueError, match="hits"):
        wilson(hits, total)


def test_interval_cell_adds_the_interval_to_the_counts() -> None:
    assert interval_cell({"rate": 0.084189, "hits": 41, "total": 487}) == "8.4% (41/487) [6.3, 11.2]"
    assert interval_cell({"rate": 1.0, "hits": 487, "total": 487}) == "100.0% (487/487) [99.2, 100.0]"
    assert interval_cell({"rate": None, "hits": 0, "total": 0}) == "n/a (0/0)"
    assert interval_cell(None) == "n/a"
    # counts that aren't whole numbers, make no rate, or not the rate shown: as they are, with no interval
    assert interval_cell({"rate": 0.5, "hits": "1", "total": 2}) == "50.0% (1/2)"
    assert interval_cell({"rate": 1.5, "hits": 3, "total": 2}) == "150.0% (3/2)"
    assert interval_cell({"rate": 0.5, "hits": True, "total": 2}) == "50.0% (True/2)"
    assert interval_cell({"rate": 0.5, "hits": 1, "total": 100}) == "50.0% (1/100)"
    assert interval_cell({"rate": None, "hits": 5, "total": 10}) == "n/a (5/10)"
    assert interval_cell({"hits": 5, "total": 10}) == "n/a (5/10)"
    assert interval_cell({"rate": 0.0, "hits": 0, "total": 10**400}) == f"0.0% (0/{10**400})"


def test_headline_leak_columns_carry_an_interval(tmp_path: Path) -> None:
    headline = _headline(tmp_path)
    header = [c.strip() for c in headline.split("\n\n")[1].splitlines()[0].split("|")[1:-1]]
    assert header[1] == "Leak rate [95% CI][^interval]"
    assert header[2] == "Held-out names [95% CI][^interval]"
    assert "\n[^interval]: " in headline
    raw, *others = _table_rows(headline)
    for cell in raw[1:3]:  # 100% by construction, not a sample
        assert re.fullmatch(r"\d+\.\d% \(\d+/\d+\)", cell), cell
    for row in others:
        for cell in row[1:3]:
            assert re.fullmatch(r"\d+\.\d% \(\d+/\d+\) \[\d+\.\d, \d+\.\d\]", cell), cell


def test_page_headline_carries_the_interval_note(tmp_path: Path) -> None:
    page = render_page(load_run(write_run(tmp_path / "r")))
    assert "Leak rate [95% CI][^interval]" in page
    assert "\n[^interval]: " in page


def test_loss_cell() -> None:
    assert loss_cell({"loss": 0.0667, "low": 0.0167, "high": 0.1333}) == "6.7 [1.7, 13.3]"
    assert loss_cell(None) == "n/a"


def test_utility_not_measured_for_nona_and_presidio(tmp_path: Path) -> None:
    rows = {r[0]: r for r in _table_rows(_headline(tmp_path))}
    assert rows["No protection (raw)"][4] == "baseline"
    assert rows["Nona without NER"][4].startswith("not measured")
    assert rows["Presidio (English, as shipped)"][4].startswith("not measured")
    assert rows["Presidio (French, tuned)"][4].startswith("100.0 [")


def test_overhead_from_one_client_run(tmp_path: Path) -> None:
    rows = {r[0]: r for r in _table_rows(_headline(tmp_path))}
    assert rows["**Nona** (with NER, as shipped)"][6] == "116.0 / 125.8 ms"
    assert rows["Nona without NER"][6] == "3.3 / 13.1 ms"
    assert rows["LLM Guard (defaults)"][6].startswith("n/a")


def test_footnotes_explain_every_na(tmp_path: Path) -> None:
    headline = _headline(tmp_path)
    marks = set(re.findall(r"(?:n/a|not measured)(\[\^\w+\])", headline)) | set(
        re.findall(r"%\s\(\d+/\d+\)(\[\^\w+\])", headline)
    )
    assert marks
    for mark in marks:
        assert f"\n{mark}:" in headline


def test_nona_restoration_footnote_gives_the_subset(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-nona.json", restoration=_restoration(used=153, recorded=277, conversations=277))
    assert "153 of 277" in render_headline(load_run(folder))


def test_footer_has_commit_dataset_models_machine(tmp_path: Path) -> None:
    headline = _headline(tmp_path)
    for needle in (
        COMMIT[:12],
        DATASET[:12],
        "urchade/gliner_multi-v2.1@443d",
        "presidio-analyzer 2.2.360",
        "llm-guard 0.3.16",
        "Apple M4",
        "16",
        "k6 v2.4.0",
        "results/README.md",
    ):
        assert needle in headline, needle


def test_bad_numbers_render(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    bad = _restoration()
    bad["stream_mismatches"] = ["t-1", "t-2", "t-3"]
    _edit(folder, "test-nona-ner.json", restoration=bad, leak_rate=_rate(500, 500))
    run = load_run(folder)
    headline, page = render_headline(run), render_page(run)
    assert "100.0% (500/500)" in headline
    assert "580" in page  # the 504s at 32 clients
    assert "t-3" in page


def test_cells_escape_pipes_and_handle_missing(tmp_path: Path) -> None:
    assert escape("a|b") == "a\\|b"
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-presidio.json", versions={"presidio|analyzer": "2|2"}, held_out_person_leak_rate=None)
    run = load_run(folder)
    rows = _table_rows(render_headline(run))
    assert all(len(r) == 7 for r in rows)
    assert dict((r[0], r) for r in rows)["Presidio (English, as shipped)"][2] == "n/a"
    render_page(run)


def test_page_has_every_section(tmp_path: Path) -> None:
    page = render_page(load_run(write_run(tmp_path / "r")))
    for heading in (
        "## Headline",
        "## Leak rate by language and entity type",
        "## Other leak rates",
        "## Over-masking",
        "## Linking",
        "## Restoration",
        "## Utility",
        "## Load",
        "## Provenance",
    ):
        assert heading in page, heading
    assert "| fr |" in page or "fr" in page


# --------------------------------------------------------------------------- the CLI and the README block

START, END = "<!-- nona:results:start -->", "<!-- nona:results:end -->"
README = (
    f"# Nona\n\nIntro.\n\n## Results\n\nHand-written limits.\n\n{START}\nPlaceholder.\n{END}\n\nMore prose.\n"
)


def test_write_block_keeps_the_rest() -> None:
    out = write_block(README, "| table |\n")
    assert out == README.replace("Placeholder.\n", "| table |\n")
    assert write_block(out, "| table |\n") == out


@pytest.mark.parametrize("text", ["no markers", f"{START}\n{END}\n{START}\n{END}\n", f"{END}\nx\n{START}\n"])
def test_write_block_refuses_missing_or_repeated_markers(text: str) -> None:
    with pytest.raises(ReportError, match="marker"):
        write_block(text, "x\n")


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    results = write_run(tmp_path / "published")
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    return results, readme, tmp_path / "results" / "README.md"


def _argv(results: Path, readme: Path, page: Path, *extra: str) -> list[str]:
    return ["--results", str(results), "--readme", str(readme), "--page", str(page), *extra]


def test_main_writes_both_files(tmp_path: Path) -> None:
    results, readme, page = _paths(tmp_path)
    assert main(_argv(results, readme, page)) == 0
    text = readme.read_text(encoding="utf-8")
    assert "Hand-written limits." in text
    assert "More prose." in text
    assert "**Nona** (with NER, as shipped)" in text
    assert page.read_text(encoding="utf-8").startswith("# Results")
    assert main(_argv(results, readme, page, "--check")) == 0


def test_check_detects_a_hand_edit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results, readme, page = _paths(tmp_path)
    assert main(_argv(results, readme, page)) == 0
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("4.2% (21/500)", "1.0% (5/500)"), encoding="utf-8"
    )
    assert main(_argv(results, readme, page, "--check")) == 1
    assert str(readme) in capsys.readouterr().err
    page.write_text("edited", encoding="utf-8")
    assert main(_argv(results, readme, page, "--check")) == 1


def test_check_writes_nothing(tmp_path: Path) -> None:
    results, readme, page = _paths(tmp_path)
    assert main(_argv(results, readme, page, "--check")) == 1
    assert readme.read_text(encoding="utf-8") == README
    assert not page.exists()


def test_main_reports_errors_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results, readme, page = _paths(tmp_path)
    (results / "test-llmguard.json").unlink()
    assert main(_argv(results, readme, page)) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: test-llmguard.json")
    assert "Traceback" not in err
    assert readme.read_text(encoding="utf-8") == README


def test_main_renders_a_dev_rehearsal(tmp_path: Path) -> None:
    results = write_run(tmp_path / "rehearsal", split="dev")
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    assert main(_argv(results, readme, tmp_path / "page.md", "--split", "dev")) == 0
    assert "frozen `dev` split" not in readme.read_text(encoding="utf-8")


def test_footer_names_each_systems_versions_apart(tmp_path: Path) -> None:
    """Each system's environment has its own versions (LLM Guard's pins its own Presidio): the footer keeps
    them apart, naming the key ones; the page lists every version under its system."""
    folder = write_run(tmp_path / "r")
    _edit(
        folder,
        "test-llmguard.json",
        versions={
            "llm-guard": "0.3.16",
            "presidio-analyzer": "2.2.358",
            "model": "Isotonic/deberta@9ea9",
            "phonenumbers": "8.13.55",
        },
    )
    run = load_run(folder)
    footer = render_headline(run).rsplit("<sub>", 1)[1]
    assert "LLM Guard: llm-guard 0.3.16, model Isotonic/deberta@9ea9" in footer
    assert "Presidio: presidio-analyzer 2.2.360" in footer
    assert "8.13.55" not in footer
    assert "2.2.358" not in footer
    page = render_page(run)
    assert "LLM Guard (defaults): " in page
    assert "phonenumbers 8.13.55" in page


def test_headline_notes_point_to_the_results_page(tmp_path: Path) -> None:
    assert "below" not in _headline(tmp_path)


# --------------------------------------------------------------------------- review fixes


def test_refuses_a_test_split_that_isnt_the_frozen_one(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    for system in ROWS:
        data = bench_file(system)
        data["dataset"]["sha256"] = "e" * 64
        (folder / f"test-{system}.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match=r"test-identity\.json.*frozen"):
        load_run(folder)


def test_refuses_extraction_data_that_isnt_frozen(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "extraction-test.json", sha256={**EXTRACTION_SHA, "test.gold.jsonl": "f" * 64})
    with pytest.raises(ReportError, match=r"extraction-test\.json.*frozen"):
        load_run(folder)


def test_dev_rehearsal_skips_the_frozen_check(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r", split="dev")
    _edit(folder, "extraction-dev.json", sha256={"dev.jsonl": "0" * 64})
    assert load_run(folder, split="dev").split == "dev"


def test_refuses_an_incomplete_load_run(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    data = load_file()
    data["runs"] = [r for r in data["runs"] if not (r["target"] == "nona-ner" and r["clients"] == 32)]
    (folder / "load-2026-12-09.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match=r"load-2026-12-09\.json.*nona-ner x 32"):
        load_run(folder)


def test_refuses_an_unpinned_k6(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    (folder / "load-2026-12-09.json").write_text(json.dumps(load_file(k6_source="--k6")), encoding="utf-8")
    with pytest.raises(ReportError, match="pinned"):
        load_run(folder)


def test_refuses_missing_coverage_fields(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    _edit(folder, "test-nona-ner.json", restoration={**_restoration(), "coverage": {}})
    with pytest.raises(ReportError, match=re.escape("test-nona-ner.json")):
        load_run(folder)


def test_refuses_missing_dataset_hash(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r", split="dev")
    for system in ROWS:
        data = bench_file(system, split="dev")
        del data["dataset"]["sha256"]
        (folder / f"dev-{system}.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReportError, match="sha256"):
        load_run(folder, split="dev")


def test_refuses_a_file_of_another_system(tmp_path: Path) -> None:
    folder = write_run(tmp_path / "r")
    (folder / "test-presidio.json").write_text(json.dumps(bench_file("presidio-fr")), encoding="utf-8")
    with pytest.raises(ReportError, match=r"test-presidio\.json.*presidio-fr"):
        load_run(folder)
