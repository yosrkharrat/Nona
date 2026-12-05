"""The Presidio baselines on real text (#145). Needs the `bench` group (`INSTALL_HINT`); CI's baseline job
sets NONA_BASELINE_TESTS=required so a missing group fails instead of skipping."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from nona.bench.systems.presidio import INSTALL_HINT, missing_group

if (why := missing_group()) is not None:
    if os.environ.get("NONA_BASELINE_TESTS") == "required":
        pytest.fail(f"NONA_BASELINE_TESTS=required, but {why} is not installed", pytrace=False)
    pytest.skip(INSTALL_HINT, allow_module_level=True)

from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.systems import SYSTEMS, Builds, System
from nona.cli import main

ROOT = Path(__file__).resolve().parents[2]
BASE = load_jsonl(ROOT / "bench" / "data" / "dev.jsonl")[0]


def _conv(*texts: str) -> Conversation:
    turns = tuple(Turn("user", t, (), ()) for t in texts)
    return Conversation(BASE.id, BASE.languages, BASE.source, BASE.tags, (), turns)


@pytest.fixture(scope="module")
def presidio() -> System:
    return SYSTEMS["presidio"](Builds())


@pytest.fixture(scope="module")
def presidio_fr() -> System:
    return SYSTEMS["presidio-fr"](Builds())


def test_presidio_as_shipped_replaces_an_email_with_its_type(presidio: System) -> None:
    (payload,) = presidio.payloads(_conv("Write to sami.trabelsi@example.org please."))
    assert payload == "Write to <EMAIL_ADDRESS> please."


def test_presidio_fr_finds_a_tunisian_phone_number(presidio_fr: System) -> None:
    (payload,) = presidio_fr.payloads(_conv("Appelle-moi au 71 234 567 demain."))
    assert "71 234 567" not in payload
    assert "<PHONE_NUMBER>" in payload


@pytest.mark.parametrize("rib", ["54562007404120104674", "54 562 0074041201046 74"])
def test_presidio_fr_finds_a_rib(presidio_fr: System, rib: str) -> None:
    (payload,) = presidio_fr.payloads(_conv(f"Mon RIB : {rib}, merci."))
    assert payload == "Mon RIB : <RIB>, merci."


def test_presidio_fr_finds_a_card_number(presidio_fr: System) -> None:
    (payload,) = presidio_fr.payloads(_conv("Carte 4111 1111 1111 1111 expirée."))
    assert "<CREDIT_CARD>" in payload


@pytest.mark.parametrize("name", ["presidio", "presidio-fr"])
def test_each_turn_is_anonymized_on_its_own(name: str, presidio: System, presidio_fr: System) -> None:
    system = presidio if name == "presidio" else presidio_fr
    first, second = "Mail: a.b@example.org", "Et toi, c'est c.d@example.org ?"
    together = system.payloads(_conv(first, second))
    assert list(together) == [system.payloads(_conv(first))[0], system.payloads(_conv(second))[0]]


def test_bench_runs_a_baseline_off_the_wire(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shutil.copy(ROOT / "tests" / "bench" / "fixtures" / "authoring.jsonl", tmp_path / "mini.jsonl")
    out = tmp_path / "results"
    args = [
        "bench",
        "--systems",
        "presidio-fr",
        "--split",
        "mini",
        "--data",
        str(tmp_path),
        "--out",
        str(out),
    ]
    assert main(args) == 0
    assert "Restoration failure rate        n/a" in capsys.readouterr().out
    summary = json.loads((out / "mini-presidio-fr.json").read_text(encoding="utf-8"))
    assert summary["system"] == "presidio-fr"
    assert summary["restoration"] is None


@pytest.mark.parametrize("name", ["presidio", "presidio-fr"])
def test_a_baseline_reads_the_bundled_suffix_list_never_the_live_one(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Presidio's e-mail check calls `tldextract.extract`, whose default extractor downloads the Public Suffix
    List and caches it, so two runs could score differently. Each baseline, once built, uses the snapshot."""
    import tldextract  # pyright: ignore[reportMissingImports] - `bench` group
    import tldextract.tldextract as tld  # pyright: ignore[reportMissingImports]

    fresh = tldextract.TLDExtract()  # as a fresh process has it: the live list, cached
    monkeypatch.setattr(tld, "TLD_EXTRACTOR", fresh)
    system = SYSTEMS[name](Builds())
    used = tld.TLD_EXTRACTOR  # the global `tldextract.extract`, which Presidio calls, reads on every call
    assert used is not fresh
    assert used.suffix_list_urls == ()
    assert not used._cache.enabled  # pyright: ignore[reportPrivateUsage]
    (payload,) = system.payloads(_conv("Mail : ines.ayari@example.tn"))
    assert "ines.ayari@example.tn" not in payload


@pytest.mark.parametrize(
    ("name", "model"), [("presidio", "en-core-web-lg"), ("presidio-fr", "fr-core-news-lg")]
)
def test_a_baseline_records_its_versions(
    name: str, model: str, presidio: System, presidio_fr: System
) -> None:
    system = presidio if name == "presidio" else presidio_fr
    versions = system.versions()  # pyright: ignore[reportAttributeAccessIssue]
    assert set(versions) == {
        "presidio-analyzer",
        "presidio-anonymizer",
        "spacy",
        model,
        "tldextract",
        "phonenumbers",
    }
    assert versions[model] == "3.8.0"
