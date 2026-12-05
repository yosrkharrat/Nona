"""The extraction set (#155): templates, generation and gold by construction."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from nona.bench.dataset import Conversation, dumps_jsonl, load_jsonl
from nona.bench.extraction.data import (
    ExtractionTemplate,
    Gold,
    dumps_gold,
    generate_extraction,
    load_gold,
)
from nona.bench.extraction.templates import EXTRACTION_DEV, EXTRACTION_TEST
from nona.bench.extraction.when import REFERENCE, WHEN_LANGUAGES, Moment, phrase
from nona.bench.generate import FIRST_NAMES, SURNAMES
from nona.core import EntityType

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "bench" / "data" / "extraction"
DEV, DEV_GOLD = DATA / "dev.jsonl", DATA / "dev.gold.jsonl"
DEV_SEED = 20261207
ALL = [*EXTRACTION_DEV, *EXTRACTION_TEST]


def _moment(gold: Gold) -> Moment:
    day, clock = gold.when.split("T")
    hour, minute = (int(x) for x in clock.split(":"))
    return Moment((date.fromisoformat(day) - REFERENCE).days, hour, minute)


def _persons(t: ExtractionTemplate) -> list[str]:
    return [k for k in t.template.slots.values() if k.startswith("person:")]


def _uses_held_out(t: ExtractionTemplate) -> bool:
    return all(k.split(":")[1].split("=")[0] in {"tn3", "ar3"} for k in _persons(t))


def _phone_after_first_turn(t: ExtractionTemplate) -> bool:
    return f"{{{t.phone}}}" not in t.template.turns[0][1]


def _has_assistant_turn(t: ExtractionTemplate) -> bool:
    return any(role == "assistant" for role, _ in t.template.turns)


def _pool_values() -> list[str]:
    firsts = [n for pool in FIRST_NAMES.values() for names in pool.values() for n in names]
    return firsts + [n for names in SURNAMES.values() for n in names]


@pytest.mark.parametrize("t", ALL, ids=lambda t: t.template.name)
def test_every_template_gives_one_answerable_appointment(t: ExtractionTemplate) -> None:
    for seed in range(5):
        ((conv, gold),) = generate_extraction(1, seed, "x", [t])
        assert conv.turns[-1].role == "user"
        by_id = {e.id: e for e in conv.entities}
        (phone,) = [e for e in conv.entities if e.type is EntityType.PHONE]  # one phone: the person's
        assert gold.phone == phone.value
        assert phone.owner is not None
        assert by_id[phone.owner].type is EntityType.PERSON
        assert by_id[phone.owner].value == gold.who[-1]  # the full name comes last
        text = "\n".join(turn.text for turn in conv.turns)
        assert all(name in text for name in gold.who[:-1])
        assert text.count(phrase(_moment(gold), t.when_language)) == 1


def test_sets_have_their_sizes_and_held_out_names() -> None:
    assert (len(EXTRACTION_DEV), len(EXTRACTION_TEST)) == (12, 18)
    assert all(_uses_held_out(t) for t in EXTRACTION_TEST)
    assert not any(_uses_held_out(t) for t in EXTRACTION_DEV)
    assert len({t.template.name for t in ALL}) == len(ALL)


@pytest.mark.parametrize("templates", [EXTRACTION_DEV, EXTRACTION_TEST], ids=["dev", "test"])
def test_the_sets_cover_the_languages_and_cases(templates: tuple[ExtractionTemplate, ...]) -> None:
    """Spec 4.1: every language and a mix, the phone in a later turn, another person, an order number,
    Eastern Arabic digits, assistant turns in about a third."""
    assert set(WHEN_LANGUAGES) <= {lang for t in templates for lang in t.template.languages}
    assert set(WHEN_LANGUAGES) <= {t.when_language for t in templates}
    assert any(len(t.template.languages) > 1 for t in templates)
    assert any(_phone_after_first_turn(t) for t in templates)
    assert any(len(_persons(t)) > 1 for t in templates)
    assert any("~order" in t.template.slots.values() for t in templates)
    assert any(k.startswith("phone:tn-east") for t in templates for k in t.template.slots.values())
    assert 0.25 <= sum(_has_assistant_turn(t) for t in templates) / len(templates) <= 0.45


def test_no_pool_value_can_break_a_json_answer() -> None:
    """A restored name lands inside a JSON string: a quote or a backslash would break it."""
    assert not any('"' in v or "\\" in v for v in _pool_values())


def test_a_template_must_ask_one_appointment() -> None:
    from nona.bench.generate import _tpl  # pyright: ignore[reportPrivateUsage]

    slots = {"p1": "person:tn2", "ph": "phone:tn@p1"}
    with pytest.raises(ValueError, match="when"):
        generate_extraction(
            1, 1, "x", [ExtractionTemplate(_tpl("x", "fr", slots, "Voir {p1}, {ph}."), "p1", "ph", "fr")]
        )
    unowned = {"p1": "person:tn2", "ph": "phone:tn"}
    template = ExtractionTemplate(_tpl("x", "fr", unowned, "Voir {p1} {when}, {ph}."), "p1", "ph", "fr")
    with pytest.raises(ValueError, match="owner"):
        generate_extraction(1, 1, "x", [template])


def test_gold_round_trips(tmp_path: Path) -> None:
    golds = [g for _, g in generate_extraction(24, 3, "xdev", EXTRACTION_DEV)]
    path = tmp_path / "g.jsonl"
    path.write_text(dumps_gold(golds), encoding="utf-8")
    assert load_gold(path) == {g.id: g for g in golds}


def test_a_bad_gold_line_is_named(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(
        '{"id": "x", "who": "Sami", "when": "2026-12-08T10:00", "phone": "1"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"g\.jsonl:1"):
        load_gold(path)


def test_the_committed_dev_set_is_the_generated_one() -> None:
    pairs = generate_extraction(60, DEV_SEED, "xdev", EXTRACTION_DEV)
    assert dumps_jsonl([c for c, _ in pairs]) == DEV.read_text(encoding="utf-8")
    assert dumps_gold([g for _, g in pairs]) == DEV_GOLD.read_text(encoding="utf-8")
    convs: list[Conversation] = load_jsonl(DEV)
    assert [c.id for c in convs] == [f"xdev-{i:04d}" for i in range(1, 61)]


def test_generate_writes_the_conversations_and_their_gold(tmp_path: Path) -> None:
    from nona.bench.extraction.__main__ import main

    args = [
        "generate",
        "--set",
        "dev",
        "--seed",
        "3",
        "--count",
        "4",
        "--prefix",
        "xdev",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0
    pairs = generate_extraction(4, 3, "xdev", EXTRACTION_DEV)
    assert (tmp_path / "dev.jsonl").read_text(encoding="utf-8") == dumps_jsonl([c for c, _ in pairs])
    assert (tmp_path / "dev.gold.jsonl").read_text(encoding="utf-8") == dumps_gold([g for _, g in pairs])


def test_generate_never_overwrites_a_frozen_test_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from nona.bench.extraction.__main__ import main

    (tmp_path / "test.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "test.sha256").write_text(f"{'0' * 64}  test.jsonl\n", encoding="utf-8")
    args = [
        "generate",
        "--set",
        "test",
        "--seed",
        "3",
        "--count",
        "2",
        "--prefix",
        "xtest",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 1
    assert "frozen" in capsys.readouterr().err
    assert (tmp_path / "test.jsonl").read_text(encoding="utf-8") == ""
