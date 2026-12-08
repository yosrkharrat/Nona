"""Exact extraction scoring after normalization, and the paired bootstrap of the loss (#157)."""

from __future__ import annotations

import pytest

from nona.bench.extraction.data import Gold
from nona.bench.extraction.score import (
    Fields,
    bootstrap_loss,
    parse_answer,
    same_name,
    same_phone,
    same_when,
    score_answer,
)

GOLD = Gold("x", ("Bilel", "Bilel Gharbi"), "2026-12-08T15:00", "+216 98 123 456")


@pytest.mark.parametrize(
    "text",
    [
        '{"who": "Bilel Gharbi", "when": "2026-12-08T15:00", "phone": "+216 98 123 456"}',
        'Voici :\n```json\n{"who": "bilel", "when": "2026-12-08 15:00", "phone": "0021698123456"}\n```',
        '{"who": "BILEL GHARBI", "when": "2026-12-08T15:00:00", "phone": "٩٨١٢٣٤٥٦"}',
        '{"who": "  Bilel   Gharbi ", "when": " 2026-12-08T15:00 ", "phone": "98123456"}',
    ],
)
def test_a_correct_answer_in_any_reasonable_spelling(text: str) -> None:
    assert score_answer(GOLD, text).all


def test_wrong_fields_and_no_json() -> None:
    f = score_answer(GOLD, '{"who": "Sami", "when": "2026-12-09T15:00", "phone": null}')
    assert (f.who, f.when, f.phone, f.parsed) == (False, False, False, True)
    assert not f.all
    assert score_answer(GOLD, "PERSON_1 at 3pm") == Fields(False, False, False, False)


def test_a_missing_field_is_wrong_and_the_others_still_count() -> None:
    f = score_answer(GOLD, '{"who": "Bilel", "phone": "98 123 456"}')
    assert (f.who, f.when, f.phone, f.parsed) == (True, False, True, True)


def test_a_field_of_the_wrong_type_is_wrong() -> None:
    f = score_answer(GOLD, '{"who": ["Bilel"], "when": 20261208, "phone": true}')
    assert (f.who, f.when, f.phone) == (False, False, False)


def test_a_phone_answered_as_a_json_number_is_the_same_number() -> None:
    assert score_answer(GOLD, '{"who": "Bilel", "when": "2026-12-08T15:00", "phone": 98123456}').phone


def test_the_first_object_that_parses_is_the_answer() -> None:
    text = 'Format {who, when}. Answer: {"who": "Bilel"} then {"who": "Sami"}'
    assert parse_answer(text) == {"who": "Bilel"}
    assert parse_answer("[1, 2]") is None
    assert parse_answer('Format: {} then {"who": "Bilel"}') == {"who": "Bilel"}  # the first with a field
    assert parse_answer("only {} here") == {}
    assert parse_answer("{not json") is None


@pytest.mark.parametrize(
    ("answer", "accepted", "same"),
    [
        ("Héla Ben Salah", ("Hela Ben Salah",), True),
        ("hela ben salah", ("Héla Ben Salah",), True),
        ("\uff22\uff49\uff4c\uff45\uff4c", ("Bilel",), True),  # NFKC: "Bilel" in full-width letters
        ("Sami Trabelsi", ("Bilel", "Bilel Gharbi"), False),
        ("Bilel G.", ("Bilel", "Bilel Gharbi"), False),
        ("بلال الغربي", ("بلال الغربي",), True),
        ("بِلال", ("بلال",), False),  # only Latin accents go: Arabic marks are part of the name as written
    ],
)
def test_same_name(answer: str, accepted: tuple[str, ...], same: bool) -> None:
    assert same_name(answer, accepted) is same


@pytest.mark.parametrize(
    ("answer", "same"),
    [
        ("2026-12-08T15:00", True),
        ("2026-12-08 15:00", True),
        ("2026-12-08T15:00:00", True),
        ("2026-12-08T15:00:30", False),
        ("2026-12-08T15:00Z", False),
        ("08/12/2026 15:00", False),
        ("2026-12-08T3:00", False),
        ("2026-12-08", False),
    ],
)
def test_same_when(answer: str, same: bool) -> None:
    assert same_when(answer, "2026-12-08T15:00") is same


@pytest.mark.parametrize(
    ("answer", "same"),
    [
        ("+216 98 123 456", True),
        ("0021698123456", True),
        ("98.123.456", True),
        ("۹۸۱۲۳۴۵۶", True),  # Persian digits
        ("98 123 457", False),
        ("+33 98 123 456", False),
        ("", False),
    ],
)
def test_same_phone(answer: str, same: bool) -> None:
    assert same_phone(answer, "98 123 456") is same


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("06 12 34 56 78", "+33 6 12 34 56 78"),
        ("+33 6 12 34 56 78", "06 12 34 56 78"),
        ("0612345678", "06.12.34.56.78"),
    ],
)
def test_a_french_number_in_another_format_is_the_same(answer: str, gold: str) -> None:
    """Review of #162: French numbers were read as Tunisian only."""
    assert same_phone(answer, gold)


def test_a_when_in_arabic_digits_is_the_same_minute() -> None:
    """Third review of #162: the phone's digits were converted, the date's weren't."""
    arabic = "\u0662\u0660\u0662\u0666-\u0661\u0662-\u0660\u0668T\u0661\u0665:\u0660\u0660"
    assert same_when(arabic, "2026-12-08T15:00")


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("+216 55 882 022", "+216 (0)55 882 022"),
        ("55882022", "+216 (0)55 882 022"),
        ("92409032", "+\u0662\u0661\u0666 (\u0660)\u0669\u0662 \u0664\u0660\u0669 \u0660\u0663\u0662"),
        ("+216 (0)55 882 022", "55 882 022"),
    ],
)
def test_a_trunk_zero_in_brackets_is_no_digit(answer: str, gold: str) -> None:
    """Second review of #162: `+216 (0)55 …` is in the dev set; the `(0)` is no digit of the number."""
    assert same_phone(answer, gold)


def test_a_french_number_is_not_another_one() -> None:
    assert not same_phone("06 12 34 56 79", "+33 6 12 34 56 78")


def test_a_phone_that_does_not_parse_is_compared_by_digits() -> None:
    assert same_phone("call 12", "12")
    assert not same_phone("call 12", "13")


def test_bootstrap_of_equal_systems_is_zero_and_of_a_clear_loss_excludes_zero() -> None:
    same = [True, False] * 30
    assert bootstrap_loss(same, same) == (0.0, 0.0, 0.0)
    loss, low, high = bootstrap_loss([True] * 60, [True] * 30 + [False] * 30)
    assert loss == 0.5
    assert 0 < low <= 0.5 <= high
    assert bootstrap_loss([True] * 60, [True] * 30 + [False] * 30) == (loss, low, high)  # seeded


def test_bootstrap_interval_is_the_spread_of_the_resampled_loss() -> None:
    # Each resample's loss is the share of the 30 lost conversations it drew: about 0.5 +/- 0.13 at 95%.
    raw = [True] * 60
    other = [False] * 30 + [True] * 30
    loss, low, high = bootstrap_loss(raw, other, resamples=2000)
    assert loss == 0.5
    assert 0.3 < low < 0.5 < high < 0.7


def test_bootstrap_needs_resamples() -> None:
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_loss([True], [True], resamples=0)


def test_bootstrap_refuses_unpaired_or_empty_samples() -> None:
    with pytest.raises(ValueError, match="paired"):
        bootstrap_loss([True], [True, False])
    with pytest.raises(ValueError, match="empty"):
        bootstrap_loss([], [])
