"""The `when` phrases of the extraction task (#155): one reading each, against Monday 7 December 2026."""

from __future__ import annotations

import random

import pytest

from nona.bench.extraction.when import REFERENCE, WHEN_LANGUAGES, Moment, phrase, pick

EASTERN_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
ALL = [Moment(d, h, m) for d in range(14) for h in range(8, 20) for m in (0, 15, 30, 45)]


def test_the_reference_is_monday_7_december_2026() -> None:
    assert (REFERENCE.isoformat(), REFERENCE.weekday()) == ("2026-12-07", 0)


def test_canonical_counts_days_from_the_reference() -> None:
    assert Moment(0, 8, 0).canonical() == "2026-12-07T08:00"
    assert Moment(13, 19, 45).canonical() == "2026-12-20T19:45"


def test_pick_stays_in_two_weeks_of_quarter_hours_from_8_to_19_45() -> None:
    rng = random.Random(1)  # noqa: S311 - synthetic test data
    picked = {pick(rng) for _ in range(5000)}
    assert picked <= set(ALL)
    assert {m.offset for m in picked} == set(range(14))


@pytest.mark.parametrize("language", WHEN_LANGUAGES)
def test_no_two_moments_read_the_same(language: str) -> None:
    phrases = [phrase(m, language) for m in ALL]
    assert len(set(phrases)) == len(phrases)


@pytest.mark.parametrize("language", WHEN_LANGUAGES)
def test_next_week_is_an_absolute_date(language: str) -> None:
    for d in range(7, 14):
        assert str(7 + d) in phrase(Moment(d, 10, 0), language).translate(EASTERN_TO_ASCII)


@pytest.mark.parametrize("language", WHEN_LANGUAGES)
def test_this_week_never_names_a_date(language: str) -> None:
    """Today, tomorrow or a weekday of this week: a date would be a second way to say it."""
    for d in range(7):
        text = phrase(Moment(d, 10, 0), language)
        assert not any(month in text for month in ("décembre", "December", "ديسمبر", "/12"))


def test_an_unknown_language_is_refused() -> None:
    with pytest.raises(ValueError, match="de"):
        phrase(Moment(0, 8, 0), "de")


@pytest.mark.parametrize(
    ("moment", "language", "expected"),
    [
        (Moment(1, 15, 0), "fr", "demain à 15h"),
        (Moment(3, 10, 30), "fr", "jeudi à 10h30"),
        (Moment(9, 8, 15), "fr", "le 16 décembre à 8h15"),
        (Moment(8, 16, 15), "en", "on 15 December at 4:15 pm"),
        (Moment(0, 12, 0), "en", "today at 12 pm"),
        (Moment(1, 15, 0), "aeb-Latn", "ghodwa 3al 15h"),
        (Moment(10, 9, 30), "aeb-Latn", "nhar 17/12 3al 9h30"),
        (Moment(1, 15, 0), "aeb-Arab", "غدوة مع الثلاثة متاع العشية"),
        (Moment(3, 11, 45), "aeb-Arab", "نهار الخميس مع الطناش إلا ربع متاع الصباح"),
        (Moment(1, 15, 0), "ar", "غدا على الساعة 3:00 بعد الظهر"),
        (Moment(11, 18, 30), "ar", "يوم 18 ديسمبر على الساعة 6:30 مساء"),
    ],
)
def test_examples(moment: Moment, language: str, expected: str) -> None:
    assert phrase(moment, language) == expected
