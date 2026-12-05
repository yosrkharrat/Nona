"""The `when` of an appointment: a moment in the two weeks after Monday 7 December 2026, written the way each
language says it, with exactly one reading (spec 4.1, #155).

- Days 0 to 6: today, tomorrow or a weekday name of this week. Days 7 to 13: an absolute date only, never
  "next Tuesday" or "mardi prochain", which readers resolve to different weeks.
- Hours: 24-hour (`fr`, `aeb-Latn`), or with the part of the day (`en` am/pm, `ar`, `aeb-Arab`), never a bare
  ambiguous hour.

The task instruction gives the model the same reference date, so each phrase has one canonical answer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

REFERENCE = date(2026, 12, 7)  # a Monday
WHEN_LANGUAGES = ("fr", "en", "ar", "aeb-Arab", "aeb-Latn")
DAYS = 14
HOURS = range(8, 20)
MINUTES = (0, 15, 30, 45)

# Offsets 0 to 6 from Monday: today, tomorrow (Tuesday), then Wednesday to Sunday.
_THIS_WEEK = {
    "fr": ("aujourd'hui", "demain", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"),
    "en": ("today", "tomorrow", "on Wednesday", "on Thursday", "on Friday", "on Saturday", "on Sunday"),
    "ar": ("اليوم", "غدا", "يوم الأربعاء", "يوم الخميس", "يوم الجمعة", "يوم السبت", "يوم الأحد"),
    "aeb-Arab": ("اليوم", "غدوة", "نهار الإربعاء", "نهار الخميس", "نهار الجمعة", "نهار السبت", "نهار الأحد"),
    "aeb-Latn": ("lyoum", "ghodwa", "nhar lerb3a", "nhar lekhmis", "nhar ljem3a", "nhar essebt", "nhar l7ad"),
}
# Darija clock hours 1 to 12, as said in Tunis.
_DARIJA_HOURS = (
    "الوحدة", "الزوز", "الثلاثة", "الربعة", "الخمسة", "الستة",
    "السبعة", "الثمنية", "التسعة", "العشرة", "الحداش", "الطناش",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Moment:
    offset: int  # days after REFERENCE
    hour: int
    minute: int

    def canonical(self) -> str:
        day = REFERENCE + timedelta(days=self.offset)
        return f"{day.isoformat()}T{self.hour:02d}:{self.minute:02d}"


def pick(rng: random.Random) -> Moment:
    return Moment(rng.randrange(DAYS), rng.choice(HOURS), rng.choice(MINUTES))


def _day(moment: Moment, language: str) -> str:
    if moment.offset < 7:
        return _THIS_WEEK[language][moment.offset]
    n = (REFERENCE + timedelta(days=moment.offset)).day
    return {
        "fr": f"le {n} décembre",
        "en": f"on {n} December",
        "ar": f"يوم {n} ديسمبر",
        "aeb-Arab": f"نهار {n}/12",
        "aeb-Latn": f"nhar {n}/12",
    }[language]


def _twelve(hour: int) -> int:
    return hour - 12 if hour > 12 else hour


def _darija_time(hour: int, minute: int) -> str:
    part = "الصباح" if hour < 12 else "العشية"
    if minute == 45:  # "a quarter to" the next hour
        return f"{_DARIJA_HOURS[_twelve(hour + 1) - 1]} إلا ربع متاع {part}"
    suffix = {0: "", 15: " و ربع", 30: " و نص"}[minute]
    return f"{_DARIJA_HOURS[_twelve(hour) - 1]}{suffix} متاع {part}"


def _time(moment: Moment, language: str) -> str:
    h, m = moment.hour, moment.minute
    if language in ("fr", "aeb-Latn"):
        return f"{h}h{m:02d}" if m else f"{h}h"
    if language == "en":
        clock = f"{_twelve(h)}:{m:02d}" if m else f"{_twelve(h)}"
        return f"{clock} {'am' if h < 12 else 'pm'}"
    if language == "ar":
        part = "صباحا" if h < 12 else "ظهرا" if h == 12 else "بعد الظهر" if h < 17 else "مساء"
        return f"{_twelve(h)}:{m:02d} {part}"
    return _darija_time(h, m)


def phrase(moment: Moment, language: str) -> str:
    """`moment` as a speaker of `language` writes it in a message: the day, then the time."""
    if language not in WHEN_LANGUAGES:
        raise ValueError(f"no when phrases for {language!r}: one of {', '.join(WHEN_LANGUAGES)}")
    day, time = _day(moment, language), _time(moment, language)
    return {
        "fr": f"{day} à {time}",
        "en": f"{day} at {time}",
        "ar": f"{day} على الساعة {time}",
        "aeb-Arab": f"{day} مع {time}",
        "aeb-Latn": f"{day} 3al {time}",
    }[language]
