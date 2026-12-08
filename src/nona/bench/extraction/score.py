"""Exact extraction scoring after normalization, and the paired bootstrap of the utility loss (#157).

An answer is scored on what its user sees (`requests.shown`): the first JSON object in it, each field compared
with the gold after normalization (spec §4.4). A field that is missing or of the wrong type is wrong; no JSON
object at all makes every field wrong and the answer unparsed.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import phonenumbers

from nona.bench.extraction.data import Gold

_DECODER = json.JSONDecoder()
_FIELDS = frozenset({"who", "when", "phone"})
_TRUNK = re.compile(r"\(\s*0\s*\)")  # `+216 (0)55 882 022`: a trunk zero in brackets, no digit of the number
_REGIONS = ("TN", "FR")  # the extraction set's phone numbers are Tunisian or French, in that order
_WHEN = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})[T ]([0-9]{2}:[0-9]{2})(?::00)?")
# Arabic-Indic (U+0660) and Extended Arabic-Indic, i.e. Persian/Urdu (U+06F0), digits to ASCII.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


@dataclass(frozen=True, slots=True)
class Fields:
    who: bool
    when: bool
    phone: bool
    parsed: bool

    @property
    def all(self) -> bool:
        return self.who and self.when and self.phone


def parse_answer(text: str) -> dict[str, object] | None:
    """The first JSON object in `text` with a `who`, `when` or `phone` key, else the first JSON object (a `{}`
    in prose before the answer is no answer), trying from each `{` in turn; `None` if there is none."""
    first: dict[str, object] | None = None
    start = text.find("{")
    while start != -1:
        try:
            value, _ = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value, dict):
                if _FIELDS & value.keys():  # pyright: ignore[reportUnknownMemberType]
                    return value  # pyright: ignore[reportUnknownVariableType]
                if first is None:
                    first = value  # pyright: ignore[reportUnknownVariableType]
        start = text.find("{", start + 1)
    return first


def _normal_name(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    kept: list[str] = []
    latin = False
    for ch in unicodedata.normalize("NFD", folded):
        if unicodedata.combining(ch):
            if latin:
                continue  # an accent on a Latin letter
        else:
            latin = unicodedata.name(ch, "").startswith("LATIN ")
        kept.append(ch)
    return " ".join(unicodedata.normalize("NFC", "".join(kept)).split())


def same_name(answer: str, accepted: Sequence[str]) -> bool:
    """`answer` is one of the `accepted` names, up to case, width, Latin accents and spacing."""
    normal = _normal_name(answer)
    return any(normal == _normal_name(name) for name in accepted)


def same_when(answer: str, gold: str) -> bool:
    """`answer` is `gold`'s minute, written `YYYY-MM-DDTHH:MM`, with a space for the `T` or `:00` seconds, in
    ASCII or Arabic-Indic digits."""
    match = _WHEN.fullmatch(answer.translate(_DIGITS).strip())
    return match is not None and f"{match[1]}T{match[2]}" == gold


def _e164(number: str, region: str) -> str | None:
    try:
        parsed = phonenumbers.parse(number, region)
    except phonenumbers.NumberParseException:
        return None
    return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)


def _region(gold: str) -> str:
    """The region of the gold number: the country of its first valid reading, as Tunisian then as French
    (`+33 6 12 34 56 78` and `06 12 34 56 78` are French, `98 123 456` Tunisian)."""
    for region in _REGIONS:
        try:
            number = phonenumbers.parse(gold, region)
        except phonenumbers.NumberParseException:
            continue
        if phonenumbers.is_valid_number(number):
            return phonenumbers.region_code_for_number(number) or region
    return _REGIONS[0]


def same_phone(answer: str, gold: str) -> bool:
    """`answer` is `gold`'s number: both read in the gold's region (`_region`) and compared in E.164, or by
    their digits when either doesn't read as a number. A trunk zero in brackets (`(0)`) is dropped first."""
    answer, gold = (_TRUNK.sub("", t.translate(_DIGITS)) for t in (answer, gold))
    region = _region(gold)
    a, g = _e164(answer, region), _e164(gold, region)
    if a is not None and g is not None:
        return a == g
    digits = "".join(ch for ch in answer if ch.isascii() and ch.isdigit())
    return digits != "" and digits == "".join(ch for ch in gold if ch.isascii() and ch.isdigit())


def score_answer(gold: Gold, text: str) -> Fields:
    """Each field of the answer `text` against `gold`."""
    answer = parse_answer(text)
    if answer is None:
        return Fields(who=False, when=False, phone=False, parsed=False)
    who, when, phone = answer.get("who"), answer.get("when"), answer.get("phone")
    if isinstance(phone, int) and not isinstance(phone, bool):
        phone = str(phone)  # a number the model wrote without quotes is still the number
    return Fields(
        who=isinstance(who, str) and same_name(who, gold.who),
        when=isinstance(when, str) and same_when(when, gold.when),
        phone=isinstance(phone, str) and same_phone(phone, gold.phone),
        parsed=True,
    )


def bootstrap_loss(
    raw: Sequence[bool], other: Sequence[bool], *, resamples: int = 10_000, seed: int = 20261207
) -> tuple[float, float, float]:
    """The loss mean(raw) - mean(other) over the same conversations, and its 95% percentile interval from a
    paired bootstrap: each resample draws conversations with replacement and keeps both outcomes of each."""
    if len(raw) != len(other):
        raise ValueError(f"the bootstrap is paired: {len(raw)} raw outcomes for {len(other)}")
    if not raw:
        raise ValueError("the bootstrap needs outcomes: both samples are empty")
    if resamples < 1:
        raise ValueError(f"the bootstrap needs resamples, not {resamples}")
    n = len(raw)
    diffs = [int(r) - int(o) for r, o in zip(raw, other, strict=True)]
    rng = random.Random(seed)  # noqa: S311 - a reproducible resample, not a secret
    losses = sorted(sum(diffs[i] for i in rng.choices(range(n), k=n)) / n for _ in range(resamples))
    cut = int(0.025 * resamples)  # as many resamples left out below as above
    return sum(diffs) / n, losses[cut], losses[resamples - 1 - cut]
