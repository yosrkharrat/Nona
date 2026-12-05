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
_WHEN = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})(?::00)?")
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
    """The first JSON object in `text`, trying from each `{` in turn; `None` if there is none."""
    start = text.find("{")
    while start != -1:
        try:
            value, _ = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value, dict):
                return value  # pyright: ignore[reportUnknownVariableType]
        start = text.find("{", start + 1)
    return None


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
    """`answer` is `gold`'s minute, written `YYYY-MM-DDTHH:MM`, with a space for the `T` or `:00` seconds."""
    match = _WHEN.fullmatch(answer.strip())
    return match is not None and f"{match[1]}T{match[2]}" == gold


def _e164(number: str) -> str | None:
    try:
        parsed = phonenumbers.parse(number, "TN")
    except phonenumbers.NumberParseException:
        return None
    return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)


def same_phone(answer: str, gold: str) -> bool:
    """`answer` is `gold`'s number: both read as Tunisian numbers and compared in E.164, or by their digits
    when either doesn't read as a number."""
    answer, gold = answer.translate(_DIGITS), gold.translate(_DIGITS)
    a, g = _e164(answer), _e164(gold)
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
    n = len(raw)
    diffs = [int(r) - int(o) for r, o in zip(raw, other, strict=True)]
    rng = random.Random(seed)  # noqa: S311 - a reproducible resample, not a secret
    losses = sorted(sum(diffs[i] for i in rng.choices(range(n), k=n)) / n for _ in range(resamples))
    return sum(diffs) / n, losses[int(0.025 * resamples)], losses[int(0.975 * resamples) - 1]
