"""Tunisian national ID (CIN): 8 digits, reported **only** next to a context word (deep dive A, layer 1).

Eight digits alone collide with order numbers, prices and dates, so a number counts as a CIN only when a
context word (`cin`, `carte d'identité`, `بطاقة`…) sits within 5 word tokens before or after it.

A cue followed by two numbers serves the first one only when the second has its own label right before it:
`CIN 08123456, commande 45678912`, `رقم بطاقة التعريف …، ورقم الطلبية …` (#100). Nothing else is dropped: a
missed CIN leaks, while an extra one only over-masks.

Deep dive A allows a low-score span without context; we report nothing instead, because the resolver's
threshold would drop such a span anyway, and it keeps the dataset's order numbers out of the results.
"""

from __future__ import annotations

import re
from bisect import bisect_left

from nona.core.boundaries import INVISIBLE
from nona.core.normalize import NormalizedDoc
from nona.core.recognizers.phone import DATE_RANGE
from nona.core.recognizers.span import to_span
from nona.core.types import EntityType, Span

WINDOW = 5  # word tokens on each side

# One to three dashes before it join it to a letter or a digit (`A-12345678`, `2024-12345678`). Otherwise
# they are a bullet or a separator (`-07311842` on its own line, #208). `_` after it hides nothing (#93).
# The second pass blanks the `A` of `2024A-12345678`, which is then masked near a cue: refusing a dash after
# a blank too would send the second CIN of `07311842A-01234567`.
_NUMBER = re.compile(r"(?<![\w.,/])(?<!\w-)(?<!\w--)(?<!\w---)\d{8}(?![^\W_]|[.,/-]\d)")
# Two whole numbers, 8 digits or more each, maybe grouped, joined by a dash: `07311842-22123456` (#208).
# `_NUMBER` refuses a dash next to a digit, since one also groups the digits of a date, a card or a key, so
# such a dash is read as a space. Not next to a shorter group (`12345678-9012`), nor between two dates.
_WHOLE = r"\d(?:[ .]?\d){7}"
_SHORT_THEN_LONG = r"(?!00\d)\d{1,7}[ .]\d{8}"  # `24 24112003`: two numbers (`00216 98100004` is one)
_JOINED = re.compile(rf"(?P<left>{_WHOLE})(?P<dash>-{{1,3}})(?={_WHOLE})(?!{_SHORT_THEN_LONG})")
_WORD = re.compile(r"\w+")
# Matched on the normalized (lower-case) view. `carte` alone is in the list on purpose (deep dive A): a bank
# card number is 13-19 digits, so it can't be mistaken for 8. A missed cue leaks the CIN (#104), so the words
# of a two-word cue may be split by any whitespace (line breaks too), what the eye doesn't see or a hyphen; a
# dotted cue may have whitespace around its dots (`C. I. N.`, `ب .ت .و`).
# Not handled (#208): keys joined by `_` (`national_id`, `cin_number`): `_` stays part of a word, so a typed
# placeholder (`NATIONAL_ID_1`) can never read as a cue. Nor other punctuation inside a cue (`national.id`,
# `ID/card`), blank-looking letters (U+3164), an invisible character or an accent inside a cue word, words
# joined only by what normalization drops (tatweel), or a number glued to a word between it and its cue
# (`CIN no.07311842`). Arabic cues with a clitic (`وبطاقة`, `بطاقتي`): #209.
_JOIN = rf"[\s\-\u2010-\u2015\u2212{INVISIBLE}]+"
_GAP = rf"[\s{INVISIBLE}]*"
_CUE = (
    r"(?<!\w)(?:"
    rf"cin|c{_GAP}\.{_GAP}i{_GAP}\.{_GAP}n\.?|carte|identité|identite"
    rf"|national{_JOIN}id|identity{_JOIN}card|id{_JOIN}card"
    rf"|بطاقة|ب{_GAP}\.{_GAP}ت{_GAP}\.{_GAP}و|التعريف"
    r")"
)
CONTEXT = re.compile(rf"{_CUE}(?!\w)")
# Every cue, overlapping ones included: in `national-id card`, `id card` also counts from `id`, so the longer
# `national-id` can't push a number 5 tokens after `id` out of the window (#104).
_ANY_CUE = re.compile(rf"(?=({CONTEXT.pattern}))")
# A number glued to its cue, or joined to it by one `_`, `.` or `/`, or by one to three `-`: `cin12345678`,
# `CIN-07311842` (#107). `_NUMBER` refuses those joiners, which are in dates, grouped phones and decimals: 8
# digits right after a cue are none of these, but for a compact date (`carte_20250312`), masked as after a
# space. Letters may follow (`cin12345678abc`), as after `cin 12345678abc` on the second pass
# (`core/pipeline.py`), but not letters then a digit: that is a key. The cue and the number then count as any
# other, so every result is the one a space would give: in `carte-22123456 ref 07311842` the second number has
# its own label.
_GLUED = re.compile(
    rf"(?P<cue>{_CUE})(?:[ \t]*(?:-{{1,3}}|[_./]))?(?P<number>\d{{8}})(?=[^\W\d_]*+(?!\d))(?![.,/-]\d)"
)

# Labels of other 8-digit numbers: order, invoice, parcel, tracking, receipt, reference. Only nouns that
# can't be read another way, since a label that drops a real CIN leaks it: `de suivi`, not `suivi`;
# `الوصل` (receipt), not `وصل` (also "arrived"); `رقم الطلب`, not `الطلب` (also "the request").
# Arabic labels take a و/ف conjunction, then ب/ل, the article, or both (`بال`, `لل`); `رقم`/`عدد` takes the
# conjunction and ب/ل but no article, since it heads a construct phrase (`رقم الطلب`). The words of a two-word
# label are separated by spaces or tabs only: a label wrapped onto the next line is missed, which over-masks.
_SP = r"[ \t]+"  # NFKC already turned no-break spaces into spaces
_CONJ = r"[وف]?"
_ART = r"(?:[بل]?ال|لل)"
OTHER_LABEL = re.compile(
    r"(?<!\w)(?:"
    rf"commande|facture|colis|de{_SP}suivi|référence|reference|réf|ref|ticket|order|invoice|tracking"
    rf"|{_CONJ}{_ART}?(?:طلبية|فاتورة|طرد|مرجع)|{_CONJ}{_ART}وصل|{_CONJ}[بل]?(?:رقم|عدد){_SP}(?:ال)?طلب"
    r")(?!\w)"
)
LABEL_GAP = 2  # a label at most this many words before a number is its own


def _own_label(gap: str) -> bool:
    """`gap` (the text between two numbers) ends with a label for the second one, with no cue after it."""
    for label in OTHER_LABEL.finditer(gap):
        tail = gap[label.end() :]
        if len(_WORD.findall(tail)) <= LABEL_GAP and not CONTEXT.search(tail):
            return True
    return False


def _split_joined(text: str) -> str:
    """`text`, same length, with the dash between two whole numbers turned into spaces (`_JOINED`)."""
    dates = {m.end("left") for m in DATE_RANGE.finditer(text)}
    return _JOINED.sub(
        lambda m: m[0] if m.end("left") in dates else m["left"] + " " * len(m["dash"]),
        text,
    )


class CinRecognizer:
    @property
    def fingerprint(self) -> str:
        """No configuration: every instance detects the same (detection cache, `core/cache.py`)."""
        return "default"

    @property
    def name(self) -> str:
        return "context:cin"

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset({EntityType.NATIONAL_ID})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        text = _split_joined(doc.text)
        glued = list(_GLUED.finditer(text))
        numbers = sorted({m.span() for m in _NUMBER.finditer(text)} | {m.span("number") for m in glued})
        if not numbers:
            return []
        starts = [m.start() for m in _WORD.finditer(text)]

        def words(lo: int, hi: int) -> int:  # word tokens starting in [lo, hi)
            return bisect_left(starts, hi) - bisect_left(starts, lo)

        cued: set[int] = set()
        number_starts = [s for s, _ in numbers]
        for start, end in {m.span(1) for m in _ANY_CUE.finditer(text)} | {m.span("cue") for m in glued}:
            # The whole cue must fit in the 5 tokens next to the number.
            j = bisect_left(number_starts, end)
            k = j
            while k < len(numbers) and words(start, numbers[k][0]) <= WINDOW:
                if k == j or not _own_label(text[numbers[k - 1][1] : numbers[k][0]]):
                    cued.add(k)
                k += 1
            k = j - 1
            while k >= 0 and words(numbers[k][1], end) <= WINDOW:
                cued.add(k)
                k -= 1
        return [
            to_span(doc, s, e, EntityType.NATIONAL_ID, 0.95, self.name)
            for i, (s, e) in enumerate(numbers)
            if i in cued
        ]
