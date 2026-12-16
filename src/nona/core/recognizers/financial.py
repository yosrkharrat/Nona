"""IBAN, Tunisian RIB and payment cards: found only when their checksum is valid (FR-1, deep dive A).

The numbers are often written in groups (`TN59 1000 6035…`, `4111-1111-…`), and the text right after them
can look like one more group (`… 8831 merci`, `… 1111 12/27`). So from each token start, a recognizer joins
the following tokens one separator at a time and keeps the **longest** run whose checksum is valid. Runs are
capped in length, so the cost stays linear in the text.

Overlaps between these recognizers (the RIB inside a Tunisian IBAN, a Luhn-valid prefix of an IBAN) are
expected. The span resolver keeps the longest span.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator

from nona.core.checksums import compact, iban_of_country, iban_valid, luhn_valid, tn_rib_valid
from nona.core.normalize import NormalizedDoc
from nona.core.recognizers.phone import order_cue
from nona.core.recognizers.span import to_span
from nona.core.types import EntityType, Span

_ALNUM = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"[0-9]+")
_SEPARATORS = frozenset(" -")
# The word `iban` glued in front of an IBAN (`ibanNL91ABNA…`, #107). No other word, and only with a country's
# code and length: those two letters may be the end of a word (`visa52 4242…`, `ibanNo1581…`), and mod 97
# passes 1 in 97.
_IBAN_WORD = re.compile(r"(?:iban|[اآأإ]يبان)(?=[a-z]{2}[0-9]{2})")
_RIB_START = re.compile(r"[0-9]{2}[ -][0-9]{3}[ -]")  # bank, branch
_GLUED_WORD = re.compile(r"(?<![^\W_])[^\W\d_]++(?=[0-9])")
_MAX_RUN = 42  # longest IBAN (34) with a separator every 4 characters


def _token_starts(text: str, token: re.Pattern[str]) -> Iterator[int]:
    """Start of every token that isn't glued to a preceding letter or digit. `_` separates words, as in
    `core/boundaries.py`: `card_4242…` and `4242…_` are numbers (#93), though after `x_` a short token
    stands alone (`_scan`)."""
    for m in token.finditer(text):
        if m.start() == 0 or not text[m.start() - 1].isalnum():
            yield m.start()


def _after_order_words(text: str) -> list[int]:
    """Start of the digits glued to an order word (`ref4242…`, `commande10006…`, #219). No token starts there,
    and the second pass (`core/pipeline.py`) leaves that word in place, so that `commande22123456` stays an
    order number: a card or a RIB, whose checksum says what it is, was sent whole.

    Scanned apart from the other starts, never in one list: a run found here by chance would hide the card
    after it (`ref2022 4242 4242 4242 4242`) and send its end. Both are found, the second one sometimes on the
    second pass (`_partly_in_clear`), and the resolver joins them."""
    return [m.end() for m in _GLUED_WORD.finditer(text) if order_cue(m[0])]


def _run_ends(text: str, start: int, token: re.Pattern[str]) -> list[int]:
    """End offsets of the growing runs `t1`, `t1 t2`, `t1 t2 t3`… joined by single spaces or dashes."""
    ends: list[int] = []
    pos = start
    while (m := token.match(text, pos)) is not None and m.end() - start <= _MAX_RUN:
        end = m.end()
        if end < len(text) and text[end].isalnum():
            break  # the token continues with other characters: `1234abc` is not a number
        ends.append(end)
        if end + 1 < len(text) and text[end] in _SEPARATORS and token.match(text, end + 1):
            pos = end + 1
        else:
            break
    return ends


def _scan(
    doc: NormalizedDoc,
    token: re.Pattern[str],
    accept: Callable[[str], bool],
    etype: EntityType,
    detector: str,
    starts: Iterable[int] | None = None,
    *,
    short_start: re.Pattern[str] | None = None,
) -> list[Span]:
    """The longest accepted run from each of `starts`, by default every token's. After `x_`, a short first
    token is joined to the next one only where `short_start` matches."""
    spans: list[Span] = []
    covered = 0
    text = doc.text
    for start in _token_starts(text, token) if starts is None else starts:
        if start < covered:
            continue
        ends = _run_ends(text, start, token)
        if (
            start >= 2
            and text[start - 1] == "_"
            and text[start - 2].isalnum()
            and ends
            and ends[0] - start < 4
            and not (short_start and short_start.match(text, start))
        ):
            # A short first token after `x_` stands alone: in `PERSON_2 4139 4411 7715 1620` the `2` is the
            # placeholder's. A full group starts a run (`card_4242 4242 4242 4242`), and so do a RIB's bank
            # and branch (`rib_08 006 …`, #107).
            ends = ends[:1]
        for end in reversed(ends):
            if accept(text[start:end]):
                spans.append(to_span(doc, start, end, etype, 1.0, detector))
                covered = end
                break
    return spans


def _iban(candidate: str) -> bool:
    return re.match(r"[a-z]{2}\d{2}", candidate) is not None and iban_valid(candidate)


def card_number(candidate: str) -> bool:
    """13 to 19 digits, maybe grouped, from a card network, Luhn-valid."""
    return _card(candidate)


def _card(candidate: str) -> bool:
    digits = compact(candidate)
    # Card networks start with 2-6 (Mastercard 2/5, Amex and Diners 3, Visa 4, Discover 6).
    return 13 <= len(digits) <= 19 and digits[0] in "23456" and luhn_valid(digits)


class IbanRecognizer:
    @property
    def fingerprint(self) -> str:
        """No configuration: every instance detects the same (detection cache, `core/cache.py`)."""
        return "default"

    @property
    def name(self) -> str:
        return "checksum:iban"

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset({EntityType.IBAN})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        glued = [m.end() for m in _IBAN_WORD.finditer(doc.text)]
        return [
            *_scan(doc, _ALNUM, _iban, EntityType.IBAN, self.name),
            *_scan(doc, _ALNUM, iban_of_country, EntityType.IBAN, self.name, glued),
        ]


class RibRecognizer:
    """Tunisian RIB: 20 digits (bank 2, branch 3, account 13, key 2), divisible by 97."""

    @property
    def fingerprint(self) -> str:
        """No configuration: every instance detects the same (detection cache, `core/cache.py`)."""
        return "default"

    @property
    def name(self) -> str:
        return "checksum:rib"

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset({EntityType.RIB})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        glued = _after_order_words(doc.text)
        return [
            *_scan(doc, _DIGITS, tn_rib_valid, EntityType.RIB, self.name, short_start=_RIB_START),
            *_scan(doc, _DIGITS, tn_rib_valid, EntityType.RIB, self.name, glued),
        ]


class CardRecognizer:
    @property
    def fingerprint(self) -> str:
        """No configuration: every instance detects the same (detection cache, `core/cache.py`)."""
        return "default"

    @property
    def name(self) -> str:
        return "checksum:card"

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset({EntityType.CARD})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        glued = _after_order_words(doc.text)
        return [
            *_scan(doc, _DIGITS, _card, EntityType.CARD, self.name),
            *_scan(doc, _DIGITS, _card, EntityType.CARD, self.name, glued),
        ]
