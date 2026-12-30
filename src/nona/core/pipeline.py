"""`Nona`: the library entry point (02 §3, FR-17). Normalize → detect → resolve → pseudonymize; restore.

`anonymize_messages` is the conversation-level path the proxy uses (ADR-0004): messages are processed in
order, every surface form linked in an earlier message is searched for again (forward propagation), and
placeholders issued for a message never change whatever comes after it. Inside a message, the name words of
each detected PERSON are searched for too (look-ahead), so `Chirine. Chirine Boukadida…` masks both.

Look-ahead only spreads words that a confident detection vouches for:
- a recognizer span scoring at least `LOOK_AHEAD_MIN_SCORE`. A weak one can't spread its words, even once
  it comes back as a propagated form scoring 1.0 in a later message;
- from a gazetteer run without a strong cue, only listed names: in `Merci Sami Bonne journée`, the run takes
  `Bonne` as a surname, and spreading it would mask every `Bonne` of the conversation;
- a propagated form spreads only the words its person was vouched for when first found (its seeds,
  `core/linking.py`).

A model's span types and edges are corrected with what the conversation knows (ADR-0008, condition 1; the
message-local rules are in `core/recognizers/ner.py`):
- a LOCATION or ORGANIZATION span from the NER model that fits a known person becomes a PERSON. A
  LOCATION fits when its name tokens contain a known person's or are contained in them (`Bacem Hachicha`
  after `Bacem`), or when it follows a person with only `and` between them (`m3a Hazem Boukadida w Hazem
  Drira`). An ORGANIZATION fits only when every token belongs to known people, so `Clinique Ahmed Ben
  Salem` stays an organization, as does a span that starts with a place or organization word or follows
  one (`rue Mohamed Ali`). A listed city never changes type;
- a model span that is a known form with Arabic clitics in front (`لزكرياء` after `زكرياء`) loses them, as
  propagation does, so it links to that form;
- the resolver keeps a propagated form over a recognizer span with the same extent and another type
  (`core/resolver.py`), so a name keeps the placeholder it was given.

A value glued to a placeholder the user typed (`22 123 456PERSON_1`, `a@x.com_PERSON_1`) is found too, #85,
as is one glued to other letters (`tel22123456`, `22123456abc`, `22123456person_1`), #93. The structured
recognizers end a value where a word ends, so what was glued hid it. When a placeholder in its issued shape
(`GLUED_PLACEHOLDER`) touches something other than a space, or letters are glued to a run of digits, they run
a second time on the normalized view with those blanked out, same length (`_blanked`). Denylist terms are
searched for again on it too (`projet zetaPERSON_1`). What that pass finds clear of the blanked characters
is added to the first pass. Adding only, never replacing: `PERSON_1@example.com` is still the e-mail the
first pass found. People, places and organizations aren't searched again: a name glued to a placeholder
(`SamiPERSON_1`) stays as the strict boundaries decide (`core/boundaries.py`, #87). A value found this way
is often glued to a placeholder once masked (`PHONE_1PERSON_1`, `PERSON_1PHONE_1`, `CUSTOM_1PERSON_1`), or
to letters on its left (`telPHONE_1`): restore doesn't write those back, so the reply keeps the placeholder,
but no value went upstream (#87). The second pass only searches what no first-pass span covers, so it never
takes the resolver's pick away from a value found before. But a CIN, found by its cue alone, gives way to a
longer value that holds it whole: `carte41111111 11111111` is a card (#107). And a card is added over the
phones it holds whole when they leave some of its digits in clear (#217): in `ref 43242211 57438030abc`, the
first half is an order number after `ref`, and was sent. So is a card or a RIB over a shorter run that passed
a checksum by chance on the first pass (#219); the resolver joins them.

A phone next to another number, with no word between them (`TN59 … 8831 22 123 456`, `22123456-4242…`), is
searched for once more with the values found so far blanked out (`_beside_numbers`, #107). That adds phones,
clear of every value found. It drops one only when that phone held a CIN and the first digits of another
phone, found in its place (`07311842-22` in `CIN 07311842-22 123 456`, #208). One right against the value
before it (`06 12 34 56 78(71) 234 567`) isn't written back by restore, as above.

A structured value's placeholder is never followed by a decimal digit, which restore would read as part of
its number (`IP_ADDRESS_1` + `1` = `IP_ADDRESS_11`, another value): the span is widened over the digits right
after it (`fe80::\u03011`, a match cut inside a character's cluster), up to the next span that isn't written
as it is (`_never_before_a_digit`, #150). Names aren't widened: their surface is what linking reads (#204);
the case left is #205.

A PERSON span over several people (`Skander & Sami`) is cut between them when each starts with a listed first
name that the others don't hold (`_apart`, #82), as the last step before pseudonymizing: what is found doesn't
change, only the separators are written as they are. The span as found stays a known form, and still spreads
the words it was vouched for.

The lowercase family name right after a person (`Mootez ben salah`), which the model often misses, is masked
on its own where nothing covers it (`_with_family_names`, #83).

Fail closed (ADR-0003): if any recognizer raises, `anonymize` raises `DetectorError` and returns nothing.
A partly masked text is never produced, so a caller can't forward it by mistake.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import os
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from collections.abc import Mapping as AbcMapping
from typing import TypedDict

from nona.core.boundaries import BLANK, GLUED_PLACEHOLDER, NAME_TYPES, PROCLITICS
from nona.core.cache import DetectionCache, cache_key, fingerprint
from nona.core.canonical import canonical_tokens, compatible, name_words
from nona.core.checksums import iban_valid
from nona.core.linking import PIECE_DETECTOR
from nona.core.normalize import DROPPED, NormalizedDoc, normalize
from nona.core.observe import Stage, observer
from nona.core.pseudonymize import (
    DEFAULT_POLICIES,
    Anonymized,
    AnonymizedConversation,
    Mapping,
    Policy,
    Pseudonymizer,
    fold_surface,
    restore,
)
from nona.core.recognizers import Recognizer, default_recognizers
from nona.core.recognizers.financial import card_number
from nona.core.recognizers.gazetteer import NAMES, common_as_written
from nona.core.recognizers.ner import (
    BATCH_SIZE,
    BATCH_TEXTS,
    NER,
    NerRecognizer,
    family_after,
    first_name_at,
    place_or_org,
    size,
)
from nona.core.recognizers.phone import CUE_SCORE, date_shaped, order_cue
from nona.core.recognizers.secret import NAME as SECRET_DETECTOR
from nona.core.recognizers.secret import secret_spans
from nona.core.resolver import (
    cut_at_placeholders,
    denylist_spans,
    fill_gaps,
    known_spans,
    placeholder_holes,
    resolve,
)
from nona.core.types import EntityType, Span

# Look-ahead only takes the words of a confident PERSON span, so one weak false positive can't spread its
# words over the rest of the conversation (they become known forms).
LOOK_AHEAD_MIN_SCORE = 0.8
GAZETTEER = "gazetteer"
STRONG_CUE_SCORE = 0.95  # what the gazetteer gives a run after a strong cue (`M.`, `je m'appelle`)
# Between two names of one list of people: `Sami w Ahmed`, `Sami et Ahmed`, `سامي و أحمد`.
_AND = re.compile(r"[ \t]+(?:w|wa|et|and|و)[ \t]+")
# Between two people in one span (#82): `&` or `+`, with the spaces, quotes and markup around it. Nothing that
# is also written inside one name (`Youssef, Sami`, a line break).
_BETWEEN = re.compile(r"""(?<![\s"'*«»“”])[\s"'*«»“”]*[&+][\s"'*«»“”&+]*""")
_RETYPED = frozenset({EntityType.LOCATION, EntityType.ORGANIZATION})
# A number whose checksum says what it is, found again on the second pass (`_partly_in_clear`).
_ACCOUNTS = frozenset({EntityType.CARD, EntityType.RIB})
# Read in context, never searched again on the blanked view (#85, #87). A CUSTOM recognizer is: an ID regex
# is structured.
_PROSE = frozenset({EntityType.PERSON, EntityType.LOCATION, EntityType.ORGANIZATION})


# What may sit between a placeholder and the value it hides: blanked with the placeholder.
_JOINERS = "_-./"
# A run of digits, maybe grouped (`22 123 456`, `10.0.0.1`), with the letters glued to either end of it
# (`tel22123456`, `22123456abc`), when nothing but those letters is on that side of the word: a hash or a
# random key (`3f2a91827364e5`, `ade4-6172902ed461`), letters and digits mixed, keeps its letters. The
# letters on the right are taken whole (`*+`): `ed` before `4` is no match by stopping at `e`.
_GLUED_DIGITS = re.compile(
    r"(?<![^\W\d_])(?<![0-9])(?P<left>[^\W\d_]*)(?P<digits>[0-9](?:[ .\-/]?[0-9])*)"
    r"(?=(?P<right>[^\W\d_]*+)(?![0-9]))"
)
_NUMBER_GAP = 4  # characters libphonenumber lets stand between two groups of one number
_GLUED_DIGITS_MIN = 4  # digits in the run: no personal value is shorter (`1.2.3.4`)


def _gluing(c: str, *, right: bool = False) -> bool:
    return c.isalnum() or c in DROPPED or (right and c == "+")


def _blank(mask: bytearray, doc: NormalizedDoc, start: int, end: int) -> bool:
    """Marks the original characters of `doc.text[start:end]` in `mask`; whether there were any."""
    if start < end:
        a, b = doc.origin[start][0], doc.origin[end - 1][1]
        mask[a:b] = b"\x01" * (b - a)
    return start < end


def _blanked(doc: NormalizedDoc, *, digits: bool = True) -> tuple[NormalizedDoc, bytearray] | None:
    """`doc` with what may hide a value turned into `BLANK`, and the blanked original characters; `None` when
    nothing does, so most messages cost no second pass. Same length and origins, so spans found in it map
    back to the original text. Linear in the text's length. Two things are blanked:
    - a typed placeholder (`GLUED_PLACEHOLDER`) and the `_`, `-`, `.` and `/` glued to either side, when a
      character a value can end or start with is next to that (a letter, a digit, what normalization drops,
      `+` on the right), or the placeholder itself touches a `_` or `-`: `Merci PERSON_1.` needs nothing,
      `PERSON_1.10.1.2.3` does (#85, #93);
    - the letters glued to a run of digits (`_GLUED_DIGITS`): `22123456abc`, `tel22123456`,
      `22123456person_1`, a lower-case placeholder being just a word (#93). Not an order cue in front
      (`commande22123456`): an order number, left as it is, as after `commande ` (`recognizers/phone.py`).
      Nor an IBAN's country code (`ibanTN59…abc`): blanked, it would hide the IBAN. Only with `digits`.
    """
    text = doc.original
    mask = bytearray(len(text))
    glued = False
    for m in GLUED_PLACEHOLDER.finditer(text):
        start, end = m.span()
        while start and text[start - 1] in _JOINERS and not mask[start - 1]:
            start -= 1
        while end < len(text) and text[end] in _JOINERS:
            end += 1
        mask[start:end] = b"\x01" * (end - start)
        glued = (
            glued
            or (start > 0 and _gluing(text[start - 1]))
            or (end < len(text) and _gluing(text[end], right=True))
            or (m.start() > 0 and text[m.start() - 1] in "_-")
            or (m.end() < len(text) and text[m.end()] in "_-")
        )
    # Scanned once placeholders are blanked: the `1` of `PERSON_1abc22123456` isn't part of the value's word.
    stage = _apply(doc, mask) if glued else doc.text
    for m in _GLUED_DIGITS.finditer(stage) if digits else ():
        if (m["left"] or m["right"]) and sum(c.isdigit() for c in m["digits"]) >= _GLUED_DIGITS_MIN:
            left_end = m.end("left")
            if (
                len(m["left"]) >= 2
                and iban_valid(m["left"][-2:] + m["digits"])
                and not card_number(m["digits"])  # a card stays a card, redacted: mod 97 passes 1 in 97
            ):
                left_end -= 2
            if not order_cue(m["left"]):
                glued = _blank(mask, doc, m.start("left"), left_end) or glued
            glued = _blank(mask, doc, m.end("digits"), m.end("digits") + len(m["right"])) or glued
    if not glued:
        return None
    return NormalizedDoc(text, _apply(doc, mask), doc.origin), mask


def _beside_numbers(doc: NormalizedDoc, found: Sequence[Span]) -> tuple[NormalizedDoc, bytearray] | None:
    """`doc` with the structured values in `found` turned into `BLANK`, and the original characters of every
    span in `found`, names included: a phone found on that view may touch none of them (`Zorgati22 123 456` is
    a name). `None` when no digit outside them sits next to a number among them, at most `_NUMBER_GAP`
    characters away on the same line. libphonenumber reads `4242 4242 4242 4242 22 123 456` as one number,
    which is no phone, and never tries the phone alone (#107). Linear in the text's length."""
    text = doc.original
    hidden, taken = bytearray(len(text)), bytearray(len(text))
    numbers = [s for s in found if s.type not in _PROSE]
    for s in numbers:
        hidden[s.start : s.end] = b"\x01" * len(s)
    for s in found:
        taken[s.start : s.end] = b"\x01" * len(s)

    def digit_from(i: int, step: int) -> bool:
        for _ in range(_NUMBER_GAP + 1):
            if not 0 <= i < len(text) or text[i].isalpha() or text[i] in "\r\n":
                return False
            if text[i].isdecimal():
                return not taken[i]
            i += step
        return False

    if not any(
        (text[s.end - 1].isdecimal() and digit_from(s.end, 1))
        or (text[s.start].isdecimal() and digit_from(s.start - 1, -1))
        for s in numbers
    ):
        return None
    return NormalizedDoc(text, _apply(doc, hidden), doc.origin), taken


def _holding_a_cin(found: Sequence[Span]) -> list[Span]:
    """The phones in `found` that hold a CIN and go on past it: libphonenumber may have taken the first digits
    of the next number (`07311842-22` in `CIN 07311842-22 123 456`, #208)."""
    cins = sorted((s.start, s.end) for s in found if s.type is EntityType.NATIONAL_ID)
    held: list[Span] = []
    for s in found:
        if s.type is EntityType.PHONE:
            i = bisect_left(cins, (s.start, 0))
            if i < len(cins) and cins[i][1] < s.end:
                held.append(s)
    return held


def _partly_in_clear(text: str, accounts: Sequence[Span], found: Sequence[Span]) -> list[Span]:
    """The `accounts` (cards and RIBs) that `found` would send in part: those with a digit under none of its
    spans, when all that overlaps them is
    - another card or RIB, a shorter run whose checksum passed by chance (`2022 4242 4242 4242` in
      `ref2022 4242 4242 4242 4242kg`, #219): the resolver joins the two;
    - a phone or a CIN, held whole (#217). A RIB needs a card or a RIB there too: one read by chance must not
      replace the phones it holds (#210).
    A RIB over a card comes out of here as a card: either may be the one read by chance, and a card redacted
    so far must not reach the mapping. A phone after an order cue covers nothing: it is written as it is
    (`CUE_SCORE`). Linear in the text's length and the spans'."""
    covered, other, inside, card, rib = (bytearray(len(text) + 1) for _ in range(5))
    for s in found:
        if s.score > CUE_SCORE:
            covered[s.start : s.end] = b"\x01" * len(s)
        if s.type in (EntityType.PHONE, EntityType.NATIONAL_ID):
            inside[s.start + 1 : s.end] = b"\x01" * (len(s) - 1)
        else:
            marks = {EntityType.CARD: card, EntityType.RIB: rib}.get(s.type, other)
            marks[s.start : s.end] = b"\x01" * len(s)
    out: list[Span] = []
    for a in accounts:
        if inside[a.start] or inside[a.end] or any(other[a.start : a.end]):
            continue
        if not any(text[i].isdecimal() and not covered[i] for i in range(a.start, a.end)):
            continue
        if a.type is EntityType.CARD or any(card[a.start : a.end]):
            out.append(dataclasses.replace(a, type=EntityType.CARD))
        elif any(rib[a.start : a.end]):
            out.append(a)
    return out


def _cut_in_two(phone: Span, others: Sequence[Span]) -> bool:
    """Whether one of `others`, sorted by start, starts inside `phone` and ends after it."""
    i = bisect_right(others, phone.start, key=lambda s: s.start)
    while i < len(others) and others[i].start < phone.end:
        if others[i].end > phone.end:
            return True
        i += 1
    return False


def _apply(doc: NormalizedDoc, mask: bytearray) -> str:
    """`doc.text` with every character whose original is marked in `mask` turned into `BLANK`."""
    return "".join(BLANK if any(mask[a:b]) else c for c, (a, b) in zip(doc.text, doc.origin, strict=True))


def _cased(word: str) -> bool:
    """Whether the word's script has capitals (Latin, Cyrillic…), as opposed to Arabic."""
    return any(c.lower() != c.upper() for c in word)


def _as_people(
    text: str, recognized: Sequence[Span], known: Sequence[tuple[EntityType, str]], propagated: Sequence[Span]
) -> list[Span]:
    """Model LOCATION and ORGANIZATION spans that fit a known person, as PERSON (module docstring)."""
    people = [canonical_tokens(surface) for etype, surface in known if etype is EntityType.PERSON]
    people += [canonical_tokens(s.text_in(text)) for s in propagated if s.type is EntityType.PERSON]
    people += [canonical_tokens(s.text_in(text)) for s in recognized if s.type is EntityType.PERSON]
    people = [t for t in people if t]
    if not people:
        return list(recognized)
    every = frozenset[str]().union(*people)
    places = [s for s in recognized if s.detector == GAZETTEER and s.type is EntityType.LOCATION]
    persons = sorted((s for s in recognized if s.type is EntityType.PERSON), key=lambda s: s.end)
    out: list[Span] = []
    for s in recognized:
        if (
            s.type in _RETYPED
            and s.detector == NER
            and not any(s.overlaps(p) for p in places)
            and not place_or_org(text, s.start, s.end)
        ):
            tokens = canonical_tokens(s.text_in(text))
            if s.type is EntityType.ORGANIZATION:
                fits = bool(tokens) and tokens <= every
            else:
                fits = any(compatible(tokens, t) for t in people) or any(
                    _AND.fullmatch(text, p.end, s.start) for p in persons if p.end < s.start
                )
            if fits:
                s = Span(s.start, s.end, EntityType.PERSON, s.score, s.detector)
        out.append(s)
    return out


def _with_family_names(text: str, spans: list[Span], allowed: Collection[str]) -> list[Span]:
    """`spans` (resolved: sorted, apart), and the lowercase family name right after each person where no span
    covers it (#83, `family_after`): `Mootez` + `ben zghal`. A piece (`core/linking.py`): masked on its own,
    it links to no one and is never searched for, so it can't merge two people of one family, and restore
    writes back what was there even when the word is no name. It only covers what was in clear."""
    out: list[Span] = []
    for i, span in enumerate(spans):
        out.append(span)
        if span.type is not EntityType.PERSON or span.detector == PIECE_DETECTOR:
            continue
        family = family_after(text, span.end)
        if family is None or (i + 1 < len(spans) and spans[i + 1].start < family[1]):
            continue
        # the allowlist is "never mask" (FR-5): the whole name, or the family name alone
        if " ".join(text[span.start : family[1]].casefold().split()) in allowed:
            out.pop()
        elif " ".join(text[slice(*family)].casefold().split()) not in allowed:
            out.append(Span(*family, EntityType.PERSON, span.score, PIECE_DETECTOR))
    return out


def _apart(
    text: str, spans: Sequence[Span], seeds: dict[Span, frozenset[str]]
) -> tuple[list[Span], dict[Span, frozenset[str]], dict[Span, Span]]:
    """Each PERSON span over several people cut between them (`_BETWEEN`, #82), its seeds shared out, and the
    whole span each piece comes from. Only when every piece starts with a listed first name that no other
    piece holds: a piece becomes a person of its own, looked for in every later message, so `Sami Zorgati &
    Fils` must not make one of `Fils`; and linking would read `Ahmed Ben Salem & Ahmed` as one person. The
    last step on resolved spans: what is found doesn't change, only the separators are written as they are.
    The whole stays a known form (`Pseudonymizer.add`): after `Skander & Sami`, `skander & sami` is masked
    too."""
    out: list[Span] = []
    whole: dict[Span, Span] = {}
    for span in spans:
        pieces: list[tuple[int, int]] = []
        if span.type is EntityType.PERSON and span.detector != PIECE_DETECTOR:
            start = span.start
            for gap in _BETWEEN.finditer(text, span.start, span.end):
                pieces.append((start, gap.start()))
                start = gap.end()
            pieces.append((start, span.end))
        words = Counter(t for a, b in pieces for t in canonical_tokens(text[a:b]))
        firsts = [first_name_at(text, a, b) for a, b in pieces]
        if len(pieces) < 2 or not all(first and all(words[t] == 1 for t in first) for first in firsts):
            out.append(span)
            continue
        shared = seeds.pop(span, frozenset[str]())
        for a, b in pieces:
            piece = dataclasses.replace(span, start=a, end=b)
            out.append(piece)
            whole[piece] = span
            if own := shared & canonical_tokens(text[a:b]):
                seeds[piece] = own
    return out, seeds, whole


def _never_before_a_digit(
    text: str, spans: list[Span], keep: set[Span]
) -> tuple[dict[Span, Span], set[Span]]:
    """Each structured value (an IP, an IBAN, a CIN…: not a name) widened over the decimal digits right after
    it, so its placeholder is never followed by one (#150): restore reads `\\d` right after a placeholder as
    part of its number. `fe80::\\u0301`, a match cut inside the `:` cluster of `fe80::\\u03011`, gave
    `IP_ADDRESS_1` + `1`, restored as the 11th address. Only a digit right there counts: restore's number ends
    at anything else, a mark included, so digits past another mark (`fe80::\\u03011\\u03012`) stay as the
    recognizer left them. Widening masks more, never less (ADR-0003); a redacted span (`[CARD]`) is widened
    too, so the digits glued to it are gone with it.

    Names (`NAME_TYPES`) aren't widened: a widened name becomes the person's surface, which linking,
    propagation and restore all read (#204). So a name ending in a mark glued to digits (`Ìfẹ́12`) still gives
    `PERSON_1` + `12` = `PERSON_112`: restore leaves it as written while that number isn't issued (the name
    doesn't come back), and writes the 112th person once it is (#205).

    The widening stops at the next span that gets a placeholder or a `[TYPE]`, which then follows; a span
    written as it is (`keep`, an ORGANIZATION) doesn't stop it: one the widening reaches is dropped, its
    digits masked with the value. Returns the spans that change, and those dropped."""
    ordered = sorted(spans, key=lambda s: s.start)
    limits: list[int] = []
    limit = len(text)
    for span in reversed(ordered):  # each span's limit: the start of the next one that isn't kept
        limits.append(limit)
        if span not in keep:
            limit = span.start
    limits.reverse()
    widened: dict[Span, Span] = {}
    dropped: set[Span] = set()
    for k, span in enumerate(ordered):
        if span in keep or span.type in NAME_TYPES:
            continue
        end = span.end
        while end < limits[k] and text[end].isdecimal():
            end += 1
        if end == span.end:
            continue
        widened[span] = dataclasses.replace(span, end=end)
        j = k + 1
        while j < len(ordered) and ordered[j].start < end:  # only kept spans lie before the limit
            dropped.add(ordered[j])
            j += 1
    return widened, dropped


def _hidden(text: str, secrets: Sequence[tuple[int, int]]) -> str:
    """`text` with each secret turned into line breaks, same length: what the recognizers read (#230). A
    line break is what no value, name or cue goes across."""
    parts: list[str] = []
    at = 0
    for start, end in secrets:
        parts += [text[at:start], "\n" * (end - start)]
        at = end
    return "".join([*parts, text[at:]])


def _cut(text: str, span: Span, holes: Sequence[tuple[int, int]], starts: Sequence[int]) -> list[Span] | None:
    """`span` without what `holes` cover (sorted and apart, `starts` their starts): `None` when they don't
    touch it, else its pieces, each trimmed and kept only if it holds a letter or a digit."""
    i = max(bisect_right(starts, span.start) - 1, 0)
    pieces: list[tuple[int, int]] = []
    at = span.start
    touched = False
    while i < len(holes) and holes[i][0] < span.end:
        start, end = holes[i]
        if end > at:
            touched = True
            if start > at:
                pieces.append((at, start))
            at = end
        i += 1
    if not touched:
        return None
    out: list[Span] = []
    for a, b in [*pieces, (at, span.end)]:
        while a < b and text[a].isspace():
            a += 1
        while a < b and text[b - 1].isspace():
            b -= 1
        if any(c.isalnum() for c in text[a:b]):
            out.append(dataclasses.replace(span, start=a, end=b))
    return out


def _with_secrets(
    text: str, spans: list[Span], seeds: dict[Span, frozenset[str]], secrets: Sequence[tuple[int, int]]
) -> tuple[list[Span], dict[Span, frozenset[str]]]:
    """`spans` and the secrets, as SECRET spans. The recognizers read the text with the secrets hidden
    (`_hidden`), so a span of theirs holds no part of one; a span that reaches across one all the same (a
    model's, over the words on both sides) is cut to those words and loses its seeds."""
    starts = [start for start, _ in secrets]
    out: list[Span] = []
    for span in spans:
        pieces = _cut(text, span, secrets, starts)
        if pieces is None:
            out.append(span)
        else:
            seeds.pop(span, None)
            out.extend(pieces)
    out.extend(Span(start, end, EntityType.SECRET, 1.0, SECRET_DETECTOR) for start, end in secrets)
    return sorted(out, key=lambda s: s.start), seeds


def _and_as_written(text: str, spans: list[Span], written: Sequence[Span]) -> list[Span]:
    """`spans`, and what `written` covers outside them. `written` is what the message gives when read with
    its secrets in place, as before #230. A token is taken as far as its characters go, so it can take the
    first group of a value glued to it by one of them, or the cue the value needs: after
    `<key>-4242 4242 4242 4242` or `<key>.Dr Hazem Drira`, the rest would go out, where reading the text as
    written masks it. So whatever that reading masks stays masked, under its own type. Not in every case:
    see "Why it is off by default" in `recognizers/secret.py`."""
    holes = [(s.start, s.end) for s in spans]
    starts = [start for start, _ in holes]
    out = list(spans)
    for span in written:
        pieces = _cut(text, span, holes, starts)
        out.extend([span] if pieces is None else pieces)
    return sorted(out, key=lambda s: s.start)


def _behind_clitics(text: str, recognized: Sequence[Span], propagated: Sequence[Span]) -> list[Span]:
    """A recognizer name span that is a propagated form behind one or two Arabic clitics, maybe with what
    normalization drops around them (`لـ`, `لِ`), starts at the form (module docstring), so `لزكرياء` links to
    `زكرياء` and restores with its clitic in place."""
    starts = {(p.start, p.end) for p in propagated}
    out: list[Span] = []
    for s in recognized:
        i, proclitics = s.start, 0
        while s.detector != GAZETTEER and i < s.end and (text[i] in DROPPED or text[i] in PROCLITICS):
            proclitics += text[i] in PROCLITICS
            i += 1
            if 1 <= proclitics <= 2 and (i, s.end) in starts:
                s = Span(i, s.end, s.type, s.score, s.detector)
                break
            if proclitics > 2:
                break
        out.append(s)
    return out


class ResolveOptions(TypedDict):
    """What `resolve` takes from a `Nona`'s configuration."""

    min_score: float
    allowlist: Sequence[str]
    redacted: frozenset[EntityType]
    kept_as_is: frozenset[EntityType]


class DetectorError(RuntimeError):
    """A recognizer failed. Nothing may be sent upstream (ADR-0003); the proxy turns this into HTTP 503."""

    def __init__(self, detector: str) -> None:
        # The message names the detector only. The cause stays attached for debugging, but the text being
        # analysed is never copied into the message (deep dive G).
        super().__init__(f"recognizer {detector!r} failed")
        self.detector = detector


class Nona:
    def __init__(
        self,
        recognizers: Sequence[Recognizer] | None = None,
        *,
        policies: AbcMapping[EntityType, Policy] | None = None,
        allowlist: Sequence[str] = (),
        denylist: Sequence[str] = (),
        min_score: float = 0.5,
        cache: DetectionCache | None = None,
    ) -> None:
        """`cache` holds recognizer spans per message (`core/cache.py`). Each `Nona` gets its own unless one
        is passed; several instances may share one, as the key covers their recognizers' configuration."""
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be in [0, 1]")
        folded_allow = {" ".join(t.casefold().split()) for t in allowlist}
        clash = sorted(t for t in denylist if " ".join(t.casefold().split()) in folded_allow)
        if clash:
            raise ValueError(f"terms both allowed and denied: {clash}")
        self._recognizers = list(default_recognizers() if recognizers is None else recognizers)
        self._policies = dict(DEFAULT_POLICIES if policies is None else policies)
        # `policies` replaces the defaults, but secrets stay off unless it lists them, as in the defaults
        # (#230): a caller that lists other types only sends what it sent before this type existed.
        self._policies.setdefault(EntityType.SECRET, Policy.KEEP)
        if self._policies[EntityType.SECRET] is Policy.KEEP and any(
            EntityType.SECRET in r.supported_types for r in self._recognizers
        ):
            # Its spans would be kept as written over the names and numbers they hold or touch.
            raise ValueError(
                "a recognizer reports SECRET while the policies keep it: set SECRET to redact, or remove it"
            )
        self._resolving = ResolveOptions(
            min_score=min_score,
            allowlist=tuple(allowlist),
            redacted=frozenset(t for t, p in self._policies.items() if p is Policy.REDACT),
            kept_as_is=frozenset(t for t, p in self._policies.items() if p is Policy.KEEP),
        )
        self._denylist = tuple(denylist)
        self._allowed = frozenset(folded_allow)
        self._cache = DetectionCache() if cache is None else cache
        self._fingerprint = fingerprint(self._recognizers)

    def with_own_cache(self) -> Nona:
        """The same configuration (the same recognizer objects, so a model is not loaded twice) with an
        empty cache of its own, sized like this one: a control run that must not read back another run's
        detections."""
        twin = copy.copy(self)
        twin._cache = self._cache.empty_like()
        return twin

    def detect(self, text: str) -> list[Span]:
        """Resolved spans over `text`, as `anonymize` uses them: the policies say which spans are written as
        they are (an ORGANIZATION), and the others are widened over the digits right after them (#150)."""
        return self._detect(text, ())[0]

    def _detect(
        self,
        text: str,
        known: Iterable[tuple[EntityType, str]],
        seeds: AbcMapping[str, frozenset[str]] | None = None,
    ) -> tuple[list[Span], dict[Span, frozenset[str]], dict[Span, Span]]:
        """Resolved spans, the seeds of each PERSON span (see the module docstring), and each widened span's
        span before widening (`_never_before_a_digit`, #150). `seeds` are the earlier messages'
        (`Pseudonymizer.seeds`)."""
        watch = observer()
        with watch.stage(Stage.NORMALIZE):
            # Secrets first (#230): the recognizers read the text without them, so nothing else can hold,
            # cut or carry one. With `SECRET: keep` they are not looked for at all: the text is read as if
            # this type didn't exist.
            secrets = self._secrets(text)
            read = _hidden(text, secrets) if secrets else text
            doc = normalize(read)
        with watch.stage(Stage.DETECT):
            known = list(known)
            spans, span_seeds = self._detect_in(doc, read, known, seeds)
            if secrets:
                spans, span_seeds = _with_secrets(text, spans, span_seeds, secrets)
                written, _ = self._detect_in(normalize(text), text, known, seeds)
                masked = [s for s in written if self._policies.get(s.type) is not Policy.KEEP]
                spans = _and_as_written(text, spans, masked)
            spans, span_seeds, whole = _apart(text, spans, span_seeds)
            spans = _with_family_names(read, spans, self._allowed)
            keep = {s for s in spans if self._policies.get(s.type) is Policy.KEEP}
            widened, dropped = _never_before_a_digit(text, spans, keep)
            if not widened:
                return spans, span_seeds, whole
            return (
                [widened.get(s, s) for s in spans if s not in dropped],
                {widened.get(s, s): t for s, t in span_seeds.items() if s not in dropped},
                whole | {w: s for s, w in widened.items()},
            )

    def _secrets(self, text: str) -> list[tuple[int, int]]:
        if self._policies.get(EntityType.SECRET) is Policy.KEEP:
            return []
        # the allowlist is "never mask" (FR-5): a documentation example listed there stays
        return [
            (a, b)
            for a, b in secret_spans(text)
            if " ".join(text[a:b].casefold().split()) not in self._allowed
        ]

    def _ahead(self, messages: Sequence[str]) -> Iterator[Nona]:
        """For each message, the `Nona` to detect it with: this one, or a copy whose NER model has already
        read it with the next short messages that aren't in the cache (#166). Only the model's predictions are
        made ahead: each message then goes through the same steps as alone, cache lookup included, and a text
        missed here is read when its turn comes.

        Lazy, and at most `BATCH_TEXTS` texts at a time: the messages read are detected and cached before the
        next ones are read, so a request that times out or fails leaves most of its work to the retry. A text
        too big to share a model call is left to its turn."""
        if not any(isinstance(r, NerRecognizer) and r.batches for r in self._recognizers):
            yield from itertools.repeat(self, len(messages))
            return
        done = 0
        while done < len(messages):
            texts: dict[str, None] = {}  # what `_detect` gives the recognizers
            end = done
            while end < len(messages) and len(texts) < BATCH_TEXTS:
                text = messages[end]
                read = [_hidden(text, secrets), text] if (secrets := self._secrets(text)) else [text]
                for t in read:
                    if 2 * size(t) <= BATCH_SIZE and cache_key(self._fingerprint, t) not in self._cache:
                        texts[t] = None
                end += 1
            yield from itertools.repeat(self._having_read(list(texts)), end - done)
            done = end

    def _having_read(self, texts: Sequence[str]) -> Nona:
        """This `Nona`, its NER model having read `texts` together; itself when there are not two. Fail
        closed, as in `_recognize`."""
        if len(texts) < 2:
            return self
        watch = observer()
        twin = copy.copy(self)
        twin._recognizers = list(self._recognizers)
        with watch.stage(Stage.DETECT):
            for i, recognizer in enumerate(self._recognizers):
                if isinstance(recognizer, NerRecognizer) and recognizer.batches:
                    try:
                        with watch.recognizer(recognizer.name):
                            twin._recognizers[i] = recognizer.ahead(texts)
                    except Exception as exc:
                        raise DetectorError(recognizer.name) from exc
        return twin

    def _detect_in(
        self,
        doc: NormalizedDoc,
        text: str,
        known: Iterable[tuple[EntityType, str]],
        seeds: AbcMapping[str, frozenset[str]] | None,
    ) -> tuple[list[Span], dict[Span, frozenset[str]]]:
        known = list(known)
        propagated = known_spans(doc, known)
        recognized = self._recognize(doc, text)
        recognized = _behind_clitics(text, _as_people(text, recognized, known, propagated), propagated)
        candidates: list[Span] = self._denied(doc) + propagated
        # A span kept as is (an ORGANIZATION, by default) must not hide a value already masked earlier:
        # `Clinique Ahmed Ben Salem` after `Ahmed Ben Salem` was issued would send the name in clear.
        candidates.extend(
            s
            for s in recognized
            if self._policies.get(s.type) is not Policy.KEEP or not any(s.overlaps(p) for p in propagated)
        )
        spans = resolve(candidates, text, pieces=False, **self._resolving)
        words, span_seeds = self._look_ahead_words(text, spans, recognized, seeds or {})
        # It fills gaps only, never retyping a detection, except a span kept as is (an ORGANIZATION): that
        # one gives way, so `… de la Clinique Ahmed Ben Salem` doesn't send a name found in this message.
        keep = {s for s in spans if self._policies.get(s.type) is Policy.KEEP}
        extra = [
            c
            for c in known_spans(doc, words, detector="look-ahead")
            if not any(c.overlaps(s) for s in spans if s not in keep)
        ]
        if not extra:
            return self._fill_gaps(spans, candidates, text), span_seeds
        hiding = {k for k in keep if any(k.overlaps(c) for c in extra)}
        kept = [s for s in spans if s not in hiding]
        final = resolve([*kept, *extra], text, pieces=False, **self._resolving)
        kept_spans = set(final)
        seeds_kept = {s: t for s, t in span_seeds.items() if s in kept_spans}
        return self._fill_gaps(final, [*candidates, *extra], text), seeds_kept

    def _denied(self, doc: NormalizedDoc) -> list[Span]:
        """Denylist terms, also where a typed placeholder glued to one hid it (`projet zetaPERSON_1`, #93),
        as the structured recognizers' second pass finds them. Not letters glued to digits: a term is matched
        as whole words, and `zeta2024` is another word than `zeta`."""
        found = denylist_spans(doc, self._denylist)
        blanked = _blanked(doc, digits=False) if self._denylist else None
        if blanked is None:
            return found
        view, mask = blanked
        for s in found:
            mask[s.start : s.end] = b"\x01" * (s.end - s.start)
        return found + [s for s in denylist_spans(view, self._denylist) if not any(mask[s.start : s.end])]

    def _fill_gaps(self, spans: list[Span], candidates: Sequence[Span], text: str) -> list[Span]:
        """The pieces of the names that lost a partial overlap, in what nothing covers once the look-ahead
        has run (`core/resolver.py`, step 5, #89): they never change a span kept, nor what the look-ahead
        finds. A piece carries no seeds, so it never spreads."""
        options = self._resolving
        return fill_gaps(
            spans, candidates, text, min_score=options["min_score"], allowlist=options["allowlist"]
        )

    @staticmethod
    def _look_ahead_words(
        text: str,
        spans: Sequence[Span],
        recognized: Sequence[Span],
        seeds: AbcMapping[str, frozenset[str]],
    ) -> tuple[list[tuple[EntityType, str]], dict[Span, frozenset[str]]]:
        """Look-ahead (ADR-0004, step 4): the forms to search for in this message, and each PERSON seeds.

        A confident detection gives its full form and its name words: a bare first name before the full name
        is caught too. Names that are also ordinary words (`Mabrouk`, congratulations; `Amal`, hope) are never
        spread by look-ahead: the gazetteer's context rules decide on each occurrence (a capitalized one is
        masked anyway, at 0.5 at the start of a sentence). In a script without capitals (Arabic), a word has
        no capital to vouch for it, so only listed names spread: `محمد الثاني` must not make every `الثاني`
        ("the second") a name.
        """

        def spreadable(word: str) -> bool:
            tokens = canonical_tokens(word)
            cased = _cased(word)
            # as written: an Arabic name found in this message spreads to its bare mentions, as before #50
            return not any(common_as_written(t, cased) for t in tokens) and (cased or tokens <= NAMES)

        # The resolver may keep a propagated form over the recognizer span at the same place: the recognizer
        # still vouches for it. Recognizer spans are cut at typed placeholders as the resolver cuts them.
        confident: dict[tuple[int, int], list[Span]] = {}
        holes = placeholder_holes(text)
        for r in recognized:
            if r.type is EntityType.PERSON and r.score >= LOOK_AHEAD_MIN_SCORE:
                for piece in cut_at_placeholders(r, text, holes):
                    confident.setdefault((piece.start, piece.end), []).append(piece)

        words: list[tuple[EntityType, str]] = []
        span_seeds: dict[Span, frozenset[str]] = {}
        for s in spans:
            if s.type is not EntityType.PERSON:
                continue
            surface = s.text_in(text)
            parts = [w for w in name_words(surface) if spreadable(w)]
            vouched: list[str] = []
            for r in confident.get((s.start, s.end), []):
                listed_only = r.detector == GAZETTEER and r.score < STRONG_CUE_SCORE
                vouched += [w for w in parts if not listed_only or canonical_tokens(w) <= NAMES]
            if confident.get((s.start, s.end)) and spreadable(surface):
                words.append((EntityType.PERSON, surface))
            if s.detector == "propagation":
                inherited = seeds.get(fold_surface(surface), frozenset[str]())
                vouched += [w for w in parts if inherited and canonical_tokens(w) <= inherited]
            vouched = list(dict.fromkeys(vouched))
            words.extend((EntityType.PERSON, w) for w in vouched)
            tokens = frozenset(t for w in vouched for t in canonical_tokens(w))
            if tokens:
                span_seeds[s] = tokens
        return words, span_seeds

    def _recognize(self, doc: NormalizedDoc, text: str) -> tuple[Span, ...]:
        """Every recognizer's spans for one message, from the cache when this text was seen with this config.

        Fail closed: if a recognizer raises, nothing is cached and `DetectorError` propagates.
        """
        watch = observer()
        key = cache_key(self._fingerprint, text)
        cached = self._cache.get(key)
        watch.cache(hit=cached is not None)
        if cached is not None:
            return cached
        found: list[Span] = []
        for recognizer in self._recognizers:
            try:
                with watch.recognizer(recognizer.name):
                    found.extend(recognizer.detect(doc))
            except Exception as exc:
                raise DetectorError(recognizer.name) from exc
        blanked = _blanked(doc)
        accounts: list[Span] = []
        if blanked is not None:
            # Only where no first-pass span lies: a longer span cutting into one (an e-mail into a phone)
            # would win the resolver and leave the rest of it in clear. A CIN may be held whole, not cut
            # (module docstring): `cut[i]` says one goes on across `i`.
            view, mask = blanked
            cut = bytearray(len(text) + 1)
            cins = {(s.start, s.end) for s in found if s.type is EntityType.NATIONAL_ID}
            for s in found:
                if (s.start, s.end) in cins:  # the CIN, or a phone on the same digits, which it beats
                    cut[s.start + 1 : s.end] = b"\x01" * (len(s) - 1)
                else:
                    mask[s.start : s.end] = b"\x01" * len(s)
            for recognizer in self._recognizers:
                if not recognizer.supported_types - _PROSE:
                    continue
                try:
                    with watch.recognizer(recognizer.name):
                        more = recognizer.detect(view)
                except Exception as exc:
                    raise DetectorError(recognizer.name) from exc
                found.extend(
                    s
                    for s in more
                    if s.type not in _PROSE
                    and not any(mask[s.start : s.end])
                    and not (cut[s.start] or cut[s.end])
                )
                accounts.extend(s for s in more if s.type in _ACCOUNTS)
        numbers = doc if blanked is None else blanked[0]
        if held := set(_holding_a_cin(found)):
            # One gives way only to a phone that starts inside it and ends after it: what it cut in two. The
            # phones found in its place are kept: blanked in the search below, they can't hide another one.
            others = self._phones_beside(numbers, [s for s in found if s not in held])
            kept = [s for s in found if s not in held or not _cut_in_two(s, others)]
            if len(kept) < len(found):
                covered = {i for s in kept for i in range(s.start, s.end)}
                found = kept + [o for o in others if covered.isdisjoint(range(o.start, o.end))]
        found.extend(self._phones_beside(numbers, found))
        # Once every phone is known: a card read by chance may start inside one that only that search finds.
        if split := _partly_in_clear(text, accounts, found):
            found.extend(split)
            found.extend(self._phones_beside(numbers, found))
        # All the date-like numbers of the message are let through, or none (#105): each search above judged
        # only those it saw, and a number masked in one place and written in another tells its placeholder.
        dates = {s for s in found if s.type is EntityType.PHONE and date_shaped(s.text_in(text))}
        if any(s.score > CUE_SCORE for s in dates):
            found = [dataclasses.replace(s, score=1.0) if s in dates else s for s in found]
        self._cache.put(key, found)
        return tuple(found)

    def _phones_beside(self, doc: NormalizedDoc, found: Sequence[Span]) -> list[Span]:
        """The phones next to a number in `found` that only show once it is blanked (`_beside_numbers`)."""
        beside = _beside_numbers(doc, found)
        if beside is None:
            return []
        view, taken = beside
        phones: list[Span] = []
        for recognizer in self._recognizers:
            if EntityType.PHONE not in recognizer.supported_types:
                continue
            try:
                with observer().recognizer(recognizer.name):
                    more = recognizer.detect(view)
            except Exception as exc:
                raise DetectorError(recognizer.name) from exc
            phones.extend(s for s in more if s.type is EntityType.PHONE and not any(taken[s.start : s.end]))
        return sorted(phones, key=lambda s: s.start)

    @classmethod
    def from_config(cls, path: str | os.PathLike[str] | None = None, *, policy: str = "default") -> Nona:
        """A `Nona` from `nona.yaml` (02 §5), with the policy profile `policy`; the defaults when `path` is
        `None`. Loads the NER model unless the config says `detection.ner: disabled`, and raises
        `nona.models.ModelError` if it can't (ADR-0003); a bad config raises `nona.config.ConfigError`.

        The one place `core` reaches up: reading YAML and validating it (pydantic) live in `nona.config`,
        imported only when this is called, so importing `core` stays free of them."""
        from pathlib import Path

        from nona.config import ConfigError, build, load_config

        profiles = build(load_config(None if path is None else Path(path))).profiles
        if policy not in profiles:
            raise ConfigError(f"no policy profile {policy!r} in the config")
        return profiles[policy]

    @property
    def cache(self) -> DetectionCache:
        return self._cache

    def anonymize(self, text: str) -> Anonymized:
        return self.anonymize_messages([text]).messages[0]

    def anonymize_messages(self, messages: Sequence[str]) -> AnonymizedConversation:
        """Anonymize a conversation with one shared mapping. Causal: message `i` depends only on `0..i`."""
        pseudonymizer = Pseudonymizer(self._policies)
        for text, ready in zip(messages, self._ahead(messages), strict=True):
            spans, seeds, unwidened = ready._detect(
                text, pseudonymizer.known_surfaces(), pseudonymizer.seeds()
            )
            pseudonymizer.add(text, spans, seeds, unwidened)
        with observer().stage(Stage.REWRITE):
            return pseudonymizer.result()

    @staticmethod
    def restore(text: str, mapping: Mapping) -> str:
        return restore(text, mapping)
