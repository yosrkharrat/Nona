"""Placeholders in, real values out: the pseudonymizer and the non-streaming restorer (ADR-0001, FR-6, FR-8).

Placeholders are `TYPE_n`, numbered per type by order of first appearance. Which mentions share a placeholder
is decided by the causal linker (`core/linking.py`, ADR-0004): `Ahmed` then `Ahmed Ben Salem` are one person,
and a placeholder is restored to the entity's longest surface form. A `Pseudonymizer` keeps that state for one
conversation; `pseudonymize()` is the one-message case.

Restoration is tolerant, as models mangle placeholders (`person 1`, `PERSON 1`), but it only touches numbers
that were actually issued. Numbers that already appear in the input (a user who literally wrote `PERSON_1`)
are never issued, so restoring can't rewrite what the user typed. A placeholder typed *after* its number was
issued (`PHONE_1` in message 3) can't be reserved any more: it becomes an entity whose value is the literal
text, goes upstream as a fresh placeholder (`PHONE_2`) and is restored to exactly what the user wrote.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from nona.core.boundaries import (
    ANY_PLACEHOLDER,
    GLUED_NUMBERED,
    NAME_TYPES,
    PLACEHOLDER_LEFT,
    PROCLITICS,
    composes_after,
    loose_at,
    placeholder_regex,
    strict_at,
)
from nona.core.linking import LITERAL_DETECTOR, PIECE_DETECTOR, LinkedEntity, Linker
from nona.core.normalize import DROPPED, NormalizedDoc, normalize, normalize_cluster
from nona.core.observe import Stage, observer
from nona.core.types import Entity, EntityType, Span


class Policy(StrEnum):
    PSEUDONYMIZE = "pseudonymize"  # reversible: TYPE_n
    REDACT = "redact"  # irreversible: [TYPE]
    KEEP = "keep"  # left as is


# 02 §5. Types not listed here are pseudonymized.
DEFAULT_POLICIES: AbcMapping[EntityType, Policy] = {
    EntityType.CARD: Policy.REDACT,
    EntityType.SECRET: Policy.KEEP,  # off unless a profile asks: `redact` turns it on (#230)
    EntityType.ORGANIZATION: Policy.KEEP,
}


# Letters the case-insensitive placeholder regex takes for an ASCII one, which `upper()` doesn't map to it.
_ASCII_CASE = str.maketrans({"\u0130": "I", "\u0131": "I", "\u017f": "S", "\u212a": "K"})


def canonical_type(raw: str) -> EntityType:
    return EntityType(re.sub(r"[ _]", "_", raw.translate(_ASCII_CASE).upper()))


class Mapping:
    """Placeholder → original value. Opaque on purpose: it never prints its values (deep dive G)."""

    __slots__ = ("_values",)

    def __init__(self, values: AbcMapping[str, str]) -> None:
        self._values = dict(values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, placeholder: object) -> bool:
        return placeholder in self._values

    def __repr__(self) -> str:
        return f"<Mapping with {len(self._values)} placeholder(s)>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and self._values == other._values

    __hash__ = None  # type: ignore[assignment]  # mutable-looking value semantics, not hashable

    def value(self, placeholder: str) -> str:
        return self._values[placeholder]

    @property
    def placeholders(self) -> tuple[str, ...]:
        return tuple(self._values)


@dataclass(frozen=True, slots=True)
class Anonymized:
    text: str
    entities: tuple[Entity, ...]  # pseudonymized entities, in placeholder order
    redacted: tuple[Span, ...]  # irreversibly removed spans
    mapping: Mapping


@dataclass(frozen=True, slots=True)
class AnonymizedConversation:
    """Every message of a conversation, anonymized with one shared mapping (ADR-0004)."""

    messages: tuple[Anonymized, ...]
    mapping: Mapping

    @property
    def texts(self) -> tuple[str, ...]:
        return tuple(m.text for m in self.messages)

    def stream_restorer(self) -> StreamRestorer:
        """A restorer for an answer to this conversation that arrives in chunks (deep dive D)."""
        return StreamRestorer(self.mapping)


def fold_surface(surface: str) -> str:
    """How `Pseudonymizer.seeds` keys a surface form: normalized, spacing collapsed."""
    return " ".join(normalize(surface).text.split())


def reserved_numbers(text: str) -> list[tuple[EntityType, int]]:
    """Placeholders the user literally wrote (`PERSON_1`, `person 2`): their numbers are never issued. Also
    one glued on its left in its issued shape: `a@x.comEMAIL_1` must not go upstream as `EMAIL_1EMAIL_1`
    once the address is found (#85)."""
    found = itertools.chain(ANY_PLACEHOLDER.finditer(text), GLUED_NUMBERED.finditer(text))
    return list(dict.fromkeys((canonical_type(m.group(1)), int(m.group(2))) for m in found))


@dataclass(frozen=True, slots=True)
class _Message:
    original: str
    text: str
    linked: tuple[tuple[Span, LinkedEntity], ...]
    redacted: tuple[Span, ...]


class Pseudonymizer:
    """Pseudonymizes the messages of one conversation, in order, with one mapping (ADR-0004)."""

    def __init__(self, policies: AbcMapping[EntityType, Policy] = DEFAULT_POLICIES) -> None:
        self._policies = dict(policies)
        self._linker = Linker()
        self._messages: list[_Message] = []
        self._redacted: dict[tuple[EntityType, str], None] = {}  # redacted surfaces, for propagation
        self._unwidened: dict[tuple[EntityType, str], None] = {}  # widened values as found, for propagation
        self._cut: dict[str, list[LinkedEntity]] = {}  # folded span over several people → them (#82)

    def policy(self, etype: EntityType) -> Policy:
        """A type the policies don't list is pseudonymized, but for a secret: one is never put in a mapping
        by omission (#230)."""
        unlisted = Policy.REDACT if etype is EntityType.SECRET else Policy.PSEUDONYMIZE
        return self._policies.get(etype, unlisted)

    def known_surfaces(self) -> list[tuple[EntityType, str]]:
        """Every surface form of every pseudonymized entity so far, and every redacted value, for forward
        propagation: a redacted card must stay redacted when it comes back. A value widened over the digits
        after it (`01234567\u03018`, so its placeholder isn't followed by one, #150) also propagates as it was
        before widening: a later bare `01234567\u0301` is masked too."""
        linked = [(e.type, s) for e in self._linker.entities if e.propagates for s in e.surfaces]
        return [*linked, *self._redacted, *self._unwidened]

    def seeds(self) -> dict[str, frozenset[str]]:
        """Folded surface form → the tokens look-ahead may spread when that form is propagated (the seeds of
        every person with that form, `core/linking.py`)."""
        out: dict[str, frozenset[str]] = {}
        for e in self._linker.entities:
            if e.seeds and e.propagates:
                for surface in e.surfaces:
                    key = fold_surface(surface)
                    out[key] = out.get(key, frozenset()) | e.seeds
        for key, people in self._cut.items():
            out[key] = out.get(key, frozenset()).union(*(e.seeds for e in people))
        return out

    def add(
        self,
        original: str,
        spans: Iterable[Span],
        seeds: AbcMapping[Span, frozenset[str]] | None = None,
        unwidened: AbcMapping[Span, Span] | None = None,
    ) -> str:
        """Pseudonymize the next message from its resolved (non-overlapping) spans; return its text.

        `seeds` gives, for PERSON spans, the tokens look-ahead may spread for their entity (`seeds()`).
        `unwidened` gives, for a span widened over the digits after it, the span as found (#150): that form
        propagates too (`known_surfaces`).
        """
        ordered = sorted(spans, key=Span.sort_key)
        for a, b in itertools.pairwise(ordered):
            if a.overlaps(b):
                raise ValueError("spans must not overlap; run the resolver first")
        watch = observer()
        with watch.stage(Stage.LINK):
            kept = [s for s in ordered if self.policy(s.type) is not Policy.KEEP]
            for found in dict.fromkeys(unwidened[s] for s in kept if s in unwidened) if unwidened else ():
                self._unwidened[(found.type, found.text_in(original))] = None
            kept = sorted([*kept, *self._colliding_literals(original, kept)], key=Span.sort_key)
            reversible = [s for s in kept if self.policy(s.type) is Policy.PSEUDONYMIZE]
            seeds = seeds or {}
            linked = self._linker.link(
                original,
                reversible,
                reserved_numbers(original),
                [seeds.get(s, frozenset()) for s in reversible],
            )
            entities = dict(zip(reversible, linked, strict=True))
            together: dict[Span, list[LinkedEntity]] = {}
            for span, entity in entities.items():
                if span.type is EntityType.PERSON and unwidened and span in unwidened:
                    together.setdefault(unwidened[span], []).append(entity)
            for found, people in together.items():
                self._cut.setdefault(fold_surface(found.text_in(original)), []).extend(people)
        with watch.stage(Stage.REWRITE):
            return self._rewrite(original, kept, entities)

    def _rewrite(self, original: str, kept: list[Span], entities: dict[Span, LinkedEntity]) -> str:
        parts: list[str] = []
        pos = 0
        for span in kept:
            parts.append(original[pos : span.start])
            entity = entities.get(span)
            parts.append(entity.placeholder if entity else f"[{span.type.value}]")
            pos = span.end
        parts.append(original[pos:])
        text = "".join(parts)
        redacted = tuple(s for s in kept if s not in entities)
        for span in redacted:
            if span.detector not in (LITERAL_DETECTOR, PIECE_DETECTOR):  # neither propagates
                self._redacted[(span.type, span.text_in(original))] = None
        self._messages.append(_Message(original, text, tuple(entities.items()), redacted))
        return text

    def _colliding_literals(self, original: str, kept: list[Span]) -> list[Span]:
        """Placeholders the user wrote whose number was already issued (see `core/linking.py`).

        Also one glued to a value masked in this message, which restore will find once the value is masked:
        `4242424242424242PERSON_1` goes upstream as `[CARD]PERSON_1`, and `EMAIL_1٢٢…` (a phone in
        Arabic-Indic digits) as `EMAIL_1PHONE_1`, #85. Left as is, restore would write the earlier
        `PERSON_1` or `EMAIL_1` there. Judged on the text as it goes upstream, each value masked here standing
        in as a placeholder of its type, with the boundaries restore holds that type to: strict for names,
        so `PERSON_1PHONE_1` and `a@x.comـPERSON_1` keep the number the user typed, as restore leaves them
        (#93).
        """
        parts: list[str] = []
        pieces: list[tuple[int, int, int]] = []  # unchanged pieces: upstream start, original start, length
        pos = up = 0
        for k in kept:  # sorted, not overlapping
            pieces.append((up, pos, k.start - pos))
            token = f"[{k.type.value}]" if self.policy(k.type) is Policy.REDACT else f"{k.type.value}_1"
            parts += [original[pos : k.start], token]
            up += k.start - pos + len(token)
            pos = k.end
        pieces.append((up, pos, len(original) - pos))
        parts.append(original[pos:])
        upstream = "".join(parts)
        piece_starts = [p[0] for p in pieces]
        out: list[Span] = []
        for m in ANY_PLACEHOLDER.finditer(upstream):
            up_start, o_start, length = pieces[bisect.bisect_right(piece_starts, m.start()) - 1]
            if m.end() > up_start + length:
                continue  # runs into a value masked here
            etype = canonical_type(m.group(1))
            seen_by_restore = strict_at if etype in NAME_TYPES else loose_at
            if seen_by_restore(upstream, m.start(), m.end()) and self._linker.issued(etype, int(m.group(2))):
                start = o_start + m.start() - up_start
                out.append(Span(start, start + m.end() - m.start(), etype, 1.0, LITERAL_DETECTOR))
        return out

    def mapping(self) -> Mapping:
        return Mapping({e.placeholder: e.canonical for e in self._linker.entities})

    def result(self) -> AnonymizedConversation:
        mapping = self.mapping()
        owners = {e: o.placeholder for e in self._linker.entities if (o := self._linker.owner(e))}
        return AnonymizedConversation(
            tuple(self._result(m, mapping, owners) for m in self._messages), mapping
        )

    @staticmethod
    def _result(message: _Message, mapping: Mapping, owners: dict[LinkedEntity, str]) -> Anonymized:
        mentions: dict[LinkedEntity, list[Span]] = {}
        for span, entity in message.linked:
            if (
                not entity.literal
            ):  # a placeholder the user wrote is in the mapping, but it isn't personal data
                mentions.setdefault(entity, []).append(span)
        entities = tuple(
            Entity(e.number, e.type, tuple(spans), e.canonical, owners.get(e))
            for e, spans in sorted(mentions.items(), key=lambda item: (item[0].type.value, item[0].number))
        )
        return Anonymized(message.text, entities, message.redacted, mapping)


def pseudonymize(
    original: str,
    spans: Iterable[Span],
    policies: AbcMapping[EntityType, Policy] = DEFAULT_POLICIES,
) -> Anonymized:
    """Replace resolved (non-overlapping) spans by their type's policy: a one-message conversation."""
    pseudonymizer = Pseudonymizer(policies)
    pseudonymizer.add(original, spans)
    return pseudonymizer.result().messages[0]


@dataclass(frozen=True, slots=True)
class Restored:
    """A restored text, and per type how many placeholders it held whose number wasn't issued. Its `repr`
    leaves the text out: it holds personal data (deep dive G)."""

    text: str = field(repr=False)
    unknown: AbcMapping[EntityType, int]  # read-only; only types with a count; empty when none

    __hash__ = None  # type: ignore[assignment]  # a value, not a key (`unknown` is a dict), like `Mapping`


class _Decider:
    """Restore's decision for one placeholder, shared by the batch and the streaming restorer."""

    def __init__(self, mapping: Mapping) -> None:
        self._mapping = mapping
        self.types = frozenset(canonical_type(p.rsplit("_", 1)[0]) for p in mapping.placeholders)
        self.regex = placeholder_regex(self.types)
        self.unknown: Counter[EntityType] = Counter()
        self._multi_word: dict[str, bool] = {}  # values are personal data: kept no longer than the decider

    def value(self, m: re.Match[str], view: _NormalizedView, *, leave: bool = False) -> str | None:
        """The value to write for match `m`, or None to leave it as written (always, with `leave`). Counts an
        issued type's number that wasn't issued as unknown."""
        etype = canonical_type(m.group(1))
        placeholder = f"{etype.value}_{int(m.group(2))}"
        if placeholder not in self._mapping:
            self.unknown[etype] += 1
            return None
        if leave:
            return None
        name = etype in NAME_TYPES
        if name and not strict_at(m.string, m.start(), m.end()):
            return None
        value = self._mapping.value(placeholder)
        if value not in self._multi_word:
            self._multi_word[value] = len(normalize(value).text.split()) > 1  # found on the normalized view
        if self._multi_word[value] and not view.at(m.start(), m.end(), name):
            return None
        return value


def restore_counted(text: str, mapping: Mapping, *, escape: Callable[[str], str] | None = None) -> Restored:
    """Put the original values back for every issued placeholder; leave anything else untouched. `escape`,
    if given, is applied to each value written (`json_string_body` for JSON restored as text).

    A value is written only where forward propagation would find it again (`core/boundaries.py`): a name at
    strict boundaries (`PERSON_1abc` stays, propagation couldn't catch `Samiabc`), and a multi-word value,
    which propagation looks for on the normalized view, at its boundaries there too (`سَـلPERSON_1` stays:
    normalized, `سل` glues to the name).

    `unknown` counts placeholders of a type present in the mapping whose number wasn't issued: invented by the
    model (`PERSON_9`), or typed by the user and never issued. A type that isn't in the mapping isn't looked
    for, so `EMAIL_3` with no e-mail issued isn't counted.
    """
    if not len(mapping):
        return Restored(text, MappingProxyType({}))
    decider = _Decider(mapping)
    view = _NormalizedView(text)

    def replace(m: re.Match[str]) -> str:
        value = decider.value(m, view)
        if value is None:
            return m.group(0)
        return value if escape is None else escape(value)

    return Restored(decider.regex.sub(replace, text), MappingProxyType(dict(decider.unknown)))


def restore(text: str, mapping: Mapping) -> str:
    """`restore_counted(text, mapping).text`."""
    return restore_counted(text, mapping).text


# A placeholder's boundaries are decided by the first character on each side that isn't soft (`_soft`), on
# the left also past proclitics: `strict_at` walks back over dropped characters and proclitics, and the
# normalized view doesn't show what normalizes to nothing. A run of those longer than `_RUN_CAP` next to a
# placeholder makes the stream leave it as written rather than buffer the run or scan it again on every chunk
# (the user's choice, 2026-12-03): it never writes a value there, and its time stays linear. Real text never
# has such runs.
_RUN_CAP = 256
# Sent text kept for the left boundary of a later placeholder: a run up to the cap, the character that settles
# it, and a margin, so the normalized view never starts a grapheme cluster near a placeholder.
_CONTEXT = _RUN_CAP + 2 + 64
_SOFT_CATEGORIES = frozenset({"Mn", "Mc", "Me", "Cf"})


@functools.lru_cache(maxsize=4096)
def _soft(c: str) -> bool:
    """A character that doesn't settle a boundary yet: one that can still join the grapheme cluster before it
    (marks, joiners), or one the normalized view doesn't show: dropped by normalization, or a letter that
    normalizes to nothing (`ﹷ`, an Arabic presentation form of a tatweel with a haraka). On the normalized
    view, where a multi-word value is checked, the boundary is the first character after those."""
    return c in DROPPED or unicodedata.category(c) in _SOFT_CATEGORIES or not normalize_cluster(c)


def _prefix_pattern(etype: EntityType) -> str:
    """Every prefix of a placeholder of this type, up to a complete one: `P(?:E(?:…(?:[ _]?\\d{0,6})?)?)?`."""
    rest = r"[ _]?\d{0,6}"
    for c in reversed(etype.value):
        rest = ("[ _]" if c == "_" else re.escape(c)) + f"(?:{rest})?"
    return rest


class StreamRestorer:
    """`restore` for a text that arrives in chunks (deep dive D): for any way of cutting a text into chunks,
    `feed(c1) + … + feed(cn) + flush()` is `restore(text, mapping)`, and `unknown` counts what
    `restore_counted` counts. Except next to a run of more than `_RUN_CAP` soft characters (or proclitics, on
    the left), where it leaves the placeholder as written.

    It holds back only what future text could still change: a tail that could grow into a placeholder (`PER`,
    `person `, `PHONE_1` before a possible second digit), and a finished placeholder followed only by
    characters that don't settle its right boundary yet (tatweels, marks, joiners). The last `_CONTEXT`
    characters already sent are kept for the left boundary of a later placeholder. Its `repr` shows nothing:
    what it holds is the model's text, and its mapping holds personal data.
    """

    __slots__ = ("_context", "_decider", "_pending", "_prefix")

    def __init__(self, mapping: Mapping) -> None:
        self._decider = _Decider(mapping) if len(mapping) else None
        self._prefix = (
            re.compile(
                PLACEHOLDER_LEFT  # the same left boundary as `placeholder_regex`
                + "(?:"
                + "|".join(_prefix_pattern(t) for t in sorted(self._decider.types))
                + r")\Z",
                re.IGNORECASE,  # the same case folding as `placeholder_regex`
            )
            if self._decider is not None
            else None
        )
        self._context = ""  # sent, as the model wrote it
        self._pending = ""  # not sent yet

    def __repr__(self) -> str:
        return "<StreamRestorer>"

    @property
    def unknown(self) -> dict[EntityType, int]:
        """Placeholders of an issued type whose number wasn't issued, per type, counted when sent."""
        if self._decider is None:
            return {}
        return {etype: n for etype, n in self._decider.unknown.items() if n}

    def feed(self, chunk: str) -> str:
        """The restored text that no later chunk can change, possibly empty."""
        if self._decider is None or self._prefix is None:
            return chunk
        window = self._context + self._pending + chunk
        base = len(self._context)
        hold = _hold(self._decider, self._prefix, window, base)
        sent = _send(self._decider, window, base, hold)
        self._keep(window, hold)
        return sent

    def flush(self) -> str:
        """Everything still held, restored as at the end of the text. The restorer then starts a new text."""
        if self._decider is None:
            return ""
        window = self._context + self._pending
        sent = _send(self._decider, window, len(self._context), len(window))
        self._context = self._pending = ""
        return sent

    def _keep(self, window: str, hold: int) -> None:
        self._context = window[max(0, hold - _CONTEXT) : hold]
        self._pending = window[hold:]


def _hold(decider: _Decider, prefix: re.Pattern[str], window: str, base: int) -> int:
    """Where the part of `window[base:]` that future chunks could still change starts."""
    tail = prefix.search(window, base)
    hold = len(window) if tail is None else tail.start()
    for m in decider.regex.finditer(window, base):
        if m.start() >= hold:
            break
        if m.end() > hold:
            return m.start()
        after = _run_after(window, m.end())
        if m.end() + after == len(window) and after <= _RUN_CAP:  # only soft characters follow, so far
            return m.start()
    return hold


def _run_after(window: str, end: int) -> int:
    """How many soft characters follow `end`, counted up to `_RUN_CAP + 1`."""
    n = 0
    while end + n < len(window) and n <= _RUN_CAP and _soft(window[end + n]):
        n += 1
    return n


def _run_before(window: str, start: int, *, name: bool) -> int:
    """How many characters before `start` don't settle its left boundary, counted up to `_RUN_CAP + 1`: soft
    ones, and for a name up to two proclitics, which `strict_at` walks back over (a third one settles it).
    Any other placeholder's left boundary is the first character that isn't soft."""
    n = proclitics = 0
    while start - n > 0 and n <= _RUN_CAP:
        c = window[start - n - 1]
        if c in PROCLITICS and name and proclitics < 2:
            proclitics += 1
        elif not _soft(c):
            break
        n += 1
    return n


def _send(decider: _Decider, window: str, base: int, hold: int) -> str:
    """`window[base:hold]` restored, each decision judged on the whole window."""
    view = _NormalizedView(window)
    parts: list[str] = []
    pos = base
    for m in decider.regex.finditer(window, base):
        if m.start() >= hold:
            break
        name = canonical_type(m.group(1)) in NAME_TYPES
        long_run = (
            _run_before(window, m.start(), name=name) > _RUN_CAP or _run_after(window, m.end()) > _RUN_CAP
        )
        value = decider.value(m, view, leave=long_run)
        if value is not None:
            parts += [window[pos : m.start()], value]
            pos = m.end()
    parts.append(window[pos:hold])
    return "".join(parts)


class _NormalizedView:
    """Boundaries of a placeholder on the normalized view of the text, normalized once, when first needed."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._doc: NormalizedDoc | None = None
        self._starts: list[int] = []

    def at(self, start: int, end: int, name: bool) -> bool:
        if name and composes_after(self._text, end):
            return False
        if self._doc is None:
            self._doc = normalize(self._text)
            self._starts = [o_start for o_start, _ in self._doc.origin]
        # A placeholder is ASCII, one normalized character per character, even if a mark follows it.
        n_start = bisect.bisect_left(self._starts, start)
        return (strict_at if name else loose_at)(self._doc.text, n_start, n_start + end - start)
