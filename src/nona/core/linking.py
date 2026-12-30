"""Causal entity linking: which entity each mention belongs to, and its placeholder number (ADR-0004).

A `Linker` lives for one conversation and sees its messages in order. For each message it decides, for every
resolved span, which entity the span is a mention of:

- **PERSON** mentions are compared by canonical token set (`core/canonical.py`). A mention is *compatible*
  with an entity when one token set contains the other.
  - Exactly one compatible entity: the mention joins it, and the entity **absorbs** any new tokens
    (`{ahmed}` → `{ahmed, bensalem}`). Its number doesn't change.
  - None: a new entity.
  - Two or more: the mention is **ambiguous**. It gets its own entity, and every later mention with the same
    token set reuses it. Ambiguous entities are matched only by an identical token set, never by containment,
    so they never make a later full name ambiguous.
- **Other types** join the entity with the same value, after normalization (`٢٢١٢٣٤٥٦` = `22123456`):
  compared on letters and digits for numbers (`22 123 456` = `22.123.456`), and on folded text for the rest.

Inside one message the linker may look ahead, as a message never changes once sent:
- PERSON mentions are linked longest first, so `Ahmed … Ahmed Karoui … Ahmed Ben Salem` makes the bare
  `Ahmed` ambiguous instead of letting it absorb whichever full name came next.
- An earlier entity is **contested** when two mentions of the message would each add tokens to it, and don't
  fit each other (`Ahmed` earlier, then `Ahmed Karoui et Ahmed Ben Salem`). Neither absorbs it, since which
  one would depend on word order: both become new entities, and a later bare `Ahmed` is ambiguous. Mentions
  that add nothing (`Sami`, `M. Trabelsi` after `Sami Trabelsi`) just join it, so naming a person again in
  pieces doesn't split them.

**Freeze.** Entities are never merged, split or renumbered, so placeholders issued for a message stay the same
whatever comes after it: `link(msgs[:k])` is a prefix of `link(msgs)`. New entities are numbered per type by
first appearance, skipping numbers reserved because the user literally wrote that placeholder.

**Owners** (deep dive B, step 6). An email whose local part spells exactly one person's tokens or
initials (`ahmed.bs@…` for Ahmed Ben Salem) belongs to that person. It's metadata for the inspection API:
the email keeps its own `EMAIL_n`. Checked after each message, so an address given before the name links
once the name appears. An exact spelling beats a superset (`wassim.ferchichi` for `Wassim`), and is final.
A superset owner is only provisional: it's checked again after each message, and dropped once the person
absorbs a token the handle doesn't spell (`ahmed.bensalem` for `Ahmed`, who turns out to be Ahmed Karoui).
Two candidate people, an ambiguous one, or a superset whose extra piece names someone else in the
conversation (`sami_ahmed` with `Sami` and `Ahmed Karoui`): no owner.

**Seeds.** Each person carries the canonical tokens look-ahead may spread for it (`core/pipeline.py`), given
by the detection that found it. A form propagated from an earlier message spreads only these, so a word that
was never trusted on its own (`Bonne` in `Sami Bonne`, a weak detection) can't spread later.

**Literal placeholders.** When the user writes `PHONE_1` after `PHONE_1` was issued, the number can't be
renumbered, so the literal text becomes an entity of its own (spans from `LITERAL_DETECTOR`): it goes upstream
as a fresh placeholder and is restored to exactly what the user wrote. Such entities are never propagated.

**Pieces.** What a name span leaves uncovered after losing a partial overlap (`core/resolver.py`, step 5,
#89; spans from `PIECE_DETECTOR`) is masked where it is and restored there, but each piece is an entity of its
own that links to nothing, never propagates and owns no email: a piece holds whatever words the span lost
(`de` from `de Sami`, `Menzah` from a place the model took for a person), so it must not shape the
conversation's entities.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from nona.core.canonical import (
    Splits,
    canonical_tokens,
    compatible,
    glued_parts,
    handle_matches,
    handle_names,
)
from nona.core.normalize import normalize
from nona.core.types import EntityType, Span

LITERAL_DETECTOR = "literal-placeholder"  # a placeholder the user wrote, colliding with an issued one
PIECE_DETECTOR = "piece"  # what a name span leaves uncovered after losing a partial overlap (see **Pieces**)

# Values compared on letters and digits only, so formatting doesn't split one number into two entities.
COMPACT_TYPES = frozenset(
    {EntityType.PHONE, EntityType.IBAN, EntityType.RIB, EntityType.CARD, EntityType.NATIONAL_ID}
)


def value_key(etype: EntityType, surface: str) -> str:
    """What makes two non-PERSON mentions the same entity."""
    if etype is EntityType.SECRET:
        return surface  # as written: case is part of a token
    folded = " ".join(normalize(surface).text.split())
    if etype in COMPACT_TYPES:
        return "".join(c for c in folded if c.isalnum())
    return folded


@dataclass(slots=True, eq=False)
class LinkedEntity:
    """One entity of the conversation. Mutable only by absorbing tokens and surface forms."""

    number: int
    type: EntityType
    tokens: frozenset[str] = frozenset()  # PERSON only
    key: str = ""  # everything else, and PERSON mentions with no tokens (an honorific alone)
    ambiguous: bool = False
    surfaces: list[str] = field(default_factory=list[str])
    seeds: frozenset[str] = frozenset()  # PERSON tokens look-ahead may spread (see **Seeds** above)
    piece: bool = False  # see **Pieces** above

    @property
    def placeholder(self) -> str:
        return f"{self.type.value}_{self.number}"

    @property
    def canonical(self) -> str:
        """What restoring writes back: the longest surface form, spacing collapsed, the first among equals."""
        return max(self.surfaces, key=lambda s: len(" ".join(s.split())))

    @property
    def literal(self) -> bool:
        """A placeholder the user wrote, not personal data: restored as is, never propagated."""
        return self.key.startswith("\0")

    @property
    def propagates(self) -> bool:
        """Whether forward propagation searches for this entity's forms. Not for literals, and not for a
        PERSON known only by an honorific: a later `Mme` is as likely someone else."""
        return (
            not self.literal and not self.piece and not (self.type is EntityType.PERSON and not self.tokens)
        )

    def add_surface(self, surface: str) -> None:
        if surface not in self.surfaces:
            self.surfaces.append(surface)


def _splits(person: LinkedEntity) -> Splits:
    """Which of a person's tokens were glued from a particle and a word, from every form seen."""
    out: Splits = {}
    for surface in person.surfaces:
        out.update(glued_parts(surface))
    return out


class Linker:
    def __init__(self) -> None:
        self._entities: list[LinkedEntity] = []
        self._by_key: dict[tuple[EntityType, str], LinkedEntity] = {}
        self._next: dict[EntityType, int] = {}
        self._reserved: dict[EntityType, set[int]] = {}
        self._owners: dict[int, LinkedEntity] = {}  # id(email entity) → its person
        self._final: set[int] = set()  # ids of emails whose owner is an exact spelling: never changes
        # Incremental owners: per email, how it matches each person; per person, the version last matched
        self._matches: dict[int, dict[int, tuple[bool, bool, bool]]] = {}
        self._versions: dict[int, tuple[frozenset[str], int]] = {}

    @property
    def entities(self) -> tuple[LinkedEntity, ...]:
        """Every entity so far, in the order it was created."""
        return tuple(self._entities)

    def link(
        self,
        original: str,
        spans: Sequence[Span],
        reserved: Iterable[tuple[EntityType, int]] = (),
        seeds: Sequence[frozenset[str]] = (),
    ) -> list[LinkedEntity]:
        """The entity of each span of one message, in the order of `spans`. Call once per message, in order.

        `reserved` lists placeholder numbers already written in this message; they are never issued. `seeds`,
        if given, has one token set per span, added to its entity's seeds.
        """
        for etype, number in reserved:
            self._reserved.setdefault(etype, set()).add(number)

        surfaces = [s.text_in(original) for s in spans]
        found: list[LinkedEntity | None] = [None] * len(spans)
        fresh: list[LinkedEntity] = []  # created in this message, numbered once the message is linked

        tokens = {
            i: canonical_tokens(surfaces[i])
            for i, s in enumerate(spans)
            if s.type is EntityType.PERSON and s.detector not in (LITERAL_DETECTOR, PIECE_DETECTOR)
        }
        person_order = sorted(tokens, key=lambda i: (-len(tokens[i]), spans[i].start))
        contested = self._contested({t for t in tokens.values() if t})
        other = [i for i in range(len(spans)) if i not in tokens]
        for i in [*person_order, *other]:
            span = spans[i]
            if span.detector == PIECE_DETECTOR:  # its own entity, found by nothing later
                entity = LinkedEntity(0, span.type, piece=True)
                fresh.append(entity)
            elif span.detector == LITERAL_DETECTOR:
                entity = self._link_value(span.type, "\0" + surfaces[i], fresh)
            elif span.type is EntityType.PERSON and tokens[i]:
                entity = self._link_person(tokens[i], fresh, contested)
            else:
                entity = self._link_value(span.type, value_key(span.type, surfaces[i]), fresh)
            entity.add_surface(surfaces[i])
            if i < len(seeds) and seeds[i]:
                entity.seeds |= seeds[i]
            found[i] = entity

        by_position = sorted(range(len(spans)), key=lambda i: spans[i].sort_key())
        for i in by_position:
            entity = found[i]
            if entity is not None and entity in fresh and entity.number == 0:
                entity.number = self._issue(entity.type)
                self._entities.append(entity)
        self._assign_owners()
        return [e for e in found if e is not None]

    def owner(self, entity: LinkedEntity) -> LinkedEntity | None:
        """The person an email belongs to, or `None` (see **Owners** above)."""
        return self._owners.get(id(entity))

    def _assign_owners(self) -> None:
        """Decide the owner of every email not settled yet. Incremental: each email keeps how it matches each
        person, and only new emails, or people whose tokens or forms changed, are matched again. Deciding is
        then a scan of booleans, so a conversation costs O(messages * emails * people) cheap steps, with the
        expensive handle matching done once per (email, person version)."""
        people = {
            id(e): e
            for e in self._entities
            if e.type is EntityType.PERSON and e.tokens and not e.ambiguous and not e.literal
        }
        versions = {pid: (p.tokens, len(p.surfaces)) for pid, p in people.items()}
        changed = [pid for pid, v in versions.items() if self._versions.get(pid) != v]
        gone = [pid for pid in self._versions if pid not in people]
        self._versions = versions
        splits = {pid: _splits(people[pid]) for pid in changed}
        for entity in self._entities:
            if entity.type is not EntityType.EMAIL or entity.literal or id(entity) in self._final:
                continue
            local = entity.key.rsplit("@", 1)[0]
            new_email = id(entity) not in self._matches
            matches = self._matches.setdefault(id(entity), {})
            if not new_email and not changed and not gone:
                continue  # nothing it depends on changed
            for pid in gone:
                matches.pop(pid, None)
            for pid in people if new_email else changed:
                person = people[pid]
                sp = splits.get(pid)
                if sp is None:
                    sp = splits[pid] = _splits(person)
                matches[pid] = (
                    handle_matches(local, person.tokens, sp, superset=False),
                    handle_matches(local, person.tokens, sp),
                    handle_names(local, person.tokens, sp),
                )
            self._owners.pop(id(entity), None)  # a provisional owner is decided again
            exact = [pid for pid, (e, _, _) in matches.items() if e]
            if exact:
                if len(exact) == 1:
                    self._owners[id(entity)] = people[exact[0]]
                    self._final.add(id(entity))
                    del self._matches[id(entity)]
                continue
            loose = [pid for pid, (_, lo, _) in matches.items() if lo]
            if len(loose) != 1:
                continue
            if any(names for pid, (_, _, names) in matches.items() if pid != loose[0]):
                continue  # the extra piece names someone else in the conversation
            self._owners[id(entity)] = people[loose[0]]

    def issued(self, etype: EntityType, number: int) -> bool:
        return any(e.type is etype and e.number == number for e in self._entities)

    def _contested(self, mentions: set[frozenset[str]]) -> set[int]:
        """Ids of earlier PERSON entities that two of this message's token sets would grow, but that don't fit
        each other. A token set inside the entity's adds nothing, so it never contests it."""
        out: set[int] = set()
        for entity in self._entities:
            if entity.type is not EntityType.PERSON or entity.ambiguous or not entity.tokens:
                continue
            fits = [t for t in mentions if compatible(entity.tokens, t) and not t <= entity.tokens]
            if any(not compatible(a, b) for a in fits for b in fits):
                out.add(id(entity))
        return out

    def _link_person(
        self, tokens: frozenset[str], fresh: list[LinkedEntity], contested: set[int]
    ) -> LinkedEntity:
        people = [e for e in [*self._entities, *fresh] if e.type is EntityType.PERSON and e.tokens]
        for entity in people:
            if entity.ambiguous and entity.tokens == tokens:
                return entity
        candidates = [
            e for e in people if not e.ambiguous and id(e) not in contested and compatible(e.tokens, tokens)
        ]
        if len(candidates) == 1:
            entity = candidates[0]
            entity.tokens = entity.tokens | tokens
            return entity
        entity = LinkedEntity(0, EntityType.PERSON, tokens=tokens, ambiguous=len(candidates) > 1)
        fresh.append(entity)
        return entity

    def _link_value(self, etype: EntityType, key: str, fresh: list[LinkedEntity]) -> LinkedEntity:
        entity = self._by_key.get((etype, key))
        if entity is None:
            entity = LinkedEntity(0, etype, key=key)
            self._by_key[(etype, key)] = entity
            fresh.append(entity)
        return entity

    def _issue(self, etype: EntityType) -> int:
        n = self._next.get(etype, 1)
        while n in self._reserved.get(etype, set()):
            n += 1
        self._next[etype] = n + 1
        return n
