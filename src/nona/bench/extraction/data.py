"""The extraction set: conversations that arrange one appointment, and their gold `{who, when, phone}`, exact
by construction (spec 4.1, #155).

An `ExtractionTemplate` is a `generate.Template` whose turns hold `{when}` once, plus the slots of the
appointment's person and of that person's phone. Generation draws a `Moment`, writes it in the template's
`when_language`, renders the template with `generate.render_slots`, and reads the gold from the slots:
- `who`: every way the conversation names the person, then the full name (the entity's value);
- `when`: the moment's canonical `YYYY-MM-DDTHH:MM`;
- `phone`: the phone entity's value.

Files: `<split>.jsonl` (the dataset format) and `<split>.gold.jsonl` (one `Gold` per line, in the same order).
"""

from __future__ import annotations

import dataclasses
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nona.bench.dataset import Conversation
from nona.bench.extraction.when import WHEN_LANGUAGES, phrase, pick
from nona.bench.generate import Template, render_slots

WHEN = "{when}"


@dataclass(frozen=True, slots=True)
class ExtractionTemplate:
    template: Template
    who: str  # the appointment person's slot
    phone: str  # that person's phone slot (`phone:…@<who>`)
    when_language: str  # the language the time is written in


@dataclass(frozen=True, slots=True)
class Gold:
    id: str
    who: tuple[str, ...]
    when: str
    phone: str


def check_extraction(x: ExtractionTemplate) -> None:
    """Raise ValueError if `x` can't give one answerable appointment."""
    t = x.template
    where = f"extraction template {t.name}"
    if sum(text.count(WHEN) for _, text in t.turns) != 1:
        raise ValueError(f"{where}: {WHEN} must appear exactly once")
    if not t.turns or t.turns[-1][0] != "user":
        raise ValueError(f"{where}: the last turn must be the user's")
    if not t.slots.get(x.who, "").startswith("person:"):
        raise ValueError(f"{where}: who slot {x.who!r} is not a person")
    if not any(f"{{{x.who}}}" in text for _, text in t.turns):
        raise ValueError(f"{where}: name the person {{{x.who}}} in full once (the gold's full name)")
    kind = t.slots.get(x.phone, "")
    if not kind.startswith("phone:") or kind.partition("@")[2] != x.who:
        raise ValueError(f"{where}: phone slot {x.phone!r} must be a phone whose owner is {x.who!r}")
    phones = [k for k in t.slots.values() if k.startswith("phone:")]
    if len(phones) != 1:
        raise ValueError(f"{where}: exactly one phone, the person's")
    if x.when_language not in WHEN_LANGUAGES or x.when_language not in t.languages:
        raise ValueError(f"{where}: when language {x.when_language!r} isn't one of the template's")


def _with_when(t: Template, text: str) -> Template:
    return dataclasses.replace(t, turns=tuple((role, body.replace(WHEN, text)) for role, body in t.turns))


def _names(conversation: Conversation, entity: str) -> tuple[str, ...]:
    said = [m.text for turn in conversation.turns for m in turn.mentions if m.entity == entity]
    (value,) = [e.value for e in conversation.entities if e.id == entity]
    return tuple(dict.fromkeys([*(n for n in said if n != value), value]))


def generate_extraction(
    count: int, seed: int, prefix: str, templates: Sequence[ExtractionTemplate]
) -> list[tuple[Conversation, Gold]]:
    """`count` conversations with their gold, numbered from 1. Every template once per round, shuffled, as
    `generate.generate` does; each conversation's moment is drawn from the same generator."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if not templates:
        raise ValueError("no templates")
    for x in templates:
        check_extraction(x)
    rng = random.Random(seed)  # noqa: S311 - synthetic test data, not a security use
    order = list(templates)
    out: list[tuple[Conversation, Gold]] = []
    for i in range(count):
        if i % len(order) == 0:
            rng.shuffle(order)
        x = order[i % len(order)]
        moment = pick(rng)
        conv_id = f"{prefix}-{i + 1:04d}"
        conversation, slots = render_slots(
            _with_when(x.template, phrase(moment, x.when_language)), rng, conv_id
        )
        (phone,) = [e.value for e in conversation.entities if e.id == slots[x.phone]]
        gold = Gold(conv_id, _names(conversation, slots[x.who]), moment.canonical(), phone)
        out.append((conversation, gold))
    return out


def dumps_gold(golds: Sequence[Gold]) -> str:
    """One line per gold, in the order given: the conversations' order, so the two files line up."""
    lines = (
        json.dumps({"id": g.id, "who": list(g.who), "when": g.when, "phone": g.phone}, ensure_ascii=False)
        for g in golds
    )
    return "".join(f"{line}\n" for line in lines)


def load_gold(path: Path) -> dict[str, Gold]:
    """The gold by conversation id. `ValueError` names the file and line of a bad one, never its values."""
    golds: dict[str, Gold] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            item = json.loads(line)
        except ValueError:
            raise ValueError(f"{where}: not JSON") from None
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        who = item.get("who")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        fields = [item.get(k) for k in ("id", "when", "phone")]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if (
            not all(isinstance(f, str) for f in fields)
            or not isinstance(who, list)
            or not who
            or not all(isinstance(n, str) for n in who)  # pyright: ignore[reportUnknownVariableType]
        ):
            raise ValueError(f"{where}: needs id, when and phone strings and who, a list of names")
        gold = Gold(str(fields[0]), tuple(str(n) for n in who), str(fields[1]), str(fields[2]))  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
        if gold.id in golds:
            raise ValueError(f"{where}: a second gold for {gold.id}")
        golds[gold.id] = gold
    return golds
