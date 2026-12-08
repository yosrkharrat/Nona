"""The load chats (spec §4.1): user messages rendered from the dev templates, dealt out 10 to a chat.

Every message must be new to the proxy, or the NER numbers would time the detection cache. So a template with
a user turn that comes out the same in every render is left out, and a conversation holding a user message
already taken in the run is redrawn whole (never cut, so its turns stay in order). A template that keeps
repeating itself (a small pool of values) is dropped after `REDRAWS_BEFORE_DROP` redraws in a row.

Only the user turns are kept: the replies come from the mock during the run (spec §4.1).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from nona.bench.generate import DEV_S4_TEMPLATES, MULTI_TURN_TEMPLATES, TEMPLATES, Template, render
from nona.bench.load import LoadError

USER_TURNS_PER_CHAT = 10
DEFAULT_SEED = 20261208
FIXED_TURN_RENDERS = 8
REDRAWS_BEFORE_DROP = 20


def dev_templates() -> tuple[Template, ...]:
    """The dev template sets, never the test ones (spec §2)."""
    return (*TEMPLATES, *MULTI_TURN_TEMPLATES, *DEV_S4_TEMPLATES)


def _user_texts(t: Template, rng: random.Random) -> list[str]:
    return [turn.text for turn in render(t, rng, "load").turns if turn.role == "user"]


def has_fixed_user_turn(t: Template, renders: int = FIXED_TURN_RENDERS) -> bool:
    """Some user turn has the same text in each of `renders` renders (from a fixed RNG)."""
    rng = random.Random(0)  # noqa: S311 - synthetic data
    seen = [_user_texts(t, rng) for _ in range(renders)]
    return any(len({texts[k] for texts in seen}) == 1 for k in range(len(seen[0])))


@dataclass(frozen=True)
class Chats:
    chats: tuple[tuple[str, ...], ...]
    used: tuple[str, ...]
    left_out: tuple[str, ...]
    dropped: tuple[str, ...]
    redrawn: int


def build_chats(count: int, seed: int = DEFAULT_SEED, templates: Sequence[Template] | None = None) -> Chats:
    """`count` chats of `USER_TURNS_PER_CHAT` user messages, no message twice. `LoadError` if the templates
    run out before that."""
    if count < 1:
        raise ValueError("count must be >= 1")
    candidates = list(dev_templates() if templates is None else templates)
    pool = [t for t in candidates if not has_fixed_user_turn(t)]
    left_out = sorted({t.name for t in candidates} - {t.name for t in pool})
    rng = random.Random(seed)  # noqa: S311 - synthetic data
    order: list[Template] = []
    taken: set[str] = set()
    stream: list[str] = []
    used: set[str] = set()
    dropped: list[str] = []
    fails: Counter[str] = Counter()
    redrawn = 0
    while len(stream) < count * USER_TURNS_PER_CHAT:
        if not pool:
            raise LoadError(
                f"ran out of templates after {len(stream)} of {count * USER_TURNS_PER_CHAT} user messages"
            )
        if not order:
            order = list(pool)
            rng.shuffle(order)
        t = order.pop()
        if t not in pool:  # dropped earlier in this round
            continue
        texts = _user_texts(t, rng)
        if len(set(texts)) < len(texts) or taken.intersection(texts):
            redrawn += 1
            fails[t.name] += 1
            if fails[t.name] >= REDRAWS_BEFORE_DROP:
                pool.remove(t)
                dropped.append(t.name)
            continue
        fails[t.name] = 0
        taken.update(texts)
        stream.extend(texts)
        used.add(t.name)
    chats = tuple(
        tuple(stream[i * USER_TURNS_PER_CHAT : (i + 1) * USER_TURNS_PER_CHAT]) for i in range(count)
    )
    check_unique(chats)
    return Chats(chats, tuple(sorted(used)), tuple(left_out), tuple(dropped), redrawn)


def check_unique(chats: Sequence[Sequence[str]]) -> None:
    """`LoadError` if a user message appears twice; the message names positions, never the text."""
    first: dict[str, tuple[int, int]] = {}
    for c, chat in enumerate(chats):
        for k, text in enumerate(chat):
            if text in first:
                was = first[text]
                raise LoadError(f"chat {c} turn {k} repeats chat {was[0]} turn {was[1]}")
            first[text] = (c, k)


def deal(chats: Sequence[Sequence[str]], clients: int) -> list[list[list[str]]]:
    """Whole chats per client: client `i` gets chats `i, i + clients, …`."""
    if clients < 1 or len(chats) % clients:
        raise ValueError(f"{len(chats)} chats can't be dealt evenly to {clients} clients")
    return [[list(chats[j]) for j in range(i, len(chats), clients)] for i in range(clients)]
