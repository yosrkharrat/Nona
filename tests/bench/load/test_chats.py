"""Load chats (#164, spec §4.1): dev templates only, 10 user messages a chat, no user message twice."""

from __future__ import annotations

import dataclasses
import random

import pytest

from nona.bench import generate as g
from nona.bench.dataset import Conversation, Turn
from nona.bench.load import LoadError, chats
from nona.bench.load.chats import (
    USER_TURNS_PER_CHAT,
    build_chats,
    check_unique,
    deal,
    dev_templates,
    has_fixed_user_turn,
)


def test_build_chats_is_deterministic() -> None:
    assert build_chats(4, seed=1) == build_chats(4, seed=1)
    assert build_chats(4, seed=1).chats != build_chats(4, seed=2).chats


def test_every_chat_has_ten_user_messages() -> None:
    built = build_chats(64)
    assert USER_TURNS_PER_CHAT == 10
    assert len(built.chats) == 64
    assert all(len(chat) == 10 for chat in built.chats)


def test_no_user_message_twice() -> None:
    texts = [text for chat in build_chats(64).chats for text in chat]
    assert len(texts) == 640
    assert len(set(texts)) == 640


def test_dev_templates_only() -> None:
    test_names = {t.name for t in g.TEST_TEMPLATES}
    assert not test_names & {t.name for t in dev_templates()}
    assert not test_names & set(build_chats(64).used)
    assert len(dev_templates()) == len(g.TEMPLATES) + len(g.MULTI_TURN_TEMPLATES) + len(g.DEV_S4_TEMPLATES)


def test_fixed_turn_template_left_out() -> None:
    # A slot that always renders the same word: the turn is the same text in every render.
    fixed = g.Template(
        name="load-fixed",
        languages=("aeb-Latn",),
        turns=(("user", "3andi {w} kbir."),),
        slots={"w": "~word:amal"},
    )
    assert has_fixed_user_turn(fixed)
    assert not has_fixed_user_turn(next(t for t in g.TEMPLATES if t.name == "fr-intro-phone"))
    built = build_chats(2, templates=[fixed, *dev_templates()])
    assert "load-fixed" in built.left_out
    assert "load-fixed" not in built.used


def _tiny_render(monkeypatch: pytest.MonkeyPatch, name: str, texts: tuple[str, ...]) -> None:
    """`render` gives the template `name` one user turn drawn from `texts`; others render as usual."""
    real = chats.render
    base = real(g.TEMPLATES[0], random.Random(0), "x")  # noqa: S311 - synthetic data

    def fake(t: g.Template, rng: random.Random, conv_id: str) -> Conversation:
        if t.name != name:
            return real(t, rng, conv_id)
        return dataclasses.replace(base, id=conv_id, turns=(Turn("user", rng.choice(texts)),))

    monkeypatch.setattr(chats, "render", fake)


def _named(name: str) -> g.Template:
    return dataclasses.replace(g.TEMPLATES[0], name=name)


def test_small_pool_template_is_dropped_not_looped(monkeypatch: pytest.MonkeyPatch) -> None:
    _tiny_render(monkeypatch, "load-tiny", ("Bonjour Sami.", "Bonjour Rym."))
    tiny = _named("load-tiny")
    assert not has_fixed_user_turn(tiny)
    # Few other templates, so the tiny one comes round often enough to hit the limit.
    others = [t for t in g.TEMPLATES if t.name in {"fr-intro-phone", "fr-iban-refund", "fr-callback"}]
    built = build_chats(10, templates=[tiny, *others])
    assert "load-tiny" in built.dropped
    assert built.redrawn >= chats.REDRAWS_BEFORE_DROP


def test_build_chats_raises_when_templates_run_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _tiny_render(monkeypatch, "load-tiny", ("Bonjour Sami.", "Bonjour Rym."))
    with pytest.raises(LoadError, match="templates"):
        build_chats(64, templates=[_named("load-tiny")])


def test_redraw_keeps_whole_conversations(monkeypatch: pytest.MonkeyPatch) -> None:
    """A conversation whose second user turn repeats a taken message is redrawn whole: its new first turn
    isn't used either."""
    base = chats.render(g.TEMPLATES[0], random.Random(0), "x")  # noqa: S311 - synthetic data
    calls = {"n": 0}

    def fake(t: g.Template, rng: random.Random, conv_id: str) -> Conversation:
        calls["n"] += 1
        n = calls["n"]
        texts = ("A1",) if n == 1 else ("B1", "A1") if n == 2 else (f"U{n}",)
        return dataclasses.replace(base, id=conv_id, turns=tuple(Turn("user", s) for s in texts))

    monkeypatch.setattr(chats, "has_fixed_user_turn", lambda t, renders=8: False)
    monkeypatch.setattr(chats, "render", fake)
    built = build_chats(1, templates=[g.TEMPLATES[0]])
    assert built.chats == (("A1", *(f"U{n}" for n in range(3, 12))),)
    assert built.redrawn == 1


def test_check_unique_names_position_not_text() -> None:
    with pytest.raises(LoadError) as caught:
        check_unique([["salut", "b"], ["c", "salut"]])
    message = str(caught.value)
    assert "chat 1" in message
    assert "turn 1" in message
    assert "salut" not in message


def test_deal_whole_chats() -> None:
    chat_list = [[f"m{i}"] for i in range(64)]
    eight = deal(chat_list, 8)
    assert len(eight) == 8
    assert all(len(client) == 8 for client in eight)
    assert [c[0] for c in eight[0]] == [f"m{i}" for i in range(0, 64, 8)]
    assert all(len(client) == 2 for client in deal(chat_list, 32))
    assert deal(chat_list, 1) == [chat_list]
    for bad in (3, 0):
        with pytest.raises(ValueError, match="evenly"):
            deal(chat_list, bad)
