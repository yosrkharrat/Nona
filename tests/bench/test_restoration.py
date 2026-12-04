"""The measuring helpers of the restoration failure rate (#132): placeholder matcher, splitter, SSE bodies."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.restoration import (
    Tally,
    assembled_content,
    completion_sse,
    fingerprint,
    issued,
    last_request,
    stream_pieces,
    tally,
)
from nona.core import EntityType

DEV = Path(__file__).resolve().parents[2] / "bench" / "data" / "dev.jsonl"


def _conversation(*turns: tuple[str, str]) -> Conversation:
    first = load_jsonl(DEV)[0]
    return dataclasses.replace(first, turns=tuple(Turn(role, text, (), ()) for role, text in turns))


def test_last_request_skips_a_final_assistant_turn() -> None:
    c = _conversation(("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"))
    cut = last_request(c)
    assert cut is not None
    assert [t.text for t in cut.turns] == ["a", "b", "c"]
    assert last_request(_conversation(("assistant", "x"))) is None


def test_fingerprint_is_canonical() -> None:
    a = [{"role": "user", "content": "é PERSON_1"}]
    b = [{"content": "é PERSON_1", "role": "user"}]
    expected = hashlib.sha256('[{"content":"é PERSON_1","role":"user"}]'.encode()).hexdigest()
    assert fingerprint(a) == fingerprint(b) == expected


def test_issued_reads_exact_placeholders_only() -> None:
    msgs = [{"role": "user", "content": "PERSON_1 et PHONE_2, pas person 3"}]
    assert issued(msgs) == {(EntityType.PERSON, 1), (EntityType.PHONE, 2)}


ISSUED = frozenset({(EntityType.PERSON, 1), (EntityType.IP_ADDRESS, 2)})


def test_exact_placeholder_counts_as_restorable_spelling() -> None:
    assert tally("Bonjour PERSON_1 !", ISSUED) == Tally(
        refers=1, restorable_spelling=1, other_spelling=0, unknown=0
    )


def test_glued_placeholder_counts_as_restorable_spelling() -> None:
    assert tally("MonsieurPERSON_1", ISSUED).restorable_spelling == 1


@pytest.mark.parametrize("text", ["Person #1", "PERSON-1", "ip-address 2"])
def test_near_misses_count_as_other_spelling(text: str) -> None:
    t = tally(text, ISSUED)
    assert (t.refers, t.other_spelling, t.unknown) == (1, 1, 0)


def test_fullwidth_digits_are_a_restorable_spelling() -> None:
    # the restorer's own `\d` accepts them, and int() reads them as 1: it restores the fullwidth form
    assert tally("PERSON_\uff11", ISSUED).restorable_spelling == 1


def test_unissued_number_is_unknown_not_a_failure() -> None:
    assert tally("PERSON_9 et EMAIL_1", ISSUED) == Tally(0, 0, 0, 1)  # EMAIL isn't an issued type


def test_three_separators_is_not_a_placeholder() -> None:
    assert tally("PERSON - #1", ISSUED).refers == 0


@given(st.text(), st.integers(0, 2**32 - 1))
def test_pieces_join_back(text: str, seed: int) -> None:
    pieces = stream_pieces(text, seed)
    assert "".join(pieces) == text
    assert all(pieces)
    assert stream_pieces(text, seed) == pieces


def test_pieces_cut_inside_each_placeholder() -> None:
    pieces = stream_pieces("Appelle PERSON_1 au PHONE_2.", seed=7)
    ends = set(itertools.accumulate(len(p) for p in pieces))
    for start in (8, 20):  # "PERSON_1" at 8, "PHONE_2" at 20
        name = 6 if start == 8 else 5
        assert {start + name, start + name + 1} <= ends  # TYPE | _ | n


def test_sse_round_trip() -> None:
    pieces = ("Bon", "jour \r\n", '"PER', 'SON_1" 🙂')
    assert assembled_content(completion_sse(pieces)) == "".join(pieces)


def test_assembled_content_refuses_error_and_missing_done() -> None:
    with pytest.raises(ValueError, match="error event"):
        assembled_content(b'data: {"error": {"message": "x"}}\n\n')
    with pytest.raises(ValueError, match="DONE"):
        assembled_content(completion_sse(("a",)).replace(b"data: [DONE]\n\n", b""))


def _sse(*chunks: str) -> bytes:
    return b"".join(f"data: {c}\n\n".encode() for c in (*chunks, "[DONE]"))


@pytest.mark.parametrize(
    "chunk",
    [
        "not json",
        '{"choices": [{"delta": "x"}]}',
        '{"choices": [{"delta": {"content": 3}}]}',
        '{"choices": {"a": 1}}',
        '{"choices": ["x"]}',
    ],
)
def test_assembled_content_refuses_malformed_chunks(chunk: str) -> None:
    with pytest.raises(ValueError, match="stream"):
        assembled_content(_sse(chunk))


def test_assembled_content_refuses_an_error_event_without_data() -> None:
    with pytest.raises(ValueError, match="error event"):
        assembled_content(b"event: error\n\n" + completion_sse(("a",)))


def test_assembled_content_reads_the_first_choice_only() -> None:
    body = _sse(
        '{"choices": []}',
        '{"choices": [{"delta": {"content": "a"}}, {"delta": {"content": "SECOND"}}]}',
        '{"choices": [{"delta": {"role": "assistant", "content": null}}]}',
    )
    assert assembled_content(body) == "a"
