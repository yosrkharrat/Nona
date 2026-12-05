"""Recorded extraction answers, one file per system (#157)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nona.bench.answers import Answer, AnswersError
from nona.bench.extraction.data import generate_extraction
from nona.bench.extraction.recorded import SYSTEMS_SCORED, answers_file, merge, to_do
from nona.bench.extraction.requests import request_messages
from nona.bench.extraction.templates import EXTRACTION_DEV
from nona.bench.restoration import fingerprint
from nona.bench.systems import IdentitySystem

PAIRS = generate_extraction(10, 7, "xdev", EXTRACTION_DEV)
CONVERSATIONS = [c for c, _ in PAIRS]


def _answered(system: IdentitySystem, index: int, text: str = '{"who": null}') -> Answer:
    conv = CONVERSATIONS[index]
    return Answer(conv.id, fingerprint(request_messages(system, conv)), system.name, text, "agent")


def test_the_scored_systems_and_their_files() -> None:
    assert SYSTEMS_SCORED == ("identity", "nona-ner", "presidio-fr", "llmguard")
    assert answers_file(Path("d"), "dev", "nona-ner") == Path("d/answers/dev/nona-ner.jsonl")


def test_to_do_skips_what_is_answered_and_is_shuffled_by_the_seed() -> None:
    system = IdentitySystem()
    todo = to_do(system, CONVERSATIONS, {CONVERSATIONS[0].id: _answered(system, 0)}, seed=1)
    ids = [item["id"] for item in todo]
    assert sorted(ids) == sorted(c.id for c in CONVERSATIONS[1:])
    assert ids != [c.id for c in CONVERSATIONS[1:]]  # not in dataset order
    assert [
        item["id"]
        for item in to_do(system, CONVERSATIONS, {CONVERSATIONS[0].id: _answered(system, 0)}, seed=1)
    ] == ids
    first = todo[0]
    conv = next(c for c in CONVERSATIONS if c.id == first["id"])
    assert first == {
        "id": conv.id,
        "system": "identity",
        "fingerprint": fingerprint(request_messages(system, conv)),
        "messages": request_messages(system, conv),
    }


def test_a_stale_answer_is_to_do_again() -> None:
    system = IdentitySystem()
    stale = Answer(CONVERSATIONS[0].id, "0" * 64, "identity", "{}", "agent")
    assert CONVERSATIONS[0].id in {i["id"] for i in to_do(system, CONVERSATIONS, {stale.id: stale}, seed=1)}


def test_merge_records_the_system_and_the_author() -> None:
    system = IdentitySystem()
    conv = CONVERSATIONS[0]
    item = {"id": conv.id, "fingerprint": fingerprint(request_messages(system, conv)), "answer": "{}"}
    merged = merge(system, CONVERSATIONS, {}, [item], "agent-7")
    assert merged == {conv.id: Answer(conv.id, item["fingerprint"], "identity", "{}", "agent-7")}


def test_merge_refuses_every_bad_line_at_once_by_id_never_by_text() -> None:
    system = IdentitySystem()
    good = {c.id: fingerprint(request_messages(system, c)) for c in CONVERSATIONS}
    a, b, c = CONVERSATIONS[0].id, CONVERSATIONS[1].id, CONVERSATIONS[2].id
    new = [
        {"id": a, "fingerprint": "0" * 64, "answer": "secret one"},
        {"id": "nope", "fingerprint": good[a], "answer": "secret two"},
        {"id": b, "fingerprint": good[b], "answer": "  "},
        {"id": c, "system": "nona-ner", "fingerprint": good[c], "answer": "secret three"},
    ]
    with pytest.raises(AnswersError) as caught:
        merge(system, CONVERSATIONS, {}, new, "agent")
    message = str(caught.value)
    for expected in (
        f"{a}: the fingerprint",
        "'nope': unknown id",
        f"{b}: the answer",
        f"{c}: answers nona-ner",
    ):
        assert expected in message
    assert "secret" not in message


def test_merge_keeps_nothing_when_a_line_is_bad() -> None:
    system = IdentitySystem()
    ok = {
        "id": CONVERSATIONS[0].id,
        "fingerprint": fingerprint(request_messages(system, CONVERSATIONS[0])),
        "answer": "{}",
    }
    with pytest.raises(AnswersError):
        merge(system, CONVERSATIONS, {}, [ok, {"id": "nope", "answer": "x"}], "agent")


def test_a_line_given_twice_is_refused() -> None:
    system = IdentitySystem()
    conv = CONVERSATIONS[0]
    item = {"id": conv.id, "fingerprint": fingerprint(request_messages(system, conv)), "answer": "{}"}
    with pytest.raises(AnswersError, match="given twice"):
        merge(system, CONVERSATIONS, {}, [item, item], "agent")


def test_the_todo_lines_are_json() -> None:
    (item,) = to_do(IdentitySystem(), CONVERSATIONS[:1], {}, seed=1)
    assert json.loads(json.dumps(item, ensure_ascii=False)) == item
