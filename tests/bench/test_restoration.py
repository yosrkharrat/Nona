"""The restoration failure rate (#132): placeholder matcher, splitter, SSE bodies, and the restore pass."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nona.bench.answers import Answer
from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.metrics import Rate
from nona.bench.restoration import (
    Exchange,
    Exchanger,
    Reply,
    Tally,
    assembled_content,
    completion_sse,
    fingerprint,
    last_request,
    restore_pass,
    stream_pieces,
    tally,
)
from nona.bench.systems import IdentitySystem
from nona.bench.systems.proxy import ProxySystem, bench_config
from nona.config import build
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


PHONES = frozenset({(EntityType.PHONE, 1), (EntityType.PHONE, 2), (EntityType.PHONE, 3)})


@pytest.mark.parametrize("text", ["smartphone 2", "telephone 1", "Telephone_3", "microphone 3"])
def test_a_type_inside_a_word_is_not_a_placeholder(text: str) -> None:
    assert tally(text, PHONES).refers == 0


@pytest.mark.parametrize(
    "text", ["monsieurperson_1", "MonsieurPerson 1", "MonsieurPerson_1", "aIP-ADDRESS 2"]
)
def test_a_glued_type_counts_only_in_upper_case_as_issued(text: str) -> None:
    assert tally(text, ISSUED).refers == 0


@pytest.mark.parametrize("text", ["TELEPHONE 1", "MICROPHONE-2", "IPHONE 2", "IPHONE-1"])
def test_a_glued_type_needs_its_underscore_as_issued(text: str) -> None:
    assert tally(text, PHONES).refers == 0


def test_a_glued_type_with_its_underscore_still_pieces_inside() -> None:
    pieces = stream_pieces("xTELEPHONE_1 y", 0)
    assert "".join(pieces) == "xTELEPHONE_1 y"
    assert len(pieces) > 1


def test_the_type_is_read_as_the_restorer_reads_it() -> None:
    issued = frozenset({(EntityType.LOCATION, 1)})
    assert tally("LOCAT\u0130ON_1", issued).refers == 1


# `TÉLÉPHONE_1` like `IPHONE_2`: written exactly as issued, glued, so counted (an upper bound)
@pytest.mark.parametrize("text", ["IPHONE_2", "TÉLÉPHONE_1", "22 123 456PHONE_3", "_phone 1", "(phone 2)"])
def test_upper_case_glued_and_unglued_any_case_still_count(text: str) -> None:
    assert tally(text, PHONES).refers == 1


@pytest.mark.parametrize("text", ["سميرPerson_1", "لPerson_1"])
def test_any_case_counts_after_a_letter_the_restorer_allows(text: str) -> None:
    # the restorer refuses a Latin letter or a digit on the left (`PLACEHOLDER_LEFT`): as wide as it
    assert tally(text, ISSUED).refers == 1


@pytest.mark.parametrize(
    "text", ["Mon téléphone 1", "éPerson_1", "te\u0301le\u0301phone 1", "\u025bphone 1", "\u0259Person_1"]
)
def test_a_type_name_that_ends_a_latin_word_is_not_a_reference(text: str) -> None:
    # #140: no longer restored into the word, and not counted as a restored reference either
    assert tally(text, ISSUED | PHONES).refers == 0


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


@pytest.mark.parametrize("seed", range(20))
def test_pieces_cut_after_a_placeholder_and_inside_its_number(seed: int) -> None:
    ends = set(itertools.accumulate(len(p) for p in stream_pieces("PERSON_12abc", seed)))
    assert {6, 7, 8, 9} <= ends  # PERSON | _ | 1 | 2 | abc


@pytest.mark.parametrize("text", ["سميرPerson_1", "لPerson_1"])
@pytest.mark.parametrize("seed", range(5))
def test_pieces_cut_inside_a_mixed_case_placeholder_after_a_non_ascii_letter(text: str, seed: int) -> None:
    start = text.index("P")
    ends = set(itertools.accumulate(len(p) for p in stream_pieces(text, seed)))
    assert {start + 6, start + 7} <= ends  # Person | _ | 1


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


# --------------------------------------------------------------------------- the restore pass

LOADED = build(bench_config("disabled"))
AUTHOR = "test author"


FAKE_MESSAGES = [{"role": "user", "content": "Rappelle PERSON_1"}]


class FakeExchanger:
    """Answers every request with the same messages; the client gets the reply's text as is, or what
    `received` makes of the reply. Records the replies it got."""

    def __init__(self, name: str = "nona", received: Callable[[Reply | None], str] | None = None) -> None:
        self._name = name
        self._received = received
        self.replies: list[Reply | None] = []

    @property
    def name(self) -> str:
        return self._name

    def exchange(self, conversation: Conversation, reply: Reply | None = None) -> Exchange:
        self.replies.append(reply)
        text = "ok" if reply is None else reply.text
        if self._received is not None:
            text = self._received(reply)
        return Exchange([dict(m) for m in FAKE_MESSAGES], text, frozenset({(EntityType.PERSON, 1)}))


def _answer(c: Conversation, text: str, *, system: str = "nona", print_: str | None = None) -> Answer:
    return Answer(c.id, print_ or fingerprint(FAKE_MESSAGES), system, text, AUTHOR)


def _recorded(system: ProxySystem, c: Conversation, text: str) -> Answer:
    request = last_request(c)
    assert request is not None
    return Answer(c.id, fingerprint(system.exchange(request).messages), system.name, text, AUTHOR)


def test_systems_on_the_wire_are_exchangers() -> None:
    assert isinstance(ProxySystem(LOADED, name="nona"), Exchanger)
    assert isinstance(FakeExchanger(), Exchanger)
    assert not isinstance(IdentitySystem(), Exchanger)


def test_restore_pass_counts_what_the_user_still_sees() -> None:
    """Exact: restored. Glued to a word: the restorer refuses it on purpose, a restorable spelling. A near
    miss: a spelling the restorer doesn't read. Both still seen by the user."""
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Rappelle Sami Trabelsi demain"))
    a = _recorded(system, c, "Merci PERSON_1, et MonsieurPERSON_1 et Person #1.")
    r = restore_pass(system, [c], {c.id: a})
    assert r.failures == Rate(2, 3)
    assert (r.restorable_spelling, r.other_spelling, r.unknown) == (1, 1, 0)
    assert r.mismatches == ()
    assert (r.used, r.recorded, r.conversations, r.stale, r.authors) == (1, 1, 1, (), (AUTHOR,))


def test_restore_pass_counts_a_mixed_case_placeholder_after_an_arabic_letter() -> None:
    """Glued to a word, the restorer leaves `سميرPerson_1`: written and seen. After a proclitic it restores
    `لPerson_1`: written, not seen."""
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Rappelle Sami Trabelsi demain"))
    glued = restore_pass(system, [c], {c.id: _recorded(system, c, "سميرPerson_1")})
    assert (glued.failures, glued.restorable_spelling) == (Rate(1, 1), 1)
    proclitic = restore_pass(system, [c], {c.id: _recorded(system, c, "لPerson_1")})
    assert proclitic.failures == Rate(0, 1)


def test_restore_pass_counts_an_unissued_number_apart() -> None:
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Rappelle Sami Trabelsi demain"))
    r = restore_pass(system, [c], {c.id: _recorded(system, c, "PERSON_1 et PERSON_7")})
    assert (r.failures, r.unknown) == (Rate(0, 1), 1)


def test_stream_cut_inside_placeholders_matches_json() -> None:
    """Twenty dev conversations, each answered with every placeholder its request issued, streamed in pieces
    cut inside each placeholder: the client gets the same text as from the JSON answer, all restored."""
    system = ProxySystem(LOADED, name="nona")
    answers: dict[str, Answer] = {}
    picked: list[Conversation] = []
    for c in load_jsonl(DEV):
        request = last_request(c)
        if request is None:
            continue
        sent = system.exchange(request, Reply("ok"))
        messages, ids = sent.messages, sorted(sent.issued)
        if not ids:
            continue
        text = "Bien noté : " + ", ".join(f"{t.value}_{n}" for t, n in ids) + "."
        answers[c.id] = Answer(c.id, fingerprint(messages), system.name, text, AUTHOR)
        picked.append(c)
        if len(picked) == 20:
            break
    r = restore_pass(system, picked, answers)
    assert r.used == 20
    assert r.mismatches == ()
    assert r.failures.total > 20
    assert r.failures.hits == 0


def test_a_placeholder_the_user_typed_is_not_issued() -> None:
    """Nona reserves a number the user typed and never issues it: the restorer doesn't hold `PERSON_3`, so the
    model repeating it is neither written nor seen as a failure; it is an unknown number."""
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Rappelle Sami Trabelsi, dossier PERSON_3"))
    sent = system.exchange(c, Reply("ok"))
    assert "PERSON_3" in sent.messages[0]["content"]
    assert sent.issued == {(EntityType.PERSON, 1)}
    r = restore_pass(system, [c], {c.id: _recorded(system, c, "PERSON_1 et PERSON_3")})
    assert (r.failures, r.unknown) == (Rate(0, 1), 1)


def _issued_by_library(c: Conversation) -> set[tuple[EntityType, int]]:
    mapping = LOADED.profiles["default"].anonymize_messages([t.text for t in c.turns]).mapping
    return {(EntityType(p.rpartition("_")[0]), int(p.rpartition("_")[2])) for p in mapping.placeholders}


def test_payloads_anonymize_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The leak scoring needs no issued set: only the proxy's own call, no second `anonymize_messages`."""
    system = ProxySystem(LOADED, name="nona")
    nona = LOADED.profiles["default"]
    calls: list[int] = []
    original = nona.anonymize_messages

    def counted(messages: Sequence[str]) -> object:
        calls.append(1)
        return original(messages)

    monkeypatch.setattr(nona, "anonymize_messages", counted)
    c = _conversation(("user", "Rappelle Sami Trabelsi demain"))
    system.payloads(c)
    assert len(calls) == 1
    assert system.exchange(c).issued == frozenset()
    calls.clear()
    assert system.exchange(c, Reply("ok")).issued == {(EntityType.PERSON, 1)}
    assert len(calls) == 2


def test_exchange_issues_what_the_request_mapping_holds() -> None:
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Écris à sami.trabelsi@example.tn ou appelle le 22 123 456"))
    sent = system.exchange(c, Reply("ok"))
    assert sent.issued == _issued_by_library(c) == {(EntityType.EMAIL, 1), (EntityType.PHONE, 1)}


def test_the_mapping_placeholders_all_reach_the_upstream() -> None:
    """Sanity: the proxy and the library agree, on dev conversations, about what was issued."""
    system = ProxySystem(LOADED, name="nona")
    checked = 0
    for c in load_jsonl(DEV)[:40]:
        request = last_request(c)
        if request is None:
            continue
        sent = system.exchange(request, Reply("ok"))
        assert sent.issued == _issued_by_library(request), c.id
        payload = "\n".join(m["content"] for m in sent.messages)
        assert all(f"{t.value}_{n}" in payload for t, n in sent.issued), c.id
        checked += bool(sent.issued)
    assert checked >= 10


def test_awkward_answer_streams_like_json() -> None:
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "bonjour"))
    r = restore_pass(system, [c], {c.id: _recorded(system, c, 'Ligne 1\r\nIl a dit "oui" 🙂')})
    assert r.used == 1
    assert r.mismatches == ()
    assert r.failures == Rate(0, 0)


def test_restore_pass_replays_the_answer_as_json_then_seeded_pieces() -> None:
    fake = FakeExchanger()
    c = _conversation(("user", "a"), ("assistant", "b"))
    text = "Merci PERSON_1, à bientôt."
    restore_pass(fake, [c], {c.id: _answer(c, text)})
    assert fake.replies == [Reply(text), Reply(text, stream_pieces(text, zlib.crc32(c.id.encode())))]


def test_a_stream_that_differs_is_a_mismatch() -> None:
    fake = FakeExchanger(received=lambda reply: "x" if reply is not None and reply.pieces else "y")
    convs = load_jsonl(DEV)[:2]
    r = restore_pass(fake, convs, {c.id: _answer(c, "PERSON_1") for c in convs})
    assert r.mismatches == tuple(c.id for c in convs)


def test_stale_answer_is_listed_for_its_own_system_only() -> None:
    c = load_jsonl(DEV)[0]
    answer = _answer(c, "PERSON_1", system="nona-ner", print_="0" * 64)
    ner = restore_pass(FakeExchanger("nona-ner"), [c], {c.id: answer})
    assert (ner.stale, ner.used, ner.recorded) == ((c.id,), 0, 1)
    nona = restore_pass(FakeExchanger("nona"), [c], {c.id: answer})
    assert (nona.stale, nona.used, nona.recorded) == ((), 0, 1)
    assert nona.failures == Rate(0, 0)


def test_answer_for_an_unknown_id_is_stale() -> None:
    convs = load_jsonl(DEV)[:1]
    ghost = dataclasses.replace(convs[0], id="dev-9999")
    answers = {"dev-9999": _answer(ghost, "PERSON_1")}
    r = restore_pass(FakeExchanger("nona"), convs, answers)
    assert (r.stale, r.used, r.recorded, r.conversations) == (("dev-9999",), 0, 1, 1)
    assert restore_pass(FakeExchanger("nona-ner"), convs, answers).stale == ()


def test_answer_for_a_conversation_without_a_request_is_stale() -> None:
    c = _conversation(("assistant", "Bonjour"))
    answer = _answer(c, "PERSON_1")
    r = restore_pass(FakeExchanger("nona"), [c], {c.id: answer})
    assert (r.stale, r.used, r.recorded) == ((c.id,), 0, 1)
    assert restore_pass(FakeExchanger("nona-ner"), [c], {c.id: answer}).stale == ()


def test_no_answers_gives_empty_coverage() -> None:
    fake = FakeExchanger()
    conversations: Sequence[Conversation] = load_jsonl(DEV)[:5]
    r = restore_pass(fake, conversations, {})
    assert (r.used, r.recorded, r.conversations, r.failures.value) == (0, 0, len(conversations), None)
    assert (r.mismatches, r.stale, r.authors) == ((), (), ())
    assert fake.replies == []


def test_authors_are_sorted_and_distinct() -> None:
    convs = load_jsonl(DEV)[:3]
    answers = {
        c.id: dataclasses.replace(_answer(c, "PERSON_1"), author=author)
        for c, author in zip(convs, ("b", "a", "b"), strict=True)
    }
    assert restore_pass(FakeExchanger(), convs, answers).authors == ("a", "b")
