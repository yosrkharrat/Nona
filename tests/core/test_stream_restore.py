"""The streaming restorer (deep dive D, #130): any split of an answer restores like the whole answer."""

from __future__ import annotations

import time
from collections.abc import Iterable

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from nona.core import EntityType, Mapping, Nona, restore
from nona.core.pseudonymize import StreamRestorer, restore_counted

MAPPING = Mapping({"PERSON_1": "Sami", "PERSON_2": "Ahmed Ben Salem", "PHONE_1": "+216 22 123 456"})


def stream(chunks: Iterable[str], mapping: Mapping = MAPPING) -> tuple[list[str], dict[EntityType, int]]:
    """Each feed's output, then the flush's, and the unknown counts."""
    r = StreamRestorer(mapping)
    out = [r.feed(c) for c in chunks]
    return [*out, r.flush()], r.unknown


def test_placeholder_cut_like_ollama_is_restored() -> None:
    out, _ = stream(["PERSON", "_", "1", " will call"])
    assert "".join(out) == "Sami will call"
    assert out[:3] == ["", "", ""]  # nothing could be sent while the placeholder was incomplete


def test_complete_placeholder_waits_for_one_more_character() -> None:
    out, _ = stream(["PERSON_1", "2 ans", "."], Mapping({"PERSON_1": "Sami", "PERSON_12": "Rim"}))
    assert out[0] == ""
    assert "".join(out) == "Rim ans."


def test_text_that_cannot_start_a_placeholder_is_sent_at_once() -> None:
    out, _ = stream(list("hello world"))
    assert out[:-1] == list("hello world")
    assert out[-1] == ""


def test_words_that_start_like_a_type_are_released() -> None:
    for text in ("personne", "Phones", "person 2a", "PERSONNE"):
        out, _ = stream(list(text))
        assert "".join(out) == restore(text, MAPPING)
    out, _ = stream(list("personne "))
    assert "".join(out[:-1]) == "personne "  # all sent once the space rules it out
    assert out[-1] == ""


def test_right_boundary_waits_for_soft_characters() -> None:
    for tail in ("\u0640", "\u064e", "́", "‍"):  # tatweel, fatha, acute, ZWJ
        for nxt in ("ة", " "):
            text = "PERSON_1" + tail + nxt
            assert "".join(stream(["PERSON_1", tail, nxt])[0]) == restore(text, MAPPING), repr(text)


def test_left_boundary_sees_sent_text() -> None:
    for text in ("لPERSON_1", "\u0640ل\u0640PERSON_1", "abcPERSON_1", "كككPERSON_1"):
        assert "".join(stream([text[:-8], *text[-8:]])[0]) == restore(text, MAPPING), repr(text)


def test_characters_that_normalize_to_nothing_settle_no_boundary() -> None:
    """Arabic presentation forms of a tatweel with a haraka are letters, but normalize to nothing: on the
    normalized view, where a multi-word value is checked, the boundary is the character after them."""
    mapping = Mapping({"PHONE_1": "+216 22 123 456"})
    for chunks in (
        ["PHONE_1\ufe77", "5"],
        ["PHONE 1\ufcf2", "\u0665 "],
        ["5" + "\ufe77" * 70, "PHONE_1 "],  # left: the context must reach past the run
    ):
        assert "".join(stream(chunks, mapping)[0]) == restore("".join(chunks), mapping), repr(chunks)


def test_multi_word_value_checked_on_the_normalized_view() -> None:
    text = "س\u064e\u0640لPERSON_2 et PHONE_1٢"
    assert "".join(stream(list(text))[0]) == restore(text, MAPPING)


def test_written_values_are_not_rescanned() -> None:
    mapping = Mapping({"PERSON_1": "PERSON_2 Corp", "PERSON_2": "Rim"})
    assert "".join(stream(["PERSON_", "1 ok"], mapping)[0]) == "PERSON_2 Corp ok"


def test_unknown_counted_once_across_chunks() -> None:
    _, unknown = stream(["PERS", "ON_9", " et PERSON_9."])
    assert unknown == {EntityType.PERSON: 2}


def test_flush_restores_a_placeholder_at_the_end_and_starts_a_new_text() -> None:
    r = StreamRestorer(MAPPING)
    assert r.feed("merci PERSON_1") == "merci "
    assert r.flush() == "Sami"
    assert r.flush() == ""
    assert r.feed("PERSON_1 ") == "Sami "  # no context left from the first text


def test_empty_mapping_and_empty_chunks() -> None:
    r = StreamRestorer(Mapping({}))
    assert r.feed("PERSON_1") == "PERSON_1"
    assert r.flush() == ""
    r = StreamRestorer(MAPPING)
    assert r.feed("") == ""
    assert r.flush() == ""


def test_repr_shows_nothing() -> None:
    r = StreamRestorer(MAPPING)
    r.feed("Sami PERSON")
    assert repr(r) == "<StreamRestorer>"
    assert "Sami" not in str(r)


def test_conversation_makes_a_stream_restorer() -> None:
    conversation = Nona().anonymize_messages(["Appelle Ahmed Ben Salem au +216 22 123 456"])
    r = conversation.stream_restorer()
    assert r.feed("PHONE") + r.feed("_1.") + r.flush() == restore("PHONE_1.", conversation.mapping)


# A single-word name, a multi-word name, a multi-word phone, and a type with `_` in its name.
MAPPING_ALL = Mapping(
    {
        "PERSON_1": "Sami",
        "PERSON_2": "Ahmed Ben Salem",
        "PHONE_1": "+216 22 123 456",
        "IP_ADDRESS_1": "192.0.2.1",
    }
)
_PIECES = [
    *("PERSON_1", "person 2", "Person1", "PERSON 1", "PHONE_1", "phone 1", "IP_ADDRESS_1", "ip address 1"),
    *("PERSON_9", "PHONE_7", "EMAIL_3", "PERSON_1234567", "PERSON-1", "PERSON_12", "PER", "PERSO", "PHON"),
    *("a", "Z", "7", "س", "ة", "٢", "_", " ", "*", "'s", ".", "\n"),
    *("\u0640", "\u064b", "\u064e", "\u0652", "\u0301", "\u200d", "\u200c"),
    *("و", "ف", "ب", "ل", "ك"),
    *("é", "É", "télé", "e\u0301", "\u013f", "\uff4d"),  # Latin letters beyond ASCII, #140
    *("\u0130", "\u0131", "\u017f", "\u212a"),  # taken for ASCII letters by re.IGNORECASE
    # letters that normalize to nothing (presentation forms of a tatweel with a haraka), and other
    # normalization and grapheme-cluster cases
    *("\ufcf2", "\ufcf3", "\ufcf4", "\ufe71", "\ufe77", "\ufe79", "\ufe7b", "\ufe7d", "\ufe7f"),
    *("\u0654", "\u0653", "\u20e3", "\u1100", "\u1161", "\U0001f1f9", "\u00bd", "\u00b2", "\u2460", "\ufb01"),
]
_piece = st.one_of(st.sampled_from(_PIECES), st.text(max_size=5))


@st.composite
def answers(draw: st.DrawFn) -> str:
    return "".join(draw(st.lists(_piece, max_size=30)))


def split_at(text: str, cuts: Iterable[int]) -> list[str]:
    points = sorted({min(c, len(text)) for c in cuts})
    return [text[a:b] for a, b in zip([0, *points], [*points, len(text)], strict=True)]


@st.composite
def answers_and_cuts(draw: st.DrawFn) -> tuple[str, list[str]]:
    text = draw(answers())
    cuts = draw(st.lists(st.integers(min_value=0, max_value=len(text)), max_size=len(text) + 1))
    return text, split_at(text, cuts)


@settings(max_examples=500, deadline=None)
@given(answers_and_cuts())
@example(("PERSON_1 PERS", ["PERSON_1", " PERS"]))  # a finished match before a held tail
@example(("PERSON_1\u0640ة", ["PERSON_1", "\u0640", "ة"]))
@example(("كككPERSON_1 ", ["ككك", "PERSON_1", " "]))
@example(("س\u064e\u0640لPERSON_2 et PHONE_1٢", list("س\u064e\u0640لPERSON_2 et PHONE_1٢")))
@example(("x" * 70 + "\u0640" * 80 + "لPERSON_1 ", ["x" * 70 + "\u0640" * 80 + "ل", "PERSON_1 "]))
@example(("PHONE_1\ufe775", ["PHONE_1\ufe77", "5"]))  # normalizes to nothing: not a boundary yet
@example(("5" + "\ufe77" * 70 + "PHONE_1 ", ["5" + "\ufe77" * 70, "PHONE_1 "]))
def test_any_split_restores_like_the_whole_text(text_and_chunks: tuple[str, list[str]]) -> None:
    text, chunks = text_and_chunks
    expected = restore_counted(text, MAPPING_ALL)
    out, unknown = stream(chunks, MAPPING_ALL)
    assert "".join(out) == expected.text
    assert unknown == dict(expected.unknown)


@settings(max_examples=200, deadline=None)
@given(answers())
def test_one_character_per_chunk(text: str) -> None:
    out, unknown = stream(list(text), MAPPING_ALL)
    expected = restore_counted(text, MAPPING_ALL)
    assert "".join(out) == expected.text
    assert unknown == dict(expected.unknown)


@settings(max_examples=200, deadline=None)
@given(st.text(), st.lists(st.integers(min_value=0, max_value=200)))
def test_arbitrary_text_any_split(text: str, cuts: list[int]) -> None:
    assert "".join(stream(split_at(text, cuts), MAPPING_ALL)[0]) == restore(text, MAPPING_ALL)


def test_long_answer_one_char_at_a_time_is_linear() -> None:
    text = "Sami et PERSON_1, person 2 a appelé PHONE_1\u0640. personne " * 1_000  # ~60k characters
    started = time.perf_counter()
    out, _ = stream(list(text), MAPPING_ALL)
    assert time.perf_counter() - started < 10  # quadratic would take minutes
    assert "".join(out) == restore(text, MAPPING_ALL)


def test_a_placeholder_next_to_a_run_over_the_cap_is_left_as_written() -> None:
    """Over 256 soft characters (or proclitics, on the left) next to a placeholder, the stream leaves it as
    written instead of buffering the run: it never writes a value, and its time stays linear (the user's
    choice, 2026-12-03)."""
    fatha, tatweel = "\u064e", "\u0640"
    right = "PERSON_1" + fatha * 257 + " "
    assert "".join(stream(list(right))[0]) == right
    at_cap = "PERSON_1" + fatha * 256 + " "
    assert "".join(stream(list(at_cap))[0]) == restore(at_cap, MAPPING)
    left = "x " + tatweel * 257 + "PHONE_1 "
    assert "".join(stream(list(left))[0]) == left
    at_cap = "x " + tatweel * 256 + "PHONE_1 "
    assert "".join(stream(list(at_cap))[0]) == restore(at_cap, MAPPING)


def test_proclitics_count_toward_the_cap_only_where_a_name_walks_over_them() -> None:
    """Only a name's boundary walks back over proclitics, and over two at most: a phone after 300 `و` is
    judged like any phone, and a name keeps the letter that decides it, even past runs around one."""
    tatweel = "\u0640"
    for text in (
        "و" * 300 + "PHONE_1 ",
        "و" * 300 + "PERSON_1 ",
        "x " + tatweel * 100 + "و" + tatweel * 100 + "PERSON_1 ",
    ):
        assert "".join(stream(list(text))[0]) == restore(text, MAPPING), repr(text[:8])
    # 401 characters that don't settle a name's boundary: over the cap, left as written (restore writes it)
    over = "x " + tatweel * 200 + "و" + tatweel * 200 + "PERSON_1 "
    assert "".join(stream(list(over))[0]) == over


def test_unknown_placeholders_next_to_a_long_run_are_still_counted() -> None:
    _, unknown = stream(list("\u0640" * 300 + "PERSON_9 " + "PERSON_8" + "\u064e" * 300 + " "))
    assert unknown == {EntityType.PERSON: 2}


def test_long_runs_stay_linear() -> None:
    for text in ("a" + "\u0640" * 20_000, "PERSON_1" + "\u064e" * 20_000 + " ", "و" * 20_000 + "PHONE_1 "):
        started = time.perf_counter()
        stream(list(text))
        assert time.perf_counter() - started < 5, repr(text[:10])  # quadratic took 9 to 20 s


def test_the_letter_that_decides_a_boundary_is_kept_far_back() -> None:
    """A run just under the cap puts the deciding letter 257 characters back: the kept context must reach it,
    for a name (`strict_at`) and for a multi-word value (the normalized view)."""
    for placeholder in ("PERSON_1", "PHONE_1"):
        text = "y" * 400 + "a" + "ـ" * 256 + placeholder + " "
        assert "".join(stream(list(text))[0]) == restore(text, MAPPING) == text  # glued to `a`: left


def test_restored_unknown_is_read_only() -> None:
    result = restore_counted("PERSON_9", Mapping({"PERSON_1": "Sami"}))
    with pytest.raises(TypeError):
        result.unknown[EntityType.PERSON] = 0  # type: ignore[index]
