"""The streaming restorer (deep dive D, #130): any split of an answer restores like the whole answer."""

from __future__ import annotations

from collections.abc import Iterable

from nona.core import EntityType, Mapping, Nona, restore
from nona.core.pseudonymize import StreamRestorer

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
    for tail in ("ـ", "َ", "́", "‍"):  # tatweel, fatha, acute, ZWJ
        for nxt in ("ة", " "):
            text = "PERSON_1" + tail + nxt
            assert "".join(stream(["PERSON_1", tail, nxt])[0]) == restore(text, MAPPING), repr(text)


def test_left_boundary_sees_sent_text() -> None:
    for text in ("لPERSON_1", "ـلـPERSON_1", "abcPERSON_1", "كككPERSON_1"):
        assert "".join(stream([text[:-8], *text[-8:]])[0]) == restore(text, MAPPING), repr(text)


def test_multi_word_value_checked_on_the_normalized_view() -> None:
    text = "سَـلPERSON_2 et PHONE_1٢"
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
