"""The SSE codec: bytes in any split become events, events become bytes (WHATWG line rules)."""

from __future__ import annotations

import time

from hypothesis import given
from hypothesis import strategies as st

from nona.proxy.sse import Event, EventDecoder, encode

STREAM = (
    b'data: {"a": "PERSON_1 caf\xc3\xa9"}\r\n\r\n'
    b": keep-alive\n\n"
    b"event: ping\rdata: x\rdata: y\r\r"
    b"id: 7\ndata\n\n"
    b"data: [DONE]\n\n"
)


def test_events_and_line_endings() -> None:
    events = EventDecoder().feed(STREAM)
    assert [e.lines for e in events] == [
        ('data: {"a": "PERSON_1 café"}',),
        (": keep-alive",),
        ("event: ping", "data: x", "data: y"),
        ("id: 7", "data"),
        ("data: [DONE]",),
    ]
    assert [e.data for e in events] == ['{"a": "PERSON_1 café"}', None, "x\ny", "", "[DONE]"]


@given(st.lists(st.integers(1, len(STREAM) - 1), unique=True))
def test_any_byte_split_gives_the_same_events(cuts: list[int]) -> None:
    decoder, got, last = EventDecoder(), [], 0
    for cut in [*sorted(cuts), len(STREAM)]:
        got += decoder.feed(STREAM[last:cut])
        last = cut
    assert got + decoder.end() == EventDecoder().feed(STREAM)


def test_one_byte_at_a_time() -> None:  # the \r\n and é cuts, explicitly
    decoder = EventDecoder()
    got = [e for i in range(len(STREAM)) for e in decoder.feed(STREAM[i : i + 1])] + decoder.end()
    assert got == EventDecoder().feed(STREAM)


def test_leading_bom_dropped_and_invalid_utf8_replaced() -> None:
    assert EventDecoder().feed(b"\xef\xbb\xbfdata: a\xff\n\n")[0].data == "a�"


def test_last_event_without_blank_line_is_dropped_at_end() -> None:
    # WHATWG: an event the stream ends before its blank line is discarded (a cut-off `data: {"choices…`)
    for tail in (b"data: tail", b"data: tail\n", b'data: {"choices":[{"delta":{"content":"Hel'):
        decoder = EventDecoder()
        assert decoder.feed(tail) == []
        assert decoder.end() == []
    decoder = EventDecoder()  # a final `\r` is a line end, known only at the end: that event is complete
    assert decoder.feed(b"data: a\n\r") == []
    assert [e.data for e in decoder.end()] == ["a"]


def test_with_data_and_encode() -> None:
    event = Event(("event: x", "data: a", "id: 1", "data: b"))
    assert encode(event.with_data("A\nB")) == b"event: x\nid: 1\ndata: A\ndata: B\n\n"


def test_with_data_splits_on_every_line_ending() -> None:
    event = Event(()).with_data("a\revent: evil")
    assert event.lines == ("data: a", "data: event: evil")
    assert EventDecoder().feed(encode(event))[0].data == "a\nevent: evil"


def test_long_unterminated_line_decodes_in_linear_time() -> None:
    decoder, start = EventDecoder(), time.monotonic()
    assert all(decoder.feed(b"x" * 100) == [] for _ in range(20_000))
    events = decoder.feed(b"\n\n")
    assert [e.lines for e in events] == [("x" * 2_000_000,)]
    assert time.monotonic() - start < 5
