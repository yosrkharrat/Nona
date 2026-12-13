"""`nona.core.jsonio`: the one rule for reading and writing JSON (#138)."""

from __future__ import annotations

import copy
import json

import pytest

from nona.core.jsonio import (
    MAX_ANSWER_DEPTH,
    Number,
    UnreadableError,
    dumps,
    json_string_body,
    loads_answer,
    loads_strict,
)

# --- answers: what the upstream wrote, kept ---------------------------------------------------------------


@pytest.mark.parametrize(
    "literal",
    ["NaN", "Infinity", "-Infinity", "1e999", "-1e999", "1.10", "1E5", "0.1", "-0.0", "2.5e-7"],
)
def test_answer_numbers_are_written_back_as_sent(literal: str) -> None:
    raw = f'{{"score": {literal}, "n": 3}}'
    loaded = loads_answer(raw)
    assert isinstance(loaded, dict)
    assert isinstance(loaded["score"], Number)
    assert dumps(loaded, separators=(",", ":")) == raw.replace(" ", "")


def test_answer_number_is_a_float_and_survives_a_deep_copy() -> None:
    loaded = loads_answer(b'{"x": [1.10]}')
    assert isinstance(loaded, dict)
    copied = copy.deepcopy(loaded)
    assert copied == loaded
    assert isinstance(copied["x"], list)
    number = copied["x"][0]
    assert isinstance(number, Number)
    assert isinstance(number, float)
    assert number.text == "1.10"


def test_answer_minus_zero_comes_back_as_zero() -> None:
    """The documented exception: integers are Python ints."""
    assert dumps(loads_answer(b'{"x": -0}'), separators=(",", ":")) == '{"x":0}'


def test_answer_ints_stay_ints() -> None:
    loaded = loads_answer(b'{"index": 0, "big": 123456789012345678901234567890}')
    assert loaded == {"index": 0, "big": 123456789012345678901234567890}
    assert isinstance(loaded, dict)
    assert type(loaded["index"]) is int


def test_answer_duplicate_keys_keep_the_last_value_as_client_parsers_do() -> None:
    assert loads_answer(b'{"a": 1, "a": 2}') == {"a": 2}


def test_answer_too_deep_is_unreadable() -> None:
    ok = "[" * MAX_ANSWER_DEPTH + "]" * MAX_ANSWER_DEPTH
    assert loads_answer(ok) is not None
    too_deep = "[" * (MAX_ANSWER_DEPTH + 1) + "]" * (MAX_ANSWER_DEPTH + 1)
    with pytest.raises(UnreadableError):
        loads_answer(too_deep)
    with pytest.raises(UnreadableError):
        loads_answer("[" * 200_000 + "]" * 200_000)  # past what the parser itself can take


@pytest.mark.parametrize("raw", [b"not json", b'{"a": 1', b"\xff\xfe{}", b""])
def test_answer_not_json_is_unreadable(raw: bytes) -> None:
    with pytest.raises(UnreadableError):
        loads_answer(raw)


def test_unreadable_is_a_value_error() -> None:
    assert issubclass(UnreadableError, ValueError)


# --- writing ------------------------------------------------------------------------------------------------


def test_dumps_keeps_text_readable_and_escapes_only_strings_utf8_cant_hold() -> None:
    value = {"ok": "Ahmed é 😀", "cut": "fin \ud83d", "key \ud83d": 1}
    out = dumps(value, separators=(",", ":"))
    out.encode("utf-8")  # always sendable
    assert '"Ahmed é 😀"' in out
    assert '"fin \\ud83d"' in out
    assert '"key \\ud83d"' in out
    assert json.loads(out) == value


def test_dumps_matches_json_dumps_for_plain_values() -> None:
    value = {"a": [1, 2.5, True, False, None, 'x\n"y\\'], "b": {}, "c": []}
    for separators in ((",", ":"), (", ", ": ")):
        assert dumps(value, separators=separators) == json.dumps(
            value, ensure_ascii=False, separators=separators
        )


def test_json_string_body_escapes_for_a_place_inside_a_json_string() -> None:
    assert json_string_body('O"Brien') == 'O\\"Brien'
    assert json_string_body("C:\\temp\nx") == "C:\\\\temp\\nx"
    assert json_string_body("Amel é") == "Amel é"


# --- requests: strict, as before ------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [b'{"x": NaN}', b'{"x": -Infinity}', b'{"x": 1e999}'])
def test_strict_refuses_what_json_doesnt_have(raw: bytes) -> None:
    with pytest.raises(UnreadableError):
        loads_strict(raw)


def test_strict_duplicate_keys_only_when_asked() -> None:
    assert loads_strict(b'{"a": 1, "a": 2}') == {"a": 2}
    with pytest.raises(UnreadableError):
        loads_strict(b'{"a": 1, "a": 2}', unique_keys=True)


def test_strict_numbers_are_plain_floats() -> None:
    loaded = loads_strict(b'{"x": 1.5}')
    assert isinstance(loaded, dict)
    assert type(loaded["x"]) is float


def test_strict_lets_the_parsers_recursion_error_through() -> None:
    """For the caller to decide: refused in a request, left as written in answer tool arguments."""
    with pytest.raises(RecursionError):
        loads_strict("[" * 200_000 + "]" * 200_000)
