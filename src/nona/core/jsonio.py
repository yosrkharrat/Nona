"""Reading and writing JSON: one rule for requests and one for upstream answers, shared by every path (#138).

Requests are read strictly (`loads_strict`): no `NaN`, no `Infinity`, no number too large for a float. Nona
must scan and forward exactly what it read, and those can't be written back as JSON.

Answers are read as the upstream wrote them (`loads_answer`), streamed or not, so the client gets the same
JSON with only its strings restored: every float, `NaN` and `Infinity` (a Python server's `-inf` logprob) and
`1e999` kept as a `Number` and written back by `dumps` exactly as sent; a repeated key keeps its last value,
as every client's parser does. An answer nested deeper than `MAX_ANSWER_DEPTH` is `UnreadableError`: walking
it could exceed Python's stack, so the caller restores it as text, each value escaped with
`json_string_body` (a placeholder can only sit inside a JSON string).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Self, TypeAlias

JSON: TypeAlias = dict[str, "JSON"] | list["JSON"] | str | int | float | bool | None

# Far deeper than any chat completion (about 10 levels with logprobs), far shallower than Python's stack.
MAX_ANSWER_DEPTH = 128


class UnreadableError(ValueError):
    """Not JSON this rule reads: malformed, not UTF-8, refused by the strict rule, or nested too deep."""


class Number(float):
    """A JSON number from an answer: a float for every check and walk, written back by `dumps` exactly as
    the upstream wrote it (`1.10`, `1E5`, `NaN`, `-Infinity`, `1e999`)."""

    __slots__ = ("text",)
    text: str

    def __new__(cls, text: str) -> Self:
        number = super().__new__(cls, text)
        number.text = text
        return number

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self


def _refused(_literal: str) -> float:
    raise UnreadableError  # NaN, Infinity: read by `json.loads`, not JSON


def _finite(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):  # `1e999`: Python reads it as inf, which isn't JSON
        raise UnreadableError
    return value


def _unique(pairs: list[tuple[str, JSON]]) -> dict[str, JSON]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise UnreadableError
    return dict(pairs)


def _load(raw: str | bytes, **hooks: Callable[..., object] | None) -> JSON:
    try:
        loaded: JSON = json.loads(raw, **hooks)  # pyright: ignore[reportArgumentType]
    except (ValueError, RecursionError) as exc:  # JSONDecodeError, UnicodeDecodeError, ours; past the stack
        raise UnreadableError from exc
    return loaded


def loads_strict(raw: str | bytes, *, unique_keys: bool = False) -> JSON:
    """`raw` as strict JSON, or `UnreadableError`. `unique_keys`: a repeated key is refused too (tool-call
    arguments, where `json.loads` would keep the last value and the others would go upstream unscanned)."""
    return _load(
        raw, parse_constant=_refused, parse_float=_finite, object_pairs_hook=_unique if unique_keys else None
    )


def nested_within(value: JSON, limit: int = MAX_ANSWER_DEPTH) -> bool:
    """No list or object in `value` is nested deeper than `limit` (the outermost is at depth 1), so walking
    it can't exceed Python's stack. Iterative: the point is not to recurse."""
    stack: list[tuple[JSON, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict):
            children: list[JSON] = list(item.values())
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth > limit:
            return False
        stack.extend((child, depth + 1) for child in children)
    return True


def _int(literal: str) -> int | float:
    """An int, but `-0` (valid JSON, which JavaScript reads as -0) kept as written."""
    return Number(literal) if literal == "-0" else int(literal)


def loads_answer(raw: str | bytes) -> JSON:
    """An upstream answer (a whole body or one stream event) as the upstream wrote it (module docstring), or
    `UnreadableError`."""
    loaded = _load(raw, parse_float=Number, parse_constant=Number, parse_int=_int)
    if not nested_within(loaded):
        raise UnreadableError
    return loaded


def _string(text: str) -> str:
    """`text` as a JSON string, readable; escaped as `\\uXXXX` only if it holds a lone surrogate
    (`\\ud83d`, an emoji cut between two stream chunks), which is valid JSON but can't be sent as UTF-8."""
    written = json.dumps(text, ensure_ascii=False)
    try:
        written.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(text)
    return written


def _write(value: JSON, out: list[str], item_sep: str, key_sep: str) -> None:
    if isinstance(value, str):
        out.append(_string(value))
    elif isinstance(value, Number):
        out.append(value.text)
    elif value is None or isinstance(value, bool | int | float):
        out.append(json.dumps(value))
    elif isinstance(value, list):
        out.append("[")
        for i, item in enumerate(value):
            if i:
                out.append(item_sep)
            _write(item, out, item_sep, key_sep)
        out.append("]")
    else:
        out.append("{")
        for i, (key, item) in enumerate(value.items()):
            if i:
                out.append(item_sep)
            out.append(_string(key))
            out.append(key_sep)
            _write(item, out, item_sep, key_sep)
        out.append("}")


def dumps(value: JSON, *, separators: tuple[str, str] = (", ", ": ")) -> str:
    """`value` as JSON text that can always be sent as UTF-8: `json.dumps(value, ensure_ascii=False)` but with
    each `Number` as the upstream wrote it and each string `_string` can't keep readable escaped."""
    out: list[str] = []
    _write(value, out, *separators)
    return "".join(out)


def json_like(text: str) -> bool:
    """`text` reads as JSON meant to be parsed (an object or an array), even if it can't be: restored as
    text, its values are then escaped with `json_string_body`."""
    return text.lstrip().startswith(("{", "["))


def json_string_body(value: str) -> str:
    """`value` as it is written inside a JSON string, quotes left out: for restoring JSON as text."""
    return _string(value)[1:-1]
