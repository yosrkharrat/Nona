"""Reading and writing JSON: one rule for requests and one for upstream answers, shared by every path (#138).

Requests are read strictly (`loads_strict`): no `NaN`, no `Infinity`, no number too large for a float. Nona
must scan and forward exactly what it read, and those can't be written back as JSON.

Answers are read as the upstream wrote them (`loads_answer`), streamed or not, so the client gets the same
JSON with only its strings restored: every float, `NaN` and `Infinity` (a Python server's `-inf` logprob) and
`1e999` kept as a `Number` and written back by `dumps` exactly as sent; integers are Python ints, exact, but
`-0` comes back as `0`; a repeated key keeps its last value, as every client's parser does. An answer
nested deeper than `MAX_ANSWER_DEPTH` is `UnreadableError`: walking it could exceed Python's stack, so the
caller restores it as text, each value escaped with `json_string_body` if the text is `json_like` (a
placeholder can only sit inside a JSON string), whatever its textual content type.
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
    """`json.loads`, its `ValueError`s as `UnreadableError`. A `RecursionError` (nesting past the parser's
    stack: 1000 levels on Python 3.11, far more after) goes through, for the caller to decide."""
    try:
        loaded: JSON = json.loads(raw, **hooks)  # pyright: ignore[reportArgumentType]
    except ValueError as exc:  # JSONDecodeError, UnicodeDecodeError, ours
        raise UnreadableError from exc
    return loaded


def loads_strict(raw: str | bytes, *, unique_keys: bool = False) -> JSON:
    """`raw` as strict JSON, or `UnreadableError`; `RecursionError` past the parser's stack, as `json.loads`.
    `unique_keys`: a repeated key is refused too (tool-call arguments, where `json.loads` would keep the last
    value and the others would go upstream unscanned)."""
    return _load(
        raw, parse_constant=_refused, parse_float=_finite, object_pairs_hook=_unique if unique_keys else None
    )


def _nested_within(value: JSON, limit: int) -> bool:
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


def loads_answer(raw: str | bytes) -> JSON:
    """An upstream answer (a whole body or one stream event) as the upstream wrote it (module docstring), or
    `UnreadableError`."""
    try:
        loaded = _load(raw, parse_float=Number, parse_constant=Number)
    except RecursionError as exc:
        raise UnreadableError from exc
    if not _nested_within(loaded, MAX_ANSWER_DEPTH):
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
    """`text` reads as JSON (an object, an array or a string), even if it can't be parsed: restored as text,
    its values are then escaped with `json_string_body`. Anything else is restored as is."""
    return text.lstrip("\ufeff \t\r\n").startswith(("{", "[", '"'))  # JSON whitespace, and a byte order mark


def json_string_body(value: str) -> str:
    """`value` as it is written inside a JSON string, quotes left out: for restoring JSON as text."""
    return _string(value)[1:-1]
