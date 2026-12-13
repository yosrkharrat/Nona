"""One request's chat completion stream, restored event by event (spec §5.3).

Every string reaches the client restored as the non-streaming path would restore the assembled answer.
Delta strings the SDK joins across chunks (`content`, `refusal`, `reasoning`, `audio.transcript`,
`reasoning_details[i].text`…: reached through objects and list entries with an int `index`, `type` and
`index` aside) go through a `StreamRestorer` per choice and path, which holds back only a tail that later
text could still change. Tool-call arguments are held whole, sent as `""` meanwhile, and restored by the
walker's own code on the call as the SDK assembles it, when the choice finishes, so they come out
byte-identical to `restore_response`. Everything else in a choice (`logprobs` tokens, other list items…),
error events and data that isn't JSON are restored statelessly; ids, `model`, `usage` and every key outside
`choices` pass through.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeAlias

from nona.core.jsonio import UnreadableError, dumps, json_like, json_string_body, loads_answer
from nona.core.pseudonymize import Mapping, StreamRestorer, restore_counted
from nona.core.types import EntityType
from nona.core.walker import (
    JSON,
    restore_function_call,
    restore_response,
    restore_strings,
    restore_tool_call,
)
from nona.proxy.sse import Event, encode

_CALL_FIELDS = {"function": "arguments", "custom": "input"}
_HELD = ("tool_calls", "function_call")  # delta keys whose arguments are held, never streamed as text
_PASSED = ("index", "finish_reason", "delta")  # choice keys not restored as strings
_REPLACED = ("index", "type")  # keys whose value the SDK replaces at any depth rather than joining

# A choice's or a call's key: its `index` when that is an int, else ("position", n), so an item without an
# int index never shares state with a real one.
Key: TypeAlias = int | tuple[str, int]
# From the delta down to a string: object keys, and an int for the entry of an indexed list with that `index`.
Path: TypeAlias = tuple[str | int, ...]


@dataclass(frozen=True, slots=True)
class Rewritten:
    """What to send for one upstream event, or what `end` flushes. `data` (empty only from `end`) is left out
    of the `repr`: it holds personal data."""

    data: bytes = field(repr=False)
    text_in: bool  # the upstream event had a non-empty delta string
    text_out: bool  # what goes out has one


class _Call:
    """One streamed tool call, as far as `_map_tool_call` looks at it once the SDK has assembled it. Optional
    values are a 1-tuple when present, as `null` is a value here."""

    __slots__ = ("holders", "index", "kind", "parts")

    def __init__(self) -> None:
        self.index: tuple[JSON, ...] = ()  # the call's `index` as sent
        self.kind: tuple[JSON, ...] = ()  # the latest `type`, whatever its JSON type (the SDK keeps it)
        # Per holder key (`function`, `custom`) the value the SDK keeps: `None` until a non-null value comes,
        # then `{}` for an object (its argument fragments are in `parts`) or the first other value.
        self.holders: dict[str, JSON] = {}
        self.parts: dict[str, list[str]] = {}


def _key(item: dict[str, JSON], position: int) -> Key:
    index = item.get("index")
    return index if isinstance(index, int) and not isinstance(index, bool) else ("position", position)


def _entry_index(entry: JSON) -> int | None:
    """The `index` of an entry the SDK merges with the entries of the same index, or `None`."""
    if not isinstance(entry, dict):
        return None
    index = entry.get("index")
    return index if isinstance(index, int) and not isinstance(index, bool) else None


def _has_text(value: JSON, *, top: bool = True) -> bool:
    """A non-empty string the delta streams (through objects and indexed list entries), `role`, held calls,
    `type` and `index` left out."""
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, list):
        return any(_entry_index(entry) is not None and _has_text(entry, top=False) for entry in value)
    if not isinstance(value, dict):
        return False
    skipped = (*_REPLACED, *_HELD, "role") if top else _REPLACED
    return any(_has_text(item, top=False) for name, item in value.items() if name not in skipped)


def _child(node: JSON, step: str | int) -> JSON:
    """`node[step]` for an object key; for a list, its last entry with `index == step` (one chunk can carry
    several fragments of an entry, which the SDK joins in order, so a held tail goes after the last); `None`
    when absent."""
    if isinstance(step, str):
        return node.get(step) if isinstance(node, dict) else None
    entries = node if isinstance(node, list) else []
    return next((entry for entry in reversed(entries) if _entry_index(entry) == step), None)


def _placeable(delta: dict[str, JSON], path: Path) -> bool:
    """Whether text can be appended at `path`: only objects and lists (or nothing) on the way, as the path
    says, and a string or nothing there."""
    node: JSON = delta
    for step, following in itertools.pairwise(path):
        child = _child(node, step)
        if child is None:
            return True
        if not isinstance(child, dict if isinstance(step, int) or isinstance(following, str) else list):
            return False
        node = child
    current = _child(node, path[-1])
    return current is None or isinstance(current, str)


def _place(delta: dict[str, JSON], path: Path, tail: str) -> None:
    """`tail` appended at `path` (`_placeable`), what's missing on the way created: an object, a list, or an
    entry `{"index": i}` (the SDK joins it to its entry). Nothing when `tail` is empty."""
    if not tail:
        return
    node: dict[str, JSON] | list[JSON] = delta
    for step, following in itertools.pairwise(path):
        child = _child(node, step)
        if isinstance(child, dict | list):
            node = child
            continue
        if isinstance(step, int) and isinstance(node, list):
            entry: dict[str, JSON] = {"index": step}
            node.append(entry)
            node = entry
        elif isinstance(step, str) and isinstance(node, dict):
            made: dict[str, JSON] | list[JSON] = {} if isinstance(following, str) else []
            node[step] = made
            node = made
    last = path[-1]
    if isinstance(node, dict) and isinstance(last, str):
        current = node.get(last)
        node[last] = current + tail if isinstance(current, str) else tail


def _restore_message(message: JSON, restore: Callable[[str], str]) -> JSON:
    """A choice's `message` restored as `restore_response` restores it: call arguments as JSON, the rest as
    text. One that isn't an object is restored as text."""
    if not isinstance(message, dict):
        return restore_strings(message, restore)
    choices = restore_response({"choices": [{"message": message}]}, restore)["choices"]
    choice = choices[0] if isinstance(choices, list) else None
    return choice.get("message") if isinstance(choice, dict) else message


def _encoded(event: Event, value: JSON) -> bytes:
    """`event` with `value` as its data, written as `nona.core.jsonio` writes answers: numbers as the upstream
    wrote them, a string with a lone surrogate (an emoji cut between two chunks) escaped."""
    return encode(event.with_data(dumps(value, separators=(",", ":"))))


class ChunkRewriter:
    """Restores one stream: feed it each upstream event in order with `event`, then call `end` once the
    upstream is done. Its `repr` shows nothing: it holds the model's text and the mapping."""

    __slots__ = ("_calls", "_functions", "_indexes", "_last", "_mapping", "_restorers", "_unknown")

    def __init__(self, mapping: Mapping) -> None:
        self._mapping = mapping
        self._restorers: dict[tuple[Key, Path], StreamRestorer] = {}  # (choice, path in its delta)
        self._calls: dict[tuple[Key, Key], _Call] = {}  # (choice, call)
        self._functions: dict[Key, list[str]] = {}  # legacy `function_call.arguments` fragments, per choice
        self._indexes: dict[Key, JSON] = {}  # each choice's `index` as sent, for `end`
        self._last: dict[str, JSON] | None = None  # the last chunk's top-level keys, `usage` left out
        self._unknown: Counter[EntityType] = Counter()  # from retired restorers and stateless restores

    def __repr__(self) -> str:
        return "<ChunkRewriter>"

    @property
    def unknown(self) -> dict[EntityType, int]:
        """Placeholders of an issued type whose number wasn't issued, per type, over the whole stream."""
        total = self._unknown.copy()
        for restorer in self._restorers.values():
            total.update(restorer.unknown)
        return {etype: n for etype, n in total.items() if n}

    def event(self, event: Event) -> Rewritten:
        data = event.data
        if data is None:
            return Rewritten(encode(event), text_in=False, text_out=False)
        if data == "[DONE]":
            flushed = self.end()
            return Rewritten(flushed.data + encode(event), text_in=False, text_out=flushed.text_out)
        try:  # as the upstream wrote it: NaN, Infinity (a Python server's `-inf` logprob), 1e999 kept
            body = loads_answer(data)
        except UnreadableError:  # not JSON, or nested too deep to walk: restored as text, statelessly,
            # after what is held, which goes out first (`end`) so the text keeps its order
            flushed = self.end()
            escape = json_string_body if json_like(data) else None
            out = encode(event.with_data(self._restore(data, escape)))
            return Rewritten(flushed.data + out, text_in=False, text_out=flushed.text_out)
        if isinstance(body, dict) and isinstance(body.get("choices"), list):
            # A RecursionError in this walk is not caught: the restorers' state can't be trusted after it.
            out, text_in, text_out = self._chunk(body)
        else:  # an error event, or JSON of another shape: restored as the non-streaming path restores errors
            out, text_in, text_out = restore_strings(body, self._restore), False, False
        return Rewritten(_encoded(event, out), text_in=text_in, text_out=text_out)

    def end(self) -> Rewritten:
        """What is still held, as one event shaped like the last chunk (`data` is `b""` when nothing is). The
        rewriter then starts a new stream."""
        choices: list[JSON] = []
        text_out = False
        held = [*(k for k, _ in self._restorers), *(k for k, _ in self._calls), *self._functions]
        for k in dict.fromkeys(held):  # each choice once, in order
            delta: dict[str, JSON] = {}
            for key in [key for key in self._restorers if key[0] == k]:
                # Always, unless one path is a prefix of another (`content` streamed as a string, then as
                # indexed parts). The text of the one left out is dropped below: the SDK can't assemble that
                # shape either, and the path it discards is that one, so nothing goes where it wouldn't.
                if _placeable(delta, key[1]):
                    _place(delta, key[1], self._retire(key))
            fragments = [fragment for _, fragment in self._flush_calls(k)]
            if fragments:
                delta["tool_calls"] = list(fragments)
            if k in self._functions:
                delta["function_call"] = {"arguments": self._flush_function(k)}
            if delta:
                index: dict[str, JSON] = {"index": self._indexes[k]} if k in self._indexes else {}
                choices.append(index | {"delta": delta, "finish_reason": None})
                text_out = text_out or _has_text(delta)
        last, self._last = self._last, None
        for key in list(
            self._restorers
        ):  # what couldn't be placed: dropped, its unknown placeholders counted
            self._retire(key)
        self._indexes.clear()
        if not choices:
            return Rewritten(b"", text_in=False, text_out=False)
        flush = {**(last or {}), "choices": choices}
        return Rewritten(_encoded(Event(()), flush), text_in=False, text_out=text_out)

    def _restore(self, text: str, escape: Callable[[str], str] | None = None) -> str:
        restored = restore_counted(text, self._mapping, escape=escape)
        self._unknown.update(restored.unknown)
        return restored.text

    def _chunk(self, body: dict[str, JSON]) -> tuple[dict[str, JSON], bool, bool]:
        self._last = {key: value for key, value in body.items() if key != "usage"}
        out: dict[str, JSON] = {}
        text_in = text_out = False
        for key, value in body.items():
            if key != "choices" or not isinstance(value, list):
                out[key] = value
                continue
            choices: list[JSON] = []
            for position, choice in enumerate(value):
                if not isinstance(choice, dict):  # left alone, as `restore_response` does
                    choices.append(choice)
                    continue
                k = _key(choice, position)
                if "index" in choice:
                    self._indexes[k] = choice["index"]
                new, has_in, has_out = self._choice(k, choice)
                choices.append(new)
                text_in, text_out = text_in or has_in, text_out or has_out
            out[key] = choices
        return out, text_in, text_out

    def _choice(self, k: Key, choice: dict[str, JSON]) -> tuple[dict[str, JSON], bool, bool]:
        out: dict[str, JSON] = {}
        text_in = False
        for key, value in choice.items():
            if key == "delta" and isinstance(value, dict):
                text_in = _has_text(value)
                out[key] = self._delta(k, value)
            elif key in _PASSED:
                out[key] = value
            elif key == "message":  # a whole message, as some upstreams end with: arguments as JSON
                out[key] = _restore_message(value, self._restore)
            else:
                out[key] = restore_strings(value, self._restore)
        if choice.get("finish_reason") is not None:
            self._finish(k, out)
        delta = out.get("delta")
        return out, text_in, isinstance(delta, dict) and _has_text(delta)

    def _delta(self, k: Key, delta: dict[str, JSON]) -> dict[str, JSON]:
        out: dict[str, JSON] = {}
        for name, value in delta.items():
            if name == "tool_calls" and isinstance(value, list):
                out[name] = [self._hold_call(k, position, call) for position, call in enumerate(value)]
            elif name == "function_call" and isinstance(value, dict):
                out[name] = self._hold_function(k, value)
            elif name in _HELD:  # an unknown shape: left alone, as `restore_response` does
                out[name] = value
            elif name in _REPLACED:
                out[name] = restore_strings(value, self._restore)
            else:
                out[name] = self._text(k, (name,), value)
        return out

    def _text(self, k: Key, path: Path, value: JSON) -> JSON:
        """What the SDK joins across chunks streams: a string through choice `k`'s restorer for `path`, found
        by walking objects (`type` and `index` aside: the SDK replaces those) and list entries with an int
        `index` (the SDK merges entries of the same index). Anything else is restored statelessly."""
        if isinstance(value, str):
            return self._restorers.setdefault((k, path), StreamRestorer(self._mapping)).feed(value)
        if isinstance(value, dict):
            return {
                name: restore_strings(item, self._restore)
                if name in _REPLACED
                else self._text(k, (*path, name), item)
                for name, item in value.items()
            }
        if isinstance(value, list):
            out: list[JSON] = []
            for entry in value:
                index = _entry_index(entry)
                out.append(
                    restore_strings(entry, self._restore)
                    if index is None
                    else self._text(k, (*path, index), entry)
                )
            return out
        return restore_strings(value, self._restore)

    def _hold_call(self, k: Key, position: int, call: JSON) -> JSON:
        """`call` with its argument fragments held and replaced by `""`; `id`, `type` and `name` pass. Records
        what the SDK keeps of its `index`, `type` and holders."""
        if not isinstance(call, dict):
            return call
        held = self._calls.setdefault((k, _key(call, position)), _Call())
        if "index" in call:
            held.index = (call["index"],)
        if "type" in call:
            held.kind = (call["type"],)
        out = dict(call)
        for holder, name in _CALL_FIELDS.items():
            if holder not in call:
                continue
            value = call[holder]
            if held.holders.get(holder) is None:  # nothing kept yet, or only nulls: the SDK takes this value
                held.holders[holder] = {} if isinstance(value, dict) else value
            if isinstance(value, dict):
                fragment = value.get(name)
                if isinstance(fragment, str):
                    held.parts.setdefault(holder, []).append(fragment)
                    out[holder] = {**value, name: ""}
        return out

    def _hold_function(self, k: Key, call: dict[str, JSON]) -> JSON:
        fragment = call.get("arguments")
        if not isinstance(fragment, str):
            return call
        self._functions.setdefault(k, []).append(fragment)
        return {**call, "arguments": ""}

    def _finish(self, k: Key, choice: dict[str, JSON]) -> None:
        """Choice `k` is complete: what it holds goes into this event's delta. Whatever can't be placed there
        (a delta, a value on a path or a call list of an unknown shape) stays held for `end`."""
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            return
        for key in [key for key in self._restorers if key[0] == k]:
            if _placeable(delta, key[1]):
                _place(delta, key[1], self._retire(key))
        entries = delta.get("tool_calls")
        if entries is None or isinstance(entries, list):
            fragments = self._flush_calls(k)
            if fragments:
                delta["tool_calls"] = _merge(entries or [], fragments)
        current = delta.get("function_call")
        if (current is None or isinstance(current, dict)) and k in self._functions:
            delta["function_call"] = {**(current or {}), "arguments": self._flush_function(k)}
        if delta:
            choice["delta"] = delta

    def _retire(self, key: tuple[Key, Path]) -> str:
        """The restorer's held text; the restorer is dropped, its unknown placeholders kept in the total."""
        restorer = self._restorers.pop(key)
        tail = restorer.flush()
        self._unknown.update(restorer.unknown)
        return tail

    def _flush_calls(self, k: Key) -> list[tuple[Key, dict[str, JSON]]]:
        """One fragment per held call of choice `k` (with its key), its arguments whole and restored by the
        walker on the call as the SDK assembles it."""
        fragments: list[tuple[Key, dict[str, JSON]]] = []
        for key in [key for key in self._calls if key[0] == k]:
            held = self._calls.pop(key)
            call: dict[str, JSON] = {"type": held.kind[0]} if held.kind else {}
            inners: dict[str, JSON] = {}
            for holder, value in held.holders.items():
                if isinstance(value, dict) and holder in held.parts:
                    inner: dict[str, JSON] = {_CALL_FIELDS[holder]: "".join(held.parts[holder])}
                    inners[holder] = inner
                    value = inner
                call[holder] = value
            restore_tool_call(call, self._restore)  # in place, so `inners` hold the restored arguments
            if inners:
                fragments.append((key[1], ({"index": held.index[0]} if held.index else {}) | inners))
        return fragments

    def _flush_function(self, k: Key) -> JSON:
        message: dict[str, JSON] = {"function_call": {"arguments": "".join(self._functions.pop(k))}}
        restore_function_call(message, self._restore)
        call = message["function_call"]
        return call.get("arguments") if isinstance(call, dict) else None


def _merge(entries: list[JSON], fragments: list[tuple[Key, dict[str, JSON]]]) -> list[JSON]:
    """This event's tool-call entries, each held call's restored arguments set in its own entry (found by
    key), or appended as a fragment when the event has no entry for that call."""
    out = list(entries)
    for key, fragment in fragments:
        found = next(((i, e) for i, e in enumerate(out) if isinstance(e, dict) and _key(e, i) == key), None)
        if found is None:
            out.append(fragment)
            continue
        at, entry = found
        merged = dict(entry)
        for holder, inner in fragment.items():
            current = merged.get(holder)
            if isinstance(inner, dict):
                merged[holder] = {**(current if isinstance(current, dict) else {}), **inner}
        out[at] = merged
    return out
