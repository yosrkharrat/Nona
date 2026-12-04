"""One request's chat completion stream, restored event by event (spec §5.3).

Every string reaches the client restored as the non-streaming path would restore the assembled answer.
Delta text fields (`content`, `refusal`, `reasoning`…) go through a `StreamRestorer` per choice and field,
which holds back only a tail that later text could still change. Tool-call arguments are held whole, sent as
`""` meanwhile, and restored by the walker's own code when the choice finishes, so they come out
byte-identical to `restore_response`. Everything else in a choice (`logprobs` tokens…), error events and
data that isn't JSON are restored statelessly; ids, `model`, `usage` and every key outside `choices` pass
through.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from nona.core.pseudonymize import Mapping, StreamRestorer, restore_counted
from nona.core.types import EntityType
from nona.core.walker import JSON, restore_function_call, restore_strings, restore_tool_call
from nona.proxy.sse import Event, encode

_CALL_FIELDS = {"function": "arguments", "custom": "input"}
_HELD = ("tool_calls", "function_call")  # delta keys whose arguments are held, never streamed as text
_PASSED = ("index", "finish_reason", "delta")  # choice keys not restored as strings


@dataclass(frozen=True, slots=True)
class Rewritten:
    """What to send for one upstream event. `data` (never empty) is left out of the `repr`: it holds personal
    data."""

    data: bytes = field(repr=False)
    text_in: bool  # the upstream event had a non-empty delta text field
    text_out: bool  # what goes out has one


class _Call:
    """One streamed tool call: its latest `type`, and the argument fragments seen per holder (`function`,
    `custom`), an empty list when the holder came without any."""

    __slots__ = ("kind", "parts")

    def __init__(self) -> None:
        self.kind: str | None = None
        self.parts: dict[str, list[str]] = {}


def _key(item: dict[str, JSON], position: int) -> int:
    """A choice's or a call's key: its `index`, or its position when the index isn't an int."""
    index = item.get("index")
    return index if isinstance(index, int) and not isinstance(index, bool) else position


def _has_text(delta: dict[str, JSON]) -> bool:
    return any(name != "role" and name not in _HELD and isinstance(v, str) and v for name, v in delta.items())


def _dumps(value: JSON) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class ChunkRewriter:
    """Restores one stream: feed it each upstream event in order with `event`, then call `end` once the
    upstream is done. Its `repr` shows nothing: it holds the model's text and the mapping."""

    __slots__ = ("_calls", "_functions", "_last", "_mapping", "_restorers", "_unknown")

    def __init__(self, mapping: Mapping) -> None:
        self._mapping = mapping
        self._restorers: dict[tuple[int, str], StreamRestorer] = {}  # (choice, delta field)
        self._calls: dict[tuple[int, int], _Call] = {}  # (choice, call)
        self._functions: dict[int, list[str]] = {}  # legacy `function_call.arguments` fragments, per choice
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
            flushed, text_out = self._end()
            return Rewritten(flushed + encode(event), text_in=False, text_out=text_out)
        try:
            body: JSON = json.loads(data)
        except ValueError:
            return Rewritten(encode(event.with_data(self._restore(data))), text_in=False, text_out=False)
        if isinstance(body, dict) and isinstance(body.get("choices"), list):
            out, text_in, text_out = self._chunk(body)
        else:  # an error event, or JSON of another shape: restored as the non-streaming path restores errors
            out, text_in, text_out = restore_strings(body, self._restore), False, False
        return Rewritten(encode(event.with_data(_dumps(out))), text_in=text_in, text_out=text_out)

    def end(self) -> bytes:
        """What is still held, as one event shaped like the last chunk (`b""` when nothing is). The rewriter
        then starts a new stream."""
        return self._end()[0]

    def _restore(self, text: str) -> str:
        restored = restore_counted(text, self._mapping)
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
                new, has_in, has_out = self._choice(_key(choice, position), choice)
                choices.append(new)
                text_in, text_out = text_in or has_in, text_out or has_out
            out[key] = choices
        return out, text_in, text_out

    def _choice(self, k: int, choice: dict[str, JSON]) -> tuple[dict[str, JSON], bool, bool]:
        out: dict[str, JSON] = {}
        text_in = False
        for key, value in choice.items():
            if key == "delta" and isinstance(value, dict):
                text_in = _has_text(value)
                out[key] = self._delta(k, value)
            elif key in _PASSED:
                out[key] = value
            else:
                out[key] = restore_strings(value, self._restore)
        if choice.get("finish_reason") is not None:
            self._finish(k, out)
        delta = out.get("delta")
        return out, text_in, isinstance(delta, dict) and _has_text(delta)

    def _delta(self, k: int, delta: dict[str, JSON]) -> dict[str, JSON]:
        out: dict[str, JSON] = {}
        for name, value in delta.items():
            if name == "tool_calls" and isinstance(value, list):
                out[name] = [self._hold_call(k, position, call) for position, call in enumerate(value)]
            elif name == "function_call" and isinstance(value, dict):
                out[name] = self._hold_function(k, value)
            elif name in _HELD:  # an unknown shape: left alone, as `restore_response` does
                out[name] = value
            elif isinstance(value, str):
                out[name] = self._restorers.setdefault((k, name), StreamRestorer(self._mapping)).feed(value)
            else:
                out[name] = restore_strings(value, self._restore)
        return out

    def _hold_call(self, k: int, position: int, call: JSON) -> JSON:
        """`call` with its argument fragment held and replaced by `""`; `id`, `type` and `name` pass."""
        if not isinstance(call, dict):
            return call
        held = self._calls.setdefault((k, _key(call, position)), _Call())
        kind = call.get("type")
        if isinstance(kind, str):
            held.kind = kind  # the SDK keeps the latest `type`
        out = dict(call)
        for holder, name in _CALL_FIELDS.items():
            inner = call.get(holder)
            if not isinstance(inner, dict):
                continue
            parts = held.parts.setdefault(holder, [])
            fragment = inner.get(name)
            if isinstance(fragment, str):
                parts.append(fragment)
                out[holder] = {**inner, name: ""}
        return out

    def _hold_function(self, k: int, call: dict[str, JSON]) -> JSON:
        fragment = call.get("arguments")
        if not isinstance(fragment, str):
            return call
        self._functions.setdefault(k, []).append(fragment)
        return {**call, "arguments": ""}

    def _finish(self, k: int, choice: dict[str, JSON]) -> None:
        """Choice `k` is complete: what it holds goes into this event's delta. Whatever can't be placed there
        (a delta or a call list of an unknown shape) stays held for `end`."""
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            return
        for name, tail in self._flush_text(k).items():
            current = delta.get(name)
            if isinstance(current, str):
                delta[name] = current + tail
            elif tail:
                delta[name] = tail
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

    def _flush_text(self, k: int) -> dict[str, str]:
        """Choice `k`'s held text per field, its restorers retired."""
        out: dict[str, str] = {}
        for key in [key for key in self._restorers if key[0] == k]:
            restorer = self._restorers.pop(key)
            out[key[1]] = restorer.flush()
            self._unknown.update(restorer.unknown)
        return out

    def _flush_calls(self, k: int) -> list[dict[str, JSON]]:
        """One fragment per held call of choice `k`, its arguments whole and restored by the walker."""
        fragments: list[dict[str, JSON]] = []
        for key in [key for key in self._calls if key[0] == k]:
            held = self._calls.pop(key)
            call: dict[str, JSON] = {} if held.kind is None else {"type": held.kind}
            inners: dict[str, dict[str, JSON]] = {}
            for holder, parts in held.parts.items():
                inners[holder] = {_CALL_FIELDS[holder]: "".join(parts)}
                call[holder] = inners[holder]
            restore_tool_call(call, self._restore)  # in place, so `inners` hold the restored arguments
            fragment: dict[str, JSON] = {"index": key[1]}
            fragment |= {holder: inners[holder] for holder, parts in held.parts.items() if parts}
            if len(fragment) > 1:
                fragments.append(fragment)
        return fragments

    def _flush_function(self, k: int) -> JSON:
        message: dict[str, JSON] = {"function_call": {"arguments": "".join(self._functions.pop(k))}}
        restore_function_call(message, self._restore)
        call = message["function_call"]
        return call.get("arguments") if isinstance(call, dict) else None

    def _end(self) -> tuple[bytes, bool]:
        """`end`'s bytes, and whether they carry text. Clears the state."""
        choices: list[JSON] = []
        text_out = False
        held = [*(k for k, _ in self._restorers), *(k for k, _ in self._calls), *self._functions]
        for k in dict.fromkeys(held):  # each choice once, in order
            delta: dict[str, JSON] = {name: tail for name, tail in self._flush_text(k).items() if tail}
            fragments = self._flush_calls(k)
            if fragments:
                delta["tool_calls"] = list(fragments)
            if k in self._functions:
                delta["function_call"] = {"arguments": self._flush_function(k)}
            if delta:
                choices.append({"index": k, "delta": delta, "finish_reason": None})
                text_out = text_out or _has_text(delta)
        last, self._last = self._last, None
        if not choices:
            return b"", False
        flush = {**(last or {}), "choices": choices}
        return encode(Event(()).with_data(_dumps(flush))), text_out


def _merge(entries: list[JSON], fragments: list[dict[str, JSON]]) -> list[JSON]:
    """This event's tool-call entries, each held call's restored arguments set in its own entry (found by
    `index`, or position), or appended as a fragment when the event has no entry for that call."""
    out = list(entries)
    for fragment in fragments:
        found = next(
            ((i, e) for i, e in enumerate(out) if isinstance(e, dict) and _key(e, i) == fragment["index"]),
            None,
        )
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
