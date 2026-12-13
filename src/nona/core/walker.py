"""The payload walker: finds the user-controlled strings of an OpenAI Chat Completions body (02 §1).

It works on the raw JSON body, not on typed models, so every field it doesn't touch (new OpenAI fields, vendor
extensions) reaches the upstream exactly as the client sent it.

The order of `request_texts` is the conversation order given to `Nona.anonymize_messages`, so it decides the
placeholder numbers. For each message: `name`, then `content` (a string, or each `text` and `refusal` part),
then `refusal`, then each `tool_calls[].function.arguments`, then `function_call.arguments`; after every
message, `prediction.content`, `user`, `safety_identifier`, `prompt_cache_key`, the values of `metadata` and
of `web_search_options.user_location.approximate`. Custom tool calls give `custom.input`; on `role: function`
messages `name` is the function's and is skipped. A field it reads with an unknown shape raises
`MalformedPayloadError` rather than being skipped. Arguments are parsed as JSON; their keys, string values and
numbers of 6+ digits are texts, and a masked number becomes a quoted placeholder, so the JSON stays valid.
Arguments that don't parse (or repeat a key, or hold NaN or Infinity) are one text, escapes decoded, so broken
JSON from a model is still scanned. `tools`, `model` and every other field are left alone.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Literal

from nona.core.jsonio import JSON as JSON  # re-exported: callers import the alias from here
from nona.core.jsonio import UnreadableError, loads_strict

OnImage = Literal["reject", "passthrough"]


class UnsupportedContentError(ValueError):
    """A content part that isn't text: an image under `on_image: reject`, or audio or a file (always). The
    message names the part's type only, never its data or URL."""

    def __init__(self, part_type: str) -> None:
        super().__init__(f"content parts of type {part_type!r} are not accepted")
        self.part_type = part_type


class MalformedPayloadError(ValueError):
    """A request field the walker reads has a shape it doesn't know. Skipping it could send its text upstream
    unscanned, so the walker refuses instead (ADR-0003). The message names the field, never its value."""

    def __init__(self, field: str) -> None:
        super().__init__(f"unexpected shape for {field}")
        self.field = field


Fn = Callable[[str], str]

# A JSON number with this many digits or more may be a phone, CIN or card number written without quotes.
_LONG_NUMBER_DIGITS = 6
_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
_SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class _UnparsableError(ValueError):
    pass


class _CollisionError(ValueError):
    pass


def _parse(raw: str) -> JSON:
    """`raw` as JSON we can rewrite faithfully (strict, no repeated key: `json.loads` would keep the last
    value and the others would go upstream unscanned), or `_UnparsableError`; `RecursionError` past the
    parser's stack."""
    try:
        return loads_strict(raw, unique_keys=True)
    except UnreadableError as exc:
        raise _UnparsableError from exc


def _map_json(value: JSON, fn: Fn) -> JSON:
    """`value` with `fn` applied to its keys, string values, and numbers of 6+ digits (as text), depth
    first, in key order. A number `fn` changes becomes a string (the placeholder); one it leaves alone keeps
    its type."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        if len(str(abs(int(value)))) < _LONG_NUMBER_DIGITS:
            return value
        text = json.dumps(value)
        new = fn(text)
        return value if new == text else new
    if isinstance(value, list):
        return [_map_json(item, fn) for item in value]
    out: dict[str, JSON] = {}
    for key, item in value.items():
        new_key = fn(key)
        if new_key in out:
            raise _CollisionError
        out[new_key] = _map_json(item, fn)
    return out


def _unescape(raw: str) -> str:
    """JSON string escapes decoded, best effort, for arguments that don't parse: `س` and ` ` would
    hide a name or a phone from the detectors while the model still reads them."""

    def one(match: re.Match[str]) -> str:
        escape = match.group(1)
        return chr(int(escape[1:], 16)) if escape[0] == "u" else _SIMPLE_ESCAPES[escape]

    decoded = _ESCAPE.sub(one, raw)
    return decoded.encode("utf-16", "surrogatepass").decode("utf-16", "replace")  # joins surrogate pairs


def _map_arguments(raw: str, fn: Fn, *, scan: bool) -> str:
    """Tool-call arguments with `fn` applied. Parsed JSON is rewritten in place and re-serialized only if
    something changed. Arguments that don't parse are one text: decoded first when scanning a request
    (`scan`), so escapes can't hide a value; left as written when restoring, so the client gets its escapes
    back. Arguments nested past Python's stack (to parse or to walk) are refused by `_map_request` when
    scanning, and left as the model wrote them when restoring, never half restored; unknown placeholders
    met before the walk stopped stay counted."""
    try:
        return _map_parsed_arguments(raw, fn, scan=scan)
    except RecursionError:
        if scan:
            raise
        return raw


def _map_parsed_arguments(raw: str, fn: Fn, *, scan: bool) -> str:
    try:
        parsed = _parse(raw)
    except _UnparsableError:
        text = _unescape(raw) if scan else raw
        new = fn(text)
        return raw if new == text else new
    changed = False

    def apply(text: str) -> str:
        nonlocal changed
        new = fn(text)
        changed = changed or new != text
        return new

    try:
        mapped = _map_json(parsed, apply)
    except _CollisionError:
        if scan:
            raise MalformedPayloadError("tool arguments (two keys collide once masked)") from None
        return raw  # restoring would merge two keys: leave the reply as the model wrote it
    return json.dumps(mapped, ensure_ascii=False) if changed else raw


def _map_call(
    holder: dict[str, JSON], key: str, field: str, fn: Fn, *, strict: bool, required: bool = False
) -> None:
    """Apply `fn` to `holder[key][field]` in place (`function.arguments` as JSON arguments, `custom.input` as
    free text). `strict` (requests): a missing or unknown shape raises `MalformedPayloadError`; otherwise it
    is left alone (responses, where nothing can leak). An absent `key` is fine unless `required`."""
    inner = holder.get(key)
    if inner is None and not required:
        return
    if not isinstance(inner, dict):
        if strict:
            raise MalformedPayloadError(key)
        return
    value = inner.get(field)
    if isinstance(value, str):
        inner[field] = _map_arguments(value, fn, scan=strict) if field == "arguments" else fn(value)
    elif value is not None and strict:
        raise MalformedPayloadError(f"{key}.{field}")


_CALL_FIELDS = {"function": "arguments", "custom": "input"}


def _map_tool_call(call: dict[str, JSON], fn: Fn, *, strict: bool) -> None:
    """Dispatch on `type`; an untyped call must hold exactly one kind. Anything else is malformed in a
    request, so a second payload can't ride next to the one that is read."""
    kind = call.get("type")
    present = [k for k in _CALL_FIELDS if k in call]
    if kind is None and len(present) == 1:
        kind = present[0]
    if isinstance(kind, str) and kind in _CALL_FIELDS and all(k == kind or call[k] is None for k in present):
        _map_call(call, kind, _CALL_FIELDS[kind], fn, strict=strict, required=True)
    elif strict:
        raise MalformedPayloadError("tool_call")


def _map_string_field(holder: dict[str, JSON], key: str, fn: Fn, field: str) -> None:
    value = holder.get(key)
    if isinstance(value, str):
        holder[key] = fn(value)
    elif value is not None:
        raise MalformedPayloadError(field)


def _map_string_values(holder: dict[str, JSON], key: str, fn: Fn, field: str) -> None:
    """Every value of the string-to-string object `holder[key]` (`metadata`, a location) is a text."""
    value = holder.get(key)
    if value is None:
        return
    if not isinstance(value, dict):
        raise MalformedPayloadError(field)
    for name in list(value):
        _map_string_field(value, name, fn, field)


def _map_parts(holder: dict[str, JSON], fn: Fn, on_image: OnImage, field: str, *, images: bool) -> None:
    """`holder["content"]`: a string, or a list of parts whose `text` and `refusal` parts are texts. Images
    follow `on_image` (only where `images`); audio and file parts are always refused, as their data can't be
    scanned; any other part type is malformed. An absent `content` stays absent."""
    content = holder.get("content")
    if content is None:
        return
    if isinstance(content, str):
        holder["content"] = fn(content)
        return
    if not isinstance(content, list):
        raise MalformedPayloadError(field)
    for part in content:
        if not isinstance(part, dict):
            raise MalformedPayloadError(f"{field} part")
        raw_type = part.get("type")
        part_type = raw_type if isinstance(raw_type, str) else None
        if part_type == "text" or (part_type == "refusal" and images):
            text = part.get(part_type)
            if not isinstance(text, str):
                raise MalformedPayloadError(f"{field} {part_type} part")
            part[part_type] = fn(text)
        elif part_type == "image_url" and images:
            if on_image == "reject":
                raise UnsupportedContentError(part_type)
        elif part_type in ("image_url", "input_audio", "file"):
            raise UnsupportedContentError(part_type)
        else:
            raise MalformedPayloadError(f"{field} part type")


def _map_body(body: dict[str, JSON], fn: Fn, on_image: OnImage) -> dict[str, JSON]:
    out = copy.deepcopy(body)
    messages = out.get("messages")
    if not isinstance(messages, list):
        raise MalformedPayloadError("messages")
    for message in messages:
        if not isinstance(message, dict):
            raise MalformedPayloadError("message")
        if (
            message.get("role") != "function"
        ):  # there, `name` is the function's, matching `function_call.name`
            _map_string_field(message, "name", fn, "name")
        _map_parts(message, fn, on_image, "content", images=True)
        _map_string_field(message, "refusal", fn, "refusal")
        calls = message.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise MalformedPayloadError("tool_calls")
            for call in calls:
                if not isinstance(call, dict):
                    raise MalformedPayloadError("tool_call")
                _map_tool_call(call, fn, strict=True)
        _map_call(message, "function_call", "arguments", fn, strict=True)
    prediction = out.get("prediction")
    if prediction is not None:
        if not isinstance(prediction, dict):
            raise MalformedPayloadError("prediction")
        # Predicted outputs carry user text (the document being edited); only text parts are allowed there.
        _map_parts(prediction, fn, on_image, "prediction.content", images=False)
    _map_string_field(out, "user", fn, "user")
    _map_string_field(out, "safety_identifier", fn, "safety_identifier")
    _map_string_field(out, "prompt_cache_key", fn, "prompt_cache_key")
    _map_string_values(out, "metadata", fn, "metadata")
    options = out.get("web_search_options")
    if options is not None:
        if not isinstance(options, dict):
            raise MalformedPayloadError("web_search_options")
        location = options.get("user_location")
        if location is not None:
            if not isinstance(location, dict):
                raise MalformedPayloadError("web_search_options.user_location")
            _map_string_values(location, "approximate", fn, "web_search_options.user_location")
    return out


def _map_request(body: dict[str, JSON], fn: Fn, on_image: OnImage) -> dict[str, JSON]:
    try:
        return _map_body(body, fn, on_image)
    except RecursionError:
        # Nesting deeper than Python's stack (in a field or in tool arguments): refused, never forwarded.
        raise MalformedPayloadError("body (nested too deeply)") from None


def request_texts(body: dict[str, JSON], *, on_image: OnImage = "reject") -> list[str]:
    """The user-controlled strings of a chat request, in conversation order (module docstring)."""
    texts: list[str] = []

    def collect(text: str) -> str:
        texts.append(text)
        return text

    _map_request(body, collect, on_image)
    return texts


def replace_request_texts(
    body: dict[str, JSON], texts: Sequence[str], *, on_image: OnImage = "reject"
) -> dict[str, JSON]:
    """A copy of `body` with its texts (in `request_texts` order) replaced by `texts`."""
    expected = len(request_texts(body, on_image=on_image))
    if len(texts) != expected:
        raise ValueError(f"expected {expected} texts, got {len(texts)}")
    replacements: Iterator[str] = iter(texts)
    return _map_request(body, lambda _old: next(replacements), on_image)


def restore_response(body: dict[str, JSON], restore: Callable[[str], str]) -> dict[str, JSON]:
    """A copy of a chat completion with `restore` applied inside each choice (02 §1): tool-call arguments as
    JSON (`function.arguments`, `custom.input`, `function_call.arguments`), every other string of the choice
    (`content`, `refusal`, `audio.transcript`, citation titles, `logprobs` tokens) as text. Each string is
    restored once: restoring twice would turn a placeholder the user typed into a value. `index` and
    `finish_reason`, and ids, model and usage outside the choices, are untouched."""
    out = copy.deepcopy(body)
    choices = out.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            for key, value in choice.items():
                if key not in ("message", "index", "finish_reason"):
                    choice[key] = restore_strings(value, restore)
            message = choice.get("message")
            if not isinstance(message, dict):
                if "message" in choice:  # a string, or another shape: restored as text, as when streamed
                    choice["message"] = restore_strings(message, restore)
                continue
            for key, value in message.items():
                if key not in ("tool_calls", "function_call"):
                    message[key] = restore_strings(value, restore)
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if isinstance(call, dict):
                        restore_tool_call(call, restore)
            restore_function_call(message, restore)
    return out


def restore_tool_call(call: dict[str, JSON], restore: Callable[[str], str]) -> None:
    """`restore` applied in place to one answer tool call's `function.arguments` (as JSON) or `custom.input`,
    as `restore_response` does; a call of unknown shape is left alone. For a call streamed in fragments, once
    its arguments are whole."""
    _map_tool_call(call, restore, strict=False)


def restore_function_call(message: dict[str, JSON], restore: Callable[[str], str]) -> None:
    """`restore` applied in place to `message["function_call"]["arguments"]` (the legacy field) as JSON, as
    `restore_response` does."""
    _map_call(message, "function_call", "arguments", restore, strict=False)


def restore_strings(value: JSON, restore: Callable[[str], str]) -> JSON:
    """A copy of `value` with `restore` applied to every string value; keys are left alone. For upstream
    error bodies, which can echo the prompt (02 §1)."""
    if isinstance(value, str):
        return restore(value)
    if isinstance(value, list):
        return [restore_strings(item, restore) for item in value]
    if isinstance(value, dict):
        return {key: restore_strings(item, restore) for key, item in value.items()}
    return value
