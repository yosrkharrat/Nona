"""The payload walker: finds the user-controlled strings of an OpenAI Chat Completions body (02 §1).

It works on the raw JSON body, not on typed models, so every field it doesn't touch (new OpenAI fields, vendor
extensions) reaches the upstream exactly as the client sent it.

The order of `request_texts` is the conversation order given to `Nona.anonymize_messages`, so it decides the
placeholder numbers. For each message: `name`, then `content` (a string, or each `text` and `refusal` part),
then `refusal`, then each `tool_calls[].function.arguments`, then `function_call.arguments`; after every
message, `prediction.content`, then the top-level `user`. A field it reads with an unknown shape raises
`MalformedPayloadError` rather than being skipped. Arguments are parsed as JSON and only their string values
are texts (keys are not); arguments that don't parse, or repeat a key, are one text, so broken JSON from a
model is still scanned. `tools`, `model` and every other field are left alone.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterator, Sequence
from typing import Literal, TypeAlias

JSON: TypeAlias = dict[str, "JSON"] | list["JSON"] | str | int | float | bool | None
OnImage = Literal["reject", "passthrough"]


class UnsupportedContentError(ValueError):
    """A content part that isn't text (image, audio, file) under the `reject` policy. The message names the
    part's type only, never its data or URL."""

    def __init__(self, part_type: str) -> None:
        super().__init__(f"content parts of type {part_type!r} are not accepted (on_image: reject)")
        self.part_type = part_type


class MalformedPayloadError(ValueError):
    """A request field the walker reads has a shape it doesn't know. Skipping it could send its text upstream
    unscanned, so the walker refuses instead (ADR-0003). The message names the field, never its value."""

    def __init__(self, field: str) -> None:
        super().__init__(f"unexpected shape for {field}")
        self.field = field


Fn = Callable[[str], str]


def _map_strings(value: JSON, fn: Fn) -> JSON:
    """`value` with `fn` applied to every string value, depth first, dict values in key order."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_strings(item, fn) for item in value]
    if isinstance(value, dict):
        return {key: _map_strings(item, fn) for key, item in value.items()}
    return value


class _DuplicateKeyError(ValueError):
    pass


def _no_duplicate_keys(pairs: list[tuple[str, JSON]]) -> dict[str, JSON]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        # `json.loads` would keep only the last value; the others would go upstream unscanned.
        raise _DuplicateKeyError
    return dict(pairs)


def _map_arguments(raw: str, fn: Fn) -> str:
    try:
        parsed: JSON = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except (ValueError, RecursionError):
        return fn(raw)  # not JSON we can rewrite faithfully: the whole string is one text
    changed = False

    def apply(text: str) -> str:
        nonlocal changed
        new = fn(text)
        changed = changed or new != text
        return new

    mapped = _map_strings(parsed, apply)
    # Re-serialize only when something changed, so untouched arguments keep their exact bytes.
    return json.dumps(mapped, ensure_ascii=False) if changed else raw


def _map_call_arguments(holder: dict[str, JSON], key: str, fn: Fn, *, strict: bool) -> None:
    """Apply `fn` to `holder[key].arguments` (a `function_call`) in place. `strict`: an unknown shape raises
    `MalformedPayloadError` (requests); otherwise it is left alone (responses, where nothing can leak)."""
    function = holder.get(key)
    if function is None:
        return
    if not isinstance(function, dict):
        if strict:
            raise MalformedPayloadError(key)
        return
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        function["arguments"] = _map_arguments(arguments, fn)
    elif arguments is not None and strict:
        raise MalformedPayloadError(f"{key}.arguments")


def _map_string_field(holder: dict[str, JSON], key: str, fn: Fn, field: str) -> None:
    value = holder.get(key)
    if isinstance(value, str):
        holder[key] = fn(value)
    elif value is not None:
        raise MalformedPayloadError(field)


def _map_parts(content: JSON, fn: Fn, on_image: OnImage, field: str) -> JSON:
    """A `content` value: a string, or a list of parts whose `text` and `refusal` parts are texts."""
    if content is None:
        return None
    if isinstance(content, str):
        return fn(content)
    if not isinstance(content, list):
        raise MalformedPayloadError(field)
    for part in content:
        if not isinstance(part, dict):
            raise MalformedPayloadError(f"{field} part")
        part_type = part.get("type")
        if part_type in ("text", "refusal"):
            key = str(part_type)
            text = part.get(key)
            if not isinstance(text, str):
                raise MalformedPayloadError(f"{field} {key} part")
            part[key] = fn(text)
        elif on_image == "reject":
            raise UnsupportedContentError(part_type if isinstance(part_type, str) else "unknown")
    return content


def _map_request(body: dict[str, JSON], fn: Fn, on_image: OnImage) -> dict[str, JSON]:
    out = copy.deepcopy(body)
    messages = out.get("messages")
    if not isinstance(messages, list):
        raise MalformedPayloadError("messages")
    for message in messages:
        if not isinstance(message, dict):
            raise MalformedPayloadError("message")
        _map_string_field(message, "name", fn, "name")
        message["content"] = _map_parts(message.get("content"), fn, on_image, "content")
        _map_string_field(message, "refusal", fn, "refusal")
        calls = message.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise MalformedPayloadError("tool_calls")
            for call in calls:
                if not isinstance(call, dict):
                    raise MalformedPayloadError("tool_call")
                _map_call_arguments(call, "function", fn, strict=True)
        _map_call_arguments(message, "function_call", fn, strict=True)
    prediction = out.get("prediction")
    if prediction is not None:
        if not isinstance(prediction, dict):
            raise MalformedPayloadError("prediction")
        # Predicted outputs carry user text (the document being edited); only text parts are allowed there.
        prediction["content"] = _map_parts(prediction.get("content"), fn, "reject", "prediction.content")
    _map_string_field(out, "user", fn, "user")
    return out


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
    """A copy of a chat completion with `restore` applied to each choice's `message.content`,
    `message.tool_calls[].function.arguments` and `message.function_call.arguments` (02 §1). Usage, ids and
    finish reasons are untouched."""
    out = copy.deepcopy(body)
    choices = out.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = restore(content)
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if isinstance(call, dict):
                        _map_call_arguments(call, "function", restore, strict=False)
            _map_call_arguments(message, "function_call", restore, strict=False)
    return out
