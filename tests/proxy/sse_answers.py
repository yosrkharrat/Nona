"""Streamed answers for tests: a non-streaming completion cut into OpenAI chunks, written as SSE, and
assembled back by the `openai` SDK's own delta accumulation, so a streamed answer can be compared with
`restore_response`."""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from typing import Any, cast

# What `ChatCompletionStream` runs on each choice delta (openai/lib/streaming/chat/_completions.py): the
# oracle is the SDK itself, not a copy of it.
from openai.lib.streaming._deltas import accumulate_delta

from nona.proxy.sse import EventDecoder


def tool_completion(calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": calls},
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
    }


def cut(text: str, cuts: Sequence[int]) -> list[str]:
    """`text` in pieces, cut at each of `cuts` that falls inside it."""
    bounds = [0, *sorted(c for c in set(cuts) if 0 < c < len(text)), len(text)]
    return [text[a:b] for a, b in itertools.pairwise(bounds)]


def _choice_deltas(choice: dict[str, Any], cuts: Sequence[int]) -> list[dict[str, Any]]:
    message = choice["message"]
    content = message.get("content")
    deltas: list[dict[str, Any]] = [{"role": message["role"], "content": "" if content is not None else None}]
    if content is not None:
        deltas += [{"content": piece} for piece in cut(content, cuts)]
    for i, call in enumerate(message.get("tool_calls") or []):
        kind = call["type"]
        field = "arguments" if kind == "function" else "input"
        first = {key: value for key, value in call[kind].items() if key != field}
        opening = {"index": i, "id": call["id"], "type": kind, kind: {**first, field: ""}}
        deltas.append({"tool_calls": [opening]})
        deltas += [{"tool_calls": [{"index": i, kind: {field: p}}]} for p in cut(call[kind][field], cuts)]
    return deltas


def chunks(completion: dict[str, Any], cuts: Sequence[int]) -> list[dict[str, Any]]:
    """`completion` as OpenAI streams it: per choice a role chunk, its content and each call's arguments
    cut at `cuts`, then a chunk with the finish reason; choices interleaved a chunk at a time; then the usage
    chunk."""
    head = {"id": completion["id"], "object": "chat.completion.chunk"} | {
        key: completion[key] for key in ("created", "model")
    }
    per_choice = [
        [{"index": c["index"], "delta": d, "finish_reason": None} for d in _choice_deltas(c, cuts)]
        + [{"index": c["index"], "delta": {}, "finish_reason": c["finish_reason"]}]
        for c in completion["choices"]
    ]
    out: list[dict[str, Any]] = []
    for step in range(max(len(p) for p in per_choice)):
        out += [head | {"choices": [p[step]]} for p in per_choice if step < len(p)]
    if "usage" in completion:
        out.append(head | {"choices": [], "usage": completion["usage"]})
    return out


def sse(chunks: list[dict[str, Any]], *, done: bool = True) -> bytes:
    events = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode() for c in chunks]
    return b"".join(events) + (b"data: [DONE]\n\n" if done else b"")


def assemble(body: bytes) -> dict[str, Any]:
    """The answer the `openai` SDK assembles from `body`, in the non-streaming `choices[].message` shape:
    per choice (in order of first appearance) its deltas accumulated, its last finish reason."""
    decoder = EventDecoder()
    choices: dict[Any, dict[str, Any]] = {}
    for event in decoder.feed(body) + decoder.end():
        if event.data is None:
            continue
        if event.data == "[DONE]":
            break
        chunk = json.loads(event.data)
        for choice in chunk.get("choices") or []:
            out = choices.setdefault(choice["index"], {"index": choice["index"], "message": {}})
            accumulate_delta(out["message"], cast("dict[object, object]", choice.get("delta") or {}))
            if choice.get("finish_reason") is not None:
                out["finish_reason"] = choice["finish_reason"]
    for choice in choices.values():
        calls = choice["message"].get("tool_calls")
        if calls is not None:
            for call in calls:
                del call["index"]
    return {"choices": list(choices.values())}
