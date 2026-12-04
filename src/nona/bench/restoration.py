"""Helpers for the restoration failure rate (#132): what the model's answer says about placeholders, how a
mock upstream words it, and how the client's side is read back. Pure: no proxy app stack is imported.

A placeholder in an answer is `refers` when it names an issued (type, number). Of those, the ones the
restorer's own matcher accepts are a `restorable_spelling`; the others (`Person #1`, `PERSON-1`) are an
`other_spelling` the restorer is not meant to read. A number never issued is `unknown`, not a failure.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import itertools
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nona.bench.dataset import Conversation
from nona.core.boundaries import TYPED_PLACEHOLDER, placeholder_regex
from nona.core.types import EntityType
from nona.proxy.sse import EventDecoder

_NAMES = "|".join(sorted((t.value.replace("_", "[ _-]") for t in EntityType), key=len, reverse=True))
# No left boundary (glued forms count), case-insensitive, Unicode digits, like the restorer's own `\d`.
WIDE_PLACEHOLDER = re.compile(
    rf"(?P<type>{_NAMES})(?P<sep>[\W_]{{0,2}}?)(?P<number>\d{{1,6}})(?!\d)", re.IGNORECASE
)
_SEPARATORS = re.compile(r"[ -]")


def last_request(conversation: Conversation) -> Conversation | None:
    """The conversation cut after its last `user` turn; `None` when it has none."""
    turns = conversation.turns
    for k in range(len(turns) - 1, -1, -1):
        if turns[k].role == "user":
            return dataclasses.replace(conversation, turns=turns[: k + 1])
    return None


def fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of the messages as canonical JSON (sorted keys, no spaces, non-ASCII kept)."""
    canonical = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def issued(messages: Sequence[Mapping[str, Any]]) -> frozenset[tuple[EntityType, int]]:
    """Every exact placeholder in the string `content` of the messages, as (type, number)."""
    found: set[tuple[EntityType, int]] = set()
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        for match in TYPED_PLACEHOLDER.finditer(content):
            kind, _, number = match.group(0).rpartition("_")
            found.add((EntityType(kind), int(number)))
    return frozenset(found)


@dataclass(frozen=True, slots=True)
class Tally:
    refers: int
    restorable_spelling: int
    other_spelling: int
    unknown: int


@functools.cache
def _restorer_pattern(kind: EntityType) -> re.Pattern[str]:
    return placeholder_regex([kind])


def tally(text: str, issued: frozenset[tuple[EntityType, int]]) -> Tally:
    issued_types = {t for t, _ in issued}
    refers = restorable = other = unknown = 0
    for match in WIDE_PLACEHOLDER.finditer(text):
        try:
            kind = EntityType(_SEPARATORS.sub("_", match.group("type").upper()))
        except ValueError:
            continue
        if kind not in issued_types:
            continue
        if (kind, int(match.group("number"))) not in issued:
            unknown += 1
            continue
        refers += 1
        if _restorer_pattern(kind).fullmatch(match.group(0)):
            restorable += 1
        else:
            other += 1
    return Tally(refers, restorable, other, unknown)


def stream_pieces(text: str, seed: int) -> tuple[str, ...]:
    """`text` cut into non-empty pieces that join back to it: inside every placeholder (after its type, after
    its separator, sometimes inside the type) and at some word starts. The same seed gives the same cuts."""
    rng = random.Random(seed)  # noqa: S311  (reproducible cuts, not security)
    cuts: set[int] = set()
    for match in WIDE_PLACEHOLDER.finditer(text):
        cuts.add(match.end("type"))
        if match.group("sep"):
            cuts.add(match.end("sep"))
        if match.end("type") - match.start("type") > 1 and rng.random() < 0.5:
            cuts.add(rng.randrange(match.start("type") + 1, match.end("type")))
    for i in range(1, len(text)):
        if text[i - 1].isspace() and not text[i].isspace() and rng.random() < 0.5:
            cuts.add(i)
    points = [0, *sorted(c for c in cuts if 0 < c < len(text)), len(text)]
    return tuple(text[a:b] for a, b in itertools.pairwise(points) if b > a)


@dataclass(frozen=True, slots=True)
class Reply:
    """What the mock upstream answers: a JSON completion (`pieces` is `None`) or an SSE stream."""

    text: str
    pieces: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class Exchange:
    """One round trip: the `messages` the upstream received, and what the client got back."""

    messages: list[dict[str, Any]]
    received: str


def completion_json(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-bench",
        "object": "chat.completion",
        "created": 0,
        "model": "bench",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


def completion_sse(pieces: Sequence[str]) -> bytes:
    contents = list(pieces) or [""]
    out: list[bytes] = []
    for i, piece in enumerate(contents):
        delta: dict[str, Any] = {"content": piece}
        if i == 0:
            delta = {"role": "assistant", **delta}
        chunk = {
            "id": "chatcmpl-bench",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "bench",
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": "stop" if i == len(contents) - 1 else None}
            ],
        }
        out.append(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
    out.append(b"data: [DONE]\n\n")
    return b"".join(out)


def assembled_content(body: bytes) -> str:
    """The content an SSE body streams, joined. `ValueError` (never quoting the body) on an `error` event, a
    chunk that isn't JSON, or a stream without `[DONE]`."""
    decoder = EventDecoder()
    events = decoder.feed(body) + decoder.end()
    parts: list[str] = []
    done = False
    for event in events:
        if any(line.startswith("event:") and line[6:].strip() == "error" for line in event.lines):
            raise ValueError("the stream carries an error event")
        data = event.data
        if data is None:
            continue
        if data == "[DONE]":
            done = True
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            raise ValueError("a stream chunk is not JSON") from None
        if not isinstance(chunk, dict):
            raise ValueError("a stream chunk is not an object")
        if "error" in chunk:
            raise ValueError("the stream carries an error event")
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            raise ValueError("a stream chunk has no choices list")
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if not isinstance(delta, dict):
            raise ValueError("a stream choice has no delta object")
        content = delta.get("content")
        if content is None:
            continue
        if not isinstance(content, str):
            raise ValueError("a stream delta content is not text")
        parts.append(content)
    if not done:
        raise ValueError("the stream ended without [DONE]")
    return "".join(parts)
