"""The restoration failure rate (#132): what the model's answer says about placeholders, how a mock upstream
words it, how the client's side is read back, and the restore pass that replays recorded answers through a
system on the wire. Pure: no proxy app stack is imported.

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
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from nona.bench.dataset import Conversation
from nona.bench.metrics import Rate
from nona.core.boundaries import PLACEHOLDER_LEFT, placeholder_regex
from nona.core.pseudonymize import canonical_type
from nona.core.types import EntityType
from nona.proxy.sse import EventDecoder

if TYPE_CHECKING:  # `nona.bench.answers` imports this module
    from nona.bench.answers import Answer

_BY_LENGTH = sorted((t.value for t in EntityType), key=len, reverse=True)
_NAMES = "|".join(t.replace("_", "[ _-]") for t in _BY_LENGTH)
_EXACT = "|".join(_BY_LENGTH)
# A type in any case after anything but a Latin letter or a digit, the restorer's own left boundary
# (`Person #1`, `(ip-address 2)`, `لPerson_1`, `سميرPerson_1`, not `smartphone 2` nor `téléphone 2`), or
# glued to one when written exactly as issued, upper case with its `_` (`MonsieurPERSON_1`, `IPHONE_12`,
# not `IPHONE 12`).
# Unicode digits, like the restorer's own `\d`.
WIDE_PLACEHOLDER = re.compile(
    rf"(?P<type>(?P<bounded>(?i:{PLACEHOLDER_LEFT}(?:{_NAMES})))|{_EXACT})"  # case-folded like the restorer
    rf"(?P<sep>(?(bounded)[\W_]{{0,2}}?|_))(?P<number>\d{{1,6}})(?!\d)"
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
            kind = canonical_type(_SEPARATORS.sub("_", match.group("type")))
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
    its separator, inside a number of two digits or more, sometimes inside the type), right after it, and at
    some word starts. The same seed gives the same cuts."""
    rng = random.Random(seed)  # noqa: S311  (reproducible cuts, not security)
    cuts: set[int] = set()
    for match in WIDE_PLACEHOLDER.finditer(text):
        cuts.update((match.end("type"), match.end()))
        if match.group("sep"):
            cuts.add(match.end("sep"))
        if match.end("number") - match.start("number") > 1:
            cuts.add(rng.randrange(match.start("number") + 1, match.end("number")))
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
    """One round trip: the `messages` the upstream received, what the client got back, and the placeholders
    the request's mapping holds as (type, number): what the restorer can restore. A number the user typed is
    reserved, never issued, so it isn't one of them. `issued` is empty when no reply was chosen (the leak
    scoring doesn't read it)."""

    messages: list[dict[str, Any]]
    received: str
    issued: frozenset[tuple[EntityType, int]]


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


@runtime_checkable
class Exchanger(Protocol):
    """A system on the wire: it can send a request and give back what the upstream and the client got."""

    @property
    def name(self) -> str: ...

    def exchange(self, conversation: Conversation, reply: Reply | None = None) -> Exchange: ...


DEFAULT_SET = "default"  # the answers Claude wrote (#132); another set is named after its author (#143)


@dataclass(frozen=True, slots=True)
class Restoration:
    """`failures`: placeholders still seen by the client / placeholders the answers wrote that refer to an
    issued one (JSON answers). The misses by spelling and the unknown placeholders come from the same answers.
    `mismatches`: conversations whose streamed text differs from the JSON one; must be empty."""

    failures: Rate
    restorable_spelling: int
    other_spelling: int
    unknown: int
    mismatches: tuple[str, ...]
    used: int
    recorded: int
    conversations: int
    stale: tuple[str, ...]
    authors: tuple[str, ...]
    answer_set: str = DEFAULT_SET  # the set the answers came from (`nona.bench.answers`, #143)


def restore_pass(
    system: Exchanger, conversations: Sequence[Conversation], answers: Mapping[str, Answer]
) -> Restoration:
    """Each answer whose fingerprint matches what `system` sends upstream for its conversation's last request
    is replayed twice, as a JSON completion and as a stream cut inside its placeholders (seeded by the id). An
    answer recorded against `system` that no longer matches, for a conversation without a user turn, or for an
    id not in `conversations`, is stale."""
    failures = Rate(0, 0)
    restorable = other = unknown = 0
    mismatches: list[str] = []
    stale: list[str] = []
    authors: set[str] = set()
    used = 0
    for conversation in conversations:
        answer = answers.get(conversation.id)
        request = last_request(conversation)
        if answer is None:
            continue
        if request is None:
            if answer.system == system.name:
                stale.append(conversation.id)
            continue
        j = system.exchange(request, Reply(answer.answer))
        if fingerprint(j.messages) != answer.fingerprint:
            if answer.system == system.name:
                stale.append(conversation.id)
            continue
        pieces = stream_pieces(answer.answer, zlib.crc32(conversation.id.encode()))
        s = system.exchange(request, Reply(answer.answer, pieces))
        written, seen = tally(answer.answer, j.issued), tally(j.received, j.issued)
        failures += Rate(seen.refers, written.refers)
        restorable += seen.restorable_spelling
        other += seen.other_spelling
        unknown += written.unknown
        if s.received != j.received:
            mismatches.append(conversation.id)
        used += 1
        authors.add(answer.author)
    known = {c.id for c in conversations}
    stale += (a.id for a in answers.values() if a.id not in known and a.system == system.name)
    return Restoration(
        failures=failures,
        restorable_spelling=restorable,
        other_spelling=other,
        unknown=unknown,
        mismatches=tuple(mismatches),
        used=used,
        recorded=len(answers),
        conversations=len(conversations),
        stale=tuple(sorted(stale)),
        authors=tuple(sorted(authors)),
    )
