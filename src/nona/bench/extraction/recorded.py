"""Recorded extraction answers, one file per system and split (#157).

Each system's requests are exported on their own (`to_do`), answered by an agent that sees no other system's
file, and merged back (`merge`) only if every line still fingerprints what that system sends today. The files
use the restore pass's `Answer` format, with `system` the system's name.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nona.bench.answers import Answer, AnswersError
from nona.bench.dataset import Conversation
from nona.bench.extraction.requests import request_messages
from nona.bench.restoration import fingerprint
from nona.bench.systems import System

SYSTEMS_SCORED = ("identity", "nona-ner", "presidio-fr", "llmguard")
# What the extraction CLI takes: the scored systems, and `nona` (no NER) for dev. The library systems
# (`nona-lib`, `nona-ner-lib`) show their placeholders, and `presidio` only repeats `presidio-fr` (spec 4.2).
EXTRACTION_SYSTEMS = (*SYSTEMS_SCORED, "nona")
RAW = "identity"
DISPLAY = {RAW: "raw"}  # the identity system sends the conversation as is: the baseline every loss is from


def answers_file(data: Path, split: str, system: str) -> Path:
    return data / "answers" / split / f"{system}.jsonl"


def to_do(
    system: System, conversations: Sequence[Conversation], answers: Mapping[str, Answer], seed: int
) -> list[dict[str, Any]]:
    """`{"id", "system", "fingerprint", "messages"}` for each conversation without an answer to what `system`
    sends today, shuffled by `seed` (an agent answering in dataset order could lean on the line before)."""
    todo: list[dict[str, Any]] = []
    for conversation in conversations:
        messages = request_messages(system, conversation)
        digest = fingerprint(messages)
        current = answers.get(conversation.id)
        if current is not None and current.fingerprint == digest:
            continue
        todo.append(
            {"id": conversation.id, "system": system.name, "fingerprint": digest, "messages": messages}
        )
    random.Random(seed).shuffle(todo)  # noqa: S311 - an order, not a secret
    return todo


def merge(
    system: System,
    conversations: Sequence[Conversation],
    answers: Mapping[str, Answer],
    new: Sequence[Mapping[str, Any]],
    author: str,
) -> dict[str, Answer]:
    """`answers` with `new` merged in (a new line replaces an older answer). All or nothing: `AnswersError`
    names every bad line by id, never by an answer's text."""
    by_id = {c.id: c for c in conversations}
    merged = dict(answers)
    seen: set[str] = set()
    bad: list[str] = []
    for number, item in enumerate(new, start=1):
        key = item.get("id")
        if not isinstance(key, str):
            bad.append(f"entry {number}: no id")
            continue
        text = item.get("answer")
        named = item.get("system", system.name)
        if key not in by_id:
            bad.append(f"{key[:40]!r}: unknown id")
        elif key in seen:
            bad.append(f"{key}: given twice")
        elif named != system.name:
            bad.append(f"{key}: answers {str(named)[:40]}, not {system.name}")
        elif not isinstance(text, str) or not text.strip():
            bad.append(f"{key}: the answer is not a non-empty string")
        elif item.get("fingerprint") != fingerprint(request_messages(system, by_id[key])):
            bad.append(f"{key}: the fingerprint is not the current one")
        else:
            merged[key] = Answer(key, str(item["fingerprint"]), system.name, text, author)
        seen.add(key)
    if bad:
        raise AnswersError("; ".join(bad))
    return merged
