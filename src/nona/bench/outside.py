"""`python -m nona.bench.outside`: conversations written by people outside the project (#226).

The benchmark's own conversations were all written by the project, next to the rules they measure. This
turns a writer's plain-text file into the dataset's canonical form (05 §3), so that someone who knows neither
JSON nor offsets can write gold data. The writer's guide is `bench/data/outside/README.md`.

One conversation per block, blocks separated by a line of three dashes:

    lang: aeb-Latn, fr
    me: 3andi rendez-vous m3a [Sami Trabelsi](PERSON) ghodwa, a3tih [22 123 456](PHONE)
    bot: Behi, sajjaltou.
    ---

- `lang:` lists the conversation's languages (`dataset.LANGUAGES`). Lines starting with `#` before it are
  notes, dropped.
- `me:` (or `user:`) and `bot:` (or `assistant:`) start a message; it goes on until the next one.
- `[text](TYPE)` marks personal data. The same text with the same type is the same entity; a number links
  two spellings of one (`[Sami Trabelsi](PERSON 1)` … `[Sami](PERSON 1)`) or tells two apart.
- `[text](NOT)` marks what looks like personal data and isn't (a distractor).

The marks are taken out of the text and become mentions with their offsets. A conversation with no entity
is a `no-pii` control. An e-mail must be on a reserved example domain (RFC 2606), so it can't be a real one:
the one check a program can make that nothing real was typed. The rest is the maintainer's review.

A mistake is reported as `block N, line M: …`, by the file's line number, and never quotes the text.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from nona.bench.dataset import (
    LANGUAGES,
    Conversation,
    DatasetError,
    Distractor,
    GoldEntity,
    Mention,
    Turn,
    dumps_jsonl,
    parse_conversation,
)
from nona.core.types import EntityType

NOT = "NOT"
TYPES = tuple(t.value for t in EntityType if t is not EntityType.CUSTOM)
_ROLES = {"me": "user", "user": "user", "bot": "assistant", "assistant": "assistant"}
_ROLE = re.compile(r"(me|user|bot|assistant)[ \t]*:[ \t]?(.*)", re.IGNORECASE)
_LANG = re.compile(r"lang[ \t]*:(.*)", re.IGNORECASE)
_MARK = re.compile(r"\[([^\[\]\n]+)\]\(([A-Za-z_]+)(?: +(\d+))?\)")
_WRITER = re.compile(r"[a-z0-9]{1,12}")
_EXAMPLE_MAIL = re.compile(r"[^@\s]+@(?:[a-z0-9-]+\.)*example\.(?:com|org|net)", re.IGNORECASE)
_SEPARATOR = "---"


class OutsideError(DatasetError):
    """A writer's file can't be read as conversations. The message names the block and the line."""


def _unmark(
    raw: str, first_line: int, where: str, entities: dict[tuple[str, str], list[str]]
) -> tuple[str, list[tuple[int, int, tuple[str, str]]], list[Distractor]]:
    """One message without its marks, its mentions as (start, end, entity key) and its distractors.
    `entities` gathers each key's spellings, in the order they come."""
    parts: list[str] = []
    mentions: list[tuple[int, int, tuple[str, str]]] = []
    distractors: list[Distractor] = []
    at = length = 0
    for m in _MARK.finditer(raw):
        line = first_line + raw.count("\n", 0, m.start())
        text, kind, number = m[1], m[2].upper(), m[3]
        if kind != NOT and kind not in TYPES:
            raise OutsideError(
                f"{where}, line {line}: unknown type {m[2]!r} (use {', '.join(TYPES)} or {NOT})"
            )
        if text != text.strip():
            raise OutsideError(f"{where}, line {line}: spaces go outside the brackets, not inside")
        if kind == NOT and number:
            raise OutsideError(f"{where}, line {line}: {NOT} takes no number")
        if kind == EntityType.EMAIL.value and not _EXAMPLE_MAIL.fullmatch(text):
            raise OutsideError(
                f"{where}, line {line}: an e-mail must end in @example.com, @example.org or @example.net, "
                "so that it can't be a real one"
            )
        parts.append(raw[at : m.start()])
        length += m.start() - at
        start, end = length, length + len(text)
        if kind == NOT:
            distractors.append(Distractor(start, end, text, "marked by the writer"))
        else:
            key = (kind, f"#{number}" if number else " ".join(text.casefold().split()))
            entities.setdefault(key, []).append(text)
            mentions.append((start, end, key))
        parts.append(text)
        length = end
        at = m.end()
    parts.append(raw[at:])
    return "".join(parts), mentions, distractors


def _conversation(lines: Sequence[tuple[int, str]], block: int, conv_id: str) -> Conversation:
    where = f"block {block}"
    head, text = lines[0]
    lang = _LANG.fullmatch(text.strip())
    if lang is None:
        raise OutsideError(f"{where}, line {head}: a conversation starts with its languages, as `lang: fr`")
    languages = tuple(part.strip() for part in lang[1].split(","))
    for language in languages:
        if language not in LANGUAGES:
            raise OutsideError(
                f"{where}, line {head}: unknown language {language!r} (use {', '.join(sorted(LANGUAGES))})"
            )
    messages: list[tuple[str, int, list[str]]] = []  # role, first line, its lines
    for number, line in lines[1:]:
        role = _ROLE.fullmatch(line)
        if role is not None:
            messages.append((_ROLES[role[1].lower()], number, [role[2]]))
        elif messages:
            messages[-1][2].append(line)
        elif line.strip():
            raise OutsideError(f"{where}, line {number}: write who speaks first, as `me:` or `bot:`")
    if not messages:
        raise OutsideError(f"{where}, line {head}: no message")
    entities: dict[tuple[str, str], list[str]] = {}
    unmarked: list[tuple[str, str, list[tuple[int, int, tuple[str, str]]], list[Distractor]]] = []
    for role, number, body in messages:
        raw = "\n".join(body).rstrip()
        if not raw.strip():
            raise OutsideError(f"{where}, line {number}: an empty message")
        unmarked.append((role, *_unmark(raw, number, where, entities)))
    ids = {key: f"e{i}" for i, key in enumerate(entities, 1)}
    turns = tuple(
        Turn(
            role,
            turn_text,
            tuple(Mention(a, b, turn_text[a:b], ids[key]) for a, b, key in mentions),
            tuple(distractors),
        )
        for role, turn_text, mentions, distractors in unmarked
    )
    gold = tuple(
        GoldEntity(ids[key], EntityType(key[0]), max(spellings, key=len))
        for key, spellings in entities.items()
    )
    conversation = Conversation(conv_id, languages, "handwritten", () if gold else ("no-pii",), gold, turns)
    try:  # the dataset's own rules (distinct languages, offsets…), with the place and without the text
        return parse_conversation(conversation.to_json(), where)
    except DatasetError as exc:
        raise OutsideError(f"{where}, line {head}: {str(exc).split(': ', 1)[-1]}") from None


def parse(text: str, writer: str) -> list[Conversation]:
    """The conversations of one writer's file, with ids `outside-<writer>-0001`…"""
    if not _WRITER.fullmatch(writer):
        raise OutsideError("the writer code is 1 to 12 lowercase letters or digits, such as `w1`")
    blocks: list[list[tuple[int, str]]] = [[]]
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip() == _SEPARATOR:
            blocks.append([])
        elif blocks[-1] or (line.strip() and not line.lstrip().startswith("#")):
            blocks[-1].append((number, line))  # notes and blank lines before `lang:` are dropped
    conversations = [
        _conversation(lines, block, f"outside-{writer}-{block:04d}")
        for block, lines in enumerate((b for b in blocks if b), 1)
    ]
    if not conversations:
        raise OutsideError("no conversation in the file")
    return conversations


def _summary(conversations: Sequence[Conversation]) -> str:
    kinds = Counter(c.entity(m.entity).type.value for c in conversations for t in c.turns for m in t.mentions)
    distractors = sum(len(t.distractors) for c in conversations for t in c.turns)
    controls = sum(1 for c in conversations if not c.entities)
    languages = Counter(language for c in conversations for language in c.languages)
    mixed = sum(1 for c in conversations if c.code_switched)
    return "\n".join(
        [
            f"{len(conversations)} conversations, {sum(len(c.turns) for c in conversations)} messages",
            "marked: " + (", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "nothing"),
            f"{distractors} marked {NOT}; {controls} with nothing to find",
            "languages: " + ", ".join(f"{k} {n}" for k, n in sorted(languages.items())) + f"; {mixed} mixed",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nona.bench.outside", description="A writer's file to benchmark conversations."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "read the file and say what it holds"), ("convert", "write it as JSONL")):
        command = commands.add_parser(name, help=text)
        command.add_argument("file", type=Path, help="the writer's text file (UTF-8)")
        command.add_argument("--writer", required=True, help="a short code for the writer, such as w1")
        if name == "convert":
            command.add_argument("--out", type=Path, required=True, help="the JSONL file to write")
    args = parser.parse_args(argv)
    try:
        conversations = parse(args.file.read_text(encoding="utf-8"), args.writer)
        if args.command == "convert":
            with args.out.open("x", encoding="utf-8") as out:  # never over a file already there
                out.write(dumps_jsonl(conversations))
    except FileExistsError:
        print(f"error: {args.out} already exists", file=sys.stderr)
        return 1
    except (OutsideError, OSError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(_summary(conversations))
    if args.command == "convert":
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
