"""`python -m nona.bench.outside`: conversations written by people outside the project (#226).

The benchmark's own conversations were all written by the project, next to the rules they measure. This
turns a writer's plain-text file into the dataset's canonical form (05 §3), so that someone who knows neither
JSON nor offsets can write gold data. The writer's guide is `bench/data/outside/README.md`.

One conversation per block, blocks separated by a line of three dashes:

    lang: aeb-Latn, fr
    me: 3andi rendez-vous m3a [Sami Trabelsi](PERSON 1) ghodwa, a3tih [22 123 456](PHONE)
    bot: Behi, sajjalt rendez-vous m3a [Sami](PERSON 1).
    ---

- `lang:` lists the conversation's languages (`dataset.LANGUAGES`). Lines starting with `#` before it are
  notes, dropped.
- `me:` and `bot:` start a message; it goes on until the next one, and loses the blank lines around it.
- `[text](TYPE)` marks personal data. The same text with the same type is the same entity; a number links
  two spellings of one (`[Sami Trabelsi](PERSON 1)` … `[Sami](PERSON 1)`) or tells two apart.
- `[text](NOT)` marks what looks like personal data and isn't (a distractor).
- A line that starts with a backslash is text, without the backslash: for a pasted line that starts with
  `me:` or is `---`.

The marks are taken out of the text and become mentions with their offsets. A conversation with no entity
is a `no-pii` control.

**Strict on purpose.** A writer's typo must not become gold data that says "nothing to find here", so
what could be a mark, a label or a separator gone wrong is refused, never guessed:
- a square bracket left once the marks are out (`[Sami](PERSON1)`, `[Sami] (PERSON)`): brackets are for marks;
- a type in round brackets with no mark before it (`22 123 456(PHONE)`);
- a second `lang:` line in a block (a missing `---`), a line of dashes that isn't `---`, or another label
  than `me:` and `bot:` at the start of a line (`assistant:`, `user:`);
- text marked both with a number and without one in a conversation: one person would become two entities.
A marked text written again without a mark is only noted: it may be a name used as a word the second time.

**Nothing real.** Two things a program can check:
- any e-mail address, marked or not, must be on a reserved example domain (RFC 2606);
- a card, an IBAN and a RIB must be one of the test values listed here and in the guide (`CARDS`, `IBANS`,
  `RIBS`): a valid checksum would not tell a made-up number from the writer's own.
A phone that is no valid Tunisian, French or international number is only noted for the maintainer: it may
be random digits, or another country's way of writing one, which is worth keeping.
The rest is the maintainer's review, and it is the real check: this program can't know a name is invented.

**What it doesn't see** (three review rounds kept finding more ways to mistype; the list stops here, and
`python -m nona.bench.review` shows each conversation with its roles and labels):
- a reply under another label than `bot:` that isn't in `_OTHER_LABEL` (`chatgpt:`, `Réponse :`) is glued
  to the message before it;
- a type in round brackets in lower case, `22 123 456(phone)`, is read as prose;
- a forgotten mark is noted only in the exact spelling of a marked text: not `sami` after `Sami`, nor `Sami`
  after `Sami Trabelsi`;
- an address written with non-ASCII letters or without a dot in its domain, outside an EMAIL mark;
- a card, IBAN or RIB typed outside any mark, or marked `NOT`, is only noted, as any number of 13 digits
  or more; under another type's mark it isn't;
- a phone with and without its country code is two entities unless the writer numbers them.

A mistake is reported as `block N, line M: …`, by the file's line number. It never quotes a message; what
was typed where a type or a language goes is quoted when it is one short word.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import phonenumbers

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
from nona.bench.metrics import compact as alnum
from nona.bench.metrics import normalize
from nona.core.checksums import compact
from nona.core.types import EntityType

NOT = "NOT"
# Not SECRET: a writer must never type a key, and an invented one has no shape worth measuring yet.
TYPES = tuple(t.value for t in EntityType if t not in (EntityType.CUSTOM, EntityType.SECRET))
PHONE_REGIONS = ("TN", "FR")
_NAMES = frozenset({EntityType.PERSON.value, EntityType.LOCATION.value, EntityType.ORGANIZATION.value})
_ROLES = {"me": "user", "bot": "assistant"}
_COLON = (
    "[ \t\u00a0\u202f]*[:\uff1a]"  # French typing puts a no-break space before it; `\uff1a` is full-width
)
# Labels a writer may type for `me:` and `bot:`: refused, so the message isn't glued to the one before.
_OTHER_LABEL = re.compile(rf"(?:user|assistant|human|ai|system|moi|you){_COLON}.*", re.IGNORECASE)
_ROLE = re.compile(rf"(me|bot){_COLON}[ \t]?(.*)", re.IGNORECASE)
_LANG = re.compile(rf"lang{_COLON}(.*)", re.IGNORECASE)
_MARK = re.compile(r"\[([^\[\]\n]+)\]\(([A-Za-z_]+)(?: +(\d{1,3}))?\)")
# A mark's end without its start, in upper case as the guide writes types: `(person)` is ordinary prose.
_BARE_TYPE = re.compile(rf"\(\s*(?:{'|'.join((*TYPES, NOT))})\s*\d*\s*\)")
# Invisible characters an editor leaves next to right-to-left text: no part of a marked value.
_EDGE = "\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff"
_WRITER = re.compile(r"[a-z0-9]{1,12}")
_ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_EXAMPLE_MAIL = re.compile(r"[^@\s]+@(?:[a-z0-9-]+\.)*example\.(?:com|org|net)", re.IGNORECASE)
_SEPARATOR = re.compile(r"-{3,}")
# two or more, or one long dash alone: what an editor makes of `---`
_DASHES = re.compile(r"[-\u2010-\u2015_=*~]{2,}|[\u2012-\u2015]")
_ESCAPE = "\\"
# The only bank numbers a writer may use. Cards: the test numbers payment companies publish
# (`generate.TEST_CARDS`). IBANs and RIBs: made by `generate` from random digits, with valid checksums.
CARDS = (
    "4242424242424242",
    "4000056655665556",
    "4111111111111111",
    "4012888888881881",
    "5555555555554444",
    "5200828282828210",
    "5105105105105100",
    "2223003122003222",
    "378282246310005",
    "371449635398431",
    "6011111111111117",
    "3056930009020004",
)
IBANS = (
    "TN5962234725398964081287",
    "TN5904397714237877103977",
    "TN5912942793661916392904",
    "TN5993114681361883305592",
    "TN5918482527850231210101",
    "TN5993448431889226443014",
    "FR7633738521994949227234703",
    "FR7605784058473848835226849",
    "FR7626975447219061150005272",
    "FR7611669234078111675203587",
    "FR7644450388103512277235644",
    "FR7613331856616195516832536",
)
RIBS = (
    "17388772940907849673",
    "50696295227738960124",
    "17393861500907924560",
    "20522672777683890133",
    "70899025568785195865",
    "02855681627600685082",
    "46163087831378351512",
    "14742227661052839317",
)
_LISTED = {
    EntityType.CARD.value: (frozenset(CARDS), "card number"),
    EntityType.IBAN.value: (frozenset(IBANS), "IBAN"),
    EntityType.RIB.value: (frozenset(RIBS), "RIB"),
}
_NOT_EXAMPLE = (
    "an e-mail must end in @example.com, @example.org or @example.net, so that it can't be a real one"
)
# A long number outside a card, IBAN or RIB mark: 13 digits or more, more than a phone has.
_LONG_NUMBER = re.compile(r"\d(?:[ .\-]?\d){12,}")
# (type, number, text): a numbered mark has no text in its key, an unnumbered one no number
Key = tuple[str, int | None, str]


class OutsideError(DatasetError):
    """A writer's file can't be read as conversations. The message names the block and the line."""


def _same(kind: str, text: str) -> str:
    """What two unnumbered marks of one type share when they are one entity: a name's normalized text; for
    the other types its letters and digits alone, as the metrics compare them (`22 123 456`, `22.123.456`).
    A country code still makes another entity: the writer gives both the same number."""
    return normalize(text) if kind in _NAMES else alnum(text)


def _word(value: str, pattern: str) -> str:
    """` 'value'` when it is one short word of `pattern`, else nothing: an error must not quote a message."""
    return f" {value!r}" if re.fullmatch(pattern, value) else ""


def _a_phone(text: str) -> bool:
    """Whether libphonenumber reads `text` as a valid number, Tunisian, French or international."""
    for region in PHONE_REGIONS:
        try:
            if phonenumbers.is_valid_number(phonenumbers.parse(text, region)):
                return True
        except phonenumbers.NumberParseException:
            continue
    return False


class _Block:
    """One conversation being read: where it is, its entities so far and the notes for the maintainer."""

    def __init__(self, where: str, notes: list[str]) -> None:
        self.where = where
        self.notes = notes
        self.entities: dict[Key, list[str]] = {}  # each key's spellings, in the order they come
        self.first_line: dict[Key, int] = {}

    def error(self, line: int, message: str) -> OutsideError:
        return OutsideError(f"{self.where}, line {line}: {message}")

    def _check(self, kind: str, text: str, number: str | None, raw_kind: str, line: int) -> None:
        if kind != NOT and kind not in TYPES:
            typed = _word(raw_kind, "[A-Za-z_]{1,20}")
            raise self.error(line, f"unknown type{typed} (use {', '.join(TYPES)} or {NOT})")
        if text != text.strip():
            raise self.error(line, "spaces go outside the brackets, not inside")
        if kind == NOT and number:
            raise self.error(line, f"{NOT} takes no number")
        if kind == EntityType.EMAIL.value and not _EXAMPLE_MAIL.fullmatch(text):
            raise self.error(line, _NOT_EXAMPLE)
        if kind in _LISTED and compact(text).upper() not in _LISTED[kind][0]:
            name = _LISTED[kind][1]
            raise self.error(line, f"not a {name} from the guide's list: copy one from it, digit for digit")
        if kind == EntityType.PHONE.value and not _a_phone(text):
            self.notes.append(
                f"{self.where}, line {line}: a PHONE that is no valid Tunisian, French or international "
                "number (random digits, or another country's way of writing one?)"
            )

    def unmark(self, raw: str, first_line: int) -> tuple[str, list[tuple[int, int, Key]], list[Distractor]]:
        """One message without its marks, its mentions as (start, end, entity key) and its distractors."""

        def line_of(index: int) -> int:
            return first_line + raw.count("\n", 0, index)

        def no_bracket(start: int, end: int) -> None:
            found = re.search(r"[\[\]]", raw[start:end])
            if found is not None:
                raise self.error(
                    line_of(start + found.start()),
                    "a square bracket that is no mark: a mark is `[text](TYPE)` on one line, with nothing "
                    "between `]` and `(`; write other brackets as ( )",
                )
            bare = _BARE_TYPE.search(raw, start, end)
            if bare is not None:
                raise self.error(
                    line_of(bare.start()),
                    "a type in round brackets with no mark before it: put square brackets around the text, "
                    "`[text](TYPE)`",
                )

        parts: list[str] = []
        mentions: list[tuple[int, int, Key]] = []
        distractors: list[Distractor] = []
        at = length = 0
        for m in _MARK.finditer(raw):
            no_bracket(at, m.start())
            line = line_of(m.start())
            text, kind, number = m[1].strip(_EDGE), m[2].upper(), m[3]
            if not text:
                raise self.error(line, "an empty mark")
            self._check(kind, text, number, m[2], line)
            parts.append(raw[at : m.start()])
            length += m.start() - at
            start, end = length, length + len(text)
            if kind == NOT:
                distractors.append(Distractor(start, end, text, "marked by the writer"))
            else:
                key: Key = (kind, int(number), "") if number else (kind, None, _same(kind, text))
                self.entities.setdefault(key, []).append(text)
                self.first_line.setdefault(key, line)
                mentions.append((start, end, key))
            parts.append(text)
            length = end
            at = m.end()
        no_bracket(at, len(raw))
        parts.append(raw[at:])
        unmarked = "".join(parts)
        for address in _ADDRESS.finditer(unmarked):
            if not _EXAMPLE_MAIL.fullmatch(address[0]):
                line = first_line + unmarked.count("\n", 0, address.start())
                raise self.error(line, _NOT_EXAMPLE)
        return unmarked, mentions, distractors

    def one_number_or_none(self) -> None:
        """Refuses text marked without a number that is also a spelling of a numbered entity of its type:
        the writer meant one entity, and two would be made."""
        numbered = {
            (kind, _same(kind, spelling))
            for (kind, number, _), spellings in self.entities.items()
            if number is not None
            for spelling in spellings
        }
        for key in self.entities:
            if key[1] is None and (key[0], key[2]) in numbered:  # both sides by `_same`
                raise self.error(
                    self.first_line[key],
                    "this text is marked with a number elsewhere in the conversation: give it that number "
                    "here too (or another one, if it is someone else)",
                )


def _conversation(
    lines: Sequence[tuple[int, str]], block: int, conv_id: str, notes: list[str]
) -> Conversation:
    reading = _Block(f"block {block}", notes)
    head, text = lines[0]
    lang = _LANG.fullmatch(text.strip().lstrip(_EDGE).lstrip())
    if lang is None:
        raise reading.error(head, "a conversation starts with its languages, as `lang: fr`")
    languages = tuple(part.strip() for part in lang[1].split(","))
    for language in languages:
        if language not in LANGUAGES:
            typed = _word(language, "[A-Za-z-]{1,12}")
            raise reading.error(head, f"unknown language{typed} (use {', '.join(sorted(LANGUAGES))})")
    messages: list[tuple[str, int, list[str]]] = []  # role, first line, its lines
    for number, line in lines[1:]:
        stripped = line.strip().lstrip(_EDGE).lstrip()
        if stripped.startswith(_ESCAPE):  # text, whatever it looks like
            line, role = line.replace(_ESCAPE, "", 1), None
        elif _LANG.fullmatch(stripped):
            raise reading.error(number, "a new conversation needs a line `---` before it")
        elif _DASHES.fullmatch(stripped):
            raise reading.error(number, "a line of dashes that isn't `---`")
        elif _OTHER_LABEL.fullmatch(stripped):
            raise reading.error(
                number,
                "a message starts with `me:` or `bot:`; if this line is text, put a backslash before it",
            )
        else:
            role = _ROLE.fullmatch(stripped)
        if role is not None:
            messages.append((_ROLES[role[1].lower()], number, [role[2]]))
        elif messages:
            messages[-1][2].append(line)
        elif stripped:
            raise reading.error(number, "write who speaks first, as `me:` or `bot:`")
    if not messages:
        raise reading.error(head, "no message")
    unmarked: list[tuple[str, str, list[tuple[int, int, Key]], list[Distractor]]] = []
    first_lines: list[int] = []
    for role, number, body in messages:
        joined = "\n".join(body)
        raw = joined.strip()
        if not raw:
            raise reading.error(number, "an empty message")
        first_line = number + joined[: len(joined) - len(joined.lstrip())].count("\n")
        unmarked.append((role, *reading.unmark(raw, first_line)))
        first_lines.append(first_line)
    reading.one_number_or_none()
    spellings = sorted({t for found in reading.entities.values() for t in found if len(t) >= 3}, key=len)
    again = re.compile("|".join(rf"(?<!\w){re.escape(t)}(?!\w)" for t in reversed(spellings)) or r"(?!)")
    for first_line, (_, turn_text, mentions, distractors) in zip(first_lines, unmarked, strict=True):
        unlabelled = list(turn_text)  # what no mention covers: a number marked `NOT` is still looked at
        for a, b, _ in mentions:
            unlabelled[a:b] = "\x00" * (b - a)
        for m in _LONG_NUMBER.finditer("".join(unlabelled)):
            line = first_line + turn_text.count("\n", 0, m.start())
            notes.append(
                f"{reading.where}, line {line}: a long number outside a CARD, IBAN or RIB mark: check that "
                "it is invented"
            )
        for offset in (m.start() for m in re.finditer(r"^[ \t]*#", turn_text, flags=re.MULTILINE)):
            if offset:  # not the message's own first line
                line = first_line + turn_text.count("\n", 0, offset)
                notes.append(
                    f"{reading.where}, line {line}: a line starting with # inside a message is kept as text "
                    "(a note to yourself goes before `lang:`)"
                )
        marked = [(a, b) for a, b, _ in mentions] + [(d.start, d.end) for d in distractors]
        lines_noted: set[int] = set()
        for m in again.finditer(turn_text):
            line = first_line + turn_text.count("\n", 0, m.start())
            if line not in lines_noted and not any(a < m.end() and m.start() < b for a, b in marked):
                lines_noted.add(line)
                notes.append(
                    f"{reading.where}, line {line}: a text marked elsewhere in this conversation is written "
                    "here without a mark (forgotten, or a name used as a word?)"
                )
    ids = {key: f"e{i}" for i, key in enumerate(reading.entities, 1)}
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
        for key, spellings in reading.entities.items()
    )
    conversation = Conversation(conv_id, languages, "handwritten", () if gold else ("no-pii",), gold, turns)
    try:  # the dataset's own rules (distinct languages, offsets…), with the place and without the text
        return parse_conversation(conversation.to_json(), reading.where)
    except DatasetError as exc:
        raise reading.error(head, str(exc).split(": ", 1)[-1]) from None


def parse(text: str, writer: str, notes: list[str] | None = None) -> list[Conversation]:
    """The conversations of one writer's file, with ids `outside-<writer>-0001`… `notes` receives what the
    maintainer should look at and that isn't an error."""
    if not _WRITER.fullmatch(writer):
        raise OutsideError("the writer code is 1 to 12 lowercase letters or digits, such as `w1`")
    notes = [] if notes is None else notes
    blocks: list[list[tuple[int, str]]] = [[]]
    for number, line in enumerate(re.split(r"\r\n|\r|\n", text.removeprefix("\ufeff")), 1):
        stripped = line.strip().lstrip(_EDGE).lstrip()
        if _SEPARATOR.fullmatch(stripped):
            blocks.append([])
        elif blocks[-1] or (stripped and not stripped.startswith("#")):
            blocks[-1].append((number, line))  # notes and blank lines before `lang:` are dropped
    conversations = [
        _conversation(lines, block, f"outside-{writer}-{block:04d}", notes)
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
    notes: list[str] = []
    try:
        conversations = parse(args.file.read_text(encoding="utf-8-sig"), args.writer, notes)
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
    for note in notes:
        print(f"note: {note}")
    if args.command == "convert":
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
