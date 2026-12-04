"""The recorded answers the restore pass replays (#132, spec §6.1): one per dev conversation, to its last
request that ends with a user turn, in `<data>/answers/<split>.jsonl`. Each line is a JSON object with `id`,
`fingerprint` (of the messages the upstream received), `system`, `answer` and `author`, sorted by `id`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_KEYS = ("id", "fingerprint", "system", "answer", "author")


@dataclass(frozen=True, slots=True)
class Answer:
    id: str
    fingerprint: str
    system: str
    answer: str
    author: str


class AnswersError(ValueError):
    """An answers file that can't be read. The message names the file and the line, never an answer."""


def answers_path(data: Path, split: str) -> Path:
    return data / "answers" / f"{split}.jsonl"


def load_answers(path: Path) -> dict[str, Answer]:
    """The answers by conversation id; `{}` when the file doesn't exist."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError:
        raise AnswersError(f"{path}: not UTF-8") from None
    answers: dict[str, Answer] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        where = f"{path}:{number}"
        try:
            item = json.loads(line)
        except ValueError:
            raise AnswersError(f"{where}: not JSON") from None
        if not isinstance(item, dict):
            raise AnswersError(f"{where}: not an object")
        for key in _KEYS:
            if not isinstance(item.get(key), str):  # pyright: ignore[reportUnknownMemberType]
                raise AnswersError(f"{where}: {key!r} is missing or not a string")
        answer = Answer(*(str(item[key]) for key in _KEYS))  # pyright: ignore[reportUnknownArgumentType]
        if answer.id in answers:
            raise AnswersError(f"{where}: a second answer for {answer.id}")
        answers[answer.id] = answer
    return answers
