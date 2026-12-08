"""The recorded answers the restore pass replays (#132, spec §6.1): one per dev conversation, to its last
request that ends with a user turn. Each line is a JSON object with `id`, `fingerprint` (of the messages the
upstream received), `system`, `answer` and `author`, sorted by `id`.

The default set, written by Claude, is `<data>/answers/<split>.jsonl`; another set, such as one written by a
small local model (#143), is `<data>/answers/<set>/<split>.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nona.bench.dataset import Conversation, DatasetError, load_jsonl
from nona.bench.restoration import DEFAULT_SET as DEFAULT_SET
from nona.bench.restoration import Exchanger, fingerprint, last_request

RECORDED_SYSTEM = "nona-ner"
# One folder name: no separator, never `.` or `..`, no trailing `.` (Windows drops it). Windows device names
# (`con`, `nul`…) aren't refused: nobody names an answer set that way. A name ending `.jsonl` or `.md` would
# sit beside the default set's files (`dev.jsonl`, `PROMPT.md` on a case-insensitive disk), so it is refused.
_SET_NAME = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9_-])?")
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


def check_set(name: str) -> str:
    """`name` if it can name an answer set: lowercase letters, digits, `.`, `_` and `-`, starting with a
    letter or a digit, not ending with `.`, `.jsonl` or `.md`, at most 64 characters."""
    if _SET_NAME.fullmatch(name) is None or name.endswith((".jsonl", ".md")):
        raise AnswersError(
            f"{name[:40]!r} can't name an answer set: use lowercase letters, digits, '.', '_' and '-', "
            "starting with a letter or a digit, not ending with '.', '.jsonl' or '.md', at most 64 characters"
        )
    return name


def answers_path(data: Path, split: str, answer_set: str = DEFAULT_SET) -> Path:
    if check_set(answer_set) == DEFAULT_SET:
        return data / "answers" / f"{split}.jsonl"
    return data / "answers" / answer_set / f"{split}.jsonl"


def load_answers(path: Path) -> dict[str, Answer]:
    """The answers by conversation id; `{}` when the file doesn't exist. Blank lines are skipped."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError:
        raise AnswersError(f"{path}: not UTF-8") from None
    answers: dict[str, Answer] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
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


def to_answer(
    system: Exchanger, conversations: Sequence[Conversation], answers: Mapping[str, Answer]
) -> list[dict[str, Any]]:
    """The requests still to answer, in dataset order: `{"id", "fingerprint", "messages"}` for each
    conversation with a last request and no answer whose fingerprint matches what `system` sends upstream."""
    todo: list[dict[str, Any]] = []
    for conversation in conversations:
        request = last_request(conversation)
        if request is None:
            continue
        messages = system.exchange(request).messages
        digest = fingerprint(messages)
        current = answers.get(conversation.id)
        if current is not None and current.fingerprint == digest:
            continue
        todo.append({"id": conversation.id, "fingerprint": digest, "messages": messages})
    return todo


def merge(
    system: Exchanger,
    conversations: Sequence[Conversation],
    answers: Mapping[str, Answer],
    new: Sequence[Mapping[str, Any]],
    author: str,
) -> dict[str, Answer]:
    """`answers` with `new` merged in (a new line replaces an older answer). All or nothing: `AnswersError`
    names every bad id, never an answer's text."""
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
        request = last_request(by_id[key]) if key in by_id else None
        if key not in by_id:
            bad.append(f"{key[:40]!r}: unknown id")
        elif request is None:
            bad.append(f"{key}: no request to answer")
        elif key in seen:
            bad.append(f"{key}: given twice")
        elif not isinstance(text, str) or not text.strip():
            bad.append(f"{key}: the answer is not a non-empty string")
        elif item.get("fingerprint") != fingerprint(system.exchange(request).messages):
            bad.append(f"{key}: the fingerprint is not the current one")
        else:
            merged[key] = Answer(key, str(item["fingerprint"]), RECORDED_SYSTEM, text, author)
        seen.add(key)
    if bad:
        raise AnswersError("; ".join(bad))
    return merged


def write_answers(path: Path, answers: Mapping[str, Answer]) -> None:
    """Sorted by id, keys in the file's order, written to a temporary file then moved over `path`."""
    lines = (
        json.dumps({k: getattr(a, k) for k in _KEYS}, ensure_ascii=False) + "\n"
        for _, a in sorted(answers.items())
    )
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text("".join(lines), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _recording_system() -> Exchanger:
    from nona.bench.systems import Builds
    from nona.bench.systems.proxy import ProxySystem

    return ProxySystem(Builds().loaded("required"), name=RECORDED_SYSTEM)


def read_new(files: Sequence[Path]) -> list[dict[str, Any]]:
    """Each non-blank line of `files` as a JSON object; `AnswersError` names the file and line, not text."""
    new: list[dict[str, Any]] = []
    for file in files:
        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AnswersError(f"{file}: can't be read ({type(exc).__name__})") from None
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                raise AnswersError(f"{file}:{number}: not JSON") from None
            if not isinstance(item, dict):
                raise AnswersError(f"{file}:{number}: not an object")
            new.append(item)  # pyright: ignore[reportUnknownArgumentType]
    return new


def data_dir(data: Path, split: str) -> Path:
    """`data`, or the same relative folder in this checkout when `data` has no `<split>.jsonl`."""
    if not (data / f"{split}.jsonl").is_file() and not data.is_absolute():
        from nona.bench.runner import REPO_ROOT

        if (REPO_ROOT / "pyproject.toml").is_file() and (REPO_ROOT / data / f"{split}.jsonl").is_file():
            return REPO_ROOT / data  # run from anywhere inside a checkout
    return data


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.answers", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="write the anonymized requests that still need an answer")
    export.add_argument("--out", type=Path, required=True)
    load = sub.add_parser("import", help="check answer files and merge them into the answers file")
    load.add_argument("files", nargs="+", type=Path)
    load.add_argument("--author", required=True)
    for p in (export, load):
        p.add_argument("--split", default="dev")
        p.add_argument("--set", default=DEFAULT_SET, help="answer set (default: Claude's, the default set)")
        p.add_argument("--data", type=Path, default=Path("bench/data"))
        p.add_argument(
            "--published", action="store_true", help="required for the frozen split: S7's published run"
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (AnswersError, DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    from nona.bench.systems import BenchError
    from nona.cli import is_frozen
    from nona.models import ModelError

    data = data_dir(args.data, args.split)
    dataset = data / f"{args.split}.jsonl"
    if not dataset.is_file():
        raise AnswersError(f"no dataset file at {dataset}")
    if (
        is_frozen(dataset) and not args.published
    ):  # nona-ner would run on it and write its payloads (spec 6.4)
        raise AnswersError(
            f"the {args.split} split is frozen: its answers wait for S7's published run, "
            "so none are exported or imported before (--published, for that run only)"
        )
    path = answers_path(data, args.split, args.set)
    new: list[dict[str, Any]] = []
    author = ""
    if args.command == "import":
        author = str(args.author).strip()
        if not author:
            raise AnswersError("--author must not be empty")
        new = read_new(args.files)
    elif not args.out.parent.is_dir():
        raise AnswersError(f"no folder {args.out.parent}")
    conversations = load_jsonl(dataset)
    answers = load_answers(path)
    try:
        system = _recording_system()
        if args.command == "export":
            todo = to_answer(system, conversations, answers)
            lines = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in todo)
            args.out.write_text(lines, encoding="utf-8")
            print(f"{len(todo)} request(s) to answer, written to {args.out}", file=sys.stderr)
        else:
            merged = merge(system, conversations, answers, new, author)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_answers(path, merged)
            print(f"{len(new)} answer(s) imported, {len(merged)} in {path}", file=sys.stderr)
    except (BenchError, ModelError) as exc:
        raise AnswersError(str(exc)) from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
