"""`python -m nona.bench.extraction`: the extraction task's commands (#155).

generate --set {dev,test} --seed N --count N --prefix xdev --out bench/data/extraction
    writes <out>/<set>.jsonl and <out>/<set>.gold.jsonl; never over a frozen test set.
export --split dev --systems identity,nona-ner,presidio-fr,llmguard --out DIR
    writes DIR/<system>.todo.jsonl: each system's requests still to answer, one agent per file (PROMPT.md).
import --split dev --system nona-ner --author NAME FILE...
    checks every fingerprint and merges the answers into answers/<split>/<system>.jsonl.
score --split dev [--systems ...] [--out results]
    scores what each system's user sees against the gold: results/extraction-<split>.json and a table.
The frozen test split needs --published for all three (#157).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nona.bench.answers import AnswersError, data_dir, load_answers, read_new, write_answers
from nona.bench.dataset import Conversation, DatasetError, dumps_jsonl, load_jsonl
from nona.bench.extraction.data import Gold, dumps_gold, generate_extraction, load_gold
from nona.bench.extraction.recorded import (
    DISPLAY,
    EXTRACTION_SYSTEMS,
    RAW,
    SYSTEMS_SCORED,
    answers_file,
    merge,
    to_do,
)
from nona.bench.extraction.requests import request_messages, shown
from nona.bench.extraction.score import Fields, bootstrap_loss, score_answer
from nona.bench.extraction.templates import EXTRACTION_DEV, EXTRACTION_TEST
from nona.bench.restoration import fingerprint

if TYPE_CHECKING:
    from nona.bench.systems import Builds

_SETS = {"dev": EXTRACTION_DEV, "test": EXTRACTION_TEST}
_DATA = Path("bench/data/extraction")
_SEED = 20261207  # the order each system's requests are exported in
_FIELDS = ("who", "when", "phone", "all")
_SPLIT = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")  # a split names files and folders: no separator, no dot


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.extraction", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate an extraction split and its gold")
    gen.add_argument("--set", choices=sorted(_SETS), required=True)
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--prefix", required=True, help="conversation id prefix, e.g. 'xdev' → xdev-0001")
    gen.add_argument("--out", type=Path, required=True, help="the folder to write into")
    export = sub.add_parser("export", help="write each system's requests still to answer")
    export.add_argument("--systems", default=",".join(SYSTEMS_SCORED))
    export.add_argument(
        "--out", type=Path, required=True, help="the folder to write <system>.todo.jsonl into"
    )
    export.add_argument("--seed", type=int, default=_SEED, help="the order the requests are written in")
    load = sub.add_parser("import", help="check one system's answer files and merge them into its answers")
    load.add_argument("files", nargs="+", type=Path)
    load.add_argument("--system", required=True)
    load.add_argument("--author", required=True)
    score = sub.add_parser("score", help="score each system's recorded answers and the utility loss")
    score.add_argument("--systems", default=",".join(SYSTEMS_SCORED))
    score.add_argument("--out", type=Path, default=Path("results"))
    for p in (export, load, score):
        p.add_argument("--split", default="dev")
        p.add_argument("--data", type=Path, default=_DATA)
        p.add_argument("--published", action="store_true", help="required for the frozen test split")
    return parser


def _write_both(files: Sequence[tuple[Path, str]]) -> None:
    """Both files or neither: each is written to a temporary name, then moved into place; if a move fails,
    the files already moved get their old contents back (or are removed if they didn't exist)."""
    old = {path: path.read_bytes() if path.is_file() else None for path, _ in files}
    temps = [(path.with_name(f".{path.name}.tmp"), path, text) for path, text in files]
    moved: list[Path] = []
    try:
        for tmp, _, text in temps:
            tmp.write_text(text, encoding="utf-8")
        for tmp, path, _ in temps:
            tmp.replace(path)
            moved.append(path)
    except OSError:
        for path in moved:
            before = old[path]
            if before is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(before)
        raise
    finally:
        for tmp, _, _ in temps:
            tmp.unlink(missing_ok=True)


def _refusal(paths: Sequence[Path], prefix: str) -> str | None:
    """Why `paths` mustn't be written: a frozen file, or a dataset that isn't this extraction split."""
    from nona.cli import is_frozen

    for path in paths:
        if path.is_file() and is_frozen(path):
            return f"{path} is frozen: generate somewhere else"
    conversations = paths[0]
    if conversations.is_file():
        ids = [c.id for c in load_jsonl(conversations)]
        if any(not i.startswith(f"{prefix}-") for i in ids):
            return f"{conversations} is not an extraction split ({prefix}-…): generate somewhere else"
    return None


def _generate(args: argparse.Namespace) -> int:
    out: Path = args.out
    conversations, golds = out / f"{args.set}.jsonl", out / f"{args.set}.gold.jsonl"
    try:
        refusal = _refusal([conversations, golds], args.prefix)
        if refusal is not None:
            print(f"error: {refusal}", file=sys.stderr)
            return 1
        pairs = generate_extraction(args.count, args.seed, args.prefix, _SETS[args.set])
        out.mkdir(parents=True, exist_ok=True)
        _write_both(
            [
                (conversations, dumps_jsonl([c for c, _ in pairs])),
                (golds, dumps_gold([g for _, g in pairs])),
            ]
        )
    except (OSError, ValueError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(pairs)} conversations to {conversations} and their gold to {golds}", file=sys.stderr)
    return 0


def _names(parser: argparse.ArgumentParser, value: str, *, one: bool = False) -> list[str]:
    names = list(dict.fromkeys(n.strip() for n in value.split(",") if n.strip()))
    if not names:
        parser.error(f"no system given; choose from: {', '.join(EXTRACTION_SYSTEMS)}")
    unknown = [n for n in names if n not in EXTRACTION_SYSTEMS]
    if unknown:
        parser.error(f"unknown system(s) {unknown}; choose from: {', '.join(EXTRACTION_SYSTEMS)}")
    if one and len(names) > 1:
        parser.error(f"import takes one system at a time, not {', '.join(names)}")
    return names


def _split_files(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[Path, Path]:
    """The split's conversations and gold; the parser refuses a frozen split without `--published`."""
    from nona.cli import FROZEN_MESSAGE, is_frozen

    data = data_dir(args.data, args.split)
    files = (data / f"{args.split}.jsonl", data / f"{args.split}.gold.jsonl")
    if not args.published and any(f.is_file() and is_frozen(f) for f in files):
        parser.error(FROZEN_MESSAGE)
    for f in files:
        if not f.is_file():
            raise DatasetError(f"no file at {f}")
    return files


def _export(args: argparse.Namespace, names: Sequence[str], conversations: Sequence[Conversation]) -> int:
    from nona.bench.systems import SYSTEMS, Builds

    data = data_dir(args.data, args.split)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    builds = Builds()
    for name in names:
        system = SYSTEMS[name](builds)
        answers = load_answers(answers_file(data, args.split, name))
        todo = to_do(system, conversations, answers, args.seed)
        del system  # a baseline can hold a model or a worker process: let it go before the next is built
        path = out / f"{name}.todo.jsonl"
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in todo), encoding="utf-8")
        print(f"{name}: {len(todo)} request(s) to answer, written to {path}", file=sys.stderr)
    return 0


def _import(args: argparse.Namespace, name: str, conversations: Sequence[Conversation]) -> int:
    from nona.bench.systems import SYSTEMS, Builds

    author = str(args.author).strip()
    if not author:
        raise AnswersError("--author must not be empty")
    new = read_new(args.files)
    path = answers_file(data_dir(args.data, args.split), args.split, name)
    system = SYSTEMS[name](Builds())
    merged = merge(system, conversations, load_answers(path), new, author)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_answers(path, merged)
    print(f"{name}: {len(new)} answer(s) imported, {len(merged)} in {path}", file=sys.stderr)
    return 0


def _tally(fields: Sequence[Fields]) -> dict[str, dict[str, Any]]:
    tally: dict[str, dict[str, Any]] = {}
    for field in _FIELDS:
        hits = sum(1 for f in fields if getattr(f, field))
        tally[field] = {"hits": hits, "total": len(fields), "rate": hits / len(fields)}
    return tally


def _scored(
    name: str,
    builds: Builds,
    conversations: Sequence[Conversation],
    gold: dict[str, Gold],
    data: Path,
    split: str,
) -> tuple[dict[str, Any], list[Fields]] | str:
    """The system's result and its fields in conversation order, or why it can't be scored."""
    from nona.bench.systems import SYSTEMS, Described

    system = SYSTEMS[name](builds)
    answers = load_answers(answers_file(data, split, name))
    missing: list[str] = []
    stale: list[str] = []
    fields: list[Fields] = []
    for conversation in conversations:
        answer = answers.get(conversation.id)
        if answer is None:
            missing.append(conversation.id)
        elif answer.fingerprint != fingerprint(request_messages(system, conversation)):
            stale.append(conversation.id)
        elif not missing and not stale:  # once one can't be scored, don't restore the rest
            fields.append(score_answer(gold[conversation.id], shown(system, conversation, answer.answer)))
    if missing or stale:
        why = [f"no answer for {', '.join(missing)}"] if missing else []
        why += [f"a stale answer for {', '.join(stale)}"] if stale else []
        return f"{name}: {'; '.join(why)}: export, answer and import them again"
    versions = dict(system.versions()) if isinstance(system, Described) else {}
    del system
    result = {
        "system": DISPLAY.get(name, name),
        "versions": dict(sorted(versions.items())),
        "authors": sorted({answers[c.id].author for c in conversations}),
        "answers_sha256": hashlib.sha256(answers_file(data, split, name).read_bytes()).hexdigest(),
        "fields": _tally(fields),
        "unparseable": sum(1 for f in fields if not f.parsed),
    }
    return result, fields


def _table(results: Sequence[dict[str, Any]]) -> str:
    def pct(rate: float) -> str:
        return f"{100 * rate:5.1f}"

    lines = [
        f"{'system':<12} {'who':>6} {'when':>6} {'phone':>6} {'all':>6}  {'loss (all) [95% CI]':<24} "
        "unparseable"
    ]
    for r in results:
        rates = " ".join(f"{pct(r['fields'][f]['rate']):>6}" for f in _FIELDS)
        loss = r.get("loss", {}).get("all")
        shown_loss = (
            ""
            if loss is None
            else f"{100 * loss['loss']:+.1f} [{100 * loss['low']:+.1f}, {100 * loss['high']:+.1f}]"
        )
        lines.append(f"{r['system']:<12} {rates}  {shown_loss:<24} {r['unparseable']}")
    lines.append("accuracy in %; loss = raw - system, in points, with a paired bootstrap 95% interval")
    return "\n".join(lines)


def _score(args: argparse.Namespace, names: Sequence[str], files: tuple[Path, Path]) -> int:
    from nona import __version__
    from nona.bench import runner
    from nona.bench.systems import Builds

    conversations = load_jsonl(files[0])
    gold = load_gold(files[1])
    if not conversations:
        raise DatasetError(f"{files[0]} holds no conversations")
    unmatched = sorted({c.id for c in conversations} ^ set(gold))
    if unmatched:
        raise DatasetError(f"{files[0]} and {files[1]} don't hold the same ids: {', '.join(unmatched[:10])}")
    names = [RAW, *(n for n in names if n != RAW)]  # every loss is from raw
    commit = runner.checkout_commit()  # before anything runs or is written (#152)
    builds = Builds()
    data = files[0].parent
    results: list[dict[str, Any]] = []
    raw: list[Fields] = []
    for name in names:
        scored = _scored(name, builds, conversations, gold, data, args.split)
        if isinstance(scored, str):
            print(f"error: {scored}", file=sys.stderr)
            return 1
        result, fields = scored
        if name == RAW:
            raw = fields
        else:
            result["loss"] = {}
            for field in _FIELDS:
                loss, low, high = bootstrap_loss(
                    [getattr(f, field) for f in raw], [getattr(f, field) for f in fields]
                )
                result["loss"][field] = {"loss": loss, "low": low, "high": high}
        results.append(result)
    written = {
        "task": "extraction",
        "split": args.split,
        "conversations": len(conversations),
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "commit": commit,
        "nona_version": __version__,
        "systems": results,
    }
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"extraction-{args.split}.json"
    path.write_text(json.dumps(written, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(_table(results))
    print(f"wrote {path}")
    return 0


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    from nona.bench.systems import BenchError
    from nona.models import ModelError

    if _SPLIT.fullmatch(args.split) is None:
        parser.error(f"--split {args.split[:40]!r} is not a split name: letters, digits, '_' and '-'")
    names = (
        _names(parser, args.system, one=True) if args.command == "import" else _names(parser, args.systems)
    )
    files = _split_files(parser, args)
    try:
        if args.command == "score":
            return _score(args, names, files)
        conversations = load_jsonl(files[0])
        if args.command == "export":
            return _export(args, names, conversations)
        return _import(args, names[0], conversations)
    except (BenchError, ModelError) as exc:
        raise AnswersError(str(exc)) from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "generate":
        return _generate(args)
    try:
        return _run(parser, args)
    except (AnswersError, DatasetError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
