"""`python -m nona.bench.extraction`: the extraction task's commands (#155).

generate --set {dev,test} --seed N --count N --prefix xdev --out bench/data/extraction
    writes <out>/<set>.jsonl and <out>/<set>.gold.jsonl; never over a frozen test set.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from nona.bench.dataset import DatasetError, dumps_jsonl, load_jsonl
from nona.bench.extraction.data import dumps_gold, generate_extraction
from nona.bench.extraction.templates import EXTRACTION_DEV, EXTRACTION_TEST

_SETS = {"dev": EXTRACTION_DEV, "test": EXTRACTION_TEST}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.extraction", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate an extraction split and its gold")
    gen.add_argument("--set", choices=sorted(_SETS), required=True)
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--prefix", required=True, help="conversation id prefix, e.g. 'xdev' → xdev-0001")
    gen.add_argument("--out", type=Path, required=True, help="the folder to write into")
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "generate":
        return _generate(args)
    raise AssertionError(args.command)  # pragma: no cover - argparse requires a known command


if __name__ == "__main__":
    raise SystemExit(main())
