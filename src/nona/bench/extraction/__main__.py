"""`python -m nona.bench.extraction`: the extraction task's commands (#155).

generate --set {dev,test} --seed N --count N --prefix xdev --out bench/data/extraction
    writes <out>/<set>.jsonl and <out>/<set>.gold.jsonl; never over a frozen test set.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from nona.bench.dataset import dumps_jsonl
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


def _generate(args: argparse.Namespace) -> int:
    from nona.cli import is_frozen

    out: Path = args.out
    conversations, golds = out / f"{args.set}.jsonl", out / f"{args.set}.gold.jsonl"
    if any(path.is_file() and is_frozen(path) for path in (conversations, golds)):
        print(f"error: {conversations} is frozen: generate somewhere else", file=sys.stderr)
        return 1
    pairs = generate_extraction(args.count, args.seed, args.prefix, _SETS[args.set])
    out.mkdir(parents=True, exist_ok=True)
    conversations.write_text(dumps_jsonl([c for c, _ in pairs]), encoding="utf-8")
    golds.write_text(dumps_gold([g for _, g in pairs]), encoding="utf-8")
    print(f"wrote {len(pairs)} conversations to {conversations} and their gold to {golds}", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "generate":
        return _generate(args)
    raise AssertionError(args.command)  # pragma: no cover - argparse requires a known command


if __name__ == "__main__":
    raise SystemExit(main())
