"""`python -m nona.bench.load`: the k6 load test (NFR-15, #164; load/README.md).

    python -m nona.bench.load                      # direct, nona, nona-ner x 1, 8, 32 clients
    python -m nona.bench.load --smoke              # direct, nona x 1 client, 2 chats; exit 1 on any error

Writes results/load-<date>.json (load-smoke-<date>.json) and prints a table.
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
import tempfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from nona.bench.load import LoadError
from nona.bench.load.chats import DEFAULT_SEED, build_chats
from nona.bench.load.k6 import ensure_k6, k6_version, read_pin
from nona.bench.load.results import format_table, provenance, write
from nona.bench.load.run import CLIENTS, TARGETS, measure

DEFAULT_CHATS = 64
SMOKE_CHATS = 2


def _names(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _counts(value: str) -> list[int]:
    try:
        return [int(v) for v in _names(value)]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of numbers: {value!r}") from None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m nona.bench.load", description="The k6 load test (NFR-15)."
    )
    parser.add_argument("--chats", type=int, default=None, help=f"chats per run (default {DEFAULT_CHATS})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"default {DEFAULT_SEED}")
    parser.add_argument("--targets", type=_names, default=None, help=f"default {','.join(TARGETS)}")
    parser.add_argument("--clients", type=_counts, default=None, help="default 1,8,32")
    parser.add_argument("--k6", type=Path, default=None, help="a k6 binary of your own (no checksum check)")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    parser.add_argument(
        "--smoke", action="store_true", help="2 chats, 1 client, direct and nona; fail on errors"
    )
    args = parser.parse_args(argv)
    if args.smoke:
        args.chats = args.chats or SMOKE_CHATS
        args.clients = args.clients or [1]
        args.targets = args.targets or ["direct", "nona"]
    args.chats = args.chats or DEFAULT_CHATS
    args.clients = args.clients or list(CLIENTS)
    args.targets = args.targets or list(TARGETS)
    unknown = [t for t in args.targets if t not in TARGETS]
    if unknown:
        parser.error(f"unknown targets {unknown}; choose from {', '.join(TARGETS)}")
    if "direct" not in args.targets:
        parser.error("--targets must include direct: overhead is measured against it")
    if any(n < 1 for n in args.clients):
        parser.error("--clients must be at least 1")
    if args.chats < 1 or any(args.chats % n for n in args.clients):
        parser.error(f"--chats {args.chats} must be a positive multiple of every client count {args.clients}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    workdir = Path(tempfile.mkdtemp(prefix="nona-load-"))
    keep = True
    try:
        built = build_chats(args.chats + 1, args.seed)  # the last chat is the warm-up, never measured
        run_chats, warmup = built.chats[:-1], built.chats[-1]
        binary = args.k6 if args.k6 is not None else ensure_k6(read_pin())
        version = k6_version(binary)
        print(f"{version}; {args.chats} chats x {len(run_chats[0])} user messages; work files in {workdir}")
        results = measure(run_chats, warmup, args.targets, args.clients, binary, workdir)
        measured = dataclasses.replace(built, chats=run_chats)  # what was measured, not the warm-up
        meta = provenance(version, args.k6 is None, measured, args.seed, args.targets)
        meta["smoke"] = args.smoke
        path = write(results, meta, args.out, date.today())
        print(format_table(results))
        print(f"wrote {path}")
        if args.smoke and any(sum(r.measured.errors.values()) for r in results):
            print("error: the smoke run had failed requests", file=sys.stderr)
            return 1  # the work files stay: their logs say why
        keep = False
        return 0
    except LoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if keep:
            print(f"logs kept in {workdir}", file=sys.stderr)
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
