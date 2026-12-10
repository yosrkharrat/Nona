"""The image's "as shipped" check (S8 spec §5.2): does a dev run give the committed reference's counts?

The published numbers were measured on a Mac. The release image runs the same pinned model on Linux CPU torch,
where kernels differ; a score right at the threshold could flip. The image check runs `nona bench --split dev
--systems nona-ner` inside the image and compares it here with `results/reference/`, made once on the Mac.

Compared: the dataset's digest, the summary's leak and over-masking counts, and each gold mention's outcome
and placeholder. Provenance (commit, Python, package versions) is expected to differ and is not compared.
`test` is never involved.

`python -m nona.bench.reference --reference results/reference --run <out>` prints each difference and exits 1,
or prints "same" and exits 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeAlias

DEFAULT_NAME = "dev-nona-ner"

# (label, path into the summary) of each count compared
COUNTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("leaked mentions", ("leak_rate", "hits")),
    ("partly leaked mentions", ("partial_leak_rate", "hits")),
    ("held-out names leaked", ("held_out_person_leak_rate", "hits")),
    ("over-masked tokens", ("over_masking", "tokens", "hits")),
    ("over-masked distractors", ("over_masking", "distractors", "hits")),
)
KEY_FIELDS = ("conversation", "turn", "role", "entity", "type", "text")

MentionKey: TypeAlias = tuple[Any, ...]
Outcome: TypeAlias = tuple[str, "str | None"]


class ReferenceCheckError(Exception):
    """A results file is missing, unreadable, malformed, or lacks a compared field."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReferenceCheckError(f"can't read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ReferenceCheckError(f"{path}: not a results summary")
    return data  # pyright: ignore[reportUnknownVariableType]


def _read_mentions(path: Path) -> Counter[tuple[MentionKey, Outcome]]:
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as exc:
        raise ReferenceCheckError(f"can't read {path}: {exc}") from None
    mentions: Counter[tuple[MentionKey, Outcome]] = Counter()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            key = tuple(row[f] for f in KEY_FIELDS)
            outcome, placeholder = row["outcome"], row["placeholder"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ReferenceCheckError(f"{path}: line {number}: malformed mention line ({exc})") from None
        scalars = all(isinstance(v, str | int) and not isinstance(v, bool) for v in key)
        if not scalars or not isinstance(outcome, str) or not isinstance(placeholder, str | None):
            raise ReferenceCheckError(f"{path}: line {number}: malformed mention line (field types)")
        mentions[key, (outcome, placeholder)] += 1
    return mentions


def _count(summary: dict[str, Any], path: tuple[str, ...], where: Path) -> object:
    """The value at `path`; a missing one is an error, never a silent match of two `None`s."""
    value: object = summary
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise ReferenceCheckError(f"{where}: no {'.'.join(path)} in the summary")
        value = value[part]  # pyright: ignore[reportUnknownVariableType]
    return value


def _label(key: MentionKey) -> str:
    conversation, turn, _role, _entity, type_, text = key
    return f"{conversation} turn {turn} {type_} {text!r}"


def _order(value: Outcome) -> tuple[str, str]:
    """Sort key: a mention without a placeholder (`None`) sorts first."""
    return value[0], value[1] or ""


def _outcome(value: Outcome) -> str:
    outcome, placeholder = value
    return f"{outcome} ({placeholder})" if placeholder else outcome


def compare(reference_dir: Path, run_dir: Path, name: str = DEFAULT_NAME) -> list[str]:
    """Each difference between the reference and the run, as one line; empty when they agree."""
    ref_path, run_path = reference_dir / f"{name}.json", run_dir / f"{name}.json"
    reference, run = _read_json(ref_path), _read_json(run_path)
    ref_digest = _count(reference, ("dataset", "sha256"), ref_path)
    run_digest = _count(run, ("dataset", "sha256"), run_path)
    if ref_digest != run_digest:
        return [f"dataset differs: reference {ref_digest}, run {run_digest}; nothing else compared"]

    differences: list[str] = []
    for label, path in COUNTS:
        before, after = _count(reference, path, ref_path), _count(run, path, run_path)
        if before != after:
            differences.append(f"{label}: {before} → {after}")

    ref_mentions = _read_mentions(reference_dir / f"{name}.outcomes.jsonl")
    run_mentions = _read_mentions(run_dir / "raw" / f"{name}.jsonl")
    only_ref = ref_mentions - run_mentions
    only_run = run_mentions - ref_mentions
    keys = sorted({key for key, _ in only_ref} | {key for key, _ in only_run}, key=repr)
    for key in keys:
        before = sorted((v for (k, v), n in only_ref.items() if k == key for _ in range(n)), key=_order)
        after = sorted((v for (k, v), n in only_run.items() if k == key for _ in range(n)), key=_order)
        for old, new in zip(before, after, strict=False):
            differences.append(f"{_label(key)}: {_outcome(old)} → {_outcome(new)}")
        differences += [f"{_label(key)}: missing from the run" for _ in before[len(after) :]]
        differences += [f"{_label(key)}: extra in the run" for _ in after[len(before) :]]
    return differences


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.reference", description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="folder with the committed reference")
    parser.add_argument("--run", type=Path, required=True, help="the `nona bench --out` folder of the run")
    parser.add_argument("--name", default=DEFAULT_NAME, help=f"results stem (default: {DEFAULT_NAME})")
    args = parser.parse_args(argv)
    try:
        differences = compare(args.reference, args.run, args.name)
    except ReferenceCheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not differences:
        print(f"same: {args.name} gives the reference's counts and outcomes")
        return 0
    print(f"{len(differences)} difference(s) from the reference:")
    for line in differences:
        print(f"  {line}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
