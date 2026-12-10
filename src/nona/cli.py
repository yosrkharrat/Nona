"""Command-line entry point (`nona`).

Subcommands from docs/design/02-api.md section 4 (`serve`, `scan`, `bench`, `models pull`) are added
in the milestone that implements them, so the CLI never advertises something that does not work.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from nona import __version__

if TYPE_CHECKING:
    from nona.config import Loaded

# Frozen at the end of S4 (05 §1, #75): never used for tuning, run once for the release table (06 §1, NFR-11).
# A guard against accidents, not against someone set on it: see `is_frozen`.
FROZEN_SPLIT = "test"
FROZEN_MESSAGE = (
    f"the {FROZEN_SPLIT} split is frozen: it is never used for tuning (05 §1). Tune on dev; pass "
    "--published only for the run that gives the published numbers"
)
FROZEN_HASH = Path(__file__).resolve().parents[2] / "bench" / "data" / f"{FROZEN_SPLIT}.sha256"
# The extraction task's test pair (#159), frozen the same way.
FROZEN_EXTRACTION_HASH = FROZEN_HASH.parent / "extraction" / FROZEN_HASH.name


def _hash_files(path: Path) -> list[tuple[str, str]]:
    """(digest, file name) for each `shasum -a 256` line, text or binary mode (`*name`); `[]` if the file
    can't be read. One file may freeze several (the extraction split's conversations and gold, #155)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    listed: list[tuple[str, str]] = []
    for line in text.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and re.fullmatch(r"[0-9a-fA-F]{64}", fields[0]):
            listed.append((fields[0].lower(), Path(fields[1].strip().removeprefix("*")).name))
    return listed


def is_frozen(dataset: Path) -> bool:
    """`dataset` is a frozen file: one a `test.sha256` beside it names, whatever its bytes (edited before the
    hash is, or `--split ./test`, `--split Test` on a case-insensitive disk, any install, through a symlink),
    or a copy elsewhere with the bytes of one listed there, in `FROZEN_HASH` or in `FROZEN_EXTRACTION_HASH`
    (in a checkout). So a folder of one's own with a `test.sha256` naming its `test.jsonl` counts as frozen
    too; without one, it doesn't.
    Raises `OSError` if `dataset` can't be read."""
    real = dataset.resolve()
    beside = _hash_files(real.parent / FROZEN_HASH.name)
    if any(name.casefold() == real.name.casefold() for _, name in beside):
        return True
    listed = [*beside, *_hash_files(FROZEN_HASH), *_hash_files(FROZEN_EXTRACTION_HASH)]
    digests = {digest for digest, _ in listed}
    return bool(digests) and hashlib.sha256(dataset.read_bytes()).hexdigest() in digests


def _port(value: str) -> int:
    if not value.isdigit() or not 1 <= int(value) <= 65535:
        raise argparse.ArgumentTypeError("a port is 1 to 65535")
    return int(value)


def _upstream(value: str) -> str:
    from nona.config import URL

    if not URL.fullmatch(value):
        raise argparse.ArgumentTypeError("must be an http:// or https:// URL")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nona",
        description="Pseudonymize personal data before it reaches an LLM, and restore it in the answer.",
    )
    parser.add_argument("--version", action="version", version=f"nona {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    bench = commands.add_parser("bench", help="measure leak and over-masking rates on the benchmark dataset")
    bench.add_argument(
        "--systems", default="identity", help="comma-separated systems to run (default: identity)"
    )
    bench.add_argument("--split", default="dev", help="dataset split, read from <data>/<split>.jsonl")
    bench.add_argument(
        "--published",
        action="store_true",
        help=f"required for the frozen split ({FROZEN_SPLIT}): this run gives the published numbers",
    )
    bench.add_argument(
        "--answers",
        type=_answer_set,
        default=None,
        help="answer set the systems on the wire replay (default: Claude's, in <data>/answers/<split>.jsonl; "
        "another set is read from <data>/answers/<set>/<split>.jsonl)",
    )
    bench.add_argument("--data", type=Path, default=Path("bench/data"), help="dataset directory")
    bench.add_argument("--out", type=Path, default=Path("results"), help="output directory")

    serve = commands.add_parser("serve", help="run the proxy (02 §1); loads the NER model first")
    serve.add_argument(
        "--config", type=Path, default=None, help="nona.yaml to read (default: none, defaults)"
    )
    serve.add_argument("--port", type=_port, default=None, help="port (default: server.port, 8787)")
    serve.add_argument(
        "--upstream", type=_upstream, default=None, help="upstream base URL (upstream.base_url)"
    )

    scan = commands.add_parser("scan", help="anonymize a file (or - for stdin) and print the result")
    scan.add_argument("file", help="UTF-8 text file, or - for stdin")
    scan.add_argument("--config", type=Path, default=None, help="nona.yaml to read (default: none, defaults)")
    scan.add_argument("--format", choices=("text", "json"), default="text", help="output (default: text)")

    models = commands.add_parser("models", help="manage the NER model (needs the `ner` extra)")
    models_commands = models.add_subparsers(dest="models_command", metavar="<action>", required=True)
    pull = models_commands.add_parser(
        "pull", help="download the pinned NER model (the only command that fetches weights, NFR-3)"
    )
    pull.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="models folder (default: $NONA_MODELS_DIR or ~/.cache/nona/models)",
    )
    return parser


def _answer_set(value: str) -> str:
    from nona.bench.answers import AnswersError, check_set

    try:
        return check_set(value)
    except AnswersError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def shell_quote(value: str, *, windows: bool = os.name == "nt") -> str:
    """Quote a value for the user's shell: double quotes on Windows (cmd keeps single ones as part of the
    value), POSIX quoting elsewhere."""
    return f'"{value}"' if windows else shlex.quote(value)


def _models_pull(args: argparse.Namespace) -> int:
    from nona.models import GLINER, ModelError, models_dir, pull

    root = args.dir or models_dir()
    print(f"pulling {GLINER.repo}@{GLINER.revision[:12]} into {root} (about 1.2 GB)")
    try:
        folder = pull(root)
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"ok: {folder}")
    if root.resolve() != models_dir().resolve():
        # Loading (`nona bench --systems nona-ner`, the proxy) looks in $NONA_MODELS_DIR or the default.
        print(f"to use it, set NONA_MODELS_DIR={shell_quote(str(root.resolve()))}")
    return 0


def _bench(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    from nona.bench.answers import DEFAULT_SET, Answer, AnswersError, answers_path, load_answers
    from nona.bench.dataset import DatasetError
    from nona.bench.restoration import Exchanger
    from nona.bench.runner import format_table, mismatch_line, run, write_outputs
    from nona.bench.systems import SYSTEMS, BenchError, Builds

    names = [s.strip() for s in str(args.systems).split(",") if s.strip()]
    unknown = [n for n in names if n not in SYSTEMS]
    if not names or unknown:
        parser.error(f"unknown system(s) {unknown or names}; choose from: {', '.join(sorted(SYSTEMS))}")
    dataset: Path = args.data / f"{args.split}.jsonl"
    if not dataset.is_file() and not args.data.is_absolute():
        from nona.bench.runner import REPO_ROOT

        if (REPO_ROOT / "pyproject.toml").is_file() and (REPO_ROOT / dataset).is_file():
            dataset = REPO_ROOT / dataset  # run from anywhere inside a checkout
    if not dataset.is_file():
        print(f"error: no dataset file at {dataset}", file=sys.stderr)
        return 1
    try:
        frozen = not args.published and is_frozen(dataset)
    except OSError as exc:
        print(f"error: can't read {dataset}: {exc}", file=sys.stderr)
        return 1
    if frozen:
        parser.error(FROZEN_MESSAGE)
    answer_set: str = args.answers or DEFAULT_SET
    # beside the dataset file actually read, so a run from elsewhere in a checkout finds them
    answers_file = answers_path(dataset.parent, dataset.stem, answer_set)
    from nona.bench import runner
    from nona.models import ModelError

    commit = runner.checkout_commit()  # before anything runs or is written (#152)
    builds = Builds()  # one model load for nona-ner and nona-ner-lib
    answers: dict[str, Answer] | None = None  # loaded the first time a system on the wire needs them
    mismatched = False
    for i, name in enumerate(names):
        try:
            system = SYSTEMS[name](builds)
        except (BenchError, DatasetError, ModelError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if answers is None and isinstance(system, Exchanger):
            if answer_set != DEFAULT_SET and not answers_file.is_file():
                # A missing default set is "no answers"; a named one is a typo or not recorded for this split.
                print(
                    f"error: the answer set {answer_set!r} has no answers for {args.split}: {answers_file}",
                    file=sys.stderr,
                )
                return 1
            try:
                answers = load_answers(answers_file)
            except (AnswersError, OSError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
        try:
            result = run(system, args.split, dataset, answers, answer_set, commit)
        except (BenchError, DatasetError, ModelError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        del system  # a baseline can hold a model or a worker process: let it go before the next is built
        if i:
            print()
        print(format_table(result))
        try:
            print(f"wrote {write_outputs(result, args.out)}")
        except OSError as exc:
            print(f"error: can't write results to {args.out}: {exc}", file=sys.stderr)
            return 1
        if result.restoration is not None and result.restoration.mismatches:
            # A bug in the stream restorer: loud, and the exit code says so once every system ran.
            print(f"error: {result.system}: {mismatch_line(result.restoration)}", file=sys.stderr)
            mismatched = True
    return 1 if mismatched else 0


def _load(path: Path | None, *, serving: bool = False) -> Loaded | int:
    """The config made ready, or the exit code after saying why not: 2 for the config, 1 for the model. The
    file loaded is named on stderr (02 §5), whatever `logging.level` says."""
    from nona.config import ConfigError, build, check_serving, load_config
    from nona.models import ModelError

    try:
        config = load_config(path)
        if serving:
            check_serving(config)  # before the model: a config error shouldn't wait for it
        print(f"config: {path.resolve() if path is not None else 'defaults'}", file=sys.stderr)
        return build(config, path)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ModelError as exc:
        print(
            f"error: {exc}\n(or set `detection.ner: disabled` in the config to run without it)",
            file=sys.stderr,
        )
        return 1


def _serve(args: argparse.Namespace) -> int:
    import dataclasses

    from nona.core.pipeline import DetectorError
    from nona.serve import run

    loaded = _load(args.config, serving=True)
    if isinstance(loaded, int):
        return loaded
    if args.upstream is not None:
        settings = dataclasses.replace(loaded.settings, upstream_base_url=args.upstream)
        loaded = dataclasses.replace(loaded, settings=settings)
    if not loaded.ner:
        print(
            "warning: detection.ner is disabled: names are found without the model "
            "(dev leak rate 30.5% without it, 4.1% with it)",
            file=sys.stderr,
        )
    server = loaded.config.server
    try:
        run(loaded, host=server.host, port=args.port or server.port)
    except DetectorError as exc:  # the warm-up (#187): names the recognizer only, never the text
        hint = (
            "\n(or set `detection.ner: disabled` in the config to run without it)"
            if exc.detector == "ner"
            else ""
        )
        print(f"error: {exc}; the port wasn't opened{hint}", file=sys.stderr)
        return 1
    return 0


def _scan(args: argparse.Namespace) -> int:
    import json

    from nona.core.pipeline import DetectorError
    from nona.proxy.inspect import entity_items

    try:
        raw = sys.stdin.buffer.read() if args.file == "-" else Path(args.file).read_bytes()
        text = raw.decode("utf-8")
    except OSError as exc:
        print(f"error: can't read {args.file}: {exc.strerror or type(exc).__name__}", file=sys.stderr)
        return 1
    except UnicodeDecodeError:
        print(f"error: {args.file} is not UTF-8 text", file=sys.stderr)
        return 1
    loaded = _load(args.config)
    if isinstance(loaded, int):
        return loaded
    try:
        result = loaded.profiles["default"].anonymize(text)
    except DetectorError as exc:  # names the recognizer only, never the text
        print(f"error: {exc}; nothing was printed", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps({"text": result.text, "entities": entity_items(result, text)}, ensure_ascii=False))
    else:
        sys.stdout.write(result.text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "bench":
        return _bench(parser, args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "scan":
        return _scan(args)
    if args.command == "models":
        return _models_pull(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
