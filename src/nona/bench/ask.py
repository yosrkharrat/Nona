"""Have a model behind an OpenAI-compatible endpoint answer the requests `nona.bench.answers export` wrote,
for an answer set other than Claude's (#143). By default, a local Ollama.

Each request is sent as exported: the anonymized messages and nothing else, no instructions about
placeholders, at temperature 0 with a fixed seed and a token cap. Its output is the input of
`nona.bench.answers import --set <set>`. Answers cut by the cap are kept, and named on stderr. It is all or
nothing: one reply that can't be used stops the run and nothing is written. After a timeout or a server error,
run it again; an empty answer from a deterministic model comes back the same, so change the settings.

    python -m nona.bench.ask todo.jsonl --out answered.jsonl --model qwen2.5:0.5b
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:11434/v1"
DEFAULT_SEED = 20261205
DEFAULT_MAX_TOKENS = 400
TIMEOUT_S = 300.0  # a small model on a laptop CPU; one request at a time


class AskError(ValueError):
    """An input line or a reply that can't be used. The message names the line or the id, never an answer."""


def read_todo(path: Path) -> list[dict[str, Any]]:
    """The exported lines: each an object with a string `id` and `fingerprint` and a list of `messages`."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise AskError(f"{path}: can't be read ({type(exc).__name__})") from None
    items: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            item = json.loads(line)
        except ValueError:
            raise AskError(f"{where}: not JSON") from None
        if not isinstance(item, dict):
            raise AskError(f"{where}: not an object")
        for key in ("id", "fingerprint"):
            if not isinstance(item.get(key), str):  # pyright: ignore[reportUnknownMemberType]
                raise AskError(f"{where}: {key!r} is missing or not a string")
        if not isinstance(item.get("messages"), list):  # pyright: ignore[reportUnknownMemberType]
            raise AskError(f"{where}: 'messages' is missing or not a list")
        items.append(item)  # pyright: ignore[reportUnknownArgumentType]
    return items


def ask_one(
    client: httpx.Client, url: str, item: dict[str, Any], *, model: str, seed: int, max_tokens: int
) -> tuple[str, bool]:
    """The answer to `item`, and whether the token cap cut it."""
    body = {
        "model": model,
        "messages": item["messages"],
        "temperature": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    where = item["id"]
    try:
        response = client.post(f"{url.rstrip('/')}/chat/completions", json=body)
    except httpx.HTTPError as exc:
        raise AskError(f"{where}: no reply ({type(exc).__name__}: {exc})") from None
    if response.status_code != 200:
        raise AskError(f"{where}: HTTP {response.status_code}")
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise AskError(f"{where}: the reply is not a chat completion") from None
    if not isinstance(content, str) or not content.strip():
        raise AskError(f"{where}: the answer is empty")
    return content, choice.get("finish_reason") == "length"


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number, not {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {number}")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.ask", description=__doc__)
    parser.add_argument("todo", type=Path, help="the file `nona.bench.answers export` wrote")
    parser.add_argument("--out", type=Path, required=True, help="where to write the answers")
    parser.add_argument("--model", required=True, help="the model name the endpoint knows")
    parser.add_argument(
        "--url", default=DEFAULT_URL, help=f"OpenAI-compatible base URL (default: {DEFAULT_URL})"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"(default: {DEFAULT_SEED})")
    parser.add_argument(
        "--max-tokens", type=_positive, default=DEFAULT_MAX_TOKENS, help=f"(default: {DEFAULT_MAX_TOKENS})"
    )
    return parser


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if not args.out.parent.is_dir() or args.out.is_dir():  # before the first request: a run takes minutes
            raise AskError(f"can't write {args.out}: no such folder, or it is a folder")
        items = read_todo(args.todo)
        lines: list[str] = []
        cut: list[str] = []
        with httpx.Client(transport=transport, timeout=TIMEOUT_S) as client:
            for item in items:
                text, capped = ask_one(
                    client, args.url, item, model=args.model, seed=args.seed, max_tokens=args.max_tokens
                )
                lines.append(
                    json.dumps(
                        {"id": item["id"], "fingerprint": item["fingerprint"], "answer": text},
                        ensure_ascii=False,
                    )
                )
                if capped:
                    cut.append(item["id"])
        args.out.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    except (AskError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    note = f"; {len(cut)} cut by the token cap: {', '.join(cut)}" if cut else ""
    print(f"{len(lines)} answer(s) written to {args.out}{note}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
