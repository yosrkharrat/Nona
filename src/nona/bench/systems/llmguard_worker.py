"""The LLM Guard worker (#146). It runs in LLM Guard's own environment (`bench/llmguard/README.md`), never in
Nona's: it imports nothing from `nona`, and `nona bench` starts it as `python -I <this file>`.

Protocol, one JSON object per line, UTF-8:
- on start, `{"ready": true, "versions": {...}}` (what it runs: its Python, the packages, the model revision,
  #152), or `{"error": "<type>: <message>"}` and exit 1;
- then, for each `{"id": ..., "turns": [...]}` read, `{"payloads": [...]}` (one per turn, in order) or
  `{"error": "<exception type>"}`, never a turn's text. A request may carry `"reply"`, a model's answer: the
  reply then has `"restored"` too, the answer through LLM Guard's `Deanonymize` with this conversation's vault
  (#157).

LLM Guard's `Anonymize` scanner with its default settings, one Vault emptied before each conversation:
placeholders are numbered per conversation, and turn `i`'s payload depends on turns `0..i` only (ADR-0004).

`--fetch` downloads the scanner's model at the revision LLM Guard pins, safetensors only, into the Hugging
Face cache. Serving runs offline: `HF_HUB_OFFLINE` for the model, and Presidio's e-mail check (inside the
scanner) reads the Public Suffix List snapshot bundled with `tldextract`, not the live list it would otherwise
fetch and cache. Nothing is downloaded during a benchmark run, and a rerun scores the same.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from collections.abc import Callable, Iterable
from importlib import metadata
from typing import Any, Protocol, TextIO

USAGE = "usage: python -I llmguard_worker.py [--fetch]"

_SPACY = ("en_core_web_sm", "zh_core_web_sm")  # what Anonymize loads, from requirements.txt
_PACKAGES = (
    "llm-guard",
    "transformers",
    "torch",
    "tokenizers",
    "presidio-analyzer",
    "presidio-anonymizer",
    "spacy",
    "en-core-web-sm",
    "zh-core-web-sm",
    "tldextract",
    "phonenumbers",
)
_FETCHED = [
    "config.json",
    "model.safetensors",
    "added_tokens.json",
    "special_tokens_map.json",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
]


class Scanner(Protocol):
    def scan(self, prompt: str) -> tuple[str, bool, float]: ...


def serve(
    lines: Iterable[str],
    out: TextIO,
    scanner: Scanner,
    reset: Callable[[], Any],
    deanonymize: Callable[[str, str], str] | None = None,
) -> None:
    for line in lines:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            reset()
            payloads = [scanner.scan(str(turn))[0] for turn in request["turns"]]
            reply: dict[str, Any] = {"payloads": payloads}
            if "reply" in request:
                if deanonymize is None:
                    raise LookupError("no deanonymizer")
                reply["restored"] = deanonymize(payloads[-1] if payloads else "", str(request["reply"]))
        except Exception as exc:  # reported by type only: a message could quote the text
            reply = {"error": type(exc).__name__}
        out.write(json.dumps(reply) + "\n")  # ASCII: a lone surrogate in a turn can't break the stream
        out.flush()


def installed(packages: Iterable[str]) -> dict[str, str]:
    """The installed version of each distribution, read from its metadata (nothing is imported)."""
    found: dict[str, str] = {}
    for package in packages:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = "not installed"
    return found


def _model() -> Any:
    from llm_guard.input_scanners.anonymize_helpers import (  # pyright: ignore[reportMissingImports]
        DEBERTA_AI4PRIVACY_v2_CONF,
    )

    return DEBERTA_AI4PRIVACY_v2_CONF["DEFAULT_MODEL"]


def fetch() -> int:
    from huggingface_hub import snapshot_download  # pyright: ignore[reportMissingImports]

    model = _model()
    folder = snapshot_download(model.path, revision=model.revision, allow_patterns=_FETCHED)
    print(f"ok: {model.path}@{model.revision[:12]} in {folder}", file=sys.stderr)
    return 0


def _offline_suffixes() -> None:
    """Point `tldextract`'s module-wide extractor, which Presidio's `EmailRecognizer` calls, at its bundled
    snapshot: no download, no cache in `~/.cache` (as `presidio.py` does in Nona's environment)."""
    import tldextract  # pyright: ignore[reportMissingImports] - Presidio's dependency
    import tldextract.tldextract as module  # pyright: ignore[reportMissingImports]

    module.TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def main(argv: list[str]) -> int:
    if argv == ["--fetch"]:
        return fetch()
    if argv:
        print(USAGE, file=sys.stderr)
        return 2
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.stdin.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    out = sys.stdout
    out.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    sys.stdout = sys.stderr  # LLM Guard logs to stdout by default: keep the protocol stream clean
    try:
        import spacy  # pyright: ignore[reportMissingImports]

        missing = [m for m in _SPACY if not spacy.util.is_package(m)]
        if missing:  # LLM Guard would run `spacy download`: an unpinned install
            raise LookupError(
                f"spaCy model(s) {', '.join(missing)} not installed (bench/llmguard/requirements.txt)"
            )
        from llm_guard.input_scanners import Anonymize  # pyright: ignore[reportMissingImports]
        from llm_guard.output_scanners import Deanonymize  # pyright: ignore[reportMissingImports]
        from llm_guard.util import configure_logger  # pyright: ignore[reportMissingImports]
        from llm_guard.vault import Vault  # pyright: ignore[reportMissingImports]

        configure_logger(log_level="ERROR", stream=sys.stderr)
        _offline_suffixes()
        vault = Vault()
        scanner = Anonymize(vault)
        model = _model()
        versions = {
            "worker_python": platform.python_version(),  # not Nona's: the results' `python` is that one
            **installed(_PACKAGES),
            "model": f"{model.path}@{model.revision}",
        }
        restorer = Deanonymize(vault)  # default settings: exact matching
    except Exception as exc:  # at start no turn has been read: the message can be shown
        out.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
        out.flush()
        return 1
    out.write(json.dumps({"ready": True, "versions": versions}) + "\n")
    out.flush()

    def reset() -> None:
        for item in list(vault.get()):
            vault.remove(item)

    def deanonymize(prompt: str, output: str) -> str:
        return str(restorer.scan(prompt, output)[0])

    serve(sys.stdin, out, scanner, reset, deanonymize)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
