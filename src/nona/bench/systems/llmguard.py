"""LLM Guard, the third baseline (FR-23, 04 §F, #146): its `Anonymize` scanner with default settings.

LLM Guard 0.3.16 pins transformers 4 and Python < 3.13; Nona's `ner` extra runs transformers 5. So it runs in
its own environment, set up from `bench/llmguard/requirements.txt` (hash-pinned), and `nona bench` talks to
`llmguard_worker.py` there, one JSON line per conversation. The environment's Python is
`$NONA_LLMGUARD_PYTHON`, or `.venv-llmguard` at the repository root.

Each conversation is sent whole and answered with one payload per turn, causally (the worker empties its
Vault first). The leak bench scores it like `nona-lib`: its payloads, off the wire. The extraction task
(#157) also restores a model's answer with LLM Guard's own `Deanonymize` and that conversation's vault
(`restore`), as its users would get it.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path

from nona.bench.dataset import Conversation
from nona.bench.systems import BenchError

WORKER = Path(__file__).with_name("llmguard_worker.py")
REPO_ROOT = Path(__file__).resolve().parents[4]
SETUP_HINT = (
    "LLM Guard runs in its own environment. From the repository root: "
    "`uv venv --python 3.12 .venv-llmguard`, then "
    "`uv pip install --python .venv-llmguard --torch-backend cpu --require-hashes "
    "-r bench/llmguard/requirements.txt`, then "
    "`.venv-llmguard/bin/python -I src/nona/bench/systems/llmguard_worker.py --fetch` (its model, ~740 MB). "
    "Or set NONA_LLMGUARD_PYTHON to that environment's python (bench/llmguard/README.md)"
)


def default_python() -> Path:
    env = os.environ.get("NONA_LLMGUARD_PYTHON")
    if env:
        return Path(env).expanduser()
    venv = REPO_ROOT / ".venv-llmguard"
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _stop(process: subprocess.Popen[str]) -> None:
    if process.stdin is not None:
        with contextlib.suppress(OSError):  # a dead worker: a line left in the buffer can't be flushed
            process.stdin.close()  # the worker ends at end of input
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    if process.stdout is not None:
        process.stdout.close()


class LlmGuardSystem:
    def __init__(self, command: Sequence[str], *, name: str = "llmguard") -> None:
        self._name = name
        try:
            self._process = subprocess.Popen(  # noqa: S603 - a list, no shell: the configured python and worker
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as exc:
            raise BenchError(
                f"can't start the LLM Guard worker ({type(exc).__name__}). {SETUP_HINT}"
            ) from None
        self._stop = weakref.finalize(self, _stop, self._process)
        reply = self._read()
        if reply is None or reply.get("ready") is not True:
            why = f"it stopped (exit code {self._exit_code()})" if reply is None else reply.get("error")
            self.close()
            raise BenchError(f"the LLM Guard worker didn't start: {why or 'no ready line'}. {SETUP_HINT}")
        versions = reply.get("versions")
        if not isinstance(versions, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in versions.items()  # pyright: ignore[reportUnknownVariableType]
        ):
            self.close()
            raise BenchError(
                "the LLM Guard worker didn't say what it runs (no valid `versions`, an object of strings, in "
                "its ready line): "
                f"is it this checkout's llmguard_worker.py? {SETUP_HINT}"
            )
        self._versions: dict[str, str] = dict(versions)  # pyright: ignore[reportUnknownArgumentType]

    @property
    def name(self) -> str:
        return self._name

    def versions(self) -> Mapping[str, str]:
        """What the worker runs, as it said in its ready line (#152)."""
        return self._versions

    def close(self) -> None:
        """Stop the worker now; otherwise it stops when this system is garbage-collected."""
        self._stop()

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        return self._ask(conversation)[0]

    def restore(self, conversation: Conversation, answer: str) -> str:
        """`answer` as an LLM Guard user sees it: its `Deanonymize` scanner, default settings, with the vault
        `conversation` filled (#157)."""
        restored = self._ask(conversation, answer)[1]
        if restored is None:
            raise BenchError(f"{conversation.id}: the LLM Guard worker answered with the wrong shape")
        return restored

    def _ask(self, conversation: Conversation, answer: str | None = None) -> tuple[list[str], str | None]:
        """The payloads of `conversation`'s turns, and `answer` restored when one is given."""
        turns = [turn.text for turn in conversation.turns]
        request: dict[str, object] = {"id": conversation.id, "turns": turns}
        if answer is not None:
            request["reply"] = answer
        stdin = self._process.stdin
        try:
            if stdin is None:
                raise OSError("no pipe")
            stdin.write(json.dumps(request) + "\n")  # ASCII: lone surrogates too
            stdin.flush()
        except (OSError, ValueError):  # ValueError: the pipe was closed (`close()`)
            pass  # a dead or closed worker: reading says so
        reply = self._read()
        if reply is None:
            raise BenchError(
                f"{conversation.id}: the LLM Guard worker stopped (exit code {self._exit_code()})"
            )
        if "error" in reply:
            raise BenchError(f"{conversation.id}: LLM Guard failed ({reply['error']})")
        payloads = reply.get("payloads")
        if (
            not isinstance(payloads, list)
            or len(payloads) != len(turns)
            or not all(isinstance(p, str) for p in payloads)
        ):  # pyright: ignore[reportUnknownVariableType]
            raise BenchError(f"{conversation.id}: the LLM Guard worker answered with the wrong shape")
        restored = reply.get("restored")
        return (
            [str(p) for p in payloads],  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            restored if isinstance(restored, str) else None,
        )

    def _exit_code(self) -> int | None:
        """After end of output: the worker has closed its pipe but may not have been reaped yet."""
        try:
            return self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def _read(self) -> dict[str, object] | None:
        stdout = self._process.stdout
        if stdout is None or stdout.closed:  # closed by `close()`
            return None
        try:
            line = stdout.readline()
        except UnicodeDecodeError:
            return {"error": "a line that isn't UTF-8"}
        if not line:
            return None
        try:
            reply = json.loads(line)
        except ValueError:
            return {"error": "a line that isn't JSON"}
        return reply if isinstance(reply, dict) else {"error": "a reply that isn't an object"}  # pyright: ignore[reportUnknownVariableType]


def llmguard() -> LlmGuardSystem:
    python = default_python()
    if not python.is_file():
        raise BenchError(f"no LLM Guard environment at {python}. {SETUP_HINT}")
    return LlmGuardSystem([str(python), "-I", str(WORKER)])
