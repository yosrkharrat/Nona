"""End to end: the real `nona serve` in front of a real local model (Ollama), streamed and not.

Run by hand, never in CI: see README.md. The tests never start, stop or pull anything in Ollama.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx
import openai
import pytest
from openai import OpenAI

from nona.config import build, load_config
from nona.core.pseudonymize import restore

UPSTREAM = os.environ.get("NONA_E2E_UPSTREAM", "").rstrip("/")
MODEL = os.environ.get("NONA_E2E_MODEL", "")

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not (UPSTREAM and MODEL), reason="set NONA_E2E_UPSTREAM and NONA_E2E_MODEL (tests/e2e/README.md)"
    ),
]

SEED = 20261205
# Synthetic. "Je m'appelle" is the cue that lets NER-disabled detection find the name; the last sentence makes
# a small model repeat the three placeholders, so the restorer has something to restore.
TEXT = (
    "Je m'appelle Hedi Mzoughi, mon numéro est +216 22 345 678 et mon e-mail hedi.mzoughi@example.tn. "
    "Recopie ces trois informations telles quelles, sans rien changer."
)
VALUES = (
    "Hedi Mzoughi",
    "Mzoughi",
    "Hedi",
    "+216 22 345 678",
    "+216 22345678",
    "+21622345678",
    "216 22 345 678",
    "22 345 678",
    "22345678",
    "hedi.mzoughi@example.tn",
)
STARTUP_S = 30
# Set by the main test once its requests are sent, so the log test knows the log has something to check.
_REQUESTS_SENT: list[bool] = []


@dataclass(frozen=True)
class Server:
    base_url: str
    log: Path
    config: Path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tail(log: Path, n: int = 20) -> str:
    return "\n".join(log.read_text(errors="replace").splitlines()[-n:])


def _write_config(path: Path, upstream: str) -> Path:
    path.write_text(
        # json.dumps: a JSON string is a valid YAML double-quoted scalar, so no URL character is misread.
        "detection:\n  ner: disabled\nlogging:\n  level: debug\n"
        f"upstream:\n  base_url: {json.dumps(upstream)}\n"
    )
    return path


def start_server(config: Path, log: Path, port: int) -> subprocess.Popen[bytes]:
    """`nona serve` as a subprocess, stdout and stderr merged into `log`; returns once `/healthz` answers.

    Raises `RuntimeError` at once, with the exit code and the log's tail, if the process exits first."""
    with log.open("wb") as sink:
        proc = subprocess.Popen(  # noqa: S603 - our own interpreter and arguments
            [sys.executable, "-m", "nona.cli", "serve", "--config", str(config), "--port", str(port)],
            stdout=sink,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + STARTUP_S
        while time.monotonic() < deadline:
            code = proc.poll()
            if code is not None:
                raise RuntimeError(f"nona serve exited with code {code}:\n{_tail(log)}")
            try:
                if (
                    httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1, trust_env=False).status_code
                    == 200
                ):
                    return proc
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        raise RuntimeError(f"nona serve not ready after {STARTUP_S} s:\n{_tail(log)}")
    except BaseException:  # Ctrl-C included: no way out of here leaves the process running
        stop_server(proc)
        raise


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    """Terminate, kill after 10 s, and check the process is gone."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    assert proc.returncode is not None


def _upstream_ready() -> None:
    try:
        listing = httpx.get(f"{UPSTREAM}/models", timeout=5, trust_env=False)
        listing.raise_for_status()
    except httpx.HTTPStatusError as e:
        pytest.fail(
            f"reachable, but {UPSTREAM}/models answered {e.response.status_code}: "
            "does NONA_E2E_UPSTREAM end in /v1?"
        )
    except httpx.HTTPError as e:
        pytest.fail(f"Ollama not reachable at {UPSTREAM}: start it with `OLLAMA_HOST=… ollama serve` ({e})")
    try:
        names = {m.get("id") for m in listing.json().get("data", [])}
    except (ValueError, AttributeError, TypeError):
        pytest.fail(
            f"{UPSTREAM}/models isn't an OpenAI-compatible model list: does NONA_E2E_UPSTREAM end in /v1?"
        )
    if MODEL not in names:
        pytest.fail(f"model {MODEL!r} not in Ollama's list {sorted(map(str, names))}: pull it first")


# The helper tests come first: the shared server below starts at its first use, so no two `nona serve`
# run at once.


def test_serve_that_exits_is_reported(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("detection:\n  ner: sometimes\n")
    with pytest.raises(RuntimeError, match=r"exited with code [1-9]"):
        start_server(config, tmp_path / "bad.log", _free_port())


def test_server_is_stopped_after_the_test(tmp_path: Path) -> None:
    config = _write_config(tmp_path / "nona.yaml", "http://127.0.0.1:9/v1")
    port = _free_port()
    proc = start_server(config, tmp_path / "nona.log", port)
    stop_server(proc)
    assert proc.returncode is not None
    with socket.socket() as s:
        # SO_REUSEADDR: a TIME_WAIT left by the shutdown doesn't block the bind, a listener still would.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))


@pytest.fixture(scope="module")
def nona_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    _upstream_ready()
    root = tmp_path_factory.mktemp("e2e")
    config = _write_config(root / "nona.yaml", UPSTREAM)
    log = root / "nona.log"
    port = _free_port()
    proc = start_server(config, log, port)
    try:
        yield Server(base_url=f"http://127.0.0.1:{port}/v1", log=log, config=config)
    finally:
        stop_server(proc)


def test_stream_and_json_restore_like_the_library(nona_server: Server) -> None:
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": TEXT}],
        "temperature": 0,
        "seed": SEED,
        "max_tokens": 120,
    }
    # 1. what Nona would send upstream
    dry = httpx.post(
        f"{nona_server.base_url}/chat/completions",
        json=request,
        headers={"X-Nona-Dry-Run": "true"},
        trust_env=False,
    )
    dry.raise_for_status()
    outgoing = dry.json()
    sent = outgoing["messages"][0]["content"]
    for placeholder in ("PERSON_1", "PHONE_1", "EMAIL_1"):
        assert placeholder in sent
    assert not [v for v in VALUES if v in sent]

    # 2. the library's own mapping for the same text (Nona is deterministic)
    profile = build(load_config(nona_server.config)).profiles["default"]
    conversation = profile.anonymize_messages([TEXT])
    assert conversation.texts[0] == sent
    mapping = conversation.mapping

    # 3. what the model really says to that anonymized request
    def ask() -> str:
        reply = httpx.post(f"{UPSTREAM}/chat/completions", json=outgoing, timeout=120, trust_env=False)
        reply.raise_for_status()
        return reply.json()["choices"][0]["message"]["content"]

    raw = ask()
    # Observed on 2026-12-05 (qwen2.5:0.5b on Ollama 0.40.17): the same request twice at temperature 0 with a
    # seed gives the same answer, so the strict comparison below holds.
    deterministic = ask() == raw
    expected = restore(raw, mapping)
    if deterministic:
        assert expected != raw, "the model's answer holds no placeholder, nothing to restore"
    else:
        warnings.warn(
            "Ollama gave two different answers at temperature 0 with a fixed seed: only the weaker check "
            "runs (no issued placeholder left where restore would write it)",
            stacklevel=1,
        )

    # 4. the same request through Nona, as a client would send it
    params = {
        "model": MODEL,
        "messages": request["messages"],
        "temperature": 0,
        "seed": SEED,
        "max_tokens": 120,
    }
    parts: list[str] = []
    last = None  # the last chunk that has choices
    with OpenAI(
        base_url=nona_server.base_url,
        api_key="unused",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(trust_env=False),
    ) as client:
        answer = client.chat.completions.create(**params, stream=False)  # type: ignore[call-overload]
        json_text = answer.choices[0].message.content
        with client.chat.completions.create(**params, stream=True) as stream:  # type: ignore[call-overload]
            for chunk in stream:
                if chunk.choices:
                    parts.append(chunk.choices[0].delta.content or "")
                    last = chunk.choices[0]
    stream_text = "".join(parts)
    _REQUESTS_SENT.append(True)

    # 5. strict check (the weaker one when Ollama isn't deterministic here)
    assert last is not None
    assert last.finish_reason is not None, "the last chunk has no finish_reason"
    assert len([p for p in parts if p]) > 1, "the answer arrived as a single event: buffered, not streamed"
    assert json_text is not None
    if deterministic:
        assert json_text == expected
        assert stream_text == expected
    else:
        assert restore(json_text, mapping) == json_text
        assert restore(stream_text, mapping) == stream_text
    assert not [v for v in VALUES if v in raw]


def test_logs_hold_no_personal_value(nona_server: Server) -> None:
    """FR-19. Runs after the main test (file order), so the log holds its requests."""
    if not _REQUESTS_SENT:
        pytest.skip("needs the main test's requests in the log (run the whole module)")
    # The log is written by a background thread, and the stream's line only when the server ends the stream.
    deadline = time.monotonic() + 5
    while True:
        log = nona_server.log.read_text(errors="replace")
        lines = [ln for ln in log.splitlines() if "/v1/chat/completions" in ln]
        if len(lines) >= 3 or time.monotonic() > deadline:
            break
        time.sleep(0.2)
    assert len(lines) >= 3, f"expected 3 request lines (dry run, JSON, stream) in the log, found {len(lines)}"
    folded = log.casefold()
    assert not [n for n in _needles() if n in folded]


def _needles() -> set[str]:
    """Each value, case-folded, and its hex digests (as written and case-folded): a hash is a leak too."""
    out: set[str] = set()
    for value in VALUES:
        for form in {value, value.casefold()}:
            out.add(form.casefold())
            out.update(h(form.encode()).hexdigest() for h in (hashlib.md5, hashlib.sha1, hashlib.sha256))
    return out
