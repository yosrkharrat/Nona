"""The LLM Guard baseline's plumbing (#146), without LLM Guard: a fake worker stands in for it."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import pytest

from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.systems import SYSTEMS, BenchError, Builds, Restoring
from nona.bench.systems import llmguard_worker as worker
from nona.bench.systems.llmguard import SETUP_HINT, WORKER, LlmGuardSystem

ROOT = Path(__file__).resolve().parents[2]
BASE = load_jsonl(ROOT / "bench" / "data" / "dev.jsonl")[0]

FAKE = """
import json, sys
mode = sys.argv[1]
if mode == "no-start":
    print(json.dumps({"error": "OSError: no model in the cache"}), flush=True)
    raise SystemExit(1)
if mode == "not-ready":
    print("{}", flush=True)
    for line in sys.stdin:  # alive and waiting, as a real worker would be
        pass
    raise SystemExit(0)
if mode == "no-versions":
    print(json.dumps({"ready": True}), flush=True)
else:
    print(json.dumps({"ready": True, "versions": {"llm-guard": "0.3.16", "model": "org/m@abc"}}), flush=True)
for line in sys.stdin:
    item = json.loads(line)
    if mode == "die":
        raise SystemExit(3)
    if mode == "error":
        print(json.dumps({"error": "ValueError"}), flush=True)
    elif mode == "short":
        print(json.dumps({"payloads": []}), flush=True)
    else:
        reply = {"payloads": [f"{item['id']}:" + t.upper() for t in item["turns"]]}
        if "reply" in item and mode != "no-restored":
            reply["restored"] = item["reply"].replace("[X]", "Sami")
        print(json.dumps(reply), flush=True)
"""


def _conv(cid: str, *texts: str) -> Conversation:
    turns = tuple(Turn("user", t, (), ()) for t in texts)
    return Conversation(cid, BASE.languages, BASE.source, BASE.tags, (), turns)


def _fake(tmp_path: Path, mode: str = "ok") -> LlmGuardSystem:
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE, encoding="utf-8")
    return LlmGuardSystem([sys.executable, str(script), mode])


def test_each_conversation_goes_to_the_worker_and_its_payloads_come_back(tmp_path: Path) -> None:
    system = _fake(tmp_path)
    assert system.name == "llmguard"
    assert list(system.payloads(_conv("c-1", "Salut", "Ça va ?"))) == ["c-1:SALUT", "c-1:ÇA VA ?"]
    assert list(system.payloads(_conv("c-2", "bye"))) == ["c-2:BYE"]


def test_a_worker_whose_first_line_is_not_ready_is_refused_without_waiting(tmp_path: Path) -> None:
    with pytest.raises(BenchError) as raised:
        _fake(tmp_path, "not-ready")
    assert "no ready line" in str(raised.value)


def test_a_turn_with_a_lone_surrogate_reaches_the_worker(tmp_path: Path) -> None:
    """A truncated emoji in a dataset line: escaped on the pipe, never a UnicodeEncodeError."""
    assert list(_fake(tmp_path).payloads(_conv("c-1", "a\ud83d"))) == ["c-1:A\ud83d"]


def test_a_worker_that_can_not_start_says_how_to_set_it_up(tmp_path: Path) -> None:
    with pytest.raises(BenchError) as raised:
        _fake(tmp_path, "no-start")
    assert "OSError: no model in the cache" in str(raised.value)
    assert SETUP_HINT in str(raised.value)


@pytest.mark.parametrize(
    ("mode", "needle"),
    [
        ("error", "c-9: LLM Guard failed (ValueError)"),
        ("die", "c-9: the LLM Guard worker stopped (exit code 3)"),
        ("short", "c-9"),
    ],
)
def test_a_failed_conversation_is_named_never_its_text(tmp_path: Path, mode: str, needle: str) -> None:
    system = _fake(tmp_path, mode)
    with pytest.raises(BenchError) as raised:
        system.payloads(_conv("c-9", "SECRET-TEXT"))
    assert needle in str(raised.value)
    assert "SECRET" not in str(raised.value)


def test_without_its_environment_the_baseline_says_how_to_set_it_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NONA_LLMGUARD_PYTHON", str(tmp_path / "no" / "python"))
    with pytest.raises(BenchError) as raised:
        SYSTEMS["llmguard"](Builds())
    assert SETUP_HINT in str(raised.value)


def test_the_worker_imports_nothing_from_nona() -> None:
    """It runs in LLM Guard's own environment, where `nona` isn't installed (#146)."""
    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {m for m in imported if m == "nona" or m.startswith("nona.")}


class FakeScanner:
    """Numbers each new value per vault, as LLM Guard's Anonymize does."""

    def __init__(self, vault: list[tuple[str, str]]) -> None:
        self.vault = vault

    def scan(self, prompt: str) -> tuple[str, bool, float]:
        for word in (w.strip(",") for w in prompt.split()):
            if word.startswith("@") and all(v != word for _, v in self.vault):
                self.vault.append((f"[REDACTED_{len(self.vault) + 1}]", word))
        for placeholder, value in self.vault:
            prompt = prompt.replace(value, placeholder)
        return prompt, False, 1.0


def test_the_worker_empties_the_vault_between_conversations() -> None:
    """Each conversation starts numbering at 1, so its payloads depend on its own turns only (ADR-0004)."""
    vault: list[tuple[str, str]] = []
    lines = [
        json.dumps({"id": "a", "turns": ["hi @x", "and @y, @x"]}),
        json.dumps({"id": "b", "turns": ["@y here"]}),
    ]
    out = io.StringIO()
    worker.serve(io.StringIO("\n".join(lines) + "\n"), out, FakeScanner(vault), vault.clear)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies == [
        {"payloads": ["hi [REDACTED_1]", "and [REDACTED_2], [REDACTED_1]"]},
        {"payloads": ["[REDACTED_1] here"]},
    ]


def test_a_scanner_error_is_reported_by_type_only() -> None:
    class Broken:
        def scan(self, prompt: str) -> tuple[str, bool, float]:
            raise ValueError(f"cannot read {prompt}")

    out = io.StringIO()
    worker.serve(
        io.StringIO(json.dumps({"id": "a", "turns": ["SECRET"]}) + "\n"), out, Broken(), lambda: None
    )
    assert json.loads(out.getvalue()) == {"error": "ValueError"}


def test_the_worker_writes_a_lone_surrogate_escaped() -> None:
    """Its stdout is strict UTF-8: a surrogate written as is would end the worker."""
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="utf-8", write_through=True)

    class Echo:
        def scan(self, prompt: str) -> tuple[str, bool, float]:
            return prompt, True, 0.0

    worker.serve(io.StringIO(json.dumps({"id": "a", "turns": ["x\ud83d"]}) + "\n"), out, Echo(), lambda: None)
    assert json.loads(raw.getvalue()) == {"payloads": ["x\ud83d"]}


@pytest.mark.parametrize("argv", [["--fetch-model"], ["--fetch", "--verbose"], ["serve"]])
def test_the_worker_refuses_arguments_it_does_not_know(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert worker.main(argv) == 2
    assert "usage" in capsys.readouterr().err


def test_a_closed_worker_is_reported_as_stopped(tmp_path: Path) -> None:
    system = _fake(tmp_path)
    system.close()
    with pytest.raises(BenchError, match="c-1: the LLM Guard worker stopped"):
        system.payloads(_conv("c-1", "hi"))


def test_a_worker_that_writes_bytes_that_are_not_utf8_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "latin1_worker.py"
    script.write_text("import sys\nsys.stdout.buffer.write(b'\\xe9t\\xe9\\n')\nsys.stdout.flush()\n")
    with pytest.raises(BenchError, match="a line that isn't UTF-8"):
        LlmGuardSystem([sys.executable, str(script)])


def test_the_worker_says_what_it_runs(tmp_path: Path) -> None:
    """It runs in another environment: only the worker knows its versions (#152)."""
    assert _fake(tmp_path).versions() == {"llm-guard": "0.3.16", "model": "org/m@abc"}


def test_a_worker_that_does_not_say_what_it_runs_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BenchError, match="no valid `versions`"):
        _fake(tmp_path, "no-versions")


def test_the_worker_reads_package_versions_without_importing_them() -> None:
    assert worker.installed(["pytest", "no-such-package-152"]) == {
        "pytest": pytest.__version__,
        "no-such-package-152": "not installed",
    }


# --------------------------------------------------------------------------- restore (#157)


def test_llmguard_restores_an_answer_with_the_conversations_vault(tmp_path: Path) -> None:
    system = _fake(tmp_path)
    assert isinstance(system, Restoring)
    assert system.restore(_conv("c-1", "hi"), "hi [X]") == "hi Sami"
    assert list(system.payloads(_conv("c-2", "bye"))) == ["c-2:BYE"]  # the next request is plain again


def test_a_restore_without_restored_text_is_the_wrong_shape(tmp_path: Path) -> None:
    with pytest.raises(BenchError, match="c-1: the LLM Guard worker answered with the wrong shape"):
        _fake(tmp_path, "no-restored").restore(_conv("c-1", "hi"), "hi [X]")


def test_the_worker_restores_from_the_vault_of_that_conversation_only() -> None:
    vault: list[tuple[str, str]] = []

    def deanonymize(prompt: str, output: str) -> str:
        for placeholder, value in vault:
            output = output.replace(placeholder, value)
        return output

    lines = [
        json.dumps({"id": "a", "turns": ["hi @x"]}),
        json.dumps({"id": "b", "turns": ["@y here"], "reply": "ok [REDACTED_1], not [REDACTED_2]"}),
    ]
    out = io.StringIO()
    worker.serve(io.StringIO("\n".join(lines) + "\n"), out, FakeScanner(vault), vault.clear, deanonymize)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies[1] == {"payloads": ["[REDACTED_1] here"], "restored": "ok @y, not [REDACTED_2]"}
    assert "restored" not in replies[0]
