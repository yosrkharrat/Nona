"""The benchmark on the wire (#115, FR-21): `nona` and `nona-ner` go through the proxy app to a capturing mock
upstream, and what that upstream receives is what gets scored."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.runner import run, summary
from nona.bench.systems import SYSTEMS, BenchError, NonaSystem, ProxySystem, bench_config
from nona.cli import main
from nona.config import NonaConfig, build
from nona.core import Nona
from nona.core.pseudonymize import AnonymizedConversation

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "bench" / "data" / "dev.jsonl"
LOADED = build(bench_config("disabled"))


def _conversation(*turns: tuple[str, str]) -> Conversation:
    first = load_jsonl(DEV)[0]
    return dataclasses.replace(first, turns=tuple(Turn(role, text, (), ()) for role, text in turns))


def test_the_bench_config_is_the_shipping_one_but_for_ner_and_the_deadline() -> None:
    config = bench_config("disabled")
    assert config.detection.ner == "disabled"
    assert bench_config("required").detection.ner == "required"
    # A long conversation under NER on a laptop CPU takes longer than the 2 s default: a 504 would leave the
    # conversation unscored. Only the deadline and the upstream differ from a default `nona.yaml`.
    assert config.detection.detector_timeout_ms >= 60_000
    bench, shipping = config.model_dump(), NonaConfig().model_dump()
    for dumped in (bench, shipping):
        del dumped["detection"]["ner"], dumped["detection"]["detector_timeout_ms"]
        del dumped["upstream"]["base_url"]
    assert bench == shipping  # threshold, lists, upstream timeout, every other section: as shipped


def test_payloads_are_what_the_upstream_received() -> None:
    seen: list[dict[str, object]] = []
    system = ProxySystem(LOADED, name="nona", on_upstream=seen.append)
    conversation = _conversation(
        ("system", "You are a helpful assistant."),
        ("user", "Write to sami.trabelsi@example.tn please"),
        ("assistant", "Sure, I will write to sami.trabelsi@example.tn."),
    )
    payloads = system.payloads(conversation)
    assert len(seen) == 1
    messages = seen[0]["messages"]
    assert isinstance(messages, list)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]  # pyright: ignore[reportUnknownVariableType]
    assert list(payloads) == [m["content"] for m in messages]  # pyright: ignore[reportUnknownVariableType]
    assert "sami.trabelsi@example.tn" not in json.dumps(seen[0])
    assert payloads[0] == "You are a helpful assistant."


def test_every_call_is_its_own_request() -> None:
    seen: list[dict[str, object]] = []
    system = ProxySystem(LOADED, name="nona", on_upstream=seen.append)
    one = _conversation(("user", "mail sami.trabelsi@example.tn"))
    system.payloads(one)
    system.payloads(one)
    assert len(seen) == 2


def test_a_refused_request_stops_the_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    """A conversation the proxy refuses (fail closed) can't be scored: the bench stops and says why, with the
    status and error code only, never the text."""
    config = NonaConfig.model_validate({"detection": {"ner": "disabled", "detector_timeout_ms": 1}})
    system = ProxySystem(build(config), name="nona")
    original = Nona.anonymize_messages

    def slow(self: Nona, texts: Sequence[str]) -> AnonymizedConversation:
        time.sleep(0.2)
        return original(self, texts)

    monkeypatch.setattr(Nona, "anonymize_messages", slow)
    with pytest.raises(BenchError, match="504 nona_detector_timeout") as raised:
        system.payloads(_conversation(("user", "mail sami.trabelsi@example.tn")))
    assert "sami" not in str(raised.value)


def test_nona_bench_reports_a_refused_conversation_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(self: ProxySystem, conversation: Conversation) -> Sequence[str]:
        raise BenchError(f"the proxy refused conversation {conversation.id}: 504 nona_detector_timeout")

    monkeypatch.setattr(ProxySystem, "payloads", refuse)
    assert main(["bench", "--systems", "nona", "--split", "dev", "--out", str(tmp_path)]) == 1
    assert "error: the proxy refused conversation dev-" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_the_library_control_is_not_named_like_the_wire_system() -> None:
    assert NonaSystem().name == "nona-lib"


def test_the_wire_system_and_its_control_share_one_build() -> None:
    """The NER model is loaded once, and both systems score the very same `Nona`."""
    lib = SYSTEMS["nona-lib"]()
    assert isinstance(lib, NonaSystem)
    from nona.bench.systems import _loaded  # pyright: ignore[reportPrivateUsage]

    assert _loaded("disabled") is _loaded("disabled")
    assert lib._nona is _loaded("disabled").profiles["default"]  # pyright: ignore[reportPrivateUsage]


def test_an_upstream_answer_is_not_needed_to_score() -> None:
    """The mock upstream answers with a minimal completion; the proxy restores it and the bench ignores it."""
    system = ProxySystem(LOADED, name="nona")
    assert system.payloads(_conversation(("user", "bonjour"))) == ["bonjour"]


def test_the_registry_runs_nona_through_the_proxy() -> None:
    nona = SYSTEMS["nona"]()
    assert isinstance(nona, ProxySystem)
    assert nona.name == "nona"
    lib = SYSTEMS["nona-lib"]()
    assert isinstance(lib, NonaSystem)
    assert lib.name == "nona-lib"


def test_dev_numbers_on_the_wire_match_the_library_path() -> None:
    """FR-21: the proxy adds nothing and loses nothing. Same `Nona` (built from the same config), one called
    directly, one through the proxy and a captured upstream: same summary, but for the system's name."""
    wire = summary(run(ProxySystem(LOADED, name="x"), "dev", DEV))
    lib = summary(run(NonaSystem(LOADED.profiles["default"], name="x"), "dev", DEV))
    assert wire == lib


@pytest.mark.model
def test_dev_numbers_on_the_wire_match_the_library_path_with_ner() -> None:
    wire_system = SYSTEMS["nona-ner"]()
    lib_system = SYSTEMS["nona-ner-lib"]()
    wire = summary(run(wire_system, "dev", DEV))
    lib = summary(run(lib_system, "dev", DEV))
    wire.pop("system")
    lib.pop("system")
    assert wire == lib
