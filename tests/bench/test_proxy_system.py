"""The benchmark on the wire (#115, FR-21): `nona` and `nona-ner` go through the proxy app to a capturing mock
upstream, and what that upstream receives is what gets scored."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.restoration import Reply, completion_json
from nona.bench.runner import run, summary
from nona.bench.systems import SYSTEMS, BenchError, Builds, NonaSystem
from nona.bench.systems.proxy import ProxySystem, bench_config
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
    config = bench_config("disabled")
    config = config.model_copy(
        update={"detection": config.detection.model_copy(update={"detector_timeout_ms": 1})}
    )
    system = ProxySystem(build(config), name="nona")
    original = Nona.anonymize_messages

    def slow(self: Nona, texts: Sequence[str]) -> AnonymizedConversation:
        time.sleep(0.2)
        return original(self, texts)

    monkeypatch.setattr(Nona, "anonymize_messages", slow)
    with pytest.raises(BenchError, match="with 504 nona_detector_timeout") as raised:
        system.payloads(_conversation(("user", "mail sami.trabelsi@example.tn")))
    assert "sami" not in str(raised.value)


def test_nona_bench_reports_a_refused_conversation_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(self: ProxySystem, conversation: Conversation) -> Sequence[str]:
        raise BenchError(f"the proxy answered conversation {conversation.id} with 504 nona_detector_timeout")

    monkeypatch.setattr(ProxySystem, "payloads", refuse)
    assert main(["bench", "--systems", "nona", "--split", "dev", "--out", str(tmp_path)]) == 1
    assert "error: the proxy answered conversation dev-" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_exchange_returns_what_the_client_got_both_ways() -> None:
    """The restore pass reads what the client gets back: the same restored text from a JSON answer and from
    the same answer streamed in pieces cut inside the placeholder, for the same request upstream."""
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Écris à sami.trabelsi@example.tn"))
    plain = system.exchange(c)
    assert plain.received == "ok"
    assert plain.messages == [{"role": "user", "content": "Écris à EMAIL_1"}]
    j = system.exchange(c, Reply("C'est noté, EMAIL_1."))
    s = system.exchange(c, Reply("C'est noté, EMAIL_1.", ("C'est noté, EM", "AIL", "_1.")))
    assert j.received == s.received == "C'est noté, sami.trabelsi@example.tn."
    assert j.messages == s.messages == plain.messages


def test_exchange_streams_only_when_the_reply_has_pieces() -> None:
    seen: list[dict[str, object]] = []
    system = ProxySystem(LOADED, name="nona", on_upstream=seen.append)
    c = _conversation(("user", "bonjour"))
    system.exchange(c, Reply("salut"))
    system.exchange(c, Reply("salut", ("sa", "lut")))
    assert [body.get("stream") for body in seen] == [None, True]


def test_exchange_refuses_a_broken_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    def without_done(pieces: Sequence[str]) -> bytes:
        return b"".join(
            b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": p}}]}).encode() + b"\n\n"
            for p in pieces
        )

    monkeypatch.setattr("nona.bench.systems.proxy.completion_sse", without_done)
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "Écris à sami.trabelsi@example.tn"))
    with pytest.raises(BenchError, match=f"conversation {c.id}: .*without \\[DONE\\]") as raised:
        system.exchange(c, Reply("C'est noté, EMAIL_1.", ("C'est noté, ", "EMAIL_1.")))
    assert "sami" not in str(raised.value)
    assert "noté" not in str(raised.value)


def test_exchange_refuses_a_json_answer_to_a_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """An upstream that ignores `stream` gets relayed as JSON: the pass can't compare that with a stream."""
    original = ProxySystem._upstream  # pyright: ignore[reportPrivateUsage]

    def json_only(self: ProxySystem, request: httpx.Request) -> httpx.Response:
        original(self, request)
        return httpx.Response(200, json=completion_json("salut"))

    monkeypatch.setattr(ProxySystem, "_upstream", json_only)
    system = ProxySystem(LOADED, name="nona")
    c = _conversation(("user", "bonjour"))
    with pytest.raises(BenchError, match=f"conversation {c.id}: .*not an event stream"):
        system.exchange(c, Reply("salut", ("sa", "lut")))


def test_the_library_control_is_not_named_like_the_wire_system() -> None:
    assert NonaSystem().name == "nona-lib"


def test_one_run_builds_each_mode_once_and_the_control_has_its_own_cache() -> None:
    """The NER model is loaded once per run; the control scores the same configuration but never reads back
    the proxy run's detections."""
    builds = Builds()
    assert builds.loaded("disabled") is builds.loaded("disabled")
    shared = builds.loaded("disabled").profiles["default"]
    SYSTEMS["nona"](builds).payloads(_conversation(("user", "Rappelle Sami Trabelsi")))
    lib = SYSTEMS["nona-lib"](builds)
    assert isinstance(lib, NonaSystem)
    hits = shared._cache.hits  # pyright: ignore[reportPrivateUsage]
    lib.payloads(_conversation(("user", "Rappelle Sami Trabelsi")))
    assert shared._cache.hits == hits  # pyright: ignore[reportPrivateUsage]
    assert lib._nona._cache.hits == 0  # pyright: ignore[reportPrivateUsage]


def test_an_upstream_answer_is_not_needed_to_score() -> None:
    """The mock upstream answers with a minimal completion; the proxy restores it and the bench ignores it."""
    system = ProxySystem(LOADED, name="nona")
    assert system.payloads(_conversation(("user", "bonjour"))) == ["bonjour"]


def test_the_registry_runs_nona_through_the_proxy() -> None:
    nona = SYSTEMS["nona"](Builds())
    assert isinstance(nona, ProxySystem)
    assert nona.name == "nona"
    lib = SYSTEMS["nona-lib"](Builds())
    assert isinstance(lib, NonaSystem)
    assert lib.name == "nona-lib"


def test_dev_numbers_on_the_wire_match_the_library_path() -> None:
    """FR-21: the proxy adds nothing and loses nothing. Same `Nona` (built from the same config), one called
    directly, one through the proxy and a captured upstream: same summary, but for the system's name."""
    wire = summary(run(ProxySystem(LOADED, name="x"), "dev", DEV))
    lib = summary(run(NonaSystem(LOADED.profiles["default"].with_own_cache(), name="x"), "dev", DEV))
    assert wire.pop("restoration") is not None  # only the wire replays answers
    assert lib.pop("restoration") is None
    assert wire == lib


@pytest.mark.model
def test_dev_numbers_on_the_wire_match_the_library_path_with_ner() -> None:
    builds = Builds()
    wire_system = SYSTEMS["nona-ner"](builds)
    lib_system = SYSTEMS["nona-ner-lib"](builds)
    wire = summary(run(wire_system, "dev", DEV))
    lib = summary(run(lib_system, "dev", DEV))
    for key in ("system", "restoration"):
        wire.pop(key)
        lib.pop(key)
    assert wire == lib


def test_the_bench_loads_the_proxy_stack_only_for_a_system_that_needs_it() -> None:
    """`nona bench --systems identity` and the metrics don't import fastapi or OpenTelemetry."""
    import subprocess
    import sys

    code = "import sys, nona.bench.runner; print(sorted({'fastapi', 'opentelemetry'} & sys.modules.keys()))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "[]"


def test_nona_without_ner_records_the_phone_metadata_it_reads() -> None:
    """Its rules ship with Nona (the commit in the results), but phone numbers are parsed with
    `phonenumbers`, whose version isn't pinned (#152)."""
    from importlib import metadata

    builds = Builds()
    for name in ("nona", "nona-lib"):
        versions = SYSTEMS[name](builds).versions()  # pyright: ignore[reportAttributeAccessIssue]
        assert versions == {"phonenumbers": metadata.version("phonenumbers")}


@pytest.mark.parametrize("name", ["nona-ner", "nona-ner-lib"])
def test_nona_with_ner_records_the_model_revisions(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The weights are the pinned ones (`nona models pull` checks them by hash), so their revisions are known
    without loading them; the libraries that run them are recorded too (#152)."""
    from nona.models import ENCODER, GLINER

    disabled = Builds().loaded("disabled")
    monkeypatch.setattr(Builds, "loaded", lambda self, ner: dataclasses.replace(disabled, ner=True))
    versions = SYSTEMS[name](Builds()).versions()  # pyright: ignore[reportAttributeAccessIssue]
    assert versions["ner_model"] == f"{GLINER.repo}@{GLINER.revision}"
    assert versions["ner_encoder"] == f"{ENCODER.repo}@{ENCODER.revision}"
    assert {"gliner", "transformers", "torch", "tokenizers", "sentencepiece", "protobuf"} <= set(versions)
    assert "phonenumbers" in versions
