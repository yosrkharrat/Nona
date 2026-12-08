"""The LLM Guard baseline on real text (#146). Needs its own environment (`SETUP_HINT`); runs by hand
(`-m llmguard`), not in CI, which would have to install torch and its model (~1.7 GB) a second time."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from nona.bench.dataset import Conversation, Turn
from nona.bench.systems import SYSTEMS, Builds, System
from nona.bench.systems.llmguard import SETUP_HINT, default_python

pytestmark = pytest.mark.llmguard  # loads torch and a ~740 MB model in a second process: only when asked

if not default_python().is_file():
    pytest.skip(SETUP_HINT, allow_module_level=True)


def _conv(*texts: str) -> Conversation:
    return Conversation("c-1", ("en",), "template", (), (), tuple(Turn("user", t, (), ()) for t in texts))


@pytest.fixture(scope="module")
def suffix_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Where tldextract would cache a Public Suffix List it fetched: set before the one worker starts."""
    cache = tmp_path_factory.mktemp("tldextract") / "cache"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLDEXTRACT_CACHE", str(cache))
        yield cache


@pytest.fixture(scope="module")
def llmguard(suffix_cache: Path) -> Iterator[System]:
    system = SYSTEMS["llmguard"](Builds())  # one worker for the module: it holds the model
    yield system
    system.close()  # pyright: ignore[reportAttributeAccessIssue]


def test_llmguard_replaces_an_email_with_a_numbered_placeholder(llmguard: System) -> None:
    (payload,) = llmguard.payloads(_conv("Write to sami.trabelsi@example.org please."))
    assert "sami.trabelsi@example.org" not in payload
    assert "[REDACTED_EMAIL_ADDRESS_1]" in payload


def test_placeholders_are_numbered_per_conversation(llmguard: System) -> None:
    first = llmguard.payloads(_conv("Mail a@example.org", "and b@example.org"))
    second = llmguard.payloads(_conv("Mail b@example.org"))
    assert "[REDACTED_EMAIL_ADDRESS_2]" in first[1]
    assert "[REDACTED_EMAIL_ADDRESS_1]" in second[0]  # a fresh vault: numbering starts again


def test_the_e_mail_check_reads_the_bundled_suffix_list(llmguard: System, suffix_cache: Path) -> None:
    """Presidio's e-mail recognizer, inside LLM Guard, would fetch the live Public Suffix List and cache it:
    the run would then depend on the day and the network (#146 review)."""
    (payload,) = llmguard.payloads(_conv("Write to sami.trabelsi@example.org please."))
    assert "[REDACTED_EMAIL_ADDRESS_1]" in payload
    assert not suffix_cache.exists()


def test_the_worker_says_what_it_runs(llmguard: System) -> None:
    versions = llmguard.versions()  # pyright: ignore[reportAttributeAccessIssue]
    assert versions["llm-guard"] == "0.3.16"
    assert (
        versions["model"]
        == "Isotonic/deberta-v3-base_finetuned_ai4privacy_v2@9ea992753ab2686be4a8f64605ccc7be197ad794"
    )
    assert versions["worker_python"].startswith("3.12.")  # its own environment, not Nona's `python`
    expected = {"transformers", "torch", "presidio-analyzer", "spacy", "en-core-web-sm", "zh-core-web-sm"}
    assert expected | {"phonenumbers"} <= set(versions)


def test_llmguard_restores_its_own_placeholders(llmguard: System) -> None:
    conv = _conv("Write to sami.trabelsi@example.org please.")
    (payload,) = llmguard.payloads(conv)
    restored = llmguard.restore(conv, f"I will write to {payload.split()[2]}.")  # pyright: ignore[reportAttributeAccessIssue]
    assert restored == "I will write to sami.trabelsi@example.org."
