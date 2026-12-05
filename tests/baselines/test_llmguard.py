"""The LLM Guard baseline on real text (#146). Needs its own environment (`SETUP_HINT`); runs by hand, not
in CI, which would have to install torch and its model (~1.7 GB) a second time."""

from __future__ import annotations

import pytest

from nona.bench.systems.llmguard import SETUP_HINT, default_python

if not default_python().is_file():
    pytest.skip(SETUP_HINT, allow_module_level=True)

from nona.bench.dataset import Conversation, Turn
from nona.bench.systems import SYSTEMS, Builds, System


def _conv(*texts: str) -> Conversation:
    return Conversation("c-1", ("en",), "template", (), (), tuple(Turn("user", t, (), ()) for t in texts))


@pytest.fixture(scope="module")
def llmguard() -> System:
    return SYSTEMS["llmguard"](Builds())


def test_llmguard_replaces_an_email_with_a_numbered_placeholder(llmguard: System) -> None:
    (payload,) = llmguard.payloads(_conv("Write to sami.trabelsi@example.org please."))
    assert "sami.trabelsi@example.org" not in payload
    assert "[REDACTED_EMAIL_ADDRESS_1]" in payload


def test_placeholders_are_numbered_per_conversation(llmguard: System) -> None:
    first = llmguard.payloads(_conv("Mail a@example.org", "and b@example.org"))
    second = llmguard.payloads(_conv("Mail b@example.org"))
    assert "[REDACTED_EMAIL_ADDRESS_2]" in first[1]
    assert "[REDACTED_EMAIL_ADDRESS_1]" in second[0]  # a fresh vault: numbering starts again
