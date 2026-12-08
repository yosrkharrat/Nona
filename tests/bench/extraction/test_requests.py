"""What each system sends for an extraction request, and what its user sees of the answer (#157)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from nona.bench.dataset import Conversation, Turn
from nona.bench.extraction.requests import INSTRUCTION, request_messages, shown, with_instruction
from nona.bench.systems import SYSTEMS, Builds, IdentitySystem

CONV = Conversation(
    "x-1",
    ("fr",),
    "template",
    (),
    (),
    (
        Turn("user", "J'ai rendez-vous avec Sami Trabelsi demain à 15h.", (), ()),
        Turn("assistant", "Vous avez son numéro ?", (), ()),
        Turn("user", "Oui, le 98 123 456.", (), ()),
    ),
)


class _Masking:
    """A baseline that masks and can't restore, like Presidio's default anonymizer."""

    name = "masking"

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        return [t.text.replace("Sami Trabelsi", "<PERSON>") for t in conversation.turns]


def test_the_instruction_is_the_specs() -> None:
    assert INSTRUCTION.startswith("Today is Monday 7 December 2026. From the conversation, extract the")
    assert '"when": "YYYY-MM-DDTHH:MM"' in INSTRUCTION
    assert INSTRUCTION.endswith("Use null for anything the conversation doesn't give.")


def test_the_instruction_states_the_generators_today() -> None:
    """Third review of #162: the gold dates are read against `REFERENCE`; the model must be told the same."""
    from nona.bench.extraction.when import REFERENCE

    assert f"Today is {REFERENCE:%A} {REFERENCE.day} {REFERENCE:%B %Y}." in INSTRUCTION


def test_with_instruction_puts_it_first_as_a_system_turn() -> None:
    first, *rest = with_instruction(CONV).turns
    assert (first.role, first.text, first.mentions) == ("system", INSTRUCTION, ())
    assert tuple(rest) == CONV.turns


def test_raw_sends_the_instruction_then_the_conversation() -> None:
    messages = request_messages(IdentitySystem(), CONV)
    assert messages[0] == {"role": "system", "content": INSTRUCTION}
    assert messages[1:] == [{"role": t.role, "content": t.text} for t in CONV.turns]


def test_a_baseline_sends_its_payloads_after_the_instruction() -> None:
    messages = request_messages(_Masking(), CONV)
    assert messages[0]["content"] == INSTRUCTION
    assert messages[1]["content"] == "J'ai rendez-vous avec <PERSON> demain à 15h."


def test_through_the_proxy_the_instruction_is_unchanged_and_the_name_is_masked() -> None:
    messages = request_messages(SYSTEMS["nona"](Builds()), CONV)  # no NER: runs in CI
    assert messages[0] == {"role": "system", "content": INSTRUCTION}
    assert "Sami Trabelsi" not in json.dumps(messages, ensure_ascii=False)


def test_nona_shows_the_answer_restored() -> None:
    system = SYSTEMS["nona"](Builds())
    match = re.search(r"PERSON_\d+", request_messages(system, CONV)[1]["content"])
    assert match is not None
    answer = json.dumps({"who": match.group(), "when": "2026-12-08T15:00"})
    assert json.loads(shown(system, CONV, answer))["who"] == "Sami Trabelsi"


def test_a_system_that_cannot_restore_shows_the_answer_as_is() -> None:
    assert shown(_Masking(), CONV, '{"who": "<PERSON>"}') == '{"who": "<PERSON>"}'
    assert shown(IdentitySystem(), CONV, '{"who": "Sami"}') == '{"who": "Sami"}'


def test_a_restoring_system_restores_with_the_conversation() -> None:
    class _Restoring(_Masking):
        def restore(self, conversation: Conversation, answer: str) -> str:
            return answer.replace("<PERSON>", "Sami Trabelsi") + f" ({conversation.id})"

    assert shown(_Restoring(), CONV, "<PERSON>") == "Sami Trabelsi (x-1)"
