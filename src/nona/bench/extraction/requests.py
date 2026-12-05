"""The extraction request each system sends, and what its user sees of the answer (#157).

The instruction goes first, as a system turn: through the proxy it is part of the request Nona reads (it
holds no PII, so it reaches the upstream unchanged); for a baseline it is sent as is, ahead of the system's
payloads. What the user sees is the answer after the system's own restore step, if it has one: Nona's proxy
restores its placeholders, LLM Guard's `Deanonymize` restores its own, and a system without one (raw,
Presidio as configured) shows the answer as the model wrote it.
"""

from __future__ import annotations

from nona.bench.dataset import Conversation, Turn
from nona.bench.restoration import Exchanger, Reply
from nona.bench.systems import Restoring, System

INSTRUCTION = (
    "Today is Monday 7 December 2026. From the conversation, extract the appointment the user is arranging. "
    'Answer with one JSON object and nothing else: {"who": <the person\'s name as written in the '
    'conversation>, "when": "YYYY-MM-DDTHH:MM", "phone": <the person\'s phone number as written>}. '
    "Use null for anything the conversation doesn't give."
)


def with_instruction(conversation: Conversation) -> Conversation:
    """`conversation` with `INSTRUCTION` as its first turn, a system turn that mentions no one."""
    turns = (Turn("system", INSTRUCTION), *conversation.turns)
    return Conversation(
        conversation.id,
        conversation.languages,
        conversation.source,
        conversation.tags,
        conversation.entities,
        turns,
    )


def request_messages(system: System, conversation: Conversation) -> list[dict[str, str]]:
    """The chat messages the model is asked: what the upstream received through the proxy, otherwise the
    instruction followed by the system's payload for each turn."""
    if isinstance(system, Exchanger):
        return system.exchange(with_instruction(conversation)).messages
    payloads = system.payloads(conversation)
    return [
        {"role": "system", "content": INSTRUCTION},
        *({"role": t.role, "content": p} for t, p in zip(conversation.turns, payloads, strict=True)),
    ]


def shown(system: System, conversation: Conversation, answer: str) -> str:
    """What the user of `system` sees when the model answers `answer` to its request."""
    if isinstance(system, Exchanger):
        return system.exchange(with_instruction(conversation), Reply(answer)).received
    if isinstance(system, Restoring):
        return system.restore(conversation, answer)
    return answer
