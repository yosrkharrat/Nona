"""A `Nona` called as a library (`nona-lib`, `nona-ner-lib`): the control for the on-the-wire systems.

The whole conversation is anonymized with one shared mapping, causally (ADR-0004), so turn `i`'s payload is
what every later request sends for it. `nona` and `nona-ner` go through the proxy instead (`proxy.py`, FR-21);
the same `Nona` must give the same numbers both ways (#115).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from nona.bench.dataset import Conversation
from nona.core import Nona


class NonaSystem:
    def __init__(
        self, nona: Nona | None = None, *, name: str = "nona-lib", versions: Mapping[str, str] | None = None
    ) -> None:
        self._nona = nona or Nona()
        self._name = name
        self._versions = dict(versions or {})

    @property
    def name(self) -> str:
        return self._name

    def versions(self) -> Mapping[str, str]:
        return self._versions

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        return list(self._nona.anonymize_messages([turn.text for turn in conversation.turns]).texts)
