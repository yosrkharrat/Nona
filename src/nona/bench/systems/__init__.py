"""Systems under test: anything that turns a conversation into what an upstream LLM would receive.

A system sees a whole conversation and returns, for each turn, the text of that turn **as it is sent
upstream**. In the stateless Chat Completions flow (ADR-0002) the client re-sends the history with every
request, so turn `i` is sent upstream once per later request. Systems must be causal (ADR-0004): the payload
for turn `i` may depend only on turns `0..i`. The benchmark checks each turn's payload against the gold
mentions of that same turn (docs/design/05-dataset.md, section 6).

Every configuration lives in this package, so anyone can rerun it with `nona bench` (04 §F).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Protocol

from nona.bench.dataset import Conversation
from nona.bench.systems.identity import IdentitySystem
from nona.bench.systems.nona import NonaSystem
from nona.bench.systems.proxy import BenchError, ProxySystem, bench_config
from nona.config import Loaded, build


class System(Protocol):
    @property
    def name(self) -> str: ...

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        """One string per turn, in order: what the upstream LLM receives for that turn."""
        ...


@functools.cache
def _loaded(ner: Literal["required", "disabled"]) -> Loaded:
    """One build per mode, shared by the on-the-wire system and its library control: the NER model is
    loaded once, and both score the very same `Nona`."""
    return build(bench_config(ner))


def _nona() -> System:
    """Nona as `nona serve` runs it with `detection.ner: disabled`: through the proxy, scored on what the
    upstream receives (FR-21). Runs without the `ner` extra (#109)."""
    return ProxySystem(_loaded("disabled"), name="nona")


def _nona_ner() -> System:
    """The same with `detection.ner: required`: the NER model (ADR-0008). Needs the `ner` extra and
    `nona models pull`."""
    return ProxySystem(_loaded("required"), name="nona-ner")


def _library(ner: Literal["required", "disabled"], name: str) -> Callable[[], System]:
    """The same `Nona` called as a library: the proxy taken out. `nona` and `nona-lib` must give the same
    numbers (#115); a difference is the proxy's."""

    def make() -> System:
        return NonaSystem(_loaded(ner).profiles["default"], name=name)

    return make


SYSTEMS: Mapping[str, Callable[[], System]] = {
    "identity": IdentitySystem,
    "nona": _nona,
    "nona-ner": _nona_ner,
    "nona-lib": _library("disabled", "nona-lib"),
    "nona-ner-lib": _library("required", "nona-ner-lib"),
}

__all__ = ["SYSTEMS", "BenchError", "IdentitySystem", "NonaSystem", "ProxySystem", "System", "bench_config"]
