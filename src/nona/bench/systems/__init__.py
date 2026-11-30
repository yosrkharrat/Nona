"""Systems under test: anything that turns a conversation into what an upstream LLM would receive.

A system sees a whole conversation and returns, for each turn, the text of that turn **as it is sent
upstream**. In the stateless Chat Completions flow (ADR-0002) the client re-sends the history with every
request, so turn `i` is sent upstream once per later request. Systems must be causal (ADR-0004): the payload
for turn `i` may depend only on turns `0..i`. The benchmark checks each turn's payload against the gold
mentions of that same turn (docs/design/05-dataset.md, section 6).

Every configuration lives in this package, so anyone can rerun it with `nona bench` (04 §F).
"""

from __future__ import annotations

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


class Builds:
    """The configs built for one `nona bench` run, one per `detection.ner` mode, so the NER model is loaded
    once however many systems use it, and released with the run."""

    def __init__(self) -> None:
        self._loaded: dict[str, Loaded] = {}

    def loaded(self, ner: Literal["required", "disabled"]) -> Loaded:
        if ner not in self._loaded:
            self._loaded[ner] = build(bench_config(ner))
        return self._loaded[ner]


def _nona(builds: Builds) -> System:
    """Nona as `nona serve` runs it with `detection.ner: disabled`: through the proxy, scored on what the
    upstream receives (FR-21). Runs without the `ner` extra (#109)."""
    return ProxySystem(builds.loaded("disabled"), name="nona")


def _nona_ner(builds: Builds) -> System:
    """The same with `detection.ner: required`: the NER model (ADR-0008). Needs the `ner` extra and
    `nona models pull`."""
    return ProxySystem(builds.loaded("required"), name="nona-ner")


def _library(ner: Literal["required", "disabled"], name: str) -> Callable[[Builds], System]:
    """The same `Nona` called as a library: the proxy taken out. `nona` and `nona-lib` must give the same
    numbers (#115); a difference is the proxy's. It gets a detection cache of its own, so it never reads
    back what the proxy run detected."""

    def make(builds: Builds) -> System:
        return NonaSystem(builds.loaded(ner).profiles["default"].with_own_cache(), name=name)

    return make


SYSTEMS: Mapping[str, Callable[[Builds], System]] = {
    "identity": lambda _: IdentitySystem(),
    "nona": _nona,
    "nona-ner": _nona_ner,
    "nona-lib": _library("disabled", "nona-lib"),
    "nona-ner-lib": _library("required", "nona-ner-lib"),
}

__all__ = [
    "SYSTEMS",
    "BenchError",
    "Builds",
    "IdentitySystem",
    "NonaSystem",
    "ProxySystem",
    "System",
    "bench_config",
]
