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
from typing import TYPE_CHECKING, Literal, Protocol

from nona.bench.dataset import Conversation
from nona.bench.systems.identity import IdentitySystem
from nona.bench.systems.nona import NonaSystem

if (
    TYPE_CHECKING
):  # the proxy and config stack (fastapi, OpenTelemetry…) loads only for a system that needs it
    from nona.config import Loaded


class System(Protocol):
    @property
    def name(self) -> str: ...

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        """One string per turn, in order: what the upstream LLM receives for that turn."""
        ...


class BenchError(RuntimeError):
    """A conversation that can't be scored: the proxy refused it (fail closed) or failed (a 500 can be the
    harness's own mock upstream), or the upstream got something else than the conversation. The message
    names the conversation, the status and Nona's error code, never its text."""


class Builds:
    """The configs built for one `nona bench` run, one per `detection.ner` mode, so the NER model is loaded
    once however many systems use it, and released with the run."""

    def __init__(self) -> None:
        self._loaded: dict[str, Loaded] = {}

    def loaded(self, ner: Literal["required", "disabled"]) -> Loaded:
        if ner not in self._loaded:
            from nona.bench.systems.proxy import bench_config
            from nona.config import build

            self._loaded[ner] = build(bench_config(ner))
        return self._loaded[ner]


def _nona(builds: Builds) -> System:
    """Nona as `nona serve` runs it with `detection.ner: disabled`: through the proxy, scored on what the
    upstream receives (FR-21). Runs without the `ner` extra (#109)."""
    from nona.bench.systems.proxy import ProxySystem

    return ProxySystem(builds.loaded("disabled"), name="nona")


def _nona_ner(builds: Builds) -> System:
    """The same with `detection.ner: required`: the NER model (ADR-0008). Needs the `ner` extra and
    `nona models pull`."""
    from nona.bench.systems.proxy import ProxySystem

    return ProxySystem(builds.loaded("required"), name="nona-ner")


def _library(ner: Literal["required", "disabled"], name: str) -> Callable[[Builds], System]:
    """The same `Nona` called as a library: the proxy taken out. `nona` and `nona-lib` must give the same
    numbers (#115); a difference is the proxy's. It gets a detection cache of its own, so it never reads
    back what the proxy run detected."""

    def make(builds: Builds) -> System:
        return NonaSystem(builds.loaded(ner).profiles["default"].with_own_cache(), name=name)

    return make


def _presidio(make: Literal["default", "fr"]) -> Callable[[Builds], System]:
    """A Presidio baseline (`systems/presidio.py`, #145): `BenchError` with the install command when the
    `bench` group is missing, before Presidio could download a model on its own."""

    def build(_: Builds) -> System:
        from nona.bench.systems import presidio

        if presidio.missing_group() is not None:
            raise BenchError(presidio.INSTALL_HINT)
        return presidio.presidio_default() if make == "default" else presidio.presidio_fr()

    return build


def _llmguard(_: Builds) -> System:
    """LLM Guard (`systems/llmguard.py`, #146), in its own environment: `BenchError` with the setup steps when
    it is missing."""
    from nona.bench.systems.llmguard import llmguard

    return llmguard()


SYSTEMS: Mapping[str, Callable[[Builds], System]] = {
    "identity": lambda _: IdentitySystem(),
    "nona": _nona,
    "nona-ner": _nona_ner,
    "nona-lib": _library("disabled", "nona-lib"),
    "nona-ner-lib": _library("required", "nona-ner-lib"),
    "presidio": _presidio("default"),
    "presidio-fr": _presidio("fr"),
    "llmguard": _llmguard,
}

__all__ = [
    "SYSTEMS",
    "BenchError",
    "Builds",
    "IdentitySystem",
    "NonaSystem",
    "System",
]
