"""Systems under test: anything that turns a conversation into what an upstream LLM would receive.

A system sees a whole conversation and returns, for each turn, the text of that turn **as it is sent
upstream**. In the stateless Chat Completions flow (ADR-0002) the client re-sends the history with every
request, so turn `i` is sent upstream once per later request. Systems must be causal (ADR-0004): the payload
for turn `i` may depend only on turns `0..i`. The benchmark checks each turn's payload against the gold
mentions of that same turn (docs/design/05-dataset.md, section 6).

Every configuration lives in this package, so anyone can rerun it with `nona bench` (04 §F).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib import metadata
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from nona.bench.dataset import Conversation
from nona.bench.systems.identity import IdentitySystem
from nona.bench.systems.nona import NonaSystem

if (
    TYPE_CHECKING
):  # the proxy and config stack (fastapi, OpenTelemetry…) loads only for a system that needs it
    from nona.config import Loaded
    from nona.core.recognizers.ner import NerModel


class System(Protocol):
    @property
    def name(self) -> str: ...

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        """One string per turn, in order: what the upstream LLM receives for that turn."""
        ...


@runtime_checkable
class Described(Protocol):
    def versions(self) -> Mapping[str, str]:
        """What produced the payloads beyond Nona's own version, which every result records: model revisions,
        library versions (NFR-11, #152). Empty when there is nothing more."""
        ...


def installed(packages: Iterable[str]) -> dict[str, str]:
    """The installed version of each distribution, read from its metadata (nothing is imported)."""
    found: dict[str, str] = {}
    for package in packages:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = "not installed"
    return found


_NER_PACKAGES = ("gliner", "transformers", "torch", "tokenizers", "sentencepiece", "protobuf", "safetensors")


def _nona_versions(loaded: Loaded) -> dict[str, str]:
    """Nona's rules are its code (the results record the commit); phone numbers are parsed with
    `phonenumbers`, which isn't pinned. With NER: the pinned model revisions, the ones `nona models pull`
    checked by hash (loading checks the weights by size only), and the libraries that tokenize and run it."""
    versions = installed(["phonenumbers"])
    if not loaded.ner:
        return versions
    from nona.models import PINNED

    return {
        **versions,
        "ner_model": f"{PINNED.gliner.repo}@{PINNED.gliner.revision}",
        "ner_encoder": f"{PINNED.encoder.repo}@{PINNED.encoder.revision}",
        **installed(_NER_PACKAGES),
    }


@runtime_checkable
class Restoring(Protocol):
    """A system that puts back what it masked in a model's answer, as its users get it (a baseline's own
    restorer, #157). The on-the-wire systems restore through `Exchanger.exchange` instead."""

    def restore(self, conversation: Conversation, answer: str) -> str: ...


class BenchError(RuntimeError):
    """A conversation that can't be scored: the proxy refused it (fail closed) or failed (a 500 can be the
    harness's own mock upstream), or the upstream got something else than the conversation. The message
    names the conversation, the status and Nona's error code, never its text."""


class Builds:
    """The configs built for one `nona bench` run, one per `detection.ner` mode, so the NER model is loaded
    once however many of Nona's systems use it, and released with the run. The bare-model baselines share a
    second copy (`model`)."""

    def __init__(self) -> None:
        self._loaded: dict[str, Loaded] = {}
        self._model: NerModel | None = None

    def loaded(self, ner: Literal["required", "disabled"]) -> Loaded:
        if ner not in self._loaded:
            from nona.bench.systems.proxy import bench_config
            from nona.config import build

            self._loaded[ner] = build(bench_config(ner))
        return self._loaded[ner]

    def model(self) -> NerModel:
        """The pinned NER model for the bare-model baselines (`systems/gliner.py`), loaded once for both.
        Not the one inside `loaded("required")`: run those systems apart to keep one model in memory."""
        if self._model is None:
            from nona import models

            self._model = models.load_ner_model()
        return self._model


def _nona(builds: Builds) -> System:
    """Nona as `nona serve` runs it with `detection.ner: disabled`: through the proxy, scored on what the
    upstream receives (FR-21). Runs without the `ner` extra (#109)."""
    from nona.bench.systems.proxy import ProxySystem

    loaded = builds.loaded("disabled")
    return ProxySystem(loaded, name="nona", versions=_nona_versions(loaded))


def _nona_ner(builds: Builds) -> System:
    """The same with `detection.ner: required`: the NER model (ADR-0008). Needs the `ner` extra and
    `nona models pull`."""
    from nona.bench.systems.proxy import ProxySystem

    loaded = builds.loaded("required")
    return ProxySystem(loaded, name="nona-ner", versions=_nona_versions(loaded))


def _library(ner: Literal["required", "disabled"], name: str) -> Callable[[Builds], System]:
    """The same `Nona` called as a library: the proxy taken out. `nona` and `nona-lib` must give the same
    numbers (#115); a difference is the proxy's. It gets a detection cache of its own, so it never reads
    back what the proxy run detected."""

    def make(builds: Builds) -> System:
        loaded = builds.loaded(ner)
        nona = loaded.profiles["default"].with_own_cache()
        return NonaSystem(nona, name=name, versions=_nona_versions(loaded))

    return make


def _gliner(name: Literal["gliner", "gliner-structured"]) -> Callable[[Builds], System]:
    """The NER model as a baseline, alone or with Nona's structured recognizers (`systems/gliner.py`, #223).
    Needs the `ner` extra and `nona models pull`."""

    def make(builds: Builds) -> System:
        from nona.bench.systems.gliner import BareModelSystem, structured_recognizers
        from nona.models import PINNED

        recognizers = structured_recognizers() if name == "gliner-structured" else []
        versions = {
            **(installed(["phonenumbers"]) if recognizers else {}),
            "ner_model": f"{PINNED.gliner.repo}@{PINNED.gliner.revision}",
            "ner_encoder": f"{PINNED.encoder.repo}@{PINNED.encoder.revision}",
            **installed(_NER_PACKAGES),
        }
        return BareModelSystem(builds.model(), recognizers, name=name, versions=versions)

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
    "gliner": _gliner("gliner"),
    "gliner-structured": _gliner("gliner-structured"),
    "presidio": _presidio("default"),
    "presidio-fr": _presidio("fr"),
    "llmguard": _llmguard,
}

__all__ = [
    "SYSTEMS",
    "BenchError",
    "Builds",
    "Described",
    "IdentitySystem",
    "NonaSystem",
    "Restoring",
    "System",
]
