"""Telemetry hooks for the pipeline, with no dependency (ADR-0005).

The pipeline reports what it does to the observer of the current context: which stage runs, which recognizer,
the NER model's inference, a detection-cache hit or miss. The proxy installs one per request
(`nona.proxy.telemetry`) and turns it into spans and metrics; a library user gets the silent default.

The hooks take a closed enum, a recognizer name (set in code, never by the text) and a bool, so no text can
reach telemetry through them: PII-free by construction, not by care at each call site.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from enum import StrEnum
from typing import Protocol


class Stage(StrEnum):
    """The pipeline's stages, per message, and one DETECT more when the NER model reads a request's
    messages together (#166). Their spans are `nona.<value>`."""

    NORMALIZE = "normalize"
    DETECT = "detect"  # recognizers, propagation, resolution, look-ahead
    LINK = "link"
    REWRITE = "rewrite"


class Observer(Protocol):
    def stage(self, stage: Stage) -> AbstractContextManager[object]: ...

    def recognizer(self, name: str) -> AbstractContextManager[object]: ...

    def ner_inference(self) -> AbstractContextManager[object]:
        """One call of the model, which may read several texts."""
        ...

    def cache(self, *, hit: bool) -> None: ...


class _Silent:
    def stage(self, stage: Stage) -> AbstractContextManager[object]:
        return nullcontext()

    def recognizer(self, name: str) -> AbstractContextManager[object]:
        return nullcontext()

    def ner_inference(self) -> AbstractContextManager[object]:
        return nullcontext()

    def cache(self, *, hit: bool) -> None:
        return None


SILENT: Observer = _Silent()
_current: ContextVar[Observer] = ContextVar("nona_observer", default=SILENT)


def observer() -> Observer:
    """The observer of the current context (the silent one unless `observing` set another)."""
    return _current.get()


@contextmanager
def observing(watcher: Observer) -> Generator[None, None, None]:
    """Report the pipeline's work in this context to `watcher`."""
    token = _current.set(watcher)
    try:
        yield
    finally:
        _current.reset(token)
