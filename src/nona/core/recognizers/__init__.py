"""Recognizers: each one finds one family of personal data (02 §3, deep dive A).

A recognizer reads the normalized view (`NormalizedDoc.text`) and returns `Span`s in **original** offsets,
using `to_span`. Recognizers don't resolve overlaps or apply thresholds; the span resolver does that, so
recognizers can be combined freely (union first, recall first: NFR-5).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from nona.core.normalize import NormalizedDoc
from nona.core.recognizers.cin import CinRecognizer
from nona.core.recognizers.email import EmailRecognizer
from nona.core.recognizers.financial import CardRecognizer, IbanRecognizer, RibRecognizer
from nona.core.recognizers.gazetteer import GazetteerRecognizer
from nona.core.recognizers.ip import IpRecognizer
from nona.core.recognizers.ner import NerModel, NerPrediction, NerRecognizer
from nona.core.recognizers.phone import DEFAULT_REGIONS, PhoneRecognizer
from nona.core.recognizers.secret import SecretRecognizer
from nona.core.recognizers.span import to_span
from nona.core.types import EntityType, Span


class Recognizer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def supported_types(self) -> frozenset[EntityType]: ...

    def detect(self, doc: NormalizedDoc) -> list[Span]: ...


def default_recognizers(phone_regions: Sequence[str] = DEFAULT_REGIONS) -> list[Recognizer]:
    """The structured recognizers of FR-1 and the gazetteer, in a fixed order (determinism, ADR-0002).
    Not secrets: `Nona` finds those before any recognizer runs (`recognizers/secret.py`).
    `phone_regions` are the countries whose national phone formats are read (`detection.phone_regions`)."""
    return [
        EmailRecognizer(),
        PhoneRecognizer(phone_regions),
        IpRecognizer(),
        IbanRecognizer(),
        RibRecognizer(),
        CardRecognizer(),
        CinRecognizer(),
        GazetteerRecognizer(),
    ]


__all__ = [
    "CardRecognizer",
    "CinRecognizer",
    "EmailRecognizer",
    "GazetteerRecognizer",
    "IbanRecognizer",
    "IpRecognizer",
    "NerModel",
    "NerPrediction",
    "NerRecognizer",
    "PhoneRecognizer",
    "Recognizer",
    "RibRecognizer",
    "SecretRecognizer",
    "default_recognizers",
    "to_span",
]
