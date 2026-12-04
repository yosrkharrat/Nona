"""Core library: pure Python, no network or file I/O (docs/design/03-architecture.md, section 2)."""

from nona.core.normalize import NormalizedDoc, normalize
from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import (
    Anonymized,
    AnonymizedConversation,
    Mapping,
    Policy,
    Restored,
    StreamRestorer,
    restore,
    restore_counted,
)
from nona.core.types import Entity, EntityType, Span

__all__ = [
    "Anonymized",
    "AnonymizedConversation",
    "DetectorError",
    "Entity",
    "EntityType",
    "Mapping",
    "Nona",
    "NormalizedDoc",
    "Policy",
    "Restored",
    "Span",
    "StreamRestorer",
    "normalize",
    "restore",
    "restore_counted",
]
