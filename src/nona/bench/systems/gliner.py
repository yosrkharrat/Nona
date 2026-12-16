"""The NER model as a baseline, to show what Nona's own layers add to it (#223).

- `gliner`: the pinned model (ADR-0008) asked for Nona's labels at Nona's threshold, on the text as written.
  Nothing else of Nona runs.
- `gliner-structured`: the same, plus Nona's structured recognizers (e-mail, phone, IP, IBAN, RIB, card,
  CIN): what someone gets by putting the model next to a set of patterns.

Neither has the gazetteer, the span cleaning and retyping of `core/recognizers/ner.py`, the de-Arabizi'd
view, cue-backed low scores, linking or look-ahead: that is the difference to `nona-ner-lib`.

Each turn is read on its own, and each span becomes `<TYPE>`, as Presidio's default anonymizer writes it.
Where two spans overlap the longer one is kept, the earlier one at equal length. An ORGANIZATION is written
as it is, as under Nona's default policy: masking it would count as over-masking that Nona doesn't have.
A long text is read in windows, as Nona reads it: the model ignores what comes after `max_words`.

Systems off the wire: no restoration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from nona.bench.dataset import Conversation
from nona.core.normalize import normalize
from nona.core.recognizers import Recognizer, default_recognizers
from nona.core.recognizers.ner import LABELS, NerModel, windows
from nona.core.types import EntityType, Span

THRESHOLD = 0.5  # ADR-0008, and `detection.ner_threshold`'s default
OVERLAP_WORDS = 32  # `NerRecognizer`'s default
_NAMES = frozenset({EntityType.PERSON, EntityType.LOCATION, EntityType.ORGANIZATION})


def structured_recognizers() -> list[Recognizer]:
    """Nona's default recognizers without the gazetteer: those that find no name, place or organization."""
    return [r for r in default_recognizers() if not r.supported_types & _NAMES]


class BareModelSystem:
    def __init__(
        self,
        model: NerModel,
        recognizers: Sequence[Recognizer] = (),
        *,
        name: str,
        versions: Mapping[str, str] | None = None,
        threshold: float = THRESHOLD,
        overlap_words: int = OVERLAP_WORDS,
    ) -> None:
        self._model = model
        self._recognizers = tuple(recognizers)
        self._name = name
        self._versions = dict(versions or {})
        self._threshold = threshold
        self._overlap = overlap_words

    @property
    def name(self) -> str:
        return self._name

    def versions(self) -> Mapping[str, str]:
        return self._versions

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        return [self._mask(turn.text) for turn in conversation.turns]

    def _spans(self, text: str) -> list[Span]:
        found: list[Span] = []
        labels = list(LABELS)
        for start, end in windows(text, self._model.max_words, self._overlap):
            for p in self._model.predict(text[start:end], labels, self._threshold):
                if p.label in LABELS and p.start < p.end:
                    found.append(Span(start + p.start, start + p.end, LABELS[p.label], p.score, "gliner"))
        if self._recognizers:
            doc = normalize(text)
            for recognizer in self._recognizers:
                found.extend(recognizer.detect(doc))
        kept: list[Span] = []
        for span in sorted(found, key=lambda s: (s.start - s.end, s.start)):  # longest first, then earliest
            if not any(span.overlaps(k) for k in kept):
                kept.append(span)
        return sorted(kept, key=lambda s: s.start)

    def _mask(self, text: str) -> str:
        parts: list[str] = []
        at = 0
        for span in self._spans(text):
            if span.type is EntityType.ORGANIZATION:
                continue
            parts += [text[at : span.start], f"<{span.type.value}>"]
            at = span.end
        return "".join([*parts, text[at:]])
