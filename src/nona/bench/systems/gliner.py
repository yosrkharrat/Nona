"""The NER model as a baseline, to show what Nona's own layers add to it (#223).

- `gliner`: the pinned model (ADR-0008) asked for Nona's labels at Nona's threshold, on the text as written.
  Nothing else of Nona runs.
- `gliner-structured`: the same, plus Nona's structured recognizers (e-mail, phone, IP, IBAN, RIB, card,
  CIN): what someone gets by putting the model next to a set of patterns.

Neither has the gazetteer, the span cleaning and retyping of `core/recognizers/ner.py`, the de-Arabizi'd
view, cue-backed low scores, linking or look-ahead: that is the difference to `nona-ner-lib`.

Each turn is read on its own, and each span becomes `<TYPE>`, as Presidio's default anonymizer writes it.
Spans that overlap are masked together, under the type of the longest (at equal length, the first found:
the model's, then the recognizers' in their order, so only the tag can differ from Nona's): what any of them
found is never written. An ORGANIZATION is no span at all, as Nona's default policy writes it as
it is: masking it would count as over-masking that Nona doesn't have, and it must not hide a value found
under it. The model decodes flat, though, so an organization it scores higher can still hide a name inside
the model itself; how often was not measured. A recognizer's span counts from Nona's default `min_score`, so an order number the phone
recognizer scores low (`commande n° 24176705`) stays, as in Nona. A long text is read in windows, as Nona
reads it: the model ignores what comes after `max_words`.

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
MIN_SCORE = 0.5  # `Nona`'s default: what the resolver drops below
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

    def _found(self, text: str) -> list[Span]:
        """Every span to mask: the model's, but for organizations, and the recognizers' confident ones."""
        found: list[Span] = []
        labels = list(LABELS)
        for start, end in windows(text, self._model.max_words, self._overlap):
            for p in self._model.predict(text[start:end], labels, self._threshold):
                etype = LABELS.get(p.label)
                if etype in (None, EntityType.ORGANIZATION) or not 0 <= p.start < p.end <= end - start:
                    continue
                if not p.score >= self._threshold:  # a model that doesn't apply it; NaN too
                    continue
                found.append(Span(start + p.start, start + p.end, etype, min(p.score, 1.0), "gliner"))
        if self._recognizers:
            doc = normalize(text)
            for recognizer in self._recognizers:
                found.extend(s for s in recognizer.detect(doc) if s.score >= MIN_SCORE)
        return found

    def _mask(self, text: str) -> str:
        """`text` with each run of overlapping spans written as the `<TYPE>` of its longest span."""
        parts: list[str] = []
        at = 0
        group: list[Span] = []
        for span in [*sorted(self._found(text), key=lambda s: (s.start, -s.end)), None]:
            if group and (span is None or span.start >= max(s.end for s in group)):
                longest = min(group, key=lambda s: (s.start - s.end, s.start))
                parts += [text[at : group[0].start], f"<{longest.type.value}>"]
                at = max(s.end for s in group)
                group = []
            if span is not None:
                group.append(span)
        return "".join([*parts, text[at:]])
