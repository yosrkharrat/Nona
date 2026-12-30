"""NER recognizer: PERSON, LOCATION and ORGANIZATION from a GLiNER model (deep dive A layer 2, ADR-0008).

The model is **injected**: anything with the `NerModel` shape. `nona.models` loads the pinned GLiNER weights
and adapts them; tests pass a fake. So `nona.core` stays free of torch and file I/O, and loads without the
`ner` extra.

What this layer adds on top of the model:

- **The original text**, not the normalized view: normalizing folds case, and capitals are the model's best
  cue. Offsets are then original offsets already. One change is made, offset for offset (the de-Arabizi'd
  view, below).
- **Accents.** The model reads them joined to their letter (`composed`, #242), and its offsets are mapped
  back: the rules below, and the spans, are on the text as written.
- **Windows.** A model reads a bounded number of words (GLiNER: `max_len`, 384) and silently ignores the
  rest, so a name in the signature of a long email would leak. Long texts are cut into windows of at most
  `max_words` words that overlap by `overlap_words`, so a name cut by one window is whole in the next. Words
  are counted the way GLiNER splits them (a run of word characters, or any other single character), so a
  window never exceeds what the model reads.
- **The de-Arabizi'd view.** The model reads the text with Arabizi digits replaced by a letter, one for one
  (`3andi` → `aandi`, `9alli` → `qalli`), so offsets don't move. On `dev` it lowers leaks, over-masking and
  wrong splits together (ADR-0008). Only words that mix Latin letters with the Arabizi digits 2, 3, 5, 7, 9,
  each next to a letter, change: `15h`, `hamza23`, `B2B` and phone numbers stay as written. Combining
  the model's spans on both texts caught one more held-out name on `dev` for a second model call on every
  Arabizi message; ADR-0008 records it, and part 3 decides with the latency numbers.
- **Spans are cleaned** (ADR-0008, condition 2). A span is cut at words that are never names: honorifics (`Mme
  Islem` → `Islem`, `بالسيدة` too), the gazetteer's stopwords and pronouns (`I` in `I'll`), Darija words
  (`NEVER_NAMES`: `nomrou`, `Behi`, `9alli`), and Arabizi words with digits that aren't listed names
  (`ya5dem`, `Mo3ez`). A piece of a PERSON span that is no one is dropped (#158): words for people written in
  lowercase, with no honorific right before them (`the user`, `who`, `personne`: a system prompt is full of
  them, but `M. Personne` is a surname), or one Darija clock hour that a time word follows (`مع الحداش إلا
  ربع`; `مع الوحدة` may be a club). They never cut a span. Each piece left with a word of two letters or more
  is a span; a trailing particle is dropped. A listed name behind Arabic clitics loses them (`وسامي` →
  `سامي`), as in the gazetteer. The pieces are what the type, place and cue rules below work on. **But an
  Arabizi word is no sign of a non-name** (`Mo3ez`, `Na3ima Ka3bi`, `3li`): cleaning must never unmask one
  (fail closed, ADR-0003). So the Arabizi words cut out of a span are masked again, each on its own and never
  joined to another span (`Na3ima Ka3bi` → two placeholders, a split, never a leak): as a person when the span
  holds one, else typed like the model's span; from a low-score span, only those that look like a name (a
  capital or a leading Arabizi digit) and that a cue backs. Only the closed lists (`NEVER_NAMES`,
  `WORDS_FOR_PEOPLE`, `CLOCK_HOURS`, stopwords, honorifics) ever unmask a word.
- **Types** (ADR-0008, condition 1). The model often calls a person a place, and an Arabizi chunk a place.
  A LOCATION or ORGANIZATION span with a listed first name that isn't a common word, and isn't a listed city,
  is a PERSON (`Bilel Gharbi`); so is a LOCATION right after a person cue (`m3a Hazem Drira`, `with`, a
  greeting, an honorific). A LOCATION in lowercase Latin letters is dropped unless it is a listed city:
  `nomrou`, `ykhdmou 24/24`, `jardin` were the model's, and no gold place was. The conversation-level rule
  (a span that fits a known person) is in `core/pipeline.py`.
- **A threshold** (ADR-0008: 0.5). A span keeps the model's score, so the resolver's `min_score` still
  applies, and look-ahead only spreads words from confident spans (0.8, ADR-0004).
- **Cue-backed low scores** (deep dive A, layer 4: a context cue raises a weak candidate). In Arabizi the
  model often finds a name but scores it under 0.5 (`Hazem 9alli`: 0.46). A span from `cued_threshold`
  (0.2) up is kept, as a PERSON scored at the threshold, when every word is capitalized (Arabic always
  passes) and a cue backs it: a person cue before it, or a speech verb right after it (`9alli`, `قالي`,
  `said`, from #50's list). A cued span takes in the capitalized span right after it, spaces only between:
  in `m3a Mootez Jaouadi` the model scores `Mootez` 0.25 and `Jaouadi` 0.42, one name.
- **Batches** (#166). A model that has `predict_batch` reads the windows it is given together (`batches`),
  each distinct one once: a long text's own windows, and with `ahead` short messages of one request that
  aren't in the detection cache. A window is still read alone, whatever is batched with it: padding only
  moves the last digits of a score. `detect` asks the model for what `ahead` didn't read, so a batch only
  saves time.

A model error propagates; the pipeline turns it into `DetectorError` (fail closed, ADR-0003).
"""

from __future__ import annotations

import copy
import functools
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple, Protocol, cast

from nona.core.boundaries import PROCLITICS
from nona.core.canonical import ABD_PREFIXES, PARTICLES, canonical_tokens, is_honorific
from nona.core.normalize import NormalizedDoc, normalize
from nona.core.observe import observer
from nona.core.recognizers import gazetteer_data
from nona.core.recognizers.gazetteer import (
    ARABIC_STOP,
    COMMON,
    FIRST,
    LAST,
    NAME_PHRASE,
    NAMES,
    STOPWORDS,
    WEAK_PHRASE,
    cities,
    common_as_written,
    strip_clitics,
    unaccent,
)
from nona.core.types import EntityType, Span

NER = "ner"  # the detector name of model spans: `core/pipeline.py` corrects their types

# The labels asked of the model, and the type each one gives (ADR-0008).
LABELS: Mapping[str, EntityType] = {
    "person": EntityType.PERSON,
    "location": EntityType.LOCATION,
    "organization": EntityType.ORGANIZATION,
}

# GLiNER's whitespace splitter: a word is a run of word characters (joined by `-` or `_`), or one other
# non-space character. Windows count words this way so they fit what the model reads.
_MODEL_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
# A word inside a span: letters and digits with their marks, joined by an apostrophe or a hyphen. Dots and
# commas separate, so a glued `Dr.Sami` gives `Dr` then `Sami`. The Latin accents too: written as combining
# marks (NFD), they cut `Hélène` into `He`, `le`, `ne`, and the span at `le`, a stopword (#242). Never
# first in a word, or its capital would not be seen.
_ARABIC_MARKS = "\u0610-\u061a\u0640\u064b-\u065f\u0670"
_MARKS = "\u0300-\u036f" + _ARABIC_MARKS
_WORD_PART = rf"[\w{_ARABIC_MARKS}][\w{_MARKS}]*"
_SPAN_WORD = re.compile(rf"{_WORD_PART}(?:['\u2019-]{_WORD_PART})*")
_ARABIC_MARK = re.compile(rf"[{_ARABIC_MARKS}]")
_COMBINING = (
    "\u0300-\u036f\u0653-\u0655"  # marks that join a letter: the accents, the Arabic maddah and hamza
)
_ACCENTED = re.compile(rf"[^\W\d_][{_COMBINING}]+")
_LEFT_OVER = re.compile(rf"[{_COMBINING}]")

# The de-Arabizi'd view: each Arabizi digit becomes one letter, so offsets are unchanged.
_ARABIZI_LETTER = {"2": "a", "3": "a", "5": "k", "7": "h", "9": "q"}
_ALNUM_RUN = re.compile(r"[^\W_]+")

_NEVER_NAMES = frozenset(normalize(w).text for w in gazetteer_data.NEVER_NAMES)
_WORDS_FOR_PEOPLE = frozenset(t for w in gazetteer_data.WORDS_FOR_PEOPLE for t in canonical_tokens(w))
_CLOCK_HOURS = frozenset(t for w in gazetteer_data.CLOCK_HOURS for t in canonical_tokens(w))
# A time word right after the hour, on the same line; `و` may be glued, `إلا` written without hamza.
_TIME_AFTER_HOUR = re.compile(
    r"[ \t]*(?:"
    + "|".join(
        re.escape(normalize(t).text).replace(r"\ ", r"[ \t]*").replace("إ", "[إا]").replace("ة", "[ةه]")
        for t in gazetteer_data.TIME_AFTER_HOUR
    )
    + r")(?!\w)"
)
_ALEF = "\u0627"  # `ل` + `الحداش` is written `للحداش`: the article's alef goes
# Honorifics that are also everyday words: `si personne ne répond`, `tell me who` aren't titles (#158).
_EVERYDAY_TITLES = frozenset({"si", "me"})
_TITLE_GAP = re.compile(r"[\s.\"'«»“”()\[\]]*")  # between an honorific and the name it titles
_ELISIONS = frozenset({"l", "d", "qu", "j", "n", "s"})  # `l'utilisateur`, `d'utilisateurs`, `user's`
_CITIES = frozenset(unaccent(normalize(c).text) for c in gazetteer_data.CITIES)
_NAME_PARTICLES = PARTICLES | ABD_PREFIXES
# Streets, districts and organizations are named after people (`rue Mohamed Ali`, `Clinique Ahmed Ben Salem`,
# `شارع الحبيب بورقيبة`): a span that starts with one of these words, or comes right after one, keeps the
# model's type.
_HEADS = frozenset(
    normalize(w).text
    for w in (
        "rue", "avenue", "av", "boulevard", "bd", "route", "impasse", "place", "cité", "cite", "street", "st",
        "road", "clinique", "pharmacie", "hôpital", "hopital", "cabinet", "société", "societe", "ste", "sarl",
        "banque", "bank", "école", "ecole", "lycée", "lycee", "université", "universite", "institut",
        "centre", "center", "hôtel", "hotel", "café", "cafe", "restaurant", "clinic", "pharmacy", "hospital",
        "school", "company",
        "شارع", "نهج", "طريق", "حي", "ساحة", "مستشفى", "مصحة", "صيدلية", "شركة", "بنك", "مدرسة", "معهد",
        "جامعة", "مقهى", "نزل",
    )
)  # fmt: skip
# Speech and contact verbs right after a name (#50): `Hazem 9alli`, `Aymen kallamni`, `سامي قالي`.
_SPEECH_AFTER = re.compile(
    r"[ \t]+(?:"
    + "|".join(re.escape(normalize(v).text) for v in gazetteer_data.SPEECH_VERBS)
    + r"|said|a dit|m['\u2019]a dit)(?!\w)"
)
# What makes the next name a person: the gazetteer's strong and weak phrases (`je m'appelle`, `m3a`,
# greetings), and `with`, `avec`, `مع` ("with": a meeting is with someone). Matched on the folded text.
_WITH = re.compile(r"(?<!\w)(?:with|avec|مع|ma3)[ \t]*\Z")
_GAP = re.compile(r"[ \t]+")
# French and English ordinals (`2eme`, `2nd`): cut like Arabizi words, but not masked again. Not `er`, `em`,
# `rd` or `nd` after a 3, which Darija words are (`5er`, `3em`, `3rd` "offer", `3nd` "at").
_ORDINAL = re.compile(r"\d+(?:emes?|iemes?|iems?|ndes?)|2nds?|[579]ths?", re.IGNORECASE)
# The family name right after a first name (#83): `ben` and a word, with what may stand between them (`ben el
# kahla`, `ben abd allah`), or one word. Whole, and not the start of an e-mail. One class of characters: the
# tatweel is both a letter and a mark, and two ways to match it take exponential time.
_FAMILY = re.compile(
    r"[^\S\r\n]+(?P<family>(?P<ben>ben[^\S\r\n]+(?:(?:el|al|abd|abdel|haj|hadj|cheikh)[^\S\r\n]+)*)?"
    rf"(?P<word>(?:m['\u2019])?[\w{_MARKS}]+))(?![\w{_MARKS}@])",
    re.IGNORECASE,
)
_SURNAMES = LAST - FIRST - COMMON
RULES_VERSION = 19  # part of the fingerprint: bump it when cleaning or typing changes, so cached spans go


# One model call reads at most this many texts and, counting each as long as the longest, this size (#166,
# `size`). The model's time and memory follow the longest text of the batch, in subtokens and in words: an
# unbroken string (a token, base64, a hash) is one word but hundreds of subtokens, and a line of emoji or
# dashes is a word per symbol. So a text's size is its characters, each word counting for at least WORD_CHARS.
# Counting only words, seven short messages next to a long token took 5 times longer than one by one; counting
# only characters, twice as long next to a line of emoji.
BATCH_TEXTS = 8
BATCH_SIZE = 1500
WORD_CHARS = 6


class NerPrediction(NamedTuple):
    start: int  # character offsets in the text given to `predict`
    end: int
    label: str
    score: float


class NerModel(Protocol):
    @property
    def identity(self) -> str:
        """Model id and revision: part of the detection-cache key, so a new model never reuses spans."""
        ...

    @property
    def max_words(self) -> int:
        """How many words (counted like `_MODEL_WORD`) the model reads in one call."""
        ...

    def predict(self, text: str, labels: Sequence[str], threshold: float) -> Sequence[NerPrediction]: ...


class BatchNerModel(NerModel, Protocol):
    """A model that also reads several texts in one call. Optional: without it, texts are read one by one."""

    def predict_batch(
        self, texts: Sequence[str], labels: Sequence[str], threshold: float
    ) -> Sequence[Sequence[NerPrediction]]:
        """What `predict` gives for each text, in order."""
        ...


class NerRecognizer:
    """Spans from an NER model, windowed over long texts (module docstring)."""

    def __init__(
        self, model: NerModel, *, threshold: float = 0.5, cued_threshold: float = 0.2, overlap_words: int = 32
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if not 0.0 < cued_threshold <= threshold:
            raise ValueError("cued_threshold must be in (0, threshold]")
        if not 0 <= overlap_words < model.max_words // 2:
            raise ValueError("overlap_words must be at least 0 and under half the model's max_words")
        self._model = model
        self._threshold = threshold
        self._cued = cued_threshold
        self._overlap = overlap_words
        self._read: Mapping[str, Sequence[NerPrediction]] = {}  # windows read ahead (`ahead`)

    @property
    def name(self) -> str:
        return NER

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset(LABELS.values())

    @property
    def fingerprint(self) -> str:
        labels = ",".join(f"{k}={v.value}" for k, v in LABELS.items())
        return (
            f"model={self._model.identity};threshold={self._threshold};cued={self._cued};labels={labels};"
            f"max_words={self._model.max_words};overlap={self._overlap};rules={RULES_VERSION}"
        )

    @property
    def batches(self) -> bool:
        """Whether the model reads texts together. Only if its own class defines `predict_batch`: a subclass
        or a wrapper that changes `predict` alone must not be bypassed (as for `recognizer_fingerprint`)."""
        return "predict_batch" in type(self._model).__dict__

    def ahead(self, texts: Iterable[str]) -> NerRecognizer:
        """This recognizer, with the model's predictions on `texts` already made, in batches."""
        ready = copy.copy(self)
        ready._read = self._predict(view for text in texts for _, view in self._windows(composed(text)[0]))
        return ready

    def _windows(self, text: str) -> list[tuple[int, str]]:
        """Where each window of `text` (`composed`) starts, and what the model reads there."""
        view = model_view(text)
        return [(a, view[a:b]) for a, b in windows(text, self._model.max_words, self._overlap)]

    def _predict(self, views: Iterable[str]) -> dict[str, Sequence[NerPrediction]]:
        """The model's predictions on each distinct window. One `ner_inference` per model call."""
        found: dict[str, Sequence[NerPrediction]] = {}
        distinct = list(dict.fromkeys(views))
        if not self.batches:
            for view in distinct:
                with observer().ner_inference():
                    found[view] = list(self._model.predict(view, list(LABELS), self._cued))
            return found
        model = cast(BatchNerModel, self._model)
        for group in batched(distinct):
            with observer().ner_inference():
                answers = [list(a) for a in model.predict_batch(group, list(LABELS), self._cued)]
            found.update(zip(group, answers, strict=True))  # an answer missing is an error: fail closed
        return found

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        text = doc.original
        places: list[tuple[int, int]] | None = None  # listed cities, original offsets: computed when needed
        best: dict[tuple[int, int, EntityType], float] = {}
        cued: set[tuple[int, int, EntityType]] = set()
        pieces: set[tuple[int, int, EntityType]] = set()  # uncued low spans, kept only once joined
        high: set[tuple[int, int, EntityType]] = set()  # spans at the threshold or above: always kept
        remasked: set[tuple[int, int, EntityType]] = set()  # Arabizi words masked again: kept, never joined
        read, origin = composed(text)
        views = self._windows(read)
        rest = self._predict(view for _, view in views if view not in self._read)
        for w_start, view in views:
            for p in rest[view] if view in rest else self._read[view]:
                etype = LABELS.get(p.label)
                if etype is None or p.score < self._cued or not 0 <= p.start < p.end <= len(view):
                    continue
                start, end = w_start + p.start, w_start + p.end
                if origin is not None:
                    start, end = origin[start], origin[end]
                if etype is not EntityType.PERSON and places is None:
                    places = [doc.to_original(s, e) for s, e, _ in cities(doc)]
                low = p.score < self._threshold
                person = False  # a piece of this prediction is a person
                for piece in clean(text, start, end, person=etype is EntityType.PERSON):
                    t = retype(text, *piece, etype, places or [], cue_at=start)
                    if t is None or (
                        low and (t is EntityType.ORGANIZATION or _place(text, *piece, places or []))
                    ):
                        continue
                    # A place span keeps its honorifics; once it is a person, they are trimmed (`Mme Islem`).
                    parts = clean(text, *piece) if t is EntityType.PERSON and etype is not t else [piece]
                    for a, b in parts:
                        if low:
                            if not _capitalized(text[a:b]):
                                # the first name only, never joined: the pipeline masks the family name (#83)
                                first = _first_name(text, a, b, cued=_person_cue(text, a))
                                if first is not None:
                                    key, person = (a, first, EntityType.PERSON), True
                                    remasked.add(key)
                                    best[key] = max(best.get(key, 0.0), self._threshold)
                                continue
                            key, score = (a, b, EntityType.PERSON), self._threshold
                            backed = (
                                _person_cue(text, a)
                                or _person_cue(text, start)
                                or _speech_after(text, b)
                                or _first_name(text, a, len(text)) is not None
                            )
                            (cued if backed else pieces).add(key)
                        else:
                            key, score = (a, b, t), min(p.score, 1.0)
                            high.add(key)
                        person = person or key[2] is EntityType.PERSON
                        best[key] = max(best.get(key, 0.0), score)
                for a, b in arabizi_cuts(text, start, end):  # masked again: it may be a name
                    t = EntityType.PERSON if person else retype(text, a, b, etype, places or [], cue_at=start)
                    if not low:
                        key, score = (a, b, t or etype), min(p.score, 1.0)  # fail closed: never dropped
                    elif (
                        t is not None
                        and t is not EntityType.ORGANIZATION
                        and _looks_like_a_name(text[a:b])
                        and not _place(text, a, b, places or [])
                        and (_person_cue(text, a) or _person_cue(text, start) or _speech_after(text, b))
                    ):
                        key, score = (a, b, EntityType.PERSON), self._threshold
                    else:
                        continue
                    remasked.add(key)
                    best[key] = max(best.get(key, 0.0), score)
        joined = _join_cued(text, best, cued - remasked, pieces - cued - high - remasked, remasked)
        return [Span(s, e, t, score, self.name) for (s, e, t), score in joined]


def _join_cued(
    text: str,
    best: dict[tuple[int, int, EntityType], float],
    cued: set[tuple[int, int, EntityType]],
    pieces: set[tuple[int, int, EntityType]],
    remasked: set[tuple[int, int, EntityType]],
) -> list[tuple[tuple[int, int, EntityType], float]]:
    """Spans sorted, with each cued span joined to the capitalized PERSON span right after it, spaces only
    between: a cue introduces one name, which the model may score in pieces (`m3a Mootez Jaouadi`: 0.25 and
    0.42). `pieces` (low, uncued) are only kept when joined that way."""
    joined: list[tuple[tuple[int, int, EntityType], float]] = []
    for key, score in sorted(best.items()):
        if joined:
            (a, b, t), prev = joined[-1]
            if (
                t is EntityType.PERSON
                and key not in remasked  # one word, never part of a longer span (`arabizi_cuts`)
                and (a, b, t) in cued
                and key[2] is EntityType.PERSON
                and key[0] > b
                and _GAP.fullmatch(text, b, key[0])
                and _capitalized(text[key[0] : key[1]])
            ):
                joined[-1] = ((a, key[1], EntityType.PERSON), max(prev, score))
                cued.add(joined[-1][0])
                continue
        if key not in pieces:
            joined.append((key, score))
    return joined


def windows(text: str, max_words: int, overlap: int) -> list[tuple[int, int]]:
    """Character ranges of at most `max_words` model words, overlapping by `overlap` words, covering `text`.

    Cut between words, never inside one. A text that fits is one window.
    """
    if max_words < 1 or not 0 <= overlap < max_words:
        raise ValueError("need max_words >= 1 and 0 <= overlap < max_words")
    words = [m.span() for m in _MODEL_WORD.finditer(text)]
    if len(words) <= max_words:
        return [(0, len(text))] if words else []
    out: list[tuple[int, int]] = []
    step = max_words - overlap
    first = 0
    while True:
        last = min(first + max_words, len(words)) - 1
        out.append((words[first][0], words[last][1]))
        if last == len(words) - 1:
            return out
        first += step


def size(text: str) -> int:
    """What a text costs the model, in characters (`BATCH_SIZE`)."""
    return max(len(text), WORD_CHARS * len(_MODEL_WORD.findall(text)))


def batched(texts: Iterable[str]) -> list[list[str]]:
    """`texts` in groups for one model call each (`BATCH_TEXTS`, `BATCH_SIZE`), smallest first, so texts of
    about the same size go together and little is padding."""
    groups: list[list[str]] = []
    for n, text in sorted((size(t), t) for t in texts):
        if groups and len(groups[-1]) < BATCH_TEXTS and (len(groups[-1]) + 1) * n <= BATCH_SIZE:
            groups[-1].append(text)
        else:
            groups.append([text])
    return groups


def composed(text: str) -> tuple[str, list[int] | None]:
    """`text` with each accent written as a combining mark (NFD) joined to its letter, or dropped when no such
    letter exists, and the original offset of each character and of the end; `None` when nothing changes. The
    model splits words at those marks: it read `Hélène` as five words, and missed the name (#242)."""
    out: list[str] = []
    origin: list[int] = []
    pos = 0
    for m in _ACCENTED.finditer(text):
        letter = _LEFT_OVER.sub("", unicodedata.normalize("NFC", m.group()))
        # one character for one letter: NFC spells a few Indic and Hebrew ones with two
        out += [text[pos : m.start()], letter if len(letter) == 1 else m.group()[0]]
        origin += [*range(pos, m.start()), *([m.start()] * len(out[-1]))]
        pos = m.end()
    if not out:
        return text, None
    return "".join(out) + text[pos:], [*origin, *range(pos, len(text) + 1)]


def model_view(text: str) -> str:
    """The text as the model reads it: Arabizi digits replaced by a letter, offset for offset (module
    docstring). `3andi m3a Sami` → `aandi maa Sami`."""
    return _ALNUM_RUN.sub(lambda m: _de_arabizi(m.group()) if arabizi(m.group()) else m.group(), text)


def _de_arabizi(word: str) -> str:
    return "".join(_ARABIZI_LETTER.get(c, c) for c in word)


def arabizi(word: str) -> bool:
    """A word mixing Latin letters with Arabizi digits (2 3 5 7 9), each digit next to a letter, with at least
    two letters, not all capitals: `3andi`, `9alli`, `y5allik`. Not `15h`, `3h`, `hamza23`, `4G`, `B2B`."""
    letters = 0
    for i, c in enumerate(word):
        if c.isdigit():
            if c not in _ARABIZI_LETTER:
                return False
            if not ((i > 0 and _latin(word[i - 1])) or (i + 1 < len(word) and _latin(word[i + 1]))):
                return False
        elif _latin(c):
            letters += 1
        else:
            return False
    return letters >= 2 and letters < len(word) and not word.isupper()


def _latin(c: str) -> bool:
    return c.isascii() and c.isalpha()


@functools.lru_cache(maxsize=8192)
def never_name(word: str, *, honorific: bool = True) -> bool:
    """Whether a written word can't be (part of) a name (module docstring), from closed lists: an honorific,
    also behind Arabic clitics (`بالسيدة`), or a stopword or Darija word that isn't a listed name. With
    `honorific=False`, honorifics don't count: a place may hold one (`rue Dr Ali Belhouane`)."""
    folded = normalize(word).text
    if _honorific(word):
        return honorific
    tokens = canonical_tokens(word)
    listed = bool(tokens) and tokens <= NAMES
    if word in ARABIC_STOP:
        return True
    return (folded in STOPWORDS or folded in _NEVER_NAMES) and not listed


def _key(word: str) -> str | None:
    """The one canonical token of `word`, past an elision or a possessive (`l'utilisateur`, `user's`), or
    `None` (two tokens, or a listed name)."""
    tokens = canonical_tokens(word)
    if not tokens or tokens <= NAMES:
        return None
    tokens -= _ELISIONS
    return next(iter(tokens)) if len(tokens) == 1 else None


@functools.lru_cache(maxsize=8192)
def _word_for_people(word: str) -> bool:
    """`user`, `who`, `personne` (`WORDS_FOR_PEOPLE`), written in lowercase: a capital may be a surname."""
    return word == word.lower() and _key(word) in _WORDS_FOR_PEOPLE


@functools.lru_cache(maxsize=8192)
def _clock_hour(word: str) -> bool:
    """A Darija clock hour (`CLOCK_HOURS`), also without hamza or with a heh for the taa marbuta (`الاربعه`)
    and behind up to two Arabic clitics (`بالخمسة`); `لحداش` and `للحداش` are `الحداش` with the article's
    alef gone."""
    key = _key(word)
    if key is None:
        return False
    for n in (0, 1, 2):
        rest = key[n:]
        if (
            len(key) > n
            and all(c in PROCLITICS for c in key[:n])
            and (rest in _CLOCK_HOURS or (rest[:1] == "ل" and _ALEF + rest in _CLOCK_HOURS))
        ):
            return True
    return False


def _titled(text: str, start: int) -> bool:
    """An honorific is the word right before `start`, with only spaces, line breaks, dots, quotes or brackets
    between them (`M. Personne`, `M.client`, `«Mme» client`, `السيد الوحدة`)."""
    before = text[max(0, start - 30) : start]
    words = list(_SPAN_WORD.finditer(before))
    if not words or _TITLE_GAP.fullmatch(before, words[-1].end()) is None:
        return False
    word = words[-1].group()
    return _honorific(word) and normalize(word).text not in _EVERYDAY_TITLES


def _not_a_person(text: str, piece: Sequence[tuple[int, int]]) -> bool:
    """A piece of a PERSON span that is no one (#158), with no honorific right before it (`M. personne` is a
    surname): words for people in lowercase (`the user`), or one Darija clock hour that a time word follows
    (`مع الحداش إلا ربع`, not `مع الوحدة`). Anything else stays masked (fail closed)."""
    a, b = piece[0][0], piece[-1][1]
    if _titled(text, a):
        return False
    if all(_word_for_people(text[s:e]) for s, e in piece):
        return True
    return (
        len(piece) == 1
        and _clock_hour(text[a:b])
        and _TIME_AFTER_HOUR.match(normalize(text[b : b + 30]).text) is not None
    )


@functools.lru_cache(maxsize=8192)
def _arabizi_cut(word: str) -> bool:
    """An Arabizi word that isn't a listed name or a never-name: a span is cut there for its rules
    (module docstring)."""
    if never_name(word) or not arabizi(word):
        return False
    tokens = canonical_tokens(word)
    return not (tokens and tokens <= NAMES)


def arabizi_cuts(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """The `_arabizi_cut` words of a span, one by one. A run of them as one span could partly overlap another
    recognizer's name and lose to it, cut to pieces (#89): one word is inside another span or apart."""
    return [
        m.span()
        for m in _SPAN_WORD.finditer(text, start, end)
        if _arabizi_cut(m.group()) and not _ORDINAL.fullmatch(m.group())
    ]


def _honorific(word: str) -> bool:
    """An honorific, also behind up to two Arabic clitics (`بالسيدة`)."""
    folded = normalize(word).text
    return is_honorific(word) or (folded[:1] in PROCLITICS and _clitic_honorific(folded))


def _clitic_honorific(folded: str) -> bool:
    """`بالسيدة` (ب + السيدة), `وللسيد`: up to two clitics before an Arabic honorific."""
    return any(
        all(c in PROCLITICS for c in folded[:n]) and is_honorific(folded[n:])
        for n in (1, 2)
        if len(folded) > n
    )


def clean(text: str, start: int, end: int, *, person: bool = True) -> list[tuple[int, int]]:
    """The pieces of a model span that may be names (module docstring): cut at never-name words, without a
    trailing particle or clitics before a listed Arabic name, each with a word of two letters or more.
    Honorifics cut only a PERSON span (`person`), and a piece of a PERSON span that is no one goes
    (`_not_a_person`, #158)."""
    words = [(m.start(), m.end()) for m in _SPAN_WORD.finditer(text, start, end)]
    pieces: list[list[tuple[int, int]]] = [[]]
    for a, b in words:
        if never_name(text[a:b], honorific=person) or _arabizi_cut(text[a:b]):
            pieces.append([])
        else:
            pieces[-1].append((a, b))
    out: list[tuple[int, int]] = []
    for piece in pieces:
        while piece and normalize(text[piece[-1][0] : piece[-1][1]]).text in _NAME_PARTICLES:
            piece.pop()
        if not piece or not any(sum(c.isalpha() for c in text[a:b]) >= 2 for a, b in piece):
            continue
        if person and _not_a_person(text, piece):
            continue
        a = piece[0][0]
        first = normalize(text[a : piece[0][1]]).text
        _, clitics = strip_clitics(first, None)
        if clitics and not canonical_tokens(text[a : piece[0][1]]) <= NAMES:
            a = _past_letters(text, a, clitics)
        out.append((a, piece[-1][1]))
    return out


def _past_letters(text: str, i: int, n: int) -> int:
    """The offset after `n` letters from `i`, skipping the Arabic marks that normalizing drops."""
    while n:
        i += 1
        n -= 1
        while i < len(text) and _ARABIC_MARK.match(text[i]):
            i += 1
    return i


def retype(
    text: str,
    start: int,
    end: int,
    etype: EntityType,
    places: Sequence[tuple[int, int]],
    cue_at: int | None = None,
) -> EntityType | None:
    """The type a cleaned model span gets, or `None` to drop it (module docstring). `cue_at` is where the
    model's span started, before cleaning: a cue is looked for there and before the piece itself."""
    if etype is EntityType.PERSON:
        return etype
    surface = text[start:end]
    cue_at = start if cue_at is None else cue_at
    if _place(text, start, end, places, cue_at):
        return etype
    if _listed_first_name(surface):
        return EntityType.PERSON
    first = _SPAN_WORD.match(surface)
    leading = first is not None and _honorific(first.group())  # `Mme Islem`, typed a place
    cued = _person_cue(text, cue_at) or _person_cue(text, start) or leading
    if etype is EntityType.LOCATION and cued:
        return EntityType.PERSON
    if (
        etype is EntityType.LOCATION
        and any(_latin(c) for c in composed(surface)[0])
        and surface == surface.lower()
    ):
        return None
    return etype


def _place(
    text: str, start: int, end: int, places: Sequence[tuple[int, int]], cue_at: int | None = None
) -> bool:
    """Whether a span is a place or an organization whatever names it holds: a listed city, or a head word
    (`rue`, `Clinique`, `شارع`) as its first word or right before it (`place_or_org`)."""
    surface = text[start:end]
    if any(a < end and start < b for a, b in places) or unaccent(normalize(surface).text) in _CITIES:
        return True
    return place_or_org(text, start, end) or (cue_at is not None and place_or_org(text, cue_at, end))


def place_or_org(text: str, start: int, end: int) -> bool:
    """A span that starts with a place or organization head word, or right after one: `rue Mohamed Ali`,
    `Clinique Ahmed Ben Salem`, `à la Clinique` + `Ahmed Ben Salem`. Such a span is named after someone, and
    keeps the model's type (`core/pipeline.py` too)."""
    first = _SPAN_WORD.match(text, start, end)
    if first is not None and normalize(first.group()).text in _HEADS:
        return True
    before = normalize(text[max(0, start - 30) : start]).text.split()
    return bool(before) and before[-1].rstrip(".") in _HEADS and text[start - 1 : start] in " \t"


def _listed_first_name(surface: str) -> bool:
    return any(
        (tokens := canonical_tokens(m.group()))
        and tokens <= FIRST
        and not any(common_as_written(t, _cased(m.group())) for t in tokens)
        for m in _SPAN_WORD.finditer(surface)
    )


def first_name_at(text: str, start: int, end: int) -> frozenset[str] | None:
    """The tokens of the word at `start` when it is a listed first name, in any case."""
    m = _SPAN_WORD.match(text, start, end)
    tokens = canonical_tokens(m.group()) if m else frozenset[str]()
    return tokens if tokens and tokens <= FIRST else None


def _looks_like_a_name(surface: str) -> bool:
    """Every word starts with a capital or an Arabizi digit (`Mo7sen`, `3li`)."""
    return all(w[:1].isupper() or w[:1] in _ARABIZI_LETTER for w in _SPAN_WORD.findall(surface))


def _capitalized(surface: str) -> bool:
    """Every word starts with a capital, in scripts that have them: what a name looks like when the model is
    unsure. Arabic has no capitals, so an Arabic word always passes."""
    return all(not _cased(w) or w[0].isupper() for w in _SPAN_WORD.findall(surface))


def family_after(text: str, end: int) -> tuple[int, int] | None:
    """The family name right after a name that ends at `end`, spaces only between (#83): `ben` and a word
    (`Mootez ben zghal`; right after a name, always a family name in Darija, the owner's word of 2026-12-30),
    or a listed surname in lowercase that is neither a first name nor a common word (`Mootez trabelsi`).
    Nothing else tells one from a word: `Sami zghal` is written like `Sami barcha`."""
    m = _FAMILY.match(text, end)
    if m is None or unicodedata.normalize("NFKC", text[m.end() : m.end() + 1])[:1].isalnum():
        return None  # `™` normalizes to letters: restore would not write a value glued to it (`word_char`)
    word = re.sub("['\u2019]", "", composed(m["word"])[0])  # `ben m'rad`
    if m["ben"]:  # `cheikh` and `haj` are honorifics elsewhere
        found = len(word) >= 3 and (word.isalpha() or arabizi(word)) and not never_name(word, honorific=False)
    else:
        found = word.isalpha() and word.islower() and bool(t := canonical_tokens(word)) and t <= _SURNAMES
    return m.span("family") if found else None


def _first_name(text: str, start: int, end: int, *, cued: bool = False) -> int | None:
    """Where the first name at `start` ends when a family name partly in lowercase follows it before `end`
    (`Mootez ben salah`, #83), else `None`. A listed first name with a capital or a person cue before it
    (`cued`). Another word needs a capital, and the cue or `ben`: not `client ben zghal`, nor `Dossier
    trabelsi`. A family name in capitals may be a shop's or a town's (`Garage Ben Amor`): the model's word
    stands."""
    first = _SPAN_WORD.match(text, start, end)
    if first is None or never_name(first.group()) or sum(c.isalpha() for c in first.group()) < 2:
        return None
    family = family_after(text, first.end())
    if family is None or family[1] > end or _capitalized(text[slice(*family)]):
        return None
    word, tokens = first.group(), canonical_tokens(first.group())
    if tokens and tokens <= FIRST:
        name = cued or word[0].isupper()
    else:
        ben = text[family[0] : family[0] + 3].casefold() == "ben"
        name = word[0].isupper() and (cued or ben) and normalize(word).text not in _HEADS
    return first.end() if name else None


def _speech_after(text: str, end: int) -> bool:
    """A speech or contact verb right after a name, on the same line (#50): `Hazem 9alli`, `سامي قالي`."""
    return _SPEECH_AFTER.match(normalize(text[end : end + 20]).text) is not None


def _cased(word: str) -> bool:
    return any(c.lower() != c.upper() for c in word)


def _person_cue(text: str, start: int) -> bool:
    """A person cue right before `start`, on the same line: an honorific, or a gazetteer name phrase. Not the
    kinship words or speech verbs of #50: a place follows them as often (`b3atht l Canada`, `weld Bab Jdid`,
    `jari Menzah`, reviews of #97)."""
    before = normalize(text[max(0, start - 30) : start]).text
    words = before.split()
    if words and _honorific(words[-1]) and before[-1:] in (" ", "\t"):
        return True
    return bool(NAME_PHRASE.search(before) or WEAK_PHRASE.search(before) or _WITH.search(before))
