"""NER batches (#166): the messages of one request that aren't in the cache are read together, and nothing
else changes: same spans, same cache, same failures."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nona.core import DetectorError, EntityType, Nona, normalize
from nona.core.cache import DetectionCache
from nona.core.observe import Stage, observing
from nona.core.pseudonymize import DEFAULT_POLICIES, Policy
from nona.core.recognizers import NerPrediction, NerRecognizer, default_recognizers
from nona.core.recognizers.ner import BATCH_SIZE, BATCH_TEXTS, batched, size
from tests.core.test_ner import FakeModel

NAMES = {
    "Kenza Boukadida": ("person", 0.9),
    "Chiheb": ("person", 0.9),
    "Drira": ("person", 0.3),
    "Sfax": ("location", 0.8),
}


class BatchModel(FakeModel):
    """`FakeModel` that also reads several texts in one call, and records each call's texts."""

    def __init__(self, names: dict[str, tuple[str, float]] | None = None, *, max_words: int = 384) -> None:
        super().__init__(NAMES if names is None else names, max_words=max_words)
        self.groups: list[list[str]] = []

    def predict_batch(
        self, texts: Sequence[str], labels: Sequence[str], threshold: float
    ) -> list[list[NerPrediction]]:
        self.groups.append(list(texts))
        return [super(BatchModel, self).predict(t, labels, threshold) for t in texts]


def nona(model: FakeModel, **kwargs: object) -> Nona:
    return Nona([*default_recognizers(), NerRecognizer(model)], **kwargs)  # type: ignore[arg-type]


class Watch:
    """Counts what the pipeline reports."""

    def __init__(self) -> None:
        self.passes = 0
        self.hits: list[bool] = []
        self.stages: list[Stage] = []

    def stage(self, stage: Stage) -> AbstractContextManager[object]:
        self.stages.append(stage)
        return nullcontext()

    def recognizer(self, name: str) -> AbstractContextManager[object]:
        return nullcontext()

    @contextmanager
    def ner_inference(self) -> Generator[None, None, None]:
        self.passes += 1
        yield

    def cache(self, *, hit: bool) -> None:
        self.hits.append(hit)


def test_the_new_messages_of_a_request_are_read_in_one_pass() -> None:
    model = BatchModel()
    n = nona(model)
    n.anonymize_messages(["bonjour Chiheb"])
    model.groups.clear()
    watch = Watch()
    with observing(watch):
        conv = n.anonymize_messages(["bonjour Chiheb", "vu Kenza Boukadida", "vu Kenza Boukadida", "à Sfax"])
    assert model.groups == [["à Sfax", "vu Kenza Boukadida"]], "not the cached one, the repeated one once"
    assert conv.texts == ("bonjour PERSON_1", "vu PERSON_2", "vu PERSON_2", "à LOCATION_1")
    assert watch.passes == 1
    assert watch.hits == [True, False, True, False], "one lookup per message, as without batches"
    assert watch.stages.count(Stage.DETECT) == 5, "one per message, and one for the batch"


def test_one_new_message_reports_what_it_did_before() -> None:
    n = nona(BatchModel())
    n.anonymize("bonjour Chiheb")
    watch = Watch()
    with observing(watch):
        n.anonymize_messages(["bonjour Chiheb", "à Sfax"])
    assert (watch.passes, watch.stages.count(Stage.DETECT)) == (1, 2)


def test_a_repeated_message_is_read_once_without_a_cache() -> None:
    model = BatchModel()
    nona(model, cache=DetectionCache(maxsize=0)).anonymize_messages(["vu Chiheb", "à Sfax", "vu Chiheb"])
    assert model.groups == [["vu Chiheb", "à Sfax"]]


def test_a_message_evicted_after_the_look_is_read_when_its_turn_comes() -> None:
    n = nona(BatchModel(), cache=DetectionCache(maxsize=1))
    n.anonymize("bonjour Chiheb")
    conv = n.anonymize_messages(["vu Kenza Boukadida", "à Sfax", "bonjour Chiheb"])
    assert conv.texts == ("vu PERSON_1", "à LOCATION_1", "bonjour PERSON_2")


def test_the_request_leaves_the_recognizer_as_it_was() -> None:
    ner = NerRecognizer(BatchModel())
    n = Nona([ner])
    n.anonymize_messages(["vu Chiheb", "à Sfax"])
    assert n._recognizers == [ner]
    assert not ner._read, "no text is kept after a request"


WORDS = ["Kenza Boukadida", "Chiheb", "Drira", "Sfax", "m3a", "22 123 456", "PERSON_1", "mot", ",", "\n"]
SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


@settings(deadline=None)  # up to 16 pipelines' worth of work per example
@given(
    st.lists(st.lists(st.sampled_from([*WORDS, SECRET]), max_size=40).map(" ".join), max_size=8),
    st.booleans(),
)
def test_batches_change_nothing(messages: list[str], secrets: bool) -> None:
    policies = {**DEFAULT_POLICIES, EntityType.SECRET: Policy.REDACT if secrets else Policy.KEEP}
    alone, together = (
        Nona([*default_recognizers(), NerRecognizer(model, overlap_words=5)], policies=policies)
        for model in (FakeModel(NAMES, max_words=20), BatchModel(max_words=20))
    )
    assert alone.anonymize_messages(messages) == together.anonymize_messages(messages)


@given(st.lists(st.integers(min_value=1, max_value=400), max_size=60))
def test_a_batch_is_bounded_and_holds_every_text_once(lengths: list[int]) -> None:
    texts = [" ".join([f"w{i}"] * n) for i, n in enumerate(lengths)]
    groups = batched(texts)
    assert sorted(t for g in groups for t in g) == sorted(texts)
    for g in groups:
        longest = max(map(size, g))
        assert len(g) == 1 or (len(g) <= BATCH_TEXTS and len(g) * longest <= BATCH_SIZE)


@pytest.mark.parametrize("costly", ["a" * 1280, "\U0001f600" * 187, "-" * 187])
def test_a_text_that_costs_more_than_it_looks_is_read_alone(costly: str) -> None:
    """A token is one word but hundreds of subtokens, a line of emoji one word per symbol: every text batched
    with one would be padded to it."""
    assert batched(["ok", costly, "oui", "merci"]) == [["merci", "ok", "oui"], [costly]]


def test_messages_are_cached_before_the_next_ones_are_read() -> None:
    """A long conversation that fails or times out part way leaves its work to the retry."""

    class Tired(BatchModel):
        def predict_batch(
            self, texts: Sequence[str], labels: Sequence[str], threshold: float
        ) -> list[list[NerPrediction]]:
            if len(self.groups) == 2:
                raise RuntimeError
            return super().predict_batch(texts, labels, threshold)

    model = Tired()
    n = nona(model)
    messages = [f"message {i:02}" for i in range(3 * BATCH_TEXTS)]
    with pytest.raises(DetectorError):
        n.anonymize_messages(messages)
    assert model.groups == [messages[:BATCH_TEXTS], messages[BATCH_TEXTS : 2 * BATCH_TEXTS]]
    assert len(n.cache) == 2 * BATCH_TEXTS
    model.groups.clear()
    n.anonymize_messages(messages)
    assert model.groups == [messages[2 * BATCH_TEXTS :]]


def test_a_long_message_waits_for_its_turn() -> None:
    model = BatchModel()
    long = "mot " * 400
    nona(model).anonymize_messages(["vu Chiheb", long, "à Sfax"])
    assert model.groups[0] == ["vu Chiheb", "à Sfax"]
    assert len(model.groups) > 1


def test_the_windows_of_one_long_text_are_read_together() -> None:
    model = BatchModel(max_words=20)
    text = " ".join([*(f"mot{i}" for i in range(60)), "Kenza Boukadida"])
    spans = NerRecognizer(model, overlap_words=5).detect(normalize(text))
    assert [text[s.start : s.end] for s in spans] == ["Kenza Boukadida"]
    assert len(model.groups) == 1 < len(model.groups[0])


class Changed(BatchModel):
    """Changes `predict` only: its parent's `predict_batch` would skip that."""

    def predict(self, text: str, labels: Sequence[str], threshold: float) -> list[NerPrediction]:
        return [NerPrediction(0, len(text), "person", 0.9)]


class Wrapper:
    """Changes `predict` and hands over everything else."""

    def __init__(self, model: BatchModel) -> None:
        self._model = model

    def __getattr__(self, name: str) -> object:
        return getattr(self._model, name)

    def predict(self, text: str, labels: Sequence[str], threshold: float) -> list[NerPrediction]:
        return [NerPrediction(0, len(text), "person", 0.9)]


@pytest.mark.parametrize("model", [Changed(), Wrapper(BatchModel())])
def test_a_model_that_changes_predict_alone_is_read_one_by_one(model: BatchModel) -> None:
    assert nona(model).anonymize_messages(["Zoubeir", "Mongia"]).texts == ("PERSON_1", "PERSON_2")


@pytest.mark.parametrize("answer", ["error", "short", "long"])
def test_a_batch_that_fails_or_misses_an_answer_fails_closed(answer: str) -> None:
    class Broken(BatchModel):
        def predict_batch(
            self, texts: Sequence[str], labels: Sequence[str], threshold: float
        ) -> list[list[NerPrediction]]:
            if answer == "error":
                raise RuntimeError("bonjour Chiheb")
            return [[] for _ in range(len(texts) + (1 if answer == "long" else -1))]

    n = nona(Broken())
    with pytest.raises(DetectorError) as caught:
        n.anonymize_messages(["bonjour Chiheb", "à Sfax"])
    assert caught.value.detector == "ner"
    assert "Chiheb" not in str(caught.value)
    assert len(n.cache) == 0
