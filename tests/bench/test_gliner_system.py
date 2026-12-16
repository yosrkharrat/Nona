"""The NER model as a baseline, alone and with Nona's structured recognizers (`systems/gliner.py`)."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from nona.bench.dataset import Conversation, Turn, load_jsonl
from nona.bench.systems import SYSTEMS, Builds, Described
from nona.bench.systems.gliner import BareModelSystem, structured_recognizers
from nona.core.recognizers.ner import NerPrediction
from nona.core.types import EntityType

DEV = Path(__file__).resolve().parents[2] / "bench" / "data" / "dev.jsonl"


class FakeModel:
    """Finds each listed word wherever it appears, with its label and score; records each call."""

    identity = "fake@1"

    def __init__(self, found: dict[str, tuple[str, float]], max_words: int = 384) -> None:
        self._found = found
        self.max_words = max_words
        self.calls: list[tuple[str, tuple[str, ...], float]] = []

    def predict(self, text: str, labels: Sequence[str], threshold: float) -> list[NerPrediction]:
        self.calls.append((text, tuple(labels), threshold))
        return [
            NerPrediction(m.start(), m.end(), label, score)
            for word, (label, score) in self._found.items()
            for m in re.finditer(re.escape(word), text)
            if score >= threshold
        ]


def _conversation(*texts: str) -> Conversation:
    first = load_jsonl(DEV)[0]
    return dataclasses.replace(first, turns=tuple(Turn("user", text, (), ()) for text in texts))


def test_the_model_alone_masks_its_spans_and_nothing_else() -> None:
    model = FakeModel({"Sami Trabelsi": ("person", 0.9), "Sfax": ("location", 0.8)})
    system = BareModelSystem(model, name="gliner")
    out = system.payloads(_conversation("Sami Trabelsi habite à Sfax, tél 22 123 456", "ok"))
    assert out == ["<PERSON> habite à <LOCATION>, tél 22 123 456", "ok"]


def test_it_asks_for_nonas_labels_at_nonas_threshold() -> None:
    model = FakeModel({"Sami": ("person", 0.49), "Ines": ("person", 0.5)})
    out = BareModelSystem(model, name="gliner").payloads(_conversation("Sami et Ines"))
    assert out == ["Sami et <PERSON>"]
    assert model.calls == [("Sami et Ines", ("person", "location", "organization"), 0.5)]


def test_an_organization_is_written_as_it_is_like_nonas_default_policy() -> None:
    model = FakeModel({"Clinique El Amen": ("organization", 0.9), "Sami": ("person", 0.9)})
    out = BareModelSystem(model, name="gliner").payloads(_conversation("Sami travaille à Clinique El Amen"))
    assert out == ["<PERSON> travaille à Clinique El Amen"]


def test_each_turn_is_read_on_its_own() -> None:
    model = FakeModel({"Sami Trabelsi": ("person", 0.9)})
    out = BareModelSystem(model, name="gliner").payloads(_conversation("Sami Trabelsi arrive", "Sami est là"))
    assert out == ["<PERSON> arrive", "Sami est là"]  # no linking: the bare first name is not found again


def test_a_long_text_is_read_in_windows() -> None:
    model = FakeModel({"Zed": ("person", 0.9)}, max_words=8)
    text = "mot " * 20 + "Zed"
    out = BareModelSystem(model, name="gliner", overlap_words=2).payloads(_conversation(text))
    assert out == ["mot " * 20 + "<PERSON>"]
    assert len(model.calls) > 1
    assert all(len(call[0].split()) <= 8 for call in model.calls)


def test_overlapping_spans_are_masked_together_as_the_longest() -> None:
    model = FakeModel(
        {"Sami Trabelsi": ("person", 0.6), "Trabelsi": ("location", 0.99), "ab": ("person", 0.9)}
    )
    system = BareModelSystem(model, name="gliner")
    assert system.payloads(_conversation("Sami Trabelsi")) == ["<PERSON>"]
    # a partial overlap: nothing either span found is written; the earlier names it at equal length
    twice = FakeModel({"ab": ("person", 0.9), "bc": ("location", 0.9)})
    out = BareModelSystem(twice, name="gliner").payloads(_conversation("xabcx abx"))
    assert out == ["x<PERSON>x <PERSON>x"]
    longer = FakeModel({"ab": ("person", 0.9), "bcd": ("location", 0.9)})
    assert BareModelSystem(longer, name="gliner").payloads(_conversation("abcd")) == ["<LOCATION>"]


def test_a_model_span_cut_by_a_value_hides_none_of_it() -> None:
    model = FakeModel({"écris à sami": ("person", 0.9)})
    system = BareModelSystem(model, structured_recognizers(), name="gliner-structured")
    assert system.payloads(_conversation("écris à sami@example.com vite")) == ["<EMAIL> vite"]


def test_an_organization_span_hides_no_value_under_it() -> None:
    model = FakeModel({"el CIN mte3i 02277565": ("organization", 0.51)})
    system = BareModelSystem(model, structured_recognizers(), name="gliner-structured")
    assert system.payloads(_conversation("el CIN mte3i 02277565")) == ["el CIN mte3i <NATIONAL_ID>"]


def test_a_low_scored_recognizer_span_stays_as_in_nona() -> None:
    system = BareModelSystem(FakeModel({}), structured_recognizers(), name="gliner-structured")
    text = "Ma commande n° 24176705 est en retard"
    assert system.payloads(_conversation(text)) == [text]


def test_a_prediction_outside_its_window_is_ignored_and_a_score_is_capped() -> None:
    class Odd(FakeModel):
        def predict(self, text: str, labels: Sequence[str], threshold: float) -> list[NerPrediction]:
            return [
                NerPrediction(-1, 3, "person", 0.9),
                NerPrediction(0, len(text) + 1, "person", 0.9),
                NerPrediction(2, 2, "person", 0.9),
                NerPrediction(0, 4, "animal", 0.9),
                NerPrediction(0, 4, "person", 1.0000001),
                NerPrediction(
                    5, 11, "person", 0.3
                ),  # under the threshold, from a model that doesn't apply it
                NerPrediction(5, 11, "person", float("nan")),
            ]

    out = BareModelSystem(Odd({}), name="gliner").payloads(_conversation("Sami arrive"))
    assert out == ["<PERSON> arrive"]


def test_with_structured_recognizers_values_are_masked_too() -> None:
    model = FakeModel({"Sami": ("person", 0.9)})
    system = BareModelSystem(model, structured_recognizers(), name="gliner-structured")
    out = system.payloads(_conversation("Sami: 22 123 456, sami@example.com, CIN 07311842"))
    assert out == ["<PERSON>: <PHONE>, <EMAIL>, CIN <NATIONAL_ID>"]


def test_the_structured_recognizers_have_no_gazetteer() -> None:
    types = frozenset[EntityType]().union(*(r.supported_types for r in structured_recognizers()))
    assert EntityType.PERSON not in types
    assert {EntityType.EMAIL, EntityType.PHONE, EntityType.IBAN, EntityType.NATIONAL_ID} <= types
    # a listed Tunisian first name stays: only the model finds names here
    system = BareModelSystem(FakeModel({}), structured_recognizers(), name="gliner-structured")
    assert system.payloads(_conversation("Sami Trabelsi")) == ["Sami Trabelsi"]


def test_a_value_longer_than_a_model_span_wins() -> None:
    model = FakeModel({"sami": ("person", 0.9)})
    system = BareModelSystem(model, structured_recognizers(), name="gliner-structured")
    assert system.payloads(_conversation("écris à sami@example.com")) == ["écris à <EMAIL>"]


def test_name_and_versions() -> None:
    system = BareModelSystem(FakeModel({}), name="gliner", versions={"ner_model": "x@1"})
    assert system.name == "gliner"
    assert system.versions() == {"ner_model": "x@1"}


def test_both_systems_are_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[int] = []
    model = FakeModel({"Sami": ("person", 0.9)})

    def load() -> FakeModel:
        loads.append(1)
        return model

    monkeypatch.setattr("nona.models.load_ner_model", load)
    builds = Builds()
    alone, structured = SYSTEMS["gliner"](builds), SYSTEMS["gliner-structured"](builds)
    assert (alone.name, structured.name) == ("gliner", "gliner-structured")
    assert alone.payloads(_conversation("Sami 22 123 456")) == ["<PERSON> 22 123 456"]
    assert structured.payloads(_conversation("Sami 22 123 456")) == ["<PERSON> <PHONE>"]
    assert len(loads) == 1  # one model for both
    assert isinstance(alone, Described)
    assert isinstance(structured, Described)
    assert "ner_model" in alone.versions()
    assert "phonenumbers" not in alone.versions()
    assert "phonenumbers" in structured.versions()


@pytest.mark.model
def test_both_systems_with_the_real_model() -> None:
    builds = Builds()
    text = "Rappelle Sami Trabelsi au 22 123 456"
    (alone,) = SYSTEMS["gliner"](builds).payloads(_conversation(text))
    assert alone.startswith("Rappelle <PERSON> au ")  # the number is the model's to find or not
    (structured,) = SYSTEMS["gliner-structured"](builds).payloads(_conversation(text))
    assert structured.startswith("Rappelle <PERSON> au <")  # as a phone, or as what the model called it
    assert "22 123 456" not in structured
