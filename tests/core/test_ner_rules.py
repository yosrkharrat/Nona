"""NER quality rules (#72 part 2, ADR-0008 conditions 1 and 2): the de-Arabizi'd view, span cleaning, types,
cue-backed low scores, and the conversation-level corrections in the pipeline. With a fake model."""

from __future__ import annotations

import re
import unicodedata
from itertools import pairwise, permutations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nona.core import EntityType, Nona, normalize
from nona.core.canonical import ABD_PREFIXES, PARTICLES, canonical_tokens
from nona.core.pipeline import _apart
from nona.core.recognizers import NerPrediction, NerRecognizer, default_recognizers
from nona.core.recognizers.gazetteer import NAMES
from nona.core.recognizers.gazetteer_data import NEVER_NAMES, SPEECH_VERBS
from nona.core.recognizers.ner import (
    arabizi,
    arabizi_cuts,
    clean,
    composed,
    family_after,
    first_name_at,
    model_view,
    never_name,
)
from nona.core.resolver import resolve
from nona.core.types import Span
from tests.core.test_ner import FakeModel


def fake(names: dict[str, tuple[str, float]]) -> FakeModel:
    """A fake model keyed by surfaces as written: it receives the de-Arabizi'd view, so keys are converted."""
    return FakeModel({model_view(k): v for k, v in names.items()})


def detect(names: dict[str, tuple[str, float]], text: str) -> list[tuple[str, EntityType, float]]:
    spans = NerRecognizer(fake(names)).detect(normalize(text))
    return [(text[s.start : s.end], s.type, s.score) for s in spans]


def pipeline(names: dict[str, tuple[str, float]]) -> Nona:
    return Nona([*default_recognizers(), NerRecognizer(fake(names))])


def per_message(found: dict[str, list[tuple[str, str, float]]]) -> Nona:
    """A pipeline whose fake model gives, for each message, the listed (surface, label, score) predictions."""

    def predict(view: str) -> list[NerPrediction]:
        text = next(t for t in found if model_view(t) == view)
        return [NerPrediction(text.index(w), text.index(w) + len(w), lab, sc) for w, lab, sc in found[text]]

    return Nona([*default_recognizers(), NerRecognizer(FakeModel(predict=predict))])


# --------------------------------------------------------------------------- the de-Arabizi'd view


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("3andi", True), ("m3a", True), ("9alli", True), ("y5allik", True), ("sa7a", True), ("5ti", True),
        ("15h", False), ("3h", False), ("hamza23", False), ("4G", False), ("22", False), ("Sami", False),
        ("b2", False), ("3", False), ("سامي", False), ("ab3athli", True), ("B2B", False),
    ],
)  # fmt: skip
def test_arabizi_words(word: str, expected: bool) -> None:
    assert arabizi(word) is expected


def test_the_model_reads_the_de_arabizi_view() -> None:
    model = FakeModel()
    NerRecognizer(model).detect(normalize("3andi rdv m3a Sami à 15h, nomrou 22 123 456"))
    assert model.calls == ["aandi rdv maa Sami à 15h, nomrou 22 123 456"]


@given(st.text(alphabet="ab 37925h1-.'سا", max_size=40))
def test_the_view_keeps_every_offset(text: str) -> None:
    view = model_view(text)
    assert len(view) == len(text)
    assert all(v == t or t in "23579" for v, t in zip(view, text, strict=True))


# --------------------------------------------------------------------------- cleaning


@pytest.mark.parametrize(
    "word",
    ["I", "Je", "Il", "nomrou", "Behi", "باهي", "نومرو", "9alli", "y3aychek", "chnowa", "بالسيدة", "Mme"],
)
def test_words_that_are_never_names(word: str) -> None:
    assert never_name(word)


@pytest.mark.parametrize(
    "word",
    ["Sami", "Amal", "7amza", "mo7amed", "سامي", "Montaser", "Ben", "زكرياء", "Wala", "Bahi", "يسر", "Rani"],
)
def test_names_are_not_never_names(word: str) -> None:
    assert not never_name(word)


# ------------------------------------------------------------------------- words for people and hours (#158)


def test_the_words_of_an_instruction_are_not_names() -> None:
    """The model tags role words of a system prompt as people (`the user`, `"who"`, `the person's`)."""
    text = 'Extract the appointment the user is arranging: {"who": <the person\'s name>}.'
    assert detect({"user": ("person", 0.9), "who": ("person", 0.8), "person's": ("person", 0.7)}, text) == []


def test_a_darija_clock_hour_is_not_a_name() -> None:
    """«مع الحداش إلا ربع» (at a quarter to eleven) lost its hour to a PERSON placeholder."""
    text = "قالتلي نشوف نضال الشتيوي نهار الإربعاء مع الحداش إلا ربع متاع الصباح."
    found = detect({"نضال الشتيوي": ("person", 0.9), "مع الحداش": ("person", 0.7)}, text)
    assert found == [("نضال الشتيوي", EntityType.PERSON, 0.9)]


@pytest.mark.parametrize(
    "word",
    ["user", "who", "people", "customer", "assistant", "someone", "utilisateur", "personne", "user's",
     "person\u2019s", "cliente", "assistantes", "utilisatrices", "anybody", "l'utilisateur",
     "d'utilisateurs"],
)  # fmt: skip
def test_a_word_for_people_in_lowercase_is_no_one(word: str) -> None:
    assert detect({word: ("person", 0.9)}, f"On parle de {word} demain.") == []


@pytest.mark.parametrize(
    ("hour", "after"),
    [
        ("الحداش", "إلا ربع"), ("الحداش", "الا ربع"), ("الخمسة", "و نص"), ("الخمسة", "ونص"),
        ("الطناش", "و ربع"), ("السبعة", "و درجين"), ("الثمنية", "متاع الصباح"), ("الوحدة", "متاع العشية"),
        ("الوحدة", "متاع العشيه"), ("العشرة", "متاع الليل"), ("الزوز", "متاع الظهر"), ("الستة", "بالضبط"),
        ("بالخمسة", "متاع العشية"), ("للحداش", "إلا ربع"), ("لحداش", "و نص"), ("الاربعة", "و ربع"),
        ("الخمسه", "و نص"), ("الإحداش", "إلا ربع"), ("الحداش", "غير ربع"), ("التسعة", "و درج"),
        ("التسعة", "ودرج"), ("العشرة", "و عشرة"), ("الوحدة", "و خمسة"), ("الوحدة", "و خمسه"),
    ],
)  # fmt: skip
def test_a_clock_hour_followed_by_a_time_word_is_no_one(hour: str, after: str) -> None:
    assert detect({hour: ("person", 0.9)}, f"نتلاقاو مع {hour} {after}.") == []


@pytest.mark.parametrize(
    ("text", "span", "label"),
    [
        # a capital, or an honorific before it: a surname
        ("Appelle M. Personne demain.", "Personne", "person"),
        ("Appelle M. Personne demain.", "M. Personne", "person"),
        ("Ask Dr Who about it.", "Who", "person"),
        ("Rappelle Mme client demain.", "client", "person"),
        ("The User wrote back.", "User", "person"),
        # an hour without a time word after it: maybe a club or a place
        ("نلعب مع الوحدة كل سبت.", "الوحدة", "person"),
        ("نلعب مع الوحدة كل سبت.", "الوحدة", "location"),
        ("نسكن في حي الوحدة قدام الجامع.", "حي الوحدة", "person"),
        ("نسكن في حي الوحدة قدام الجامع.", "حي الوحدة", "location"),
        ("Appelle le Service Client demain.", "Service Client", "organization"),
        ("Le rapport de la WHO est sorti.", "WHO", "organization"),
        # a word for people next to a name: masked with it
        ("The user Sami Trabelsi called.", "user Sami Trabelsi", "person"),
    ],
)
def test_otherwise_it_stays_masked(text: str, span: str, label: str) -> None:
    """Five reviews of #160: anything the two rules above don't cover stays masked whole (fail closed)."""
    found = [f for f, _, _ in detect({span: (label, 0.9)}, text)]
    assert found == [span.removeprefix("M. ")]


@pytest.mark.parametrize(
    ("text", "span", "kept"),
    [
        ("Appelle M.client demain.", "client", "client"),
        ("Appelle Mme\nclient demain.", "client", "client"),
        ("Appelle «Mme» client demain.", "client", "client"),
        ("شفت السيد الوحدة و نص.", "السيد الوحدة", "الوحدة"),
        ("شفت السيد الوحدة و نص.", "الوحدة", "الوحدة"),
    ],
)
def test_behind_an_honorific_it_is_a_surname_however_written(text: str, span: str, kept: str) -> None:
    """Sixth review of #160: a dot, a newline or quotes between the honorific and the word, and an hour."""
    assert [f for f, _, _ in detect({span: ("person", 0.9)}, text)] == [kept]


@pytest.mark.parametrize(
    ("text", "word"), [("Si personne ne répond, rappelle.", "personne"), ("Tell me who called.", "who")]
)
def test_si_and_me_are_everyday_words_before_a_word_for_people(text: str, word: str) -> None:
    """Seventh review of #160: `si` (Si Mohamed) and `me` (Maître) are honorifics, but not in these."""
    assert detect({word: ("person", 0.9)}, text) == []


def test_a_word_for_people_cut_from_a_name_goes() -> None:
    found = detect({"user nomrou Zakaria": ("person", 0.9)}, "The user nomrou Zakaria called.")
    assert [f for f, _, _ in found] == ["Zakaria"]


def test_every_listed_word_is_one_unlisted_token() -> None:
    from nona.core.recognizers.gazetteer_data import CLOCK_HOURS, WORDS_FOR_PEOPLE

    for word in (*WORDS_FOR_PEOPLE, *CLOCK_HOURS):
        assert len(canonical_tokens(word)) == 1, word
        assert not canonical_tokens(word) <= NAMES, word


def test_a_place_keeps_its_honorific() -> None:
    assert never_name("Dr")
    assert not never_name("Dr", honorific=False)


def test_no_never_name_word_is_a_listed_name() -> None:
    listed = [w for w in NEVER_NAMES if canonical_tokens(w) and canonical_tokens(w) <= NAMES]
    assert listed == []


@pytest.mark.parametrize(
    ("span", "pieces"),
    [
        ("Chnowa el mail mta3 Hamza", ["Hamza"]),
        ("Aymen 9alli", ["Aymen"]),
        ("rabbi y5allik", []),
        ("I", []),
        ("Hamza el", ["Hamza"]),
        ("Ahmed Ben Salem", ["Ahmed Ben Salem"]),
        ("montaser rajel behi", ["montaser"]),
        ("نومرو زكرياء", ["زكرياء"]),
        ("موعد سامي", ["سامي"]),
        ("بالسيدة الشتيوي", ["الشتيوي"]),
        ("وسامي", ["سامي"]),  # a listed name behind a clitic
        ("وَسامي", ["سامي"]),  # the clitic carries a mark
        ("وليد", ["وليد"]),  # a listed name that starts like a clitic
        ("لزكرياء", ["لزكرياء"]),  # unlisted: the pipeline aligns it with a known form
        ("Mme Islem", ["Islem"]),
        ("Sami et Ines", ["Sami", "Ines"]),
    ],
)
def test_clean(span: str, pieces: list[str]) -> None:
    assert [span[a:b] for a, b in clean(span, 0, len(span))] == pieces


# --------------------------------------------------------------------------- types


@pytest.mark.parametrize(
    ("text", "predicted", "label", "found", "etype"),
    [
        ("3andi rdv m3a Bilel Gharbi ghodwa", "Bilel Gharbi ghodwa", "location", "Bilel Gharbi", "PERSON"),
        ("Booked Bilel Sassi on Monday", "Bilel Sassi", "organization", "Bilel Sassi", "PERSON"),
        ("rendez-vous m3a Hazem Drira lundi", "Hazem Drira", "location", "Hazem Drira", "PERSON"),
        ("a meeting with Hazem Drira", "Hazem Drira", "location", "Hazem Drira", "PERSON"),
        ("ena fi Sfax", "Sfax", "location", "Sfax", "LOCATION"),
        ("nemchi l sousse ghodwa", "sousse", "location", "sousse", "LOCATION"),  # a listed city, lowercase
        ("rendez-vous m3a Ooredoo", "Ooredoo", "organization", "Ooredoo", "ORGANIZATION"),
        ("rue Mohamed Ali", "Mohamed Ali", "location", "Mohamed Ali", "LOCATION"),
        ("habite à Sbeitla", "Sbeitla", "location", "Sbeitla", "LOCATION"),
        ("3andi Amal Bank", "Amal Bank", "organization", "Amal Bank", "ORGANIZATION"),  # a common word
    ],
)
def test_types(text: str, predicted: str, label: str, found: str, etype: str) -> None:
    assert detect({predicted: (label, 0.8)}, text) == [(found, EntityType(etype), 0.8)]


@pytest.mark.parametrize("text", ["sbe7 el jardin", "nomrou fel commune", "ykhdmou 24/24 fel bureau"])
def test_a_lowercase_location_is_dropped_unless_listed(text: str) -> None:
    words = text.split()
    assert detect({w: ("location", 0.8) for w in words if len(w) > 3}, text) == []


# --------------------------------------------------------------------------- cue-backed low scores


@pytest.mark.parametrize(
    ("text", "predicted", "found"),
    [
        ("Hazem 9alli bech yjib el contrat.", "Hazem", "Hazem"),  # a speech verb after
        ("Si Aymen kallamni el bera7.", "Aymen", "Aymen"),
        ("سأتصل بالسيدة الغرياني غدا", "الغرياني", "الغرياني"),  # an honorific behind a clitic
        ("Bonjour Chaima, merci", "Chaima", "Chaima"),
        ("3andi rdv m3a Mootez", "Mootez", "Mootez"),
    ],
)
def test_a_low_score_needs_a_cue(text: str, predicted: str, found: str) -> None:
    assert detect({predicted: ("location", 0.3)}, text) == [(found, EntityType.PERSON, 0.5)]


@pytest.mark.parametrize(
    ("text", "predicted"),
    [
        ("Hazem bech yjib el contrat.", "Hazem"),  # no cue
        ("Kallem el service client", "el service client"),  # lowercase: not name-shaped
        ("m3a montaser ghodwa", "montaser"),
        ("Fhemtek. Nchoufou", "Fhemtek"),
    ],
)
def test_a_low_score_without_cue_or_capital_is_dropped(text: str, predicted: str) -> None:
    assert detect({predicted: ("person", 0.3)}, text) == []


def test_a_cue_joins_the_pieces_of_one_name() -> None:
    text = "3andi rendez-vous m3a Mootez Jaouadi ghodwa"
    found = detect({"Mootez": ("location", 0.25), "Jaouadi": ("location", 0.42)}, text)
    assert found == [("Mootez Jaouadi", EntityType.PERSON, 0.5)]
    assert detect({"Jaouadi": ("location", 0.42)}, text) == []  # an uncued piece alone


def test_below_the_cued_threshold_nothing_is_kept() -> None:
    assert detect({"Hazem": ("person", 0.1)}, "Hazem 9alli") == []
    with pytest.raises(ValueError, match="cued_threshold"):
        NerRecognizer(FakeModel(), threshold=0.5, cued_threshold=0.6)


def test_the_fingerprint_covers_the_rules() -> None:
    a = NerRecognizer(FakeModel()).fingerprint
    assert "rules=" in a
    assert a != NerRecognizer(FakeModel(), cued_threshold=0.3).fingerprint


# --------------------------------------------------------------------------- conversation (pipeline)


def test_a_place_that_fits_a_known_person_is_that_person() -> None:
    nona = pipeline({"Bacem": ("person", 0.9), "Bacem Hachicha": ("location", 0.7)})
    conv = nona.anonymize_messages(["Rappelle Bacem demain.", "Oui, c'est Bacem Hachicha, au bureau."])
    assert conv.texts == ("Rappelle PERSON_1 demain.", "Oui, c'est PERSON_1, au bureau.")


def test_a_place_listed_with_a_person_is_a_person() -> None:
    nona = pipeline({"Hazem Boukadida": ("person", 0.9), "Hazem Drira": ("location", 0.7)})
    conv = nona.anonymize_messages(["3andi rdv m3a Hazem Boukadida w Hazem Drira lundi."])
    assert conv.texts == ("3andi rdv m3a PERSON_1 w PERSON_2 lundi.",)


def test_an_organization_becomes_a_person_only_when_every_token_is_known() -> None:
    nona = per_message(
        {
            "Appelle Oussema Sellami.": [("Oussema Sellami", "person", 0.9)],
            "Booked Oussema Sellami.": [("Oussema Sellami", "organization", 0.7)],
            "à la Clinique Oussema Sellami": [("Clinique Oussema Sellami", "organization", 0.9)],
        }
    )
    texts = nona.anonymize_messages(
        ["Appelle Oussema Sellami.", "Booked Oussema Sellami.", "à la Clinique Oussema Sellami"]
    ).texts
    assert texts[1] == "Booked PERSON_1."
    assert texts[2] == "à la Clinique PERSON_1"  # still an organization; the known person in it is masked


def test_a_listed_city_never_becomes_a_person() -> None:
    nona = pipeline({"Sami Gabes": ("person", 0.9), "Gabès": ("location", 0.9)})
    conv = nona.anonymize_messages(["Sami Gabes habite à Gabès."])
    assert conv.texts == ("PERSON_1 habite à LOCATION_1.",)


def test_a_known_name_behind_a_clitic_links_to_it() -> None:
    nona = pipeline({"زكرياء": ("person", 0.9), "لزكرياء": ("person", 0.9)})
    conv = nona.anonymize_messages(["كلّم زكرياء غدوة", "وقلّو لزكرياء الاجتماع تأخّر"])
    assert conv.texts == ("كلّم PERSON_1 غدوة", "وقلّو لPERSON_1 الاجتماع تأخّر")
    assert conv.mapping.value("PERSON_1") == "زكرياء"


def test_a_name_keeps_its_first_placeholder_whatever_the_model_says_later() -> None:
    nona = per_message(
        {
            "Chiheb Zghal w Chiheb Haddar": [
                ("Chiheb Zghal", "location", 0.8), ("Chiheb Haddar", "location", 0.8)
            ],
            "Lequel, Chiheb Zghal ?": [("Chiheb Zghal", "person", 0.9)],
        }
    )  # fmt: skip
    conv = nona.anonymize_messages(["Chiheb Zghal w Chiheb Haddar", "Lequel, Chiheb Zghal ?"])
    assert conv.texts == ("LOCATION_1 w LOCATION_2", "Lequel, LOCATION_1 ?")


def test_the_resolver_keeps_a_propagated_name_over_another_type_at_the_same_place() -> None:
    known = Span(0, 12, EntityType.LOCATION, 1.0, "propagation")
    model = Span(0, 12, EntityType.PERSON, 0.9, "ner")
    assert resolve([model, known], "Chiheb Zghal") == [known]
    phone = Span(0, 8, EntityType.PHONE, 1.0, "propagation")  # structured values keep the priority rule
    cin = Span(0, 8, EntityType.NATIONAL_ID, 0.9, "cin")
    assert resolve([phone, cin], "12345678") == [cin]


# --------------------------------------------------------------------------- review findings (PR #79)


def test_a_name_scored_low_in_one_window_and_high_in_another_is_kept() -> None:
    filler = " ".join(f"mot{i}" for i in range(20))
    text = f"{filler} Karim Jlassi {filler}"
    scores = iter([0.4, 0.9, 0.9, 0.9])

    def predict(view: str) -> list[NerPrediction]:
        i = view.find("Karim Jlassi")
        return [] if i < 0 else [NerPrediction(i, i + 12, "person", next(scores))]

    spans = NerRecognizer(FakeModel(predict=predict, max_words=30), overlap_words=10).detect(normalize(text))
    assert [(text[s.start : s.end], s.score) for s in spans] == [("Karim Jlassi", 0.9)]


@pytest.mark.parametrize(
    ("text", "predicted", "label"),
    [
        ("J'habite rue Mohamed Ali.", "rue Mohamed Ali", "location"),
        ("rdv à la Clinique Ahmed Ben Salem", "Clinique Ahmed Ben Salem", "organization"),
        ("rdv à la Clinique Ahmed Ben Salem", "Ahmed Ben Salem", "organization"),
        ("نسكن في شارع محمد علي", "شارع محمد علي", "location"),
    ],
)
def test_a_place_or_organization_named_after_someone_keeps_its_type(
    text: str, predicted: str, label: str
) -> None:
    assert detect({predicted: (label, 0.9)}, text) == [(predicted, EntityType(label.upper()), 0.9)]


def test_a_street_is_not_merged_with_a_person_of_the_same_name() -> None:
    nona = per_message(
        {
            "Mohamed passe demain.": [("Mohamed", "person", 0.9)],
            "J'habite rue Mohamed Ali.": [("rue Mohamed Ali", "location", 0.9)],
        }
    )
    texts = nona.anonymize_messages(["Mohamed passe demain.", "J'habite rue Mohamed Ali."]).texts
    assert texts[1] == "J'habite LOCATION_1."


@pytest.mark.parametrize(
    ("text", "predicted", "found"),
    [
        ("3andi rdv m3a Mootez Jaouadi", "m3a Mootez Jaouadi", "Mootez Jaouadi"),  # the cue inside the span
        ("demain Mme Islem passe", "Mme Islem", "Islem"),  # a leading honorific
    ],
)
def test_a_cue_inside_a_place_span_makes_it_a_person(text: str, predicted: str, found: str) -> None:
    assert detect({predicted: ("location", 0.9)}, text) == [(found, EntityType.PERSON, 0.9)]


@pytest.mark.parametrize(
    ("text", "predicted"),
    [
        ("rendez-vous avec Orange demain", "Orange"),
        ("موعد مع الشركة", "الشركة"),
        ("avec la Clinique Sami", "Sami"),
    ],
)
def test_a_cue_does_not_make_a_low_organization_a_person(text: str, predicted: str) -> None:
    assert detect({predicted: ("organization", 0.3)}, text) == []


def test_a_cue_does_not_cross_a_line() -> None:
    assert detect({"Yassine": ("person", 0.3)}, "Merci Dr\nYassine passe demain") == []
    assert detect({"Yassine": ("person", 0.3)}, "Merci Dr Yassine") == [("Yassine", EntityType.PERSON, 0.5)]


def test_a_denylist_term_keeps_its_policy_over_a_propagated_name() -> None:
    from nona.core.pseudonymize import Policy

    known = Span(0, 4, EntityType.PERSON, 1.0, "propagation")
    denied = Span(0, 4, EntityType.CUSTOM, 1.0, "denylist")
    assert resolve([known, denied], "Sami") == [denied]
    nona = Nona(
        denylist=["Sami"], policies={EntityType.CUSTOM: Policy.REDACT, EntityType.PERSON: Policy.PSEUDONYMIZE}
    )
    texts = nona.anonymize_messages(["Bonjour Sami Trabelsi", "Sami a appelé"]).texts
    assert "Sami" not in texts[1]
    assert "PERSON" not in texts[1]


# --------------------------------------------------------------------------- security review (PR #79)
# Cleaning cuts a span at Arabizi words for its rules, but an Arabizi word may be a name: what is cut out is
# masked again, each word on its own. Only the closed lists ever unmask a word.


@pytest.mark.parametrize(
    ("text", "predicted", "found"),
    [
        ("Mo3ez passe demain", "Mo3ez", ["Mo3ez"]),
        ("Mo7sen kallamni el bera7", "Mo7sen kallamni", ["Mo7sen"]),
        ("3li bech yji", "3li", ["3li"]),
        ("Na3ima Ka3bi", "Na3ima Ka3bi", ["Na3ima", "Ka3bi"]),
        ("Sa3ida Bel7aj fil bureau", "Sa3ida Bel7aj", ["Sa3ida", "Bel7aj"]),
        ("Rdv m3a na3ima ka3bi Ben Salah", "na3ima ka3bi Ben Salah", ["na3ima", "ka3bi", "Ben Salah"]),
        ("Sami y7eb Ali", "Sami y7eb Ali", ["Sami", "Ali"]),  # two people kept apart; `y7eb` is listed
        ("Sami y7ebha Ali", "Sami y7ebha Ali", ["Sami", "y7ebha", "Ali"]),  # unlisted: masked on its own
    ],
)
def test_a_confident_word_with_digits_is_never_unmasked(text: str, predicted: str, found: list[str]) -> None:
    assert [f for f, _, _ in detect({predicted: ("person", 0.95)}, text)] == found


def test_a_digit_name_is_masked_through_the_pipeline() -> None:
    nona = pipeline({"Na3ima Ka3bi": ("person", 0.95)})
    # One span since #50 lists `Naima`: the gazetteer takes `Na3ima Ka3bi` as one name after `m3a`
    assert nona.anonymize_messages(["Rdv m3a Na3ima Ka3bi ghodwa"]).texts == ("Rdv m3a PERSON_1 ghodwa",)


def test_a_known_name_written_later_with_a_digit_is_not_sent_in_clear() -> None:
    nona = per_message(
        {
            "Mohsen Trabelsi called": [("Mohsen Trabelsi", "person", 0.95)],
            "Mo7sen 9alli barcha": [("Mo7sen", "person", 0.95)],
        }
    )
    assert "Mo7sen" not in nona.anonymize_messages(["Mohsen Trabelsi called", "Mo7sen 9alli barcha"]).texts[1]


@pytest.mark.parametrize(
    ("text", "predicted", "found"),
    [
        # What the real model gives: a place at 0.29 and 0.31, backed by the speech verb and the cue.
        ("Mo7sen 9alli barcha", "Mo7sen 9alli barcha", ["Mo7sen"]),
        ("Rdv m3a Na3ima Ka3bi ghodwa", "Na3ima Ka3bi ghodwa", ["Na3ima", "Ka3bi"]),  # one word at a time
        ("Rdv m3a 3li ghodwa", "3li ghodwa", ["3li"]),
    ],
)
def test_a_cued_low_name_with_digits_is_masked(text: str, predicted: str, found: list[str]) -> None:
    assert [f for f, _, _ in detect({predicted: ("location", 0.3)}, text)] == found


@pytest.mark.parametrize(
    ("text", "predicted"),
    [
        ("ok mo3ez", "mo3ez"),  # lowercase and no cue: not name-shaped
        ("Mo3ez passe", "Mo3ez"),  # no cue
        ("m3a Sfax", "Sfax"),
        ("m3a Pharmacie Mo3ez", "Pharmacie Mo3ez"),  # named after a head word: a place
    ],
)
def test_a_low_word_with_digits_needs_a_cue_and_a_name_shape(text: str, predicted: str) -> None:
    assert detect({predicted: ("person", 0.3)}, text) == []


def test_an_ordinal_is_cut_but_not_masked_again() -> None:
    assert arabizi_cuts("Sami 3eme 2nd Mo3ez", 0, 19) == [(14, 19)]
    assert [f for f, _, _ in detect({"Sami 3eme": ("person", 0.9)}, "Sami 3eme etage")] == ["Sami"]


_LIST_WORDS = ["Mme", "Dr", "بالسيدة", "I", "Je", "el", "nomrou", "Behi", "9alli", "mta3", "y3aychek", "باهي"]
_OPEN_WORDS = ["Mo3ez", "Mo7sen", "Na3ima", "Ka3bi", "Bel7aj", "3li", "yfar7ek", "7attli", "Zorgati", "mo3ez"]
_PARTICLES = PARTICLES | ABD_PREFIXES


_WORDS = [*_LIST_WORDS, *_OPEN_WORDS, "Sami", "Hamza", "سامي", "Ben", "Sfax", "Clinique", "m3a", "kallemni"]


@given(st.lists(st.sampled_from(_WORDS), min_size=1, max_size=6), st.sampled_from([0.95, 0.6]))
def test_only_closed_list_words_of_a_confident_person_are_unmasked(words: list[str], score: float) -> None:
    """The security invariant, through the whole pipeline: every word of a confident PERSON span stays
    masked, unless a closed list says it is never a name or it is a trailing particle. The gazetteer and the
    other recognizers run too, so the resolver's choices are covered."""
    text = " ".join(words)
    covered = {i for s in pipeline({text: ("person", score)}).detect(text) for i in range(s.start, s.end)}
    for m in re.finditer(r"\S+", text):
        if not any(i in covered for i in range(m.start(), m.end())):
            word = m.group()
            assert never_name(word) or normalize(word).text in _PARTICLES, (text, word)


@pytest.mark.parametrize("first", ["Zorgati", "Clinique"])
def test_a_confident_name_partly_inside_a_longer_gazetteer_name_stays_masked(first: str) -> None:
    """#89, found by the property above: the gazetteer's `Sami Mo3ez Sami` is longer than the model's
    `Zorgati Sami`, and the resolver dropped the model's span whole."""
    text = f"{first} Sami Mo3ez Sami"
    out = pipeline({text: ("person", 0.95)}).anonymize_messages([text]).texts[0]
    assert first not in out
    assert "Sami" not in out


def test_a_losing_organization_never_hides_a_person_it_holds() -> None:
    """Final review of #91: an ORGANIZATION piece (kept as is) swallowed the person `Ahmed`."""
    text = "Pharmacie Ahmed, Sami Ben Ali Trabelsi"
    out = per_message({text: [("Pharmacie Ahmed, Sami", "organization", 0.95)]}).anonymize_messages([text])
    assert "Ahmed" not in out.texts[0]


@pytest.mark.parametrize("symbol", ["№", "™"])
def test_a_piece_next_to_a_symbol_that_normalizes_to_letters_restores(symbol: str) -> None:
    """Final review of #91: `№` is `No` on the normalized view, so a piece glued to it never restored."""
    text = f"voir {symbol}Kousksou Farfoura Hlaiem Zgolli Bouslimi Ghariani"
    found = {
        text: [
            ("Kousksou Farfoura Hlaiem", "person", 0.95),
            ("Hlaiem Zgolli Bouslimi Ghariani", "person", 0.95),
        ]
    }
    conv = per_message(found).anonymize_messages([text])
    assert Nona.restore(conv.texts[0], conv.mapping) == text
    assert "Hlaiem" not in conv.texts[0]


@pytest.mark.parametrize(
    "found",
    [
        # A piece of a particle (`de`) spread to every later `de` and linked into `Ines de Montfort`.
        {
            "Ines de Montfort": [("Ines de Montfort", "person", 0.95)],
            "merci de Sami Ben Ali Trabelsi": [("de Sami", "person", 0.9)],
            "merci de rien": [],
        },
        # A piece kept the full name's entity: once `Zorgati Sami` was written, `Sami` came back twice.
        {
            "Zorgati Sami Mo3ez Sami": [("Zorgati Sami", "person", 0.95)],
            "Zorgati Sami est venu": [("Zorgati Sami", "person", 0.95)],
        },
        # A place typed PERSON from `Sami` left a PERSON piece `Menzah`, which retyped the next LOCATION.
        {
            "Menzah Sami Ben Ali Trabelsi": [("Menzah Sami", "location", 0.9)],
            "Je vis au Menzah": [("Menzah", "location", 0.9)],
        },
    ],
)
def test_a_piece_never_shapes_the_conversation(found: dict[str, list[tuple[str, str, float]]]) -> None:
    """Final review of #91: a piece is masked where it is, and is no entity later messages link to."""
    messages = list(found)
    conv = per_message(found).anonymize_messages(messages)
    assert [Nona.restore(text, conv.mapping) for text in conv.texts] == messages
    if "Je vis au Menzah" in found:
        assert conv.texts[1] == "Je vis au LOCATION_1"
    if "merci de rien" in found:
        assert conv.texts[2] == "merci de rien"


def test_a_re_masked_word_is_never_joined_into_a_longer_span() -> None:
    """A re-masked word joined to a longer span could partly overlap the gazetteer's name, and the resolver
    keeps only the longer span (`Sami` leaked)."""
    text = "ena w Sami Ka3bi Bel7aj kallamni"
    out = pipeline({"Sami Ka3bi Bel7aj": ("person", 0.3)}).anonymize_messages([text]).texts[0]
    assert "Sami" not in out
    assert "Ka3bi" not in out


def test_an_arabizi_word_from_a_span_holding_a_person_is_a_person() -> None:
    nona = pipeline({"Ka3bi Sami": ("organization", 0.9)})
    assert "Ka3bi" not in nona.anonymize_messages(["el contrat ta3 Ka3bi Sami jeh"]).texts[0]


@pytest.mark.parametrize("verb", [v for v in SPEECH_VERBS if any(c.isdigit() for c in v)])
def test_a_speech_verb_with_digits_is_cut_and_not_masked_again(verb: str) -> None:
    assert never_name(verb)
    assert arabizi_cuts(verb, 0, len(verb)) == []


@pytest.mark.parametrize(("text", "view"), [("3ers m3a Sami", "aers maa Sami"), ("5er", "ker")])
def test_the_view_de_arabizes_darija_words(text: str, view: str) -> None:
    assert model_view(text) == view


@pytest.mark.parametrize("text", ["خالد وصل", "كريم وصل", "نبيل هنا"])
def test_a_model_span_on_an_arabic_common_word_name_is_still_retyped(text: str) -> None:
    """Review of #97: the #50 rule (a bare `كريم` needs a cue) is for finding a word without a model. A span
    the model flagged is still retyped to PERSON when it is a listed first name in Arabic script."""
    word = text.split()[0]
    assert detect({word: ("location", 0.6)}, text) == [(word, EntityType.PERSON, 0.6)]


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("b3atht l Canada", "Canada"),
        ("chouft Montreal lbare7", "Montreal"),
        ("kallamt Tunisie Telecom", "Tunisie Telecom"),
        ("weld Bab Jdid", "Bab Jdid"),
        ("jari Menzah", "Menzah"),
    ],
)
def test_a_place_after_a_speech_verb_or_kinship_word_stays_a_place(text: str, place: str) -> None:
    """Reviews of #97: the #50 cues aren't person cues for the model; a place often follows them."""
    assert all(t is not EntityType.PERSON for _, t, _ in detect({place: ("location", 0.9)}, text))


# --------------------------------------------------------------------- two people in one model span (#82)


@pytest.mark.parametrize(
    ("span", "masked"),
    [
        ("Sami & Ali", "PERSON_1 & PERSON_2"),
        ("Sami&Ali", "PERSON_1&PERSON_2"),
        ("Sami + Ali", "PERSON_1 + PERSON_2"),
        ("sami & amal", "PERSON_1 & PERSON_2"),
        ("Sami Zorgati & Ali Drira", "PERSON_1 & PERSON_2"),
        ("Sami & Ali & Mariem", "PERSON_1 & PERSON_2 & PERSON_3"),
        ("سامي & علي", "PERSON_1 & PERSON_2"),
        # quotes and markup go with the separator, or `PERSON_1` would be restored as `Sami**`
        ("Sami** & **Ali", "PERSON_1** & **PERSON_2"),
        # a side doesn't start with a listed first name
        ("Sami Zorgati & Fils", "PERSON_1"),
        ("Sami & Trabelsi", "PERSON_1"),
        ("Hazem & Bacem", "PERSON_1"),
        ("Sami & Ali & Fils", "PERSON_1"),
        ("Sami & 45", "PERSON_1"),
        ("Sami &", "PERSON_1 &"),
        # the same first name twice: linking would make them one person, and restore one name for both
        ("Ahmed Ben Salem & Ahmed", "PERSON_1"),
        ("Ali Youssef & Youssef", "PERSON_1"),
        ("Ahmed Trabelsi & Mariem Trabelsi", "PERSON_1 & PERSON_2"),  # one surname, two people
        # also written inside one name
        ("Youssef, Sami", "PERSON_1"),
        ("Sami\nTrabelsi", "PERSON_1"),
        ("Jean-Pierre", "PERSON_1"),
        ("S. Trabelsi", "PERSON_1"),
    ],
)
def test_a_model_span_over_two_people_is_cut_between_them(span: str, masked: str) -> None:
    text = f"Rdv avec {span} demain"
    result = pipeline({span: ("person", 0.9)}).anonymize(text)
    assert result.text == f"Rdv avec {masked} demain"


def test_people_cut_from_one_span_link_to_later_mentions() -> None:
    nona = per_message(
        {"Équipe : Sami & Ali": [("Sami & Ali", "person", 0.9)], "Ali a signé": [("Ali", "person", 0.9)]}
    )
    result = nona.anonymize_messages(["Équipe : Sami & Ali", "Ali a signé"])
    assert list(result.texts) == ["Équipe : PERSON_1 & PERSON_2", "PERSON_2 a signé"]
    assert Nona.restore("PERSON_2", result.mapping) == "Ali"  # was `Sami & Ali`


def test_a_low_cued_span_over_two_people_keeps_both_masked() -> None:
    """Cut before the cue rules, `Ali`, with no cue of its own, would be sent."""
    result = pipeline({"Sami & Ali": ("person", 0.3)}).anonymize("Rdv m3a Sami & Ali ghodwa")
    assert result.text == "Rdv m3a PERSON_1 & PERSON_2 ghodwa"


def test_the_words_of_a_cut_span_are_still_looked_for_around_a_typed_placeholder() -> None:
    """The recognizer's span is cut as the resolved one is, placeholders first, or its words lose the
    confident detection that spreads them (look-ahead)."""
    result = pipeline({"PERSON_1 Sami Zorgati & Ali": ("person", 0.9)}).anonymize(
        "Zorgati ? PERSON_1 Sami Zorgati & Ali"
    )
    assert "Zorgati" not in result.text
    assert "Ali" not in result.text


_PARTS = st.lists(
    st.sampled_from(
        [
            "Sami",
            "Ali",
            "Trabelsi",
            "Ben Salah",
            "Bacem",
            "Mo3ez",
            "A",
            "45",
            "José",
            "Jose\u0301",
            "سامي",
            "وعلي",
        ]
    ),
    min_size=1,
    max_size=6,
)
_GAPS = st.sampled_from(
    [", ", ",", "/", " & ", "&", " + ", "\n", "\r\n", "\n- ", " - ", "-", " ", "، ", "; ", ". "]
)


@given(_PARTS, st.data())
def test_cutting_a_span_only_unmasks_separators(parts: list[str], data: st.DataObject) -> None:
    text = parts[0]
    for part in parts[1:]:
        text += data.draw(_GAPS) + part
    whole = Span(0, len(text), EntityType.PERSON, 0.9, "ner")
    pieces, _, came_from = _apart(text, [whole], {})
    assert all(a.end <= b.start for a, b in pairwise(pieces))
    outside = "".join(c for i, c in enumerate(text) if not any(p.start <= i < p.end for p in pieces))
    assert not set(outside) - set(" \r\n&+")
    assert len(pieces) == 1 or all(first_name_at(text, p.start, p.end) for p in pieces)
    for a, b in permutations(pieces, 2):
        assert not canonical_tokens(a.text_in(text)) <= canonical_tokens(b.text_in(text))
    assert came_from == ({} if len(pieces) == 1 else dict.fromkeys(pieces, whole))


def test_a_pair_cut_apart_is_still_known_whole() -> None:
    """The whole matches in any case, a single name only as written: without it, both were sent."""
    first, second = "Participants : Skander & Sami", "w9tech yjiw skander & sami ?"
    nona = per_message({first: [("Skander & Sami", "person", 0.9)], second: []})
    assert nona.anonymize_messages([first, second]).texts[1] == "w9tech yjiw PERSON_1 & PERSON_2 ?"


def test_the_words_of_people_cut_apart_still_spread_when_the_pair_comes_back() -> None:
    first, second = "Skander Zghal & Sami Jemaa", "Skander Zghal & Sami Jemaa ok, voir Jemaa et Zghal"
    nona = per_message({first: [(first, "person", 0.9)], second: []})
    text = nona.anonymize_messages([first, second]).texts[1]
    assert not re.search("Skander|Zghal|Sami|Jemaa", text)


def test_a_pair_in_lowercase_is_cut_like_the_first_time() -> None:
    first, second, third = "Avec Ahmed & Ali", "w ahmed & ali ?", "Ali ok"
    nona = per_message({first: [("Ahmed & Ali", "person", 0.9)], second: [], third: [("Ali", "person", 0.9)]})
    result = nona.anonymize_messages([first, second, third])
    assert result.texts == ("Avec PERSON_1 & PERSON_2", "w PERSON_1 & PERSON_2 ?", "PERSON_2 ok")
    assert Nona.restore(result.texts[2], result.mapping) == third


def test_people_cut_apart_restore_exactly() -> None:
    texts = ["Équipe : Sami & Ali & Mariem", "sami & ali & mariem ?"]
    nona = per_message({texts[0]: [("Sami & Ali & Mariem", "person", 0.9)], texts[1]: []})
    result = nona.anonymize_messages(texts)
    assert Nona.restore(result.texts[0], result.mapping) == texts[0]


# ------------------------------------------------------------- accents written as combining marks (NFD, #242)


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


@pytest.mark.parametrize(
    "name", ["Hélène", "Mélanie Trabelsi", "Éléonore", "Maïté", "CÉCILE", "أمين", "Sami"]
)
@pytest.mark.parametrize("found", [("person", 0.9), ("person", 0.3), ("location", 0.8)])
def test_decomposed_accents_are_masked_like_composed_ones(name: str, found: tuple[str, float]) -> None:
    """`Hélène Trabelsi` was sent as `HélèPERSON_1`: cut at `le`, a stopword between two marks."""
    text = f"m3a {name} ghodwa"
    nona = pipeline({name: found})  # the fake model, like the real one, knows the composed form only
    assert nona.anonymize(nfd(text)).text == nona.anonymize(text).text == "m3a PERSON_1 ghodwa"


def test_an_accent_before_its_letter_does_not_hide_the_capital() -> None:
    """Some PDF copies put it there: a low score needs a capital, which must be read past the accent."""
    result = pipeline({"\u0301Eric Zorgval": ("person", 0.3)}).anonymize("m3a \u0301Eric Zorgval ghodwa")
    assert result.text == "m3a \u0301PERSON_1 ghodwa"
    spans = clean("\u0301Eric Zorgval", 0, 13)
    assert spans == [(1, 13)]


def test_a_decomposed_name_restores_as_written() -> None:
    text = nfd("Avec Hélène demain, Zoé aussi")
    result = pipeline({"Hélène": ("person", 0.9), "Zoé": ("person", 0.9)}).anonymize(text)
    assert result.text == "Avec PERSON_1 demain, PERSON_2 aussi"
    assert Nona.restore(result.text, result.mapping) == text


@given(st.text(st.sampled_from("aeé\u0301\u0308\u0332\u064b\u0654\u0627 3كس,"), max_size=30))
def test_composed_text_maps_back_to_whole_letters(text: str) -> None:
    read, origin = composed(text)
    if origin is None:
        assert read == text
        return
    assert len(origin) == len(read) + 1
    assert (origin[-1], sorted(set(origin))) == (len(text), origin)
    for i, c in enumerate(read):
        written = text[origin[i] : origin[i + 1]]
        assert written == c or unicodedata.normalize("NFD", written)[0] == unicodedata.normalize("NFD", c)[0]


def test_two_people_with_decomposed_accents_are_cut_apart() -> None:
    """#82 and #242 together: the first name is read whole, marks included."""
    text = nfd("Bonjour Zoé & Hélène, merci")
    result = pipeline({"Zoé & Hélène": ("person", 0.9)}).anonymize(text)
    assert (
        result.text
        == pipeline({"Zoé & Hélène": ("person", 0.9)}).anonymize("Bonjour Zoé & Hélène, merci").text
    )
    assert Nona.restore(result.text, result.mapping) == text


def test_a_lone_decomposed_accent_does_not_drop_a_place() -> None:
    """`à` is one letter outside ASCII, composed or not: the span isn't lowercase Latin text."""
    text = "نمشي à قربص غدوة"
    nona = pipeline({"à قربص": ("location", 0.9)})
    assert "قربص" not in nona.anonymize(text).text
    assert "قربص" not in nona.anonymize(nfd(text)).text


def test_a_letter_that_nfc_writes_with_two_characters_keeps_the_offsets() -> None:
    text = "avec Ka\u0958\u0301 ici"
    read, origin = composed(text)
    assert origin is not None
    assert len(origin) == len(read) + 1
    assert text[origin[5] : origin[read.index(" ici")]] == "Ka\u0958\u0301"


# ------------------------------------------------------ a family name in lowercase after a name (#83)


@pytest.mark.parametrize(
    ("text", "found", "expected"),
    [
        # what the real model gives, or close: the whole name unsure, or taken for a place
        ("m3a Mootez ben salah", {"Mootez ben salah": ("person", 0.45)}, "m3a PERSON_1 PERSON_2"),
        ("avec Mootez ben zghal", {"Mootez ben zghal": ("location", 0.35)}, "avec PERSON_1 PERSON_2"),
        ("m3a Mootez ben zghal", {"Mootez": ("person", 0.9)}, "m3a PERSON_1 PERSON_2"),
        ("m3a Mootez trabelsi", {"Mootez": ("person", 0.9)}, "m3a PERSON_1 PERSON_2"),
        ("m3a Mootez ben héla", {"Mootez": ("person", 0.9)}, "m3a PERSON_1 PERSON_2"),
        ("vu Mootez ben zghal", {"Mootez ben zghal": ("location", 0.35)}, "vu PERSON_1 PERSON_2"),
        ("vu Mootez ben el kahla", {"Mootez": ("person", 0.9)}, "vu PERSON_1 PERSON_2"),
        ("vu Mootez ben cheikh", {"Mootez": ("person", 0.9)}, "vu PERSON_1 PERSON_2"),
        ("vu Mootez ben haj", {"Mootez": ("person", 0.9)}, "vu PERSON_1 PERSON_2"),
        ("vu Mootez ben m'rad", {"Mootez": ("person", 0.9)}, "vu PERSON_1 PERSON_2"),
        ("MOOTEZ BEN ZGHAL", {"MOOTEZ": ("person", 0.9)}, "PERSON_1 PERSON_2"),
        ("vu Mootez\u00a0ben\u00a0zghal", {"Mootez": ("person", 0.9)}, "vu PERSON_1\u00a0PERSON_2"),
        ("vu Mootez ben abd allah", {"Mootez": ("person", 0.9)}, "vu PERSON_1 PERSON_2"),
        ("vu Mootez ben zghal.Merci", {"Mootez": ("person", 0.9)}, "vu PERSON_1 PERSON_2.Merci"),
        ("Mootez ben zghal's car", {"Mootez": ("person", 0.9)}, "PERSON_1 PERSON_2's car"),
        # no first name before it
        ("Rdv avec client ben zghal", {"client ben zghal": ("person", 0.3)}, "Rdv avec client ben zghal"),
        ("Dossier trabelsi", {"Dossier trabelsi": ("person", 0.4)}, "Dossier trabelsi"),
        ("Clinique ben zghal", {"Clinique ben zghal": ("person", 0.4)}, "Clinique ben zghal"),
        ("Garage ben zghal", {"Garage ben zghal": ("organization", 0.9)}, "Garage ben zghal"),
        ("Mootez ben zghal\u2122", {"Mootez": ("person", 0.9)}, "PERSON_1 ben zghal\u2122"),
        # everyday words after a name
        ("m3a Sami fel bureau", {"Sami": ("person", 0.9)}, "m3a PERSON_1 fel bureau"),
        ("Sami barcha", {"Sami": ("person", 0.9)}, "PERSON_1 barcha"),
        ("Mariem bent khalti jet", {"Mariem": ("person", 0.9)}, "PERSON_1 bent khalti jet"),
        ("Paul bent down", {"Paul": ("person", 0.9)}, "PERSON_1 bent down"),
        ("Sami ben@example", {"Sami": ("person", 0.9)}, "PERSON_1 ben@example"),
        # the known cost: `ben`, the French filler
        ("Sami ben alors tu viens ?", {"Sami": ("person", 0.9)}, "PERSON_1 PERSON_2 tu viens ?"),
    ],
)
def test_a_lowercase_family_name_after_a_name(
    text: str, found: dict[str, tuple[str, float]], expected: str
) -> None:
    for written in (text, nfd(text)):
        result = pipeline(found).anonymize(written)
        assert result.text == unicodedata.normalize("NFD" if written != text else "NFC", expected)
        assert Nona.restore(result.text, result.mapping) == written


def test_a_long_name_found_once_does_not_hide_the_short_one_later() -> None:
    """Masked as one long span, `Mootez` alone would never become a known form."""
    texts = ["m3a Mootez ben zghal", "Mootez ben zghal jawebni", "chnowa rajja3 Mootez"]
    nona = per_message(
        {
            texts[0]: [("Mootez ben zghal", "person", 0.4)],
            texts[1]: [("Mootez", "person", 0.6)],
            texts[2]: [],
        }
    )
    assert "Mootez" not in " ".join(nona.anonymize_messages(texts).texts)


def test_a_family_name_never_merges_two_people() -> None:
    first, second = "Bonjour, je suis Karim Trabelsi", "Rdv m3a Mootez trabelsi ghodwa"
    nona = per_message({first: [("Karim Trabelsi", "person", 0.9)], second: [("Mootez", "person", 0.9)]})
    result = nona.anonymize_messages([first, second])
    assert [Nona.restore(t, result.mapping) for t in result.texts] == [first, second]


@pytest.mark.parametrize(
    ("allowed", "expected"),
    [("ben zghal", "m3a PERSON_1 ben zghal"), ("Mootez ben zghal", "m3a Mootez ben zghal")],
)
@pytest.mark.parametrize("found", [("Mootez", 0.9), ("Mootez ben zghal", 0.4)])
def test_an_allowed_name_stays(allowed: str, expected: str, found: tuple[str, float]) -> None:
    model = fake({found[0]: ("person", found[1])})
    nona = Nona([*default_recognizers(), NerRecognizer(model)], allowlist=[allowed])
    assert nona.anonymize("m3a Mootez ben zghal").text == expected


@pytest.mark.parametrize("run", ["\u0640", "\u064b", "a\u0301", "el "])
def test_a_long_run_after_a_name_takes_linear_time(run: str) -> None:
    """The tatweel is a letter and a mark: matched two ways, 24 of them took minutes."""
    assert family_after("Sami ben " + run * 50_000 + "@", 4) is None
