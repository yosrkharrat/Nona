from __future__ import annotations

import re
import unicodedata

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from nona import Nona as TopLevelNona
from nona.bench.generate import TEMPLATES, generate
from nona.core import Anonymized, DetectorError, EntityType, Nona, NormalizedDoc, Policy, Span
from nona.core.normalize import DROPPED, normalize
from nona.core.pipeline import _blanked
from nona.core.pseudonymize import DEFAULT_POLICIES
from nona.core.recognizers.phone import PhoneRecognizer
from nona.core.recognizers.span import to_span
from nona.core.resolver import REDACTED_BY_DEFAULT
from nona.core.walker import JSON, request_texts

ALL_REVERSIBLE = {t: Policy.PSEUDONYMIZE for t in EntityType}


def test_top_level_import() -> None:
    assert TopLevelNona is Nona


def test_end_to_end_example_from_the_api_doc() -> None:
    nona = Nona()
    result = nona.anonymize("Appelle Ahmed au +216 22 123 456 ou ahmed.bs@example.com")
    assert result.text == "Appelle PERSON_1 au PHONE_1 ou EMAIL_1"
    assert nona.restore("PERSON_1 confirmé, j'écris à EMAIL_1.", result.mapping) == (
        "Ahmed confirmé, j'écris à ahmed.bs@example.com."
    )


def test_cin_beats_phone_on_the_same_digits() -> None:
    result = Nona().anonymize("Ma CIN est 98353374.")
    assert result.text == "Ma CIN est NATIONAL_ID_1."


def test_iban_beats_the_rib_inside_it() -> None:
    result = Nona().anonymize("IBAN TN59 1000 6035 1835 9847 8831 merci")
    assert result.text == "IBAN IBAN_1 merci"


def test_cards_are_redacted_by_default() -> None:
    result = Nona().anonymize("carte 4242 4242 4242 4242")
    assert result.text == "carte [CARD]"
    assert len(result.mapping) == 0


def test_allowlist_and_denylist() -> None:
    nona = Nona(allowlist=["support@example.com"], denylist=["Projet Jasmin"])
    result = nona.anonymize("Écris à support@example.com et à sami@example.com au sujet du Projet Jasmin.")
    assert result.text == "Écris à support@example.com et à EMAIL_1 au sujet du CUSTOM_1."


def test_a_term_cannot_be_both_allowed_and_denied() -> None:
    with pytest.raises(ValueError, match="both allowed and denied"):
        Nona(allowlist=["Acme"], denylist=["ACME"])


def test_min_score_is_validated() -> None:
    with pytest.raises(ValueError, match="min_score"):
        Nona(min_score=1.5)


class Broken:
    name = "broken"
    supported_types = frozenset({EntityType.PERSON})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        raise RuntimeError(f"boom on {doc.original}")


def test_fails_closed_when_a_recognizer_crashes() -> None:
    """ADR-0003: no partly masked text; the error names the detector, never the text."""
    with pytest.raises(DetectorError) as info:
        Nona([*Nona()._recognizers, Broken()]).anonymize("Sami 22 123 456")
    assert info.value.detector == "broken"
    assert "Sami" not in str(info.value)


# --------------------------------------------------------------------------- properties

PIECES = [
    *"abcSAMI 0123456789+@.-_:/,\n",
    "PERSON_1",
    "PHONE_2",
    "٢",
    "ـ",
    "é",
    "ﬁ",
    "\u0301",  # a combining mark: a value cut before one is widened over the digits past it (#150)
    "\u200d",  # a zero-width joiner
    "22 123 456",
    "22.123.456",
    "@example.com",
]
texts = st.lists(st.sampled_from(PIECES), max_size=40).map("".join)


def _glued_to_latin_or_digit(result: Anonymized) -> bool:
    """Whether an issued placeholder touches an ASCII letter or digit in the anonymized text, or a character
    that normalizes to one (`٢`, `ﬁ`), past what normalization drops (`aـPHONE_1`): propagation looks for
    multi-word values on the normalized view (#87). A structured value may be followed by a letter (loose
    boundaries), so only a digit counts after one.

    Before a placeholder, any Latin letter counts too (`éPHONE_1`, `ÅPHONE_1` with the Angstrom sign), past
    up to three marks or format characters (`e\u0301PHONE_1`), and so does an ASCII letter or digit: restore
    refuses to write a value there since #140 (#148). Judged by Unicode names and a cap written here, not
    restore's own tables or `INVISIBLE_RUN_CAP`, so a restore regression still fails."""

    def ascii_word(c: str, digits_only: bool) -> bool:
        return any(x.isascii() and (x.isdigit() if digits_only else x.isalnum()) for x in normalize(c).text)

    def latin_letter(c: str) -> bool:
        folded = [x for x in unicodedata.normalize("NFKC", c) if x.isalpha()]
        return bool(folded) and all("LATIN" in unicodedata.name(x, "") for x in folded)

    def unseen(c: str) -> bool:
        return c in DROPPED or unicodedata.category(c) in {"Mn", "Mc", "Me", "Cf"}

    def latin_before(head: str) -> bool:  # the last visible character, at most three unseen ones back
        for _ in range(3 + 1):
            if not head:
                return False
            if not unseen(head[-1]):
                return latin_letter(head[-1]) or (head[-1].isascii() and head[-1].isalnum())
            head = head[:-1]
        return False

    for e in result.entities:
        name = e.type in {EntityType.PERSON, EntityType.LOCATION, EntityType.ORGANIZATION, EntityType.CUSTOM}
        for m in re.finditer(re.escape(e.placeholder) + r"(?!\d)", result.text):
            before = result.text[: m.start()].rstrip("".join(DROPPED))[-1:]
            after = result.text[m.end() :].lstrip("".join(DROPPED))[:1]
            if any(ascii_word(c, False) for c in before) or any(ascii_word(c, not name) for c in after):
                return True
            if latin_before(result.text[: m.start()]):
                return True
    return False


def canonical_form(text: str, result: Anonymized) -> str:
    """`text` with every pseudonymized mention written as its entity's canonical form."""
    parts, pos = [], 0
    for span, entity in sorted(
        ((m, e) for e in result.entities for m in e.mentions), key=lambda me: me[0].start
    ):
        parts += [text[pos : span.start], entity.canonical]
        pos = span.end
    return "".join([*parts, text[pos:]])


@given(texts)
@example("PERSON_1@example.com")  # an email whose local part looks like a placeholder
@example("M.Saaـ")  # #80: a name glued to a tatweel
@example("xphone" + "1" * 5000)  # #80: `int()` refuses more than 4300 digits
@example("é" + "ـ" * 4 + "22 123 456")  # past restore's invisible-run cap: it writes the value (#140)
def test_restore_inverts_anonymize_on_arbitrary_text(text: str) -> None:
    """FR-8: restore(anonymize(x)) == x up to linking. Each mention comes back as its entity's canonical form,
    so x itself comes back when no entity has two forms (`22 123 456` and `22.123.456` are one phone).

    Except where detection leaves a placeholder glued to an ASCII letter or digit, also once normalized
    (`M.٢PERSON_1` → `M.PERSON_2PERSON_1`, `aPHONE_1`, `٢PHONE_1`), or after any Latin letter (`éPHONE_1`,
    #140): restore doesn't write a value there, so it stays masked (#87, #148). That is judged on the
    anonymized text, without the boundaries restore uses, so a restore regression still fails.
    """
    nona = Nona(policies=ALL_REVERSIBLE)
    result = nona.anonymize(text)
    assume(not _glued_to_latin_or_digit(result))
    restored = nona.restore(result.text, result.mapping)
    assert restored == canonical_form(text, result)
    if all(len({m.text_in(text) for m in e.mentions}) == 1 for e in result.entities):
        assert restored == text


@pytest.mark.parametrize(
    "text",
    [
        "é22 123 456",
        "e\u030122 123 456",  # the accent as a combining mark
        "e\u0301\u200d\u200d22 123 456",  # three invisible characters, restore's cap
        "\u212b22 123 456",  # the Angstrom sign, Latin once NFKC-folded
        "1\u200d22 123 456",  # an ASCII digit past a zero-width joiner
    ],
)
def test_a_value_glued_to_a_latin_letter_or_digit_stays_masked(text: str) -> None:
    """#148: the property test skips these (`_glued_to_latin_or_digit`), so their outcome is pinned here.
    Since #140 restore writes no value right after a Latin letter or an ASCII digit, past up to three
    invisible characters: the placeholder stays, nothing leaks."""
    nona = Nona(policies=ALL_REVERSIBLE)
    result = nona.anonymize(text)
    assert result.text == text[: -len("22 123 456")] + "PHONE_1"
    assert _glued_to_latin_or_digit(result)
    assert nona.restore(result.text, result.mapping) == result.text


@given(texts)
def test_anonymize_is_deterministic(text: str) -> None:
    assert Nona().anonymize(text) == Nona().anonymize(text)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**32 - 1))
def test_round_trip_and_no_structured_value_left_on_generated_data(seed: int) -> None:
    nona = Nona(policies=ALL_REVERSIBLE)
    structured = {EntityType.EMAIL, EntityType.PHONE, EntityType.IP_ADDRESS, EntityType.IBAN, EntityType.RIB,
                  EntityType.CARD, EntityType.NATIONAL_ID}  # fmt: skip
    for conv in generate(len(TEMPLATES), seed=seed, prefix="g"):
        for turn in conv.turns:
            result = nona.anonymize(turn.text)
            assert nona.restore(result.text, result.mapping) == canonical_form(turn.text, result)
            for m in turn.mentions:
                if conv.entity(m.entity).type in structured:
                    assert m.text not in result.text, f"{m.text!r} left in {result.text!r}"


def test_a_structured_value_glued_to_a_letter_round_trips() -> None:
    """A value found glued to an Arabic letter is restored too (loose boundaries for structured types)."""
    n = Nona()
    for text in ["a@example.comـ", "رقمي22123456"]:
        result = n.anonymize(text)
        assert result.text != text
        assert n.restore(result.text, result.mapping) == text


_GLUED_VALUES = ["22 123 456", "+216 22 123 456", "a@x.com", "sami.ksouri@example.tn", "10.1.2.3"]
_TYPED = ["PERSON_1", "PHONE_1", "EMAIL_2", "LOCATION_12"]


@settings(max_examples=60, deadline=None)
@given(
    st.sampled_from(_GLUED_VALUES),
    st.sampled_from(["", "_", "-", "__", "-_"]),
    st.sampled_from(_TYPED),
    st.sampled_from(["tel ", "mail: ", "", "x\n"]),
)
@example("22 123 456", "", "PERSON_1", "tel ")  # the issue's examples
@example("a@x.com", "", "PERSON_1", "mail ")
@example("a@x.com", "_", "PERSON_1", "mail ")  # the e-mail's own guard refuses `_` and `-` after it
def test_a_value_glued_before_a_typed_placeholder_is_masked(
    value: str, sep: str, typed: str, prefix: str
) -> None:
    """#85: a typed placeholder glued after a structured value hid it from its recognizer, so the value went
    upstream in clear on first mention. The typed placeholder stays, its number is never issued, and the
    answer restores to the text exactly."""
    n = Nona()
    text = f"{prefix}{value}{sep}{typed} merci"
    result = n.anonymize(text)
    assert value not in result.text
    assert typed in result.text
    assert all(e.placeholder != typed for e in result.entities)
    assert n.restore(result.text, result.mapping) == text


def test_a_value_glued_before_a_typed_placeholder_is_masked_when_re_sent() -> None:
    """The restored text goes upstream masked again in the next message."""
    n = Nona()
    first = "mail a@x.comEMAIL_1 et tel 22123456PHONE_1"
    conv = n.anonymize_messages([first, first])
    assert [m.text for m in conv.messages] == ["mail EMAIL_2EMAIL_1 et tel PHONE_2PHONE_1"] * 2


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("PERSON_1@example.com", "EMAIL_1"),  # the first pass's e-mail is kept, not cut at the placeholder
        ("PERSON_1a@x.com", "EMAIL_1"),
        ("SamiPERSON_1", "SamiPERSON_1"),  # names aren't searched again: strict boundaries, #87
    ],
)
def test_the_second_pass_only_adds(text: str, masked: str) -> None:
    assert Nona().anonymize(text).text == masked


_AR_PHONE = "\u0662\u0662\u0661\u0662\u0663\u0664\u0665\u0666"  # 22123456 in Arabic-Indic digits


@pytest.mark.parametrize(
    ("messages", "masked", "restored"),
    [
        # masking the card puts `]` before the typed PERSON_1: restore would write Sami there
        (
            ["Sami est la", "carte 4242424242424242PERSON_1 merci"],
            "carte [CARD]PERSON_2 merci",
            "carte [CARD]PERSON_1 merci",
        ),
        (["mail b@y.com", f"EMAIL_1{_AR_PHONE} merci"], "EMAIL_2PHONE_1 merci", "EMAIL_1PHONE_1 merci"),
        # restore holds names to strict boundaries: it never reads PERSON_1 here, so it keeps its number
        (["Sami est la", f"ok PERSON_1{_AR_PHONE}"], "ok PERSON_1PHONE_1", "ok PERSON_1PHONE_1"),
        # glued to a digit once masked, as on main: restore doesn't touch it
        (["tel 22123456", "x 22123457PHONE_1"], "x PHONE_2PHONE_1", None),
        (["ip 10.9.9.9", "ip PERSON_1_10.1.2.3 ok"], "ip PERSON_1_IP_ADDRESS_2 ok", None),
    ],
)
def test_a_typed_placeholder_next_to_a_masked_value_never_restores_to_another_value(
    messages: list[str], masked: str, restored: str | None
) -> None:
    """Re-review of #92: once the glued value is masked, restore may find the typed placeholder. If its
    number was issued earlier, it gets a fresh one and comes back as typed."""
    n = Nona()
    conv = n.anonymize_messages(messages)
    assert conv.messages[-1].text == masked
    expected = messages[-1] if restored is None else restored
    assert n.restore(masked, conv.mapping) == expected


class Counting:
    """A custom structured recognizer that counts its passes."""

    name = "counting"
    supported_types = frozenset({EntityType.CUSTOM})

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        self.calls += 1
        return [
            Span(m.start(), m.end(), EntityType.CUSTOM, 1.0, self.name)
            for m in re.finditer(r"(?<![a-z0-9])emp-\d{5}(?![a-z0-9])", doc.text)
        ]


@pytest.mark.parametrize(
    ("text", "calls", "masked"),
    [
        ("id EMP-12345PERSON_1", 2, "id CUSTOM_1PERSON_1"),  # a custom ID is searched again
        ("PERSON_1 EMP-12345 PERSON_1", 1, "PERSON_1 CUSTOM_1 PERSON_1"),  # nothing glued, one pass
        ("Merci PERSON_1. (PERSON_1), EMP-12345", 1, "Merci PERSON_1. (PERSON_1), CUSTOM_1"),
        ("pas de placeholder", 1, "pas de placeholder"),
    ],
)
def test_the_second_pass_runs_only_when_a_placeholder_is_glued(text: str, calls: int, masked: str) -> None:
    recognizer = Counting()
    n = Nona([*Nona()._recognizers, recognizer], policies=ALL_REVERSIBLE)
    result = n.anonymize(text)
    assert result.text == masked
    assert recognizer.calls == calls
    # `CUSTOM_1PERSON_1`: a masked value glued to a placeholder stays masked in the reply (#87)
    expected = text if calls == 1 else masked
    assert n.restore(result.text, result.mapping) == expected


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        (
            "tel +216 22 123 456-sami.ksouri@example.tn-PERSON_1 ok",
            "tel EMAIL_1-PERSON_1 ok",
        ),
        ("x+216 22 123 456_12345678b.c@y.tnPERSON_1", "xEMAIL_1PERSON_1"),
    ],
)
def test_the_second_pass_never_cuts_into_a_first_pass_span(text: str, masked: str) -> None:
    """Re-review of #92: the e-mail found once the placeholder is blanked overlapped the phone, won the
    resolver and left `+216 22 123` in clear. Main kept the phone and sent the rest of the e-mail
    (`ksouri@example.tn`); now the phone and the e-mail the first pass finds are one span (#93)."""
    assert Nona().anonymize(text).text == masked


@pytest.mark.parametrize(
    "text",
    ["M. Samiـ", "M. ـSami", "Mme Ksouriـ w Ksouri", "M.ـSb", "M.Saaـ", " .ـلSami", "قول ـلسامي"],
)
def test_a_name_glued_to_a_tatweel_round_trips(text: str) -> None:
    """#80: normalization drops a tatweel, so the name's span leaves it out; up to two tatweels on either
    side, also around a proclitic, are a boundary, and restore puts the name back."""
    n = Nona(policies=ALL_REVERSIBLE)
    result = n.anonymize(text)
    assert "PERSON" in result.text
    assert n.restore(result.text, result.mapping) == text


@pytest.mark.parametrize(
    ("messages", "last"),
    [
        (["سامي", "قلت وـبـسامي"], "قلت وـبـPERSON_1"),  # two proclitics and two tatweels
        (["السيدة القصوري جات", "قول لـــالقصوري"], "قول لـــPERSON_1"),  # any number of tatweels
        (["السيدة القصوري جات", "قول القصُوري"], "قول PERSON_1"),  # a short vowel inside the name
        (["أمين", "تَأمين جات"], "تَأمين جات"),  # a short vowel before it: `تأمين` (insurance) isn't Amin
        (["السيد لطفي جا", "قلت ولطفي و للطفي"], "قلت وPERSON_1 و لPERSON_1"),  # a name starting with `ل`
        (["سامي", "قلت لِسامي"], "قلت لِPERSON_1"),  # a short vowel on the proclitic
        (["أمين", "أمينَة جات"], "أمينَة جات"),  # a short vowel inside a word: Amina isn't Amin
        (["Mme Zgolliـ est la", "rani m3a Zgolli"], "rani m3a PERSON_1"),
        (["السيدة القصوريـ جات", "شفت القصوري اليوم"], "شفت PERSON_1 اليوم"),
        (["السيدة القصوري جات", "قول لـالقصوري"], "قول لـPERSON_1"),  # a proclitic, then a tatweel
        (["السيدة القصوري جات", "قول القصـوري"], "قول PERSON_1"),  # a tatweel inside the name
        (["أمين", "أمينـة جات"], "أمينـة جات"),  # a tatweel inside a word: Amina isn't Amin
    ],
)
def test_propagation_and_tatweels(messages: list[str], last: str) -> None:
    conv = Nona(policies=ALL_REVERSIBLE).anonymize_messages(messages)
    assert conv.messages[-1].text == last


@pytest.mark.parametrize(
    "answer", ["قلت سَـلPERSON_1 اليوم", "™PERSON_1", " ٢PHONE_1", "ok PERSON_1\u0301 la", "aـPHONE_1"]
)
def test_a_multi_word_value_is_restored_only_where_the_normalized_view_finds_it(answer: str) -> None:
    """Propagation looks for a multi-word value on the normalized view, where `سَـل` is `سل` glued to the name,
    `™` is `tm` and `٢` is `2`, and where a combining mark would compose with the name's last letter (`í`):
    restore leaves the placeholder there."""
    n = Nona(policies=ALL_REVERSIBLE)
    first = n.anonymize_messages(["سامي الطرابلسي, phone +216 22 123 456"])
    assert first.mapping.value("PERSON_1") == "سامي الطرابلسي"
    assert n.restore(answer, first.mapping) == answer


def test_a_one_word_name_before_a_combining_mark_round_trips() -> None:
    """Propagation finds a one-word name on the original text, where a decomposed accent after it is no
    letter; only a multi-word value, found on the normalized view, would compose with it."""
    n = Nona(policies=ALL_REVERSIBLE)
    conv = n.anonymize_messages(["Mme Sami est la", "ok Sami\u0301x"])
    assert conv.messages[1].text == "ok PERSON_1\u0301x"
    assert n.restore(conv.messages[1].text, conv.mapping) == "ok Sami\u0301x"


def test_a_multi_word_name_after_a_tatweel_and_a_mark_round_trips() -> None:
    """A tatweel is a base character: the mark after it composes with nothing."""
    n = Nona(policies=ALL_REVERSIBLE)
    mapping = n.anonymize_messages(["Mme Sami Ksouri est la"]).mapping
    assert n.restore("ok PERSON_1ـ\u0301 x", mapping) == "ok Sami Ksouriـ\u0301 x"


@pytest.mark.parametrize("text", ["İBAN 1", "RİB 12", "LOCATİON_1", "PER\u017fON_1", "PHONE 1 ok"])
def test_a_placeholder_with_a_letter_regex_case_folding_takes_for_ascii(text: str) -> None:
    """`İ` matches `I` case-insensitively but `upper()` keeps it: no crash, in anonymize or restore."""
    n = Nona(policies=ALL_REVERSIBLE)
    result = n.anonymize(text)
    assert n.restore(text, n.anonymize_messages(["Mme Sami est la"]).mapping) is not None
    assert n.restore(result.text, result.mapping) == canonical_form(text, result)


def test_a_phone_before_a_combining_mark_round_trips() -> None:
    n = Nona(policies=ALL_REVERSIBLE)
    mapping = n.anonymize_messages(["phone +216 22 123 456"]).mapping
    assert n.restore("x PHONE_1\u0301٢ y", mapping) == "x +216 22 123 456\u0301٢ y"


@pytest.mark.parametrize("text", ["xphone" + "1" * 5000, "phone " + "1" * 5000, "xPERSON_" + "1" * 5000])
def test_a_type_word_before_a_long_digit_run_is_no_placeholder(text: str) -> None:
    """#80: placeholder numbers have at most 6 digits, as issued; `int()` refuses more than 4300."""
    n = Nona(policies=ALL_REVERSIBLE)
    result = n.anonymize(text)
    assert n.restore(result.text, result.mapping) == canonical_form(text, result)
    assert n.restore(text, result.mapping) == text


@pytest.mark.parametrize(
    "text",
    [
        "M.٢PERSON_1",
        "esmi سميرPERSON_1",
        "a+822 123 4560",
        "a::-@example.com",
        "٢+2522 123 456",  # glued to `2` on the normalized view
        "aـ+2522 123 456",  # glued to `a` past a tatweel
        "PERSON_1\u0662\u0662\u0661\u0662\u0663\u0664\u0665\u0666",  # Arabic-Indic phone after one, #85
    ],
)
def test_a_placeholder_detection_leaves_glued_stays_masked(text: str) -> None:
    """#87: restore doesn't write a value where propagation couldn't find it again: the glued placeholder
    stays in the reply, and no value went upstream."""
    n = Nona(policies=ALL_REVERSIBLE)
    result = n.anonymize(text)
    assert result.entities
    assert not any(m.text_in(text) in result.text for e in result.entities for m in e.mentions)
    restored = n.restore(result.text, result.mapping)
    assert any(re.search(re.escape(e.placeholder) + r"(?!\d)", restored) for e in result.entities)


def test_arabic_look_ahead_spreads_listed_names_only() -> None:
    """No capitals in Arabic: an unlisted word of a name (`الثاني`, the second) must not spread."""
    assert Nona().anonymize("رقم محمد الثاني. الطابق الثاني").text == "رقم PERSON_1 الثاني. الطابق الثاني"


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        # a value glued to letters, a lower- or mixed-case placeholder among them
        ("tel 22123456abc", "tel PHONE_1abc"),
        ("tel22123456", "telPHONE_1"),
        ("tel 22 123 456abc", "tel PHONE_1abc"),
        ("tel 22123456person_1", "tel PHONE_1person_1"),
        ("tel 22123456Person_1", "tel PHONE_1Person_1"),
        ("ip10.0.0.1", "ipIP_ADDRESS_1"),
        ("card4242424242424242", "card[CARD]"),
        # an e-mail followed by `-` or `_`
        ("mail a@x.com- merci", "mail EMAIL_1- merci"),
        ("mail a@x.com-merci", "mail EMAIL_1-merci"),
        ("mail a@x.com_x", "mail EMAIL_1_x"),
        ("mail a@x.com_person_1", "mail EMAIL_1_person_1"),
        ("a@x.comPERSON_1 ok", "EMAIL_1PERSON_1 ok"),  # the TLD stops at the typed placeholder
        ("a@x.com.PERSON_1 ok", "EMAIL_1.PERSON_1 ok"),
        ("a@x.com-PERSON_1 ok", "EMAIL_1-PERSON_1 ok"),
        # an IBAN keeps its country code when letters are glued to it
        ("iban TN5910006035183598478831abc", "iban IBAN_1abc"),
        ("ibanTN5910006035183598478831", "ibanIBAN_1"),
        ("iban FR7630006000011234567890189x", "iban IBAN_1x"),
        # review of #106: a glued card stays a card, though `rd` + its digits pass mod 97
        ("card4622436890898261", "card[CARD]"),
        ("card_4242424242424242", "card_[CARD]"),
        # the number of a placeholder doesn't start a spaced card
        ("PERSON_2 4139 4411 7715 1620", "PERSON_2 [CARD]"),
        ("x_2 4139 4411 7715 1620", "x_2 [CARD]"),
        ("card_4242 4242 4242 4242", "card_[CARD]"),
        # review round 3: a placeholder's digit doesn't hide the letters glued to a value
        ("PERSON_1abc22123456", "PERSON_1abcPHONE_1"),
        ("PERSON_1tel22123456", "PERSON_1telPHONE_1"),
        # `_` hides nothing after a CIN or an IPv6, nor before an IPv4 that no placeholder holds
        ("cin 12345678_", "cin NATIONAL_ID_1_"),
        ("ip fe80::1_x", "ip IP_ADDRESS_1_x"),
        ("ip x_10.0.0.1", "ip x_IP_ADDRESS_1"),
        ("email_10.0.0.1", "email_IP_ADDRESS_1"),  # a word, not a placeholder
        ("PERSON_10.0.0.1", "PERSON_10.0.0.1"),  # `PERSON_1` and `0.0.0.1`, or `PERSON_10`: left alone
        # what was blanked keeps two numbers apart
        ("22 123 456abc 22 123 457", "PHONE_1abc PHONE_2"),
        # `_` and a lone `.` don't hide a value
        (".a@x.com", ".EMAIL_1"),
        ("10.0.0.1_ ok", "IP_ADDRESS_1_ ok"),
        (".10.0.0.1 ok", ".IP_ADDRESS_1 ok"),
        ("4242424242424242_ ok", "[CARD]_ ok"),
        # an e-mail after a phone and `-`; a phone cut by an e-mail
        ("tel 22123456-a@x.comPERSON_1", "tel EMAIL_1PERSON_1"),
        ("tel 22 123 456-a@x.com ok", "tel EMAIL_1 ok"),
        # `.` and `/` between a typed placeholder and a value
        ("ip PERSON_1.10.1.2.3", "ip PERSON_1.IP_ADDRESS_1"),
        ("cin PERSON_1/12345678", "cin PERSON_1/NATIONAL_ID_1"),
        # left as they were: letters and digits mixed, an order reference, a short number
        ("sha 3f2a91827364e5", "sha 3f2a91827364e5"),
        # a cue doesn't reach past blanked letters: `AB22123456` after `ref` is masked, a phone being likelier
        ("ref AB22123456", "ref ABPHONE_1"),
        ("commande22123456", "commande22123456"),  # an order cue glued: an order number, as after a space
        ("ref22123456abc", "ref22123456abc"),
        ("iPhone15 pro", "iPhone15 pro"),
        # #107: two phones joined by a dash, glued to a word
        ("tel98100004-22123457", "telPHONE_1-PHONE_2"),
        ("98100004-22123457abc", "PHONE_1-PHONE_2abc"),
        ("98100004-22123457PERSON_1", "PHONE_1-PHONE_2PERSON_1"),
        ("carte 42342432-97178960", "carte [CARD]"),  # 16 digits that pass Luhn stay a card
        ("commande 98100004-22123457", "commande 98100004-PHONE_1"),  # as `commande 98100004 - 22123457`
        # #217: a card with letters or a placeholder glued to its end, whose first half reads as a phone
        ("ref 43242211 57438030abc", "ref [CARD]abc"),  # that phone, after an order cue, is written as it is
        ("ref 43242211-57438030PERSON_1", "ref [CARD]PERSON_1"),
        ("43242211 10000000abc", "[CARD]abc"),  # ... or the second half isn't a phone
        ("tel 98100004 et 43242211 10000000abc", "tel PHONE_1 et [CARD]abc"),
        ("43242211 57438030abc", "PHONE_1 PHONE_2abc"),  # nothing of it in clear: the phones stay
        ("ref 43242211 57438031abc", "ref 43242211 PHONE_1abc"),  # not a card: fails Luhn
        # ... nor one read by chance across phones, the first of which only the last search finds
        ("41 931 484 0749786720 12kg", "PHONE_1 PHONE_2 12kg"),
        ("tel 96 77 61 97 55135665 12kg", "tel PHONE_1 PHONE_2 12kg"),
        # ... and a phone it hid is searched for again
        ("abc63098629 22600026 18 06 12 34 56 78", "abc[CARD] PHONE_1"),
        # #219: a card or a RIB glued to an order word: what a space gives
        ("ref4242424242424242", "ref[CARD]"),
        ("Commande4242 4242 4242 4242.", "Commande[CARD]."),
        ("facture4242-4242-4242-4242 12/27", "facture[CARD] 12/27"),
        ("réf4242424242424242abc", "réf[CARD]abc"),
        ("ref4242424242424242PERSON_1", "ref[CARD]PERSON_1"),
        ("refno4242424242424242", "refno[CARD]"),
        ("طلبية4242424242424242", "طلبية[CARD]"),
        ("ref26848043 84543058", "ref[CARD]"),
        ("ref43242211 57438030abc", "ref[CARD]abc"),
        ("ref4242424242424242 22 123 456", "ref[CARD] PHONE_1"),
        ("ref10006035183598478831", "refRIB_1"),
        ("ref10 006 0351835984788 31 merci", "refRIB_1 merci"),
        ("commande22123456 98100005", "commande22123456 PHONE_1"),  # fails Luhn: an order number, a phone
        ("ref4242424242424243", "ref4242424242424243"),
        # ... a run read by chance from the order number never sends the end of the card after it
        ("ref2022 4242 4242 4242 4242", "ref[CARD]"),
        ("commande22123451 4111 1111 1111 1111", "commande[CARD]"),
        ("ref2023 4242 4242 4242 4242", "ref2023 [CARD]"),
        # ... nor with letters glued to that card, which only the second pass finds
        ("ref2022 4242 4242 4242 4242kg", "ref[CARD]kg"),
        ("commande37307607 5244 0404 8761 9323abc", "commande[CARD]abc"),
        ("ref 36939331-23-498-055PERSON_1", "ref [CARD]PERSON_1"),  # 13 of its 16 digits pass Luhn too
        # ... and a RIB over a card is redacted with it: a card must never be restorable
        ("carte 6724 5780 5673 4889 6396kg", "carte [CARD]kg"),
        ("carte 12 553 5495387297950 08PERSON_1", "carte [CARD]PERSON_1"),
        ("facture20251201000127", "facture[CARD]"),  # passes Luhn: over-masks, as after a space
        ("3ref4242424242424242", "3ref4242424242424242"),  # letters and digits mixed: a key
        # #208: a CIN joined to another number by a dash: what a space gives
        ("CIN 07311842-22123456", "CIN NATIONAL_ID_1-NATIONAL_ID_2"),
        ("22123456-07311842 CIN", "NATIONAL_ID_1-NATIONAL_ID_2 CIN"),
        ("CIN 07311842-01234567abc", "CIN NATIONAL_ID_1-NATIONAL_ID_2abc"),
        ("CIN 07311842-0612345678", "CIN NATIONAL_ID_1-PHONE_1"),
        ("CIN et tel :\n-07311842\n-22 123 456", "CIN et tel :\n-NATIONAL_ID_1\n-PHONE_1"),
        ("CIN :\n-07311842-22 123 456", "CIN :\n-NATIONAL_ID_1-PHONE_1"),
        (
            "CIN :\n-07311842\ntel :\n-22123456",
            "CIN :\n-NATIONAL_ID_1\ntel :\n-NATIONAL_ID_2",
        ),  # as after `- `
        ("CIN 07311842A-01234567", "CIN NATIONAL_ID_1A-NATIONAL_ID_2"),  # the second pass blanks the `A`
        (
            "carte ref 2024A-12345678",
            "carte ref 2024A-NATIONAL_ID_1",
        ),  # ... here too: over-masks, never leaks
        ("| CIN |-07311842|", "| CIN |-NATIONAL_ID_1|"),
        # ... not `07311842-22`, a French mobile, which sent the rest of the next phone
        ("CIN 07311842-22 123 456", "CIN NATIONAL_ID_1-PHONE_1"),
        ("cin07311842-22.123.456", "cinNATIONAL_ID_1-PHONE_1"),
        ("CIN 07311842 -22 123 456", "CIN NATIONAL_ID_1 -PHONE_1"),
        ("CIN (07311842-22 123 456)", "CIN (NATIONAL_ID_1-PHONE_1)"),
        ("CIN 07311842\u201022 123 456", "CIN NATIONAL_ID_1\u2010PHONE_1"),
        ("CIN 07311842\u221222 123 456", "CIN NATIONAL_ID_1\u2212PHONE_1"),
        # ... unless nothing is found in its place: `06123456-78` is the phone, with another one after it
        ("carte perdue, tel 06123456-78 98 100 004", "carte perdue, tel PHONE_1 PHONE_2"),
        ("carte perdue, tel 06123456-78.98.100.004", "carte perdue, tel PHONE_1.PHONE_2"),
        ("CIN 07311842-22 22123456", "CIN PHONE_1 NATIONAL_ID_1"),
        ("CIN 06359357-24 24112003", "CIN PHONE_1 NATIONAL_ID_1"),
        # ... and the phone found in its place is blanked in turn, or it hides the next one
        ("CIN 01502649 06.20.69.66.91 20 910 559", "CIN NATIONAL_ID_1 PHONE_1 PHONE_2"),
        ("CIN 04350950-07.59.52.83.46 55 535 049", "CIN NATIONAL_ID_1-PHONE_1 PHONE_2"),
        ("tel 07311842-22", "tel PHONE_1"),  # no CIN: still a phone
        ("carte 07311842-22", "carte PHONE_1"),
        ("carte 42342432-97178961", "carte NATIONAL_ID_1-NATIONAL_ID_2"),  # not a card: fails Luhn
        ("RIB carte 10006035-18359847-8831", "RIB carte RIB_1"),  # a longer value keeps its groups
        # #107: a CIN glued to its cue
        ("cin12345678", "cinNATIONAL_ID_1"),
        ("CIN-07311842 merci", "CIN-NATIONAL_ID_1 merci"),
        ("cin22123456", "cinNATIONAL_ID_1"),  # a CIN, not a phone, as after `cin `
        # #107: an IBAN glued to `iban`, whole: only its RIB was masked, or nothing
        ("ibanTN59 1000 6035 1835 9847 8831", "ibanIBAN_1"),
        ("ibanTN59 1000 6035 1835 9847 8831 2 rue X", "ibanIBAN_1 2 rue X"),
        ("ibanNL91ABNA0417164300 ok", "ibanIBAN_1 ok"),
        ("ibanNo1581 9332 9937 7196 8592", "ibanNoRIB_1"),  # `No`: number, though `no1581…` passes mod 97
        ("ibanNO9386011117947", "ibanIBAN_1"),
        ("ibanFR31 3444 2450 6267 1466 6297 677", "ibanIBAN_1"),  # some of its groups read as a card
        # #107: a longer value that holds the CIN whole replaces it, but not a phone
        ("carte41111111 11111111", "carte[CARD]"),
        ("carte42342432 97178960", "carte[CARD]"),  # its second half is a phone too
        ("CIN 07311842A, réf 01234567", "CIN NATIONAL_ID_1A, réf NATIONAL_ID_2"),  # not glued: as before
        ("tel22123456 98100004", "telPHONE_1 PHONE_2"),  # 16 digits that pass Luhn
        ("cin07311842 a@x.com", "cinNATIONAL_ID_1 EMAIL_1"),
        # #107: a RIB whose first group is short, after `_`
        ("rib_08 006 0123456789012 31 ok", "rib_RIB_1 ok"),
        # #107: a digit right after an e-mail's TLD is masked with it (#150)
        ("écris à sami.trabelsi@gmail.com2 vite", "écris à EMAIL_1 vite"),
        ("écris à sami.trabelsi@gmail.com\u0662 vite", "écris à EMAIL_1 vite"),
        ("sami@gmail.com89 006 0123456789012 97abc", "PERSON_1@gmail.cIBAN_1abc"),  # more digits: as before
        ("sami.trabelsi@gmail.com.TN59 1000 6035 1835 9847 8831 ok", "EMAIL_1.IBAN_1 ok"),
        ("ahmed.bensalah@yahoo.fr.DE89 3704 0044 0532 0130 00", "EMAIL_1.IBAN_1"),
        ("PERSON_2 4242 4242 4242 4242 045", "PERSON_2 [CARD] 045"),  # 20 digits that pass mod 97
    ],
)
def test_a_value_glued_to_a_word_is_found(text: str, masked: str) -> None:
    """#93: each recognizer ended a value at a word boundary, so a value glued to a word went upstream."""
    assert Nona().anonymize(text).text == masked


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("iban TN59 1000 6035 1835 9847 8831 22 123 456", "iban IBAN_1 PHONE_1"),
        ("iban TN59 1000 6035 1835 9847 8831  22 123 456", "iban IBAN_1  PHONE_1"),
        ("rib 10006035183598478831 22 123 456", "rib RIB_1 PHONE_1"),
        ("carte 4242 4242 4242 4242 22 123 456", "carte [CARD] PHONE_1"),
        ("carte 4242 4242 4242 4242 06 12 34 56 78", "carte [CARD] PHONE_1"),
        ("tel 22 123 456 4242 4242 4242 4242", "tel PHONE_1 [CARD]"),  # before it too
        ("tel 22123456-4242424242424242", "tel PHONE_1-[CARD]"),
        ("4242424242424242-22123456", "[CARD]-PHONE_1"),
        ("cin 07311842 22 123 456", "cin NATIONAL_ID_1 PHONE_1"),
        ("10.0.0.1 22 123 456", "IP_ADDRESS_1 PHONE_1"),
        ("carte4242424242424242 22 123 456", "carte[CARD] PHONE_1"),  # the card is found on the second pass
        ("22 123 456 4242 4242 4242 4242 98 100 004", "PHONE_1 [CARD] PHONE_2"),
        # a phone whose first digits are glued to a name is left: it would win over the name, and send it
        ("M. Zorgati22 123 456 4242 4242 4242 4242", "M. PERSON_1 123 456 [CARD]"),
        ("contact Sami22 123 456 - 98100004", "contact PERSON_1 123 456 - PHONE_1"),
        ("Ahmed22 123 456\nCarte 4242 4242 4242 4242 12/27", "PERSON_1 123 456\nCarte [CARD] 12/27"),
        # nothing more to find
        ("carte 4242 4242 4242 4242 12/27 123", "carte [CARD] 12/27 123"),
        ("iban TN59 1000 6035 1835 9847 8831 1500 dt", "iban IBAN_1 1500 dt"),
        ("carte 4242 4242 4242 4242, commande 22123456", "carte [CARD], commande 22123456"),
    ],
)
def test_a_phone_right_after_or_before_another_number_is_found(text: str, masked: str) -> None:
    """#107: libphonenumber read both numbers as one, which is no phone, and the phone went upstream."""
    assert Nona().anonymize(text).text == masked


@pytest.mark.parametrize(
    ("text", "passes"),
    [
        ("carte 4242 4242 4242 4242 22 123 456", 2),
        ("carte 4242 4242 4242 4242, merci. tel 22 123 456", 1),
        ("rien du tout", 1),
    ],
)
def test_phones_are_searched_again_only_beside_another_number(
    text: str, passes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    detect = PhoneRecognizer.detect

    def counting(self: PhoneRecognizer, doc: NormalizedDoc) -> list[Span]:
        calls.append(doc.text)
        return detect(self, doc)

    monkeypatch.setattr(PhoneRecognizer, "detect", counting)
    Nona().anonymize(text)
    assert len(calls) == passes


@pytest.mark.parametrize("policies", [{}, {EntityType.IBAN: Policy.KEEP}])
@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("visa52 4242 4242 4242 4242", "visa52 [CARD]"),  # `sa52 4242…` passes mod 97
        ("carte31 4242 4242 4242 4242", "carte31 [CARD]"),  # `te31 4242…` too
        ("accountNo4242424242001842", "accountNo[CARD]"),
        ("ibanNo4242424242001842", "ibanNo[CARD]"),
        ("ibanCB96 4242 4242 4242 4242", "ibanCB96 [CARD]"),  # no country is CB
        ("ibanFR21 4242 4242 4242 4242", "ibanFR21 [CARD]"),  # a French IBAN has 27 characters
        ("achat60 4242 4242 4242 4242", "achat60 [CARD]"),  # ... and `AT` is a country, with that length
    ],
)
def test_a_card_stays_redacted_when_the_word_before_it_reads_as_an_iban(
    policies: dict[EntityType, Policy], text: str, masked: str
) -> None:
    """Security review of #210: the IBAN read from the end of the glued word held the whole card and replaced
    it, so the card entered the mapping, and went upstream with `IBAN: keep`."""
    result = Nona(policies={**DEFAULT_POLICIES, **policies}).anonymize(text)
    assert result.text == masked
    assert result.entities == ()


def test_a_word_read_as_an_iban_never_replaces_what_was_found() -> None:
    """`ib14242 42424242` passes mod 97, but no country is IB: with `IBAN: keep`, the phone went in clear."""
    n = Nona(policies={**DEFAULT_POLICIES, EntityType.IBAN: Policy.KEEP})
    assert n.anonymize("rib14242 42424242").text == "rib14242 PHONE_1"


def test_a_rib_read_by_chance_never_replaces_the_phones_it_holds() -> None:
    """Review of #210: 20 digits that pass mod 97, with `RIB: keep`, sent two phones in clear."""
    n = Nona(policies={**DEFAULT_POLICIES, EntityType.RIB: Policy.KEEP})
    assert n.anonymize("no22368877 59135172 7517-").text == "noPHONE_1 PHONE_2 7517-"


def test_a_rib_read_by_chance_over_a_card_never_frees_it() -> None:
    """Review of #220: the RIB (1 in 97) put the card in the mapping, or in clear with `RIB: keep`."""
    text = "carte 6724 5780 5673 4889 6396kg"
    assert Nona().anonymize(text).entities == ()
    kept = Nona(policies={**DEFAULT_POLICIES, EntityType.RIB: Policy.KEEP}).anonymize(text)
    assert kept.text == "carte [CARD]kg"


def test_a_denylist_term_glued_to_a_typed_placeholder_is_found() -> None:
    assert (
        Nona(denylist=["projet zeta"]).anonymize("le projet zetaPERSON_1 ok").text == "le CUSTOM_1PERSON_1 ok"
    )


def test_a_typed_placeholder_restore_never_reads_keeps_its_number() -> None:
    """#93: `a@x.comـPERSON_1` came back as `…PERSON_2`, though restore never rewrites a name glued to a
    letter past a tatweel. Judged on the text as it goes upstream."""
    out = Nona().anonymize_messages(["Sami", "a@x.comـPERSON_1"])
    assert out.messages[1].text == "EMAIL_1ـPERSON_1"
    assert Nona.restore(out.messages[1].text, out.mapping) == "a@x.comـPERSON_1"


def test_a_denylist_term_glued_to_digits_is_another_word() -> None:
    """A term is matched as whole words: `zeta2024` isn't `zeta`, as on main."""
    assert Nona(denylist=["zeta"]).anonymize("projet zeta2024 ok").text == "projet zeta2024 ok"


_GLUE = st.sampled_from(["", "", " ", "-", "_", ".", "/", "ـ", "abc", "PERSON_1", "person_1"])
_VALUE = st.sampled_from(
    [
        "22123456",
        "22 123 456",
        "+216 22 123 456",
        "a@x.com",
        "k_ben@example.tn",
        "10.0.0.1",
        "4242424242424242",
    ]
)


@given(st.lists(st.tuples(_GLUE, _VALUE, _GLUE), min_size=1, max_size=5))
def test_glued_values_never_fail_and_never_leak(parts: list[tuple[str, str, str]]) -> None:
    """Review of #106: overlapping widened spans made `anonymize` raise. Every value planted, however glued,
    is masked: none of it goes upstream in clear. Not a digit glued to a digit: `PERSON_122123456` can't be
    read as `PERSON_1` and `22123456`. Parts are a word apart, so two values don't make one longer number."""
    assume(not any(a[-1:].isdigit() and v[0].isdigit() for a, v, _ in parts))
    text = " et ".join(a + v + b for a, v, b in parts)
    up = Nona().anonymize(text).text
    for _, v, _ in parts:
        assert v not in up, (text, up)


@pytest.mark.parametrize("text", ["commande22123456", "iban TN5910006035183598478831 ok", "Merci PERSON_1."])
def test_no_second_pass_when_nothing_is_blanked(text: str) -> None:
    """Review of #106: an order cue or an IBAN's country code is left in place, so nothing hides a value."""
    assert _blanked(normalize(text)) is None


def test_the_resolver_redacts_by_default_what_the_policies_redact() -> None:
    assert {t for t, p in DEFAULT_POLICIES.items() if p is Policy.REDACT} == REDACTED_BY_DEFAULT


@pytest.mark.parametrize(
    "text",
    [
        "| Ref | 22123456 |",
        "| Commande | 22123456 |",
        "facture|22123456",
        "cmd|n°|22123456",
        "pour la commande tel22123456",
    ],
)
def test_a_pipe_or_blanked_letters_never_carry_an_order_cue(text: str) -> None:
    """Security review of #106: the order cue read past `|`, the second pass's blank, so a phone after
    `| Ref |` in a markdown table went upstream; and past a blanked `tel` after `commande`."""
    assert "22123456" not in Nona().anonymize(text).text


@pytest.mark.parametrize(
    ("earlier", "text"),
    [
        ("Mon tel 22 123 456.", "22 123 456x@a.com"),
        ("Mon tel 22 123 456.", "22 123 456-x@a.com"),
        ("Mon IBAN TN59 1000 6035 1835 9847 8831.", "TN59 1000 6035 1835 9847 8831x@a.com"),
    ],
)
def test_a_longer_span_never_cuts_into_a_propagated_value(earlier: str, text: str) -> None:
    """#94: the e-mail `456x@a.com` beat the phone propagated from the earlier message, and `22 123` went
    upstream. Since #106 the two are masked as one span: no digit of either is sent."""
    up = Nona().anonymize_messages([earlier, text]).messages[1].text
    assert not any(c.isdigit() for c in up.replace("_1", "").replace("_2", "")), up
    assert "@" not in up, up


# --------------------------------------------------------------------------- #150


def _digit_after(text: str, end: int) -> bool:
    """A decimal digit (what restore's `\\d` reads) right after `end`: restore would take it as part of the
    placeholder's number. Past anything else, even a mark, restore's number has ended."""
    return text[end : end + 1].isdecimal()


@pytest.mark.parametrize(
    "text",
    [
        "fe80::\u03011 10.0.0.1 et 10.0.0.11",
        "a::\u03010",
        "ip 10.0.0.1\u03012 ok",
        "ip 10.0.0.1\u0301\u200d2\u0301 ok",
        "IBAN TN59 1000 6035 1835 9847 8831\u03012",
        "ip fe80::\u0301\u0663 ok",  # an Arabic-Indic digit: restore's `\\d` reads it too
    ],
)
def test_no_placeholder_is_followed_by_a_digit(text: str) -> None:
    """#150: a value cut before a mark glued to a digit would leave its placeholder followed by that digit,
    read back as another number (`IP_ADDRESS_1` + `1` = `IP_ADDRESS_11`). The value takes the digits in."""
    nona = Nona()
    result = nona.anonymize(text)
    for e in result.entities:
        for m in re.finditer(re.escape(e.placeholder), result.text):
            assert not _digit_after(result.text, m.end()), result.text
    assert nona.restore(result.text, result.mapping) == text


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (["Sami est là", "Sami\u200f2026"], ["PERSON_1 est là", "PERSON_1\u200f2026"]),
        (["10.0.0.1 ok", "10.0.0.1\u200d2"], ["IP_ADDRESS_1 ok", "IP_ADDRESS_1\u200d2"]),
    ],
)
def test_digits_past_an_invisible_character_stay_out(messages: list[str], expected: list[str]) -> None:
    """Restore's number ends at the first character that isn't a digit, so nothing is widened past one: a
    name keeps its own surface (#150 review)."""
    nona = Nona()
    result = nona.anonymize_messages(messages)
    assert [m.text for m in result.messages] == expected
    assert [nona.restore(m.text, result.mapping) for m in result.messages] == messages


class _ThreeM:
    name = "test:org"
    fingerprint = "3m"
    supported_types = frozenset({EntityType.ORGANIZATION})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        found = re.finditer("3m", doc.text, re.IGNORECASE)
        return [to_span(doc, m.start(), m.end(), EntityType.ORGANIZATION, 0.9, self.name) for m in found]


def test_a_value_kept_as_is_doesnt_stop_the_widening() -> None:
    """#150 review: a span written as it is (an ORGANIZATION) starting with a digit right after a value is
    taken into that value, not left to follow its placeholder."""
    from nona.core.recognizers import default_recognizers

    nona = Nona([*default_recognizers(), _ThreeM()])
    text = "ip fe80::\u03013M ok"
    result = nona.anonymize(text)
    for e in result.entities:
        for m in re.finditer(re.escape(e.placeholder), result.text):
            assert not _digit_after(result.text, m.end()), result.text
    assert nona.restore(result.text, result.mapping) == text


def test_a_span_kept_as_is_isnt_widened() -> None:
    """It gets no placeholder, so no digit can be read as part of one."""
    from nona.core.recognizers import default_recognizers

    nona = Nona([*default_recognizers(), _ThreeM()])
    found = [(s.type, "ip 3M2026 ok"[s.start : s.end]) for s in nona.detect("ip 3M2026 ok")]
    assert (EntityType.ORGANIZATION, "3M") in found


def test_restore_never_writes_another_value_in_place() -> None:
    """#150's worst case: with 11 addresses issued, `IP_ADDRESS_1` glued to `1` restored the 11th one."""
    text = "fe80::\u03011 " + " ".join(f"10.0.0.{i}" for i in range(1, 12))
    nona = Nona()
    result = nona.anonymize(text)
    assert nona.restore(result.text, result.mapping) == text


@pytest.mark.parametrize(
    "messages",
    [
        ["CIN 01234567\u03018", "01234567\u0301 merci"],  # cut before a mark's digit
        ["CIN 1234567½9 merci", "mon numero 1234567½ ok"],  # `½` normalizes to 3 characters
    ],
)
def test_the_form_before_the_widened_digits_still_propagates(messages: list[str]) -> None:
    """#150 security reviews: widened, a CIN's surface holds the digits, so a later bare form, found only by
    propagation (no cue), went upstream in clear. The form the recognizer found propagates too, whatever ends
    it, and restore gives both back as written."""
    nona = Nona()
    result = nona.anonymize_messages(messages)
    assert "1234567" not in result.messages[1].text, result.messages[1].text
    assert [nona.restore(m.text, result.mapping) for m in result.messages] == messages


def test_a_redacted_value_propagates_as_found_too() -> None:
    nona = Nona(policies={**DEFAULT_POLICIES, EntityType.NATIONAL_ID: Policy.REDACT})
    result = nona.anonymize_messages(["CIN 01234567\u03018", "01234567\u0301 merci"])
    assert result.messages[1].text == "[NATIONAL_ID] merci"


def test_names_arent_widened() -> None:
    """#150 is fixed for structured values only: a widened name would become the person's surface (#204).
    This pins main's behaviour for a name ending in a mark glued to digits, a known bug (#205): when #205 is
    fixed, this test changes with it."""
    result = Nona().anonymize_messages(["Mme Ìfẹ́12 a appelé", "Ìfẹ́ rappelle demain"])  # ẹ + U+0301
    assert [m.text for m in result.messages] == ["Mme PERSON_112 a appelé", "PERSON_1 rappelle demain"]


@pytest.mark.xfail(strict=True, reason="#205: a name's placeholder followed by digits isn't restored")
def test_a_name_glued_to_digits_round_trips() -> None:
    nona = Nona()
    text = "Mme Ìfẹ́12 a appelé"
    result = nona.anonymize(text)
    assert nona.restore(result.text, result.mapping) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("le 2026-12-27 22 123 456", "le 2026-12-27 PHONE_1"),
        ("98 100 004 le 2026-12-27", "PHONE_1 le 2026-12-27"),
        ("4242 4242 4242 4242 le 2026-12-27", "[CARD] le 2026-12-27"),
        ("CIN 07311842 délivrée le 27-12-2020", "CIN NATIONAL_ID_1 délivrée le 27-12-2020"),
        # eight digits beside a date can pass the card check by chance, and a card can hold two years
        ("rdv54219435 2012-11-21", "rdvPHONE_1 PHONE_2"),
        ("payé le 2021-01-07 5223-8402-2016-2019", "payé le [CARD]-PHONE_1"),
        ("tel20-12-2026", "telPHONE_1"),  # the glued word is blanked
        ("le tel98100004 le 20-12-2026", "le telPHONE_1 le PHONE_2"),
        ("20-12-2026abc", "PHONE_1abc"),
    ],
)
def test_a_date_beside_a_value_hides_neither(text: str, expected: str) -> None:
    """#105: the date is reported with a low score, not dropped, so the phone next to it is still found."""
    assert Nona().anonymize(text).text == expected


def test_a_number_given_as_a_phone_stays_masked_when_it_comes_back_like_a_date() -> None:
    conv = Nona().anonymize_messages(["Mon tel : 20-12-2026", "ok, 20-12-2026"])
    assert conv.texts == ("Mon tel : PHONE_1", "ok, PHONE_1")


@pytest.mark.parametrize(
    "message",
    [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "save",
                        "arguments": '{"phone": "20-12-2026 (Sami)", "years": "2024-2025"}',
                    },
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Mon numéro de téléphone :"},
                {"type": "text", "text": "20-12-2026"},
            ],
        },
        {"role": "user", "content": "20-12-2026"},
    ],
)
def test_a_value_read_without_its_label_is_not_taken_for_a_date(message: dict[str, JSON]) -> None:
    """Each value of a tool call, and each part of a message, is a text of its own (`core/walker.py`)."""
    texts = Nona().anonymize_messages(request_texts({"model": "m", "messages": [message]})).texts
    assert "PHONE_1" in " ".join(texts)
    assert not any("20-12-2026" in t for t in texts)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("le 20-12-2026 puis 20-12-2026h", "le PHONE_1 puis PHONE_1h"),
        ("20-12-2026, puis le 20-12-2026-4242 4242 4242 4242", "PHONE_1, puis le PHONE_1-[CARD]"),
        ("le 20-12-2026, 192.168.1.10-20-12-2026", "le PHONE_1, IP_ADDRESS_1-PHONE_1"),
        ("le 2026-12-27, PERSON_1-2026-12-27", "le PHONE_1, PERSON_1-PHONE_1"),
    ],
)
def test_a_date_masked_by_one_search_is_masked_in_the_whole_message(text: str, expected: str) -> None:
    """The search beside a value or a glued letter sees other numbers than the first (#105)."""
    assert Nona().anonymize(text).text == expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("Mon tel (20-12-2026).", "c'est le 20-12-2026", ("Mon tel (PHONE_1).", "c'est le PHONE_1")),
        ("Mon tel [2024-2025].", "en 2024-2025", ("Mon tel [PHONE_1].", "en PHONE_1")),
    ],
)
def test_a_number_masked_in_brackets_stays_masked_without_them(
    first: str, second: str, expected: tuple[str, str]
) -> None:
    conv = Nona().anonymize_messages([first, second])
    assert conv.texts == expected
    assert [Nona.restore(t, conv.mapping) for t in conv.texts] == [first, second]
