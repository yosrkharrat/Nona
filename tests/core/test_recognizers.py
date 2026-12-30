from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nona.bench.generate import TEMPLATES, generate
from nona.core import EntityType, Nona, normalize
from nona.core.recognizers import (
    EmailRecognizer,
    IpRecognizer,
    PhoneRecognizer,
    Recognizer,
    default_recognizers,
)
from nona.core.recognizers.phone import CUE_SCORE


def found(recognizer: Recognizer, text: str) -> list[str]:
    """The original substrings a recognizer reports."""
    return [span.text_in(text) for span in recognizer.detect(normalize(text))]


# --------------------------------------------------------------------------- email


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("write to ahmed.bs@example.com today", ["ahmed.bs@example.com"]),
        ("Mail: Sami.Trabelsi@Example.ORG.", ["Sami.Trabelsi@Example.ORG"]),  # case kept, final dot excluded
        ("a+tag@example.net", ["a+tag@example.net"]),
        ("first_last@sub.example.co.uk", ["first_last@sub.example.co.uk"]),
        ("<rim.jlassi@example.com>", ["rim.jlassi@example.com"]),
        ("mailto:hajer@example.com", ["hajer@example.com"]),
        ("x@example.com,y@example.org", ["x@example.com", "y@example.org"]),
        ("سامي@example.com", ["سامي@example.com"]),
        ("ena 3andi mail: med92@example.com", ["med92@example.com"]),
        ("user-name@example-mail.com", ["user-name@example-mail.com"]),
        ("ＡＨＭＥＤ@example.com", ["ＡＨＭＥＤ@example.com"]),  # noqa: RUF001 - full-width on purpose
        # A digit glued after the TLD isn't part of it (#107).
        ("sami@example.com2 vite", ["sami@example.com"]),
        ("sami@example.com\u0662 vite", ["sami@example.com"]),
        ("sami@example.com12.", ["sami@example.com"]),
        # ... but more digits, or a word, may be another value's: as before.
        ("sami@example.com2024", []),
        ("sami@example.com22 123 456", []),
        ("sami@example.com2 22 123 456", []),
        ("sami@example.comFR76 3000 6000 0112 3456 7890 189", []),
        ("sami@example.com2abc", []),
        ("a@x.commed92@y.tn", ["x.commed92@y.tn"]),
        ("sami@ex2ample.co2m.tn", ["sami@ex2ample.co2m.tn"]),  # in the domain, it is
        ("a@x.com50b@y.tn", ["x.com50b@y.tn"]),  # ... or in the next address: as before
        ("a@x.com2-b@y.tn", ["x.com2-b@y.tn"]),
    ],
)
def test_email_found(text: str, expected: list[str]) -> None:
    assert found(EmailRecognizer(), text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "no email here",
        "@handle on twitter",
        "ahmed@",
        "ahmed@localhost",
        "a..b@example",
        "price 3@5 dinars",
        "example.com",
        "user@-example.com",
        "user@example.c",
        "user@@example.com",
        "ahmed.@example.com",
    ],
)
def test_email_not_found(text: str) -> None:
    assert found(EmailRecognizer(), text) == []


# --------------------------------------------------------------------------- phone


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tel 98100004-22123457 ok", ["98100004", "22123457"]),
        ("tel 98 100 004-22 123 457", ["98 100 004", "22 123 457"]),
        ("98.100.004-22.123.457", ["98.100.004", "22.123.457"]),
        ("06 12 34 56 78-06 98 76 54 32", ["06 12 34 56 78", "06 98 76 54 32"]),
        ("+216 98 100 004-22 123 457", ["+216 98 100 004", "22 123 457"]),
        ("98100004-22123457-55123456", ["98100004", "22123457", "55123456"]),
        ("98100004--22123457", ["98100004", "22123457"]),
        ("98100004\u201022123457", ["98100004", "22123457"]),  # hyphen
        ("98100004\u201122123457", ["98100004", "22123457"]),  # non-breaking hyphen
        ("98100004\u221222123457", ["98100004", "22123457"]),  # minus sign
        ("98100004-22123457 34 rue X", ["98100004", "22123457"]),
        ("71 234 567-80 100 000", ["71 234 567"]),  # a toll-free number is a phone, but nobody's
        # a dash inside one phone
        ("22-123-456", ["22-123-456"]),
        # not two phones: one side isn't one
        ("ref 2024-98100004", []),
        ("98100004-2026", []),
        ("5555-5555-2222-3333", []),
        ("12345678-98100004", []),
        ("rapport_20251201-20251231.pdf", []),  # a range of dates, though each reads as a Tunisian mobile
        ("logs 20251201-20251231 23:59", []),
        ("semaine 20251201-20251207 2026", []),
        ("du 20.12.2025-24.12.2025", []),
        ("du 22 12 2025-27 12 2025", []),
        ("20251201-20259931", ["20251201", "20259931"]),
        # an amount, as libphonenumber rules for one number
        ("budget 25000000-28000000€", []),
        ("budget $25000000-28000000", []),
        ("remise 98100004-22123457%", []),
        # glued to a word: left to the second pass (`core/pipeline.py`)
        ("tel98100004-22123457", []),
        ("98100004-22123457abc", []),
    ],
)
def test_two_phones_joined_by_a_dash(text: str, expected: list[str]) -> None:
    """#107: libphonenumber never splits at a bare dash, which also groups the digits of one phone."""
    assert found(PhoneRecognizer(), text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("nomrou 22 123 456", ["22 123 456"]),
        ("tel 22.123.456 ok", ["22.123.456"]),
        ("a3tih 22123456", ["22123456"]),
        ("+216 22 123 456", ["+216 22 123 456"]),
        ("appelle le 00216 22 123 456", ["00216 22 123 456"]),
        ("+21622123456", ["+21622123456"]),
        ("bureau: 71 234 567", ["71 234 567"]),
        ("Rappelle au 06 12 34 56 78 avant 18h", ["06 12 34 56 78"]),
        ("06.12.34.56.78", ["06.12.34.56.78"]),
        ("+33 6 12 34 56 78", ["+33 6 12 34 56 78"]),
        ("+33612345678", ["+33612345678"]),
        ("رقمي ٢٢ ١٢٣ ٤٥٦", ["٢٢ ١٢٣ ٤٥٦"]),  # Eastern Arabic digits, reported in the original script
        ("22 123 456 w 98 765 432", ["22 123 456", "98 765 432"]),
    ],
)
def test_phone_found(text: str, expected: list[str]) -> None:
    assert found(PhoneRecognizer(), text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "le 27/07/2025",
        "carte 4111 1111 1111 1111",
        "iban TN59 1000 6035 1835 9847 8831",
        "cin 00806360",
        "prix 950,020 dt",
        "REF-48213",
        "12 500 dinars",
        "en 2026",
        "06 12 34",
        "version 1.2.3",
        "rdv à 10:30",
        "06 39 98 12 34 56 78 90",
    ],
)
def test_phone_not_found(text: str) -> None:
    assert found(PhoneRecognizer(), text) == []


def test_phone_regions_are_configurable() -> None:
    assert found(PhoneRecognizer(regions=("FR",)), "nomrou 22 123 456") == []
    assert found(PhoneRecognizer(regions=("FR",)), "+216 22 123 456") == ["+216 22 123 456"]
    with pytest.raises(ValueError, match="region"):
        PhoneRecognizer(regions=())


# --------------------------------------------------------------------------- IP


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("server 192.0.2.1 is down", ["192.0.2.1"]),
        ("logins from 203.0.113.57.", ["203.0.113.57"]),
        ("198.51.100.241, 198.51.100.7", ["198.51.100.241", "198.51.100.7"]),
        ("ip=10.0.0.1;", ["10.0.0.1"]),
        ("dns 8.8.8.8", ["8.8.8.8"]),
        ("(192.0.2.44)", ["192.0.2.44"]),
        ("v6 2001:db8::1 ok", ["2001:db8::1"]),
        ("2001:DB8:0:0:8:800:200C:417A", ["2001:DB8:0:0:8:800:200C:417A"]),
        ("link-local fe80::1", ["fe80::1"]),
        ("loopback ::1", ["::1"]),
        ("[2001:db8:85a3::8a2e:370:7334]", ["2001:db8:85a3::8a2e:370:7334"]),
    ],
)
def test_ip_found(text: str, expected: list[str]) -> None:
    assert found(IpRecognizer(), text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "256.1.1.1",
        "version 1.2.3",
        "1.2.3.4.5",
        "192.168.1",
        "rdv à 10:30:00",
        "::",
        "0.0.0.0",  # noqa: S104 - test data, not a bind address
        "1.2.3.4a",
        "01.02.03.04",
        "abc::def::1",
        "le 2026-11-21",
    ],
)
def test_ip_not_found(text: str) -> None:
    assert found(IpRecognizer(), text) == []


# --------------------------------------------------------------------------- all recognizers


def test_default_recognizers_cover_their_types() -> None:
    recognizers = default_recognizers()
    assert [r.name for r in recognizers] == [
        "regex:email",
        "phonenumbers",
        "regex:ip",
        "checksum:iban",
        "checksum:rib",
        "checksum:card",
        "context:cin",
        "gazetteer",
    ]
    covered = frozenset().union(*(r.supported_types for r in recognizers))
    assert covered == TYPES  # not SECRET: `Nona` finds secrets before any recognizer runs (#230)


def test_spans_carry_type_score_and_detector() -> None:
    text = "Sami: 22 123 456, sami@example.com, 192.0.2.9"
    spans = [s for r in default_recognizers() for s in r.detect(normalize(text))]
    assert {(s.type, s.detector, s.score) for s in spans} == {
        (EntityType.PHONE, "phonenumbers", 1.0),
        (EntityType.EMAIL, "regex:email", 1.0),
        (EntityType.IP_ADDRESS, "regex:ip", 1.0),
        (EntityType.PERSON, "gazetteer", 0.85),  # `Sami`
        (EntityType.PERSON, "gazetteer", 0.6),  # `sami` inside the email; the resolver keeps the email
    }


TYPES = {
    EntityType.EMAIL,
    EntityType.PHONE,
    EntityType.IP_ADDRESS,
    EntityType.IBAN,
    EntityType.RIB,
    EntityType.CARD,
    EntityType.NATIONAL_ID,
    EntityType.PERSON,
    EntityType.LOCATION,
}


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**32 - 1))
def test_every_generated_structured_value_is_found_exactly(seed: int) -> None:
    """On generated data, each gold mention of these types is reported with exactly its gold offsets."""
    recognizers = default_recognizers()
    for conv in generate(len(TEMPLATES), seed=seed, prefix="g"):
        for turn in conv.turns:
            spans = {(s.start, s.end, s.type) for r in recognizers for s in r.detect(normalize(turn.text))}
            for m in turn.mentions:
                etype = conv.entity(m.entity).type
                if etype in TYPES:
                    assert (m.start, m.end, etype) in spans, f"{etype} {m.text!r} missed in {turn.text!r}"


# --------------------------------------------------------------------------- Tunisian conventions (#33)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("+216 (0)71 234 567", ["+216 (0)71 234 567"]),  # the French "(0)" habit
        ("00216 (0) 22 123 456", ["00216 (0) 22 123 456"]),
        ("+33 (0)6 12 34 56 78", ["+33 (0)6 12 34 56 78"]),
        ("Tél : 71 234 567\nFax : 71 234 568", ["71 234 567", "71 234 568"]),  # a fax is a fixed line
        ("فاكس 71 234 567", ["71 234 567"]),
        ("(+216) 71 234 567", ["(+216) 71 234 567"]),
        ("216 71 234 567", ["216 71 234 567"]),
        ("00 216 71 234 567", ["00 216 71 234 567"]),
        ("71 23 45 67", ["71 23 45 67"]),  # in pairs
        ("71-234-567", ["71-234-567"]),
        ("nomrou 36 123 456", ["36 123 456"]),  # a 3x mobile range
        ("el fixe 30 123 456", ["30 123 456"]),  # a 3x fixed range
        ("bureau 79 123 456", ["79 123 456"]),
    ],
)
def test_tunisian_formats_found(text: str, expected: list[str]) -> None:
    assert found(PhoneRecognizer(), text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "appelez le numéro vert 80 100 200",  # toll-free
        "jeu concours 88 123 456",  # premium rate
        "service client 81 101 234",  # shared cost
        "service client 82 101 234",
        "+216 (0)49 123 456",  # 49 is not an assigned range
        "mobile 49 123 456",
    ],
)
def test_service_and_unassigned_numbers_not_found(text: str) -> None:
    assert found(PhoneRecognizer(), text) == []


def test_service_numbers_can_be_included() -> None:
    recognizer = PhoneRecognizer(include_service_numbers=True)
    assert found(recognizer, "numéro vert 80 100 200, jeu 88 123 456") == ["80 100 200", "88 123 456"]


# --------------------------------------------------------------------------- phone: order-cue context rule


def scores(text: str) -> list[tuple[str, float]]:
    return [(s.text_in(text), s.score) for s in PhoneRecognizer().detect(normalize(text))]


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("Ma commande n° 24176705 n'est toujours pas arrivée", "24176705"),
        ("Commande N° 24176705", "24176705"),  # matched on the normalized (folded) view
        ("Order 24176705 never arrived", "24176705"),
        ("order #24176705", "24176705"),
        ("Réf: 71234567", "71234567"),
        ("Réf. 24176705", "24176705"),  # a bare dot after the abbreviation
        ("reference number: 24176705", "24176705"),
        ("facture numéro 24176705", "24176705"),
        ("الطلبية رقم 24176705", "24176705"),
    ],
)
def test_order_cue_lowers_the_score(text: str, number: str) -> None:
    assert scores(text) == [(number, CUE_SCORE)]
    assert Nona().anonymize(text).text == text  # below the default threshold


@pytest.mark.parametrize(
    "text",
    [
        "Envoie la facture au 22 123 456",  # the cue isn't adjacent: a real phone, and a miss would leak
        "commande, appelle-moi au 22 123 456",
        "le n° 22 123 456",  # a connector alone is not a cue
        "réf +216 22 123 456",  # international format is never an order number
        "order 0021622123456",
        "Tél : 22 123 456",
        "Réf: 71 234 567",  # grouped digits are how people write phones, not order numbers
        "facture: 22 123 456 c'est mon numéro",
        "Pour le suivi : 22123456",  # `suivi`, `colis`, `dossier`, `ticket` introduce contacts too
        "le livreur du colis: 22123456",
        "commande\n22123456",  # a cue doesn't reach across a line break
        "Merci pour la commande. 22123456 est mon whatsapp",  # a full stop is not a connector
    ],
)
def test_phone_without_adjacent_order_cue_keeps_full_score(text: str) -> None:
    assert [score for _, score in scores(text)] == [1.0]


def test_order_cue_applies_to_its_own_number_only() -> None:
    assert scores("Facture 71234567, Tél 22 123 456") == [("71234567", CUE_SCORE), ("22 123 456", 1.0)]


def test_phone_regions_are_checked_and_reach_the_default_recognizers() -> None:
    with pytest.raises(ValueError, match="region"):
        PhoneRecognizer(["tn"])
    with pytest.raises(ValueError, match="region"):
        PhoneRecognizer(["TN", "XX"])
    with pytest.raises(ValueError, match="region"):
        PhoneRecognizer([["TN"]])  # type: ignore[list-item]
    from_generator = PhoneRecognizer(r.upper() for r in ["tn", "fr"])  # type: ignore[arg-type]
    assert len(from_generator.detect(normalize("le 22 123 456"))) == 1
    uk = "ring 020 7946 0958"
    (phone,) = (
        r for r in default_recognizers(phone_regions=("GB",)) if EntityType.PHONE in r.supported_types
    )
    assert [uk[s.start : s.end] for s in phone.detect(normalize(uk))] == ["020 7946 0958"]
    (default,) = (r for r in default_recognizers() if EntityType.PHONE in r.supported_types)
    assert default.detect(normalize(uk)) == []


# --------------------------------------------------------------------------- phone: dates and years (#105)


@pytest.mark.parametrize(
    "text",
    [
        "le 2026-12-27",
        "le 27-12-2026",
        "le 27.12.2026",
        "le 27\u201112\u20112026",  # non-breaking hyphens
        "Réunion le 27-12-2026 à 10h",
        "ne pas oublier le 27-12-2026",
        "rdv 2026-12-27",
        "Date : 2026-12-27",
        "Livré mardi 27.10.2026",
        "Meeting on 2026-12-27",
        "since 2026-12-27",
        "يوم ٢٠٢٦-١٢-٢٧",
        "بتاريخ 27-12-2026",
        "3andi rdv nhar 27-12-2026",
        "sna 2024-2025",
        "année 2024-2025",
        "année scolaire 2024/2025",
        "en 2024\u20132025",  # en dash
        "budget 2024 - 2025",
        "saison (2024-2025)",  # libphonenumber's match starts at the bracket
        "du 2026-12-27 au 2027-01-03",
        "le 26.12.2026 et le 27.12.2026",
        "le 2026-12-27T14:30",  # never was a phone
    ],
)
def test_a_date_or_a_range_of_years_is_left_as_written(text: str) -> None:
    assert Nona().anonymize(text).text == text
    assert {score for _, score in scores(text)} <= {CUE_SCORE}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # no date word right before
        ("20-12-2026", ["20-12-2026"]),
        ("Sami Trabelsi, 20-12-2026", ["20-12-2026"]),
        ("20-12-2026 / 21-12-2026", ["20-12-2026", "21-12-2026"]),
        ("كلمني في 20-12-2026", ["20-12-2026"]),
        # one that isn't after a date word keeps them all masked
        ("le 27-12-2026 20-12-2026", ["27-12-2026", "20-12-2026"]),
        ("Lundi 27-12-2026, 20.12.2026 (Sami)", ["27-12-2026", "20.12.2026"]),
        ("Le perso : 20-12-2026. Oui, le 20-12-2026", ["20-12-2026", "20-12-2026"]),
        ("le bureau 20-12-2026", ["20-12-2026"]),
        ("le\n20-12-2026", ["20-12-2026"]),
        ("telNumber: 20-12-2026", ["20-12-2026"]),
        ("cléTel: 20-12-2026", ["20-12-2026"]),
        ("noumrouha 20-12-2026", ["20-12-2026"]),
        ("نمرتي 20-12-2026", ["20-12-2026"]),
        ("voir \U0001f4de 20-12-2026", ["20-12-2026"]),
        ("perso 20-12-2026", ["20-12-2026"]),
        ("appelle-moi au 20.12.2026", ["20.12.2026"]),
        ("je suis sur le 20-12-2026", ["20-12-2026"]),
        ("reach me on 20-12-2026", ["20-12-2026"]),
        # a phone, a call or a birth anywhere in the message
        ("Mon numéro est le 20.12.2026", ["20.12.2026"]),
        ("Mon WhatsApp c'est le 20.12.2026", ["20.12.2026"]),
        ("Appelle le 20-12-2026", ["20-12-2026"]),
        ("رقمه يوم ٢٠-١٢-٢٠٢٦", ["٢٠-١٢-٢٠٢٦"]),
        ("Tél 22 123 456, rdv le 27-12-2026", ["22 123 456", "27-12-2026"]),
        ("née le 12-03-2015 à Sfax", []),  # no valid number: `12…`
        ("né le 27-05-2015", ["27-05-2015"]),
        ("né le 27-05-1987", ["27-05-1987"]),
        ("nee le 27-05-2015", ["27-05-2015"]),
        ("noumrou nhar 27-12-2026", ["27-12-2026"]),
        # as phones are written
        ("le 20261227", ["20261227"]),
        ("le 27 12 2026", ["27 12 2026"]),
        ("en 2024 2025", ["2024 2025"]),
        ("en 2024.2025", ["2024.2025"]),
        ("le 20-26-12-27", ["20-26-12-27"]),
        ("le 20-122-026", ["20-122-026"]),
        # no date, no range
        ("le 20-12.2026", ["20-12.2026"]),
        ("le 27-13-2026", ["27-13-2026"]),
        ("le 30-02-2026", ["30-02-2026"]),
        ("le 27-05-1987", ["27-05-1987"]),
        ("le 20-12-2099", ["20-12-2099"]),
        ("en 2024-2134", ["2024-2134"]),
        ("en 2025-2019", ["2025-2019"]),
        ("en 2020-2020", ["2020-2020"]),
    ],
)
def test_what_reads_as_a_date_but_may_be_a_phone(text: str, expected: list[str]) -> None:
    assert [number for number, score in scores(text) if score == 1.0] == expected
