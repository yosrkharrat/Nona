from __future__ import annotations

import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nona.bench.generate import TEMPLATES, generate
from nona.core import EntityType, normalize
from nona.core.recognizers import CinRecognizer


def found(text: str) -> list[str]:
    return [span.text_in(text) for span in CinRecognizer().detect(normalize(text))]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mon numéro de CIN est le 08123456.", ["08123456"]),
        ("CIN: 08123456", ["08123456"]),
        ("C.I.N 08123456", ["08123456"]),
        ("ma carte d'identité porte le numéro 12345678", ["12345678"]),
        ("08123456 c'est ma cin", ["08123456"]),  # context after the number
        ("El CIN mte3i 00806360, 7achti bih", ["00806360"]),
        ("رقم بطاقة التعريف 08123456", ["08123456"]),
        ("بطاقة ١٢٣٤٥٦٧٨", ["١٢٣٤٥٦٧٨"]),  # Eastern Arabic digits, reported as written
        ("ب.ت.و عدد 08123456", ["08123456"]),
        ("national ID 08123456", ["08123456"]),
        # A two-word cue's words may be split by any whitespace, line breaks too: a missed cue leaks (#104).
        ("identity  card 07311842", ["07311842"]),
        ("national\nid 07311842", ["07311842"]),
        ("id\tcard 07311842", ["07311842"]),
        ("Identity \r\n Card: 07311842", ["07311842"]),
        ("national\u2028id 07311842", ["07311842"]),
        ("07311842 is my identity\n\ncard number", ["07311842"]),  # cue after the number
        ("national \n id a b c 07311842", ["07311842"]),  # whitespace isn't a word: still 5 tokens
        # ... or by what the eye doesn't see or a hyphen; a dotted cue may have spaces around its dots.
        ("national\u200bid 07311842", ["07311842"]),  # zero-width space
        ("national \u200bid 07311842", ["07311842"]),
        ("identity\u00adcard 07311842", ["07311842"]),  # soft hyphen
        ("id\u2060 card 07311842", ["07311842"]),  # word joiner
        ("ID-card 07311842", ["07311842"]),
        ("ID\u2011card 07311842", ["07311842"]),  # non-breaking hyphen
        ("national - id 07311842", ["07311842"]),
        ("C. I. N. 07311842", ["07311842"]),
        ("c.\ni.\nn 07311842", ["07311842"]),
        ("ب. ت. و 07311842", ["07311842"]),
        ("C .I .N 07311842", ["07311842"]),  # spaces before the dots too
        ("ب .ت .و 07311842", ["07311842"]),
        # A longer cue doesn't hide a shorter one inside it: `id card` still counts from `id` (#104).
        ("National-ID card number of holder 07311842", ["07311842"]),
        ("National\nID card number of holder 07311842", ["07311842"]),
        ("national\u2013id card no. of holder: 07311842", ["07311842"]),
        ("National ID card number of holder 07311842", ["07311842"]),
        ("cin one two three four 08123456", ["08123456"]),  # context exactly 5 tokens away
        ("CIN 08123456 et 01234567", ["08123456", "01234567"]),
        # A number glued to its cue, or joined to it by one `_`, `.` or `/`, or one to three `-` (#107, #208).
        ("cin12345678", ["12345678"]),
        ("ma cin12345678 merci", ["12345678"]),
        ("cin_12345678", ["12345678"]),
        ("CIN-07311842", ["07311842"]),
        ("CIN/07311842", ["07311842"]),
        ("CIN.07311842", ["07311842"]),
        ("c.i.n.07311842", ["07311842"]),
        ("CIN -07311842", ["07311842"]),
        ("CIN--07311842", ["07311842"]),
        ("CIN---07311842", ["07311842"]),
        ("ID card-07311842", ["07311842"]),
        ("national-id card07311842", ["07311842"]),
        ("بطاقة12345678", ["12345678"]),  # noqa: RUF001
        ("cin12345678abc", ["12345678"]),  # letters after it, as in `cin 12345678abc` (#93)
        ("cin12345678_x", ["12345678"]),
        ("CIN-07311842 et 01234567", ["07311842", "01234567"]),
        # ... and it counts as a cue and a number like any other: same results as with a space.
        ("cin07311842 ou 01234567", ["07311842", "01234567"]),
        ("01234567 ou cin07311842", ["01234567", "07311842"]),
        ("CIN-07311842 facture 52930417", ["07311842"]),
        ("cin07311842, commande 52930417", ["07311842"]),
        # Joined to another whole number by a dash: what a space gives (#208).
        ("CIN 07311842-22123456", ["07311842", "22123456"]),
        ("CIN : 07311842-01234567", ["07311842", "01234567"]),
        ("22123456-07311842 c'est ma CIN", ["22123456", "07311842"]),
        ("CIN 07311842 -01234567", ["07311842", "01234567"]),
        ("CIN 07311842--01234567", ["07311842", "01234567"]),
        ("CIN 07311842-01234567-98100004", ["07311842", "01234567", "98100004"]),
        ("CIN-07311842-01234567", ["07311842", "01234567"]),
        ("cin07311842-01234567", ["07311842", "01234567"]),
        ("بطاقة ٠٧٣١١٨٤٢-٢٢١٢٣٤٥٦", ["٠٧٣١١٨٤٢", "٢٢١٢٣٤٥٦"]),
        ("CIN 07311842-0612345678", ["07311842"]),  # the other number may be longer, or grouped
        ("CIN 07311842-22 123 456", ["07311842"]),
        ("22.123.456-07311842 CIN", ["07311842"]),
        ("CIN 07311842-12.03.2020", ["07311842"]),
        ("CIN 07311842-20200312", ["07311842", "20200312"]),  # only one of them reads as a date
        ("CIN 07311842-22123456, commande 52930417", ["07311842", "22123456"]),
        ("CIN 07311842-22123456,50", ["07311842"]),
        ("CIN 07311842-00216 98100004", ["07311842", "98100004"]),
        # A label covers the number right after it only, as with a space: over-masks, never leaks.
        ("CIN 07311842, commande 52930417-52930418", ["07311842", "52930418"]),
        # A dash with no letter or digit before it is a bullet, not a joiner (#208).
        ("Mes CIN :\n-07311842\n-01234567", ["07311842", "01234567"]),
        ("Mes CIN :\r\n\t-07311842\r\n\t-01234567", ["07311842", "01234567"]),
        ("-07311842\n-01234567\nce sont nos CIN", ["07311842", "01234567"]),
        ("CIN\n--07311842", ["07311842"]),
        ("CIN : -07311842", ["07311842"]),
        ("CIN:-07311842", ["07311842"]),
        ("CIN (-07311842)", ["07311842"]),
        ("CIN 07311842  -01234567", ["07311842", "01234567"]),
        ("بطاقة :\n-٠٧٣١١٨٤٢", ["٠٧٣١١٨٤٢"]),
        ("CIN :\n-07311842\n-commande 52930417", ["07311842"]),
        ("CIN :\n-07311842-01234567", ["07311842", "01234567"]),
        # A cue then two numbers: the second is left out when its own label sits right before it (#100).
        ("رقم بطاقة التعريف 07311842 و رقم الفاتورة 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842 والفاتورة 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842 للفاتورة 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842 ورقم الطلب 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842، رقم الوصل 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842، رقم طلب 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842 برقم الطلب 52930417", ["07311842"]),
        ("رقم بطاقة التعريف 07311842 وفاتورة 52930417", ["07311842"]),
        ("CIN 07311842, numéro de  suivi 52930417", ["07311842"]),  # two spaces
        ("رقم بطاقة التعريف 07311842، رقم\tالطلب 52930417", ["07311842"]),  # noqa: RUF001
        ("CIN 07311842, numéro de suivi 52930417", ["07311842"]),
        ("CIN 07311842, facture 52930417", ["07311842"]),
        ("CIN 07311842 puis la facture 52930417", ["07311842"]),
        ("CIN 07311842, commande n° 52930417", ["07311842"]),
        ("retrait du colis : CIN 07311842, commande 52930417", ["07311842"]),
        ("commande 52930417 et 07311842 c'est ma CIN", ["07311842"]),  # out of the window, as before
        # Nothing else is dropped: a label away from the number, or one before the cue, changes nothing.
        ("ma CIN pour la commande : 08123456", ["08123456"]),
        ("Mon tel 22123456 et la CIN pour la commande 07311842", ["22123456", "07311842"]),
        ("tel 22123456, CIN du colis : 07311842", ["22123456", "07311842"]),
        ("Pour le colis, 07311842 c'est ma CIN et 22123456 mon numéro", ["07311842", "22123456"]),
        ("CIN 08123456, commande passée avec CIN 01234567", ["08123456", "01234567"]),
        ("CIN 08123456 / 08123457", ["08123456", "08123457"]),
        ("CIN 08123456, 08123457 et 08123458", ["08123456", "08123457", "08123458"]),
        ("CIN 08123456 ; 01234567", ["08123456", "01234567"]),
        ("CIN 08123456 ou bien 01234567", ["08123456", "01234567"]),
        ("CIN 08123456 (ancienne 01234567)", ["08123456", "01234567"]),
        ("cin 08123456 خاطر 01234567", ["08123456", "01234567"]),
        ("بطاقة ٠٨١٢٣٤٥٦ و ٠٨١٢٣٤٥٧", ["٠٨١٢٣٤٥٦", "٠٨١٢٣٤٥٧"]),
        ("رقم بطاقة التعريف ٠٨١٢٣٤٥٦ وصل ٠١٢٣٤٥٦٧", ["٠٨١٢٣٤٥٦", "٠١٢٣٤٥٦٧"]),  # وصل: also "arrived"
        ("بطاقة 08123456 طلب 01234567", ["08123456", "01234567"]),  # bare طلب: also "request"
        ("رقم بطاقة التعريف 08123456، في الطلب القديم 01234567", ["08123456", "01234567"]),  # "the request"
        ("CIN 08123456, suivi 01234567", ["08123456", "01234567"]),
        ("بطاقة 08123456 رقم اطلب 01234567", ["08123456", "01234567"]),  # "number, ask for"
        # A two-word label wrapped onto the next line is missed: it over-masks, never leaks.
        ("بطاقة التعريف 08123456 وعدد\n\nطلب 01234567", ["08123456", "01234567"]),
        ("رقم بطاقة التعريف 07311842، رقم\nالطلب 52930417", ["07311842", "52930417"]),  # noqa: RUF001
        ("رقم بطاقة التعريف 07311842، رقم\rالطلب 52930417", ["07311842", "52930417"]),  # noqa: RUF001
        ("CIN 07311842, numéro de\nsuivi 52930417", ["07311842", "52930417"]),
        ("CIN 07311842, numéro de\u2028suivi 52930417", ["07311842", "52930417"]),
    ],
)
def test_cin_found(text: str, expected: list[str]) -> None:
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "commande 98353374",
        "Ma commande n° 98353374 n'est toujours pas arrivée",
        "cin one two three four five 08123456",  # 6 tokens away
        "national id a b c d 08123456",  # a two-word cue must fit in the window whole
        "08123456 a b c d national id",
        "national\n\nid a b c d 08123456",  # the same, with the cue split over lines
        "Votre NATIONAL_ID_1 est noté. Commande 45678912",  # a typed placeholder is not a cue
        "national_id_2 45678912",
        "CIN 0812345",  # 7 digits
        "CIN 081234567",  # 9 digits
        "carte 4242 4242 4242 4242",
        "CIN 12/03/2025",
        "CIN 22.123.456",  # grouped like a phone, not a CIN
        "cin1234567",  # glued, 7 digits
        "cin123456789",  # glued, 9 digits
        "cin12345678ab9",  # letters and digits mixed: a key, not a number
        "cin12345678,50",  # a decimal number
        "cin-12345678-9012",  # one group of a longer number
        "carte 12345678-9012-3456",
        "carte 2024-12345678",  # a reference
        "carte 2024--12345678",
        "carte ref A-12345678",
        "carte ref_-12345678",
        "carte :\n-12345678-9012",  # a list of longer numbers
        "carte :\n-20251201-20251231",
        "carte, solde -12345678,50",
        "carte 12345678-24 ou 24",
        "carte 12345678-1234-1234-1234-123456789012",  # a UUID
        "carte du 20251201-20251231",  # two dates
        "carte du 01122025-31122025",
        "carte du 20251201-20251231-20260115",  # three
        "medecin12345678",  # `cin` is only the end of the word
        "cinq12345678",
        "NATIONAL_ID_12345678",  # a placeholder's name is not a cue
        "prix 12345678,50 dinars, carte",  # a decimal number
        "no id here 08123456",
    ],
)
def test_cin_not_found(text: str) -> None:
    assert found(text) == []


def test_long_input_stays_fast() -> None:
    """Cues, labels and numbers on every line: 10x the input takes about 10x the time, not 100x or 1000x."""
    line = "paiement carte, commande 52930417, ref 71820394, CIN 07311842\n"

    def best_of_3(lines: int) -> float:
        doc = normalize(line * lines)
        times = []
        for _ in range(3):
            started = time.perf_counter()
            CinRecognizer().detect(doc)
            times.append(time.perf_counter() - started)
        return min(times)

    assert "07311842" in found(line * 10)
    small, large = best_of_3(1000), best_of_3(10000)
    assert large < 40 * small  # linear is 10x; quadratic would be 100x
    assert large < 10.0  # a generous ceiling (about 0.1 s locally) for a slowdown that is linear


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**32 - 1))
def test_generated_order_numbers_are_never_reported(seed: int) -> None:
    """Distractors (8-digit order numbers, prices, dates) must not be reported as CINs."""
    for conv in generate(len(TEMPLATES), seed=seed, prefix="g"):
        for turn in conv.turns:
            reported = {(s.start, s.end) for s in CinRecognizer().detect(normalize(turn.text))}
            gold = {
                (m.start, m.end)
                for m in turn.mentions
                if conv.entity(m.entity).type is EntityType.NATIONAL_ID
            }
            assert reported == gold, turn.text
