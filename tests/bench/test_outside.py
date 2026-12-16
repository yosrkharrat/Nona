"""`python -m nona.bench.outside`: a writer's plain-text file to the dataset's canonical form (#226)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from nona.bench.dataset import load_jsonl
from nona.bench.generate import TEST_CARDS
from nona.bench.outside import CARDS, IBANS, RIBS, OutsideError, main, parse
from nona.bench.runner import REPO_ROOT
from nona.core.checksums import compact, iban_valid, luhn_valid, tn_rib_valid
from nona.core.types import EntityType

ONE = """\
# anything before `lang:` on a line starting with # is a note to yourself
lang: aeb-Latn, fr
me: 3andi rendez-vous m3a [Sami Trabelsi](PERSON) ghodwa, a3tih [22 123 456](PHONE)
bot: Behi. Rendez-vous m3a [Sami Trabelsi](PERSON) ghodwa.
"""


def test_one_conversation() -> None:
    (conv,) = parse(ONE, writer="w1")
    assert conv.id == "outside-w1-0001"
    assert conv.languages == ("aeb-Latn", "fr")
    assert conv.source == "handwritten"
    assert [t.role for t in conv.turns] == ["user", "assistant"]
    user, bot = conv.turns
    assert user.text == "3andi rendez-vous m3a Sami Trabelsi ghodwa, a3tih 22 123 456"
    assert [(m.text, user.text[m.start : m.end]) for m in user.mentions] == [
        ("Sami Trabelsi", "Sami Trabelsi"),
        ("22 123 456", "22 123 456"),
    ]
    assert [(e.id, e.type, e.value) for e in conv.entities] == [
        ("e1", EntityType.PERSON, "Sami Trabelsi"),
        ("e2", EntityType.PHONE, "22 123 456"),
    ]
    assert [m.entity for m in bot.mentions] == ["e1"]  # the same text and type: the same entity


def test_blocks_are_split_by_three_dashes_and_numbered() -> None:
    text = "lang: fr\nme: Bonjour [Ines](PERSON)\n---\n\nlang: en\nme: Hi [Tom Reed](PERSON)\n---\n"
    first, second = parse(text, writer="ab2")
    assert (first.id, second.id) == ("outside-ab2-0001", "outside-ab2-0002")
    assert second.languages == ("en",)


def test_more_than_three_dashes_split_too() -> None:
    assert len(parse("lang: fr\nme: a\n-----\nlang: en\nme: b\n  ---  \n", writer="w1")) == 2


def test_a_number_links_two_spellings_of_one_entity() -> None:
    text = "lang: fr\nme: [Sami Trabelsi](PERSON 1) arrive. Dis à [Sami](PERSON 1) et à [Sami](PERSON 2)."
    (conv,) = parse(text, writer="w1")
    assert [(e.id, e.value) for e in conv.entities] == [("e1", "Sami Trabelsi"), ("e2", "Sami")]
    assert [m.entity for m in conv.turns[0].mentions] == ["e1", "e1", "e2"]


def test_the_entity_value_is_its_longest_mention() -> None:
    text = "lang: fr\nme: [Sami](PERSON 1) puis [Sami Trabelsi](PERSON 1)"
    (conv,) = parse(text, writer="w1")
    assert conv.entities[0].value == "Sami Trabelsi"


def test_same_text_in_another_case_is_the_same_entity_but_another_type_is_not() -> None:
    text = "lang: fr\nme: [Sfax](LOCATION) et [sfax](LOCATION), M. [Sfax](PERSON)"
    (conv,) = parse(text, writer="w1")
    assert [(e.type, e.value) for e in conv.entities] == [
        (EntityType.LOCATION, "Sfax"),
        (EntityType.PERSON, "Sfax"),
    ]


def test_not_marks_a_distractor() -> None:
    text = "lang: fr\nme: commande [24176705](NOT) pour [Ines](PERSON)"
    (conv,) = parse(text, writer="w1")
    (turn,) = conv.turns
    assert turn.text == "commande 24176705 pour Ines"
    assert [(d.text, turn.text[d.start : d.end]) for d in turn.distractors] == [("24176705", "24176705")]
    assert [e.value for e in conv.entities] == ["Ines"]


def test_a_message_goes_on_over_several_lines() -> None:
    text = "lang: fr\nme: Bonjour,\n\nCordialement,\n[Ines Ben Amor](PERSON)\n\nbot: ok\n\n---\n"
    (conv,) = parse(text, writer="w1")
    assert conv.turns[0].text == "Bonjour,\n\nCordialement,\nInes Ben Amor"
    assert conv.turns[0].mentions[0].start == len("Bonjour,\n\nCordialement,\n")
    assert conv.turns[1].text == "ok"


def test_role_labels_in_any_case_with_spaces_around() -> None:
    nbsp = chr(0xA0)
    (conv,) = parse(f"lang: en\nME: hi\n  bot{nbsp}: hello\nme : again\nBot:yes", writer="w1")
    assert [(t.role, t.text) for t in conv.turns] == [
        ("user", "hi"),
        ("assistant", "hello"),
        ("user", "again"),
        ("assistant", "yes"),
    ]


def test_a_backslash_keeps_a_line_as_text() -> None:
    bs = chr(92)
    pasted = f"{bs}me: are you there?\n{bs}bot: yes\n{bs}---\n{bs}lang: fr\n{bs}user: admin"
    text = f"lang: en\nme: here is the chat\n{pasted}"
    (conv,) = parse(text, writer="w1")
    assert [t.text for t in conv.turns] == [
        "here is the chat\nme: are you there?\nbot: yes\n---\nlang: fr\nuser: admin"
    ]


def test_a_message_loses_the_blank_lines_around_it() -> None:
    (conv,) = parse("lang: fr\nme:\n\n  Bonjour [Ines](PERSON)\n\n", writer="w1")
    (turn,) = conv.turns
    assert turn.text == "Bonjour Ines"
    assert turn.text[turn.mentions[0].start : turn.mentions[0].end] == "Ines"


def test_a_file_with_a_byte_order_mark(tmp_path: Path) -> None:
    assert len(parse(chr(0xFEFF) + "# note\nlang: fr\nme: x", writer="w1")) == 1
    source = tmp_path / "w1.txt"
    source.write_bytes(b"\xef\xbb\xbflang: fr\nme: x")
    assert main(["check", str(source), "--writer", "w1"]) == 0


def test_numbers_are_numbers() -> None:
    one = chr(0x661)  # Arabic-Indic digit one
    text = f"lang: ar\nme: [Sami](PERSON 1) [Sami T](PERSON {one}) [S](PERSON 01) [#1](PERSON)"
    (conv,) = parse(text, writer="w1")
    assert [(e.id, e.value) for e in conv.entities] == [("e1", "Sami T"), ("e2", "#1")]


@pytest.mark.parametrize(
    "text",
    [
        "[Sami](PERSON1)",
        "[Ines] (PERSON)",
        "[Tom](PERSON 1 )",
        "[a](IP ADDRESS)",
        "[b](PERSON-1)",
        "[[Sami]](PERSON)",
        "[Ines\nBen Amor](PERSON)",
        "voir [1] et [Sami](PERSON)",
        "[Sami](PERSON) ]",
        "[سامي]" + chr(0x200F) + "(PERSON)",
    ],
)
def test_a_bracket_that_is_no_mark_is_refused(text: str) -> None:
    with pytest.raises(OutsideError, match="a square bracket that is no mark"):
        parse(f"lang: fr\nme: {text}", writer="w1")


@pytest.mark.parametrize(
    "text",
    [
        "[Sami Trabelsi](PERSON 1) puis [Sami](PERSON 1) puis [Sami Trabelsi](PERSON)",
        "[sami](PERSON) puis [Sami](PERSON 2)",
    ],
)
def test_text_marked_with_and_without_a_number_is_refused(text: str) -> None:
    with pytest.raises(OutsideError, match="block 1, line 2: this text is marked with a number elsewhere"):
        parse(f"lang: fr\nme: {text}", writer="w1")


def test_the_same_text_under_two_numbers_or_two_types_is_fine() -> None:
    (conv,) = parse("lang: fr\nme: [Sami](PERSON 1), [Sami](PERSON 2), [Sami](LOCATION)", writer="w1")
    assert len(conv.entities) == 3


@pytest.mark.parametrize(
    "text",
    [
        "write to sami@gmail.com",
        "[a@gmail.com](NOT)",
        "[b@gmail.com](PERSON)",
        "contact: sami.t@societe.tn.",
        "(ines@example.com.evil.io)",
    ],
)
def test_an_address_anywhere_must_be_on_an_example_domain(text: str) -> None:
    with pytest.raises(OutsideError, match="block 1, line 2: an e-mail must end in @example"):
        parse(f"lang: fr\nme: {text}", writer="w1")


@pytest.mark.parametrize(
    "text",
    [
        "écris à ines@example.com. Rendez-vous @ 15h, cc @sami, [x@example.org](NOT)!",
        "ابعث ل ines@example.com" + chr(0x60C) + " شكرا",
        chr(0xAB) + "ines@example.com" + chr(0xBB) + " ou " + chr(0x201C) + "ines@example.com" + chr(0x201D),
        "ines@example.com" + chr(0x2026) + " **ines@example.com**",
        "rdv@14h et prix 3@2",
    ],
)
def test_an_example_address_in_any_punctuation_or_an_at_sign_alone_is_fine(text: str) -> None:
    assert len(parse(f"lang: fr\nme: {text}", writer="w1")) == 1


def test_spellings_that_read_the_same_are_one_entity() -> None:
    rlm, eastern = chr(0x200F), "".join(chr(0x660 + int(d)) if d.isdigit() else d for d in "22 123 456")
    nfd = "Ine" + chr(0x300) + "s"
    names = f"[سامي{rlm}](PERSON) [سامي](PERSON) [Inès](PERSON) [{nfd}](PERSON)"
    text = f"lang: ar\nme: {names} [{eastern}](PHONE) [22 123 456](PHONE)"
    (conv,) = parse(text, writer="w1")
    assert [e.type for e in conv.entities] == [EntityType.PERSON, EntityType.PERSON, EntityType.PHONE]
    (turn,) = conv.turns
    assert turn.mentions[0].text == "سامي"  # the invisible mark at the edge is no part of the name
    assert rlm not in turn.text


def test_one_value_with_other_separators_is_one_entity() -> None:
    marks = "[22 123 456](PHONE) [22.123.456](PHONE) [4242 4242 4242 4242](CARD) [4242-4242-4242-4242](CARD)"
    (conv,) = parse(f"lang: fr\nme: {marks} [Ben Amor](PERSON) [Benamor](PERSON)", writer="w1")
    assert [e.type for e in conv.entities] == [
        EntityType.PHONE,
        EntityType.CARD,
        EntityType.PERSON,
        EntityType.PERSON,  # a name's spaces count: two names
    ]
    with pytest.raises(OutsideError, match="marked with a number elsewhere"):
        parse("lang: fr\nme: [22 123 456](PHONE 1) [22.123.456](PHONE)", writer="w1")


def test_an_invisible_mark_before_a_label_or_a_separator_hides_neither() -> None:
    rlm = chr(0x200F)
    text = f"lang: ar\nme: قول ل[سامي](PERSON)\n{rlm}bot: حاضر\n{rlm}---\n{rlm}lang: fr\nme: x"
    first, second = parse(text, writer="w1")
    assert [(t.role, t.text) for t in first.turns] == [("user", "قول لسامي"), ("assistant", "حاضر")]
    assert second.languages == ("fr",)


def test_a_long_number_outside_a_bank_mark_and_a_note_line_in_a_message_are_noted() -> None:
    notes: list[str] = []
    text = (
        "lang: fr\nme: ma carte 4539 1488 0343 6467, [4539 1488 0343 6467](NOT)\n# perso: inventé"
        "\net [4242 4242 4242 4242](CARD), tél [+216 22 123 456](PHONE)"
    )
    assert len(parse(text, writer="w1", notes=notes)) == 1
    assert [n.split(": ", 1)[0] for n in notes] == ["block 1, line 2", "block 1, line 2", "block 1, line 3"]
    assert notes[0].endswith("a long number outside a CARD, IBAN or RIB mark: check that it is invented")
    assert "a line starting with # inside a message is kept as text" in notes[2]
    assert all("4539" not in n for n in notes)


def test_a_marked_text_written_again_without_a_mark_is_noted() -> None:
    notes: list[str] = []
    text = (
        "lang: fr\nme: [Sami Trabelsi](PERSON) arrive.\nDis à Sami Trabelsi de venir, et à Samir aussi."
        "\nbot: ok [Sami Trabelsi](PERSON), Sami Trabelsi et Sami Trabelsi"
    )
    assert len(parse(text, writer="w1", notes=notes)) == 1
    again = "a text marked elsewhere in this conversation is written here without a mark"
    assert [n.split(": ")[0] for n in notes] == ["block 1, line 3", "block 1, line 4"]
    assert all(again in n for n in notes)
    assert all("Sami" not in n for n in notes)


def test_no_note_for_text_that_is_marked_each_time_or_only_part_of_a_word() -> None:
    notes: list[str] = []
    parse(
        "lang: fr\nme: [Sami](PERSON) et [Sami](PERSON), Samir, [Al](PERSON) va à Alger",
        writer="w1",
        notes=notes,
    )
    assert notes == []


def test_an_error_never_quotes_a_message() -> None:
    with pytest.raises(OutsideError) as error:
        parse("lang: fr me: appelle Sami Trabelsi", writer="w1")
    assert "Sami" not in str(error.value)
    assert str(error.value).startswith("block 1, line 1: unknown language (use")


@pytest.mark.parametrize(
    ("mark", "name"),
    [
        ("[4539 1234 5678 9012](CARD)", "card number"),  # random digits
        ("[4539 1488 0343 6467](CARD)", "card number"),  # passes Luhn: could be the writer's own
        ("[TN59 1000 6035 1835 9847 8831](IBAN)", "IBAN"),
        ("[10006035183598478831](RIB)", "RIB"),
        ("[4242 4242 4242 424" + chr(0xB2) + "](CARD)", "card number"),  # a superscript two: no crash
    ],
)
def test_a_bank_number_must_be_one_of_the_listed_test_values(mark: str, name: str) -> None:
    with pytest.raises(OutsideError, match=f"block 1, line 2: not a {name} from the guide's list"):
        parse(f"lang: fr\nme: {mark}", writer="w1")


def test_a_listed_bank_number_is_accepted_however_it_is_grouped() -> None:
    marks = "[4242-4242-4242-4242](CARD) [tn59 6223 4725 3989 6408 1287](IBAN) [17 388 7729409078496 73](RIB)"
    text = f"lang: fr\nme: {marks}"
    (conv,) = parse(text, writer="w1")
    assert [e.type for e in conv.entities] == [EntityType.CARD, EntityType.IBAN, EntityType.RIB]


def test_the_listed_values_are_valid_and_no_ones() -> None:
    assert set(CARDS) == set(TEST_CARDS)  # the published test numbers: they can't be charged
    assert all(luhn_valid(card) for card in CARDS)
    assert all(iban_valid(iban) for iban in IBANS)
    assert all(tn_rib_valid(rib) for rib in RIBS)


def test_the_guides_values_are_valid() -> None:
    guide = (REPO_ROOT / "bench" / "data" / "outside" / "README.md").read_text(encoding="utf-8")
    values = re.findall(r"^\| (CARD|IBAN|RIB) \| (.+) \|$", guide, flags=re.MULTILINE)
    assert {kind for kind, _ in values} == {"CARD", "IBAN", "RIB"}
    listed = {"CARD": set(CARDS), "IBAN": set(IBANS), "RIB": set(RIBS)}
    for kind, cells in values:
        shown = {compact(value) for value in re.findall(r"`([^`]+)`", cells)}
        assert shown == listed[kind]  # the guide shows every value the tool takes, and no other


def test_an_odd_phone_is_a_note_not_an_error() -> None:
    notes: list[str] = []
    fine = "[22 123 456](PHONE) [06 12 34 56 78](PHONE) [+44 20 7946 0958](PHONE)"
    text = f"lang: fr\nme: {fine}\n[12 345 678](PHONE)"
    assert len(parse(text, writer="w1", notes=notes)) == 1
    assert notes == [
        "block 1, line 3: a PHONE that is no valid Tunisian, French or international number (random digits, "
        "or another country's way of writing one?)"
    ]


def test_check_prints_the_notes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "w1.txt"
    source.write_text("lang: fr\nme: [12 345 678](PHONE)", encoding="utf-8")
    assert main(["check", str(source), "--writer", "w1"]) == 0
    assert "note: block 1, line 2: a PHONE that is no valid" in capsys.readouterr().out


def test_arabic_text_keeps_its_offsets() -> None:
    (conv,) = parse("lang: aeb-Arab\nme: قول ل[سامي](PERSON) يكلمني على [٢٢ ١٢٣ ٤٥٦](PHONE)", writer="w1")
    (turn,) = conv.turns
    assert turn.text == "قول لسامي يكلمني على ٢٢ ١٢٣ ٤٥٦"
    assert [turn.text[m.start : m.end] for m in turn.mentions] == ["سامي", "٢٢ ١٢٣ ٤٥٦"]


def test_a_conversation_with_nothing_marked_is_a_control() -> None:
    (conv,) = parse("lang: fr\nme: Quelle heure est-il à Tokyo ?", writer="w1")
    assert conv.tags == ("no-pii",)
    assert conv.entities == ()
    (marked,) = parse(ONE, writer="w1")
    assert marked.tags == ()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("me: bonjour", "block 1, line 1: a conversation starts with its languages"),
        ("lang: fr, tn\nme: x", "block 1, line 1: unknown language 'tn'"),
        ("lang:\nme: x", "block 1, line 1: unknown language (use"),
        ("lang: fr\nbonjour", "block 1, line 2: write who speaks first"),
        ("lang: fr", "block 1, line 1: no message"),
        ("lang: fr\nme:\nbot: x", "block 1, line 2: an empty message"),
        ("lang: fr\nme: [Sami](PERSN)", "block 1, line 2: unknown type 'PERSN'"),
        ("lang: fr\nme: [Sami](CUSTOM)", "block 1, line 2: unknown type 'CUSTOM'"),
        ("lang: fr\nme: [ Sami](PERSON)", "block 1, line 2: spaces go outside the brackets"),
        ("lang: fr\nme: [x](NOT 1)", "block 1, line 2: NOT takes no number"),
        ("lang: fr\nme: [a@gmail.com](EMAIL)", "block 1, line 2: an e-mail must end in @example.com"),
        ("lang: fr\nme: ok\n---\nlang: fr\nme: a\nb [Sami](PERSN)", "block 2, line 6: unknown type 'PERSN'"),
        (
            "lang: fr\nme: a\n\n# note\nlang: en\nme: b",
            "block 1, line 5: a new conversation needs a line `---`",
        ),
        ("lang: fr\nme: a\n—\nlang: en\nme: b", "block 1, line 3: a line of dashes that isn't `---`"),
        ("lang: fr\nme: a\n--\nJean", "block 1, line 3: a line of dashes that isn't `---`"),
        ("lang: fr\nme: a\n———\nlang: en\nme: b", "block 1, line 3: a line of dashes that isn't `---`"),
        ("lang: fr\nuser: bonjour", "block 1, line 2: a message starts with `me:` or `bot:`"),
        ("lang: fr\nme: a\nassistant: b", "block 1, line 3: a message starts with `me:` or `bot:`"),
        ("lang: fr\nme: a\n  Assistant : b", "block 1, line 3: a message starts with `me:` or `bot:`"),
        ("lang: fr\nme: a\nAI: b", "block 1, line 3: a message starts with `me:` or `bot:`"),
        ("lang: fr\nme: le 22 123 456(PHONE)", "block 1, line 2: a type in round brackets with no mark"),
        ("lang: fr\nme: [Sami](PERSON 1) et Ines (PERSON 2)", "block 1, line 2: a type in round brackets"),
        ("lang: fr\nme: {Sami}(PERSON)", "block 1, line 2: a type in round brackets with no mark"),
        ("lang: fr\nme: x (NOT)", "block 1, line 2: a type in round brackets with no mark"),
        ("lang: fr\nme: Sami ( PERSON ) et Ines", "block 1, line 2: a type in round brackets with no mark"),
        ("lang: fr\nme: Ines (PERSON1)", "block 1, line 2: a type in round brackets with no mark"),
        ("lang: fr\nme: [sami@société.tn](EMAIL)", "block 1, line 2: an e-mail must end in @example.com"),
        ("lang: fr\nme: [sami at gmail dot com](EMAIL)", "block 1, line 2: an e-mail must end in"),
        ("lang: fr\nme: a\n" + chr(0x200F) + "lang: en", "block 1, line 3: a new conversation needs"),
        ("lang: fr\nme: [" + chr(0x200F) + "](PERSON)", "block 1, line 2: an empty mark"),
        ("lang: fr\nme: [S](PERSON 1234)", "block 1, line 2: a square bracket that is no mark"),
        ("lang: fr\nme: a\x0cb\nc [a](PERSN)", "block 1, line 3: unknown type 'PERSN'"),
        ("", "no conversation"),
        ("# only a note\n\n---\n", "no conversation"),
    ],
)
def test_mistakes_are_named_with_their_place(text: str, message: str) -> None:
    with pytest.raises(OutsideError) as error:
        parse(text, writer="w1")
    assert str(error.value).startswith(message)


def test_an_error_never_quotes_the_text_around_a_mark() -> None:
    with pytest.raises(OutsideError) as error:
        parse("lang: fr\nme: le secret de Sami [x](PERSN)", writer="w1")
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("mail", ["a@example.com", "A.B@EXAMPLE.ORG", "x@mail.example.net"])
def test_reserved_example_domains_are_accepted(mail: str) -> None:
    (conv,) = parse(f"lang: fr\nme: écris à [{mail}](EMAIL)", writer="w1")
    assert conv.entities[0].type is EntityType.EMAIL


@pytest.mark.parametrize("writer", ["", "W1", "a b", "a-b", "x" * 13])
def test_the_writer_code_is_short_lowercase_letters_and_digits(writer: str) -> None:
    with pytest.raises(OutsideError, match="writer"):
        parse(ONE, writer=writer)


def test_check_prints_a_summary_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "w1.txt"
    source.write_text(ONE + "---\nlang: fr\nme: rien ici, commande [24176705](NOT)\n", encoding="utf-8")
    assert main(["check", str(source), "--writer", "w1"]) == 0
    out = capsys.readouterr().out
    assert "2 conversations" in out
    assert "PERSON 2" in out
    assert "PHONE 1" in out
    assert "1 marked NOT" in out
    assert "1 with nothing to find" in out
    assert list(tmp_path.iterdir()) == [source]


def test_convert_writes_the_canonical_file_the_loader_reads(tmp_path: Path) -> None:
    source, out = tmp_path / "w1.txt", tmp_path / "w1.jsonl"
    source.write_text(ONE, encoding="utf-8")
    assert main(["convert", str(source), "--writer", "w1", "--out", str(out)]) == 0
    (conv,) = load_jsonl(out)
    assert conv == parse(ONE, writer="w1")[0]


def test_convert_refuses_to_replace_a_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, out = tmp_path / "w1.txt", tmp_path / "w1.jsonl"
    source.write_text(ONE, encoding="utf-8")
    out.write_text("kept", encoding="utf-8")
    assert main(["convert", str(source), "--writer", "w1", "--out", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "kept"
    assert "already exists" in capsys.readouterr().err


def test_a_mistake_is_one_error_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "w1.txt"
    source.write_text("lang: fr\nme: [Sami](PERSN)", encoding="utf-8")
    assert main(["check", str(source), "--writer", "w1"]) == 1
    types = "PERSON, LOCATION, ORGANIZATION, EMAIL, PHONE, IBAN, RIB, CARD, IP_ADDRESS, NATIONAL_ID or NOT"
    assert capsys.readouterr().err == f"error: block 1, line 2: unknown type 'PERSN' (use {types})\n"
    assert main(["check", str(tmp_path / "missing.txt"), "--writer", "w1"]) == 1


def test_the_template_is_a_valid_file() -> None:
    template = REPO_ROOT / "bench" / "data" / "outside" / "TEMPLATE.txt"
    conversations = parse(template.read_text(encoding="utf-8"), writer="template")
    assert len(conversations) >= 3
    assert any(c.tags == ("no-pii",) for c in conversations)
    assert any(d for c in conversations for t in c.turns for d in t.distractors)
