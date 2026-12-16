"""`python -m nona.bench.outside`: a writer's plain-text file to the dataset's canonical form (#226)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nona.bench.dataset import load_jsonl
from nona.bench.outside import OutsideError, main, parse
from nona.bench.runner import REPO_ROOT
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


def test_roles_have_two_spellings_in_any_case() -> None:
    (conv,) = parse("lang: en\nUser: hi\nAssistant: hello\nME: again\nBot : yes", writer="w1")
    assert [t.role for t in conv.turns] == ["user", "assistant", "user", "assistant"]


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
        ("lang:\nme: x", "block 1, line 1: unknown language ''"),
        ("lang: fr\nbonjour", "block 1, line 2: write who speaks first"),
        ("lang: fr", "block 1, line 1: no message"),
        ("lang: fr\nme:\nbot: x", "block 1, line 2: an empty message"),
        ("lang: fr\nme: [Sami](PERSN)", "block 1, line 2: unknown type 'PERSN'"),
        ("lang: fr\nme: [Sami](CUSTOM)", "block 1, line 2: unknown type 'CUSTOM'"),
        ("lang: fr\nme: [ Sami](PERSON)", "block 1, line 2: spaces go outside the brackets"),
        ("lang: fr\nme: [x](NOT 1)", "block 1, line 2: NOT takes no number"),
        ("lang: fr\nme: [a@gmail.com](EMAIL)", "block 1, line 2: an e-mail must end in @example.com"),
        ("lang: fr\nme: ok\n---\nlang: fr\nme: a\nb [Sami](PERSN)", "block 2, line 6: unknown type 'PERSN'"),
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
