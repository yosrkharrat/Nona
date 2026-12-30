"""SECRET: keys and tokens with a known shape, redacted once a profile turns the type on (#230).

Every value here is assembled at run time from pieces: no line of this file holds something a secret scanner
would report, and none is a real credential.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import pytest

from nona.core import EntityType, Nona, normalize
from nona.core.pseudonymize import DEFAULT_POLICIES, Policy, pseudonymize
from nona.core.recognizers import Recognizer, default_recognizers
from nona.core.recognizers.secret import MAX_BLOCK, SecretRecognizer, secret_spans
from nona.core.types import Span

BODY = "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0"  # 40 characters, letters and digits
HEX = "0a1b2c3d4e" * 4


def join(*parts: str) -> str:
    return "".join(parts)


TOKENS = {
    "openai": join("s", "k-", BODY),
    "openai-project": join("s", "k-", "proj-", BODY, "_", BODY),
    "anthropic": join("s", "k-", "ant-", "api03-", BODY, "-", BODY),
    "github": join("gh", "p_", BODY[:36]),
    "github-oauth": join("gh", "o_", BODY[:36]),
    "github-fine-grained": join("github", "_pat_", BODY[:22], "_", BODY),
    "gitlab": join("gl", "pat-", BODY[:20]),
    "aws-key-id": join("AK", "IA", "Q7XW2M4NP9RT3VY8"),
    "aws-temporary-key-id": join("AS", "IA", "Q7XW2M4NP9RT3VY8"),
    "google": join("AI", "za", BODY[:35]),
    "slack": join("xo", "xb-", "123456789012-", BODY[:24]),
    "stripe": join("s", "k_", "live_", BODY[:24]),
    "stripe-restricted": join("r", "k_", "test_", BODY[:24]),
    "stripe-webhook": join("wh", "sec_", BODY[:32]),
    "huggingface": join("h", "f_", BODY[:34]),
    "npm": join("np", "m_", BODY[:36]),
    "pypi": join("py", "pi-", BODY, BODY[:20]),
    "sendgrid": join("S", "G.", BODY[:22], ".", BODY, "xyz"),
    "supabase": join("sb", "p_", HEX),
    "jwt": join("ey", "J", BODY[:17], ".", "ey", "J", BODY[:30], ".", BODY[:32]),
}
PEM = join(
    "-----BEGIN ", "RSA PRIVATE KEY-----\n", BODY, "\n", BODY, "\n", "-----END ", "RSA PRIVATE KEY-----"
)


ON = {**DEFAULT_POLICIES, EntityType.SECRET: Policy.REDACT}


def on(recognizers: Sequence[Recognizer] | None = None, *, allowlist: Sequence[str] = ()) -> Nona:
    """A `Nona` with secrets turned on: they are off by default."""
    return Nona(recognizers, policies=ON, allowlist=allowlist)


def found(text: str) -> list[str]:
    return [text[s.start : s.end] for s in SecretRecognizer().detect(normalize(text))]


@pytest.mark.parametrize("name", sorted(TOKENS))
def test_a_token_with_a_known_shape_is_found_whole(name: str) -> None:
    token = TOKENS[name]
    for text in (
        token,
        f"api_key={token}",
        f'"token": "{token}",',
        f"export KEY={token}\nnext",
        f"({token}).",
    ):
        assert found(text) == [token], text


@pytest.mark.parametrize("name", sorted(TOKENS))
def test_each_token_is_a_secret_span_with_full_score(name: str) -> None:
    (span,) = SecretRecognizer().detect(normalize(f"x {TOKENS[name]} y"))
    assert (span.type, span.score, span.detector) == (EntityType.SECRET, 1.0, "regex:secret")


def test_case_matters_so_it_reads_the_text_as_written() -> None:
    token = TOKENS["aws-key-id"]
    assert found(token.lower()) == []  # an access key id is upper case
    assert found(f"Clé : {token} (prod)") == [token]


def test_what_follows_bearer_is_found_without_the_word() -> None:
    value = join(BODY[:30], ".", BODY[:12], "~+/==")
    assert found(f"Authorization: Bearer {value}") == [value]
    assert found(f"authorization: bearer  {value}\n") == [value]
    assert found("Bearer of bad news about the quarterly results") == []
    assert found("bearer shortvalue123") == []


def test_a_private_key_block_is_found_to_its_end_line() -> None:
    text = f"voici la clé :\n{PEM}\nmerci"
    assert found(text) == [PEM]
    ec = PEM.replace("RSA ", "EC ")
    plain = PEM.replace("RSA ", "")
    openssh = PEM.replace("RSA ", "OPENSSH ")
    for block in (ec, plain, openssh):
        assert found(f"a\n{block}\nb") == [block]


def test_a_pgp_private_key_block_is_found() -> None:
    block = join(
        "-----BEGIN PGP ",
        "PRIVATE KEY BLOCK-----\n\n",
        BODY,
        "\n=",
        BODY[:4],
        "\n-----END PGP ",
        "PRIVATE KEY BLOCK-----",
    )
    assert found(f"a\n{block}\nb") == [block]


def test_a_block_with_no_end_line_stops_where_the_key_material_does() -> None:
    cut = PEM.split("\n-----END")[0]
    assert found(f"clé :\n{cut}") == [cut]
    assert found(f"clé :\n{cut}\n\nMerci de corriger, Sami Trabelsi 22 123 456") == [cut]
    headers = cut.replace("KEY-----\n", "KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-256-CBC,0A1B\n\n")
    assert found(f"{headers}\n? ensuite") == [headers]


def test_quoting_the_begin_line_keeps_the_rest_of_the_message() -> None:
    begin = join("-----BEGIN ", "RSA PRIVATE KEY-----")
    text = f"Que veut dire {begin} ? Appelle Sami Trabelsi au 22 123 456"
    assert found(text) == [begin]
    out = on().anonymize(text).text
    assert out == "Que veut dire [SECRET] ? Appelle PERSON_1 au PHONE_1"


def test_a_block_written_with_escaped_line_breaks_as_in_a_credentials_file() -> None:
    escaped = PEM.replace("\n", chr(92) + "n")
    text = f'{{"private_key": "{escaped}{chr(92)}n", "client_email": "x@example.com"}}'
    assert found(text) == [escaped]
    cut = escaped.split(chr(92) + "n-----END")[0]
    assert found(f'{{"private_key": "{cut}') == [cut]


def test_an_end_line_too_far_away_does_not_swallow_what_is_between() -> None:
    begin, end = join("-----BEGIN ", "PRIVATE KEY-----"), join("-----END ", "PRIVATE KEY-----")
    text = f"{begin}\n{BODY}\nUn long texte, avec Sami. " + "mot " * 9000 + end
    assert found(text) == [f"{begin}\n{BODY}"]


def test_a_public_key_or_a_certificate_is_no_secret() -> None:
    public = PEM.replace("RSA PRIVATE", "PUBLIC")
    certificate = PEM.replace("RSA PRIVATE KEY", "CERTIFICATE")
    assert found(f"{public}\n{certificate}") == []


@pytest.mark.parametrize(
    "text",
    [
        "a risk-averse-and-long-hyphenated-compound-word",
        "sk-learn",
        join("s", "k-", "this-is-only-a-long-hyphenated-word"),  # no digit, no capital
        join("s", "k-", "a1B2"),  # too short
        join("task", "-", BODY),  # `sk-` inside a word
        join("gh", "p_", "short1"),
        join("MAK", "IA", "Q7XW2M4NP9RT3VY8"),
        "eyJ alone, or eyJhbGciOi.only-two-parts",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",  # a commit hash: 40 hex digits, no prefix
        "123e4567-e89b-12d3-a456-426614174000",  # a UUID
        "hf_hub_download and npm_config_registry and sk_live_mode",
        "def task_test_configurationManager2(): pass",
        "disk_test_readWriteThroughput9 and risk_live_exposureReport2024Q3",
        "xoxo-Marie-Claire-2024",
        "le fichier s'appelle AIzamazing.txt",
    ],
)
def test_what_only_looks_like_a_token_stays(text: str) -> None:
    assert found(text) == []


@pytest.mark.parametrize(
    "before", [chr(92) + "n", chr(92) + "t", "%3D", "%20", chr(27) + "[32m", chr(27) + "[1;32m"]
)
def test_the_letter_that_ends_an_escape_hides_no_token(before: str) -> None:
    for name in ("openai", "github", "aws-key-id", "jwt"):
        token = TOKENS[name]
        assert found(f"KEY:{before}{token}") == [token], (before, name)


def test_a_bearer_value_after_an_encoded_space() -> None:
    value = BODY[:30]
    assert found(f"Authorization%3A%20Bearer%20{value}&x=1") == [value]


def test_a_gitlab_token_is_taken_with_its_dotted_tail() -> None:
    token = TOKENS["gitlab"] + ".01.0a1b2c3d4"
    assert found(f"token {token} fin") == [token]
    assert found(f"token {TOKENS['gitlab']}. Ensuite") == [TOKENS["gitlab"]]


def test_a_longer_run_than_the_usual_length_is_taken_whole() -> None:
    longer = TOKENS["aws-key-id"] + "EXTRA99"
    assert found(f"key {longer} end") == [longer]  # never the first 20 characters alone


def test_several_secrets_in_one_text() -> None:
    a, b = TOKENS["github"], TOKENS["openai"]
    assert found(f"{a},{b}\n{PEM}") == [a, b, PEM]


def test_secrets_are_found_by_nona_itself_not_by_a_default_recognizer() -> None:
    assert not any(EntityType.SECRET in r.supported_types for r in default_recognizers())
    recognizer = SecretRecognizer()
    assert (recognizer.name, recognizer.fingerprint) == ("regex:secret", "default")
    assert recognizer.supported_types == frozenset({EntityType.SECRET})
    assert on([]).anonymize(f"key {TOKENS['github']}").text == "key [SECRET]"  # with no recognizer at all


def test_spans_are_sorted_and_apart() -> None:
    begin = join("-----BEGIN ", "PRIVATE KEY-----")
    text = f"{begin}\n{TOKENS['github']}\n{begin}{begin} Bearer {TOKENS['jwt']}"
    spans = secret_spans(text)
    assert spans == sorted(spans)
    assert all(a_end < b_start for (_, a_end), (b_start, _) in pairwise(spans))


@pytest.mark.parametrize("name", ["github", "github-fine-grained", "gitlab", "supabase", "pypi"])
def test_a_long_prefix_is_read_glued_to_anything(name: str) -> None:
    token = TOKENS[name]
    for before in ("PERSON_1", "tel22123456", "x", "9"):
        assert found(f"{before}{token}") == [token], (before, name)
    assert on().anonymize(f"tel22123456{token}").text == "telPHONE_1[SECRET]"


@pytest.mark.parametrize(
    "name", ["openai", "aws-key-id", "jwt", "huggingface", "npm", "google", "sendgrid", "slack", "stripe"]
)
def test_a_short_prefix_needs_a_word_start(name: str) -> None:
    assert found(f"x{TOKENS[name]}") == []


def test_a_bearer_value_with_percent_escapes_or_a_bar_is_taken_whole() -> None:
    value = join(BODY[:22], "%2B", BODY[:10], "%2B", BODY[:20], "%3D", BODY[:12], "%3D%3D")
    assert found(f"Authorization: Bearer {value}") == [value]
    assert found(f"Authorization%3A%20Bearer%20{value}") == [value]
    laravel = join("12|", BODY)
    assert found(f"Authorization: Bearer {laravel}") == [laravel]


def test_a_webhook_secret_with_base64_signs() -> None:
    token = join("wh", "sec_", BODY[:20], "+", BODY[:10], "/", BODY[:6], "=")
    assert found(f"secret {token} ok") == [token]


@pytest.mark.parametrize(
    "before", [chr(92) + "u003d", chr(92) + "u0026", chr(27) + "[38;5;196m", chr(27) + "[100m"]
)
def test_more_escapes_hide_no_token(before: str) -> None:
    for name in ("openai", "aws-key-id", "jwt"):
        assert found(f"token{before}{TOKENS[name]}") == [TOKENS[name]], (before, name)


def test_a_key_longer_than_the_reach_is_taken_whole() -> None:
    lines = "\n".join([BODY + BODY[:24]] * 600)
    begin, end = join("-----BEGIN ", "RSA PRIVATE KEY-----"), join("-----END ", "RSA PRIVATE KEY-----")
    block = f"{begin}\n{lines}\n{end}"
    assert len(block) > MAX_BLOCK
    assert found(f"a\n{block}\nb") == [block]


def test_quoting_a_begin_line_before_a_real_block_keeps_the_text_between() -> None:
    begin = join("-----BEGIN ", "RSA PRIVATE KEY-----")
    text = f"Que veut dire {begin} ? Appelle Sami Trabelsi au 22 123 456. Voici ma clé :\n{PEM}\nmerci"
    assert found(text) == [begin, PEM]
    out = on().anonymize(text).text
    assert out == "Que veut dire [SECRET] ? Appelle PERSON_1 au PHONE_1. Voici ma clé :\n[SECRET]\nmerci"


def test_the_slow_inputs_of_the_reviews_stay_fast() -> None:
    """Each took seconds to minutes in an earlier version of the patterns; now a few hundredths of a
    second. The limit is wide: the suite also runs under coverage."""
    import time

    begin = join("-----BEGIN ", "PRIVATE KEY-----")
    log = "".join(f"10.0.0.{i % 250} u{i}@example.com Authorization: Bearer {BODY}{i}\n" for i in range(3000))
    inputs = {
        "a line of spaces": (begin + " " * 32700 + "!\n") * 12,
        "a line of tabs": (begin + "\n" + "\t" * 32700 + ".\n") * 12,
        "a header of spaces": (begin + "\nComment: " + " " * 32000 + chr(92) + "x\n") * 12,
        "glued markers": begin * 74000,
        "marker lines": (begin + "\n") * 71000,
        "one marker and no line end": begin + "x" * 2_000_000,
        "eyJ runs": "eyJaaaaaaaa-" * 160000,
        "eyJ after a colour code": "1meyJaaaaaaaa" * 150000,
        "three thousand log lines": log,
        "plain text": "le chat mange la souris. " * 80000,
    }
    for name, text in inputs.items():
        started = time.perf_counter()
        secret_spans(text)
        assert time.perf_counter() - started < 5.0, name
    assert len(secret_spans(log)) == 3000


def test_an_unsigned_jwt_is_found() -> None:
    token = join("ey", "J", BODY[:17], ".", "ey", "J", BODY[:30], ".")
    assert found(f"token {token} fin") == [token]


def test_a_bearer_value_ends_before_the_sentences_full_stop() -> None:
    value = BODY[:30]
    assert found(f"Authorization: Bearer {value}. Rien ne marche") == [value]
    conversation = on().anonymize_messages(
        [f"Authorization: Bearer {value}. Rien ne marche", f"Le serveur répond que {value} est invalide"]
    )
    assert list(conversation.texts) == [
        "Authorization: Bearer [SECRET]. Rien ne marche",
        "Le serveur répond que [SECRET] est invalide",
    ]


def test_a_bearer_value_is_found_again_in_its_message_without_the_word() -> None:
    value = BODY[:30]
    curl = f'curl -H "Authorization: Bearer {value}" https://api.example.com'
    text = f"{curl}\nLe serveur dit que {value} est invalide"
    assert found(text) == [value, value]
    assert value not in on().anonymize(text).text


def test_an_unfinished_block_keeps_the_writers_own_lines() -> None:
    begin = join("-----BEGIN ", "RSA PRIVATE KEY-----")
    key = f"{begin}\nProc-Type: 4,ENCRYPTED\n\n{BODY}"
    for after in (
        "Question: pourquoi Sami Trabelsi ne peut pas se connecter ?",
        "Merci",
        "Cordialement",
        "and",
    ):
        assert found(f"{key}\n{after}") == [key], after
    assert found(f"The file starts with {begin} and\nthen the key") == [begin]


def test_two_tokens_glued_together_are_both_taken() -> None:
    first, second = TOKENS["github"], join("gh", "p_", BODY[4:40])
    assert on().anonymize(f"{first}{second} fin").text == "[SECRET] fin"
    out = on().anonymize(f"Ahmed{first}Ben{second}Salem").text
    assert BODY[4:40] not in out
    stripe = join("s", "k_", "live_", BODY[:24])
    assert on().anonymize(f"cle {stripe}{stripe} fin").text == "cle [SECRET] fin"


def test_the_allowlist_keeps_a_documentation_example() -> None:
    example = join("AK", "IA", "IOSFODNN7EXAMPLE")
    assert on(allowlist=[example]).anonymize(f"exemple de la doc : {example}").text == (
        f"exemple de la doc : {example}"
    )
    assert on().anonymize(f"exemple de la doc : {example}").text == "exemple de la doc : [SECRET]"


@pytest.mark.parametrize(
    ("glued", "must_not_show"),
    [
        ("-CIN 07311842", "07311842"),
        ("-Dr Hazem Drira", "Drira"),
        ("-4242 4242 4242 4242", "4242 4242"),
        ("_22 123 456", "123 456"),
        ("-192.168.10.24", "168.10.24"),
    ],
)
def test_a_value_glued_to_a_key_stays_masked_as_without_the_key(glued: str, must_not_show: str) -> None:
    """A token is taken as far as its characters go, cue and first group included: what the text read as
    written masks stays masked (`pipeline._and_as_written`)."""
    token = TOKENS["openai-project"]
    out = on().anonymize(f"voici {token}{glued} merci").text
    assert token not in out
    assert must_not_show not in out
    keep = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.KEEP})
    assert must_not_show not in keep.anonymize(f"voici {token}{glued} merci").text  # as before #230


def test_a_value_after_a_dotted_token_or_a_bearer_value_stays_masked() -> None:
    gitlab = TOKENS["gitlab"]
    assert "Zorgati" not in on().anonymize(f"ma cle {gitlab}.Mme Kenza Zorgati est la").text
    assert "12 34 56" not in on().anonymize(f"cle {gitlab}.06 12 34 56 78 ok").text
    out = on().anonymize(f"Authorization: Bearer {BODY[:30]}.Dr Hazem Drira a dit").text
    assert "Drira" not in out
    assert BODY[:30] not in out


def test_an_address_around_a_token_keeps_no_part_in_clear() -> None:
    token = TOKENS["openai-project"]
    out = on().anonymize(f"écris à k.zorgati-{token}@mail.example.com").text
    assert "zorgati" not in out
    assert "mail.example.com" not in out
    assert token not in out


# --------------------------------------------------------------------------- through the pipeline


def test_a_secret_is_redacted_and_in_no_mapping() -> None:
    token = TOKENS["openai-project"]
    out = on().anonymize(f"Appelle Sami Trabelsi, la clé est {token} et le numéro 22 123 456")
    assert out.text == "Appelle PERSON_1, la clé est [SECRET] et le numéro PHONE_1"
    assert token not in repr(out.mapping)
    assert Nona.restore("la clé [SECRET] de PERSON_1", out.mapping) == "la clé [SECRET] de Sami Trabelsi"
    assert [str(s.type) for s in out.redacted] == ["SECRET"]


@pytest.mark.parametrize("name", sorted(TOKENS))
def test_no_part_of_a_token_goes_out_whatever_the_other_recognizers_see_in_it(name: str) -> None:
    token = TOKENS[name]
    out = on().anonymize(f"user=sami@example.com key={token} ip=10.0.0.1").text
    assert out == "user=EMAIL_1 key=[SECRET] ip=IP_ADDRESS_1"


def test_digits_inside_or_right_after_a_key_are_never_a_phone() -> None:
    token = join("s", "k-", "A1b2", "22123456", "C3d4", "98765432", "E5f6")
    assert on().anonymize(f"key {token}").text == "key [SECRET]"
    glued = TOKENS["aws-key-id"] + "22123456"
    assert on().anonymize(f"key {glued} ok").text == "key [SECRET] ok"


def test_a_token_in_a_credential_url_is_redacted_not_read_as_an_e_mail() -> None:
    token = TOKENS["github"]
    out = on().anonymize(f"git clone https://{token}@github.com/acme/repo.git")
    # the host was part of what an address pattern read: it stays masked, as an address, without the token
    assert out.text == "git clone https://[SECRET]EMAIL_1/acme/repo.git"
    assert Nona.restore(out.text, out.mapping) == "git clone https://[SECRET]@github.com/acme/repo.git"
    kept_mail = Nona(policies={**ON, EntityType.EMAIL: Policy.KEEP})
    assert kept_mail.anonymize(f"postgres://admin:{TOKENS['openai']}@db.example.com").text == (
        "postgres://admin:[SECRET]@db.example.com"
    )


class _Covering:
    """A recognizer that returns one span of `etype` over `phrase`, as a model may over a name and a key."""

    name = "fake"
    fingerprint = "fake"

    def __init__(self, phrase: str, etype: EntityType) -> None:
        self._phrase, self._type = phrase, etype
        self.supported_types = frozenset({etype})

    def detect(self, doc: object) -> list[Span]:
        text: str = doc.original  # type: ignore[attr-defined]
        if len(self._phrase) > len(text):
            return []
        return [Span(0, len(self._phrase), self._type, 0.9, self.name)]


def test_a_span_that_reaches_across_a_key_is_cut_to_the_words_around_it() -> None:
    token = TOKENS["openai"]
    text = f"OpenAI {token} Tunis"
    person = on([_Covering(text, EntityType.PERSON)]).anonymize(f"{text} ok")
    assert person.text == "PERSON_1 [SECRET] PERSON_2 ok"
    assert token not in Nona.restore(person.text, person.mapping)
    assert Nona.restore("PERSON_1/PERSON_2", person.mapping) == "OpenAI/Tunis"  # trimmed: no space, no key
    organization = on([_Covering(text, EntityType.ORGANIZATION)]).anonymize(f"{text} ok")
    assert organization.text == "OpenAI [SECRET] Tunis ok"


def test_a_span_that_only_holds_a_key_and_spaces_leaves_no_piece() -> None:
    token = TOKENS["github"]
    out = on([_Covering(f" {token} ", EntityType.PERSON)]).anonymize(f" {token} fin")
    assert out.text == " [SECRET] fin"
    assert out.entities == ()


def test_a_card_inside_a_bearer_value_goes_with_the_secret() -> None:
    value = join("4242", "4242", "4242", "4242", "-", BODY[:8])
    nona = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.PSEUDONYMIZE})
    out = nona.anonymize(f"Authorization: Bearer {value}")
    assert out.text == "Authorization: Bearer SECRET_1"
    assert on().anonymize(f"Authorization: Bearer {value}").text == "Authorization: Bearer [SECRET]"


def test_keeping_secrets_hides_nothing_inside_a_block() -> None:
    begin, end = join("-----BEGIN ", "RSA PRIVATE KEY-----"), join("-----END ", "RSA PRIVATE KEY-----")
    text = f"{begin}\nAppelle Sami Trabelsi au 22 123 456, sami@example.com\n{end}"
    keep = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.KEEP})
    assert keep.anonymize(text).text == f"{begin}\nAppelle PERSON_1 au PHONE_1, EMAIL_1\n{end}"
    assert on().anonymize(text).text == "[SECRET]"  # redacted whole once turned on
    glued = f"{begin}\ntel22123456\n{end}"  # the second pass reads inside a kept block too
    assert keep.anonymize(glued).text == f"{begin}\ntelPHONE_1\n{end}"


def test_keeping_secrets_is_reading_the_text_as_before() -> None:
    """With `keep` nothing is looked for: the other recognizers read the token, as they did before #230."""
    token = TOKENS["github"]
    keep = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.KEEP})
    assert keep.anonymize(f"https://{token}@github.com/x").text == "https://EMAIL_1/x"


def test_a_secret_span_handed_over_is_in_no_mapping_unless_a_policy_says_so() -> None:
    """The exported function, given a SECRET span and policies that don't list the type."""
    token = TOKENS["github"]
    span = Span(4, 4 + len(token), EntityType.SECRET, 1.0, "regex:secret")
    direct = pseudonymize(f"key {token}", [span], {EntityType.CARD: Policy.REDACT})
    assert direct.text == "key [SECRET]"
    assert token not in Nona.restore("use SECRET_1 [SECRET]", direct.mapping)


def test_pseudonymized_tokens_that_differ_in_case_are_two() -> None:
    one = TOKENS["github"]
    other = one[:4] + one[4:].swapcase()  # the prefix keeps its case
    nona = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.PSEUDONYMIZE})
    out = nona.anonymize(f"old {one} new {other}")
    assert out.text == "old SECRET_1 new SECRET_2"
    assert Nona.restore("SECRET_2 SECRET_1", out.mapping) == f"{other} {one}"


def test_a_private_key_block_is_redacted_whole() -> None:
    out = on().anonymize(f"Corrige ce fichier :\n{PEM}\nMerci, Sami Trabelsi").text
    assert out == "Corrige ce fichier :\n[SECRET]\nMerci, PERSON_1"


def test_a_secret_seen_once_is_redacted_again_in_a_later_message() -> None:
    token = TOKENS["github"]
    conversation = on().anonymize_messages([f"token {token}", f"encore {token} ici", "rien"])
    assert list(conversation.texts) == ["token [SECRET]", "encore [SECRET] ici", "rien"]


def test_the_policy_can_keep_secrets() -> None:
    token = TOKENS["github"]
    keep = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.KEEP})
    assert keep.anonymize(f"token {token} pour Sami Trabelsi").text == f"token {token} pour PERSON_1"


def test_pseudonymized_on_request_it_is_restored() -> None:
    token = TOKENS["github"]
    nona = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.PSEUDONYMIZE})
    out = nona.anonymize(f"token {token}")
    assert out.text == "token SECRET_1"
    assert Nona.restore("use SECRET_1", out.mapping) == f"use {token}"


def test_a_typed_secret_placeholder_is_left_alone() -> None:
    assert on().anonymize("remplace [SECRET] et SECRET_1 par la vraie clé").text == (
        "remplace [SECRET] et SECRET_1 par la vraie clé"
    )


# --------------------------------------------------------------------------- off unless a profile asks


def test_secrets_are_off_by_default_and_the_text_is_read_as_without_this_type() -> None:
    assert DEFAULT_POLICIES[EntityType.SECRET] is Policy.KEEP
    token = TOKENS["github"]
    assert Nona().anonymize(f"token {token} pour Sami Trabelsi").text == f"token {token} pour PERSON_1"
    assert Nona().anonymize(f"https://{token}@github.com/x").text == "https://EMAIL_1/x"  # as before #230


def test_policies_that_do_not_list_secrets_leave_them() -> None:
    token = TOKENS["github"]
    assert Nona(policies={EntityType.CARD: Policy.REDACT}).anonymize(f"key {token}").text == f"key {token}"


@pytest.mark.parametrize("policy", list(Policy))
@pytest.mark.parametrize(
    "text",
    [
        "REDIS_SECRET_10.0.0.5 ok",
        "hôte SECRET_192.168.1.10 ok",
        "x sami@example.tnSECRET_1 y",
        "x 2001:db8::1SECRET_12 y",
        "x SECRET_1CIN 07311842 y",
        "x API_SECRET_3Sami Trabelsi y",
        "x MY_SECRET_7 22 123 456 y",
        "x SECRET_1TN5910006035183598478831 y",
    ],
)
def test_the_word_secret_before_a_number_is_a_word_not_a_placeholder(text: str, policy: Policy) -> None:
    """`SECRET_1` in a text is the name of somebody's setting far more often than a placeholder typed back:
    whatever the policy, it is read as any other word of that shape, as before this type existed."""
    nona = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: policy})
    other_word = text.replace("SECRET", "SECRXT")
    assert nona.anonymize(text).text == nona.anonymize(other_word).text.replace("SECRXT", "SECRET")


def test_an_ip_address_right_after_the_word_secret_is_masked() -> None:
    assert Nona().anonymize("REDIS_SECRET_10.0.0.5 ok").text == "REDIS_SECRET_IP_ADDRESS_1 ok"


def test_a_recognizer_that_reports_secrets_is_refused_while_secrets_are_off() -> None:
    """Its spans would be kept as written over the names and numbers they hold or touch: masked less than
    without it. Refused aloud, whatever else the recognizer reports."""
    mixed = _Covering("x", EntityType.SECRET)
    mixed.supported_types = frozenset({EntityType.SECRET, EntityType.CUSTOM})
    for recognizer in (SecretRecognizer(), mixed):
        with pytest.raises(ValueError, match="SECRET"):
            Nona([*default_recognizers(), recognizer])
        with pytest.raises(ValueError, match="SECRET"):
            Nona([recognizer], policies={EntityType.CARD: Policy.REDACT})
    token = TOKENS["github"]  # turned on, it is accepted and adds nothing: `Nona` finds secrets first
    listed = on([*default_recognizers(), SecretRecognizer()])
    assert listed.anonymize(f"Sami Trabelsi{token}").text == on().anonymize(f"Sami Trabelsi{token}").text


def test_a_typed_secret_placeholder_glued_to_a_value_keeps_its_number() -> None:
    """Under `pseudonymize`, the one policy that issues `SECRET_n`: a `SECRET_1` the user typed is not the
    key found later, so restoring must not write the key over it."""
    token = TOKENS["github"]
    nona = Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.PSEUDONYMIZE})
    out = nona.anonymize(f"ref 4242424242424242SECRET_1 et la cle {token}")
    assert out.text == "ref [CARD]SECRET_1 et la cle SECRET_2"
    assert Nona.restore(out.text, out.mapping) == f"ref [CARD]SECRET_1 et la cle {token}"
