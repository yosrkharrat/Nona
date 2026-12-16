"""SECRET: keys and tokens with a known shape, redacted (#230).

Every value here is assembled at run time from pieces: no line of this file holds something a secret scanner
would report, and none is a real credential.
"""

from __future__ import annotations

import pytest

from nona.core import EntityType, Nona, normalize
from nona.core.pseudonymize import DEFAULT_POLICIES, Policy
from nona.core.recognizers import default_recognizers
from nona.core.recognizers.secret import SecretRecognizer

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


def test_a_private_key_block_with_no_end_line_is_taken_to_the_end() -> None:
    cut = PEM.split("-----END")[0]
    text = f"clé :\n{cut}"
    assert found(text) == [cut]  # masks more, never less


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
        join("x", "gh", "p_", BODY[:36]),
        join("gh", "p_", "short1"),
        join("MAK", "IA", "Q7XW2M4NP9RT3VY8"),
        "eyJ alone, or eyJhbGciOi.only-two-parts",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",  # a commit hash: 40 hex digits, no prefix
        "123e4567-e89b-12d3-a456-426614174000",  # a UUID
        "hf_hub_download and npm_config_registry and sk_live_mode",
        "le fichier s'appelle AIzamazing.txt",
    ],
)
def test_what_only_looks_like_a_token_stays(text: str) -> None:
    assert found(text) == []


def test_a_longer_run_than_the_usual_length_is_taken_whole() -> None:
    longer = TOKENS["aws-key-id"] + "EXTRA99"
    assert found(f"key {longer} end") == [longer]  # never the first 20 characters alone


def test_several_secrets_in_one_text() -> None:
    a, b = TOKENS["github"], TOKENS["openai"]
    assert found(f"{a},{b}\n{PEM}") == [a, b, PEM]


def test_the_recognizer_is_a_default_one_with_a_fixed_fingerprint() -> None:
    (secret,) = (r for r in default_recognizers() if EntityType.SECRET in r.supported_types)
    assert (secret.name, secret.fingerprint) == ("regex:secret", "default")  # type: ignore[attr-defined]
    assert secret.supported_types == frozenset({EntityType.SECRET})


# --------------------------------------------------------------------------- through the pipeline


def test_a_secret_is_redacted_by_default_and_in_no_mapping() -> None:
    assert DEFAULT_POLICIES[EntityType.SECRET] is Policy.REDACT
    token = TOKENS["openai-project"]
    out = Nona().anonymize(f"Appelle Sami Trabelsi, la clé est {token} et le numéro 22 123 456")
    assert out.text == "Appelle PERSON_1, la clé est [SECRET] et le numéro PHONE_1"
    assert token not in repr(out.mapping)
    assert Nona.restore("la clé [SECRET] de PERSON_1", out.mapping) == "la clé [SECRET] de Sami Trabelsi"
    assert [str(s.type) for s in out.redacted] == ["SECRET"]


@pytest.mark.parametrize("name", sorted(TOKENS))
def test_no_part_of_a_token_goes_out_whatever_the_other_recognizers_see_in_it(name: str) -> None:
    token = TOKENS[name]
    out = Nona().anonymize(f"user=sami@example.com key={token} ip=10.0.0.1").text
    assert out == "user=EMAIL_1 key=[SECRET] ip=IP_ADDRESS_1"


def test_digits_inside_or_right_after_a_key_are_never_a_phone() -> None:
    token = join("s", "k-", "A1b2", "22123456", "C3d4", "98765432", "E5f6")
    assert Nona().anonymize(f"key {token}").text == "key [SECRET]"
    glued = TOKENS["aws-key-id"] + "22123456"
    assert Nona().anonymize(f"key {glued} ok").text == "key [SECRET] ok"


def test_a_private_key_block_is_redacted_whole() -> None:
    out = Nona().anonymize(f"Corrige ce fichier :\n{PEM}\nMerci, Sami Trabelsi").text
    assert out == "Corrige ce fichier :\n[SECRET]\nMerci, PERSON_1"


def test_a_secret_seen_once_is_redacted_again_in_a_later_message() -> None:
    token = TOKENS["github"]
    conversation = Nona().anonymize_messages([f"token {token}", f"encore {token} ici", "rien"])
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
    assert Nona().anonymize("remplace [SECRET] et SECRET_1 par la vraie clé").text == (
        "remplace [SECRET] et SECRET_1 par la vraie clé"
    )
