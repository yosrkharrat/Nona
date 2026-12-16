"""`nona.yaml` loading (02 §5, #114): strict validation, policy profiles, `Nona.from_config`."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from nona import Nona
from nona.config import ConfigError, NonaConfig, build, check_serving, load_config
from nona.core.types import EntityType
from nona.models import ModelError
from nona.proxy.settings import ProxySettings

DOC = Path(__file__).resolve().parents[1] / "docs" / "design" / "02-api.md"
TEXT = "Appelle Ahmed Ben Salem au +216 22 123 456"
CARD = "4111 1111 1111 1111"


def _file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "nona.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _load(tmp_path: Path, text: str) -> NonaConfig:
    return load_config(_file(tmp_path, text))


DISABLED = "detection:\n  ner: disabled\n"


def test_defaults_without_file() -> None:
    config = load_config(None)
    assert config == NonaConfig()
    assert config.detection.ner == "required"
    assert config.server.host == "127.0.0.1"
    assert config.server.port == 8787
    assert config.upstream.base_url == "https://api.openai.com/v1"


def test_empty_file_is_defaults(tmp_path: Path) -> None:
    assert _load(tmp_path, "") == NonaConfig()


def test_missing_named_file_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "absent.yaml"
    with pytest.raises(ConfigError, match=re.escape(str(path))):
        load_config(path)


def test_doc_example_loads(tmp_path: Path) -> None:
    section = DOC.read_text(encoding="utf-8").split("## 5.", 1)[1]
    example = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    config = _load(tmp_path, example)
    assert config.detection.ner == "required"
    assert config.policies["default"][EntityType.CARD] == "redact"


def test_ner_disabled(tmp_path: Path) -> None:
    assert _load(tmp_path, DISABLED).detection.ner == "disabled"


@pytest.mark.parametrize(
    "value", ["", "null", "off", "false", "no", "yes", "Required", "''", "[required]", "0"]
)
def test_ner_other_values_are_errors(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError, match=r"detection\.ner"):
        _load(tmp_path, f"detection:\n  ner: {value}\n")


def test_duplicate_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"duplicate key ner at line 3"):
        _load(tmp_path, "detection:\n  ner: required\n  ner: disabled\n")


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("detecton:\n  ner: disabled\n", r"\?: Extra inputs"),
        ("detection:\n  denylst: [x]\n", r"detection\.\?: Extra inputs"),
        ("server:\n  prot: 1\n", r"server\.\?: Extra inputs"),
    ],
)
def test_unknown_key_rejected(tmp_path: Path, text: str, path: str) -> None:
    with pytest.raises(ConfigError, match=path):
        _load(tmp_path, text)


@pytest.mark.parametrize(
    "text",
    [
        "detection:\n  custom_recognizers:\n    - {name: a, type: CUSTOM, pattern: x}\n",
        "on_detector_error: allow\n",
        "logging:\n  log_bodies: true\n",
        "detection:\n  languages: [fr]\n",
        "detection:\n  ner_model: other/model\n",
    ],
)
def test_not_yet_supported(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="not supported in this version"):
        _load(tmp_path, text)


def test_languages_any_order(tmp_path: Path) -> None:
    _load(tmp_path, "detection:\n  languages: [aeb, ar, en, fr]\n")


@pytest.mark.parametrize("text", ["- a\n- b\n", "just text\n", "[unclosed\n", "a: b: c\n"])
def test_not_a_mapping_or_not_yaml(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, text)


def test_unsafe_tag(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, "!!python/object/apply:os.system [echo pwned]\n")


def test_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "nona.yaml"
    path.write_bytes(b"server:\n  host: \xff\n")
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize(
    "text",
    [
        "server:\n  port: '8787'\n",
        "server:\n  port: 0\n",
        "server:\n  port: 70000\n",
        "upstream:\n  timeout_s: 0\n",
        "upstream:\n  base_url: ftp://x\n",
        "detection:\n  ner_threshold: 0\n",
        "detection:\n  ner_threshold: 1.5\n",
        "detection:\n  detector_timeout_ms: 0\n",
        "observability:\n  sample_ratio: 2\n",
        "observability:\n  otlp_endpoint: localhost:4318\n",
        "logging:\n  level: loud\n",
        "policies:\n  'bad name!':\n    PERSON: keep\n",
        "on_image: allow\n",
        "on_image: true\n",
        "on_image:\n",
    ],
)
def test_bad_values(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, text)


def test_error_never_quotes_list_values(tmp_path: Path) -> None:
    text = "detection:\n  ner: disabled\n  allowlist: [Projet Zeta]\n  denylist: [Projet Zeta]\n"
    with pytest.raises(ConfigError) as caught:
        build(_load(tmp_path, text))
    assert "Zeta" not in str(caught.value)


def test_schema_error_never_quotes_input(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "detection:\n  denylist: Ahmed Ben Salem\n")
    assert "Ahmed" not in str(caught.value)


def test_build_disabled(tmp_path: Path) -> None:
    loaded = build(_load(tmp_path, DISABLED))
    assert loaded.ner is False
    assert loaded.profiles["default"].anonymize(TEXT).text == "Appelle PERSON_1 au PHONE_1"


def test_profiles_merge_over_defaults(tmp_path: Path) -> None:
    text = DISABLED + "policies:\n  strict:\n    PERSON: redact\n"
    loaded = build(_load(tmp_path, text))
    strict = loaded.profiles["strict"].anonymize(f"{TEXT}, carte {CARD}").text
    assert "[PERSON]" in strict
    assert "[CARD]" in strict
    assert loaded.profiles["default"].anonymize(TEXT).text == "Appelle PERSON_1 au PHONE_1"
    assert loaded.profiles["strict"].cache is loaded.profiles["default"].cache


def test_default_profile_configured(tmp_path: Path) -> None:
    loaded = build(_load(tmp_path, DISABLED + "policies:\n  default:\n    PHONE: keep\n"))
    assert set(loaded.profiles) == {"default"}
    assert loaded.profiles["default"].anonymize(TEXT).text == "Appelle PERSON_1 au +216 22 123 456"


@pytest.mark.parametrize("entry", ["PERSONNE: keep", "PERSON: hide", "PERSON: false"])
def test_profile_unknown_type_or_policy(tmp_path: Path, entry: str) -> None:
    with pytest.raises(ConfigError, match="policies"):
        _load(tmp_path, f"policies:\n  default:\n    {entry}\n")


def test_required_without_extra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("nona.models._has_gliner", lambda: False)
    monkeypatch.setenv("NONA_MODELS_DIR", str(tmp_path))
    with pytest.raises(ModelError, match=re.escape("nona-proxy[ner]")) as caught:
        build(load_config(None))
    assert "models pull" not in str(caught.value)


def test_required_without_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("nona.models._has_gliner", lambda: True)
    monkeypatch.setenv("NONA_MODELS_DIR", str(tmp_path))
    with pytest.raises(ModelError, match="nona models pull"):
        build(load_config(None))


def test_on_image_defaults_to_reject(tmp_path: Path) -> None:
    """#186: images are refused unless the config says otherwise."""
    assert load_config(None).on_image == "reject"  # not built: that would load the model (`ner` extra)
    path = _file(tmp_path, "detection:\n  ner: disabled\n")
    assert build(load_config(path), path).settings.on_image == "reject"


def test_settings_mapped(tmp_path: Path) -> None:
    text = (
        "upstream:\n  base_url: http://localhost:11434/v1\n  timeout_s: 30\n"
        "server:\n  inspection_api: false\n"
        "detection:\n  ner: disabled\n  detector_timeout_ms: 500\n"
        "logging:\n  level: debug\n"
        "observability:\n  metrics: false\n  otlp_endpoint: http://localhost:4318\n  sample_ratio: 0.5\n"
        "on_image: passthrough\n"
    )
    path = _file(tmp_path, text)
    loaded = build(load_config(path), path)
    assert loaded.source == path
    assert loaded.settings == ProxySettings(
        upstream_base_url="http://localhost:11434/v1",
        upstream_timeout_s=30.0,
        detector_timeout_ms=500,
        inspection_api=False,
        log_level="debug",
        metrics=False,
        otlp_endpoint="http://localhost:4318",
        sample_ratio=0.5,
        on_image="passthrough",
    )


def test_from_config(tmp_path: Path) -> None:
    path = _file(tmp_path, DISABLED + "policies:\n  strict:\n    PERSON: redact\n")
    assert Nona.from_config(path).anonymize(TEXT).text == "Appelle PERSON_1 au PHONE_1"
    assert Nona.from_config(str(path), policy="strict").anonymize(TEXT).text.startswith("Appelle [PERSON]")
    with pytest.raises(ConfigError, match="policy"):
        Nona.from_config(path, policy="nope")


@pytest.mark.parametrize(
    "text",
    [
        "detection:\n  allowlist: [2024-02-30]\n",  # PyYAML's date constructor raises a plain ValueError
        "[" * 5000 + "]" * 5000 + "\n",
    ],
)
def test_yaml_constructor_errors_are_config_errors(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, text)


@pytest.mark.parametrize(
    "text",
    [
        "detection:\n  denylist: {Ahmed Ben Salem: 1, Ahmed Ben Salem: 2}\n",
        "detection:\n  allowlist: [!Ahmed x]\n",
        "detection:\n  allowlist: [*Ahmed]\n",
    ],
)
def test_yaml_errors_never_quote_the_file(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, text)
    assert "Ahmed" not in str(caught.value)


@pytest.mark.parametrize(
    "text",
    [
        "detection:\n  Ahmed Ben Salem: x\n",
        "policies:\n  default:\n    Ahmed Ben Salem: keep\n",
        "Ahmed Ben Salem: 1\n",
    ],
)
def test_keys_that_look_like_data_not_quoted(tmp_path: Path, text: str) -> None:
    """A list written without its dashes turns its terms into keys."""
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, text)
    assert "Ahmed" not in str(caught.value)


@pytest.mark.parametrize(
    "text",
    [
        "detection:\n  denylist:\n  22123456:\n",
        "detection:\n  denylist:\n  jasmin:\n",
        "upstream:\n  sami: 1\n",
    ],
)
def test_only_real_keys_are_named(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, text)
    message = str(caught.value)
    assert "22123456" not in message
    assert "jasmin" not in message
    assert "sami" not in message


def test_list_index_is_named(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"detection\.allowlist\.1"):
        _load(tmp_path, "detection:\n  allowlist: [a, 3]\n")


def test_equal_keys_of_other_kinds_are_not_duplicates(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "policies:\n  default: {PERSON: keep}\n  1: {}\n  true: {}\n")
    assert "duplicate" not in str(caught.value)


@pytest.mark.parametrize(
    "section", ["detection:\n", "sessions:\n", "detection:\n  allowlist:\n", "policies:\n"]
)
def test_empty_section_is_the_defaults(tmp_path: Path, section: str) -> None:
    assert _load(tmp_path, section) == NonaConfig()


def test_otlp_endpoint_without_the_extra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Only serving sends spans: building (scan, from_config) doesn't need the extra."""
    monkeypatch.setattr("nona.config._has_otlp", lambda: False)
    config = _load(tmp_path, DISABLED + "observability:\n  otlp_endpoint: http://localhost:4318\n")
    build(config)
    with pytest.raises(ConfigError, match=r"otlp"):
        check_serving(config)


def test_duplicate_unknown_key_not_named(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "detection:\n  denylist: {Ahmed: 1, Ahmed: 2}\n")
    assert "Ahmed" not in str(caught.value)


# --------------------------------------------------------------------------- phone regions (#228)

UK = "ring me on 020 7946 0958 tomorrow"


def test_phone_regions_default_to_tunisia_and_france(tmp_path: Path) -> None:
    assert load_config(None).detection.phone_regions == ["TN", "FR"]
    default = build(_load(tmp_path, DISABLED)).profiles["default"]
    assert default.anonymize(UK).text == UK  # a UK national format is not read by default
    assert default.anonymize("le 22 123 456 ou le 06 12 34 56 78").text == "le PHONE_1 ou le PHONE_2"


def test_a_region_added_reads_its_national_format(tmp_path: Path) -> None:
    text = DISABLED + "  phone_regions: [TN, FR, GB]\n"
    config = _load(tmp_path, text)
    assert config.detection.phone_regions == ["TN", "FR", "GB"]
    nona = build(config).profiles["default"]
    assert nona.anonymize(UK).text == "ring me on PHONE_1 tomorrow"
    assert nona.anonymize("le 22 123 456").text == "le PHONE_1"


def test_the_regions_listed_replace_the_default(tmp_path: Path) -> None:
    nona = build(_load(tmp_path, DISABLED + "  phone_regions: [GB]\n")).profiles["default"]
    assert nona.anonymize("le 22 123 456").text == "le 22 123 456"
    assert nona.anonymize("le +216 22 123 456").text == "le PHONE_1"  # international: whatever the regions


@pytest.mark.parametrize(
    "value",
    [
        "[]",
        "[tn]",
        "[XX]",
        "[TN, TN]",
        "TN",
        "[TN, 33]",
        "[Sami Trabelsi]",
        "[TN, FR, GB, US, DE, ES, IT, MA, DZ]",  # nine
    ],
)
def test_bad_phone_regions(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, f"detection:\n  phone_regions: {value}\n")
    assert "detection.phone_regions" in str(caught.value)
    assert "Trabelsi" not in str(caught.value)


def test_norway_needs_quotes_and_the_error_says_so(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match='"NO"'):
        _load(tmp_path, "detection:\n  phone_regions: [NO]\n")
    assert _load(tmp_path, 'detection:\n  phone_regions: ["NO"]\n').detection.phone_regions == ["NO"]


def test_another_yaml_boolean_gets_the_plain_message(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "detection:\n  phone_regions: [yes, TN]\n")
    assert "Norway" not in str(caught.value)
    assert "two capital letters" in str(caught.value)


def test_the_double_zero_prefix_needs_a_region_that_dials_with_it(tmp_path: Path) -> None:
    """Documented in 02 §5: `+216…` whatever the regions, `00216…` not with `[US]` alone."""
    text = "le 00216 22 123 456 ou le +216 22 123 457"
    us = build(_load(tmp_path, DISABLED + "  phone_regions: [US]\n")).profiles["default"]
    assert us.anonymize(text).text == "le 00216 22 123 456 ou le PHONE_1"
    gb = build(_load(tmp_path, DISABLED + "  phone_regions: [GB]\n")).profiles["default"]
    assert gb.anonymize(text).text == "le PHONE_1 ou le PHONE_2"


def test_an_empty_phone_regions_key_is_the_default(tmp_path: Path) -> None:
    assert _load(tmp_path, "detection:\n  phone_regions:\n").detection.phone_regions == ["TN", "FR"]
