"""`nona.yaml` (02 §5): read, validated strictly, and turned into ready `Nona` instances (#114).

Read only from a file named on purpose (`--config`, `Nona.from_config(path)`), never from the working
directory on its own, so a stray file can't turn the model off or change the upstream. Validation is strict
because a mistake here can unmask data:

- an unknown key is an error, so a typo (`denylst:`) can't silently drop a list;
- a key repeated in one mapping is an error (YAML keeps the last one without a word);
- values are checked as written: `ner: off` is YAML's `False`, not `disabled`, and `port: "8787"` a string;
- keys 02 §5 documents for features not built yet (`custom_recognizers`, the fail-open `on_detector_error`,
  `log_bodies`, narrowing `languages`, another `ner_model`) accept only what Nona does today, and say so
  otherwise. `sessions:` is checked and has no effect: stateful mode needs `X-Nona-Session` (v0.2).

Error messages name the key and its line, never a value: an allowlist or denylist term can be personal data.

`build` loads the NER model once under `detection.ner: required` (the default) and gives one `Nona` per policy
profile, sharing the recognizers and one detection cache. A missing extra or unpulled weights raise
`ModelError`, whatever `on_detector_error` says (ADR-0003, #109).
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_origin

import yaml
from phonenumbers import SUPPORTED_REGIONS
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from nona.core.cache import DetectionCache
from nona.core.pipeline import Nona
from nona.core.pseudonymize import DEFAULT_POLICIES, Policy
from nona.core.recognizers import Recognizer, default_recognizers
from nona.core.recognizers.phone import DEFAULT_REGIONS
from nona.core.types import EntityType
from nona.models import GLINER
from nona.proxy.settings import ProxySettings

LANGUAGES = ("fr", "en", "ar", "aeb")  # aeb = Tunisian Arabic (ISO 639-3)
PROFILE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # a profile name arrives in a header (`X-Nona-Policy`)
URL = re.compile(r"https?://[^\s/]+(?:/\S*)?")
_ENTITY_TYPES = frozenset(t.value for t in EntityType)
_LATER = "not supported in this version"
MAX_PHONE_REGIONS = 8  # each one is another pass over every message

PolicyName = Literal["pseudonymize", "redact", "keep"]


class ConfigError(ValueError):
    """The config can't be used. The message names the key (and line), never a value."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _empty_sections(cls, data: Any) -> Any:
        """A section, list or mapping left empty (`sessions:` with its lines commented out) is YAML's null:
        the defaults. Not a scalar: `ner:` left empty stays an error."""
        if not isinstance(data, dict):
            return data
        items: dict[Any, Any] = data  # pyright: ignore[reportUnknownVariableType]
        return {k: v for k, v in items.items() if not (v is None and k in _containers(cls))}


def _containers(model: type[BaseModel]) -> frozenset[str]:
    """The fields of `model` holding a section, a list or a mapping."""
    names: set[str] = set()
    for name, info in model.model_fields.items():
        kind = get_origin(info.annotation) or info.annotation
        if kind in (list, dict) or (isinstance(kind, type) and issubclass(kind, BaseModel)):
            names.add(name)
    return frozenset(names)


def _url(value: str | None) -> str | None:
    if value is not None and not URL.fullmatch(value):
        raise ValueError("must be an http:// or https:// URL")
    return value


class Upstream(_Strict):
    base_url: str = "https://api.openai.com/v1"
    timeout_s: float = Field(default=120.0, gt=0)

    _check_url = field_validator("base_url")(_url)


class Server(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(default=8787, ge=1, le=65535)
    inspection_api: bool = True


class Detection(_Strict):
    languages: list[str] = Field(default_factory=lambda: list(LANGUAGES))
    ner: Literal["required", "disabled"] = "required"
    ner_model: str = GLINER.repo
    # at least the threshold the model uses after a name cue (`NerRecognizer.cued_threshold`, 0.2)
    ner_threshold: float = Field(default=0.5, ge=0.2, le=1.0)
    detector_timeout_ms: int = Field(default=2000, gt=0)
    custom_recognizers: list[Any] = Field(default_factory=list[Any])
    allowlist: list[str] = Field(default_factory=list[str])
    denylist: list[str] = Field(default_factory=list[str])
    # The countries whose national phone formats are read (`22 123 456`, `06 12 34 56 78`). A number written
    # `+216…` is found whatever they are; `00216…` only when one of them dials abroad with 00, as both
    # defaults do. Each one is another pass over the message, and makes more digit runs read as a phone. Only
    # the default is measured and tested against the glued-value cases (02 §5, #228).
    phone_regions: list[str] = Field(default_factory=lambda: list(DEFAULT_REGIONS))

    @field_validator("phone_regions", mode="before")
    @classmethod
    def _known_regions(cls, value: Any) -> Any:
        """Checked before the strict types, to say what is wrong without repeating the values."""
        if not isinstance(value, list):
            raise ValueError("a list of region codes, such as [TN, FR]")
        regions: list[Any] = value  # pyright: ignore[reportUnknownVariableType]
        if any(region is False for region in regions):
            raise ValueError('write Norway\'s code in quotes, "NO": YAML reads a bare NO as false')
        if not 1 <= len(regions) <= MAX_PHONE_REGIONS:
            raise ValueError(f"1 to {MAX_PHONE_REGIONS} region codes")
        if any(not isinstance(r, str) or r not in SUPPORTED_REGIONS for r in regions):
            raise ValueError(
                "region codes are two capital letters that libphonenumber knows, such as TN or GB"
            )
        if len(set(regions)) != len(regions):
            raise ValueError("each region code once")
        return regions

    @field_validator("languages")
    @classmethod
    def _every_language(cls, value: list[str]) -> list[str]:
        if sorted(value) != sorted(LANGUAGES):
            raise ValueError(f"narrowing the languages is {_LATER}: every language is always detected")
        return value

    @field_validator("ner_model")
    @classmethod
    def _pinned_model(cls, value: str) -> str:
        if value != GLINER.repo:
            raise ValueError(f"another model is {_LATER}: only {GLINER.repo} is pinned (ADR-0008)")
        return value

    @field_validator("custom_recognizers")
    @classmethod
    def _no_custom(cls, value: list[Any]) -> list[Any]:
        if value:
            raise ValueError(f"custom recognizers are {_LATER} (FR-4)")
        return value


class Logging(_Strict):
    level: Literal["debug", "info", "warning", "error"] = "info"
    log_bodies: bool = False

    @field_validator("log_bodies")
    @classmethod
    def _no_bodies(cls, value: bool) -> bool:
        if value:
            raise ValueError(f"logging bodies is {_LATER}")
        return value


class Observability(_Strict):
    metrics: bool = True
    otlp_endpoint: str | None = None
    sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)

    _check_url = field_validator("otlp_endpoint")(_url)


class Sessions(_Strict):
    """Stateful mode (ADR-0006, v0.2): checked, no effect yet."""

    backend: Literal["memory", "redis"] = "memory"
    redis_url: str | None = None
    ttl_sliding_s: int = Field(default=3600, gt=0)
    ttl_absolute_s: int = Field(default=86400, gt=0)


class NonaConfig(_Strict):
    upstream: Upstream = Upstream()
    server: Server = Server()
    detection: Detection = Detection()
    # profile name → entity type → policy; merged over the defaults (`CARD: redact`, `ORGANIZATION: keep`)
    policies: dict[str, dict[str, PolicyName]] = Field(default_factory=dict[str, dict[str, PolicyName]])
    on_detector_error: str = "reject"
    on_image: Literal["reject", "passthrough"] = (
        "reject"  # image parts (02 §1); passthrough sends them unscanned
    )
    logging: Logging = Logging()
    observability: Observability = Observability()
    sessions: Sessions = Sessions()

    @field_validator("policies")
    @classmethod
    def _known_names(cls, value: dict[str, dict[str, PolicyName]]) -> dict[str, dict[str, PolicyName]]:
        for name, profile in value.items():
            if not PROFILE_NAME.fullmatch(name):
                raise ValueError("a profile name is 1 to 64 letters, digits, '_' or '-'")
            unknown = sorted(t for t in profile if t not in _ENTITY_TYPES)
            if unknown:
                raise ValueError(f"unknown entity type; known: {sorted(_ENTITY_TYPES)}")  # it may be a name
        return value

    @field_validator("on_detector_error")
    @classmethod
    def _fail_closed(cls, value: str) -> str:
        if value != "reject":
            raise ValueError(f"anything but `reject` (fail closed, ADR-0003) is {_LATER}")
        return value


class _Loader(yaml.SafeLoader):
    """`yaml.SafeLoader` that refuses a key repeated in one mapping."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen: set[tuple[str, str]] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge" or not isinstance(key_node, yaml.ScalarNode):
                continue
            key = (key_node.tag, key_node.value)  # as written: `1` and `true` are equal in Python, not here
            if key in seen:
                # named only if it is one of the config's own: a list written as a mapping makes terms keys
                shown = f" {key_node.value}" if key_node.value in _NAMED else ""
                raise ConfigError(f"duplicate key{shown} at line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _where(error: yaml.YAMLError) -> str:
    """A YAML error's kind and line. Not PyYAML's message: it quotes the file (a snippet, a tag, an alias)."""
    if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
        return f"{type(error).__name__} at line {error.problem_mark.line + 1}"
    return type(error).__name__


def _field_names(model: type[BaseModel]) -> set[str]:
    names = set(model.model_fields)
    for info in model.model_fields.values():
        if isinstance(info.annotation, type) and issubclass(info.annotation, BaseModel):
            names |= _field_names(info.annotation)
    return names


# What an error may name: the config's own keys, entity types, and an index into one of its lists. Anything
# else may be data: a list written without its dashes turns its terms (names, numbers) into keys.
_NAMED = frozenset(_field_names(NonaConfig) | _ENTITY_TYPES | {"default", "[key]"})
_LISTS = frozenset({"languages", "custom_recognizers", "allowlist", "denylist", "phone_regions"})


def _path(loc: tuple[int | str, ...]) -> str:
    """An error's key path, with `?` for each part it may not name."""
    parts = [
        str(p) if (p in _NAMED if isinstance(p, str) else i > 0 and loc[i - 1] in _LISTS) else "?"
        for i, p in enumerate(loc)
    ]
    return ".".join(parts) or "config"


def load_config(path: Path | None) -> NonaConfig:
    """The config in `path`, or the defaults when `path` is `None`. Any problem is a `ConfigError`."""
    if path is None:
        return NonaConfig()
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"can't read the config file {path}: {reason}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{path}: not UTF-8") from None
    try:
        data = yaml.load(text, Loader=_Loader)  # noqa: S506 - _Loader is a SafeLoader
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML ({_where(exc)})") from None
    except (ValueError, TypeError, RecursionError) as exc:  # PyYAML's constructors (`2024-02-30`), nesting
        raise ConfigError(f"{path}: not valid YAML ({type(exc).__name__})") from None
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the config must be a mapping of keys (upstream:, detection:, ...)")
    try:
        return NonaConfig.model_validate(data)
    except ValidationError as exc:
        problems = [f"{_path(error['loc'])}: {error['msg']}" for error in exc.errors()]
        raise ConfigError(f"{path}: invalid config: " + "; ".join(problems)) from None


def check_serving(config: NonaConfig) -> None:
    """What only `nona serve` needs, checked before the model loads: the OTLP exporter when spans are sent
    somewhere (`nona scan` and `Nona.from_config` send none)."""
    if config.observability.otlp_endpoint is not None and not _has_otlp():
        raise ConfigError(
            "observability.otlp_endpoint is set but the OTLP exporter is missing: install the `otlp` extra"
        )


def _has_otlp() -> bool:
    """Whether the `otlp` extra is installed, without importing it."""
    try:
        return importlib.util.find_spec("opentelemetry.exporter.otlp.proto.http") is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True)
class Loaded:
    """A config made ready: one `Nona` per policy profile (`default` always), and what the proxy needs."""

    config: NonaConfig
    profiles: dict[str, Nona]
    ner: bool
    settings: ProxySettings
    source: Path | None


def build(config: NonaConfig, source: Path | None = None) -> Loaded:
    """Loads the NER model under `detection.ner: required` (`ModelError` if it can't) and builds every
    profile. `source` is the file the config came from, for the startup log."""
    detection = config.detection
    recognizers: list[Recognizer] = default_recognizers(detection.phone_regions)
    ner = detection.ner == "required"
    if ner:
        from nona.core.recognizers import NerRecognizer
        from nona.models import load_ner_model

        recognizers.append(NerRecognizer(load_ner_model(), threshold=detection.ner_threshold))
    cache = DetectionCache()
    profiles: dict[str, Nona] = {}
    for name in dict.fromkeys(["default", *config.policies]):
        chosen = {EntityType(t): Policy(p) for t, p in config.policies.get(name, {}).items()}
        try:
            profiles[name] = Nona(
                recognizers,
                policies={**DEFAULT_POLICIES, **chosen},
                allowlist=detection.allowlist,
                denylist=detection.denylist,
                cache=cache,
            )
        except ValueError:  # Nona's message lists the terms: they may be personal data
            raise ConfigError("detection.allowlist and detection.denylist share a term") from None
    settings = ProxySettings(
        upstream_base_url=config.upstream.base_url,
        upstream_timeout_s=config.upstream.timeout_s,
        detector_timeout_ms=detection.detector_timeout_ms,
        inspection_api=config.server.inspection_api,
        log_level=config.logging.level,
        metrics=config.observability.metrics,
        otlp_endpoint=config.observability.otlp_endpoint,
        sample_ratio=config.observability.sample_ratio,
        on_image=config.on_image,
    )
    return Loaded(config, profiles, ner, settings, source)
