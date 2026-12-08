"""Microsoft Presidio, the baseline Nona is compared with (FR-23, 04 §F). Needs the `bench` group
(`INSTALL_HINT`).

- `presidio`: Presidio as shipped. English spaCy (`en_core_web_lg`), the default recognizers, the default
  anonymizer (each value becomes `<ENTITY_TYPE>`). What most users get from `AnalyzerEngine()`.
- `presidio-fr`: its best reasonable setup for this data. French spaCy (`fr_core_news_lg`) and Presidio's
  French recognizers, plus three additions anyone could make in an afternoon: Tunisia (`TN`) among the phone
  regions, the credit-card recognizer (shipped for English only), and a pattern for the Tunisian RIB (20
  digits). No Tunisian ID card (CIN): Presidio has no recognizer for it, and none is written here.

Both read the whole dataset in one language, without looking at its labels: routing by the gold language
would hand the baseline information that a real deployment doesn't have.

Each turn is anonymized on its own: Presidio keeps no state between calls, so the system is causal
(ADR-0004), and the same value always gets the same `<TYPE>` tag. Systems off the wire: no restoration.

Nothing is downloaded at run time: the spaCy models come with the group, and Presidio's e-mail check reads
the Public Suffix List snapshot bundled with `tldextract`, not the live list it would otherwise fetch and
cache (`_offline_suffixes`), so a rerun scores the same.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from typing import Any

from nona.bench.dataset import Conversation

# A Tunisian RIB: 20 digits, grouped 2-3-13-2 (bank, branch, account, key), separated by nothing, a space or
# a hyphen. The digits around it must not be digits, so a longer number isn't cut into one.
RIB_PATTERN = r"(?<!\d)\d{2}[ -]?\d{3}[ -]?\d{13}[ -]?\d{2}(?!\d)"
RIB_CONTEXT = ["rib", "compte", "virement", "bancaire"]
_MODULES = ("presidio_analyzer", "presidio_anonymizer", "en_core_web_lg", "fr_core_news_lg")
INSTALL_HINT = (
    "the Presidio baselines need the `bench` group: `uv sync --group bench` in a checkout, plus the extras "
    "you already use (such as `--extra ner`): uv sync removes what it isn't asked for"
)


def missing_group() -> str | None:
    """The first module of the `bench` group that isn't installed, or `None`. Checked before Presidio
    loads: `AnalyzerEngine()` would otherwise download a missing spaCy model on its own."""
    for module in _MODULES:
        if importlib.util.find_spec(module) is None:
            return module
    return None


class PresidioSystem:
    def __init__(
        self,
        analyzer: Any,
        anonymizer: Any,
        language: str,
        name: str,
        versions: Mapping[str, str] | None = None,
    ) -> None:
        self._analyzer = analyzer
        self._anonymizer = anonymizer
        self._language = language
        self._name = name
        self._versions = dict(versions or {})

    @property
    def name(self) -> str:
        return self._name

    def versions(self) -> Mapping[str, str]:
        return self._versions

    def payloads(self, conversation: Conversation) -> Sequence[str]:
        return [self._anonymize(turn.text) for turn in conversation.turns]

    def _anonymize(self, text: str) -> str:
        found = self._analyzer.analyze(text=text, language=self._language)
        return str(self._anonymizer.anonymize(text=text, analyzer_results=found).text)


def _versions(analyzer: Any) -> dict[str, str]:
    """Presidio, the spaCy models its engine loaded (read from it, not assumed), `tldextract` (whose bundled
    suffix list the e-mail check reads) and `phonenumbers` (the phone check)."""
    from nona.bench.systems import installed

    engine_models = getattr(analyzer.nlp_engine, "models", None) or []  # a spaCy engine's; others have none
    # As distribution names: en_core_web_lg is installed as en-core-web-lg
    models = [str(m["model_name"]).replace("_", "-") for m in engine_models if "model_name" in m]
    return installed(
        ["presidio-analyzer", "presidio-anonymizer", "spacy", *models, "tldextract", "phonenumbers"]
    )


def _offline_suffixes() -> None:
    """Point `tldextract`'s module-wide extractor, which Presidio's `EmailRecognizer` calls, at its bundled
    snapshot: no download, no cache in `~/.cache`. Process-wide, as the extractor is."""
    import tldextract  # pyright: ignore[reportMissingImports] - Presidio's dependency
    import tldextract.tldextract as module  # pyright: ignore[reportMissingImports]

    module.TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def presidio_default() -> PresidioSystem:
    _offline_suffixes()
    from presidio_analyzer import AnalyzerEngine  # pyright: ignore[reportMissingImports] - `bench` group
    from presidio_anonymizer import AnonymizerEngine  # pyright: ignore[reportMissingImports]

    analyzer = AnalyzerEngine()
    return PresidioSystem(analyzer, AnonymizerEngine(), "en", "presidio", _versions(analyzer))


def presidio_fr() -> PresidioSystem:
    _offline_suffixes()
    from presidio_analyzer import (  # pyright: ignore[reportMissingImports] - `bench` group
        AnalyzerEngine,
        Pattern,
        PatternRecognizer,
    )
    from presidio_analyzer.nlp_engine import NlpEngineProvider  # pyright: ignore[reportMissingImports]
    from presidio_analyzer.predefined_recognizers import (  # pyright: ignore[reportMissingImports]
        CreditCardRecognizer,
        PhoneRecognizer,
    )
    from presidio_anonymizer import AnonymizerEngine  # pyright: ignore[reportMissingImports]

    nlp = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "fr", "model_name": "fr_core_news_lg"}],
        }
    ).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["fr"])
    registry = analyzer.registry
    registry.remove_recognizer("PhoneRecognizer", language="fr")
    regions = (*PhoneRecognizer.DEFAULT_SUPPORTED_REGIONS, "TN")
    registry.add_recognizer(PhoneRecognizer(supported_language="fr", supported_regions=regions))
    registry.add_recognizer(CreditCardRecognizer(supported_language="fr"))
    registry.add_recognizer(
        PatternRecognizer(
            supported_entity="RIB",
            name="TnRibRecognizer",
            supported_language="fr",
            patterns=[Pattern("Tunisian RIB", RIB_PATTERN, 0.5)],
            context=RIB_CONTEXT,
        )
    )
    return PresidioSystem(analyzer, AnonymizerEngine(), "fr", "presidio-fr", _versions(analyzer))
