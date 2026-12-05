"""The Presidio baselines' configuration, testable without the `bench` group (#145)."""

from __future__ import annotations

import re

import pytest

from nona.bench.systems import SYSTEMS, BenchError, Builds
from nona.bench.systems.presidio import RIB_PATTERN, missing_group


@pytest.mark.parametrize(
    "text",
    ["54562007404120104674", "54 562 0074041201046 74", "54-562-0074041201046-74"],
)
def test_the_rib_pattern_finds_a_tunisian_rib(text: str) -> None:
    assert re.fullmatch(RIB_PATTERN, text)
    assert re.search(RIB_PATTERN, f"RIB : {text}.").group(0) == text  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "text",
    ["5456200740412010467", "545620074041201046741", "+216 30 650 988", "TN59 1000 6035 1835 9847 8831"],
)
def test_the_rib_pattern_wants_exactly_twenty_digits(text: str) -> None:
    assert re.search(RIB_PATTERN, text) is None


def test_both_baselines_are_registered() -> None:
    assert {"presidio", "presidio-fr"} <= set(SYSTEMS)


@pytest.mark.parametrize("name", ["presidio", "presidio-fr"])
def test_without_the_group_a_baseline_says_how_to_install_it(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nona.bench.systems.presidio.missing_group", lambda: "presidio_analyzer")
    with pytest.raises(BenchError) as raised:
        SYSTEMS[name](Builds())
    assert "uv sync --group bench" in str(raised.value)
    assert "extras you already use" in str(raised.value)  # uv sync is exact: it would remove them


def test_missing_group_names_a_module_or_nothing() -> None:
    assert missing_group() in (
        None,
        "presidio_analyzer",
        "presidio_anonymizer",
        "en_core_web_lg",
        "fr_core_news_lg",
    )
