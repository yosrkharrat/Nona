"""The marker gate in `tests/conftest.py`: `model` and `e2e` tests run only when `-m` names them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from tests.conftest import pytest_collection_modifyitems


class _Item:
    def __init__(self, name: str, marker: str | None) -> None:
        self.name = name
        self._marker = marker

    def get_closest_marker(self, name: str) -> object | None:
        return object() if name == self._marker else None


def _run(expr: str) -> tuple[list[str], list[str]]:
    """(names kept, names reported as deselected) for the marker expression `expr`."""
    deselected: list[str] = []
    hook = SimpleNamespace(pytest_deselected=lambda items: deselected.extend(i.name for i in items))
    config = SimpleNamespace(getoption=lambda name: expr if name == "markexpr" else None, hook=hook)
    items = [_Item("plain", None), _Item("e2e", "e2e"), _Item("model", "model")]
    pytest_collection_modifyitems(cast(pytest.Config, config), cast(Any, items))
    return [i.name for i in items], deselected


def kept(expr: str) -> list[str]:
    return _run(expr)[0]


def test_e2e_runs_only_when_named() -> None:
    assert kept("") == ["plain"]
    assert kept("not slow") == ["plain"]
    assert kept("e2e") == ["plain", "e2e"]
    assert kept("model") == ["plain", "model"]
    # "not e2e" names the marker, so the hook keeps the item and pytest's own -m then deselects it:
    assert kept("not e2e") == ["plain", "e2e"]
    # names are whole words: another marker that merely contains "e2e" or "model" doesn't open the gate
    assert kept("e2e_smoke or nomodel") == ["plain"]


def test_dropped_items_are_reported_as_deselected() -> None:
    assert _run("")[1] == ["e2e", "model"]
    assert _run("e2e")[1] == ["model"]
    assert _run("model")[1] == ["e2e"]
    assert _run("e2e or model")[1] == []
