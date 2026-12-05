"""Suite-wide pytest hooks."""

from __future__ import annotations

import re

import pytest

# Markers that run only when the marker expression names them.
_OPT_IN = ("model", "e2e", "llmguard")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Real-model tests (`model`) and end-to-end tests (`e2e`) run only when the marker expression names them.

    `model` tests load ~1.2 GB and switch the process offline for good (ADR-0008); `e2e` tests need a running
    upstream (Ollama) and start real servers (tests/e2e/README.md); `llmguard` tests start the LLM Guard
    worker, which loads its own model stack (bench/llmguard/README.md).
    So no other selection, such as `-m "not e2e"` or `-m "not model"`, may pull the other kind in by accident.
    """
    named = set(re.findall(r"\w+", config.getoption("markexpr") or ""))
    off = [name for name in _OPT_IN if name not in named]
    kept, dropped = [], []
    for item in items:
        (dropped if any(item.get_closest_marker(name) for name in off) else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
