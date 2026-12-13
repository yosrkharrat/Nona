"""The fuzz targets (#191) stay in step with the tests they drive and with the workflow that runs them. The
script is read, not imported: importing it would load its Hypothesis profile into this test session."""

from __future__ import annotations

import ast
import re
from importlib import import_module
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "fuzz" / "fuzz_properties.py"


def _targets() -> dict[str, tuple[str, str]]:
    for node in ast.parse(SCRIPT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TARGETS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("no TARGETS in fuzz_properties.py")


def test_each_target_is_a_hypothesis_test() -> None:
    for name, (module, function) in _targets().items():
        test = getattr(import_module(module), function)
        assert callable(test.hypothesis.fuzz_one_input), name


def test_the_workflow_runs_every_target() -> None:
    workflow: dict[str, Any] = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "fuzz.yml").read_text("utf-8")
    )
    assert workflow["jobs"]["fuzz"]["strategy"]["matrix"]["target"] == list(_targets())


def test_scorecard_sees_atheris() -> None:
    """Scorecard's Fuzzing check looks for `import atheris` in a .py file."""
    assert re.search(r"^\s*import atheris\b", SCRIPT.read_text(encoding="utf-8"), re.MULTILINE)
