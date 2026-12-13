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


def test_each_target_runs_one_input_outside_pytest() -> None:
    """What the fuzzer calls: a test needing a fixture or a parametrize argument would raise here, not only
    on the Linux-only fuzz job."""
    data = bytes(range(256)) * 4
    for name, (module, function) in _targets().items():
        test = getattr(import_module(module), function)
        test.hypothesis.fuzz_one_input(data)  # raises if the property fails, or the test cannot be called
        assert test.hypothesis.fuzz_one_input(b"") is None, name  # too short: never reaches the body


def test_the_workflow_runs_every_target() -> None:
    workflow: dict[str, Any] = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "fuzz.yml").read_text("utf-8")
    )
    assert workflow["jobs"]["fuzz"]["strategy"]["matrix"]["target"] == list(_targets())


def test_scorecard_sees_atheris() -> None:
    """Scorecard's Fuzzing check looks for `import atheris` in a .py file."""
    assert re.search(r"^\s*import atheris\b", SCRIPT.read_text(encoding="utf-8"), re.MULTILINE)
