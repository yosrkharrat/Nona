"""The README's "Try it" and "Verify a release" (S8 spec §5.10): what a stranger copies is safe to copy."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
WORKFLOW = "yosrkharrat/Nona/.github/workflows/release.yml"


def _section(title: str) -> str:
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", README, re.MULTILINE | re.DOTALL)
    assert match, title
    return match.group(1)


def _version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_sections_exist() -> None:
    for title in ("Try it", "Verify a release"):
        _section(title)


def test_try_it_publishes_on_localhost_only() -> None:
    text = _section("Try it")
    runs = re.findall(r"docker run[^\n]*", text)
    assert runs
    for run in runs:
        assert "-p 127.0.0.1:8787:8787" in run, run
    assert "pip install" in text
    # --index-url, not --extra-index-url (see the note in pyproject.toml)
    assert "--index-url https://download.pytorch.org/whl/cpu" in text
    assert "deploy/compose/observability" in text


def test_cosign_pins_the_release_workflow_and_tag() -> None:
    text = _section("Verify a release")
    assert "cosign verify" in text
    identity = r"'^https://github\.com/yosrkharrat/Nona/\.github/workflows/release\.yml@refs/tags/v'"
    assert f"--certificate-identity-regexp {identity}" in text
    assert "--certificate-oidc-issuer https://token.actions.githubusercontent.com" in text


def test_attestations_pin_the_signer_workflow_and_tag() -> None:
    """`--repo` alone accepts any workflow in the repository, even one run from a branch."""
    text = _section("Verify a release")
    commands = re.findall(r"gh attestation verify[^\n]*(?:\\\n[^\n]*)*", text)
    assert len(commands) >= 2  # the image and a wheel
    for command in commands:
        assert f"--signer-workflow {WORKFLOW}" in command, command
        assert "--source-ref refs/tags/v" in command, command


def test_versions_in_the_commands_follow_pyproject() -> None:
    """Bumped with the release PR, like compose.yaml's image tag."""
    for text in (_section("Try it"), _section("Verify a release")):
        for version in re.findall(r"nona(?:-proxy)?[:=]{1,2}(\d+\.\d+\.\d+)", text):
            assert version == _version()
