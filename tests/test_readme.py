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


def test_cosign_pins_the_release_workflow_at_this_tag() -> None:
    text = _section("Verify a release")
    assert "cosign verify" in text
    identity = f"https://github.com/{WORKFLOW}@refs/tags/v{_version()}"
    assert f"--certificate-identity {identity}" in text
    assert "--certificate-oidc-issuer https://token.actions.githubusercontent.com" in text


def test_attestations_pin_the_signer_workflow_and_tag() -> None:
    """`--repo` alone accepts any workflow in the repository, even one run from a branch."""
    text = _section("Verify a release")
    commands = re.findall(r"gh attestation verify[^\n]*(?:\\\n[^\n]*)*", text)
    assert len(commands) >= 2  # the image and a wheel
    for command in commands:
        assert f"--signer-workflow {WORKFLOW}" in command, command
        assert "--source-ref refs/tags/v" in command, command


VERSIONED = re.compile(r"nona(?:[-_]proxy)?(?:\[\w+\])?(?:==|:|-)(\d+\.\d+\.\d+)|refs/tags/v(\d+\.\d+\.\d+)")


def test_versions_in_the_commands_follow_pyproject() -> None:
    """Every versioned name (image tag, pip pin, wheel file, tag ref) is bumped with the release PR."""
    for title in ("Try it", "Verify a release"):
        found = [a or b for a, b in VERSIONED.findall(_section(title))]
        assert found, title
        assert set(found) == {_version()}, (title, found)


def test_links_work_on_the_pypi_page() -> None:
    """PyPI renders this README without the repository: the GIF and the new sections use absolute links."""
    assert "](docs/media/demo.gif)" not in README
    for title in ("Try it", "Verify a release"):
        links = re.findall(r"\]\(([^)]+)\)", _section(title))
        assert links, title
        for link in links:
            assert link.startswith("https://"), (title, link)
