"""`tools/release_check.py` (S8 spec §5.3, job `verify`): a release tag must match the version, have a
changelog section, and point at a commit on `main`."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.release_check import ReleaseError, check, has_section, main

CHANGELOG = """# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-12

### Added
- The proxy.

## [0.0.1] - 2026-11-14

- Skeleton.
"""


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "nona-proxy"\nversion = "0.1.0"\n', encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(CHANGELOG, encoding="utf-8")
    return pyproject, changelog


def test_good_tag_returns_the_version(repo: tuple[Path, Path]) -> None:
    assert check("v0.1.0", *repo, on_main=True) == "0.1.0"


def test_tag_must_match_the_version(repo: tuple[Path, Path]) -> None:
    with pytest.raises(ReleaseError, match=r"v0\.1\.1.*0\.1\.0"):
        check("v0.1.1", *repo, on_main=True)


def test_tag_needs_the_v(repo: tuple[Path, Path]) -> None:
    with pytest.raises(ReleaseError, match=r"v0\.1\.0"):
        check("0.1.0", *repo, on_main=True)


def test_changelog_section_required(repo: tuple[Path, Path]) -> None:
    pyproject, changelog = repo
    changelog.write_text("# Changelog\n\n## [0.0.1] - 2026-11-14\n", encoding="utf-8")
    with pytest.raises(ReleaseError, match="CHANGELOG"):
        check("v0.1.0", pyproject, changelog, on_main=True)


def test_tag_must_be_on_main(repo: tuple[Path, Path]) -> None:
    with pytest.raises(ReleaseError, match="not on main"):
        check("v0.1.0", *repo, on_main=False)


def test_rehearsal_skips_main_and_changelog(repo: tuple[Path, Path]) -> None:
    pyproject, _ = repo
    assert check("v0.1.0", pyproject, None, on_main=None) == "0.1.0"


@pytest.mark.parametrize(
    "heading",
    [
        "## [0.1.0] - 2026-12-12",
        "## [0.1.0] \u2013 2026-12-12",
        "## [0.1.0] - 2026-12-12 [YANKED]",
        "## [0.1.0]",
    ],
)
def test_any_heading_for_the_version_counts(tmp_path: Path, heading: str) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(f"# Changelog\n\n{heading}\n\n```\n## not a heading\n```\n", encoding="utf-8")
    has_section(changelog, "0.1.0")
    with pytest.raises(ReleaseError, match="no section"):
        has_section(changelog, "0.1.1")


def test_cli_rehearsal_checks_the_changelog_when_there_is_one(
    repo: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """The release PR's rehearsal catches a missing heading before the tag; before any changelog exists
    (workflow PRs), it doesn't ask for one."""
    pyproject, changelog = repo
    args = ["--pyproject", str(pyproject), "--changelog", str(changelog), "--rehearsal"]
    changelog.write_text("# Changelog\n\n## [0.0.1] - 2026-11-14\n- x\n", encoding="utf-8")
    assert main(args) == 1
    assert "no section for 0.1.0" in capsys.readouterr().err
    changelog.unlink()
    assert main(args) == 0


def test_cli_errors_and_rehearsal(
    repo: tuple[Path, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pyproject, changelog = repo
    args = ["--pyproject", str(pyproject), "--changelog", str(changelog)]
    monkeypatch.setattr("tools.release_check.tag_on_main", lambda tag: False)
    assert main([*args, "--tag", "v0.1.0"]) == 1
    err = capsys.readouterr().err
    assert "not on main" in err
    assert "Traceback" not in err

    assert main([*args, "--rehearsal"]) == 0
    assert "0.1.0" in capsys.readouterr().out


def _git(repo: Path, *args: str) -> None:
    """git with its own identity and no signing: CI runners have no global identity."""
    import os
    import subprocess

    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)  # noqa: S603, S607


def test_tag_on_main_with_real_git(tmp_path: Path) -> None:
    """A tag on main's history passes; a tag on a side branch (or a missing tag) doesn't."""
    from tools.release_check import tag_on_main

    _git(tmp_path, "init", "-q", "-b", "main")
    _git(
        tmp_path,
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "a",
    )
    _git(tmp_path, "tag", "-a", "v0.1.0", "-m", "v0.1.0")
    _git(tmp_path, "checkout", "-q", "-b", "side")
    _git(
        tmp_path,
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "b",
    )
    _git(tmp_path, "tag", "v0.1.1")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "main")
    assert tag_on_main("v0.1.0", repo=tmp_path) is True
    assert tag_on_main("v0.1.1", repo=tmp_path) is False
    with pytest.raises(ReleaseError):
        tag_on_main("v9.9.9", repo=tmp_path)
    # A tag named `origin/main` (pushable without admin rights) must not stand in for the remote branch.
    _git(tmp_path, "tag", "origin/main", "side")
    assert tag_on_main("v0.1.1", repo=tmp_path) is False


@pytest.mark.parametrize("version", ["0.2.0rc1", "1.0", "1.0.0.post1", "1.0.0+local", "0.01.0", "01.2.3"])
def test_only_plain_versions_are_released(tmp_path: Path, version: str) -> None:
    """`latest` and the `X.Y` image tag assume a final X.Y.Z release."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
    with pytest.raises(ReleaseError, match=r"X\.Y\.Z"):
        check(f"v{version}", pyproject, None, on_main=None)
