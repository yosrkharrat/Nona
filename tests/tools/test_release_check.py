"""`tools/release_check.py` (S8 spec §5.3, job `verify`): a release tag must match the version, have a
changelog section, and point at a commit on `main`."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.release_check import ReleaseError, changelog_section, check, main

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


def test_changelog_section_is_only_that_version(repo: tuple[Path, Path]) -> None:
    _, changelog = repo
    assert changelog_section(changelog, "0.1.0") == "### Added\n- The proxy."
    assert changelog_section(changelog, "0.0.1") == "- Skeleton."
    with pytest.raises(ReleaseError):
        changelog_section(changelog, "0.2.0")


def test_cli_notes_and_errors(
    repo: tuple[Path, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pyproject, changelog = repo
    args = ["--pyproject", str(pyproject), "--changelog", str(changelog)]
    assert main([*args, "--version", "0.1.0", "--notes"]) == 0
    assert capsys.readouterr().out.strip() == "### Added\n- The proxy."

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


@pytest.mark.parametrize("version", ["0.2.0rc1", "1.0", "1.0.0.post1", "1.0.0+local", "0.01.0", "01.2.3"])
def test_only_plain_versions_are_released(tmp_path: Path, version: str) -> None:
    """`latest` and the `X.Y` image tag assume a final X.Y.Z release."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
    with pytest.raises(ReleaseError, match=r"X\.Y\.Z"):
        check(f"v{version}", pyproject, None, on_main=None)


def test_section_ends_at_the_next_level_2_heading(repo: tuple[Path, Path]) -> None:
    """Any `## ` line ends a section, whatever follows it (`[YANKED]`, an en dash, `## Notes`)."""
    _, changelog = repo
    changelog.write_text(
        "## [0.2.0] - 2026-12-20\n\n- New.\n\n## [0.1.0] - 2026-12-12 [YANKED]\n\n- Old.\n", encoding="utf-8"
    )
    assert changelog_section(changelog, "0.2.0") == "- New."


@pytest.mark.parametrize(
    "body",
    ["- Config:\n\n```bash\nNONA_NER=1\n```", "- See [docs].\n\n[docs]: https://example.com/docs"],
    ids=["code-fence", "link-reference"],
)
def test_section_refuses_what_it_cannot_cut_safely(repo: tuple[Path, Path], body: str) -> None:
    """Code fences (a `## ` line inside one would end the section) and link references (they'd be cut off from
    the file's bottom) are refused loudly rather than published wrong."""
    _, changelog = repo
    changelog.write_text(f"## [0.1.0] - 2026-12-12\n\n{body}\n", encoding="utf-8")
    with pytest.raises(ReleaseError, match="plain"):
        changelog_section(changelog, "0.1.0")


def test_empty_section_is_an_error(repo: tuple[Path, Path]) -> None:
    pyproject, changelog = repo
    changelog.write_text("## [0.1.0] - 2026-12-12\n\n## [0.0.1] - 2026-11-14\n- x\n", encoding="utf-8")
    with pytest.raises(ReleaseError, match="empty"):
        check("v0.1.0", pyproject, changelog, on_main=True)


@pytest.mark.parametrize(
    "argv",
    [["--version", "0.1.0"], ["--version", ""], ["--tag", "v0.1.0", "--notes"], ["--rehearsal", "--notes"]],
)
def test_cli_rejects_flag_mixups(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    assert "--notes" in capsys.readouterr().err
