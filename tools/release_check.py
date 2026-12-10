"""The release workflow's `verify` job (S8 spec §5.3): is this tag a release we may build?

A release is cut by a maintainer pushing `vX.Y.Z` (ADR-0007, amended). Before anything is built, the tag must:
- be `v` + `project.version` from `pyproject.toml`;
- have a `## [X.Y.Z]` section in `CHANGELOG.md` (it becomes the GitHub release notes);
- point at a commit on `main` (`git merge-base --is-ancestor <tag> origin/main`), so nothing off `main`, such
  as a branch someone pushed, can be built and signed as a release.

    python tools/release_check.py --tag v0.1.0        # prints the version, or exits 1 with the reason
    python tools/release_check.py --version 0.1.0 --notes   # prints that version's changelog section
    python tools/release_check.py --rehearsal         # tag = v + version; no main or changelog check

Standard library only: it runs before any environment is set up.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SECTION = re.compile(r"^## \[(?P<version>[^\]]+)\](?: - \S+)?\s*$", re.MULTILINE)
# A section ends at the next level-2 heading, whatever follows `## `. What that rule can't cut safely is
# refused: a code fence (a `## ` line inside it would end the section) and a link reference (Keep a Changelog
# puts them at the bottom of the file, outside any section). CHANGELOG.md is written by hand, plain.
_NEXT_HEADING = re.compile(r"^## ", re.MULTILINE)
_NOT_PLAIN = re.compile(r"^(?:\s*```|\[[^\]\n]+\]: )", re.MULTILINE)
# A final release only (`latest` and the `X.Y` image tag assume one), already in PEP 440 normal form, so the
# tag, the image tags and PyPI's version are the same string.
_PLAIN = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)")


class ReleaseError(Exception):
    """The tag must not be released; the message says why."""


def project_version(pyproject: Path) -> str:
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        version = data["project"]["version"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ReleaseError(f"can't read project.version from {pyproject}: {exc}") from None
    if not isinstance(version, str):
        raise ReleaseError(f"{pyproject}: project.version is not a string")
    return version


def changelog_section(changelog: Path, version: str) -> str:
    """The body of `## [version]`, up to the next `## ` heading, stripped. Refused when empty, or when it
    holds a code fence or a link reference (see `_NOT_PLAIN`)."""
    try:
        text = changelog.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReleaseError(f"can't read {changelog}: {exc}") from None
    for heading in _SECTION.finditer(text):
        if heading["version"] == version:
            end = _NEXT_HEADING.search(text, heading.end())
            body = text[heading.end() : end.start() if end else len(text)].strip()
            if not body:
                raise ReleaseError(
                    f"CHANGELOG.md's section for {version} is empty: it becomes the release notes"
                )
            if _NOT_PLAIN.search(body):
                raise ReleaseError(
                    f"CHANGELOG.md's section for {version} must be plain: no code fences or link references "
                    "(the release notes are cut at the next `## ` line)"
                )
            return body
    raise ReleaseError(f"CHANGELOG.md has no section for {version} (a `## [{version}] - <date>` heading)")


def check(tag: str, pyproject: Path, changelog: Path | None, *, on_main: bool | None) -> str:
    """The version `tag` releases. `changelog=None` and `on_main=None` skip those checks (rehearsal)."""
    version = project_version(pyproject)
    if not _PLAIN.fullmatch(version):
        raise ReleaseError(
            f"version {version} isn't a plain X.Y.Z release (no pre-releases or local versions)"
        )
    if tag != f"v{version}":
        raise ReleaseError(f"tag {tag} doesn't match pyproject.toml's version {version}: expected v{version}")
    if changelog is not None:
        changelog_section(changelog, version)
    if on_main is False:
        raise ReleaseError(f"tag {tag} is not on main: only a commit reachable from origin/main is released")
    return version


def tag_on_main(tag: str, repo: Path = ROOT) -> bool:
    """The tagged commit is reachable from `origin/main` (the workflow fetches both). A tag git can't resolve
    is an error, not a "no"."""
    result = subprocess.run(  # noqa: S603 - fixed argv; the `refs/tags/` prefix keeps the tag from reading as an option
        ["git", "merge-base", "--is-ancestor", f"refs/tags/{tag}^{{commit}}", "origin/main"],  # noqa: S607
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise ReleaseError(f"git merge-base failed: {result.stderr.decode(errors='replace').strip()}")
    return result.returncode == 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--tag", help="the pushed tag, e.g. v0.1.0")
    what.add_argument("--version", help="with --notes: the version whose changelog section to print")
    what.add_argument(
        "--rehearsal", action="store_true", help="check the version only; skip main and changelog"
    )
    parser.add_argument("--notes", action="store_true", help="print the changelog section instead")
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    args = parser.parse_args(argv)
    tag: str | None = args.tag
    version: str | None = args.version
    if args.notes and version is None:
        parser.error("--notes goes with --version, not --tag or --rehearsal")
    if version is not None and not args.notes:
        parser.error("--version only goes with --notes")
    try:
        if version is not None:
            print(changelog_section(args.changelog, version))
        elif args.rehearsal:
            pyproject_version = project_version(args.pyproject)
            print(check(f"v{pyproject_version}", args.pyproject, None, on_main=None))
        elif tag is not None:
            print(check(tag, args.pyproject, args.changelog, on_main=tag_on_main(tag)))
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
