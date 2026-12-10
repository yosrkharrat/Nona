"""The release workflow's `verify` job (S8 spec §5.3): is this tag a release we may build?

A release is cut by a maintainer pushing `vX.Y.Z` (ADR-0007, amended). Before anything is built, the tag must:
- be `v` + `project.version` from `pyproject.toml`;
- have a `## [X.Y.Z]` heading in `CHANGELOG.md` (the GitHub release notes link to the file as tagged: nothing
  here parses Markdown);
- point at a commit on `main` (`git merge-base --is-ancestor <tag> origin/main`), so nothing off `main`, such
  as a branch someone pushed, can be built and signed as a release.

    python tools/release_check.py --tag v0.1.0   # prints the version, or exits 1 with the reason
    python tools/release_check.py --rehearsal    # tag = v + version; the changelog heading if CHANGELOG.md
                                                 # exists; no main check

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
# A line that starts the version's section: `## [X.Y.Z]`, then anything (a date, an en dash, `[YANKED]`).
_HEADING = "## [{version}]"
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


def has_section(changelog: Path, version: str) -> None:
    """CHANGELOG.md has a line starting with `## [version]`; raises otherwise."""
    try:
        lines = changelog.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReleaseError(f"can't read {changelog}: {exc}") from None
    if not any(line.startswith(_HEADING.format(version=version)) for line in lines):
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
        has_section(changelog, version)
    if on_main is False:
        raise ReleaseError(f"tag {tag} is not on main: only a commit reachable from origin/main is released")
    return version


def tag_on_main(tag: str, repo: Path = ROOT) -> bool:
    """The tagged commit is reachable from `origin/main` (the workflow fetches both). A tag git can't resolve
    is an error, not a "no"."""
    result = subprocess.run(  # noqa: S603 - fixed argv; the `refs/tags/` prefix keeps the tag from reading as an option
        ["git", "merge-base", "--is-ancestor", f"refs/tags/{tag}^{{commit}}", "refs/remotes/origin/main"],  # noqa: S607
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
    what.add_argument("--rehearsal", action="store_true", help="check the version, and the changelog if any")
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    args = parser.parse_args(argv)
    tag: str | None = args.tag
    try:
        if tag is None:
            version = project_version(args.pyproject)
            changelog = args.changelog if args.changelog.is_file() else None
            print(check(f"v{version}", args.pyproject, changelog, on_main=None))
        else:
            print(check(tag, args.pyproject, args.changelog, on_main=tag_on_main(tag)))
    except (ReleaseError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
