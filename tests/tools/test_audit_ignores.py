"""The advisories the `Dependency audit` job ignores (`.github/workflows/ci.yml`): each is listed here with
the package and the release that fixes it, has its reason written next to it in the workflow, and can't
outlive that reason: once `uv.lock` pins the fixed release, the ignore must go."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"

# advisory → (package, first release with the fix)
IGNORED = {"CVE-2026-145808": ("transformers", (5, 25, 0))}


def _ignored_in_ci() -> list[str]:
    return re.findall(r"--ignore-vuln[ =](\S+)", CI.read_text(encoding="utf-8"))


def _locked(package: str) -> tuple[int, ...]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (version,) = {p["version"] for p in lock["package"] if p["name"] == package}
    return tuple(int(part) for part in version.split("+")[0].split("."))


def test_the_audit_ignores_exactly_the_advisories_listed_here() -> None:
    assert sorted(_ignored_in_ci()) == sorted(IGNORED)


def test_each_ignore_has_its_reason_in_a_comment() -> None:
    comments = "\n".join(
        line for line in CI.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith("#")
    )
    for advisory in IGNORED:
        assert advisory in comments, advisory


def test_an_ignored_advisory_still_applies_to_what_is_locked() -> None:
    for advisory, (package, fixed) in IGNORED.items():
        assert _locked(package) < fixed, f"{package} is fixed in uv.lock: drop the ignore of {advisory}"
