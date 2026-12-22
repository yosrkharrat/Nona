"""The advisories the `Dependency audit` job ignores (`.github/workflows/ci.yml`): each is listed here with
the package and the release that fixes it, and has its reason written next to it in the workflow.

Two things end an ignore: `uv.lock` pins the fixed release, or the pin its reason rests on moves (a new
`gliner` may allow the fixed `transformers`). Either fails here until someone reads the reason again.
Nothing here notices a new release of that pin by itself: #236 stays open for that."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"

# advisory → (package, first release with the fix, the locked pins its reason rests on)
IGNORED = {"CVE-2026-145808": ("transformers", (5, 25, 0), {"gliner": (0, 2, 30)})}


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
    for advisory, (package, fixed, _) in IGNORED.items():
        assert _locked(package) < fixed, f"{package} is fixed in uv.lock: drop the ignore of {advisory}"


def test_the_pins_an_ignore_rests_on_have_not_moved() -> None:
    for advisory, (_, _, rests_on) in IGNORED.items():
        for package, version in rests_on.items():
            assert _locked(package) == version, f"{package} moved: is {advisory} still not fixable?"
