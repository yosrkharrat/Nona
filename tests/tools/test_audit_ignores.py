"""The advisories the `Dependency audit` job ignores (`.github/workflows/ci.yml`): each is listed here with
the package and the release that fixes it, and has its reason written next to it in the workflow.

Two things end an ignore: `uv.lock` pins the fixed release, or the pin its reason rests on moves (a new
`gliner` may allow the fixed `transformers`). Either fails here until someone reads the reason again.
Nothing here notices a new release of that pin by itself: #236 stays open for that."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
CI = WORKFLOWS / "ci.yml"

# advisory → (package, first release with the fix, the locked pins its reason rests on)
IGNORED = {"CVE-2026-145808": ("transformers", (5, 25, 0), {"gliner": (0, 2, 30)})}


def _ignored(script: str) -> list[str]:
    """The ids after `--ignore-vuln` in a step's commands, as the shell gets them: lines folded, any spacing."""
    words = script.split()
    after = [words[i + 1] for i, w in enumerate(words[:-1]) if w == "--ignore-vuln"]
    joined = [w.split("=", 1)[1] for w in words if w.startswith("--ignore-vuln=")]
    return [w.strip("\"'") for w in after + joined]


def _ignored_in_workflows() -> list[str]:
    found: list[str] = []
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        for job in jobs.values():
            for step in job.get("steps", []):
                found += _ignored(str(step.get("run", "")))
    return found


def _locked(package: str) -> tuple[int, ...]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (version,) = {p["version"] for p in lock["package"] if p["name"] == package}
    return tuple(int(part) for part in version.split("+")[0].split("."))


def test_the_workflows_ignore_exactly_the_advisories_listed_here() -> None:
    assert sorted(_ignored_in_workflows()) == sorted(IGNORED)


def test_an_ignore_is_read_however_the_command_is_laid_out() -> None:
    assert _ignored("pip-audit -r x.txt\n  --ignore-vuln\n  GHSA-aaaa-bbbb-cccc") == ["GHSA-aaaa-bbbb-cccc"]
    assert _ignored("pip-audit --ignore-vuln  CVE-1 --ignore-vuln='CVE-2'") == ["CVE-1", "CVE-2"]
    assert _ignored("pip-audit --strict -r x.txt") == []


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
