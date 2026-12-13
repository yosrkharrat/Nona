"""The workflows, read as data (S8 spec §5.3, ADR-0007): pinned actions everywhere; in release.yml no caches,
one approval before every public write, and nothing that publishes outside a `v*` tag push."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
RELEASE = WORKFLOWS / "release.yml"
PUBLISH = "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
WRITES = {"id-token", "packages", "attestations", "contents"}


def _load(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # YAML 1.1 reads the `on:` key as True
    return data


def _steps(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def _writes(job: dict[str, Any]) -> set[str]:
    return {scope for scope, level in (job.get("permissions") or {}).items() if level == "write"}


@pytest.fixture(scope="module")
def release() -> dict[str, Any]:
    return _load(RELEASE)


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_actions_pinned_by_sha_and_read_only_by_default(path: Path) -> None:
    workflow = _load(path)
    assert workflow["permissions"] == {"contents": "read"}
    for step in _steps(workflow):
        if "uses" in step:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


def test_triggers(release: dict[str, Any]) -> None:
    on = release["on"]
    assert on["push"] == {"tags": ["v*"]}
    assert set(on["pull_request"]["paths"]) == {
        ".github/workflows/release.yml",
        "tools/release_check.py",
        "CHANGELOG.md",
    }
    assert "workflow_dispatch" in on


def test_no_caches(release: dict[str, Any]) -> None:
    for step in _steps(release):
        uses = step.get("uses", "")
        assert not uses.startswith("actions/cache"), uses
        if uses.startswith("astral-sh/setup-uv"):
            assert step["with"]["enable-cache"] is False
        if uses.startswith("actions/checkout"):
            assert step["with"]["persist-credentials"] is False
        assert "cache-from" not in step.get("run", "")
        assert "cache-to" not in step.get("run", "")


def test_job_order(release: dict[str, Any]) -> None:
    needs = {name: set(job.get("needs", [])) for name, job in release["jobs"].items()}
    assert needs == {
        "verify": set(),
        "dist": {"verify"},
        "image": {"verify"},
        "manifest": {"verify", "dist", "image"},
        "pypi": {"verify", "dist", "manifest"},
        "release": {"verify", "dist", "manifest", "pypi"},
    }


def test_publishing_jobs_only_on_a_tag_push(release: dict[str, Any]) -> None:
    for name, job in release["jobs"].items():
        if name == "image":
            continue
        if _writes(job) & WRITES:
            assert job.get("if") == PUBLISH, name


def test_image_pushes_only_on_a_tag_push(release: dict[str, Any]) -> None:
    image = release["jobs"]["image"]
    assert _writes(image) == {"packages"}
    for step in image["steps"]:
        run = step.get("run", "")
        if "docker login" in run or "push=true" in run:
            assert step.get("if") == PUBLISH, step.get("name")


def test_one_approval_gate_then_pypi(release: dict[str, Any]) -> None:
    jobs = release["jobs"]
    assert jobs["manifest"]["environment"] == "release"
    assert jobs["pypi"]["environment"]["name"] == "pypi"
    assert _writes(jobs["pypi"]) == {"id-token"}
    assert _writes(jobs["release"]) == {"contents"}
    assert "environment" not in jobs["release"]
    assert not _writes(jobs["verify"])
    assert not _writes(jobs["dist"])


def test_nothing_signs_or_attests_before_the_gate(release: dict[str, Any]) -> None:
    for name in ("verify", "dist", "image"):
        for step in release["jobs"][name]["steps"]:
            text = f"{step.get('uses', '')} {step.get('run', '')}"
            for word in ("cosign", "attest", "pypi-publish", "gh release"):
                assert word not in text, (name, word)


def test_manifest_creates_the_sbom_folder_before_syft(release: dict[str, Any]) -> None:
    """sbom-action writes its output file without creating folders; this job has none of its own."""
    steps = release["jobs"]["manifest"]["steps"]
    syft = next(i for i, s in enumerate(steps) if s.get("uses", "").startswith("anchore/sbom-action"))
    assert any("mkdir -p sbom" in s.get("run", "") for s in steps[:syft])


def test_pypi_upload_can_be_rerun_after_a_partial_upload(release: dict[str, Any]) -> None:
    """A re-run after the wheel went up but the sdist didn't must not fail on "File already exists"."""
    publish = next(s for s in release["jobs"]["pypi"]["steps"] if "pypi-publish" in s.get("uses", ""))
    assert publish["with"]["skip-existing"] is True


def test_release_notes_link_the_changelog_at_the_tag(release: dict[str, Any]) -> None:
    """Fixed notes pointing at CHANGELOG.md as tagged: nothing parsed, not a list of every PR merged."""
    import shlex

    run = next(
        s["run"] for s in release["jobs"]["release"]["steps"] if "gh release create" in s.get("run", "")
    )
    argv = shlex.split(run.replace("\\\n", " "))
    assert not {"-F", "--notes-file", "--generate-notes"} & set(argv)
    notes = argv[argv.index("--notes") + 1]
    assert "blob/$GITHUB_REF_NAME/CHANGELOG.md" in notes


def test_release_attaches_the_dist_provenance_bundle(release: dict[str, Any]) -> None:
    """Scorecard's Signed-Releases counts `*.intoto.jsonl` among a release's files (#191): the wheel and sdist
    attestation goes there as one bundle, and never to PyPI."""
    jobs = release["jobs"]
    manifest = jobs["manifest"]["steps"]
    attest = next(i for i, s in enumerate(manifest) if s.get("id") == "dist-provenance")
    assert manifest[attest]["uses"].startswith("actions/attest-build-provenance@")
    assert manifest[attest]["with"] == {"subject-path": "dist/*"}
    copy = next(s for s in manifest[attest + 1 :] if "intoto.jsonl" in s.get("run", ""))
    assert copy["env"]["BUNDLE"] == "${{ steps.dist-provenance.outputs.bundle-path }}"
    assert 'provenance/nona-proxy-$VERSION.intoto.jsonl"' in copy["run"]
    uploads = [s["with"] for s in manifest if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert {"name": "provenance", "path": "provenance/", "if-no-files-found": "error"} in uploads

    def downloads(job: str) -> list[str]:
        return [
            s["with"].get("name") or s["with"]["pattern"]
            for s in jobs[job]["steps"]
            if s.get("uses", "").startswith("actions/download-artifact@")
        ]

    assert downloads("pypi") == ["dist"]
    assert "provenance" in downloads("release")
    create = next(s["run"] for s in jobs["release"]["steps"] if "gh release create" in s.get("run", ""))
    assert create.rstrip().endswith("dist/* sbom/* provenance/*")


def test_ci_checks_the_changelog_heading_on_every_pr() -> None:
    """A release PR that bumps the version without a changelog heading goes red in its own PR."""
    lint = _load(WORKFLOWS / "ci.yml")["jobs"]["lint"]
    assert any("tools/release_check.py --rehearsal" in s.get("run", "") for s in lint["steps"])


def test_scorecard_publishes_with_job_level_writes_only() -> None:
    """Scorecard (S8 spec §5.5): read-only by default, the two writes it needs on its job, results published
    for the badge and uploaded to code scanning."""
    scorecard = _load(WORKFLOWS / "scorecard.yml")
    on = scorecard["on"]
    assert on["push"] == {"branches": ["main"]}
    assert "schedule" in on
    assert "branch_protection_rule" in on
    (job,) = scorecard["jobs"].values()
    assert job["permissions"] == {"contents": "read", "security-events": "write", "id-token": "write"}
    analysis = next(s for s in job["steps"] if s.get("uses", "").startswith("ossf/scorecard-action"))
    assert analysis["with"]["publish_results"] is True
    assert any(s.get("uses", "").startswith("github/codeql-action/upload-sarif") for s in job["steps"])
    checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False


def test_readme_shows_the_scorecard_badge() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://api.scorecard.dev/projects/github.com/yosrkharrat/Nona/badge" in readme


def test_scorecard_job_meets_the_publishing_restrictions() -> None:
    """api.scorecard.dev rejects results from a job with `run` steps, env, containers or unapproved actions,
    and takes the default branch only; a rejected publish must fail the run, not just warn."""
    scorecard = _load(WORKFLOWS / "scorecard.yml")
    assert "env" not in scorecard
    assert "defaults" not in scorecard
    assert scorecard["concurrency"]["cancel-in-progress"] is True
    (job,) = scorecard["jobs"].values()
    assert job["if"] == "github.event.repository.default_branch == github.ref_name"
    for key in ("env", "defaults", "container", "services"):
        assert key not in job, key
    approved = ("actions/checkout@", "actions/upload-artifact@", "github/codeql-action/upload-sarif@")
    approved += ("ossf/scorecard-action@", "step-security/harden-runner@")
    for step in job["steps"]:
        assert "run" not in step
        assert step["uses"].startswith(approved), step["uses"]
        assert not step["uses"].startswith("actions/cache")
    analysis = next(s for s in job["steps"] if s["uses"].startswith("ossf/scorecard-action"))
    assert analysis["with"]["fail_on_publish_error"] is True
    upload = next(s for s in job["steps"] if s["uses"].startswith("github/codeql-action/upload-sarif"))
    assert upload["if"] == "always()"
