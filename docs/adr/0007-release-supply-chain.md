# ADR-0007: Signed releases and a hardened supply chain

- Status: **Accepted**, amended 2026-12-10 (see *Amendment*)
- Date: 2026-11-20

## Context

People install Nona in the path of all their LLM traffic, specifically to protect personal data. A compromised
release would be worse than no tool: it would see every prompt, and its users would trust it.

This has happened to real Python and CI projects. In December 2024, a GitHub Actions cache poisoning attack led to
malicious `ultralytics` releases on PyPI. In March 2025, the widely used `tj-actions/changed-files` action was
compromised and printed CI secrets to public logs.

Users and companies should be able to check that a wheel or image was built from this repository's source, by its CI, and nothing else.

## Decision

**Releases**
- Commits follow Conventional Commits (already the case). ~~`release-please` opens a release PR with the version bump and `CHANGELOG.md`. Merging it creates the tag and the GitHub release.~~ Replaced by a maintainer-pushed tag: see *Amendment*.
- **PyPI with Trusted Publishing** (OIDC). No PyPI token is ever stored. `pypa/gh-action-pypi-publish` uploads PEP 740 attestations with the files.
- **Container on GHCR**: `ghcr.io/<owner>/nona`, multi-arch (`linux/amd64`, `linux/arm64`), CPU-only, runs as non-root, and has the pinned model baked in (NFR-8).
- **Signed and attested**: the image is signed with cosign (Sigstore, keyless, tied to the workflow identity). Wheels and the image get build-provenance attestations (`actions/attest-build-provenance`, SLSA v1 provenance) and a CycloneDX SBOM (`syft`).
- The README documents how to verify a release: `cosign verify` and `gh attestation verify`.

**CI hardening**
- Every third-party action is pinned by full commit SHA. Dependabot keeps the pins and the `uv.lock` dependencies up to date.
- Default `permissions: contents: read`. ~~The release job alone gets `id-token: write` and `packages: write`.~~ Only the release workflow's publishing jobs get write permissions, each only what it needs, behind one approval (see *Amendment*).
- The release workflow uses no caches, which closes the attack used against `ultralytics`.
- `pip-audit` checks the lockfile for known vulnerabilities on every PR. CodeQL scans the Python code.
- OpenSSF Scorecard runs weekly, and its badge goes in the README.

## Consequences

- ➕ Anyone can check where an artifact came from without trusting the maintainer's laptop.
- ➕ No long-lived secrets exist to steal: PyPI and Sigstore both use short-lived OIDC tokens.
- ➕ The Scorecard badge and the verify instructions show this to users and reviewers.
- ➖ More workflows to maintain, and SHA-pinned actions are harder to read. Dependabot handles the bumps.
- ➖ Baking the model into a multi-arch image makes the build slow. The image is built only on releases, not on every PR.

## Amendment (2026-12-10, S8)

**release-please is dropped; a maintainer pushes the tag.** release-please's release PR, opened with the workflow's
`GITHUB_TOKEN`, triggers no CI, so the protected `main` (required checks, admins included) could never merge it. The
two ways around that both store a long-lived credential: a GitHub App's private key or a fine-grained personal token.
Whoever held either could create a tag on any commit and get a release signed with this workflow's identity, which is
the attack this ADR exists to prevent. Neither fits "no long-lived secrets".

So a release is:

1. A normal PR sets `project.version` and adds a `## [X.Y.Z]` section to `CHANGELOG.md`, written by hand from the
   Conventional Commit log. (The GitHub release notes link to it, as tagged.) It goes through CI and review like any other PR.
2. After the merge, the maintainer pushes the annotated tag `vX.Y.Z`. A tag ruleset on `v*` lets only repository
   admins create, move or delete such tags.
3. `.github/workflows/release.yml` checks the tag first (`tools/release_check.py`): it must be `v` + the version,
   have a `CHANGELOG.md` heading, and point at a commit on `main`. Then it builds the wheels, the sdist and both images,
   pushing the images by digest only.
4. **One approval gates every public write.** The `manifest` job runs in the `release` environment, whose required
   reviewer is the maintainer. After that come the image tags, the cosign signature (Rekor), the provenance and SBOM
   attestations, then PyPI, then the GitHub release.
5. **PyPI goes last**, because it can't be undone: a version can never be uploaded again. A failure before the
   image is tagged is fixed in a PR and the tag moved, since nothing public exists yet. Once the image is tagged and
   signed (the signature is in the public Rekor log), a failure is re-run as is when its cause is outside the
   workflow, and otherwise becomes the next patch version ([docs/RELEASING.md](../RELEASING.md)).

Any other event (a PR touching the workflow, the check script or `CHANGELOG.md`, or a manual run) is a rehearsal: it
builds everything and publishes nothing. Each publishing job gets only the permissions it uses: `manifest` gets
`packages`, `id-token` and `attestations`; `pypi` gets `id-token`; `release` gets `contents`. "No long-lived secrets"
still holds: nothing is stored anywhere. The one-time settings and the steps are in
[docs/RELEASING.md](../RELEASING.md).

- ➕ No credential to steal that can produce a release; a tag off `main` is refused before anything is built.
- ➖ The changelog is written by hand, and a release takes one manual tag and one approval.
