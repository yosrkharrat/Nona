# Releasing Nona

A release is cut by the maintainer pushing a `vX.Y.Z` tag on `main`. `.github/workflows/release.yml` does the rest,
after one approval. Why it works this way: [ADR-0007](adr/0007-release-supply-chain.md), *Amendment*.

## One-time settings

Done once, by a repository admin, before the first release.

1. **Tag ruleset.** Settings → Rules → Rulesets → New tag ruleset:
   - name `release tags`, enforcement *Active*, target `Include by pattern: v*`;
   - rules: *Restrict creations*, *Restrict updates*, *Restrict deletions*;
   - bypass list: *Repository admin* only.
2. **Environment `release`.** Settings → Environments → New environment `release`:
   - *Required reviewers*: the maintainer; *Prevent self-review* off (a single maintainer approves their own tag);
   - *Deployment branches and tags*: *Selected* → add tag rule `v*`.
3. **Environment `pypi`.** New environment `pypi`: no reviewers (`release` already gated the run); deployment tags
   `v*` only.
4. **PyPI pending publisher.** On pypi.org, logged in with two-factor authentication: Account → Publishing → Add a
   new pending publisher → GitHub:
   - PyPI project name: `nona-proxy`
   - Owner: `yosrkharrat`
   - Repository name: `Nona`
   - Workflow name: `release.yml`
   - Environment name: `pypi`

   The first successful upload creates the project and turns the pending publisher into a normal one.

## Each release

1. **Release PR.** Set `version` in `pyproject.toml`, run `uv lock` (only the project's own version changes), and add
   a section to `CHANGELOG.md`:

   ```markdown
   ## [0.1.0] - 2026-12-14
   ```

   written from the Conventional Commit log since the last tag (`git log --oneline v0.0.0..HEAD`, or from the start).
   The PR's *Release* rehearsal (it runs because `CHANGELOG.md` changed) checks the version and that heading,
   builds the wheels and both images, and publishes nothing. Merge when everything is green.
2. **Tag.** On an up-to-date `main`:

   ```bash
   git switch main && git pull --ff-only
   uv run python tools/release_check.py --rehearsal      # prints the version (needs Python 3.11+)
   git tag -a v0.1.0 -m "Nona 0.1.0"
   git push origin v0.1.0
   ```

3. **Wait for the approval request.** `verify`, `dist` and both `image` jobs run; the images are pushed to GHCR by
   digest, without tags. The run then waits on the `release` environment.
4. **First release only: make the image public.** GitHub creates `ghcr.io/yosrkharrat/nona` as a private package.
   Before approving: Your profile → Packages → `nona` → Package settings → *Change visibility* → Public (this can't
   be undone), and under *Manage Actions access* check that `yosrkharrat/Nona` has write access.
5. **Approve** the `release` deployment in the run. The workflow tags the image (`0.1.0`, `0.1`, `latest`), signs it,
   attests provenance and SBOM, uploads to PyPI, and creates the GitHub release (its notes link to `CHANGELOG.md`
   at the tag and to the README's verify section) with the dists and the SBOMs.
6. **Verify** the published artifacts with the commands in the README's *Verify a release*.

## If something fails

What's public depends on how far the run got, not on the approval alone.

- **Nothing tagged yet**: any failure in `verify`, `dist` or `image`, or in `manifest` before its *Multi-arch index
  and tags* step. (If that step itself failed, look in GHCR: if the `X.Y.Z` tag exists, read the next case.) GHCR
  holds untagged digests only, which are harmless. Fix it in a PR; then, as admin, move the
  tag to the fixed commit (`git tag -d v0.1.0 && git push origin :refs/tags/v0.1.0`, then tag and push again) and
  approve the new run.
- **Tagged, not on PyPI**: `manifest` got past *Multi-arch index and tags*, so the image tags exist, and once the
  cosign step ran, so does a permanent entry in the public Rekor log. If the cause is outside the workflow (the
  PyPI pending publisher misconfigured, a registry hiccup), fix it and use *Re-run failed jobs* on the same run:
  same commit, same digest; a PyPI upload that stopped halfway completes on a re-run (`skip-existing`). If the
  workflow itself must change, don't move the tag, since the first digest would
  stay signed as `vX.Y.Z` next to the new one. Release the next patch version instead.
- **On PyPI**: PyPI never accepts the same version twice, and a version partly uploaded is never re-tagged (a new
  run would skip the files already there and mix two builds). If only the GitHub release step failed, delete any
  half-made release (`gh release delete vX.Y.Z --yes`, which keeps the tag) and re-run failed jobs.

Every release moves the image's `latest` and `X.Y` tags, so patch releases go on the newest line only.
