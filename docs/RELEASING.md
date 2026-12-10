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
   The PR's *Release* rehearsal (it runs because `CHANGELOG.md` changed) builds the wheels and both images and
   publishes nothing. Merge when everything is green.
2. **Tag.** On an up-to-date `main`:

   ```bash
   git switch main && git pull --ff-only
   python3 tools/release_check.py --rehearsal      # prints the version
   git tag -a v0.1.0 -m "Nona 0.1.0"
   git push origin v0.1.0
   ```

3. **Wait for the approval request.** `verify`, `dist` and both `image` jobs run; the images are pushed to GHCR by
   digest, without tags. The run then waits on the `release` environment.
4. **First release only: make the image public.** GitHub creates `ghcr.io/yosrkharrat/nona` as a private package.
   Before approving: Your profile → Packages → `nona` → Package settings → *Change visibility* → Public (this can't
   be undone), and under *Manage Actions access* check that `yosrkharrat/Nona` has write access.
5. **Approve** the `release` deployment in the run. The workflow tags the image (`0.1.0`, `0.1`, `latest`), signs it,
   attests provenance and SBOM, uploads to PyPI, and creates the GitHub release with the changelog section, the
   dists and the SBOMs.
6. **Verify** the published artifacts with the commands in the README's *Verify a release*.

## If something fails

- **Before the approval** (`verify`, `dist`, `image`): nothing public exists but untagged digests in GHCR, which are
  harmless. Fix it in a PR; then, as admin, move the tag to the fixed commit
  (`git tag -d v0.1.0 && git push origin :refs/tags/v0.1.0`, then tag and push again) and approve the new run.
- **After the approval, before PyPI**: the image tags, the cosign signature (a permanent entry in the public Rekor
  log) and the attestations for that digest already exist. If the cause is outside the workflow (the PyPI pending
  publisher misconfigured, a registry hiccup), fix it and use *Re-run failed jobs* on the same run: same commit,
  same digest. If the workflow itself must change, don't move the tag: the first digest would stay signed and
  attested as `vX.Y.Z` next to the new one. Release the next patch version instead.
- **PyPI or later**: PyPI never accepts the same version twice. Re-run failed jobs if PyPI has the files already
  (the GitHub release step), otherwise release the next patch version.
