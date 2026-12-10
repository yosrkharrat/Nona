# S8: Release v0.1 (design)

Status: draft for approval, 2026-12-10 (after a builder check; its findings folded in, §8). Tracking issue #24, milestone "S8: Release v0.1", build plan 06 §S8,
ADR-0007 (amended here), ADR-0005, FR-18, NFR-4, NFR-8.

## 1. Intent

Nona is a portfolio project that people would put in the path of all their LLM traffic. v0.1 must be something a
stranger can **try in a minute** and **trust without trusting the maintainer's laptop**:

- `docker compose up` shows Nona working, with its own Grafana dashboards, without an API key.
- A 10-second GIF at the top of the README shows what Nona does: what you type on the left, what the LLM receives on
  the right.
- `pip install nona-proxy` and `ghcr.io/yosrkharrat/nona:0.1.0` are built by CI from a tagged commit on `main`,
  signed, and carry provenance and an SBOM that anyone can check with `cosign verify` and `gh attestation verify`.
- The README says what Nona gets wrong (known failure modes), next to the published numbers it already shows.

## 2. Goals, non-goals, anti-goals

**Goals**
- A CPU-only, non-root, multi-arch (`linux/amd64`, `linux/arm64`) image with the pinned NER model baked in.
- A release workflow that turns the user's `v0.1.0` tag into: wheels and sdist on PyPI (Trusted Publishing, PEP 740
  attestations), the image on GHCR (cosign keyless signature, SLSA build provenance, CycloneDX SBOM), and a GitHub
  release with the changelog, the dists and the SBOMs.
- A rehearsal mode of that workflow that builds everything and publishes nothing, so the real tag is the second run,
  not the first.
- `deploy/compose/observability/` (the path ADR-0005 already names): Nona + mock upstream + traffic generator + `grafana/otel-lgtm`, with one provisioned dashboard.
- The FR-18 split-screen page (`/demo`) and the README GIF recorded from it.
- OpenSSF Scorecard workflow and its README badge.
- README: GIF, known failure modes, "Verify a release", Docker and Compose quick start.

**Non-goals**
- release-please or any bot that opens release PRs (user's decision, §4.1).
- Logs in Grafana's Loki. Logs stay in `docker compose logs` for v0.1 (§5.6).
- Shrinking the model (fp16, ONNX int8). ONNX int8 stays after v0.1 (06).
- A Helm chart, Kubernetes manifests, a hosted demo.
- Streaming in the demo page; the page shows the request side only.
- Building the image on every PR (ADR-0007: release only); see the path-filtered check in §5.2 for the exception.

**Anti-goals** (a failure even if it works)
- **Any stored long-lived credential** in the repo, its secrets or its environments. PyPI, Sigstore and GHCR all go
  through the workflow's short-lived OIDC / `GITHUB_TOKEN`.
- **A release built from a commit that isn't on `main`**, or whose tag doesn't match `pyproject.toml`'s version.
- **Shipping a model other than the one benchmarked.** The image holds exactly the files `nona models pull` checks
  (ADR-0008 pins, fp32), so the published 8.4% describes the image.
- **Re-running `test`** for anything in this slice. The README results block stays generated, never hand-edited.
- **The demo page or inspection API reachable from another machine**, or loading anything from another origin.
- **Real personal data** anywhere: demo texts, traffic, GIF, screenshots are synthetic (05 §5).
- **A traffic generator that spends money**: it never sends to a real provider.
- Two heavy processes at once on the laptop (16 GB): never NER + Grafana stack + Playwright recording together
  unless measured to fit; never two dev servers (global CLAUDE.md).

## 3. Constraints

- `main` is protected: PRs only, admins enforced, linear history, 8 required checks. One issue → branch → PR → green
  CI → squash merge.
- Every third-party action pinned by full SHA (Dependabot bumps them). Default `permissions: contents: read`; write
  permissions per job, only where needed. The release workflow uses **no caches** (ADR-0007).
- No Docker on the Mac today; the user installs **OrbStack** (decided). No Homebrew: any extra binary is downloaded
  pinned by checksum (as k6 was), or avoided.
- Disk: 29 GB free on 2026-12-10, threshold 25 GB. Propose a cleanup before pulling images locally.
- NFR-8: image ≤ 1.5 GB. Estimate: model 1.1 GB (fp32 safetensors, compresses poorly) + CPU torch ~0.7 GB + rest
  ~0.3 GB ≈ 2.1 GB unpacked, likely ~1.3–1.5 GB compressed.
- The dependency age rule (`exclude-newer` in `pyproject.toml`) applies to anything added to `uv.lock`.
- PyPI name `nona-proxy` is free (404 on 2026-12-10). First upload needs a PyPI **pending publisher**, created by the
  user.
- Never use the "Github Out of Office" MCP connector; `gh` as `yosrkharrat` only.

## 4. Approaches (decided with the user, 2026-12-10)

### 4.1 Who cuts a release: **the user pushes the tag** (chosen)
- A. release-please with a GitHub App: what ADR-0007 said. Rejected: the App's private key is a stored, non-expiring
  secret; whoever holds it can create a tag on any commit and get a signed release built from it.
- B. release-please with a fine-grained PAT: same risk, acts as the user, expires within a year.
- **C. Chosen.** A normal PR bumps the version and adds the `CHANGELOG.md` entry; after merge the user pushes
  `v0.1.0`. A tag ruleset restricts `v*`; the workflow refuses tags off `main` or not matching the version.
  Cost: no automated changelog; ADR-0007 is amended.

### 4.2 Local container runtime: **OrbStack** (chosen)
Over Docker Desktop (heavier, fixed memory reserve) and none at all (no way to try the demo locally; GIF in CI).

### 4.3 The GIF: **the FR-18 split-screen page** (chosen)
Over a terminal recording (needs vhs/asciinema, less readable) and the Grafana dashboard (shows operations, not
privacy). Consequence: `/v1/nona/anonymize` is loopback-only, so the GIF is recorded with `nona serve` on the Mac,
not in a container.

### 4.4 The Compose demo's LLM: **the load test's mock** by default, a real provider optionally (chosen)
Over Ollama in Compose (+3–4 GB images, ~1 GB RAM next to the NER model) and requiring an API key (most visitors
couldn't run it).

### 4.5 Calls made by Claude and shown to the user without objection
fp32 model as benchmarked; NFR-8 counted as compressed pull size; native arm64 runners; plain annotated tag (the
user doesn't sign commits today; provenance ties artifacts to the workflow); traces + metrics in Grafana, logs not;
the seven calls in §5.

## 5. Design

### 5.1 The image (`Dockerfile` at the repo root)
- **Multi-stage.** Build stage: `ghcr.io/astral-sh/uv` and `python:3.12-slim`, both pinned by digest. `uv sync
  --frozen --no-dev --extra ner --extra otlp --no-editable` into `/opt/venv` from `uv.lock` (CPU torch comes from the
  `pytorch-cpu` index already declared for Linux). Then `nona models pull` into `/opt/nona/models`: it checks every
  file's SHA-256 against the pins in `nona/models.py`, so the build fails on any mismatch.
- **Runtime stage:** `python:3.12-slim` by digest, `/opt/venv` and `/opt/nona/models` copied in, owned by root and
  read-only for the app user. User `nona`, fixed UID/GID `10001`, no shell login, `USER 10001`. `NONA_MODELS_DIR`
  set. No build tools, no uv, no pip cache, no `.git`.
- **Network at run time:** none except the configured upstream (NFR-3). `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` set as belt and braces.
- **Entrypoint** `nona`, default command `serve --config /etc/nona/nona.yaml`. The image ships a
  `/etc/nona/nona.yaml` with `server.host: 0.0.0.0` (inside a container that is required; NFR-4's `exposed_host`
  warning is logged, by design), and otherwise defaults. Users mount their own.
- **Health check:** `HEALTHCHECK` calling `/healthz` with Python's stdlib (no curl in the image).
- **OCI labels:** source, revision, version, licenses (`org.opencontainers.image.*`).
- **Notices:** `LICENSE`, `THIRD_PARTY.md` and a short model notice (repo, pinned revision, Apache-2.0) in
  `/usr/share/doc/nona/`, outside the models folder, so the folder still holds exactly what `pull` checks
  (THIRD_PARTY.md already promises the notices ship in the image).
- A `.dockerignore` keeps `bench/data`, `results`, `.venv*`, `docs`, `tests` out of the context.
- **Size:** measured as the compressed size of all layers in each platform's manifest. If over 1.5 GB, NFR-8 in
  01-requirements is amended to state the measured number and why (fp32 model as benchmarked); the model is not
  changed.

### 5.2 Image check on PRs (new CI job, path-filtered)
- Runs only on PRs touching `Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock`, `src/nona/models.py`,
  `deploy/**`. `linux/amd64` only, no push.
- Builds the image, prints the unpacked and compressed sizes, runs it, waits for `/healthz`, sends one chat with a
  synthetic name and phone through it to the mock upstream (started from the same image), and checks the mock saw
  placeholders, not the values, and the client got the values back. Checks the container runs as UID 10001.
- **"As shipped" check (the user's pick, A).** Runs `nona bench --split dev --systems nona-ner` inside the amd64
  image (`bench/data` mounted read-only; it isn't in the image) and compares it with a committed dev reference made
  once on the Mac (e.g. `results/reference/dev-nona-ner.json`; none is committed today). Identical leak and
  over-masking counts pass; any difference fails and the job prints which mentions changed, so the README can say
  why. `test` is never run. The reference is remade only on purpose (a model or detection change), in its own
  commit, never to make this check pass.
- Not a required check (path-filtered jobs can't be required without a skip shim).
- This is a deliberate, narrow exception to "image built only on releases": it catches a broken Dockerfile before
  the tag, at the cost of a ~10 min job on the few PRs that touch it.

### 5.3 The release workflow (`.github/workflows/release.yml`)
Triggers: `push: tags: ['v*']`, and `workflow_dispatch` with `rehearsal: true` (default) that runs every build and
check and **skips everything that publishes or writes to a public log**: PyPI upload, GHCR push, cosign signing
(Rekor), attestations, GitHub release.

Jobs (no `actions/cache`, no `setup-uv` cache, `persist-credentials: false` on checkouts):
1. **verify** (`contents: read`): full-history checkout; tag commit is an ancestor of `origin/main`; tag ==
   `v` + `project.version`; `CHANGELOG.md` has a section for that version. Outputs the version.
2. **dist** (`contents: read`, `id-token: write`, `attestations: write`): `uv build` (wheel + sdist), CycloneDX SBOM
   of the wheel's resolved dependencies, `actions/attest-build-provenance` on `dist/*`; uploads them as an artifact.
3. **pypi** (environment `pypi`, `id-token: write`): `pypa/gh-action-pypi-publish` with Trusted Publishing; PEP 740
   attestations on (its default). The `pypi` environment has a **required reviewer: the user**, so a publish waits
   for one click.
4. **image** (matrix: `ubuntu-24.04` → amd64, `ubuntu-24.04-arm` → arm64; `packages: write`): buildx build, push by
   digest only (no tag), record the compressed size; uploads the digest.
5. **manifest** (`packages: write`, `id-token: write`, `attestations: write`): creates the multi-arch index tagged
   `0.1.0`, `0.1` and `latest`; `cosign sign` the index digest keyless (identity: this workflow on the tag ref);
   `actions/attest-build-provenance` with `push-to-registry: true`; syft CycloneDX SBOM of the image, attached with
   `actions/attest-sbom`; fails if either platform's compressed size is over the NFR-8 number in force.
6. **release** (`contents: write`): GitHub release for the tag, assets = dists + both SBOMs; body = fixed links to
   `CHANGELOG.md` as tagged and to the README's "Verify a release" (changed in review: no Markdown parsing).

Order (builder check, §8): `verify` → (`dist`, `image`) → `manifest` → `pypi` → `release`.
- **One approval gates every public write.** `manifest` runs in environment `release`, whose required reviewer is
  the user. Before the gate, only untagged digests exist in GHCR; after it come the tags, the Rekor entry, the
  attestations, then PyPI, then the GitHub release. The `pypi` job uses environment `pypi` (the one the Trusted
  Publisher names) with no reviewer of its own, so the user clicks once.
- **PyPI goes last** because it is the only irreversible step: a version can never be re-uploaded. If anything
  before it fails on a workflow bug that the rehearsal couldn't reach (registry push, signing, attestation), the
  fix goes through a PR and the user moves the tag to the fixed commit (admin bypass of the ruleset); nothing
  irreversible has happened yet. A failure after PyPI means shipping `0.1.1`.
- The rehearsal can't exercise the GHCR push, `imagetools create`, cosign/Rekor, attestations or the GitHub release
  without publishing; that residual risk is accepted and covered by the order above.

### 5.4 Repository settings (done by the user, documented in the PR)
- **Environment `release`**: required reviewer = the user; deployment tags `v*` only.
- **Tag ruleset** on `refs/tags/v*`: restrict creation, update and deletion; bypass: repository admin only.
- **Environment `pypi`**: deployment tags `v*` only (no reviewer: `release` already gates).
- **GHCR package visibility**: a package created by a workflow under a personal account starts private. On the
  first real run, once the `image` jobs have pushed and `manifest` waits for approval, the user sets
  `ghcr.io/yosrkharrat/nona` to public (one time, can't be undone) and links it to the repo, then approves.
- **PyPI pending publisher** for `nona-proxy`: owner `yosrkharrat`, repo `Nona`, workflow `release.yml`,
  environment `pypi`.
- Optional: GitHub immutable releases, if offered on the account.

### 5.5 Scorecard (`.github/workflows/scorecard.yml`)
`ossf/scorecard-action` on push to `main`, weekly, and `branch_protection_rule`; `publish_results: true`; SARIF
uploaded to code scanning. Job permissions `security-events: write`, `id-token: write`, rest read. Badge
`https://api.scorecard.dev/projects/github.com/yosrkharrat/Nona/badge` in the README. Not a required check. Low
findings that are cheap to fix (e.g. token permissions) are fixed in the same PR; others are listed in the PR.

### 5.6 The Compose demo (`deploy/compose/observability/compose.yaml`)
- `compose.yaml`, services:
  - `nona`: the release image (`ghcr.io/yosrkharrat/nona:0.1.0`; `build: ../../..` as an alternative for local builds);
    mounted `nona.yaml` with `upstream.base_url` = `${NONA_UPSTREAM:-http://mock:8000/v1}` (via `--upstream`) and
    `observability.otlp_endpoint: http://lgtm:4318`; port `127.0.0.1:8787:8787`.
  - `mock`: same image with `entrypoint: ["python", "-m", "nona.bench.load.mock"]` and command `--host 0.0.0.0
    --port 8000` (the image's entrypoint is `nona`; the mock gains a `--host` flag, default `127.0.0.1`); its own
    health check (the image's checks `:8787/healthz`, which the mock doesn't serve); profile `mock`.
  - `traffic`: same image, a new small module (`nona.bench.load.traffic` or similar) that loops synthetic dev chats
    (reusing `nona.bench.load.chats`) through `nona` at a low, steady rate (a few requests per second), forever;
    profile `mock`; `entrypoint:` and health check overridden like `mock`. It refuses to start if `NONA_UPSTREAM`
    isn't the mock.
  - `lgtm`: `grafana/otel-lgtm` pinned by digest; Grafana on `127.0.0.1:3000`; provisioned dashboard and a collector
    config that scrapes `nona:8787/metrics` (Nona keeps no outbound metrics push, NFR-3).
- `.env.example`: `COMPOSE_PROFILES=mock` (default); to use a real provider, unset the profile and set
  `NONA_UPSTREAM`; the API key is sent by the user's own client (Nona forwards `Authorization`, 02 §1), never stored
  in Compose.
- Every published port binds `127.0.0.1`. Nona's inspection API and `/demo` stay unreachable from the host there
  (the host isn't loopback for the container); the README says to run the page with `nona serve` locally.
- `deploy/compose/observability/README.md`: up, what to open, real provider, down + `docker image rm` to reclaim disk.

### 5.7 The dashboard (provisioned JSON in `deploy/compose/observability/grafana/`)
One page from existing metrics (ADR-0005): requests/s by outcome (`nona_requests_total`); Nona overhead p50/p95
(`nona_overhead_seconds`); stage duration p50/p95 by stage; masked entities/s by type and by source
(`nona_entities_total`); detection cache hit rate; restore-unknown count; dropped log lines; a traces panel (Tempo)
filtered on `nona.request`. No panel shows a label that could hold personal data (the metric labels are enums).

### 5.8 The split-screen page (`GET /demo`, FR-18)
- Served by `nona serve` only when `server.inspection_api` is on **and** the caller is local, by the same
  `is_local()` rule as `/v1/nona/anonymize`; otherwise the same plain 404.
- Static files shipped in the wheel (e.g. `nona/proxy/demo/`): HTML, one JS and one CSS file, no framework, no
  external fonts or scripts. Headers: `Content-Security-Policy: default-src 'none'; script-src 'self'; style-src
  'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`,
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`. No CORS headers on
  anything.
- Left: a textarea (`dir="auto"`, so Arabic reads right to left) with a few synthetic example buttons (French,
  Darija in Arabic script, Arabizi, mixed). Right: the anonymized text, placeholders highlighted with one colour per
  type, and a list of what was found (type, detector). Re-masks ~300 ms after typing stops; a request in flight is
  superseded by the next. Text is inserted as text nodes, never as HTML.
- 02-api §2 and 01's FR-18 row get the route; the request-routes set in telemetry gets `/demo` so metrics label it.

### 5.9 The GIF (`docs/media/demo.gif`)
- About 10 s, readable at the README's width, under ~3 MB. Shows typing a Darija/French message with a name and a
  phone, and the right side filling in with `PERSON_1`, `PHONE_1`.
- Recorded by a committed script (e.g. `docs/media/record_demo.py`) against `nona serve` with NER on the Mac, using
  one headless Chromium via Playwright; frames assembled with Pillow (no ffmpeg install) or a checksum-pinned
  ffmpeg. One heavy process at a time: no Grafana stack running during the recording.

### 5.10 Docs
- README: GIF at the top; Scorecard badge; "Try it" (Docker one-liner, Compose demo, `pip install`); "Known failure
  modes" (names are the leak, Arabizi names the weakest, held-out names, stateless mode has no cross-request restore
  for non-Python clients, images rejected rather than scanned, NER throughput ceiling and fail-closed 504s under load,
  inspection/demo loopback-only); "Verify a release" with exact `cosign verify ghcr.io/yosrkharrat/nona@<digest>
  --certificate-identity-regexp ... --certificate-oidc-issuer https://token.actions.githubusercontent.com`, `gh
  attestation verify` for the image and a wheel, and PyPI's attestation view. Numbers quoted outside the generated
  block must come from `results/published/` (extend `tests/bench/test_published.py` if needed). The README states
  where the published numbers were measured (macOS arm64) and that the image is checked to give the same `dev`
  counts on Linux amd64; arm64 Linux is the same pinned weights, not separately checked.
- ADR-0007 amended: release-please → user-pushed tag, with the reasoning of §4.1; "the release job alone gets
  `id-token`/`packages: write`" → the release workflow's publishing jobs, each with only what it needs, behind the
  `release` approval; the "no long-lived secrets" claim stays true.
- 03-architecture's `deploy/compose/observability.yml` → `deploy/compose/observability/compose.yaml` (ADR-0005
  already names the folder). 06 §2: Conventional Commits are for a readable history and the hand-written changelog,
  not release-please.
- 01 NFR-8 amended if §5.1's measurement requires it. 06 S8 status updated. `CHANGELOG.md` created in the release PR.

### 5.11 What the user does by hand
Install OrbStack; create the tag ruleset, the `release` and `pypi` environments and the PyPI pending publisher
(§5.4); push the `v0.1.0` tag; make the GHCR package public and approve the `release` deployment. Everything else is in PRs.

## 6. Order of work (one task issue each under #24)
1. Image + PR image check (§5.1, §5.2), including the dev reference made on the Mac (one heavy process at a time).
   Built in CI; tried locally once OrbStack is in.
2. Release workflow + ADR-0007 amendment + rehearsal run (§5.3, §5.4). User does §5.4 settings.
3. Scorecard + badge (§5.5).
4. `/demo` page (§5.8), then the GIF (§5.9).
5. Compose demo + dashboard (§5.6, §5.7). Needs OrbStack and a disk cleanup.
6. README and docs (§5.10), NFR-8 if needed; the release PR (version `0.1.0`, `CHANGELOG.md`); rehearsal green; the
   user pushes `v0.1.0`; check the published artifacts verify as the README says; close #24.

Every code PR: `/code-review high` + `/security-review` (the release workflow especially).

## 7. Left to the builder
Exact action versions and SHAs; the SBOM tool's invocation; dashboard layout and colours; the traffic rate; the page's
look; file names marked "e.g."; how the size check reads manifests; whether `0.1` and `latest` tags are worth it
beyond `0.1.0`.

## 8. Builder check (2026-12-10)
A fresh reviewer found no wrong claims about the code. Folded in as Claude's calls: one approval gate before every
public write with PyPI last (§5.3); GHCR visibility as a user step (§5.4); `entrypoint`/health-check overrides for
`mock` and `traffic` (§5.6); the ADR-0005 path; licence notices in the image (§5.1); ADR-0007, 03 and 06 wording
(§5.10). Brought to the user and answered: the "as shipped" `dev` check inside the image (A, §5.2).
