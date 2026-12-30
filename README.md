# Nona

[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/yosrkharrat/Nona/badge)](https://scorecard.dev/viewer/?uri=github.com/yosrkharrat/Nona)

**A local proxy that strips personal data before it reaches an LLM, and puts it back in the answer.**
Built for Tunisian and French chat as people really write it: French, English, Arabic, Tunisian Darija and
Arabizi, often mixed in one message.

> **Status: v0.2, early software.** Nona reduces what reaches the model. It does not make text anonymous. Its
> leak rate is measured and [published below](#results), failures included: read
> [What it doesn't do](#what-it-doesnt-do) before relying on it.

![What you type on the left, what the LLM receives on the right: a name, a phone number and an email turn into PERSON_1, PHONE_1 and EMAIL_1 as you type](https://raw.githubusercontent.com/yosrkharrat/Nona/main/docs/media/demo.gif)

The page above is `http://127.0.0.1:8787/demo` while `nona serve` runs. It answers local callers only, so it
isn't reachable through Docker's port mapping on a bridge network: run `nona serve` on your machine to
try it.

```
You type:        "3andi rendez-vous m3a Sami Trabelsi ghodwa, a3tih 22 123 456"
The LLM sees:    "3andi rendez-vous m3a PERSON_1 ghodwa, a3tih PHONE_1"
You get back:    "...Sami Trabelsi..."   (restored locally)
```

## What it finds

| What | How |
|---|---|
| Names of people and places | a multilingual model (GLiNER) with Tunisian name lists and context rules on top; one person keeps one placeholder through a conversation. Organizations are recognized but written as they are by default, and not measured: the benchmark holds none |
| Phone numbers | Tunisia and France by default; add countries with `detection.phone_regions` |
| E-mail and IP addresses | by their shape |
| IBAN, Tunisian RIB, payment cards | by their checksum; a card is removed for good (`[CARD]`), never put back |
| Tunisian ID card numbers (CIN) | when a word next to the number says it is one |
| API keys, tokens, private key blocks | off by default: `SECRET: redact` in a policy profile turns it on. By their known prefix or shape; removed for good (`[SECRET]`), never put back |

Not found: other countries' ID numbers (a US SSN, a French social security number, a passport), dates of
birth, street numbers and postcodes, passwords, API keys and tokens unless you turn `SECRET` on (its limits
are on [#230](https://github.com/yosrkharrat/Nona/issues/230)), and anything inside an image or a file.

## Try it

Nona sits between your app and any OpenAI-compatible API. Your app keeps its own API key: Nona forwards the
`Authorization` header and stores nothing.

**Docker** (CPU only, the pinned model inside, about 1.3 GB):

```bash
docker run --rm -p 127.0.0.1:8787:8787 ghcr.io/yosrkharrat/nona:0.2.0   # upstream: api.openai.com
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1")  # your OPENAI_API_KEY as usual
reply = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "Rédige un mail pour Camille Martin, son numéro est le 22 123 456"}
    ],
)
print(reply.choices[0].message.content)  # the model saw PERSON_1 and PHONE_1; you read the names
```

Point it elsewhere by adding `serve --config /etc/nona/nona.yaml --upstream <base-url>` after the image name
(the config keeps Nona listening inside the container), or mount your own
[`nona.yaml`](https://github.com/yosrkharrat/Nona/blob/main/docs/design/02-api.md#5-configuration-nonayaml) on `/etc/nona/nona.yaml`. Publish the port on
`127.0.0.1` as above: Nona has no authentication of its own.

**pip** (Python 3.11+; CPU-only torch first, from PyTorch's index, or Linux gets the CUDA build):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "nona-proxy[ner]==0.2.0"
nona models pull      # the pinned model, ~1.2 GB, every file checked against its SHA-256
nona serve            # http://127.0.0.1:8787/v1, and the demo page at /demo
```

**With Grafana**: [`deploy/compose/observability`](https://github.com/yosrkharrat/Nona/blob/main/deploy/compose/observability/README.md)
runs Nona, a mock LLM (no key needed) and Grafana with a ready-made dashboard: requests, Nona's overhead, time per
pipeline stage, what it masked, traces.

## Results

<!-- nona:results:start -->
Measured once on the frozen `test` split: 353 synthetic conversations, 748 labelled mentions. Leak rate counts direct identifiers only (names, e-mails, phones, IBAN, RIB, cards, national IDs, IPs) found in what reaches the model; lower is better in every column.

| System | Leak rate [95% CI][^interval] | Held-out names [95% CI][^interval] | Over-masking | Utility loss [95% CI] | Restoration failures | Overhead p50 / p95 |
|---|---|---|---|---|---|---|
| No protection (raw) | 100.0% (487/487) | 100.0% (228/228) | 0.0% (0/4610) | baseline | n/a[^restore] | n/a[^overhead] |
| **Nona** (with NER, as shipped) | 8.4% (41/487) [6.3, 11.2] | 16.7% (38/228) [12.4, 22.0] | 2.5% (117/4610) | 1.1 [0.0, 3.3] | 0.0% (0/476) | 111.6 / 134.2 ms |
| Nona without NER | 40.9% (199/487) [36.6, 45.3] | 86.0% (196/228) [80.9, 89.9] | 0.0% (2/4610) | not measured[^utility] | 0.0% (0/131)[^subset] | 3.2 / 4.8 ms |
| Presidio (English, as shipped) | 30.4% (148/487) [26.5, 34.6] | 43.0% (98/228) [36.7, 49.5] | 20.4% (939/4610) | not measured[^utility] | n/a[^restore] | n/a[^overhead] |
| Presidio (French, tuned) | 31.2% (152/487) [27.3, 35.5] | 53.5% (122/228) [47.0, 59.9] | 15.5% (714/4610) | 97.8 [94.4, 100.0] | n/a[^restore] | n/a[^overhead] |
| LLM Guard (defaults) | 38.0% (185/487) [33.8, 42.4] | 38.6% (88/228) [32.5, 45.1] | 8.5% (391/4610) | 2.2 [0.0, 5.6] | n/a[^restore] | n/a[^overhead] |

Full results, by language and entity type: [results/README.md](results/README.md).

[^interval]: A 95% Wilson score interval, computed from the counts. It is over mentions, and the mentions of one conversation aren't independent, so the real uncertainty is somewhat larger. The raw row has none: it sends every mention by construction.
[^restore]: Only a proxy puts the values back in the answer, so only Nona has a restoration rate. Presidio's default anonymizer can't be reversed; LLM Guard's `Deanonymize` is scored in the utility column.
[^overhead]: Overhead is measured on the proxy with k6, 1 client, against a mock upstream (the full load table is on the results page). The baselines are libraries called in-process, not proxies.
[^utility]: Utility (extracting who, when and phone, scored exactly) was recorded for raw, Nona with NER, Presidio French and LLM Guard only.
[^subset]: Over the 181 of 353 recorded answers whose request Nona without NER sends unchanged: the answers were recorded once, against Nona with NER.

<sub>Commit `443bbab8f22a`, `test` dataset sha256 `1a0347c981f2`. Versions: Nona: urchade/gliner_multi-v2.1@443d26d654e0324125a96bebd8e796c14ff2efe6, microsoft/mdeberta-v3-base@a0484667b22365f84929a935b5e50a51f71f159d; Presidio: presidio-analyzer 2.2.366; LLM Guard: llm-guard 0.3.16, model Isotonic/deberta-v3-base_finetuned_ai4privacy_v2@9ea992753ab2686be4a8f64605ccc7be197ad794. Load measured on Apple M4, 16.0 GB, with k6 v2.4.0 (commit/dd9395906d, go1.26.11, darwin/arm64) on the same machine.</sub>
<!-- nona:results:end -->

Most of the gain comes with the NER model. What Nona's own layers add to that model alone is measured on
`dev`: [results/layers](results/layers/README.md).

The published numbers were measured on an Apple M4 (macOS, arm64). The release image runs the same pinned model
on Linux CPU torch; CI checks that it gives exactly the same `dev` counts, mention by mention, on linux/amd64
([results/reference](results/reference/README.md)). linux/arm64 runs the same files, without that check.

## What it doesn't do

**It doesn't anonymize.** A leak rate under 100% still means some personal data gets through, and context (a
job title, a rare event) can identify someone without any name
([threat model](docs/design/01-requirements.md)).

**The benchmark is the project's own.** Every conversation was written by the same people as the detection
rules, most of them from templates, so it only holds the cases they thought of. A kit for outside writers is
ready ([bench/data/outside](bench/data/outside/README.md)); there is no number from it yet
([#226](https://github.com/yosrkharrat/Nona/issues/226)).

**Known leaks.**

- Names: a lowercase part next to a found name can go through, unless it is `ben` and a word, or a listed
  surname, right after it ([#83](https://github.com/yosrkharrat/Nona/issues/83)). Two people that the model returns as one name get
  one placeholder, unless `&` or `+` separates two listed first names
  ([#82](https://github.com/yosrkharrat/Nona/issues/82)).
- Values glued to other text: a number, an IBAN or an IP address joined to another number, to a word or to
  its label by `-`, `.`, `/` or nothing at all (`CIN 07311842-2020`, `CIN Sami-07311842`,
  `a@x.com22123456`, `bicNL91ABNA…`, `98 100 004 22 123 457`).
  Many such shapes are handled, the rest are listed in
  [#107](https://github.com/yosrkharrat/Nona/issues/107),
  [#208](https://github.com/yosrkharrat/Nona/issues/208) and
  [#219](https://github.com/yosrkharrat/Nona/issues/219), and no fix is planned for them until the benchmark
  shows which ones people really type.

**It masks too much, sometimes.** A date or a range of years (`27-12-2026`, `2024-2025`) can be a valid
Tunisian phone number. It is left as written only right after a date word (`le`, `du`, `année`, `on`, `يوم`…), in a
message that speaks of no phone, call or birth; anywhere else it is masked. A phone written exactly like a
date in such a place is sent ([#105](https://github.com/yosrkharrat/Nona/issues/105)).

**It is slow under load.** With the NER model, the published run measured about 110 ms added to a request on a
laptop and 9 requests per second. Since then the model reads a request's new messages together: about 75 ms
and 14 requests per second in a short run. Requests still wait for each other: about 0.6 s with 8 concurrent
clients; with 32, in the published run, most waited past the deadline and were refused (504) instead of being
sent unmasked ([load table](results/README.md#load), [#166](https://github.com/yosrkharrat/Nona/issues/166)).

**It speaks one API.** Two routes go to the upstream: `POST /v1/chat/completions` (streaming included) and
`GET /v1/models`. No other OpenAI route is forwarded (404), so nothing goes out unscanned. Nona answers a
few routes itself: `/healthz`, `/metrics`, and for local callers the inspection API and `/demo`.

- Images, audio and file parts are refused (422). `on_image: passthrough` in `nona.yaml` sends image parts on
  as written, unscanned: their URL, and any text inside the image.
- It keeps no state: the proxy restores the answers that go through it, but outside Python there is no way to
  restore a placeholder later, in another request ([02 §2](docs/design/02-api.md#2-inspection-api)).
- The inspection API and the `/demo` page answer local callers only, under the names `localhost`, a
  `127.x.x.x` address or `[::1]` (any other `Host` gets a 404, against DNS rebinding). Through Docker's default
  port mapping they answer 404; `--network host`, rootless Podman or a reverse proxy on the same machine can
  make every caller look local, so turn them off there (`server.inspection_api: false`).

## Verify a release

Every release is built by [`release.yml`](https://github.com/yosrkharrat/Nona/blob/main/.github/workflows/release.yml) from a `v*` tag on `main`, after
one maintainer approval ([ADR-0007](https://github.com/yosrkharrat/Nona/blob/main/docs/adr/0007-release-supply-chain.md),
[RELEASING](https://github.com/yosrkharrat/Nona/blob/main/docs/RELEASING.md)). No one,
the maintainer included, holds a key that can sign one: signatures and attestations come from the workflow's
short-lived OIDC identity. Check that what you run came from there:

```bash
# The image: signed by this repository's release workflow, run for this release's tag (needs cosign)
cosign verify ghcr.io/yosrkharrat/nona:0.2.0 \
  --certificate-identity https://github.com/yosrkharrat/Nona/.github/workflows/release.yml@refs/tags/v0.2.0 \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com

# Its build provenance and SBOM (needs the GitHub CLI)
gh attestation verify oci://ghcr.io/yosrkharrat/nona:0.2.0 --repo yosrkharrat/Nona --signer-workflow yosrkharrat/Nona/.github/workflows/release.yml --source-ref refs/tags/v0.2.0
gh attestation verify oci://ghcr.io/yosrkharrat/nona:0.2.0 --repo yosrkharrat/Nona --signer-workflow yosrkharrat/Nona/.github/workflows/release.yml --source-ref refs/tags/v0.2.0 --predicate-type https://cyclonedx.org/bom

# A wheel from PyPI
pip download "nona-proxy==0.2.0" --no-deps --dest dist/
gh attestation verify dist/nona_proxy-0.2.0-py3-none-any.whl --repo yosrkharrat/Nona --signer-workflow yosrkharrat/Nona/.github/workflows/release.yml --source-ref refs/tags/v0.2.0
```

Pin the workflow and the tag, as above: `--repo` alone would also accept an attestation made by any other
workflow of the repository, run from any branch, and a signature check without the tag would accept another
release's image. PyPI also shows each file's attestation (PEP 740) under
*Provenance* on the [project page](https://pypi.org/project/nona-proxy/). Security issues:
[SECURITY.md](https://github.com/yosrkharrat/Nona/blob/main/SECURITY.md).

## Design docs
1. [Requirements](docs/design/01-requirements.md): functional, non-functional, threat model
2. [API & interfaces](docs/design/02-api.md): the OpenAI-compatible proxy, inspection API, library, CLI, config
3. [High-level design](docs/design/03-architecture.md): components, request lifecycle, state, stack
4. [Deep dives](docs/design/04-deep-dives.md): multilingual detection, entity linking, streaming restoration, tool calls, benchmark method
5. [Benchmark dataset](docs/design/05-dataset.md): schema, labelling guidelines, synthetic value rules, how leaks are counted
6. [Build plan](docs/design/06-build-plan.md): measured vertical slices from here to v0.1, definition of done, risks
7. Decisions: [ADR-0001 placeholder format](docs/adr/0001-placeholder-format.md) · [ADR-0002 stateless by default](docs/adr/0002-stateless-by-default.md) · [ADR-0003 fail closed](docs/adr/0003-fail-closed.md) · [ADR-0004 causal entity linking](docs/adr/0004-causal-entity-linking.md) · [ADR-0005 observability](docs/adr/0005-observability.md) · [ADR-0006 encrypted session store](docs/adr/0006-encrypted-session-store.md) · [ADR-0007 signed releases](docs/adr/0007-release-supply-chain.md) · [ADR-0008 NER model](docs/adr/0008-ner-model.md)

## Where it is going

v0.1 was built in measured slices, each one working end to end and moving a benchmark number: the
[build plan](docs/design/06-build-plan.md) has the history. Next, in this order:

1. Numbers on conversations written by people outside the project
   ([#226](https://github.com/yosrkharrat/Nona/issues/226)).
2. Throughput: several messages in one model call ([#166](https://github.com/yosrkharrat/Nona/issues/166)).
3. The name leaks ([#83](https://github.com/yosrkharrat/Nona/issues/83),
   [#82](https://github.com/yosrkharrat/Nona/issues/82)) and the dates read as phones
   ([#105](https://github.com/yosrkharrat/Nona/issues/105)).

Later, if a number or a user asks for it: encrypted Redis sessions ([ADR-0006](docs/adr/0006-encrypted-session-store.md)), tool calls, ONNX int8, Helm chart, TypeScript client, MCP server

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.11+.

```bash
uv sync                      # create .venv with dev tools
uv run pytest --cov          # tests (unit + property-based)
uv run ruff format . && uv run ruff check .
uv run pyright               # strict on src/nona/core
uv run nona --version
```

CI runs the same checks on Python 3.11, 3.12 and 3.13. `nona.core` must stay free of network and process I/O,
which `tests/test_architecture.py` enforces. The NER model, the benchmark and its data tools:
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Data policy
All test and benchmark data is synthetic and written for this repository. No real or client data, not even anonymized.

## License
Apache-2.0
