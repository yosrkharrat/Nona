# Nona

**A local proxy that strips personal data before it reaches an LLM, and puts it back in the answer.**
Built for messy, mixed-language text: French, English, Arabic, Tunisian Darija, Arabizi.

> 🚧 **Status: early development.** The core library, names with GLiNER and the OpenAI-compatible proxy, streaming included, are in (S0–S6), and the benchmark measures what leaves the proxy.

```
You type:        "3andi rendez-vous m3a Sami Trabelsi ghodwa, a3tih 22 123 456"
The LLM sees:    "3andi rendez-vous m3a PERSON_1 ghodwa, a3tih PHONE_1"
You get back:    "...Sami Trabelsi..."   (restored locally)
```

Nona **reduces exposure**. It does not guarantee anonymity. Its leak rate will be measured and published.

## Results

<!-- nona:results:start -->
Published after the single run on the frozen `test` split (S7): `python -m nona.bench.report` writes this table
from the committed result files in `results/published/`.
<!-- nona:results:end -->

**What these numbers don't say.** Nona reduces what reaches the model; it doesn't make text anonymous: a
leak rate under 100% still means some personal data gets through, and context (a job title, a rare event) can
identify someone without any name ([threat model](docs/design/01-requirements.md)). Known ways it fails today:

- Values glued to other text can still leak: a national ID glued to its cue word, two values joined by `-` or
  `.` ([#107](https://github.com/yosrkharrat/Nona/issues/107)).
- Names: a lowercase part next to a found name can leak
  ([#83](https://github.com/yosrkharrat/Nona/issues/83)), and one model span holding two people gets one
  placeholder ([#82](https://github.com/yosrkharrat/Nona/issues/82)).
- Over-masking: some dates are masked as phone numbers
  ([#105](https://github.com/yosrkharrat/Nona/issues/105)).
- Capacity: with the NER model, throughput stays at about 9 requests per second on a laptop, and requests fail
  closed (504) from 8 concurrent clients ([#166](https://github.com/yosrkharrat/Nona/issues/166)).

## Design docs
1. [Requirements](docs/design/01-requirements.md): functional, non-functional, threat model
2. [API & interfaces](docs/design/02-api.md): the OpenAI-compatible proxy, inspection API, library, CLI, config
3. [High-level design](docs/design/03-architecture.md): components, request lifecycle, state, stack
4. [Deep dives](docs/design/04-deep-dives.md): multilingual detection, entity linking, streaming restoration, tool calls, benchmark method
5. [Benchmark dataset](docs/design/05-dataset.md): schema, labelling guidelines, synthetic value rules, how leaks are counted
6. [Build plan](docs/design/06-build-plan.md): measured vertical slices from here to v0.1, definition of done, risks
7. Decisions: [ADR-0001 placeholder format](docs/adr/0001-placeholder-format.md) · [ADR-0002 stateless by default](docs/adr/0002-stateless-by-default.md) · [ADR-0003 fail closed](docs/adr/0003-fail-closed.md) · [ADR-0004 causal entity linking](docs/adr/0004-causal-entity-linking.md) · [ADR-0005 observability](docs/adr/0005-observability.md) · [ADR-0006 encrypted session store](docs/adr/0006-encrypted-session-store.md) · [ADR-0007 signed releases](docs/adr/0007-release-supply-chain.md) · [ADR-0008 NER model](docs/adr/0008-ner-model.md)

## Roadmap
Built in measured vertical slices: each one works end to end and moves a benchmark number. Details, estimates and
progress are in the [build plan](docs/design/06-build-plan.md).

- [x] **M0**: repo skeleton, CI (ruff, pyright, pytest), core types, strict dataset loader
- [x] **S0**: go public, harden CI (SHA-pinned actions, pip-audit, CodeQL, Dependabot)
- [x] **S1**: benchmark first: synthetic generator, dev split v0, leak and over-masking metrics, `nona bench`
- [x] **S2**: structured detection (email, phone, IBAN, RIB, card, IP, CIN) and `anonymize()` / `restore()`
- [x] **S3**: multi-turn entity linking ([ADR-0004](docs/adr/0004-causal-entity-linking.md), accepted), gazetteer and context rules, linking metrics, detection cache
- [x] **S4**: names with GLiNER ([ADR-0008](docs/adr/0008-ner-model.md)), full dataset, frozen test split ([datasheet](bench/data/DATASHEET.md)); ORGANIZATION is detected but not measured yet: the dataset has none
- [x] **S5**: OpenAI-compatible proxy (`nona serve`, `nona.yaml`), instrumented from the start ([ADR-0005](docs/adr/0005-observability.md)); the benchmark now measures on the wire
- [x] **S6**: streaming restoration (`stream: true` through the proxy, placeholders cut across chunks restored), the restoration failure rate in `nona bench`, and an end-to-end test against a local Ollama model ([tests/e2e](tests/e2e/README.md))
- [ ] **S7**: Presidio and LLM Guard baselines, utility loss, k6 load test
- [ ] **S8**: signed release ([ADR-0007](docs/adr/0007-release-supply-chain.md)) → **v0.1**
- Later, if a number or a user asks for it: encrypted Redis sessions ([ADR-0006](docs/adr/0006-encrypted-session-store.md)), tool calls, ONNX int8, Helm chart, TypeScript client, MCP server

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.11+.

```bash
uv sync                      # create .venv with dev tools
uv run pytest --cov          # tests (unit + property-based)
uv run ruff format . && uv run ruff check .
uv run pyright               # strict on src/nona/core
uv run nona --version
```

The NER model is heavy (torch): install the `ner` extra, then pull the pinned weights once. Loading never touches
the network ([ADR-0008](docs/adr/0008-ner-model.md)). `nona serve`, `nona scan` and `Nona.from_config`
refuse to start without it unless `nona.yaml` sets `detection.ner: disabled` (ADR-0003). Without it, the benchmark runs every
system but `nona-ner` and `nona-ner-lib`, and code can still build `Nona(...)` from the recognizers it chooses.

```bash
uv sync --extra ner
uv run nona models pull                              # ~1.2 GB into ~/.cache/nona/models, hashes checked
uv run nona bench --systems nona,nona-ner --split dev
uv run pytest -m model                               # tests against the real model
```

Benchmark (all data synthetic, see [05](docs/design/05-dataset.md)). `nona` and `nona-ner` are measured on the wire
(FR-21): each request goes through the proxy app, in process, to a mock upstream that captures what it receives,
and that capture is scored. `nona-lib` and `nona-ner-lib` call the same `Nona` directly; their numbers must match.
`nona` and `nona-ner` also replay recorded answers through the proxy, as JSON and streamed, and report the
restoration failure rate: placeholders the end user still sees ([04 §F](docs/design/04-deep-dives.md)). The default
answers were written by Claude; a second set (`--answers qwen2.5-0.5b`) was written by `qwen2.5:0.5b`, a small local
model that makes mistakes. **Each rate describes the answers it replays**, not every model's
([DATASHEET](bench/data/DATASHEET.md#answers)).

```bash
uv run nona bench --systems identity --split dev     # table on stdout, JSON in results/
uv run nona bench --systems nona,nona-lib --split dev   # through the proxy vs. the same Nona called directly
uv sync --extra ner --group bench   # + the Presidio baselines and their spaCy models (~970 MB); keep your extras
uv run nona bench --systems presidio,presidio-fr --split dev   # Presidio as shipped, and set up for this data
uv run nona bench --systems llmguard --split dev   # LLM Guard, in its own environment: bench/llmguard/README.md
uv run python -m nona.bench.dataset check bench/data/dev.jsonl bench/data/test.jsonl
uv run python -m nona.bench.dataset stats bench/data/dev.jsonl    # size and language balance (05 §7)
uv run python -m nona.bench.review bench/data/dev.jsonl --source llm   # each conversation with its labels
uv run python -m nona.bench.answers export --split dev --out /tmp/todo.jsonl   # requests that need an answer
uv run python -m nona.bench.answers import answered.jsonl --author "claude-…" --split dev   # check and merge
uv run nona bench --systems nona-ner --split dev --answers qwen2.5-0.5b   # replay qwen's answers instead
uv run python -m nona.bench.ask /tmp/todo.jsonl --out answered.jsonl --model qwen2.5:0.5b   # a local Ollama answers
uv run python -m nona.bench.generate --seed 20261120 --count 80 --prefix dev   # how dev.jsonl v0 was made
uv run python -m nona.bench.extraction export --split dev --out /tmp/x   # utility loss: each system's requests
uv run python -m nona.bench.extraction import --split dev --system nona-ner --author "…" answered.jsonl
uv run python -m nona.bench.extraction score --split dev   # accuracy per field and the loss from raw, with CIs
```

CI runs the same checks on Python 3.11, 3.12 and 3.13. `nona.core` must stay free of network and process I/O,
which `tests/test_architecture.py` enforces.

## Data policy
All test and benchmark data is synthetic and generated for this repository. No real or client data, not even anonymized.

## License
Apache-2.0
