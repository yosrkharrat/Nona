# Development

The short version (install, tests, lint) is in the [README](../README.md#development). This page has the rest:
the NER model and the benchmark.

## The NER model

The NER model is heavy (torch): install the `ner` extra, then pull the pinned weights once. Loading never touches
the network ([ADR-0008](adr/0008-ner-model.md)). `nona serve`, `nona scan` and `Nona.from_config`
refuse to start without it unless `nona.yaml` sets `detection.ner: disabled` ([ADR-0003](adr/0003-fail-closed.md)). Without it, the benchmark runs every
system but those that load the model (`nona-ner`, `nona-ner-lib`, `gliner`, `gliner-structured`), and code can
still build `Nona(...)` from the recognizers it chooses.

```bash
uv sync --extra ner
uv run nona models pull                              # ~1.2 GB into ~/.cache/nona/models, hashes checked
uv run nona bench --systems nona,nona-ner --split dev
uv run pytest -m model                               # tests against the real model
```

## The benchmark

All data is synthetic (see [05](design/05-dataset.md)). `nona` and `nona-ner` are measured on the wire
(FR-21): each request goes through the proxy app, in process, to a mock upstream that captures what it receives,
and that capture is scored. `nona-lib` and `nona-ner-lib` call the same `Nona` directly; their numbers must match.
`nona` and `nona-ner` also replay recorded answers through the proxy, as JSON and streamed, and report the
restoration failure rate: placeholders the end user still sees ([04 §F](design/04-deep-dives.md)). The default
answers were written by Claude; a second set (`--answers qwen2.5-0.5b`) was written by `qwen2.5:0.5b`, a small local
model that makes mistakes. **Each rate describes the answers it replays**, not every model's
([DATASHEET](../bench/data/DATASHEET.md#answers)).

```bash
uv run nona bench --systems identity --split dev     # table on stdout, JSON in results/
uv run nona bench --systems nona,nona-lib --split dev   # through the proxy vs. the same Nona called directly
uv run nona bench --systems gliner,gliner-structured --split dev   # the NER model alone, and with Nona's patterns (`ner` extra)
uv sync --extra ner --group bench   # + the Presidio baselines and their spaCy models (~970 MB); keep your extras
uv run nona bench --systems presidio,presidio-fr --split dev   # Presidio as shipped, and set up for this data
uv run nona bench --systems llmguard --split dev   # LLM Guard, in its own environment: bench/llmguard/README.md
uv run python -m nona.bench.dataset check bench/data/dev.jsonl bench/data/test.jsonl
uv run python -m nona.bench.dataset stats bench/data/dev.jsonl    # size and language balance (05 §7)
uv run python -m nona.bench.review bench/data/dev.jsonl --source llm   # each conversation with its labels
uv run python -m nona.bench.outside check their-file.txt --writer w1   # an outside writer's file: bench/data/outside
uv run python -m nona.bench.answers export --split dev --out /tmp/todo.jsonl   # requests that need an answer
uv run python -m nona.bench.answers import answered.jsonl --author "claude-…" --split dev   # check and merge
uv run nona bench --systems nona-ner --split dev --answers qwen2.5-0.5b   # replay qwen's answers instead
uv run python -m nona.bench.ask /tmp/todo.jsonl --out answered.jsonl --model qwen2.5:0.5b   # a local Ollama answers
uv run python -m nona.bench.generate --seed 20261120 --count 80 --prefix dev   # how dev.jsonl v0 was made
uv run python -m nona.bench.extraction export --split dev --out /tmp/x   # utility loss: each system's requests
uv run python -m nona.bench.extraction import --split dev --system nona-ner --author "…" answered.jsonl
uv run python -m nona.bench.extraction score --split dev   # accuracy per field and the loss from raw, with CIs
```
