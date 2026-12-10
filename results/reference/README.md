# Dev reference for the image's "as shipped" check

The published numbers ([`results/published/`](../published/)) were measured on a Mac. The release image runs
the same pinned model on Linux CPU torch. The image check on PRs (`.github/workflows/image.yml`) runs
`nona bench --split dev --systems nona-ner` inside the image and compares it with these files
(`python -m nona.bench.reference`). Identical counts and per-mention outcomes pass; any difference fails and is
listed. `test` is never run for this.

| File | What |
|---|---|
| `dev-nona-ner.json` | the run's summary (`nona bench` output) |
| `dev-nona-ner.outcomes.jsonl` | its per-mention file (`raw/dev-nona-ner.jsonl`, renamed: `results/**/raw/` is ignored) |

Made on 2026-12-10 on an Apple M4 (macOS, Python 3.12, torch 2.15.0, the pinned model) at commit `4228f14`:

```
uv run nona bench --split dev --systems nona-ner --out <dir>
```

Dev leak rate 4.1% (21/516), over-masking 1.4% (65/4761).

Remake it only on purpose (a model, dataset or detection change), in its own commit with the reason, never to
make the image check pass.
