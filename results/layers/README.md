# What each layer adds, on `dev`

The published comparison ([`results/published/`](../published/), on the frozen `test` split) shows that most of
Nona's gain over the other tools comes with the NER model. This page takes Nona apart on the `dev` split, to
show what its own layers add to that model
([#223](https://github.com/yosrkharrat/Nona/issues/223)).

| System | `nona bench` name | What runs | Leak rate [95% CI] | Held-out names [95% CI] | Over-masking | Distractors masked |
|---|---|---|---|---|---|---|
| Nona without the model | `nona-lib` | patterns, gazetteer, context rules, linking | 30.4% (157/516) [26.6, 34.5] | 76.1% (156/205) [69.8, 81.4] | 0.0% (2/4761) | 1.3% (2/155) |
| The model alone | `gliner` | GLiNER, Nona's labels and threshold | 39.1% (202/516) [35.0, 43.4] | 14.1% (29/205) [10.0, 19.6] | 6.1% (289/4761) | 6.5% (10/155) |
| The model and Nona's patterns | `gliner-structured` | GLiNER and the structured recognizers, nothing else | 8.5% (44/516) [6.4, 11.3] | 14.1% (29/205) [10.0, 19.6] | 6.0% (284/4761) | 9.0% (14/155) |
| **Nona** | `nona-ner-lib` | all of it, as shipped | 4.1% (21/516) [2.7, 6.1] | 9.8% (20/205) [6.4, 14.6] | 1.4% (65/4761) | 5.8% (9/155) |

The intervals are Wilson score intervals over mentions, as on the [results page](../README.md).

**What it says.**

- The model alone sends every phone, e-mail and bank number: it is asked for people, places and organizations
  only. Next to Nona's patterns it leaks 8.5% of the direct identifiers.
- Nona's name layers (gazetteer, span cleaning and retyping, the de-Arabizi'd view, linking, look-ahead) take
  that to 4.1%, and over-masking from 6.0% of the other tokens to 1.4%.
- On held-out names, the names in neither the gazetteer nor the tuning, the gain is smaller: 29 leaks become
  20 out of 205, and the two intervals overlap.

**What it doesn't say.**

- **`dev` is the split Nona's rules were tuned on**, so this comparison favours Nona. The model's two rows
  were tuned on nothing. On `test`, Nona itself leaks 8.4%, not 4.1%. `test` was not run for this page.
- The two model rows write `<PERSON>`, `<PHONE>`…, one tag per type: they link nothing and restore nothing, so
  only leaks and over-masking are compared here.
- An organization is written as it is in every row, as under Nona's default policy.

## How it was made

On 2026-12-16 on an Apple M4 (macOS, Python 3.12, the pinned model), at commit `03fcd0f`, every system
called as a library (none through the proxy):

```
uv run nona bench --split dev --systems nona-lib --out results/layers
uv run nona bench --split dev --systems gliner,gliner-structured --out results/layers
uv run nona bench --split dev --systems nona-ner-lib --out results/layers
```

| File | What |
|---|---|
| `dev-<system>.json` | each run's summary (`nona bench` output) |

`tests/bench/test_layers.py` holds the table to these files. Remake them together, in their own commit, when
the model, the dataset or detection changes.
