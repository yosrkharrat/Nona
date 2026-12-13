# LLM Guard baseline environment

`nona bench --systems llmguard` compares Nona with [LLM Guard](https://github.com/protectai/llm-guard)'s
`Anonymize` scanner, default settings (04 §F, #146). LLM Guard 0.3.16 pins `transformers==4.51.3` and Python
< 3.13, while Nona's `ner` extra runs transformers 5, so it lives in its own environment. `nona bench` starts
[`llmguard_worker.py`](../../src/nona/bench/systems/llmguard_worker.py) there and exchanges one JSON line per
conversation with it.

## Set it up (once, ~1.6 GB)

From the repository root:

```bash
uv venv --python 3.12 .venv-llmguard
uv pip install --python .venv-llmguard --torch-backend cpu --require-hashes -r bench/llmguard/requirements.txt
.venv-llmguard/bin/python -I src/nona/bench/systems/llmguard_worker.py --fetch   # its model, ~740 MB
uv run nona bench --systems llmguard --split dev
```

- `requirements.txt` pins every package with its hashes, CPU-only torch, and the two spaCy models the
  scanner loads (English and Chinese, its two languages). Without them LLM Guard would run `spacy download`,
  an unpinned install; the worker refuses to start instead.
- `--fetch` downloads the scanner's model at the revision LLM Guard itself pins, safetensors only, into the
  Hugging Face cache. Benchmark runs are offline (`HF_HUB_OFFLINE=1`): nothing else is downloaded.
- `.venv-llmguard` is ignored by git. Elsewhere, point `NONA_LLMGUARD_PYTHON` at that environment's python
  (a git worktree, for example).
- `uv run pytest -m llmguard` checks it on real text; CI doesn't run it.

## Update it

Edit `requirements.in`, then regenerate with the same cutoffs as `pyproject.toml`'s `exclude-newer` and
`exclude-newer-package`:

```bash
uv pip compile bench/llmguard/requirements.in --universal --python-version 3.12 \
  --exclude-newer 2026-11-09T00:00:00Z --exclude-newer-package filelock=2026-11-22T02:16:00Z \
  --generate-hashes --torch-backend cpu -o bench/llmguard/requirements.txt
```

## Known advisories

llm-guard 0.3.16 pins `transformers==4.51.3` and `json-repair==0.44.1`, and its `presidio-anonymizer==2.2.358`
holds cryptography below 44.1, so this environment carries 26 published advisories that can't be fixed here.
[`osv-scanner.toml`](osv-scanner.toml) lists each one with why it doesn't reach a benchmark run, until
2027-06-13; OSV-Scanner and OpenSSF Scorecard read it (#191). After recompiling, drop the IDs that no longer
apply. When an entry expires, look for a newer llm-guard before renewing it.
