# End-to-end test against a local model

`test_ollama.py` starts the real `nona serve` (NER disabled, debug logs) in front of a local Ollama and checks,
with a fixed seed at `temperature: 0`, that:

- the streamed answer and the JSON answer, restored by Nona, both equal what the library's `restore` gives for
  the model's raw answer to the same anonymized request;
- none of the synthetic personal values appears in the server's log (FR-19);
- the test's own server starts, is reported when it exits, and is stopped afterwards.

It is not run in CI, nor by a plain `pytest`: the `e2e` marker is deselected unless `-m e2e` names it
(`tests/conftest.py`), and the module is skipped unless both variables below are set.

## Variables

- `NONA_E2E_UPSTREAM`: Ollama's OpenAI-compatible base URL, for example `http://127.0.0.1:11434/v1`.
- `NONA_E2E_MODEL`: the model to ask, `qwen2.5:0.5b`.

The test never starts, stops or pulls anything in Ollama; it fails with a message if Ollama isn't reachable or
the model isn't listed.

## Ollama

```bash
OLLAMA_HOST=127.0.0.1:11434 ollama serve &   # in the background
ollama pull qwen2.5:0.5b                      # once, about 400 MB
```

Run the test:

```bash
NONA_E2E_UPSTREAM=http://127.0.0.1:11434/v1 NONA_E2E_MODEL=qwen2.5:0.5b uv run pytest -m e2e -v
```

Stop Ollama afterwards:

```bash
pkill -f "ollama serve"
```
