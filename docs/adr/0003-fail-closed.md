# ADR-0003 — Fail closed

- Status: **Accepted**. Amended 2026-11-29 (#109): a NER model missing or failing to load at startup makes `nona serve` exit and `Nona.from_config` fail, unless the config says `detection.ner: disabled` (last consequence).
- Date: 2026-11-14

## Context
The detector can crash, time out, or fail to load its model. The proxy then has to either forward the
request unscrubbed (fail open) or refuse it (fail closed). Since #109, a model that is missing or fails to load at startup
stops the process instead, unless the config says `detection.ner: disabled` (last consequence); the decision below covers failures while serving.

## Decision
**Fail closed by default** (`on_detector_error: reject`): return HTTP 503 `nona_detector_unavailable` in the OpenAI error
shape, and send nothing upstream. Fail-open exists only as an explicit, loudly logged opt-in for local development
against a local upstream such as Ollama.

## Consequences
- A privacy tool that silently forwards raw data on error would be worse than no tool at all, because it creates false confidence.
- Availability now depends on the detector, so `/healthz` gates readiness and the detector timeout is configurable.
- A NER model that is missing or fails to load at startup (#109) makes `nona serve` exit, and `Nona.from_config` (so
  `nona scan` too) raise, rather than run at the gazetteer-only leak rate. This holds whatever `on_detector_error` says: the fail-open opt-in covers errors while
  serving, not a model that was never there. Running without the model is a choice written in the config
  (`detection.ner: disabled`), never a fallback: an empty or unknown value is a config error. The rule covers what
  reads the config (`nona serve`, `nona scan`, `Nona.from_config`); code that builds `Nona(...)` from recognizers it
  picks has made that choice itself.
