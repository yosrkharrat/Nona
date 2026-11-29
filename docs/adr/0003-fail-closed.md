# ADR-0003 — Fail closed

- Status: **Accepted**. Amended 2026-11-29 (#109): a missing NER model refuses to start (last consequence).
- Date: 2026-11-14

## Context
The detector can crash, time out, or fail to load its model. The proxy then has to either forward the
request unscrubbed (fail open) or refuse it (fail closed).

## Decision
**Fail closed by default** (`on_detector_error: reject`): return HTTP 503 `nona_detector_unavailable` in the OpenAI error
shape, and send nothing upstream. Fail-open exists only as an explicit, loudly logged opt-in for local development
against a local upstream such as Ollama.

## Consequences
- A privacy tool that silently forwards raw data on error would be worse than no tool at all, because it creates false confidence.
- Availability now depends on the detector, so `/healthz` gates readiness and the detector timeout is configurable.
- A missing NER model counts as a detector that can't load (#109): `nona serve` refuses to start rather than run at the
  gazetteer-only leak rate. This holds whatever `on_detector_error` says: the fail-open opt-in covers errors while
  serving, not a model that was never there. Running without the model is a choice written in the config
  (`ner_model: null`), never a fallback.
