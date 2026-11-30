# S5.4 `nona serve`, `nona.yaml`, `/v1/nona/anonymize` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `nona serve --config nona.yaml` starts the proxy from a validated config, with the NER model loaded before the port opens; `nona scan` and `Nona.from_config` read the same file; `POST /v1/nona/anonymize` answers loopback clients (issue #114). Also fixes #121 (a failure during cancellation re-raised to uvicorn with its message).

**Architecture:** A new `nona.config` module (outside `core`, which may not import pydantic) parses YAML with a duplicate-key-rejecting safe loader into strict pydantic models, then builds the recognizers once (NER model included) and one `Nona` per policy profile, all sharing recognizers and one `DetectionCache`. `create_app` takes the profiles; `X-Nona-Policy` and the inspection route pick one. The CLI wires config → profiles → app → `uvicorn.run` with the access log off and stdlib logging formatted without exception text.

**Tech Stack:** pydantic 2 (strict, `extra="forbid"`), PyYAML 6.0.3 (`yaml.SafeLoader` subclass), uvicorn, FastAPI, structlog.

**Spec:** `docs/design/02-api.md` §1 (headers, errors), §2 (`/v1/nona/anonymize`), §4 (CLI), §5 (`nona.yaml`); `docs/adr/0003-fail-closed.md` (last consequence, #109); issues #114 (body + carried-over comment from #113) and #121.

## Global Constraints

- Config is read only from `--config` / the `from_config` argument; never an implicit `./nona.yaml`. A named file that doesn't exist is an error. The path loaded (or "defaults") is logged at startup.
- `detection.ner: required | disabled`; left out = `required`; empty, `null`, a YAML boolean (`off`, `no`, `false`) or any other value = config error.
- Under `required`, a missing `ner` extra or unpulled/broken weights make `nona serve` exit non-zero and `Nona.from_config` raise, whatever `on_detector_error` says. Two distinct messages: the extra's install hint (`_INSTALL_HINT`) vs `run \`nona models pull\``. The model loads before the port opens.
- Under `disabled`: a warning at startup; `/healthz` says `"ner": false`.
- Unknown keys anywhere are config errors (a typo in `denylist` must not silently unmask).
- Keys documented in 02 §5 whose feature isn't built yet are config errors when set to anything but today's behaviour: `custom_recognizers` non-empty (FR-4), `on_detector_error` other than `reject` (fail-open opt-in), `logging.log_bodies: true`, `detection.languages` other than the full `[fr, en, ar, aeb]` set, `detection.ner_model` other than the pinned `GLINER.repo`. `sessions:` is validated and inert (stateful mode needs `X-Nona-Session`, v0.2). Each message names the key and says it isn't supported in this version.
- uvicorn runs with `access_log=False` (the access log prints paths and query strings). No log line, exception message, span or metric label carries request text (deep dive G, FR-19).
- `/v1/nona/anonymize` returns original values: it answers only clients whose address is loopback (`ipaddress.ip_address(host).is_loopback`) and doesn't exist under `server.inspection_api: false`. Both cases are an ordinary `404 nona_not_found`.
- New runtime dependency `pyyaml>=6` (6.0.3 is already in `uv.lock`, published 2025-09-25: well past the two-week rule). `uv lock` with `--frozen`-safe flow; no other version moves.
- Conventional Commits, author Yosr only, no Co-Authored-By trailer (memory: commit attribution). ruff line length 110; pyright strict on `src/nona/core`.

## Review Focus

1. YAML 1.1 booleans: `ner: off` parses as `False`; it must be a config error, not "disabled". Test in Task 1.
2. Duplicate keys (`ner: required` then `ner: disabled` in one mapping): PyYAML keeps the last one silently; must be a config error naming the key and line. Test in Task 1.
3. The 02 §5 example file, copied verbatim, must load (so the doc can't drift from the loader). Test in Task 1 extracts the fenced YAML from the doc.
4. A non-loopback client (`TestClient(client=("10.0.0.5", 1234))`) on `/v1/nona/anonymize` gets 404 and nothing in the response quotes the text. Test in Task 2.
5. A group of a failure (`RuntimeError` quoting gold text) and a `CancelledError` reaching the middleware: what propagates to uvicorn holds no failing member, and its formatted traceback doesn't contain the gold text. Test in Task 3.

---

### Task 1: `nona.config`, profiles, `Nona.from_config`

**Files:**
- Create: `src/nona/config.py`, `tests/test_config.py`
- Modify: `pyproject.toml` (+ `pyyaml>=6` runtime dep, comment why), `uv.lock`, `src/nona/core/pipeline.py` (`Nona.from_config`), `src/nona/models.py` (`load_ner_model` checks `_has_gliner()` before `check()`, so a missing extra gets the install hint, not "pull"), `docs/design/02-api.md` §5 (comment out the `custom_recognizers` example with "later, FR-4"; note which keys are inert or fixed in v0.1), `src/nona/proxy/settings.py` (+ `inspection_api: bool = True`)

**Interfaces:**
- Produces:
  - `class ConfigError(ValueError)`: every config problem; message names the key path (`detection.ner`) and, for parse errors, the line. Never quotes a value from `allowlist`/`denylist` (they can be personal data).
  - `class NonaConfig(BaseModel)` with nested `upstream`, `server`, `detection`, `policies: dict[str, dict[EntityType, Policy]]`, `on_detector_error`, `logging`, `observability`, `sessions`; all models `ConfigDict(extra="forbid", strict=True)` (strict so `ner: false`, `port: "8787"` fail). Defaults = 02 §5 values.
  - `load_config(path: Path | None) -> NonaConfig`: `None` → defaults; missing file, unreadable, not UTF-8, not a mapping, duplicate key, schema error → `ConfigError`. An empty file → defaults.
  - `@dataclass(frozen=True) class Loaded: config: NonaConfig; profiles: dict[str, Nona]; ner: bool; settings: ProxySettings; source: Path | None`
  - `build(config: NonaConfig, source: Path | None = None) -> Loaded`: recognizers = `default_recognizers()` + `NerRecognizer(load_ner_model(), threshold=detection.ner_threshold)` under `required` (raises `ModelError` unchanged); one shared `DetectionCache`; one `Nona(recognizers, policies=DEFAULT_POLICIES | profile, allowlist=, denylist=, cache=)` per profile; `default` always present (defaults if not configured). `Nona`'s allow/deny clash `ValueError` → `ConfigError`.
  - `ProxySettings` fields mapped: `upstream.base_url/timeout_s`, `detection.detector_timeout_ms`, `server.inspection_api`, `observability.metrics/otlp_endpoint/sample_ratio`, `logging.level` (new `ProxySettings.log_level: Literal["debug", "info", "warning", "error"] = "info"`, used by `Telemetry.from_settings`).
  - `Nona.from_config(path: str | os.PathLike[str] | None = None, *, policy: str = "default") -> Nona` (classmethod; lazy `from nona.config import ...` inside, documented as the one place core reaches up, as the architecture test allows `nona.config`). Unknown `policy` → `ConfigError`.
  - Policy profiles merge **over** `DEFAULT_POLICIES` (a profile listing only `PERSON` still redacts `CARD`). Profile names match `[A-Za-z0-9_-]{1,64}` (they arrive in a header).

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py` (write YAML to `tmp_path`):
  - `test_defaults_without_file`: `load_config(None) == NonaConfig()`; `detection.ner == "required"`, `server.host == "127.0.0.1"`, `server.port == 8787`.
  - `test_missing_named_file_is_an_error`: `ConfigError`, message contains the path.
  - `test_doc_example_loads`: extract the ```` ```yaml ```` block under `## 5.` of `docs/design/02-api.md`, `load_config` it without error.
  - `test_ner_values` parametrized: `"ner: disabled"` → `"disabled"`; `"ner:"`, `"ner: null"`, `"ner: off"`, `"ner: false"`, `"ner: yes"`, `"ner: Required"`, `"ner: ''"` → `ConfigError` mentioning `detection.ner`.
  - `test_duplicate_key_rejected`: `"detection:\n  ner: required\n  ner: disabled\n"` → `ConfigError` mentioning `ner` and `line 3`.
  - `test_unknown_key_rejected` parametrized: top-level `detecton:`, nested `detection: {denylst: [x]}` → `ConfigError` naming the path.
  - `test_not_yet_supported` parametrized: `custom_recognizers: [{name: a, type: CUSTOM, pattern: x}]`, `on_detector_error: allow`, `logging: {log_bodies: true}`, `detection: {languages: [fr]}`, `detection: {ner_model: other/model}` → `ConfigError` containing `"not supported in this version"`.
  - `test_not_a_mapping` (`"- a\n- b\n"`, `"just text"`) and `test_unsafe_tag` (`"!!python/object/apply:os.system [echo]"`) → `ConfigError`.
  - `test_denylist_value_not_quoted`: `allowlist: [Projet Zeta]`, `denylist: [Projet Zeta]` → `ConfigError` whose message doesn't contain `"Zeta"`.
  - `test_build_disabled` : `build(load_config(<ner: disabled>))` → `ner is False`; `profiles["default"].anonymize("Appelle Ahmed Ben Salem au +216 22 123 456").text == "Appelle PERSON_1 au PHONE_1"`.
  - `test_profiles_merge_over_defaults`: profile `strict: {PERSON: redact}` → `profiles["strict"]` redacts the name and still redacts a Luhn-valid card; `profiles["default"]` pseudonymizes the name; both share one `cache`.
  - `test_profile_unknown_type_or_policy`: `policies: {default: {PERSONNE: keep}}` and `{default: {PERSON: hide}}` → `ConfigError`.
  - `test_required_without_extra` (monkeypatch `nona.models._has_gliner` → `False`) → `ModelError` whose message is `_INSTALL_HINT`-based (contains `nona-proxy[ner]`), not `models pull`.
  - `test_required_without_weights` (monkeypatch `_has_gliner` → `True`, `NONA_MODELS_DIR=tmp_path`) → `ModelError` containing `nona models pull`.
  - `test_settings_mapped`: a file setting every mapped field → `Loaded.settings` equal to the expected `ProxySettings`.
  - `test_from_config`: `Nona.from_config(path)` with `ner: disabled` anonymizes; `policy="nope"` → `ConfigError`.

- [ ] **Step 2: Run, expect failures** — `uv run pytest tests/test_config.py -q` → ImportError on `nona.config`.

- [ ] **Step 3: Implement** `src/nona/config.py`, the `pyyaml` dependency (`uv add 'pyyaml>=6'` must not move other pins: diff `uv.lock` and keep only the pyyaml lines), `Nona.from_config`, the `load_ner_model` hint order, `ProxySettings.inspection_api`, and the 02 §5 edit. Duplicate keys: a `SafeLoader` subclass overriding `construct_mapping` that raises on a repeated key with `node.start_mark.line + 1`. Map pydantic errors to `ConfigError` by `loc` only (never `input`). The "not supported in this version" checks are field validators.

- [ ] **Step 4: Run** `uv run pytest tests/test_config.py tests/test_architecture.py tests/test_models.py -q` → pass; `uv run pyright` and `uv run ruff check . && uv run ruff format --check .` clean.

- [ ] **Step 5: Commit** `feat(config): nona.yaml loader, policy profiles, Nona.from_config (#114)`.

### Task 2: Profiles in the app, `/v1/nona/anonymize`

**Files:**
- Modify: `src/nona/proxy/app.py`, `src/nona/proxy/chat.py` (policy lookup), `src/nona/proxy/telemetry.py` (`ROUTES` += `/v1/nona/anonymize`; `RequestObserver.durations() -> dict[str, float]` snapshot of per-stage seconds), `docs/design/02-api.md` §1 (`X-Nona-Policy` row: unknown profile → 400)
- Create: `src/nona/proxy/inspect.py`, `tests/proxy/test_inspect.py`
- Modify tests: `tests/proxy/test_chat.py` (policy header), `tests/proxy/test_fr19.py` (sweep the inspection route)

**Interfaces:**
- Consumes: `ProxySettings.inspection_api`; `chat.anonymize(nona, texts, timeout_s, slots, watch)`; `chat._read` body cap.
- Produces:
  - `create_app(settings, nona: Nona | Mapping[str, Nona], *, ner, telemetry=None)`: a bare `Nona` means `{"default": nona}`; a mapping without `"default"` → `ValueError`. Existing callers keep working.
  - `chat.complete` picks `profiles[request.headers.get("x-nona-policy", "default")]`; unknown → the existing 400 `nona_invalid_request` `"unknown X-Nona-Policy profile"` (message never echoes the value).
  - `inspect.anonymize_route(request, settings, profiles, slots, telemetry) -> Response`, registered at `POST /v1/nona/anonymize` only when `settings.inspection_api`.
- Behaviour of the route: client not loopback (or `request.client` is `None` / not an IP) → `NonaError(404, "nona_not_found", "Not Found", "invalid_request_error")`, checked before reading the body. Body = JSON object `{text: str, policy: str = "default", language_hint: str | None = None}`, extra keys forbidden, `language_hint` in `{fr, en, ar, aeb}` or null (accepted, no effect yet); invalid → 400 by path only. Unknown policy → 400. Same body cap (413), same slots and deadline (503/504) as chat. Response 200:
  `{"text", "entities": [{"placeholder", "type", "start", "end", "value", "score", "detector", "owner"} ...], "timing_ms": {"normalize", "detect", "link", "rewrite"}}` — one item per mention of each pseudonymized entity, then each redacted span with `placeholder` as written in the text (`[CARD]`) and `owner: null`, sorted by `start`; `value = text[start:end]`; timing ints from `durations()`. `record.messages = 1`, `record.entities` counted as chat does. Response headers: request id only (no `X-Nona-Entities` needed).

- [ ] **Step 1: Failing tests** in `tests/proxy/test_inspect.py` (TestClient with `client=("127.0.0.1", 50000)` unless stated):
  - `test_anonymize_shape`: text `"Appelle Ahmed Ben Salem au +216 22 123 456"` → `text == "Appelle PERSON_1 au PHONE_1"`; entities `[{"placeholder": "PERSON_1", "type": "PERSON", "start": 8, "end": 23, "value": "Ahmed Ben Salem", ...}, {"placeholder": "PHONE_1", "type": "PHONE", "value": "+216 22 123 456", ...}]`; every `score` in `[0, 1]`, `detector` a non-empty string, `owner` null; `timing_ms` has the four keys as non-negative ints.
  - `test_email_owner`: `"Ahmed Ben Salem: ahmed.bs@gmail.com"` → the EMAIL item's `owner == "PERSON_1"`.
  - `test_redacted_listed`: a Luhn-valid card → an item with `placeholder == "[CARD]"`, `type == "CARD"`.
  - `test_policy_profile`: app built with `{"default": Nona(), "strict": Nona(policies={PERSON: REDACT, CARD: REDACT})}`; `policy: "strict"` → text has `[PERSON]`; `policy: "nope"` → 400 `nona_invalid_request`, body doesn't contain `"nope"`.
  - `test_not_loopback_is_404` parametrized `client=("10.0.0.5", 1)`, `("testclient", 1)` → 404 `nona_not_found`; response text doesn't contain `"Ahmed"`.
  - `test_ipv6_loopback_allowed`: `client=("::1", 1)` → 200.
  - `test_inspection_off`: `ProxySettings(inspection_api=False)` → 404 from loopback.
  - `test_invalid_body` parametrized `{}`, `{"text": 1}`, `{"text": "x", "extra": 1}`, `{"text": "x", "language_hint": "de"}`, `b"[1]"` → 400 `nona_invalid_request`; message never contains `"x"` as a quoted value.
  - `test_detector_failure_fails_closed`: a `Nona` whose recognizer raises → 503 `nona_detector_unavailable`.
  - In `tests/proxy/test_chat.py`: `test_policy_header_selects_profile` (strict profile → upstream sees `[PERSON]`) and `test_unknown_policy_rejected` (400, upstream not called).
  - In `tests/proxy/test_fr19.py`: post each dev conversation's first turn to `/v1/nona/anonymize` (loopback client) inside the existing sweep; the existing assertions over spans, logs and metrics then cover it.

- [ ] **Step 2: Run, expect failures** — `uv run pytest tests/proxy -q`.

- [ ] **Step 3: Implement** as specified above. The body model is a pydantic `BaseModel` with `extra="forbid"`, `strict=True`; reuse the app's `RequestValidationError` handler for path-only messages.

- [ ] **Step 4: Run** `uv run pytest tests/proxy -q` → pass; pyright, ruff clean.

- [ ] **Step 5: Commit** `feat(proxy): policy profiles and POST /v1/nona/anonymize, loopback only (#114)`.

### Task 3: #121, keep only the stop when re-raising

**Files:**
- Modify: `src/nona/proxy/app.py` (middleware `except BaseException` branch), `tests/proxy/test_telemetry.py` (or the file holding the cancellation tests)

**Interfaces:**
- Produces: `telemetry.stop_part(exc: BaseException) -> BaseException`: `exc` itself when `stopped(exc)`; else for a `BaseExceptionGroup`, `exc.split(Exception)[1]` (never `None` there: a group reaching this branch has a non-`Exception` member). The middleware logs and counts as today, then `raise stop_part(exc) from None` when it differs from `exc`, else bare `raise`.

- [ ] **Step 1: Failing test** `test_failure_during_cancellation_reraises_only_the_stop`: an app whose route raises `BaseExceptionGroup("g", [RuntimeError("Ahmed Ben Salem 22 123 456"), asyncio.CancelledError()])`; drive it through `httpx.ASGITransport` (or call the ASGI app directly) and catch what escapes. Assert: what escapes contains no `Exception` member; `"".join(traceback.format_exception(escaped))` contains neither `"Ahmed"` nor `"22 123 456"`; the log line still has `outcome == "internal_error"` and `error_type == "RuntimeError"`. Also `test_plain_cancellation_reraised_unchanged`: a bare `CancelledError` escapes as the same object.

- [ ] **Step 2: Run, expect failure** (the gold text is in the traceback today).

- [ ] **Step 3: Implement** `stop_part` and the re-raise.

- [ ] **Step 4: Run** `uv run pytest tests/proxy -q` → pass. Mutation check: revert the re-raise (copy `app.py` to the scratchpad first, never `git checkout` it) and confirm the new test fails.

- [ ] **Step 5: Commit** `fix(proxy): a failure during cancellation reaches uvicorn without its message (#121)`.

### Task 4: `nona serve` and `nona scan`

**Files:**
- Modify: `src/nona/cli.py`, `src/nona/proxy/telemetry.py` (`LOG_FIELDS`: events `startup`, `ner_disabled`, `exposed_host`; fields `config` (`_matches` on `^(defaults|/.{0,1023})$`, an absolute path), `ner` (bool), `profiles` (count), `host_loopback` (bool)), `docs/design/02-api.md` §4 (`--format text|json`; `html` later with the FR-18 page), `docs/design/06-build-plan.md` (S5 progress row stays "in progress" until #115)
- Create: `src/nona/serve.py` (startup and logging setup, keeps `cli.py` thin), `tests/test_serve.py`; extend `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_config`, `build`, `Loaded`, `ConfigError`, `ModelError`, `create_app`, `Telemetry.from_settings`.
- Produces:
  - CLI: `nona serve [--config PATH] [--port N] [--upstream URL]` (flags override the file); `nona scan <file|-> [--config PATH] [--format text|json]`.
  - `serve.run(loaded: Loaded, *, host: str, port: int, uvicorn_run: Callable[..., None] = uvicorn.run) -> None`: logs `startup` (`config`, `ner`, `profiles`), `ner_disabled` warning under `disabled`, `exposed_host` warning when `host` isn't loopback; installs stdlib logging via `logging.config.dictConfig` with one stderr handler whose formatter is `SafeFormatter` (`formatException` returns only the exception class chain, e.g. `RuntimeError`; `httpx` and `httpcore` loggers at `WARNING`); then `uvicorn_run(app, host=, port=, access_log=False, log_config=None, server_header=False)`.
  - `class SafeFormatter(logging.Formatter)`.
  - Exit codes: `ConfigError` or `ModelError` → message on stderr, return 2 for config, 1 for model; the port is never opened (`uvicorn_run` not called).
  - `scan`: one text (whole file, UTF-8; `-` = stdin) through `loaded.profiles["default"]`; `text` prints the anonymized text; `json` prints the `/v1/nona/anonymize` response shape minus `timing_ms` (reuse the entity-list builder from `inspect.py`, moved to a function both import: `inspect.entity_items(anonymized: Anonymized, text: str) -> list[dict[str, object]]`).

- [ ] **Step 1: Failing tests:**
  - `tests/test_serve.py::test_serve_passes_safe_uvicorn_options`: `run(build(<ner: disabled>), host="127.0.0.1", port=8787, uvicorn_run=fake)` → `fake` got `access_log=False`, `log_config=None`, `host`, `port`; the app's `/healthz` (via TestClient on the captured app) says `"ner": false`.
  - `test_startup_logs`: captured log stream has a `startup` line with `config` = the absolute path and a `ner_disabled` warning; `0.0.0.0` adds `exposed_host`.
  - `test_safe_formatter_drops_exception_text`: `logging.getLogger("uvicorn.error").exception(...)` while handling `RuntimeError("Ahmed Ben Salem")` → output contains `RuntimeError`, not `Ahmed`.
  - `tests/test_cli.py::test_serve_missing_config` → exit 2, stderr names the file, `uvicorn.run` (monkeypatched) not called.
  - `test_serve_model_missing` (`ner` left out, `_has_gliner` → `False`) → exit 1, stderr contains `nona-proxy[ner]`; with `_has_gliner` → `True` and an empty `NONA_MODELS_DIR` → stderr contains `nona models pull`; `uvicorn.run` not called in either.
  - `test_serve_flags_override`: `--port 9000 --upstream https://up.test/v1` → captured port 9000 and the app's `settings.upstream_base_url == "https://up.test/v1"`.
  - `test_scan_text` and `test_scan_json` on a temp file and on stdin (`-`), config `ner: disabled`.

- [ ] **Step 2: Run, expect failures.**

- [ ] **Step 3: Implement** `serve.py` and the CLI subcommands.

- [ ] **Step 4: Run the whole suite** `uv run pytest -q`, pyright, ruff. Then one real smoke run, after checking no other dev server is up (`ps -axo pid,command | grep -E "uvicorn|nona serve" | grep -v grep`): `uv run nona serve --config <scratchpad>/nona.yaml` with `ner: disabled` in the background, `curl -s 127.0.0.1:8787/healthz`, a `/v1/nona/anonymize` call, a chat call to an unreachable upstream (expect 502 JSON with request id), then stop it and confirm nothing in its stderr quotes the request text.

- [ ] **Step 5: Commit** `feat(cli): nona serve and nona scan from nona.yaml (#114)`.
