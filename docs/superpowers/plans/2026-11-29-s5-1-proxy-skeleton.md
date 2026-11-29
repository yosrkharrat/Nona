# S5.1 Proxy skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The first code of `nona.proxy` (issue #111): a payload walker, OpenAI-shaped errors, a shared upstream client, `/healthz` and `GET /v1/models`, all tested, with no chat route yet (#112).

**Architecture:** The walker lives in `nona.core` and works on the raw JSON body (`dict`), so unknown OpenAI fields pass through byte-for-byte and core stays free of web dependencies. `nona.proxy` validates the shape with permissive pydantic models, owns the FastAPI app, the error handlers and one `httpx.AsyncClient` opened in the app lifespan.

**Tech Stack:** FastAPI, uvicorn, httpx, pydantic v2 (runtime deps, not an extra); respx (dev). Python 3.11–3.13, uv, pytest, ruff, pyright.

> **Amended in review (PR #116):** the code differs from this plan where review found leaks. Tool-argument keys and 6+ digit numbers are texts; refusals, `custom.input`, `prediction.content` and the identifier fields are scanned; unknown shapes raise `MalformedPayloadError`; the exception is `UnsupportedContentError`; audio and file parts are always refused. `src/nona/core/walker.py` and 02 §1 are the reference.

**Spec:** `docs/design/02-api.md` §1 (fields, headers, errors), `docs/design/03-architecture.md` §2 and §6, ADR-0003, issue #111.

## Global Constraints

- New dependencies resolve under `[tool.uv] exclude-newer = "2026-11-09T00:00:00Z"`; don't move that date. Run `uv lock` then `uv sync`; never `--frozen` together with an edited `pyproject.toml`.
- Proxy deps go in `[project] dependencies` (the pyproject comment already plans "M3 proxy (fastapi, uvicorn, httpx)" as runtime deps). `respx` goes in the `dev` group.
- `nona.core` stays pure: add `fastapi`, `starlette`, `pydantic`, `uvicorn` to `FORBIDDEN` in `tests/test_architecture.py`. pyright strict on `src/nona/core` (so the walker is strictly typed); standard elsewhere.
- Never put request text, header values or the API key into an error message, exception text or log line (deep dive G). Error bodies use exactly `{"error": {"message", "type", "code", "param": null}}`.
- Commits: Conventional Commits, author Yosr only, no Co-Authored-By trailer.
- ruff line length 110.

## Review Focus

1. A request pydantic rejects (missing `messages`, bad role): FastAPI's default 422 body echoes the input (`"input": "<user text>"`), which would hand PII back and into logs → our handler returns 400 `invalid_request_error`, code `nona_invalid_request`, with field paths only. Test in Task 3.
2. `tool_calls[].function.arguments` that are not valid JSON (models do emit broken JSON) → the whole string is treated as one text and still anonymized, never skipped. Test in Task 1.
3. Deprecated `function_call.arguments` (older SDK callers) carries the same PII as `tool_calls` → walked the same way. Test in Task 1.
4. Upstream down or slow on `/v1/models` → 502 `nona_upstream_unavailable` / 504 `nona_upstream_timeout` in the OpenAI shape, not a raw 500 traceback. Test in Task 3.
5. Non-text content parts other than `image_url` (`input_audio`, `file`) → always 422 `nona_unsupported_content` (amended in review: `on_image: passthrough` covers images only), never forwarded unscanned. Test in Task 1.

---

### Task 1: Payload walker in `nona.core`

**Files:**
- Create: `src/nona/core/walker.py`
- Test: `tests/core/test_walker.py`
- Modify: `tests/test_architecture.py` (FORBIDDEN += `fastapi`, `starlette`, `pydantic`, `uvicorn`)

**Interfaces:**
- Produces:
  - `JSON = dict[str, "JSON"] | list["JSON"] | str | int | float | bool | None` (type alias)
  - `class UnsupportedContent(ValueError)`: attribute `part_type: str`; message names the part type only.
  - `request_texts(body: dict[str, JSON], *, on_image: Literal["reject", "passthrough"] = "reject") -> list[str]`
  - `replace_request_texts(body: dict[str, JSON], texts: Sequence[str], *, on_image=...) -> dict[str, JSON]` returns a deep copy; `len(texts)` must equal `len(request_texts(body))` else `ValueError`.
  - `restore_response(body: dict[str, JSON], restore: Callable[[str], str]) -> dict[str, JSON]` returns a deep copy.

**Text order** (it is the conversation order fed to `Nona.anonymize_messages`, so it decides placeholder numbering; pin it):
for each message in order: `name` (if a string), then `content` (string → one text; list → each part with `type == "text"` in order), then each `tool_calls[i].function.arguments`, then `function_call.arguments`; after all messages, top-level `user`. Arguments: if `json.loads` gives a value, its **string values** depth-first in key order (dict keys are not texts); if it doesn't parse, the whole string is one text. Writing back re-serializes parsed arguments with `json.dumps(obj, ensure_ascii=False)`. Fields not listed (`tools`, `model`, `temperature`, unknown keys, `refusal`) are never read or changed. Non-text parts (`image_url`, `input_audio`, `file`, any other type): `reject` raises `UnsupportedContent(part_type)`, `passthrough` leaves them as they are.

`restore_response` applies `restore` to `choices[].message.content` (string), and to each `choices[].message.tool_calls[].function.arguments` and `function_call.arguments` (parsed → string values restored → re-dumped; unparsable → the raw string restored). Everything else (`usage`, `id`, `finish_reason`) untouched.

- [ ] **Step 1: Write the failing tests** in `tests/core/test_walker.py`:
  - `test_texts_in_conversation_order`: messages `[{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]}, {"role": "assistant", "name": "n", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "send", "arguments": "{\"to\": \"x\", \"n\": 1, \"cc\": [\"y\"]}"}}]}, {"role": "tool", "tool_call_id": "t1", "content": "z"}]`, top-level `"user": "u@x.com"` → `["sys", "b", "c", "n", "x", "y", "z", "u@x.com"]`.
  - `test_replace_round_trip_keeps_unknown_fields`: `replace_request_texts(body, request_texts(body)) == body` for a body with `tools`, `response_format`, `"x_unknown": {"k": 1}`, and the input dict is not mutated.
  - `test_replace_writes_back_in_place_order`: replacing with upper-cased texts upper-cases exactly those fields; `json.loads` of the new arguments equals the old with string values upper-cased and the number `1` kept.
  - `test_broken_arguments_are_one_text`: arguments `'{"to": "Sami'` → one text `'{"to": "Sami'`.
  - `test_function_call_arguments_walked`.
  - `test_image_rejected_by_default` (raises `UnsupportedContent`, `part_type == "image_url"`, and the image URL is not in `str(exc)`); `test_audio_and_file_rejected` (parametrized `input_audio`, `file`); `test_image_passthrough_left_untouched`.
  - `test_wrong_text_count_raises`.
  - `test_restore_response_fields`: content and arguments restored, `usage`/`id` identical, `content: None` left `None`; a restored value containing `"` keeps the arguments valid JSON.
- [ ] **Step 2: Run** `uv run pytest tests/core/test_walker.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** `src/nona/core/walker.py` with the signatures above. Use `copy.deepcopy`; narrow `JSON` with `isinstance` (no `Any`, pyright strict). Add the four names to `FORBIDDEN`.
- [ ] **Step 4: Run** `uv run pytest tests/core/test_walker.py tests/test_architecture.py -q && uv run pyright src/nona/core/walker.py tests/core/test_walker.py && uv run ruff check src tests` → all pass, 0 errors.
- [ ] **Step 5: Commit** `feat(core): payload walker for OpenAI chat bodies (#111)`.

### Task 2: Dependencies, schema models and errors

**Files:**
- Modify: `pyproject.toml` (deps `fastapi>=0.115`, `uvicorn>=0.30`, `httpx>=0.27`, `pydantic>=2.7`; dev `respx>=0.21`; update the "Runtime dependencies" comment), `uv.lock`
- Create: `src/nona/proxy/__init__.py` (docstring only), `src/nona/proxy/schema.py`, `src/nona/proxy/errors.py`
- Test: `tests/proxy/__init__.py`, `tests/proxy/test_schema.py`, `tests/proxy/test_errors.py`

**Interfaces:**
- Produces:
  - `schema.ChatCompletionRequest(BaseModel)`, `model_config = ConfigDict(extra="allow")`: `model: str`, `messages: list[ChatMessage]` (min 1), `stream: bool | None = None`, `user: str | None = None`. `ChatMessage` (extra allow): `role: Literal["system", "developer", "user", "assistant", "tool", "function"]`, `content: str | list[ContentPart] | None = None`, `name: str | None = None`. `ContentPart` (extra allow): `type: str`, `text: str | None = None`. Used for **validation only**; the walker gets the original dict.
  - `errors.NonaError(Exception)`: `__init__(self, status: int, code: str, message: str, type: str = "server_error")`; `errors.error_body(code: str, message: str, type: str) -> dict` → `{"error": {"message": ..., "type": ..., "code": ..., "param": None}}`.
  - Codes used in this PR: `nona_invalid_request` (400, `invalid_request_error`), `nona_unsupported_content` (422, `invalid_request_error`), `nona_upstream_unavailable` (502, `server_error`), `nona_upstream_timeout` (504, `server_error`).
- [ ] **Step 1: Add deps**, run `uv lock && uv sync`; `uv run python -c "import fastapi, httpx, respx"` succeeds.
- [ ] **Step 2: Write failing tests**: `test_request_keeps_unknown_fields` (validate a body with `x_unknown`, no error); `test_request_rejects_empty_messages`; `test_request_accepts_developer_role_and_null_content`; `test_error_body_shape` (exact dict).
- [ ] **Step 3: Run** → FAIL; **implement**; **run** `uv run pytest tests/proxy -q` → PASS.
- [ ] **Step 4: Commit** `feat(proxy): dependencies, request schema and OpenAI-shaped errors (#111)`.

### Task 3: App factory, upstream client, `/healthz`, `/v1/models`

**Files:**
- Create: `src/nona/proxy/upstream.py`, `src/nona/proxy/app.py`
- Test: `tests/proxy/test_app.py`
- Modify: `tests/test_architecture.py` (new test: importing `nona.proxy.app` in a subprocess-free way leaves `torch`, `gliner`, `transformers` absent from `sys.modules`; use `importlib` after checking they aren't already loaded, skip if they are)

**Interfaces:**
- Consumes: `NonaError`, `error_body` (Task 2).
- Produces:
  - `upstream.FORWARDED_HEADERS = ("authorization", "openai-organization", "openai-project")`
  - `class Upstream`: `__init__(self, client: httpx.AsyncClient, base_url: str)`; `async def get(self, path: str, headers: Mapping[str, str]) -> httpx.Response`; `async def post_json(self, path: str, body: dict, headers: Mapping[str, str]) -> httpx.Response` (used by #112). Both forward only `FORWARDED_HEADERS` (case-insensitive) and map `httpx.TimeoutException` → `NonaError(504, "nona_upstream_timeout", ...)`, other `httpx.TransportError` → `NonaError(502, "nona_upstream_unavailable", ...)`; messages never include the URL query, headers or body.
  - `@dataclass(frozen=True) class ProxySettings`: `upstream_base_url: str = "https://api.openai.com/v1"`, `upstream_timeout_s: float = 120.0`, `on_image: Literal["reject", "passthrough"] = "reject"`. (#114 builds this from `nona.yaml`.)
  - `create_app(settings: ProxySettings, nona: Nona, *, ner: bool) -> FastAPI`. Lifespan opens one `httpx.AsyncClient(timeout=settings.upstream_timeout_s)` and closes it; `app.state.upstream: Upstream`, `app.state.nona`, `app.state.settings`, `app.state.ner`.
  - Routes: `GET /healthz` → 200 `{"status": "ready", "ner": <bool>}`. `GET /v1/models` → upstream status, body bytes and `content-type` relayed as is.
  - Exception handlers: `NonaError` → its status + `error_body`; `RequestValidationError` → 400 `nona_invalid_request` whose message lists `".".join(loc)` per error and **no `input` values**; `StarletteHTTPException` (404/405) → OpenAI shape with `type: "invalid_request_error"`, code `nona_not_found` / `nona_method_not_allowed`.
- [ ] **Step 1: Write failing tests** (`fastapi.testclient.TestClient` as a context manager so the lifespan runs; `respx.mock` for upstream; `Nona()` with default recognizers):
  - `test_healthz_reports_ner` (parametrized `ner` True/False).
  - `test_models_passthrough`: upstream `GET https://up.test/v1/models` returns 200 JSON; response identical; the upstream request carried `authorization: Bearer sk-test` and not a `x-other` header the client sent.
  - `test_models_relays_upstream_error`: upstream 401 body relayed with 401.
  - `test_models_upstream_down` (respx side effect `httpx.ConnectError`) → 502, body `error.code == "nona_upstream_unavailable"`; `test_models_upstream_timeout` (`httpx.ReadTimeout`) → 504.
  - `test_validation_error_does_not_echo_input`: add a throwaway `POST /_validate` route in the test app that takes `ChatCompletionRequest`; send `{"model": "m", "messages": [{"role": "boss", "content": "Sami Trabelsi 22 123 456"}]}` → 400, `nona_invalid_request`, and neither `"Sami"` nor `"22 123 456"` in the response text.
  - `test_unknown_route_openai_shape` → 404 with `error.type == "invalid_request_error"`.
  - `test_proxy_import_does_not_load_model_runtimes` (architecture file).
- [ ] **Step 2: Run** `uv run pytest tests/proxy tests/test_architecture.py -q` → FAIL.
- [ ] **Step 3: Implement** `upstream.py` and `app.py` per the interfaces. Join paths as `base_url.rstrip("/") + path`.
- [ ] **Step 4: Run the full gate**: `uv run pytest -q && uv run pyright && uv run ruff check . && uv run ruff format --check .` → all pass.
- [ ] **Step 5: Commit** `feat(proxy): app factory, upstream client, /healthz and /v1/models (#111)`.

### Task 4: Docs

**Files:**
- Modify: `docs/design/02-api.md` §1 Errors (rows for 400 `nona_invalid_request`, 502 `nona_upstream_unavailable`, 504 `nona_upstream_timeout`), `docs/design/03-architecture.md` §2 walker row (works on the raw JSON body in `core/walker.py`; pydantic validates the shape in `nona.proxy`), `README.md` roadmap only if it lists S5 items.
- [ ] **Step 1: Edit**, then `git diff --stat` shows only those files.
- [ ] **Step 2: Commit** `docs(design): walker on the raw body, proxy error codes (#111)`.
