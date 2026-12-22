# 02 — API & interfaces

> Status: **Draft v0.1** · Depends on: [01 — Requirements](01-requirements.md)

Nona has four surfaces, in priority order:

1. **OpenAI-compatible HTTP proxy**: the product.
2. **Inspection HTTP API** (`/v1/nona/*`): debugging and the demo.
3. **Python library**: the core, which the proxy is a thin layer over.
4. **CLI**.

Design rule: **the proxy adds nothing the client has to learn.** Every Nona-specific behaviour is opt-in through
headers or config.

---

## 1. Proxy API (OpenAI-compatible)

### Integration

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8787/v1",   # ← the only change
    api_key=os.environ["OPENAI_API_KEY"],  # passed through to the upstream
)
client.chat.completions.create(model="gpt-4o-mini", messages=[...], stream=True)
```

### Endpoints

| Method | Path | Behaviour |
|---|---|---|
| `POST` | `/v1/chat/completions` | Anonymize → forward → restore. Supports `stream`, `tools`, `tool_choice`, `response_format` |
| `GET` | `/v1/models` | Pure passthrough |
| `GET` | `/healthz` | `200` when the detector is ready (readiness). The model loads before the port opens, so a server that answers has it, or runs without it by config. The body says which: `{"status": "ready", "ner": true}`, or `"ner": false` under `detection.ner: disabled`. A detector error while serving fails that request (below), not readiness |
| `GET` | `/metrics` | Prometheus metrics, PII-free (optional) |

Paths are matched exactly: a trailing slash (`/v1/chat/completions/`) is a 404, not a redirect, so no answer shows
a caller that isn't local whether the inspection API (§2) is on.

### What gets anonymized in a request

| Field | Anonymized? | Note |
|---|---|---|
| `messages[].content` (string) | ✅ | All roles, including `system` and earlier `assistant` turns (ADR-0002) |
| `messages[].content[]` parts of type `text` | ✅ | `image_url` parts → rejected with `422` by default (policy `on_image: reject \| passthrough`, images only). `input_audio` and `file` parts → always `422`, their data can't be scanned. Any other part type → `400` |
| `messages[].tool_calls[].function.arguments` | ✅ | Parsed as JSON: **keys, string values and numbers of 6+ digits** are scanned; a masked number becomes a quoted placeholder, so the JSON stays valid (restored, it comes back as a string). Arguments that don't parse, repeat a key or hold NaN/Infinity are scanned whole, as one text, escapes decoded; arguments nested past Python's stack are refused (`400`) |
| `messages[].tool_calls[].custom.input` | ✅ | Free text of a custom tool call |
| `messages[role=tool].content` | ✅ | Tool results often contain the most PII |
| `messages[].name`, `user` | ✅ | `user` is often an email. On `role: function` messages, `name` is the function's and isn't scanned |
| `safety_identifier`, `prompt_cache_key`, `metadata` values, `web_search_options.user_location.approximate` values | ✅ | Usually an email, a user id or a city |
| `messages[].refusal` and `refusal` content parts | ✅ | Earlier assistant turns; a refusal can quote the prompt |
| `prediction.content` | ✅ | Predicted Outputs carry the user's document. Only text parts are accepted there |
| `tools[].function.description` | ❌ | Written by the developer, not user data |
| `model`, `temperature`, … | ❌ | — |
| A field above with an unknown shape | — | Rejected with `400 nona_invalid_request`, never skipped: skipping it would forward its text unscanned |

### What gets restored in a response

Every string inside `choices[]`: `message.content`, `message.refusal`, `message.audio.transcript`, citation titles,
`logprobs` tokens, and tool-call arguments as JSON (`function.arguments`, `custom.input`, `function_call.arguments`),
each restored once; and the equivalent
`delta` fields in streaming chunks. Usage, ids and finish reasons pass through untouched.

One rule reads every JSON answer, whole or one stream event at a time (`nona.core.jsonio`, #138): only strings
change. Every number is written back as the upstream wrote it (`1.10`, `1E5`, and `NaN`, `-Infinity` or `1e999`,
which aren't JSON but which servers send, a Python server's `-inf` logprob for one); a repeated key keeps its last
value, as every client's parser does; a string holding a lone surrogate (`"\ud83d"`, an emoji cut between two
chunks) goes out `\u`-escaped, since it can't be sent as UTF-8. JSON that can't be read (cut short, or nested
deeper than 128 levels) is restored as text, each value escaped as a JSON string would hold it, so `O"Brien`
can't break it. The content type alone decides, never the text's shape: a whole answer typed as JSON
(`application/json`, `*+json`) follows these rules, a stream event always does (JSON by protocol, so a plain-text
event shows `O\"Brien`), and any other text is restored as is, so a completion mislabelled `text/plain` is
restored as plain text (#199). Streamed, an unreadable event is restored on its own: text held from the events
before stays held, so a chunk nested that deep can come out ahead of it. Integers are read as Python ints: `-0`
comes back as `0`. A `message` that is a string is restored as text. Tool-call arguments nested past Python's stack are
left as the model wrote them.

### Streaming

`stream: true` works. Nona reads the upstream's event stream and sends each event on after restoring it, so
placeholders cut between events are still restored (04 D). `data: [DONE]` and comment lines pass through as
written. The upstream's event stream is decompressed before it is parsed (`Content-Encoding` is honoured).

- **Tool calls.** The arguments of a tool call are held, sent as empty strings, until the call ends (its choice's
  `finish_reason`, or the end of the stream). They then go out in one fragment, restored by the same code as in a
  non-streaming answer (04 E). A client that shows arguments live sees them at the end of the call.
- **Not an event stream.** If the upstream answers with anything but a 2xx `text/event-stream` (an error status,
  or JSON because it ignores `stream`), Nona reads the answer whole and relays it as JSON, restored as on the
  non-streaming path.
- **Dry run.** `X-Nona-Dry-Run: true` with `stream: true` answers the JSON preview, not a stream.
- **A failure after the stream has started** can't change the status, which is already `200`. Nona flushes what it
  holds, sends one event `data: {"error": {"message", "type": "server_error", "code"}}` and ends the stream
  **without** `[DONE]`. The `code` is `nona_upstream_timeout`, `nona_upstream_unavailable` or
  `nona_internal_error`. After an internal error the held text is dropped, not flushed. The `openai` SDKs raise on
  an `error` event. An `error` event sent by the upstream itself is relayed, restored.
- **The client goes away.** The upstream response is closed and the request ends as `cancelled` (ADR-0005).
- **Headers.** `X-Nona-Overhead-Ms` is sent before the first event, so for a stream it is the request-side
  overhead only. The restore time is added to `nona_overhead_seconds` and to the log line when the stream ends.

Known limits:
- Text an upstream sends for a choice after that choice's `finish_reason` can follow a value already written,
  because what is held is flushed at `finish_reason`.
- On a server that raises when the client goes away (ASGI 2.4), the request's log line may lack `overhead_ms`, and
  the restore time after the end isn't recorded. uvicorn as shipped is not affected.
- An upstream whose stream breaks after `[DONE]` gets an `error` event after the `[DONE]`.

### Optional request headers

| Header | Values | Default |
|---|---|---|
| `X-Nona-Policy` | name of a policy profile from `policies:` in the config (§5); an unknown name → `400` `unknown policy profile`, never echoed | `default` |
| `X-Nona-Dry-Run` | `true` → `200` with the anonymized request body, exactly what *would* be sent upstream; sends nothing. Any value but `true`/`false` → `400` | `false` |
| `X-Nona-Session` | random id, ≥ 128 bits → enables stateful mode (v0.2, ADR-0002, ADR-0006) | absent = stateless |

### Response headers (PII-free)

`X-Nona-Request-Id` (on every response, errors included; Nona's log line carries it), `X-Nona-Entities:
PERSON=3,PHONE=1`, `X-Nona-Overhead-Ms: 41`. From the upstream, only retry
hints, request ids and quotas are relayed (`retry-after`, `retry-after-ms`, `x-should-retry`, `x-request-id`,
`x-ratelimit-*`, `openai-*`) with `content-type`; a body Nona rewrites as text is labelled UTF-8.

### Errors

Errors use the OpenAI error shape (`{"error": {"message", "type", "code"}}`) so SDKs surface them normally.

| HTTP | `code` | When |
|---|---|---|
| 503 | `nona_detector_unavailable` | Detector crashed or failed at runtime → **fail closed**, nothing forwarded. A model that is missing or fails to load never gets this far: it loads before the port opens, and `nona serve` exits; under `detection.ner: disabled` the model is never a reason for it, but a crashing recognizer still is |
| 504 | `nona_detector_timeout` | Detection, including the wait for a detection slot, exceeded `detector_timeout_ms`. At most 4 detections run at once; a timed-out one keeps its slot until its thread ends |
| 413 | `nona_body_too_large` | The body is over the size limit (8 MB by default) |
| 422 | `nona_unsupported_content` | Image content under `on_image: reject`; audio or file content always |
| 400 | `nona_invalid_request` | The body isn't a valid chat request. The message lists the wrong fields by path and never quotes the request |
| 502 | `nona_upstream_unavailable` | The upstream can't be reached |
| 504 | `nona_upstream_timeout` | The upstream didn't answer within `upstream.timeout_s` (for a stream: a read took longer, as an `error` event) |
| 4xx/5xx | upstream code | Upstream errors are relayed **after** restoration (they can echo the prompt) |

---

## 2. Inspection API

### `POST /v1/nona/anonymize`

```jsonc
// request
{ "text": "3andi rendez-vous m3a Sami Trabelsi ghodwa, a3tih 22 123 456",
  "policy": "default", "language_hint": null }

// response
{ "text": "3andi rendez-vous m3a PERSON_1 ghodwa, a3tih PHONE_1",
  "entities": [
    { "placeholder": "PERSON_1", "type": "PERSON", "start": 22, "end": 35,
      "value": "Sami Trabelsi", "score": 0.91, "detector": "gliner+gazetteer" },
    { "placeholder": "PHONE_1",  "type": "PHONE",  "start": 50, "end": 60,
      "value": "22 123 456", "score": 1.0, "detector": "regex:phone_tn" } ],
  "timing_ms": { "normalize": 1, "detect": 38, "link": 2 } }
```

Each entity also carries `"owner"`: the placeholder of the person an email belongs to (`"PERSON_1"` for
`ahmed.bs@gmail.com` next to Ahmed Ben Salem), or `null`. It's metadata only: the email keeps its own placeholder. An owner may appear in a later request (the name came after the address), but once given it never changes.

This endpoint returns original values. That is acceptable because it binds to localhost only, and it can be
disabled (`inspection_api: false`). A local caller is a loopback peer (`127.0.0.1` or `::1`), with no forwarding
header, whose one `Host` header is `localhost`, a `127.x.x.x` address or `[::1]` (port 1-65535): a web page whose name
was rebound to 127.0.0.1 (DNS rebinding) still sends its own name, and gets the 404 (#180). `/metrics` and the
OpenAI routes don't check `Host` yet (#192): `/metrics` holds counts only (FR-19), and in stateless mode a chat
request gets back only the values it sent itself; but with a keyless local upstream (Ollama), the proxy relays a
rebound page's requests to it. In the Compose demo Prometheus scrapes `/metrics` by service name.

### `GET /demo` (FR-18, S8)
The split-screen page: what you type on the left, what the LLM would receive on the right, placeholders
highlighted. It calls `POST /v1/nona/anonymize`, so it follows the same rules: only with `inspection_api` on, only
to a local caller, an ordinary 404 to anyone else. Three static files (`/demo`, `/demo/demo.js`, `/demo/demo.css`)
ship in the wheel; the page loads nothing from another origin and runs nothing inline
(`Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; …`), and
inserts the response as text. Open `http://127.0.0.1:8787/demo` while `nona serve` runs on the same machine;
through Docker's port mapping on a bridge network (the default one or your own) the caller is the gateway, not
loopback, so the page (like the inspection API) answers 404 there (the image check tests it on its own bridge
network). That holds for Docker's NAT; other setups can present a host caller as loopback (`--network host`,
rootless Podman with pasta), and then both answer anyone on that machine: on a shared machine, use Docker's
bridge or set `server.inspection_api: false`.

### `POST /v1/nona/restore` (v0.2, with stateful sessions)
`{ "text": "...PERSON_1..." }` with an `X-Nona-Session` header → `{ "text": "...Sami Trabelsi..." }`. For clients that
don't use the Python library.

It waits for stateful mode (ADR-0006) because in stateless mode (ADR-0002) Nona keeps no mapping after a request, so
there is nothing for a restore call to read. The alternative, a `mapping_token` carrying the values encrypted to the
client, was dropped: it hands the client a second copy of every value to store and protect, while the client already has
them. So v0.1 has **no restore for clients outside Python**: the proxy restores its own responses, and Python callers
keep the `Mapping` from `Nona.anonymize` and pass it to `Nona.restore` (§3). The `entities` that `/v1/nona/anonymize`
returns are for inspection only: they list each mention as written, so one placeholder can carry several values, and
they are not a mapping to restore from.

Like `/v1/nona/anonymize`, it returns original values, so it binds to localhost only and `inspection_api: false`
turns it off too. The session id is the only credential `/v1/nona/restore` asks for, so it is a bearer secret: random, ≥ 128 bits, never
logged (ADR-0006).

---

## 3. Python library

```python
from nona import Nona

nona = Nona.from_config("nona.yaml")          # loads the models once; fails without the model unless `detection.ner: disabled`

result = nona.anonymize("Appelle Ahmed Ben Salem au +216 22 123 456")
result.text          # "Appelle PERSON_1 au PHONE_1"
result.entities      # tuple[Entity, ...]
result.mapping       # Mapping (opaque; never serialized by default)

nona.restore("PERSON_1 confirme.", result.mapping)   # "Ahmed Ben Salem confirme."

# conversation-level, the same thing the proxy uses
conv = nona.anonymize_messages(messages)             # one shared mapping for all messages
restorer = conv.stream_restorer()                    # for streaming text
for chunk in upstream_stream:
    yield restorer.feed(chunk)
yield restorer.flush()
```

Implemented in S2 (`nona.core`): `Nona(recognizers=None, *, policies=None, allowlist=(), denylist=(), min_score=0.5, cache=None)`,
`anonymize(text) -> Anonymized(text, entities, redacted, mapping)` and `restore(text, mapping)`. `Mapping` is opaque
and its `repr` never shows values. A failing recognizer raises `DetectorError` and nothing is returned (ADR-0003).
Since S3, `anonymize_messages(messages) -> AnonymizedConversation(messages, mapping)` anonymizes a
conversation causally with one mapping (ADR-0004); `.texts` gives the anonymized messages, and `anonymize(text)`
is the one-message case. `Nona.from_config` came with S5. The stream restorer came with S6 (#130), and the proxy streams with it (#131): for any way an
answer is cut into chunks, `feed` + `flush` give exactly what `restore` gives for the whole answer, holding back only
what a later chunk could still change. The one exception: any placeholder next to a run of more than 256 tatweels,
marks or joiners (before a name, up to two proclitics count too) is left as written, so the stream stays linear and
never writes a value there (04 D). `restore_counted(text, mapping)` also counts, per type, the placeholders of an
issued type whose number wasn't issued (`StreamRestorer.unknown` counts the same, always).
Each `Nona` keeps a `DetectionCache` of recognizer spans per message (`nona.core.cache`, #40); pass `cache=` to share
one between instances, or `DetectionCache(maxsize=0)` to turn it off.

Core types (sketch):

```python
@dataclass(frozen=True)
class Span:      start: int; end: int; type: EntityType; score: float; detector: str
@dataclass(frozen=True)
class Entity:    id: int; type: EntityType; mentions: tuple[Span, ...]; canonical: str
                 owner: str | None = None  # an email's person, e.g. "PERSON_1" (deep dive B, step 6)
class Recognizer(Protocol):
    name: str; supported_types: frozenset[EntityType]
    def detect(self, doc: NormalizedDoc) -> list[Span]: ...
```

## 4. CLI

> Command and import name: `nona`. PyPI distribution name: `nona-proxy`, because `nona` is taken (06 §5 Q1).

```
nona serve   [--config nona.yaml] [--port 8787] [--upstream https://api.openai.com/v1]
nona scan    <file|->  [--config nona.yaml] [--format text|json]        # anonymize a file; json lists the entities
nona bench   [--systems nona,presidio,llmguard] [--split dev] [--out results/]
nona bench   --split test --published ...               # the frozen split: only for the published run
nona models  pull   [--dir ~/.cache/nona/models]        # explicit, pinned, hash-checked download (NFR-3)
```

`nona serve` and `nona scan` exit with code 2 on a config error and 1 when the model can't load (the message says
whether to install the `ner` extra or run `nona models pull`); the port opens only after the model has loaded.
`nona serve` runs uvicorn with its access log off, and prints stdlib log records without exception messages
(`nona.serve`). `nona scan --format json` prints the `/v1/nona/anonymize` shape without `timing_ms`; an HTML view
waits for the demo page (FR-18).

## 5. Configuration (`nona.yaml`)

`nona serve`, `nona scan` and `Nona.from_config` read only the file given with `--config` (or as the argument), and
use the defaults below when none is given. A file in the working directory is never picked up on its own, so a stray
`nona.yaml` can't turn the model off or change the upstream. A named file that doesn't exist is an error. `nona serve`
and `nona scan` print the path of the file loaded (or `defaults`) on stderr, and `nona serve` logs it at startup.

Validation is strict (`nona.config`): an unknown key, a key repeated in one mapping, or a value of the wrong
kind (`ner: off`, which YAML reads as `false`; `port: "8787"`) is a config error. It names the section and the
config's own keys, and shows any other key as `?` (a list written without its dashes turns its terms into keys):
it never quotes a value. In v0.1 some keys accept only what Nona does today, and anything else is a config error:
`languages` (all four), `ner_model` (the pinned model), `custom_recognizers` (empty), `on_detector_error`
(`reject`) and `log_bodies` (`false`). `sessions` is checked but has no effect until stateful mode (v0.2).
A policy profile is merged over the defaults, so a profile that lists only `PERSON` still redacts `CARD`;
`X-Nona-Policy` and the `policy` field of `/v1/nona/anonymize` pick one by name.

```yaml
upstream:
  base_url: https://api.openai.com/v1
  timeout_s: 120
server:
  host: 127.0.0.1
  port: 8787
  inspection_api: true
detection:
  languages: [fr, en, ar, aeb]            # aeb = Tunisian Arabic (ISO 639-3)
  ner: required                           # required (also when the key is left out) | disabled. Required: if the `ner`
                                          # extra or the pulled weights are missing, or loading fails, `nona serve`,
                                          # `nona scan` and `Nona.from_config` fail, whatever on_detector_error says
                                          # (ADR-0003). disabled = run without the model, on purpose: a warning at
                                          # startup, `"ner": false` in /healthz. Any other value, including an empty
                                          # one, is a config error. Dev leak rate: 30.5% without the model, 4.1% with it
                                          # (06 §6)
  ner_model: urchade/gliner_multi-v2.1    # revision and file hashes pinned in nona.models (ADR-0008)
  ner_threshold: 0.5                      # ADR-0008: 0.4 finds 2 more names but doubles touched distractors
  detector_timeout_ms: 2000
  custom_recognizers: []                  # later (FR-4); a recognizer listed here is a config error in v0.1:
                                          #   - name: client_ref
                                          #     type: CUSTOMER_ID
                                          #     pattern: '\bCL-\d{6}\b'
  allowlist: ["Acme Corp", "Nona"]
  denylist:  ["Projet Jasmin"]
  phone_regions: [TN, FR]                 # the countries whose national phone formats are read (`22 123 456`,
                                          # `06 12 34 56 78`). `+216 …` is found whatever they are; `00216 …`
                                          # only when one of them dials abroad with 00, as these two do (not
                                          # with [US] alone). 1 to 8 region codes, each once; Norway in quotes
                                          # ("NO"). Each region is another pass over the message and makes more
                                          # digit runs read as a phone. Only this default is measured, and
                                          # tested on values glued or next to each other: with some regions
                                          # added (LU, IN…) a few such texts lose digits that the default
                                          # masks; none of dev's does, with 18 regions tried (#228)
policies:
  default:
    PERSON: pseudonymize
    EMAIL: pseudonymize
    PHONE: pseudonymize
    CARD: redact                          # irreversible
    SECRET: keep                          # off: secrets are not looked for, and the text is read as without
                                          # this type (a run of digits inside a token can still be taken for a
                                          # card). `redact` turns it on: an API key, a token, a private key
                                          # block, by its known shape, becomes `[SECRET]`. Off by default
                                          # because a name or a card written right against a key can then be
                                          # masked less than without the key (#230)
    LOCATION: pseudonymize
    ORGANIZATION: keep
on_detector_error: reject                 # fail closed (ADR-0003)
on_image: reject                          # image parts: reject (422) | passthrough: each image part goes upstream
                                          # as written, unscanned, its URL included (a URL can hold a name), and
                                          # text inside an image isn't masked; an `images_unscanned` warning at
                                          # startup, not shown under `logging.level: error`. Audio and files: always 422
logging:
  level: info
  log_bodies: false                       # cannot be enabled with real upstreams
observability:                            # ADR-0005
  metrics: true                           # GET /metrics, local pull, PII-free
  otlp_endpoint: null                     # OTLP/HTTP, e.g. http://localhost:4318 (`otlp` extra); null = nowhere (NFR-3)
  sample_ratio: 1.0
sessions:                                 # stateful mode, ADR-0006
  backend: memory                         # memory | redis
  redis_url: null                         # e.g. redis://localhost:6379/0 (Redis 7+ or Valkey)
  ttl_sliding_s: 3600
  ttl_absolute_s: 86400
  # master key comes from NONA_SESSION_KEY, never from this file
```
