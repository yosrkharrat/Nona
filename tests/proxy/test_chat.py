"""`POST /v1/chat/completions`, non-streaming: anonymize the whole history, forward, restore
(02 §1, ADR-0002)."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence

import pytest
import respx
from fastapi.testclient import TestClient

from nona.core.pipeline import DetectorError, Nona
from nona.core.pseudonymize import DEFAULT_POLICIES, AnonymizedConversation, Policy
from nona.core.types import EntityType
from nona.proxy.app import ProxySettings, create_app

UPSTREAM = "https://up.test/v1"
TEXT = "Appelle Ahmed Ben Salem au +216 22 123 456, mail ahmed.bs@gmail.com"
GOLD = ("Ahmed", "Ben Salem", "22 123 456", "ahmed.bs@gmail.com")


def completion(content: str | None) -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
    }


def client(nona: Nona | None = None, **settings: object) -> TestClient:
    app = create_app(ProxySettings(upstream_base_url=UPSTREAM, **settings), nona or Nona(), ner=False)  # type: ignore[arg-type]
    return TestClient(app)


@pytest.fixture
def upstream() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=UPSTREAM, assert_all_called=False) as router:
        yield router


def ask(c: TestClient, *contents: str, **extra: object) -> dict[str, object]:
    roles = ["user", "assistant"]
    messages = [{"role": roles[i % 2], "content": text} for i, text in enumerate(contents)]
    return {"model": "gpt-4o-mini", "messages": messages, **extra}


def sent(route: respx.Route) -> dict[str, object]:
    body: dict[str, object] = json.loads(route.calls.last.request.content)
    return body


def test_upstream_sees_placeholders_only(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT, x_unknown={"k": 1}))
    assert response.status_code == 200
    body = sent(route)
    assert body["messages"] == [{"role": "user", "content": "Appelle PERSON_1 au PHONE_1, mail EMAIL_1"}]
    assert body["model"] == "gpt-4o-mini"
    assert body["x_unknown"] == {"k": 1}
    raw = route.calls.last.request.content.decode()
    for value in GOLD:
        assert value not in raw


def test_answer_is_restored(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("Je contacte PERSON_1 au PHONE_1."))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "Je contacte Ahmed Ben Salem au +216 22 123 456."
    assert data["usage"] == completion("x")["usage"]


def test_whole_history_shares_one_mapping(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        c.post("/v1/chat/completions", json=ask(c, TEXT, "D'accord, Ahmed Ben Salem.", "Rappelle-le"))
    messages = sent(route)["messages"]
    assert isinstance(messages, list)
    assert messages[1] == {"role": "assistant", "content": "D'accord, PERSON_1."}


def test_typed_placeholder_round_trips(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions")
    route.side_effect = lambda request: respx.MockResponse(  # echo every text the upstream received
        200, json=completion(" | ".join(m["content"] for m in json.loads(request.content)["messages"]))
    )
    with client() as c:
        response = c.post(
            "/v1/chat/completions", json=ask(c, "Mon collègue écrit PERSON_1 dans ses notes", "ok", TEXT)
        )
    content = response.json()["choices"][0]["message"]["content"]
    assert content.startswith("Mon collègue écrit PERSON_1 dans ses notes | ok | ")
    assert content.endswith("Appelle Ahmed Ben Salem au +216 22 123 456, mail ahmed.bs@gmail.com")


def test_headers(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
        with_card = c.post("/v1/chat/completions", json=ask(c, "Ma carte 4111 1111 1111 1111"))
    request_id = response.headers["x-nona-request-id"]
    assert len(request_id) == 32
    int(request_id, 16)
    assert response.headers["x-nona-entities"] == "EMAIL=1,PERSON=1,PHONE=1"
    assert int(response.headers["x-nona-overhead-ms"]) >= 0
    assert with_card.headers["x-nona-entities"] == "CARD=1"


def test_dry_run_sends_nothing(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Dry-Run": "TRUE"})
    assert response.status_code == 200
    assert response.json()["messages"] == [
        {"role": "user", "content": "Appelle PERSON_1 au PHONE_1, mail EMAIL_1"}
    ]
    assert not route.called


def test_non_streaming_counts_unknown_placeholders(upstream: respx.MockRouter) -> None:
    # PERSON_9 wasn't issued: left as written and counted, once per request; EMAIL_7 too (an e-mail was
    # issued, not that number)
    answer = completion("PERSON_1, PERSON_9 et EMAIL_7.")
    upstream.post("/chat/completions").respond(200, json=answer)
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
        registry = c.app.state.telemetry.metrics.registry  # type: ignore[attr-defined]
        counted = {
            kind: registry.get_sample_value("nona_restore_unknown_total", {"type": kind})
            for kind in ("PERSON", "EMAIL", "PHONE")
        }
    assert response.json()["choices"][0]["message"]["content"] == "Ahmed Ben Salem, PERSON_9 et EMAIL_7."
    assert counted == {"PERSON": 1.0, "EMAIL": 1.0, "PHONE": None}


def test_unknown_placeholders_counted_once_with_a_lone_surrogate(upstream: respx.MockRouter) -> None:
    # `\ud83d` parses but can't be sent as UTF-8: written escaped (#136); PERSON_9 counts once
    answer = json.dumps(completion("PERSON_9 \ud83d")).encode()
    upstream.post("/chat/completions").respond(
        200, content=answer, headers={"content-type": "application/json"}
    )
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
        registry = c.app.state.telemetry.metrics.registry  # type: ignore[attr-defined]
        counted = registry.get_sample_value("nona_restore_unknown_total", {"type": "PERSON"})
    assert response.status_code == 200
    assert counted == 1.0


@pytest.mark.parametrize("raw", [b"not json", b"[1]", b""])
def test_body_not_an_object(upstream: respx.MockRouter, raw: bytes) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert not route.called


def test_invalid_request_lists_paths_only(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post(
            "/v1/chat/completions", json={"model": "m", "messages": [{"role": "boss", "content": TEXT}]}
        )
    assert response.status_code == 400
    assert "Ahmed" not in response.text
    assert not route.called


def test_image_rejected_before_forwarding(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    image = {"type": "image_url", "image_url": {"url": "https://img.test/a.png"}}
    body = {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": TEXT}, image]}]}
    with client() as c:
        response = c.post("/v1/chat/completions", json=body)
    assert response.status_code == 422
    assert not route.called


def test_upstream_error_restored(upstream: respx.MockRouter) -> None:
    error = {"error": {"message": "bad input near PERSON_1", "type": "invalid_request_error", "code": None}}
    upstream.post("/chat/completions").respond(400, json=error)
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "bad input near Ahmed Ben Salem"


def test_upstream_non_json_restored(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(
        200, text="<p>PERSON_1</p>", headers={"content-type": "text/html"}
    )
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 200
    assert response.text == "<p>Ahmed Ben Salem</p>"
    assert response.headers["content-type"].startswith("text/html")


class _Failing(Nona):
    def __init__(self, error: Exception | None = None, delay_s: float = 0.0) -> None:
        super().__init__()
        self._error = error
        self._delay_s = delay_s
        self.calls = 0

    def anonymize_messages(self, messages: Sequence[str]) -> AnonymizedConversation:
        self.calls += 1
        if self._delay_s:
            time.sleep(self._delay_s)
        if self._error is not None:
            raise self._error
        return super().anonymize_messages(messages)


def test_detector_error_fails_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(DetectorError("ner"))) as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "nona_detector_unavailable"
    assert not route.called


def test_detector_timeout_fails_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(delay_s=0.5), detector_timeout_ms=50) as c:
        started = time.perf_counter()
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
        elapsed = time.perf_counter() - started
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "nona_detector_timeout"
    assert elapsed < 0.4
    assert not route.called


def test_other_detector_crash_fails_closed(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(RuntimeError("Ahmed Ben Salem"))) as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "nona_internal_error"
    assert "Ahmed" not in response.text
    assert not route.called


# --- final review --------------------------------------------------------------------------------


def test_abandoned_detections_keep_their_slot(upstream: respx.MockRouter) -> None:
    """A timed-out detection keeps its thread, and its slot, until it ends: the next request waits for the
    slot until its own deadline and gives up without running, so abandoned work can't pile up."""
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    slow = _Failing(delay_s=0.5)
    with client(slow, detector_timeout_ms=50, max_detections=1) as c:
        first = c.post("/v1/chat/completions", json=ask(c, TEXT))
        second = c.post("/v1/chat/completions", json=ask(c, TEXT))
        time.sleep(0.6)  # the first detection ends; the second's waiter has given up by now
    assert first.status_code == 504
    assert second.status_code == 504
    assert slow.calls == 1
    assert not route.called


def test_body_too_large(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(max_body_bytes=1000) as c:
        response = c.post("/v1/chat/completions", json=ask(c, "x" * 2000))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "nona_body_too_large"
    assert not route.called


def test_nan_in_body_is_invalid(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    raw = b'{"model": "m", "temperature": NaN, "messages": [{"role": "user", "content": "hi"}]}'
    with client() as c:
        response = c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert not route.called


def test_safe_upstream_headers_relayed(upstream: respx.MockRouter) -> None:
    headers = {
        "retry-after": "7",
        "x-request-id": "req_abc",
        "x-ratelimit-remaining-requests": "0",
        "openai-processing-ms": "12",
        "set-cookie": "s=1",
        "x-other": "no",
    }
    upstream.post("/chat/completions").respond(429, json={"error": {"message": "slow down"}}, headers=headers)
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert response.headers["x-request-id"] == "req_abc"
    assert response.headers["x-ratelimit-remaining-requests"] == "0"
    assert response.headers["openai-processing-ms"] == "12"
    assert "set-cookie" not in response.headers
    assert "x-other" not in response.headers


def test_models_relays_safe_headers(upstream: respx.MockRouter) -> None:
    upstream.get("/models").respond(200, json={"data": []}, headers={"x-request-id": "r1", "x-other": "no"})
    with client() as c:
        response = c.get("/v1/models")
    assert response.headers["x-request-id"] == "r1"
    assert "x-other" not in response.headers


def test_text_reply_is_relabelled_utf8(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(
        200,
        content="café PERSON_1".encode("latin-1"),
        headers={"content-type": "text/plain; charset=iso-8859-1"},
    )
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text == "café Ahmed Ben Salem"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"detail": "PERSON_1"}, {"detail": "Ahmed Ben Salem"}),
        (["PERSON_1", 3], ["Ahmed Ben Salem", 3]),
        ("say PERSON_1", "say Ahmed Ben Salem"),
    ],
)
def test_other_json_replies_restored_as_json(
    upstream: respx.MockRouter, reply: object, expected: object
) -> None:
    upstream.post("/chat/completions").respond(200, json=reply)
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.json() == expected


# --- /code-review high on PR #117 ---------------------------------------------------------------


def test_chunked_body_over_the_limit_is_cut_off(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))

    def chunks() -> Iterator[bytes]:
        yield b'{"model": "m", "messages": [{"role": "user", "content": "'
        for _ in range(100):
            yield b"x" * 100

    with client(max_body_bytes=1000) as c:
        response = c.post(
            "/v1/chat/completions", content=chunks(), headers={"content-type": "application/json"}
        )
    assert response.status_code == 413
    assert not route.called


def test_entity_header_counts_real_entities_once(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        typed = c.post(
            "/v1/chat/completions", json=ask(c, "Appelle Ahmed Ben Salem", "ok", "Il écrit PERSON_1")
        )
        cards = c.post(
            "/v1/chat/completions", json=ask(c, "Carte 4111 1111 1111 1111", "ok", "4111 1111 1111 1111")
        )
    assert typed.headers["x-nona-entities"] == "PERSON=1"
    assert cards.headers["x-nona-entities"] == "CARD=1"


@pytest.mark.parametrize("value", ["1", "yes", "on"])
def test_unknown_dry_run_value_is_refused(upstream: respx.MockRouter, value: str) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Dry-Run": value})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert not route.called


def test_dry_run_false_sends(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Dry-Run": "false"})
    assert response.status_code == 200
    assert route.called


def test_deeply_nested_body_is_invalid(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    raw = b'{"model": "m", "x": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"
    with client(max_body_bytes=1_000_000) as c:
        response = c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert not route.called


def test_request_arguments_past_the_parsers_stack_are_refused(upstream: respx.MockRouter) -> None:
    """Never scanned as text and forwarded (#138 keeps `_map_request`'s refusal)."""
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    arguments = "[" * 200_000 + '"Ahmed Ben Salem"' + "]" * 200_000
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
    body = {"model": "m", "messages": [{"role": "assistant", "content": None, "tool_calls": [call]}]}
    with client() as c:
        response = c.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    assert "nested too deeply" in response.json()["error"]["message"]
    assert "Ahmed" not in response.text
    assert not route.called


@pytest.mark.parametrize(
    "raw",
    [b'{"choices": [], "who": "PERSON_1"', b'{"x": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"],
)
def test_odd_upstream_json_relayed_as_text(upstream: respx.MockRouter, raw: bytes) -> None:
    """JSON that can't be read (cut short, deeper than Nona walks) is restored as text (#138)."""
    upstream.post("/chat/completions").respond(200, content=raw, headers={"content-type": "application/json"})
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 200
    assert "PERSON_1" not in response.text


def test_recognizer_timeout_error_is_a_detector_failure(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client(_Failing(TimeoutError("socket"))) as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "nona_detector_unavailable"
    assert not route.called


def test_overflowing_number_in_body_is_invalid(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    raw = b'{"model": "m", "x": 1e999, "messages": [{"role": "user", "content": "hi"}]}'
    with client() as c:
        response = c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert not route.called


def test_overflowing_number_in_reply_is_written_back_as_sent(upstream: respx.MockRouter) -> None:
    """#138: read as JSON with the number kept as written, not sent down the text path; outside the choices
    nothing is restored, as for any completion (02 §1)."""
    raw = (
        b'{"choices": [{"index": 0, "message": {"content": "PERSON_1"}}], "score": 1e999, "who": "PERSON_1"}'
    )
    upstream.post("/chat/completions").respond(200, content=raw, headers={"content-type": "application/json"})
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.text == (
        '{"choices": [{"index": 0, "message": {"content": "Ahmed Ben Salem"}}], '
        '"score": 1e999, "who": "PERSON_1"}'
    )


@pytest.mark.parametrize(
    ("status", "content", "content_type"),
    [(502, b"\xff\xfe\x00PERSON_1", "application/octet-stream"), (204, b"", None)],
)
def test_binary_or_empty_reply_relayed_as_is(
    upstream: respx.MockRouter, status: int, content: bytes, content_type: str | None
) -> None:
    headers = {"content-type": content_type} if content_type else {}
    upstream.post("/chat/completions").respond(status, content=content, headers=headers)
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.status_code == status
    assert response.content == content
    if content_type:
        assert response.headers["content-type"] == content_type


def test_card_written_two_ways_counts_once(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post(
            "/v1/chat/completions", json=ask(c, "Carte 4111 1111 1111 1111", "ok", "4111-1111-1111-1111")
        )
    assert response.headers["x-nona-entities"] == "CARD=1"


# --- fourth /code-review high on PR #117 --------------------------------------------------------


def test_lone_surrogate_is_invalid(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    raw = b'{"model": "m", "messages": [{"role": "user", "content": "hi \\ud83d there"}]}'
    with client() as c:
        response = c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert not route.called


def test_reply_without_content_type_relayed_as_is(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, content=b"\xff\xfe\x00\x89PNG")
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.content == b"\xff\xfe\x00\x89PNG"


def test_json_looking_text_keeps_its_type(upstream: respx.MockRouter) -> None:
    upstream.post("/chat/completions").respond(200, content=b"42", headers={"content-type": "text/plain"})
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT))
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text == "42"


@pytest.mark.parametrize(("value", "status"), [("default", 200), ("strict", 400)])
def test_policy_header_needs_a_known_profile(upstream: respx.MockRouter, value: str, status: int) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    with client() as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Policy": value})
    assert response.status_code == status
    assert route.called is (status == 200)


def test_policy_header_selects_profile(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    strict = Nona(policies={EntityType.PERSON: Policy.REDACT, EntityType.CARD: Policy.REDACT})
    app = create_app(
        ProxySettings(upstream_base_url=UPSTREAM), {"default": Nona(), "strict": strict}, ner=False
    )
    with TestClient(app) as c:
        assert c.post(
            "/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Policy": "strict"}
        ).is_success
        assert "[PERSON]" in json.dumps(sent(route))
        assert c.post("/v1/chat/completions", json=ask(c, TEXT)).is_success
        assert "PERSON_1" in json.dumps(sent(route))


def test_unknown_policy_rejected(upstream: respx.MockRouter) -> None:
    route = upstream.post("/chat/completions").respond(200, json=completion("ok"))
    app = create_app(
        ProxySettings(upstream_base_url=UPSTREAM), {"default": Nona(), "strict": Nona()}, ner=False
    )
    with TestClient(app) as c:
        response = c.post("/v1/chat/completions", json=ask(c, TEXT), headers={"X-Nona-Policy": "nope"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert "nope" not in response.text
    assert not route.called


def test_profiles_need_a_default() -> None:
    with pytest.raises(ValueError, match="default"):
        create_app(ProxySettings(), {"strict": Nona()}, ner=False)


def test_a_secret_never_reaches_the_upstream_nor_the_headers(upstream: respx.MockRouter) -> None:
    """#230, with a profile that turns secrets on: redacted on the wire, counted by type, and the answer's
    `[SECRET]` stays as it is."""
    token = "".join(["s", "k-", "proj-", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4"])  # built here: no literal key
    route = upstream.post("/chat/completions").respond(200, json=completion("Clé reçue : [SECRET]"))
    with client(Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.REDACT})) as c:
        response = c.post("/v1/chat/completions", json=ask(c, f"Pourquoi {token} est refusée ?"))
    sent = route.calls.last.request.content.decode()
    assert token not in sent
    assert "Pourquoi [SECRET] est refusée ?" in sent
    assert response.headers["x-nona-entities"] == "SECRET=1"
    assert token not in str(response.headers)
    assert response.json()["choices"][0]["message"]["content"] == "Clé reçue : [SECRET]"
