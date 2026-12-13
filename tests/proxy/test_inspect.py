"""`POST /v1/nona/anonymize` (02 §2): loopback clients only, off with `inspection_api: false`."""

from __future__ import annotations

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from nona.core.normalize import NormalizedDoc
from nona.core.pipeline import Nona
from nona.core.pseudonymize import Policy
from nona.core.types import EntityType, Span
from nona.proxy.app import ProxySettings, create_app
from nona.proxy.inspect import is_local, is_local_host

ROUTE = "/v1/nona/anonymize"
TEXT = "Appelle Ahmed Ben Salem au +216 22 123 456"
LOCAL = ("127.0.0.1", 50000)
BASE = "http://127.0.0.1:8787"  # TestClient's default Host, `testserver`, isn't a local name (#180)


def _client(
    profiles: Nona | dict[str, Nona] | None = None,
    *,
    client: tuple[str, int] = LOCAL,
    settings: ProxySettings | None = None,
) -> TestClient:
    app = create_app(settings or ProxySettings(), Nona() if profiles is None else profiles, ner=False)
    return TestClient(app, base_url=BASE, client=client)


class Boom:
    name = "boom"
    supported_types = frozenset({EntityType.PERSON})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        raise RuntimeError("Ahmed Ben Salem")


def test_anonymize_shape() -> None:
    with _client() as client:
        response = client.post(ROUTE, json={"text": TEXT})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Appelle PERSON_1 au PHONE_1"
    picked = [{k: e[k] for k in ("placeholder", "type", "start", "end", "value")} for e in body["entities"]]
    assert picked == [
        {"placeholder": "PERSON_1", "type": "PERSON", "start": 8, "end": 23, "value": "Ahmed Ben Salem"},
        {"placeholder": "PHONE_1", "type": "PHONE", "start": 27, "end": 42, "value": "+216 22 123 456"},
    ]
    for entity in body["entities"]:
        assert 0.0 <= entity["score"] <= 1.0
        assert isinstance(entity["detector"], str)
        assert entity["detector"]
        assert entity["owner"] is None
    assert set(body["timing_ms"]) == {"normalize", "detect", "link", "rewrite"}
    assert all(isinstance(v, int) and v >= 0 for v in body["timing_ms"].values())
    assert len(response.headers["X-Nona-Request-Id"]) == 32


def test_every_mention_listed() -> None:
    with _client() as client:
        body = client.post(ROUTE, json={"text": "Ahmed Ben Salem, merci Ahmed"}).json()
    assert [(e["placeholder"], e["value"]) for e in body["entities"]] == [
        ("PERSON_1", "Ahmed Ben Salem"),
        ("PERSON_1", "Ahmed"),
    ]


def test_email_owner() -> None:
    with _client() as client:
        body = client.post(ROUTE, json={"text": "Ahmed Ben Salem: ahmed.bs@gmail.com"}).json()
    email = next(e for e in body["entities"] if e["type"] == "EMAIL")
    assert email["owner"] == "PERSON_1"


def test_redacted_listed() -> None:
    with _client() as client:
        body = client.post(ROUTE, json={"text": "carte 4111 1111 1111 1111"}).json()
    assert body["text"] == "carte [CARD]"
    assert body["entities"][0]["placeholder"] == "[CARD]"
    assert body["entities"][0]["type"] == "CARD"
    assert body["entities"][0]["value"] == "4111 1111 1111 1111"
    assert body["entities"][0]["owner"] is None


def test_policy_profile() -> None:
    strict = Nona(policies={EntityType.PERSON: Policy.REDACT, EntityType.CARD: Policy.REDACT})
    with _client({"default": Nona(), "strict": strict}) as client:
        assert (
            client.post(ROUTE, json={"text": TEXT, "policy": "strict"})
            .json()["text"]
            .startswith("Appelle [PERSON]")
        )
        response = client.post(ROUTE, json={"text": TEXT, "policy": "nope"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert "nope" not in response.text


@pytest.mark.parametrize(
    "peer", [("10.0.0.5", 1), ("testclient", 1), ("192.168.1.2", 1), ("127.0.0.6", 1), ("127.0.0.2", 1)]
)
def test_not_loopback_is_404(peer: tuple[str, int]) -> None:
    with _client(client=peer) as client:
        response = client.post(ROUTE, json={"text": TEXT})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "nona_not_found"
    assert "Ahmed" not in response.text


@pytest.mark.parametrize("peer", [("::1", 1), ("::ffff:127.0.0.1", 1)])
def test_loopback_variants_allowed(peer: tuple[str, int]) -> None:
    with _client(client=peer) as client:
        assert client.post(ROUTE, json={"text": TEXT}).status_code == 200


def test_inspection_off() -> None:
    with _client(settings=ProxySettings(inspection_api=False)) as client:
        response = client.post(ROUTE, json={"text": TEXT})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "nona_not_found"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": 1},
        {"text": "xq", "extra": 1},
        {"text": "xq", "language_hint": "de"},
        {"text": "xq", "policy": 3},
        [1],
    ],
)
def test_invalid_body(body: object) -> None:
    with _client() as client:
        response = client.post(ROUTE, json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "nona_invalid_request"
    assert "xq" not in response.text


def test_not_json() -> None:
    with _client() as client:
        response = client.post(ROUTE, content=b"Ahmed Ben Salem")
    assert response.status_code == 400
    assert "Ahmed" not in response.text


def test_language_hint_accepted() -> None:
    with _client() as client:
        assert client.post(ROUTE, json={"text": TEXT, "language_hint": "aeb"}).status_code == 200


def test_body_too_large() -> None:
    with _client(settings=ProxySettings(max_body_bytes=100)) as client:
        response = client.post(ROUTE, json={"text": "a" * 200})
    assert response.status_code == 413


def test_detector_failure_fails_closed() -> None:
    with _client(Nona([Boom()])) as client:
        response = client.post(ROUTE, json={"text": TEXT})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "nona_detector_unavailable"
    assert "Ahmed" not in response.text


@pytest.mark.parametrize(
    "header", ["X-Forwarded-For", "Forwarded", "X-Real-IP", "X-Forwarded-Host", "X-Forwarded-Proto"]
)
def test_forwarded_request_is_404(header: str) -> None:
    """A request a proxy forwarded isn't the local caller's, whatever address it comes from."""
    with _client() as client:
        response = client.post(ROUTE, json={"text": TEXT}, headers={header: "127.0.0.1"})
    assert response.status_code == 404


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
def test_other_methods_look_absent_from_outside(method: str) -> None:
    with _client(client=("10.0.0.5", 1)) as client:
        assert client.request(method, ROUTE).status_code == 404
    with _client() as client:
        assert client.request(method, ROUTE).status_code == 405


def test_unknown_field_name_not_echoed() -> None:
    with _client() as client:
        response = client.post(ROUTE, json={"text": "x", "Ahmed Ben Salem 22 123 456": 1})
    assert response.status_code == 400
    assert "Ahmed" not in response.text


def test_trailing_slash_looks_absent_from_outside() -> None:
    with _client(client=("10.0.0.5", 1)) as client:
        response = client.post(ROUTE + "/", json={"text": TEXT}, follow_redirects=False)
    assert response.status_code == 404


@pytest.mark.parametrize("method", ["TRACE", "PROPFIND", "FOO"])
def test_any_method_looks_absent_from_outside(method: str) -> None:
    with _client(client=("10.0.0.5", 1)) as client:
        assert client.request(method, ROUTE).status_code == 404


def test_local_405_says_post() -> None:
    with _client() as client:
        response = client.get(ROUTE)
    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert response.json()["error"]["code"] == "nona_method_not_allowed"


# DNS rebinding (#180): a page whose name was rebound to 127.0.0.1 reaches the proxy from the loopback peer,
# but its requests still carry its own name in `Host`.
LOCAL_HOSTS = [
    "localhost",
    "localhost:8787",
    "LocalHost:8787",
    "127.0.0.1",
    "127.0.0.1:8787",
    "[::1]",
    "[::1]:8787",
    "[0:0:0:0:0:0:0:1]:8787",
    "127.0.0.2:8787",  # an address can't be rebound (the peer must still be 127.0.0.1 or ::1)
    "localhost:1",
    "localhost:65535",
]
FOREIGN_HOSTS = [
    "attacker.example",
    "attacker.example:8787",
    "localhost.",
    "localhost.:8787",
    "app.localhost",
    "localhost.attacker.example",
    "127.0.0.1.nip.io",
    "0.0.0.0:8787",
    "[::ffff:127.0.0.1]:8787",
    "[::]:8787",
    "127.1",
    "localhost:0",
    "localhost:65536",
    "localhost:99999",
    "10.0.0.5:8787",
    "::1",
    "[127.0.0.1]",
    "[::1",
    "[::1%1]",
    "localhost:",
    "localhost:abc",
    "localhost:8787:1",
    "localhost:\uff18\uff17\uff18\uff17",  # full-width digits
    "user@localhost",
    "",
]


@pytest.mark.parametrize("host", LOCAL_HOSTS)
def test_local_host_names(host: str) -> None:
    assert is_local_host(host)


@pytest.mark.parametrize("host", [*FOREIGN_HOSTS, None])
def test_foreign_host_names(host: str | None) -> None:
    assert not is_local_host(host)


@pytest.mark.parametrize("host", ["attacker.example:8787", "localhost.", "127.0.0.1.nip.io"])
def test_foreign_host_is_404(host: str) -> None:
    with _client() as client:
        response = client.post(ROUTE, json={"text": TEXT}, headers={"Host": host})
        other_method = client.get(ROUTE, headers={"Host": host})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "nona_not_found"
    assert "Ahmed" not in response.text
    assert other_method.status_code == 404  # not a 405 that says the route exists


@pytest.mark.parametrize("method", ["TRACE", "PROPFIND", "PUT"])
def test_foreign_host_any_method_is_404(method: str) -> None:
    """Not a 405 with `Allow`, which would tell a rebound page the route exists."""
    with _client() as client:
        response = client.request(method, ROUTE, headers={"Host": "attacker.example:8787"})
        local = client.request(method, ROUTE)
    assert response.status_code == 404
    assert local.status_code == 405


@pytest.mark.parametrize("host", ["localhost:8787", "[::1]:8787"])
def test_local_host_allowed(host: str) -> None:
    with _client() as client:
        assert client.post(ROUTE, json={"text": TEXT}, headers={"Host": host}).status_code == 200


def _scope(headers: list[tuple[bytes, bytes]]) -> Request:
    return Request({"type": "http", "method": "POST", "path": ROUTE, "headers": headers, "client": LOCAL})


def test_missing_or_repeated_host_is_not_local() -> None:
    assert is_local(_scope([(b"host", b"127.0.0.1:8787")]))
    assert not is_local(_scope([]))
    assert not is_local(_scope([(b"host", b"127.0.0.1:8787"), (b"host", b"attacker.example")]))
    assert not is_local(_scope([(b"host", b"attacker.example"), (b"host", b"127.0.0.1:8787")]))
