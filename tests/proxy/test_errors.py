"""Errors in the OpenAI shape, so SDKs surface them normally (02 §1)."""

from __future__ import annotations

from nona.proxy.errors import NonaError, error_body


def test_error_body_shape() -> None:
    assert error_body("nona_upstream_timeout", "upstream timed out", "server_error") == {
        "error": {
            "message": "upstream timed out",
            "type": "server_error",
            "code": "nona_upstream_timeout",
            "param": None,
        }
    }


def test_nona_error_carries_status_and_code() -> None:
    error = NonaError(422, "nona_unsupported_content", "no images", type="invalid_request_error")
    assert (error.status, error.code, error.type) == (
        422,
        "nona_unsupported_content",
        "invalid_request_error",
    )
    assert str(error) == "no images"


def test_nona_error_defaults_to_server_error() -> None:
    assert NonaError(502, "nona_upstream_unavailable", "upstream unreachable").type == "server_error"
