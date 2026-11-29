"""Errors in the OpenAI shape (`{"error": {"message", "type", "code", "param"}}`, 02 §1).

Messages are fixed text written here. They never quote the request, a header or the upstream URL, because
error bodies reach clients and logs (deep dive G). Codes are a closed set, so telemetry can record them.
"""

from __future__ import annotations

from typing import Literal, get_args

ErrorType = Literal["invalid_request_error", "server_error"]
ErrorCode = Literal[
    "nona_body_too_large",
    "nona_detector_timeout",
    "nona_detector_unavailable",
    "nona_http_error",
    "nona_internal_error",
    "nona_invalid_request",
    "nona_method_not_allowed",
    "nona_not_found",
    "nona_stream_not_supported",
    "nona_unsupported_content",
    "nona_upstream_timeout",
    "nona_upstream_unavailable",
]
ERROR_CODES: frozenset[str] = frozenset(get_args(ErrorCode))


def error_body(code: ErrorCode, message: str, type: ErrorType) -> dict[str, dict[str, str | None]]:
    return {"error": {"message": message, "type": type, "code": code, "param": None}}


class NonaError(Exception):
    """An error the proxy answers with itself, as `status` and an OpenAI-shaped body."""

    def __init__(self, status: int, code: ErrorCode, message: str, type: ErrorType = "server_error") -> None:
        super().__init__(message)
        self.status = status
        self.code: ErrorCode = code
        self.type: ErrorType = type
