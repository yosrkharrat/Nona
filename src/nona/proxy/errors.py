"""Errors in the OpenAI shape (`{"error": {"message", "type", "code", "param"}}`, 02 §1).

Messages are fixed text written here. They never quote the request, a header or the upstream URL, because
error bodies reach clients and logs (deep dive G).
"""

from __future__ import annotations

from typing import Literal

ErrorType = Literal["invalid_request_error", "server_error"]


def error_body(code: str, message: str, type: ErrorType) -> dict[str, dict[str, str | None]]:
    return {"error": {"message": message, "type": type, "code": code, "param": None}}


class NonaError(Exception):
    """An error the proxy answers with itself, as `status` and an OpenAI-shaped body."""

    def __init__(self, status: int, code: str, message: str, type: ErrorType = "server_error") -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.type: ErrorType = type
