"""Strict JSON, as the proxy reads it from a client or an upstream: no NaN, no Infinity, no number too large
for a float. What fails here can't be forwarded as JSON, so the caller refuses it or treats it as text."""

from __future__ import annotations

import json
import math

from nona.core.walker import JSON


def _not_json(_literal: str) -> JSON:
    raise ValueError


def _finite(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):  # `1e999`: Python reads it as inf, which isn't JSON
        raise ValueError
    return value


def loads(raw: str | bytes) -> JSON:
    """`raw` parsed strictly. Raises `ValueError` for what isn't strict JSON and `RecursionError` for nesting
    deeper than Python's stack."""
    loaded: JSON = json.loads(raw, parse_constant=_not_json, parse_float=_finite)
    return loaded
