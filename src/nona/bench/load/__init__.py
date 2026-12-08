"""`python -m nona.bench.load`: the k6 load test (NFR-15, #164; design in
docs/superpowers/specs/2026-12-08-s7-load-design.md).

`nona serve`, with NER off and on, against a mock upstream at 1, 8 and 32 k6 clients, with real-chat traffic:
every request carries the chat's history, and the user's new message and the reply before it are new to the
proxy. Reports requests per second, p50/p95 latency and p50/p95 overhead against the same traffic sent
straight to the mock.
"""

from __future__ import annotations


class LoadError(Exception):
    """The load test can't run or can't trust what it measured. The message never quotes a message's text."""
