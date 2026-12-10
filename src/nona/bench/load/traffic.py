"""Steady synthetic traffic for the Compose demo (S8 spec §5.6), so its dashboard has something to show.

It walks the load test's dev chats (`nona.bench.load.chats`: synthetic, never `test`) through Nona turn by
turn, keeping each restored reply in the history, at a low steady rate, forever (or `--max` requests). When a
set of chats runs out it builds the next one from the next seed.

It refuses to talk to a real provider: Nona's upstream must be the load mock. It reads the mock's `/stats`
before the first request, after it, and then every `CHECK_EVERY` requests: if requests went out since the last
check and the mock's count didn't change, Nona isn't sending to the mock (whether its upstream answered or
refused), and the generator stops (exit 1) instead of spending someone's API credits. A count that changed in
either direction passes, so a restarted mock (its count starts again at 0) isn't mistaken for a provider; a
repointed Nona is caught within two checks. Log lines carry counts only, never message text.

    python -m nona.bench.load.traffic --target http://nona:8787/v1 --mock http://mock:8000 --rate 2
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import httpx

from nona.bench.load.chats import DEFAULT_SEED, build_chats

CHECK_EVERY = 50
CHATS_PER_SET = 16
STATS_TRIES = 3
STATS_RETRY_S = 2.0


class TrafficError(Exception):
    """The generator must stop; the message says why."""


@dataclass(frozen=True)
class Totals:
    sent: int
    errors: int


def _chats(seed: int, count: int) -> Iterator[tuple[str, ...]]:
    while True:
        yield from build_chats(count, seed).chats
        seed += 1


def _received(client: httpx.Client, mock: str, sleep: Callable[[float], None]) -> int:
    """The mock's count of completions, with a few retries (the mock may be restarting)."""
    for attempt in range(STATS_TRIES):
        try:
            response = client.get(f"{mock}/stats", timeout=10)
            response.raise_for_status()
            return int(response.json()["received"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            if attempt == STATS_TRIES - 1:
                raise TrafficError(f"can't read the mock's /stats at {mock}: {type(exc).__name__}") from None
            sleep(STATS_RETRY_S)
    raise AssertionError("unreachable")


def run(
    target: str,
    mock: str,
    *,
    client: httpx.Client,
    rate: float = 2.0,
    max_requests: int | None = None,
    chats: int = CHATS_PER_SET,
    seed: int = DEFAULT_SEED,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> Totals:
    """Send chats through `target` (Nona's base URL) at `rate` requests per second. Raises `TrafficError` when
    the mock at `mock` didn't see what Nona answered."""
    interval = 1.0 / rate
    sent = errors = 0
    last_received = _received(client, mock, sleep)
    next_at = clock()
    for chat in _chats(seed, chats):
        history: list[dict[str, str]] = []
        for message in chat:
            if max_requests is not None and sent >= max_requests:
                return Totals(sent, errors)
            if sent:
                next_at += interval
                sleep(max(0.0, next_at - clock()))
                next_at = max(next_at, clock())  # a slow request is never repaid with a burst
            history.append({"role": "user", "content": message})
            try:
                response = client.post(
                    f"{target}/chat/completions", json={"model": "demo", "messages": history}, timeout=60
                )
                reply = response.json()["choices"][0]["message"]["content"] if response.is_success else None
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                response, reply = None, None
            sent += 1
            if isinstance(reply, str):
                history.append({"role": "assistant", "content": reply})
            else:
                errors += 1
                history.pop()
                status = response.status_code if response is not None else "no answer"
                log(f"traffic: request {sent} failed ({status})")
            if sent == 1 or sent % CHECK_EVERY == 1:
                received = _received(client, mock, sleep)
                if received == last_received:
                    raise TrafficError(
                        "traffic only runs against the mock: requests went out through Nona and the mock "
                        "saw none of them, so Nona's upstream is something else (a real provider?)"
                    )
                last_received = received
            if sent % CHECK_EVERY == 0:
                log(f"traffic: {sent} requests sent, {errors} failed")
    raise AssertionError("unreachable: the chats never run out")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.load.traffic", description=__doc__)
    parser.add_argument("--target", required=True, help="Nona's base URL, e.g. http://nona:8787/v1")
    parser.add_argument("--mock", required=True, help="the load mock's URL, e.g. http://mock:8000")
    parser.add_argument("--rate", type=float, default=2.0, help="requests per second (default: 2)")
    parser.add_argument(
        "--max", type=int, default=None, help="stop after this many requests (default: never)"
    )
    args = parser.parse_args(argv)
    if args.rate <= 0:
        parser.error("--rate must be > 0")
    try:
        with httpx.Client() as client:
            totals = run(args.target, args.mock, client=client, rate=args.rate, max_requests=args.max)
    except TrafficError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"traffic: done, {totals.sent} requests sent, {totals.errors} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
