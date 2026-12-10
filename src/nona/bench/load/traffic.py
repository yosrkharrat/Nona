"""Steady synthetic traffic for the Compose demo (S8 spec §5.6), so its dashboard has something to show.

It walks the load test's dev chats (`nona.bench.load.chats`: synthetic, never `test`) through Nona turn by
turn, keeping each restored reply in the history, at a low steady rate, forever (or `--max` requests). When a
set of chats runs out it builds the next one from the next seed. A failed request is counted and the loop goes
on (Nona may be restarting); the first failure of a run is logged, then a summary every `LOG_EVERY` requests.
Log lines carry counts and statuses only, never message text.

It only runs against the load mock. Compose passes it the same `NONA_UPSTREAM` value Nona gets, and it
refuses to start unless that value is the mock (`http://mock:<port>/v1`). That checks what Compose declares,
not Nona's live upstream: a generator left running while Nona is repointed keeps going (the demo's README says
to stop the demo first). It never sends credentials, so a real provider refuses such requests rather than
bill them.

    python -m nona.bench.load.traffic --target http://nona:8787/v1 --nona-upstream http://mock:8000/v1
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from nona.bench.load.chats import DEFAULT_SEED, build_chats

LOG_EVERY = 50
CHATS_PER_SET = 16
MOCK_HOST = "mock"  # the mock's service name in deploy/compose/observability/compose.yaml


@dataclass(frozen=True)
class Totals:
    sent: int
    errors: int


def is_mock(upstream: str) -> bool:
    """`upstream` is the Compose mock: `http://mock[:port]/v1`."""
    parts = urlsplit(upstream)
    return parts.scheme == "http" and parts.hostname == MOCK_HOST and parts.path.rstrip("/") == "/v1"


def _chats(seed: int, count: int) -> Iterator[tuple[str, ...]]:
    while True:
        yield from build_chats(count, seed).chats
        seed += 1


def run(
    target: str,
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
    """Send chats through `target` (Nona's base URL) at about `rate` per second, without credentials."""
    interval = 1.0 / rate
    sent = errors = 0
    failing = False
    next_at = clock()
    for chat in _chats(seed, chats):
        history: list[dict[str, str]] = []
        for message in chat:
            if max_requests is not None and sent >= max_requests:
                return Totals(sent, errors)
            if sent:
                next_at += interval
                sleep(max(0.0, next_at - clock()))
                next_at = max(next_at, clock() - interval)  # a long stall isn't repaid with a burst
            history.append({"role": "user", "content": message})
            reply: object = None
            failure = "no answer"
            try:
                response = client.post(
                    f"{target}/chat/completions", json={"model": "demo", "messages": history}, timeout=60
                )
                failure = str(response.status_code)
                if response.is_success:
                    failure += ", unreadable answer"
                    reply = response.json()["choices"][0]["message"]["content"]
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                pass
            sent += 1
            if isinstance(reply, str):
                history.append({"role": "assistant", "content": reply})
                failing = False
            else:
                errors += 1
                history.pop()
                if not failing:  # the first of a run of failures; the summaries count the rest
                    log(f"traffic: request {sent} failed ({failure})")
                failing = True
            if sent % LOG_EVERY == 0:
                log(f"traffic: {sent} requests sent, {errors} failed")
    raise AssertionError("unreachable: the chats never run out")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.load.traffic", description=__doc__)
    parser.add_argument("--target", required=True, help="Nona's base URL, e.g. http://nona:8787/v1")
    parser.add_argument(
        "--nona-upstream", required=True, help="the upstream Nona was given (NONA_UPSTREAM): must be the mock"
    )
    parser.add_argument("--rate", type=float, default=2.0, help="requests per second (default: 2)")
    parser.add_argument(
        "--max", type=int, default=None, help="stop after this many requests (default: never)"
    )
    args = parser.parse_args(argv)
    if args.rate <= 0:
        parser.error("--rate must be > 0")
    if not is_mock(args.nona_upstream):
        print(
            f"error: traffic only runs against the mock (http://{MOCK_HOST}:<port>/v1); Nona's upstream is "
            f"{args.nona_upstream!r}, so no synthetic traffic is sent",
            file=sys.stderr,
        )
        return 1
    with httpx.Client() as client:
        totals = run(args.target, client=client, rate=args.rate, max_requests=args.max)
    print(f"traffic: done, {totals.sent} requests sent, {totals.errors} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
