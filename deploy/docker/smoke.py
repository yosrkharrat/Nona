"""Smoke check of a running release image (S8 spec §5.2), run by the image workflow on the CI runner.

Expects `nona` (the image under test, NER on) published on 127.0.0.1:8787 with the load mock as its upstream.
Standard library only: it runs on the runner's Python, not in the project's environment.

1. waits for `/healthz` (the model takes a while to load);
2. sends one chat whose message holds a synthetic name and phone: the mock quotes what it received, Nona
   restores it, so the reply must hold both values again;
3. asks the inspection API inside the container (it only answers local callers) what Nona sends upstream for
   the same text: placeholders, never the values.

    python3 deploy/docker/smoke.py --container nona
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8787"
NAME = "Mariem Ouertani"
PHONE = "22 123 456"
TEXT = f"Bonjour, c'est {NAME}, rappelle-moi au {PHONE} demain."
INSPECT = f"""
import json, urllib.request
request = urllib.request.Request(
    "{BASE}/v1/nona/anonymize",
    data=json.dumps({{"text": {TEXT!r}}}).encode(),
    headers={{"Content-Type": "application/json"}},
)
print(urllib.request.urlopen(request, timeout=60).read().decode())
"""


class SmokeError(Exception):
    pass


def _post(path: str, body: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(  # noqa: S310 - fixed local URL
        BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed local URL
        return json.loads(response.read())


def wait_ready(timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(BASE + "/healthz", timeout=5) as response:  # noqa: S310
                if json.loads(response.read()).get("ner") is True:
                    return
                raise SmokeError("/healthz says NER is off: the image must run with the model")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.monotonic() > deadline:
                raise SmokeError(f"no answer from {BASE}/healthz after {timeout_s:.0f} s") from None
            time.sleep(2)


def check_round_trip() -> None:
    reply = _post("/v1/chat/completions", {"model": "load", "messages": [{"role": "user", "content": TEXT}]})
    try:
        content = reply["choices"][0]["message"]["content"]  # type: ignore[index]
    except (KeyError, IndexError, TypeError):
        raise SmokeError(f"unexpected reply shape: {reply!r}") from None
    for value in (NAME, PHONE):
        if value not in str(content):
            raise SmokeError(f"the reply lacks {value!r}: restoration failed")


def check_upstream_view(container: str) -> None:
    out = subprocess.run(  # noqa: S603 - fixed argv
        ["docker", "exec", container, "python", "-c", INSPECT],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    text = json.loads(out)["text"]
    for value in (NAME, PHONE):
        if value in text:
            raise SmokeError(f"{value!r} would reach the upstream: {text!r}")
    for placeholder in ("PERSON_1", "PHONE_1"):
        if placeholder not in text:
            raise SmokeError(f"{placeholder} missing from what goes upstream: {text!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--container", required=True, help="name of the running nona container")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for /healthz")
    args = parser.parse_args(argv)
    try:
        wait_ready(args.timeout)
        check_round_trip()
        check_upstream_view(args.container)
    except (SmokeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"smoke: FAILED: {exc}", file=sys.stderr)
        return 1
    print("smoke: ok (ready with NER, values restored, placeholders upstream)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
