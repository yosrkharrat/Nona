"""Smoke check of a running release image (S8 spec §5.2), run by the image workflow on the CI runner.

Expects `nona` (the image under test, NER on) published on 127.0.0.1:8787 with the load mock as its upstream.
Standard library only: it runs on the runner's Python, not in the project's environment.

1. waits for `/healthz` (the model takes a while to load);
2. sends one chat whose message holds a synthetic name and phone: the mock quotes what it received, Nona
   restores it, so the reply must hold both values again;
3. reads what the mock actually received for that chat (`GET /last`, inside the mock's container: its port
   isn't published): placeholders, never the values;
4. fetches the FR-18 page's three files inside Nona's container (local there): they ship in the image; and
   checks the page answers 404 from the host, through the port mapping.

    python3 deploy/docker/smoke.py --mock-container mock --nona-container nona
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
LAST = (
    "import urllib.request; "
    "print(urllib.request.urlopen('http://127.0.0.1:8000/last', timeout=30).read().decode())"
)


# Each of the page's files, with a marker its real content holds: an empty or stale file doesn't pass.
DEMO = """
import urllib.request
for path, marker in (("/demo", b"/demo/demo.js"), ("/demo/demo.js", b"/v1/nona/anonymize"),
                     ("/demo/demo.css", b"mark.t-PERSON")):
    r = urllib.request.urlopen("http://127.0.0.1:8787" + path, timeout=30)
    print(path, r.status, r.headers["Content-Security-Policy"] is not None, marker in r.read())
"""
DEMO_OK = "/demo 200 True True\n/demo/demo.js 200 True True\n/demo/demo.css 200 True True"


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
        except urllib.error.HTTPError as exc:
            if (
                exc.code < 500 or time.monotonic() > deadline
            ):  # a 4xx won't get better; a 5xx may, while loading
                raise SmokeError(f"/healthz answered {exc.code}") from None
            time.sleep(2)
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


def check_mock_saw_placeholders(mock_container: str) -> None:
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv
            ["docker", "exec", mock_container, "python", "-c", LAST],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise SmokeError(f"reading the mock's /last failed: {exc.stderr.strip() or exc}") from None
    try:
        body = json.loads(out)["body"]
    except (ValueError, KeyError, TypeError):
        raise SmokeError(f"unexpected answer from the mock's /last: {out!r}") from None
    if body is None:
        raise SmokeError("the mock received nothing")
    sent = json.dumps(body, ensure_ascii=False)
    for value in (NAME, PHONE):
        if value in sent:
            raise SmokeError(f"{value!r} reached the upstream: {sent}")
    for placeholder in ("PERSON_1", "PHONE_1"):
        if placeholder not in sent:
            raise SmokeError(f"{placeholder} missing from what reached the upstream: {sent}")


def check_demo_page(nona_container: str) -> None:
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv
            ["docker", "exec", nona_container, "python", "-c", DEMO],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        raise SmokeError(f"fetching /demo in the container failed: {exc.stderr.strip() or exc}") from None
    if out != DEMO_OK:
        raise SmokeError(f"the page's files inside the container: {out!r} (path, status, CSP, content)")
    # From the host, through the port mapping, the caller isn't loopback: the page must not answer.
    try:
        with urllib.request.urlopen(BASE + "/demo", timeout=10):  # noqa: S310 - fixed local URL
            pass
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 404:
            return
        raise SmokeError(f"/demo from the host answered {exc.code}, expected 404") from None
    raise SmokeError("/demo answered the host through the port mapping: it must be local callers only")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mock-container", required=True, help="name of the running mock container")
    parser.add_argument("--nona-container", required=True, help="name of the running nona container")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for /healthz")
    args = parser.parse_args(argv)
    try:
        wait_ready(args.timeout)
        check_round_trip()
        check_mock_saw_placeholders(args.mock_container)
        check_demo_page(args.nona_container)
    except (SmokeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"smoke: FAILED: {exc}", file=sys.stderr)
        return 1
    print(
        "smoke: ok (ready with NER, placeholders upstream, values restored, "
        "/demo served inside and 404 from the host)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
