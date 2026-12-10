"""The Compose demo's traffic generator (S8 spec §5.6): synthetic dev chats through Nona, to the mock only."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import respx

from nona.bench.load.chats import USER_TURNS_PER_CHAT
from nona.bench.load.traffic import Totals, main, run

TARGET = "http://nona:8787/v1"
MOCK_UPSTREAM = "http://mock:8000/v1"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += seconds


def _quote(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    content = body["messages"][-1]["content"]
    message = {"role": "assistant", "content": f"Noted: «{content}»"}
    return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})


def _run(
    router: respx.MockRouter,
    clock: FakeClock,
    answer: Callable[[httpx.Request], httpx.Response] = _quote,
    **kwargs: Any,
) -> Totals:
    router.post(f"{TARGET}/chat/completions").mock(side_effect=answer)
    with httpx.Client() as client:
        return run(
            TARGET, client=client, sleep=clock.sleep, clock=clock.clock, log=lambda line: None, **kwargs
        )


def _sent(router: respx.MockRouter) -> list[list[dict[str, str]]]:
    return [json.loads(c.request.content)["messages"] for c in router.calls if c.request.method == "POST"]


def test_chats_go_turn_by_turn_with_the_restored_replies() -> None:
    with respx.mock(assert_all_called=False) as router:
        totals = _run(router, FakeClock(), rate=2.0, max_requests=3)
        sent = _sent(router)
    assert totals == Totals(sent=3, errors=0)
    assert [len(m) for m in sent] == [1, 3, 5]
    assert [m["role"] for m in sent[2]] == ["user", "assistant", "user", "assistant", "user"]
    assert sent[2][1]["content"] == f"Noted: «{sent[0][0]['content']}»"


def test_requests_carry_no_credentials() -> None:
    """With no key, a real provider behind Nona refuses the generator's requests: it can't spend anything."""
    with respx.mock(assert_all_called=False) as router:
        _run(router, FakeClock(), rate=2.0, max_requests=2)
        headers = [c.request.headers for c in router.calls]
    for h in headers:
        assert "authorization" not in h
        assert "api-key" not in h


def test_paced_to_the_rate() -> None:
    clock = FakeClock()
    with respx.mock(assert_all_called=False) as router:
        _run(router, clock, rate=2.0, max_requests=5)
    assert clock.slept == pytest.approx(2.0)  # 4 gaps of 0.5 s


def test_a_slow_request_is_not_repaid_with_a_burst() -> None:
    clock = FakeClock()
    calls = 0

    def slow_once(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            clock.now += 30.0  # this request took 30 s
        return _quote(request)

    with respx.mock(assert_all_called=False) as router:
        _run(router, clock, slow_once, rate=2.0, max_requests=6)
    # 0.5 s before request 2; none before 3 (late) and 4 (the one interval of slack that absorbs small sleep
    # overshoots); then 0.5 s before 5 and 6. At most one catch-up request, not a burst of 60.
    assert clock.slept == pytest.approx(1.5)


def test_errors_are_counted_and_the_loop_goes_on() -> None:
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return (
            httpx.Response(504, json={"error": {"code": "nona_timeout"}}) if calls == 2 else _quote(request)
        )

    with respx.mock(assert_all_called=False) as router:
        totals = _run(router, FakeClock(), flaky, rate=2.0, max_requests=4)
    assert totals == Totals(sent=4, errors=1)


def test_unreachable_nona_is_an_error_not_a_crash() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with respx.mock(assert_all_called=False) as router:
        totals = _run(router, FakeClock(), down, rate=2.0, max_requests=3)
    assert totals == Totals(sent=3, errors=3)


def test_a_new_set_of_chats_when_one_runs_out() -> None:
    with respx.mock(assert_all_called=False) as router:
        _run(router, FakeClock(), rate=100.0, max_requests=USER_TURNS_PER_CHAT + 2, chats=1)
        sent = _sent(router)
    assert len(sent[USER_TURNS_PER_CHAT]) == 1  # a new chat starts from its first message
    assert sent[USER_TURNS_PER_CHAT][0]["content"] != sent[0][0]["content"]  # from the next seed


def test_log_lines_carry_counts_never_text() -> None:
    lines: list[str] = []
    clock = FakeClock()
    with respx.mock(assert_all_called=False) as router:
        router.post(f"{TARGET}/chat/completions").mock(side_effect=_quote)
        with httpx.Client() as client:
            run(
                TARGET,
                client=client,
                rate=100.0,
                max_requests=60,
                sleep=clock.sleep,
                clock=clock.clock,
                log=lines.append,
            )
        texts = [m["content"] for messages in _sent(router) for m in messages]
    assert lines
    for line in lines:
        assert not any(text in line for text in texts)


@pytest.mark.parametrize(
    "upstream", ["https://api.openai.com/v1", "http://localhost:11434/v1", "http://mock.example.com/v1", ""]
)
def test_refuses_to_start_unless_nonas_upstream_is_the_mock(
    upstream: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compose passes Nona's own `NONA_UPSTREAM` here: anything but the mock and not one request goes out."""

    def must_not_run(*args: Any, **kwargs: Any) -> Totals:
        raise AssertionError("sent traffic")

    monkeypatch.setattr("nona.bench.load.traffic.run", must_not_run)
    assert main(["--target", TARGET, "--nona-upstream", upstream]) == 1
    assert "only runs against the mock" in capsys.readouterr().err


def test_starts_against_the_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nona.bench.load.traffic.run", lambda *a, **k: Totals(sent=1, errors=0))
    assert main(["--target", TARGET, "--nona-upstream", MOCK_UPSTREAM, "--max", "1"]) == 0


def test_the_cli_client_has_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client `main` builds carries no auth and no default headers, so no key can ever leave with it."""
    built: list[dict[str, Any]] = []
    real_client = httpx.Client

    def capture(*args: Any, **kwargs: Any) -> httpx.Client:
        built.append(kwargs)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("nona.bench.load.traffic.httpx.Client", capture)
    monkeypatch.setattr("nona.bench.load.traffic.run", lambda *a, **k: Totals(sent=0, errors=0))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-be-read")
    assert main(["--target", TARGET, "--nona-upstream", MOCK_UPSTREAM, "--max", "1"]) == 0
    (kwargs,) = built
    assert "auth" not in kwargs
    assert "headers" not in kwargs


def test_a_long_outage_logs_a_summary_not_a_line_per_request() -> None:
    lines: list[str] = []
    clock = FakeClock()

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with respx.mock(assert_all_called=False) as router:
        router.post(f"{TARGET}/chat/completions").mock(side_effect=down)
        with httpx.Client() as client:
            run(
                TARGET,
                client=client,
                rate=100.0,
                max_requests=120,
                sleep=clock.sleep,
                clock=clock.clock,
                log=lines.append,
            )
    assert len(lines) <= 3  # the first failure, then the every-50 summaries
    assert "no answer" in lines[0]


def test_a_bad_body_is_logged_as_such() -> None:
    lines: list[str] = []
    clock = FakeClock()
    with respx.mock(assert_all_called=False) as router:
        router.post(f"{TARGET}/chat/completions").mock(return_value=httpx.Response(200, json={"choices": []}))
        with httpx.Client() as client:
            run(
                TARGET,
                client=client,
                rate=100.0,
                max_requests=1,
                sleep=clock.sleep,
                clock=clock.clock,
                log=lines.append,
            )
    assert lines == ["traffic: request 1 failed (200, unreadable answer)"]
