"""The Compose demo's traffic generator (S8 spec §5.6): synthetic dev chats through Nona, to the mock only."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import respx

from nona.bench.load.chats import USER_TURNS_PER_CHAT
from nona.bench.load.traffic import Totals, TrafficError, main, run

TARGET = "http://nona:8787/v1"
MOCK = "http://mock:8000"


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


class Mock:
    """The mock's /stats: counts what reached it, unless told to stall."""

    def __init__(self, router: respx.MockRouter, stall_after: int | None = None) -> None:
        self.received = 0
        self.stall_after = stall_after
        router.get(f"{MOCK}/stats").mock(
            side_effect=lambda _: httpx.Response(200, json={"received": self.received})
        )

    def seen(self) -> None:
        if self.stall_after is None or self.received < self.stall_after:
            self.received += 1


def _run(
    router: respx.MockRouter,
    mock: Mock,
    clock: FakeClock,
    answer: Callable[[httpx.Request], httpx.Response] | None = None,
    **kwargs: Any,
) -> Totals:
    def quote_and_count(request: httpx.Request) -> httpx.Response:
        mock.seen()
        return _quote(request)

    router.post(f"{TARGET}/chat/completions").mock(side_effect=answer or quote_and_count)
    with httpx.Client() as client:
        return run(
            TARGET, MOCK, client=client, sleep=clock.sleep, clock=clock.clock, log=lambda line: None, **kwargs
        )


def _sent(router: respx.MockRouter) -> list[list[dict[str, str]]]:
    return [json.loads(c.request.content)["messages"] for c in router.calls if c.request.method == "POST"]


def test_chats_go_turn_by_turn_with_the_restored_replies() -> None:
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router)
        totals = _run(router, mock, FakeClock(), rate=2.0, max_requests=3)
        sent = _sent(router)
    assert totals == Totals(sent=3, errors=0)
    assert [len(m) for m in sent] == [1, 3, 5]
    assert [m["role"] for m in sent[2]] == ["user", "assistant", "user", "assistant", "user"]
    assert sent[2][1]["content"] == f"Noted: «{sent[0][0]['content']}»"


def test_paced_to_the_rate() -> None:
    clock = FakeClock()
    with respx.mock(assert_all_called=False) as router:
        _run(router, Mock(router), clock, rate=2.0, max_requests=5)
    assert clock.slept == pytest.approx(2.0)  # 4 gaps of 0.5 s


def test_stops_after_one_request_when_the_mock_did_not_see_it() -> None:
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router, stall_after=0)  # a real provider behind Nona: the mock never hears of it
        with pytest.raises(TrafficError, match="only runs against the mock"):
            _run(router, mock, FakeClock(), rate=2.0, max_requests=10)
        assert len(_sent(router)) == 1


def test_a_repoint_mid_run_is_caught_within_two_checks() -> None:
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router, stall_after=30)  # someone repointed Nona after the start
        with pytest.raises(TrafficError):
            _run(router, mock, FakeClock(), rate=100.0, max_requests=200)
        # The window holding the repoint still moved the count; the next one didn't.
        assert len(_sent(router)) == 101


def test_errors_are_counted_and_the_loop_goes_on() -> None:
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router)
        calls = 0

        def flaky(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            mock.seen()
            return (
                httpx.Response(504, json={"error": {"code": "nona_timeout"}})
                if calls == 2
                else _quote(request)
            )

        totals = _run(router, mock, FakeClock(), flaky, rate=2.0, max_requests=4)
    assert totals == Totals(sent=4, errors=1)


def test_a_new_set_of_chats_when_one_runs_out() -> None:
    with respx.mock(assert_all_called=False) as router:
        _run(router, Mock(router), FakeClock(), rate=100.0, max_requests=USER_TURNS_PER_CHAT + 2, chats=1)
        sent = _sent(router)
    assert len(sent[USER_TURNS_PER_CHAT]) == 1  # a new chat starts from its first message
    assert sent[USER_TURNS_PER_CHAT][0]["content"] != sent[0][0]["content"]  # from the next seed


def test_log_lines_carry_counts_never_text() -> None:
    lines: list[str] = []
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router)
        router.post(f"{TARGET}/chat/completions").mock(side_effect=lambda r: (mock.seen(), _quote(r))[1])
        with httpx.Client() as client:
            clock = FakeClock()
            run(
                TARGET,
                MOCK,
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


def test_cli_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Totals:
        raise TrafficError("traffic only runs against the mock")

    monkeypatch.setattr("nona.bench.load.traffic.run", refuse)
    assert main(["--target", TARGET, "--mock", MOCK]) == 1
    monkeypatch.setattr("nona.bench.load.traffic.run", lambda *a, **k: Totals(sent=1, errors=0))
    assert main(["--target", TARGET, "--mock", MOCK, "--max", "1"]) == 0


def test_stops_when_nona_fails_and_the_mock_saw_nothing() -> None:
    """A real provider behind Nona answering 401 to the generator (it sends no key): every request fails and
    the mock never hears of them. That must stop it too, not only unseen successes."""
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router)
        refused = lambda request: httpx.Response(401, json={"error": {"code": "invalid_api_key"}})  # noqa: E731
        with pytest.raises(TrafficError, match="only runs against the mock"):
            _run(router, mock, FakeClock(), refused, rate=2.0, max_requests=10)
        assert len(_sent(router)) == 1


def test_a_mock_restart_is_not_a_real_provider() -> None:
    """The mock's counter starts again at 0 when it restarts: re-baseline, don't stop."""
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router)
        calls = 0

        def answer(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 30:
                mock.received = 0  # restarted
            mock.seen()
            return _quote(request)

        totals = _run(router, mock, FakeClock(), answer, rate=100.0, max_requests=120)
    assert totals == Totals(sent=120, errors=0)


def test_a_slow_request_is_not_repaid_with_a_burst() -> None:
    clock = FakeClock()
    with respx.mock(assert_all_called=False) as router:
        mock = Mock(router)
        calls = 0

        def slow_once(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 2:
                clock.now += 30.0  # one request took 30 s
            mock.seen()
            return _quote(request)

        _run(router, mock, clock, slow_once, rate=2.0, max_requests=6)
    assert clock.slept == pytest.approx(2.0)  # the 4 gaps after the slow one still wait 0.5 s each
