"""`python -m nona.bench.ask`: a local model answers the exported requests (#143)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from nona.bench.ask import main

TODO = [
    {
        "id": "dev-0001",
        "fingerprint": "a" * 64,
        "messages": [{"role": "user", "content": "Appelle PERSON_1 au PHONE_1."}],
    },
    {
        "id": "dev-0002",
        "fingerprint": "b" * 64,
        "messages": [
            {"role": "system", "content": "Tu es poli."},
            {"role": "user", "content": "Écris à EMAIL_1."},
        ],
    },
]


def _todo(tmp_path: Path) -> Path:
    path = tmp_path / "todo.jsonl"
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in TODO), encoding="utf-8")
    return path


def _completion(content: Any, finish: str = "stop") -> dict[str, Any]:
    return {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}
        ]
    }


def _server(
    reply: Callable[[dict[str, Any]], httpx.Response], seen: list[httpx.Request]
) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply(json.loads(request.content))

    return httpx.MockTransport(handle)


def _run(tmp_path: Path, transport: httpx.MockTransport, *extra: str) -> tuple[int, Path]:
    out = tmp_path / "answered.jsonl"
    args = [str(_todo(tmp_path)), "--out", str(out), "--model", "qwen2.5:0.5b", *extra]
    return main(args, transport=transport), out


def test_each_request_is_sent_as_exported_at_temperature_0_with_the_seed_and_the_cap(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    code, _ = _run(
        tmp_path,
        _server(lambda _: httpx.Response(200, json=_completion("Ok.")), seen),
        "--url",
        "http://127.0.0.1:9/v1",
        "--seed",
        "7",
        "--max-tokens",
        "50",
    )
    assert code == 0
    assert [str(r.url) for r in seen] == ["http://127.0.0.1:9/v1/chat/completions"] * 2
    bodies = [json.loads(r.content) for r in seen]
    assert bodies == [
        {
            "model": "qwen2.5:0.5b",
            "messages": item["messages"],
            "temperature": 0,
            "seed": 7,
            "max_tokens": 50,
            "stream": False,
        }
        for item in TODO
    ]


def test_answers_are_written_in_order_with_the_id_and_fingerprint_copied(tmp_path: Path) -> None:
    replies = iter(["Je l'appelle, PERSON_1.", "C'est envoyé à EMAIL_1."])
    code, out = _run(tmp_path, _server(lambda _: httpx.Response(200, json=_completion(next(replies))), []))
    assert code == 0
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"id": "dev-0001", "fingerprint": "a" * 64, "answer": "Je l'appelle, PERSON_1."},
        {"id": "dev-0002", "fingerprint": "b" * 64, "answer": "C'est envoyé à EMAIL_1."},
    ]


def test_answers_cut_by_the_token_cap_are_kept_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    finishes = iter(["length", "stop"])
    code, out = _run(
        tmp_path, _server(lambda _: httpx.Response(200, json=_completion("Ok", next(finishes))), [])
    )
    assert code == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    err = capsys.readouterr().err
    assert "2 answer(s) written" in err
    assert "1 cut by the token cap: dev-0001" in err


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json=_completion(None)),
        httpx.Response(200, json=_completion("   ")),
    ],
    ids=["http-500", "not-json", "no-choice", "no-content", "blank"],
)
def test_a_bad_reply_is_an_error_line_and_nothing_is_written(
    response: httpx.Response, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(tmp_path, _server(lambda _: response, []))
    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("error: dev-0001: ")
    assert "Traceback" not in err
    assert not out.exists()


def test_an_unreachable_server_is_an_error_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    code, out = _run(tmp_path, httpx.MockTransport(refuse))
    assert code == 1
    assert capsys.readouterr().err.startswith("error: dev-0001: ")
    assert not out.exists()


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[]",
        json.dumps({"id": "x", "fingerprint": "f"}),
        json.dumps({**TODO[0], "messages": "hi"}),
    ],
    ids=["not-json", "not-object", "no-messages", "messages-not-list"],
)
def test_a_bad_input_line_is_an_error_with_its_number(
    line: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    todo = tmp_path / "todo.jsonl"
    todo.write_text(json.dumps(TODO[0]) + "\n" + line + "\n", encoding="utf-8")
    out = tmp_path / "answered.jsonl"
    never = httpx.MockTransport(lambda _: httpx.Response(200, json=_completion("Ok.")))
    assert main([str(todo), "--out", str(out), "--model", "m"], transport=never) == 1
    assert capsys.readouterr().err.startswith(f"error: {todo}:2: ")
    assert not out.exists()


@pytest.mark.parametrize("where", ["no/answered.jsonl", "."], ids=["no-folder", "a-folder"])
def test_a_bad_output_path_is_an_error_before_any_request(
    where: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[httpx.Request] = []
    server = _server(lambda _: httpx.Response(200, json=_completion("Ok.")), seen)
    out = tmp_path / where
    assert main([str(_todo(tmp_path)), "--out", str(out), "--model", "m"], transport=server) == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert seen == []


@pytest.mark.parametrize("cap", ["0", "-5", "abc"])
def test_the_token_cap_must_be_positive(cap: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([str(_todo(tmp_path)), "--out", str(tmp_path / "o.jsonl"), "--model", "m", "--max-tokens", cap])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "argument --max-tokens: " in err
    assert "_positive" not in err
