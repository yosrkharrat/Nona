"""`python -m nona.bench.load` arguments (#164, spec §4.8)."""

from __future__ import annotations

import pytest

from nona.bench.load.__main__ import main, parse_args


@pytest.mark.parametrize(
    "argv",
    [
        ["--targets", "nona"],  # no direct: no overhead
        ["--chats", "10", "--clients", "1,8"],  # 10 chats can't be dealt to 8 clients
        ["--targets", "direct,foo"],
        ["--clients", "0"],
    ],
)
def test_cli_rejects_bad_arguments(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2
    assert "error" in capsys.readouterr().err


def test_cli_smoke_defaults() -> None:
    args = parse_args(["--smoke"])
    assert args.chats == 2
    assert args.clients == [1]
    assert args.targets == ["direct", "nona"]


def test_cli_full_defaults() -> None:
    args = parse_args([])
    assert args.chats == 64
    assert args.clients == [1, 8, 32]
    assert args.targets == ["direct", "nona", "nona-ner"]
    assert args.seed == 20261208
