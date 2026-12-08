"""`python -m nona.bench.load` arguments (#164, spec §4.8)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from nona.bench.load import __main__ as cli
from nona.bench.load.__main__ import main, parse_args
from nona.bench.load.chats import Chats
from nona.bench.load.k6 import Measured
from nona.bench.load.run import RunResult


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


class _Main:
    """`main` with the chats, k6 and the measurement faked; records the meta it writes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed: int = 0) -> None:
        self.meta: dict[str, Any] = {}
        self.workdirs: list[Path] = []
        self.measured: Any = None
        built = Chats(
            chats=tuple(tuple(f"c{c} m{k} " + "x" * c for k in range(10)) for c in range(3)),
            used=("t",), left_out=(), dropped=(), redrawn=0,
        )  # fmt: skip
        monkeypatch.setattr(cli, "build_chats", lambda count, seed: built)
        monkeypatch.setattr(cli, "ensure_k6", lambda pin: tmp_path / "k6")
        monkeypatch.setattr(cli, "k6_version", lambda binary: "k6 v2.4.0")

        def measure(
            chats: Any, warmup: Any, targets: Any, clients: Any, k6: Path, workdir: Path
        ) -> list[RunResult]:
            self.workdirs.append(workdir)
            self.measured = chats
            m = Measured(20, 20 - failed, {"503": 0, "504": failed, "other": 0, "transport": 0}, 1.0, 20.0,
                         1.0, 2.0, None, None)  # fmt: skip
            return [RunResult(t, 1, m, None, None) for t in targets]

        monkeypatch.setattr(cli, "measure", measure)

        def write(results: Any, meta: dict[str, Any], out: Path, day: Any) -> Path:
            self.meta = meta
            return out / "x.json"

        monkeypatch.setattr(cli, "write", write)


def test_meta_describes_the_measured_chats_not_the_warmup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _Main(monkeypatch, tmp_path)
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    assert len(fake.measured) == 2
    assert fake.meta["chats"] == 2
    # Chats 0 and 1 have messages of 6 and 7 characters; the warm-up's 8 don't count (7 if they did).
    assert fake.meta["median_chars_per_message"] == 6.5


def test_failed_smoke_keeps_its_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _Main(monkeypatch, tmp_path, failed=1)
    assert main(["--smoke", "--out", str(tmp_path)]) == 1
    assert fake.workdirs[0].is_dir()
    shutil.rmtree(fake.workdirs[0])


def test_passed_smoke_deletes_its_work_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _Main(monkeypatch, tmp_path)
    assert main(["--smoke", "--out", str(tmp_path)]) == 0
    assert not fake.workdirs[0].exists()
