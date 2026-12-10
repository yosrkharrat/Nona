from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from nona import __version__
from nona.cli import main
from nona.core.pipeline import DetectorError


def test_version_flag_prints_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"nona {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: nona" in capsys.readouterr().out


# --- nona serve / nona scan (#114) --------------------------------------------------------------------------

DISABLED = "detection:\n  ner: disabled\n"


class _Calls:
    def __init__(self) -> None:
        self.calls: list[tuple[object, dict[str, object]]] = []

    def __call__(self, app: object, **options: object) -> None:
        self.calls.append((app, options))


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    calls = _Calls()
    monkeypatch.setattr("uvicorn.run", calls)
    monkeypatch.setattr("nona.serve.safe_logging", lambda level: None)  # leave the test process's logging
    return calls


def _config(tmp_path: Path, text: str = DISABLED) -> str:
    path = tmp_path / "nona.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_serve_warm_up_failure_exits_cleanly(
    tmp_path: Path, served: _Calls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # #187: a detector failing on the warm-up would fail every request closed. The port never opens, and the
    # error names the recognizer only, like `nona scan`, instead of a traceback.
    def broken(self: object, text: str) -> None:
        raise DetectorError("ner") from RuntimeError("inner detail")

    monkeypatch.setattr("nona.core.pipeline.Nona.anonymize", broken)
    assert main(["serve", "--config", _config(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "error: recognizer 'ner' failed" in err
    assert "detection.ner: disabled" in err  # the way out, as when the model fails to load
    assert "inner detail" not in err
    assert "Traceback" not in err
    assert not served.calls


def test_serve_missing_config(tmp_path: Path, served: _Calls, capsys: pytest.CaptureFixture[str]) -> None:
    missing = str(tmp_path / "absent.yaml")
    assert main(["serve", "--config", missing]) == 2
    assert missing in capsys.readouterr().err
    assert not served.calls


def test_serve_bad_config(tmp_path: Path, served: _Calls, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serve", "--config", _config(tmp_path, "detection:\n  ner: off\n")]) == 2
    assert "detection.ner" in capsys.readouterr().err
    assert not served.calls


def test_serve_without_extra(
    tmp_path: Path, served: _Calls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("nona.models._has_gliner", lambda: False)
    assert main(["serve", "--config", _config(tmp_path, "server:\n  port: 8787\n")]) == 1
    assert "nona-proxy[ner]" in capsys.readouterr().err
    assert not served.calls


def test_serve_without_weights(
    tmp_path: Path, served: _Calls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("nona.models._has_gliner", lambda: True)
    monkeypatch.setenv("NONA_MODELS_DIR", str(tmp_path / "models"))
    assert main(["serve"]) == 1
    assert "nona models pull" in capsys.readouterr().err
    assert not served.calls


def test_serve_starts(tmp_path: Path, served: _Calls) -> None:
    assert main(["serve", "--config", _config(tmp_path)]) == 0
    (_app, options) = served.calls[0]
    assert options["host"] == "127.0.0.1"
    assert options["port"] == 8787
    assert options["access_log"] is False


def test_serve_flags_override(tmp_path: Path, served: _Calls) -> None:
    config = _config(tmp_path)
    assert main(["serve", "--config", config, "--port", "9000", "--upstream", "https://up.test/v1"]) == 0
    (app, options) = served.calls[0]
    assert options["port"] == 9000
    assert app.state.settings.upstream_base_url == "https://up.test/v1"  # type: ignore[attr-defined]


@pytest.mark.parametrize("args", [["--port", "0"], ["--port", "70000"], ["--upstream", "up.test"]])
def test_serve_bad_flags(tmp_path: Path, served: _Calls, args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["serve", "--config", _config(tmp_path), *args])
    assert caught.value.code == 2
    assert not served.calls


SCANNED = "Appelle Ahmed Ben Salem au +216 22 123 456\n"


def test_scan_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "in.txt"
    source.write_text(SCANNED, encoding="utf-8")
    assert main(["scan", str(source), "--config", _config(tmp_path)]) == 0
    assert capsys.readouterr().out == "Appelle PERSON_1 au PHONE_1\n"


def test_scan_json_from_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(SCANNED.encode()), encoding="utf-8"))
    assert main(["scan", "-", "--config", _config(tmp_path), "--format", "json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["text"] == "Appelle PERSON_1 au PHONE_1\n"
    assert [(e["placeholder"], e["value"]) for e in out["entities"]] == [
        ("PERSON_1", "Ahmed Ben Salem"),
        ("PHONE_1", "+216 22 123 456"),
    ]


def test_scan_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["scan", str(tmp_path / "absent.txt"), "--config", _config(tmp_path)]) == 1
    assert "absent.txt" in capsys.readouterr().err


def test_scan_needs_the_model_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("nona.models._has_gliner", lambda: False)
    source = tmp_path / "in.txt"
    source.write_text(SCANNED, encoding="utf-8")
    assert main(["scan", str(source)]) == 1
    assert "nona-proxy[ner]" in capsys.readouterr().err


def test_serve_names_its_config_whatever_the_level(
    tmp_path: Path, served: _Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path, DISABLED + "logging:\n  level: error\n")
    assert main(["serve", "--config", config]) == 0
    assert str(Path(config).resolve()) in capsys.readouterr().err


def test_serve_checks_otlp_before_the_model(
    tmp_path: Path, served: _Calls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("nona.config._has_otlp", lambda: False)
    monkeypatch.setattr("nona.models._has_gliner", lambda: False)
    config = _config(tmp_path, "observability:\n  otlp_endpoint: http://localhost:4318\n")
    assert main(["serve", "--config", config]) == 2
    assert "otlp" in capsys.readouterr().err
    assert not served.calls


def test_scan_ignores_otlp_and_names_its_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("nona.config._has_otlp", lambda: False)
    config = _config(tmp_path, DISABLED + "observability:\n  otlp_endpoint: http://localhost:4318\n")
    source = tmp_path / "in.txt"
    source.write_text(SCANNED, encoding="utf-8")
    assert main(["scan", str(source), "--config", config]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Appelle PERSON_1 au PHONE_1\n"
    assert str(Path(config).resolve()) in captured.err
