"""The release image's Dockerfile (S8 spec §5.1), checked as text: the build itself runs in CI (image.yml)."""

from __future__ import annotations

import re
from pathlib import Path

from nona.config import load_config

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"


def _lines() -> list[str]:
    """Instruction lines with continuations joined and comments dropped."""
    joined = re.sub(r"\\\n", " ", DOCKERFILE.read_text(encoding="utf-8"))
    return [
        line.strip() for line in joined.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]


def _stages() -> list[list[str]]:
    stages: list[list[str]] = []
    for line in _lines():
        if line.upper().startswith("FROM "):
            stages.append([])
        if stages:
            stages[-1].append(line)
    return stages


def test_every_base_image_is_pinned_by_digest() -> None:
    froms = [line for line in _lines() if line.upper().startswith("FROM ")]
    assert froms
    for line in froms:
        image = line.split()[1]
        assert re.search(r"@sha256:[0-9a-f]{64}$", image), line


def test_final_stage_runs_as_uid_10001() -> None:
    final = _stages()[-1]
    users = [line for line in final if line.upper().startswith("USER ")]
    assert users, "no USER in the final stage"
    assert users[-1].split()[1] == "10001:10001"


def test_healthcheck_uses_python() -> None:
    checks = [line for line in _stages()[-1] if line.upper().startswith("HEALTHCHECK ")]
    assert len(checks) == 1
    assert "python" in checks[0]
    assert "/healthz" in checks[0]


def test_hub_is_offline_at_run_time() -> None:
    final = " ".join(_stages()[-1])
    assert "HF_HUB_OFFLINE=1" in final
    assert "TRANSFORMERS_OFFLINE=1" in final
    assert "NONA_MODELS_DIR=/opt/nona/models" in final


def test_entrypoint_and_default_command() -> None:
    final = _stages()[-1]
    assert 'ENTRYPOINT ["nona"]' in final
    assert 'CMD ["serve", "--config", "/etc/nona/nona.yaml"]' in final


def test_model_is_pulled_at_build_time_only() -> None:
    *build, final = _stages()
    assert any("nona models pull" in line for stage in build for line in stage)
    assert not any("models pull" in line for line in final)


def test_final_stage_has_no_downloaders_or_installers() -> None:
    final = " ".join(_stages()[-1])
    for tool in ("curl", "wget", "pip install", "uv sync", "apt-get install"):
        assert tool not in final, tool


def test_notices_ship_in_the_image() -> None:
    final = " ".join(_stages()[-1])
    for notice in ("LICENSE", "THIRD_PARTY.md", "MODEL_NOTICE.md"):
        assert notice in final, notice
    assert "/usr/share/doc/nona/" in final


def test_dockerignore_keeps_heavy_and_private_paths_out() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for path in (".git", ".venv*", "bench/data", "results", "tests", "docs", ".env*", ".claude"):
        assert path in ignored, path


def test_image_config_only_changes_the_host() -> None:
    path = ROOT / "deploy" / "docker" / "nona.yaml"
    config = load_config(path)
    assert config.server.host == "0.0.0.0"  # noqa: S104 - inside a container (NFR-4 warning by design)
    default = load_config(None)
    assert config.model_copy(update={"server": default.server}) == default
