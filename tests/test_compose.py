"""The Compose demo (S8 spec §5.6-5.7), read as data: local ports only, pinned images, the mock profile, and a
dashboard that queries metrics Nona really exports."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from nona.config import load_config
from nona.proxy.telemetry import Telemetry

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "deploy" / "compose" / "observability"


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    return yaml.safe_load((DEMO / "compose.yaml").read_text(encoding="utf-8"))


def _version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_services(compose: dict[str, Any]) -> None:
    assert set(compose["services"]) == {"nona", "mock", "traffic", "lgtm"}


def test_published_ports_are_local_only(compose: dict[str, Any]) -> None:
    published = [p for s in compose["services"].values() for p in s.get("ports", [])]
    assert published
    for port in published:
        assert str(port).startswith("127.0.0.1:"), port


def test_images_are_pinned(compose: dict[str, Any]) -> None:
    for name, service in compose["services"].items():
        image = service["image"]
        if image.startswith("ghcr.io/yosrkharrat/nona"):
            assert image == f"ghcr.io/yosrkharrat/nona:{_version()}", name  # bumped with the release PR
            assert service["build"]["context"] == "../../.."  # until the release exists, built here
        else:
            assert re.search(r"@sha256:[0-9a-f]{64}$", image), name


def test_mock_and_traffic_run_only_with_the_mock_profile(compose: dict[str, Any]) -> None:
    services = compose["services"]
    for name in ("mock", "traffic"):
        assert services[name]["profiles"] == ["mock"]
        assert services[name]["entrypoint"][:2] == ["python", "-m"]
    assert services["mock"]["healthcheck"]["test"][0] == "CMD"
    assert "8000/healthz" in " ".join(services["mock"]["healthcheck"]["test"])
    assert services["traffic"]["healthcheck"] == {"disable": True}
    assert services["traffic"]["restart"] == "no"  # it stops on purpose when the upstream isn't the mock
    assert "profiles" not in services["nona"]
    assert "profiles" not in services["lgtm"]


def test_nona_upstream_defaults_to_the_mock_and_traffic_checks_the_same_value(
    compose: dict[str, Any],
) -> None:
    from nona.bench.load.traffic import is_mock

    nona = compose["services"]["nona"]["command"]
    traffic = compose["services"]["traffic"]["command"]
    upstream = "${NONA_UPSTREAM:-http://mock:8000/v1}"
    assert nona[nona.index("--upstream") + 1] == upstream
    assert traffic[traffic.index("--nona-upstream") + 1] == upstream
    assert is_mock("http://mock:8000/v1")
    assert nona[nona.index("--config") + 1] == "/etc/nona/compose.yaml"


def test_nona_config() -> None:
    config = load_config(DEMO / "nona.yaml")
    assert config.server.host == "0.0.0.0"  # noqa: S104 - inside the container
    assert config.observability.otlp_endpoint == "http://lgtm:4318"


def test_env_example_holds_no_secret() -> None:
    lines = (DEMO / ".env.example").read_text(encoding="utf-8").splitlines()
    settings = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    assert "COMPOSE_PROFILES=mock" in settings
    for line in settings:
        assert not re.search(r"KEY|TOKEN|SECRET|PASSWORD", line.split("=", 1)[0], re.IGNORECASE), line


def test_grafana_stays_offline(compose: dict[str, Any]) -> None:
    env = compose["services"]["lgtm"]["environment"]
    assert env["GF_PLUGINS_PREINSTALL_DISABLED"] == "true"
    assert env["GF_ANALYTICS_REPORTING_ENABLED"] == "false"
    assert env["GF_ANALYTICS_CHECK_FOR_UPDATES"] == "false"
    assert env["GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES"] == "false"


def test_prometheus_scrapes_nona() -> None:
    prometheus = yaml.safe_load((DEMO / "prometheus.yaml").read_text(encoding="utf-8"))
    (job,) = [j for j in prometheus["scrape_configs"] if j["job_name"] == "nona"]
    assert job["static_configs"] == [{"targets": ["nona:8787"]}]
    assert job.get("metrics_path", "/metrics") == "/metrics"


def test_dashboard_queries_only_metrics_nona_exports() -> None:
    families = {m.name for m in Telemetry().metrics.registry.collect()}
    suffixes = ("_total", "_bucket", "_count", "_sum", "")
    dashboard = json.loads((DEMO / "grafana" / "nona.json").read_text(encoding="utf-8"))
    exprs = [t["expr"] for p in dashboard["panels"] for t in p.get("targets", []) if "expr" in t]
    assert exprs
    used = {name for expr in exprs for name in re.findall(r"\bnona_[a-z_]+", expr)}
    for name in used:
        assert any(name == family + suffix for family in families for suffix in suffixes), name
    titles = {p["title"] for p in dashboard["panels"]}
    assert {"Requests by outcome", "Overhead p50 / p95", "Masked entities by type"} <= titles


def test_recent_traces_panel_settings_are_pinned() -> None:
    # Pins the settings checked on a live run (Tempo 3.1.1 in otel-lgtm 0.41.1): without the hint, Tempo's
    # search returns any matches in the range, not the newest; the table sorts them; the raw span-set column
    # is hidden (the trace ID opens the spans). It doesn't run Grafana: after a version bump, look again.
    dashboard = json.loads((DEMO / "grafana" / "nona.json").read_text(encoding="utf-8"))
    (panel,) = [p for p in dashboard["panels"] if p["title"] == "Recent traces"]
    (target,) = panel["targets"]
    assert target["query"] == (
        '{resource.service.name="nona" && name="nona.request" && span.nona.route="/v1/chat/completions"}'
        " with (most_recent=true)"
    )
    assert target["limit"] == 20  # the description says 20
    assert not {"timeFrom", "timeShift"} & (panel.keys() | target.keys())  # follows the time picker
    assert panel["options"]["sortBy"] == [{"displayName": "Start time", "desc": True}]
    assert panel["transformations"] == [{"id": "organize", "options": {"excludeByName": {"nested": True}}}]
