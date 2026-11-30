"""What the proxy needs from the config (#114 builds it from `nona.yaml`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ProxySettings:
    """What the app needs from the config (#114 builds it from `nona.yaml`)."""

    upstream_base_url: str = "https://api.openai.com/v1"
    upstream_timeout_s: float = 120.0
    on_image: Literal["reject", "passthrough"] = "reject"
    detector_timeout_ms: int = 2000
    max_detections: int = 4  # detections running at once, abandoned ones included
    max_body_bytes: int = 8_000_000
    inspection_api: bool = True  # `POST /v1/nona/anonymize`, loopback clients only (02 §2)
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    # `observability:` (ADR-0005). `/metrics` is local; spans leave only for an OTLP/HTTP endpoint (NFR-3).
    metrics: bool = True
    otlp_endpoint: str | None = None  # e.g. http://localhost:4318; needs the `otlp` extra
    sample_ratio: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.sample_ratio <= 1.0:
            raise ValueError("sample_ratio must be in [0, 1]")
