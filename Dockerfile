# Nona's release image (S8 spec §5.1, ADR-0007, NFR-8): CPU-only, runs as a non-root user, with the pinned NER
# model baked in, so it never downloads anything at run time (NFR-3).
#
#   docker build -t nona .
#   docker run --rm -p 127.0.0.1:8787:8787 nona
#
# Base images are pinned by digest; Dependabot doesn't bump them, so move them on purpose.
# python:3.12-slim (3.12.16-slim-trixie) and uv 0.13.4, both multi-arch indexes.

# ---------------------------------------------------------------- build
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b /uv /bin/uv

# The image's Python, no uv cache (the release workflow uses no caches, ADR-0007), bytecode compiled at build.
ENV UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_CACHE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /src
# Dependencies first (exactly what uv.lock pins; CPU torch on Linux from the pytorch-cpu index), then Nona itself
# as a regular install, not editable, so /src isn't needed at run time.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra ner --extra otlp --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra ner --extra otlp --no-editable

# The model, checked file by file against the pinned SHA-256 hashes: a mismatch fails the build (ADR-0008).
RUN /opt/venv/bin/nona models pull --dir /opt/nona/models

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="nona" \
      org.opencontainers.image.description="Local proxy that pseudonymizes personal data before it reaches an LLM, and restores it in the answer." \
      org.opencontainers.image.source="https://github.com/yosrkharrat/Nona" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

RUN groupadd --gid 10001 nona \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin nona

# Owned by root and read-only for the app user: Nona never writes to its code, its model or its config.
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/nona/models /opt/nona/models
COPY deploy/docker/nona.yaml /etc/nona/nona.yaml
COPY LICENSE THIRD_PARTY.md deploy/docker/MODEL_NOTICE.md /usr/share/doc/nona/

# No network to the Hugging Face Hub at run time: the model is already here (NFR-3). HOME points somewhere
# writable for libraries that want a cache folder; nothing in it is kept.
ENV PATH=/opt/venv/bin:$PATH \
    NONA_MODELS_DIR=/opt/nona/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER 10001:10001
EXPOSE 8787
# Loading the model takes a while; /healthz answers once it's loaded. The check assumes port 8787: if a mounted
# config or `--port` changes it, override the health check too (`docker run --health-cmd …`, or in Compose).
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/healthz', timeout=4)"]
ENTRYPOINT ["nona"]
CMD ["serve", "--config", "/etc/nona/nona.yaml"]
