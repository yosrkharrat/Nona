"""Architecture rules, enforced by tests rather than by convention.

`nona.core` must stay pure: no network, no subprocesses (docs/design/03-architecture.md, section 2).
This keeps it fast to test, reusable as a library, and unable to send data anywhere by itself.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "nona" / "core"

FORBIDDEN = {
    "aiohttp", "asyncio.subprocess", "ftplib", "http", "httpx", "requests", "smtplib",
    "socket", "ssl", "subprocess", "urllib", "urllib3", "websockets",
    "nona.proxy",  # core must not depend on the layer above it
    "fastapi", "pydantic", "starlette", "uvicorn",  # web stack: the walker works on plain JSON
    # Model runtimes and downloads live in `nona.models`; core takes a model object (NerModel), so it stays
    # light, importable without the `ner` extra, and testable with a fake.
    "gliner", "huggingface_hub", "torch", "transformers",
}  # fmt: skip


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _is_forbidden(module: str) -> bool:
    return any(module == f or module.startswith(f + ".") for f in FORBIDDEN)


CORE_FILES = sorted(CORE.rglob("*.py"))


def test_core_package_exists() -> None:
    assert CORE_FILES, f"no modules found under {CORE}"


@pytest.mark.parametrize("path", CORE_FILES, ids=lambda p: str(p.relative_to(CORE)))
def test_core_does_no_network_or_process_io(path: Path) -> None:
    bad = sorted(m for m in _imports(path) if _is_forbidden(m))
    assert not bad, f"{path.name} imports {bad}; nona.core must stay free of network and process I/O"


def test_proxy_import_does_not_load_model_runtimes() -> None:
    """The proxy must start without the `ner` extra; it gets a ready `Nona` (ADR-0008)."""
    import subprocess
    import sys

    code = (
        "import sys, nona.proxy.app; "
        "print(sorted(m for m in ('torch', 'gliner', 'transformers', 'huggingface_hub') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "[]"


def test_bench_restoration_import_stays_light() -> None:
    """The restoration matcher is plain text work: it must not pull in the web stack or the config."""
    import subprocess
    import sys

    banned = ("fastapi", "httpx", "anyio", "nona.proxy.app", "nona.config")
    code = f"import sys, nona.bench.restoration; print(sorted(m for m in {banned!r} if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "[]"
