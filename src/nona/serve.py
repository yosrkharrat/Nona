"""`nona serve` (02 §4, #114): a loaded config (`nona.config.build`, model included) handed to uvicorn.

The model loads before this runs, so the port opens only once detection is ready. Nothing uvicorn or a library
prints may carry request text (FR-19, deep dive G):

- uvicorn's access log is off: it prints paths and query strings, which can hold anything a client sent;
- stdlib logging goes through `SafeFormatter`: an exception is shown by class name only, never its message,
  and only uvicorn's own messages are printed (startup, shutdown, "Exception in ASGI application"). Any other
  library's message is withheld, since one can quote what it was handling (`asyncio`'s "Task exception was
  never retrieved" prints the exception's repr);
- Nona's own lines are the JSON lines of `nona.proxy.telemetry`, through their field allowlist.
"""

from __future__ import annotations

import ipaddress
import logging
import sys
from collections.abc import Callable
from typing import Any

from nona.config import Loaded
from nona.proxy.app import create_app
from nona.proxy.telemetry import Telemetry

_SHOWN = "uvicorn"  # loggers whose messages are printed: uvicorn's own carry no request content
_QUIET = ("httpx", "httpcore")  # one line per upstream call at INFO: nothing the operator needs


def _classes(exc: BaseException) -> str:
    """`RuntimeError`, or a chain `KeyError <- ValueError`: class names only."""
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(names) < 8:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return " <- ".join(names)


class SafeFormatter(logging.Formatter):
    """One line per record: level, logger, message (uvicorn's only), exception class names. No traceback, no
    exception message."""

    def format(self, record: logging.LogRecord) -> str:
        shown = record.name == _SHOWN or record.name.startswith(_SHOWN + ".")
        message = record.getMessage() if shown else "message withheld (it may quote request content)"
        line = f"{record.levelname} {record.name}: {message}"
        if record.exc_info and record.exc_info[1] is not None:
            line += f" [{_classes(record.exc_info[1])}]"
        return line


def safe_logging(level: str) -> None:
    """Every stdlib record to stderr through `SafeFormatter`: the root logger, and uvicorn's (which
    `log_config=None` leaves without handlers) without propagating twice."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(SafeFormatter())
    numeric = logging.getLevelNamesMapping()[level.upper()]
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(numeric)
    uvicorn = logging.getLogger("uvicorn")
    uvicorn.handlers[:] = [handler]
    uvicorn.setLevel(numeric)
    uvicorn.propagate = False
    for name in _QUIET:
        logging.getLogger(name).setLevel(max(numeric, logging.WARNING))


def _loopback_bind(host: str) -> bool:
    """Binding `host` keeps the server on this machine: any loopback address, or `localhost`."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run(loaded: Loaded, *, host: str, port: int, uvicorn_run: Callable[..., Any] | None = None) -> None:
    """Logs the startup (the config file, or `defaults`), warns under `detection.ner: disabled` and on a
    host that isn't loopback (NFR-4), then serves until stopped."""
    if uvicorn_run is None:
        import uvicorn

        uvicorn_run = uvicorn.run
    settings = loaded.settings
    telemetry = Telemetry.from_settings(settings)
    safe_logging(settings.log_level)
    source = str(loaded.source.resolve()) if loaded.source is not None else "defaults"
    telemetry.log.info("startup", config=source, ner=loaded.ner, profiles=len(loaded.profiles))
    if not loaded.ner:
        telemetry.log.warning("ner_disabled", ner=False)
    if not _loopback_bind(host):
        telemetry.log.warning("exposed_host", host_loopback=False)
    try:
        app = create_app(settings, loaded.profiles, ner=loaded.ner, telemetry=telemetry)
        uvicorn_run(app, host=host, port=port, access_log=False, log_config=None, server_header=False)
    finally:
        telemetry.shutdown()
