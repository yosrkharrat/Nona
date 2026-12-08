"""The load results file and table (#164, spec §4.5)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from nona.bench.load.chats import Chats
from nona.bench.load.k6 import PIN_FILE, SCRIPT, Measured
from nona.bench.load.results import format_table, provenance, write
from nona.bench.load.run import RunResult


def _rows() -> list[RunResult]:
    def m(ok: int, p50: float | None, p95: float | None) -> Measured:
        errors = {"503": 0, "504": 640 - ok, "other": 0, "transport": 0}
        return Measured(640, ok, errors, 20.0, ok / 20, p50, p95, None, None)

    return [
        RunResult("direct", 32, m(640, 1.234, 4.56), None, None),
        RunResult("nona-ner", 32, m(0, None, None), None, None),
    ]


def test_results_file_shape(tmp_path: Path) -> None:
    path = write(_rows(), {"smoke": False, "seed": 1}, tmp_path, date(2026, 12, 8))
    assert path == tmp_path / "load-2026-12-08.json"
    data = json.loads(path.read_text())
    assert data["meta"]["seed"] == 1
    first, second = data["runs"]
    assert first["target"] == "direct"
    assert first["clients"] == 32
    assert first["p50_ms"] == 1.2
    assert first["errors"] == {"503": 0, "504": 0, "other": 0, "transport": 0}
    assert second["p50_ms"] is None
    assert second["overhead_p50_ms"] is None
    assert second["errors"]["504"] == 640
    smoke = write(_rows(), {"smoke": True}, tmp_path, date(2026, 12, 8))
    assert smoke.name == "load-smoke-2026-12-08.json"


def test_format_table_shows_dash_for_none() -> None:
    table = format_table(_rows())
    assert "nona-ner" in table
    assert "—" in table
    assert "640" in table  # the 504s


def test_provenance_records_machine_and_chats() -> None:
    chats = Chats(chats=(("ab", "abcd"),), used=("t1",), left_out=("t2",), dropped=(), redrawn=3)
    meta = provenance("k6 v2.4.0", True, chats, 7, ["direct", "nona-ner"])
    assert meta["k6"] == "k6 v2.4.0"
    assert meta["k6_source"] == "pinned"
    assert meta["seed"] == 7
    assert meta["median_chars_per_message"] == 3
    assert meta["templates_used"] == ["t1"]
    assert meta["templates_left_out"] == ["t2"]
    assert meta["redrawn"] == 3
    assert "ner_model" in meta
    assert meta["cores"] >= 1
    assert isinstance(meta["cpu"], str)
    assert "same machine" in meta["note"]
    assert "ner_model" not in provenance("k6", False, chats, 7, ["direct", "nona"])
    assert provenance("k6", False, chats, 7, ["direct"])["k6_source"] == "--k6"


def test_provenance_records_the_script_and_pin_digests() -> None:
    """`commit` only goes `+dirty` for `src/` and `bench/`: the k6 script and its pin go in by digest."""
    chats = Chats(chats=(("ab",),), used=(), left_out=(), dropped=(), redrawn=0)
    meta = provenance("k6", True, chats, 1, ["direct"])
    assert meta["k6_script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert meta["k6_pin_sha256"] == hashlib.sha256(PIN_FILE.read_bytes()).hexdigest()
