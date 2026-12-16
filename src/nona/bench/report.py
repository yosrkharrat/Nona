"""`python -m nona.bench.report`: the comparison table, from the result files of one clean run (#167;
design in docs/superpowers/specs/2026-12-08-s7-report-design.md).

Reads `nona bench`'s `<split>-<system>.json` for every row, the extraction score `extraction-<split>.json`
and the load test's `load-<date>.json`, all from one folder (`results/published/` for the published run).
Before it renders anything it checks they are one run: one commit, clean, one dataset, every answer accounted
for. It never refuses a number for being bad: a bad number is a result.

It writes the headline table into `README.md`, between the `nona:results` markers, and the whole page to
`results/README.md`; `--check` only compares (a test runs it against the committed evidence).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from nona.bench.load.run import CLIENTS, TARGETS
from nona.cli import FROZEN_EXTRACTION_HASH, FROZEN_HASH, FROZEN_SPLIT, _hash_files  # pyright: ignore[reportPrivateUsage]

ROWS = ("identity", "nona-ner", "nona", "presidio", "presidio-fr", "llmguard")
# As the extraction scorer names them: the identity system is `raw`, the baseline every loss is from.
EXTRACTION_SYSTEMS = ("raw", "nona-ner", "presidio-fr", "llmguard")
DIRTY = "+dirty"


class ReportError(Exception):
    """The files aren't one clean run, or can't be read. The message names the file."""


@dataclass(frozen=True)
class Run:
    split: str
    bench: Mapping[str, Mapping[str, Any]]
    extraction: Mapping[str, Any]
    load: Mapping[str, Any]
    commit: str
    load_name: str


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ReportError(f"{path.name}: missing from {path.parent}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(f"{path.name}: not readable JSON ({exc.__class__.__name__})") from None
    if not isinstance(data, dict):
        raise ReportError(f"{path.name}: not a JSON object")
    return data  # pyright: ignore[reportUnknownVariableType]


def _load_file(folder: Path) -> Path:
    found = sorted(p for p in folder.glob("load-*.json") if not p.name.startswith("load-smoke-"))
    if len(found) != 1:
        names = ", ".join(p.name for p in found) or "none"
        raise ReportError(f"expected one load-<date>.json in {folder}, found {names}")
    return found[0]


def obj(value: Any) -> dict[str, Any]:
    """`value` if it is a JSON object, else an empty one: a missing part reads as absent, never crashes."""
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _restoration_complete(name: str, restoration: Any, partial: bool) -> None:
    if not isinstance(restoration, dict):
        raise ReportError(f"{name}: no restoration result (were the answers recorded?)")
    coverage = obj(obj(restoration).get("coverage"))
    used, recorded, conversations = (coverage.get(k) for k in ("used", "recorded", "conversations"))
    if not all(isinstance(n, int) for n in (used, recorded, conversations)):
        raise ReportError(f"{name}: restoration coverage incomplete (used, recorded, conversations)")
    if partial:
        if not isinstance(used, int) or used < 1:
            raise ReportError(f"{name}: no recorded answer matches this system's requests")
        return
    stale = coverage.get("stale") or []
    if stale or not (used == recorded == conversations):
        raise ReportError(
            f"{name}: answers don't cover the split (used {used}, recorded {recorded}, conversations "
            f"{conversations}, stale {len(stale)})"
        )


def _frozen(dataset: str, extraction: Mapping[str, Any], bench_name: str, extraction_name: str) -> None:
    """A `test` run is on the frozen files: their digests are the ones in the hash files beside them."""
    frozen = {name: digest for digest, name in _hash_files(FROZEN_HASH)}
    if frozen.get(f"{FROZEN_SPLIT}.jsonl") != dataset:
        raise ReportError(
            f"{bench_name}: its dataset is not the frozen {FROZEN_SPLIT} split ({FROZEN_HASH.name})"
        )
    listed = {name: digest for digest, name in _hash_files(FROZEN_EXTRACTION_HASH)}
    if not listed or any(extraction.get(name) != digest for name, digest in listed.items()):
        raise ReportError(f"{extraction_name}: its data is not the frozen extraction {FROZEN_SPLIT} pair")


def _load_complete(load: Mapping[str, Any], name: str) -> None:
    """The full load run, with the pinned k6: every target at every client count."""
    meta = obj(load.get("meta"))
    if meta.get("k6_source") != "pinned":
        raise ReportError(f"{name}: k6 was {meta.get('k6_source')!r}, not the pinned binary")
    ran = {(obj(r).get("target"), obj(r).get("clients")) for r in load.get("runs") or []}
    missing = [f"{t} x {c}" for t in TARGETS for c in CLIENTS if (t, c) not in ran]
    if missing:
        raise ReportError(f"{name}: not the full load run, missing {', '.join(missing)}")


def load_run(folder: Path, split: str = "test") -> Run:
    """Every result file of one run, checked: `ReportError` names the first file that doesn't fit."""
    bench = {system: _read(folder / f"{split}-{system}.json") for system in ROWS}
    extraction_path = folder / f"extraction-{split}.json"
    extraction = _read(extraction_path)
    load_path = _load_file(folder)
    load = _read(load_path)

    commits: list[tuple[str, Any]] = [(f"{split}-{s}.json", bench[s].get("commit")) for s in ROWS]
    commits.append((extraction_path.name, extraction.get("commit")))
    commits.append((load_path.name, obj(load.get("meta")).get("commit")))
    for name, commit in commits:
        if not isinstance(commit, str) or not commit:
            raise ReportError(f"{name}: no commit recorded (run from a checkout of the repository)")
        if commit.endswith(DIRTY):
            raise ReportError(f"{name}: ran from a dirty checkout ({commit}): src/ or bench/ had changes")
    first = commits[0][1]
    for name, commit in commits[1:]:
        if commit != first:
            raise ReportError(f"{name}: commit {commit}, but {commits[0][0]} has {first}: not one run")

    for system in ROWS:
        name = f"{split}-{system}.json"
        if bench[system].get("split") != split:
            raise ReportError(f"{name}: split {bench[system].get('split')!r}, expected {split!r}")
    if extraction.get("split") != split:
        raise ReportError(f"{extraction_path.name}: split {extraction.get('split')!r}, expected {split!r}")

    for system in ROWS:
        if bench[system].get("system") != system:
            raise ReportError(f"{split}-{system}.json: holds the results of {bench[system].get('system')!r}")

    datasets = {s: obj(bench[s].get("dataset")).get("sha256") for s in ROWS}
    for system in ROWS:
        if not isinstance(datasets[system], str) or not datasets[system]:
            raise ReportError(f"{split}-{system}.json: no dataset sha256")
        if datasets[system] != datasets[ROWS[0]]:
            raise ReportError(f"{split}-{system}.json: another dataset than {split}-{ROWS[0]}.json")
    if split == FROZEN_SPLIT:
        _frozen(
            str(datasets[ROWS[0]]),
            obj(extraction.get("sha256")),
            f"{split}-{ROWS[0]}.json",
            extraction_path.name,
        )

    _load_complete(load, load_path.name)

    _restoration_complete(f"{split}-nona-ner.json", bench["nona-ner"].get("restoration"), partial=False)
    _restoration_complete(f"{split}-nona.json", bench["nona"].get("restoration"), partial=True)

    scored = {obj(s).get("system") for s in extraction.get("systems") or []}
    missing = [s for s in EXTRACTION_SYSTEMS if s not in scored]
    if missing:
        raise ReportError(f"{extraction_path.name}: no result for {', '.join(missing)}")

    return Run(split, bench, extraction, load, str(first), load_path.name)


# --------------------------------------------------------------------------- rendering

LABELS = {
    "identity": "No protection (raw)",
    "nona-ner": "**Nona** (with NER, as shipped)",
    "nona": "Nona without NER",
    "presidio": "Presidio (English, as shipped)",
    "presidio-fr": "Presidio (French, tuned)",
    "llmguard": "LLM Guard (defaults)",
}
_EXTRACTION_NAME = {
    "identity": "raw",
    "nona-ner": "nona-ner",
    "presidio-fr": "presidio-fr",
    "llmguard": "llmguard",
}
_PROXIES = ("nona-ner", "nona")
_HEADER = (
    "System",
    "Leak rate [95% CI][^interval]",
    "Held-out names [95% CI][^interval]",
    "Over-masking",
    "Utility loss [95% CI]",
    "Restoration failures",
    "Overhead p50 / p95",
)
NOTES = {
    "interval": "A 95% Wilson score interval, computed from the counts. It is over mentions, and the "
    "mentions of one conversation aren't independent, so the real uncertainty is somewhat larger. The raw "
    "row has none: it sends every mention by construction.",
    "restore": "Only a proxy puts the values back in the answer, so only Nona has a restoration rate. "
    "Presidio's default anonymizer can't be reversed; LLM Guard's `Deanonymize` is scored in the utility "
    "column.",
    "overhead": "Overhead is measured on the proxy with k6, 1 client, against a mock upstream (the full "
    "load table is on the results page). The baselines are libraries called in-process, not proxies.",
    "utility": "Utility (extracting who, when and phone, scored exactly) was recorded for raw, Nona with "
    "NER, Presidio French and LLM Guard only.",
}


def escape(text: str) -> str:
    return text.replace("|", "\\|")


def rate_cell(rate: Mapping[str, Any] | None) -> str:
    if not rate:
        return "n/a"
    value = rate.get("rate")
    shown = "n/a" if value is None else f"{100 * value:.1f}%"
    return f"{shown} ({rate.get('hits')}/{rate.get('total')})"


_Z95 = 1.959964  # the normal quantile of a two-sided 95% interval


def wilson(hits: int, total: int) -> tuple[float, float]:
    """The 95% Wilson score interval of the rate `hits / total`, as two fractions. Unlike the usual
    `p ± 1.96 se`, it stays inside [0, 1] and doesn't collapse to a point at 0 or `total` hits: no leak
    seen in 50 mentions still leaves up to 7%."""
    if total <= 0 or not 0 <= hits <= total:
        raise ValueError("hits and total must make a rate: 0 <= hits <= total, with total > 0")
    p = hits / total
    z2 = _Z95**2
    centre = p + z2 / (2 * total)
    spread = _Z95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2))
    scale = 1 + z2 / total
    # exact at the ends, where the two terms cancel only up to rounding
    low = 0.0 if hits == 0 else (centre - spread) / scale
    high = 1.0 if hits == total else (centre + spread) / scale
    return low, high


def interval_cell(rate: Mapping[str, Any] | None) -> str:
    """`rate_cell` with the rate's 95% interval after it, in points: `8.4% (41/487) [6.3, 11.2]`. Counts
    that make no rate, or not the rate the file gives, are shown as they are, without one."""
    cell = rate_cell(rate)
    if not rate:
        return cell
    hits, total, value = rate.get("hits"), rate.get("total"), rate.get("rate")
    if type(hits) is not int or type(total) is not int or total <= 0 or not 0 <= hits <= total:
        return cell
    try:
        if not isinstance(value, float | int) or abs(value - hits / total) > 1e-6:
            return cell  # the interval would be of another rate than the one shown
        low, high = wilson(hits, total)
    except OverflowError:  # counts too large for a float
        return cell
    return f"{cell} [{100 * low:.1f}, {100 * high:.1f}]"


def loss_cell(loss: Mapping[str, Any] | None) -> str:
    if not loss:
        return "n/a"
    return f"{100 * loss['loss']:.1f} [{100 * loss['low']:.1f}, {100 * loss['high']:.1f}]"


def ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _extraction(run: Run) -> dict[str, dict[str, Any]]:
    return {str(obj(s).get("system")): obj(s) for s in run.extraction.get("systems") or []}


def _load_runs(run: Run) -> list[dict[str, Any]]:
    return [obj(r) for r in run.load.get("runs") or []]


def _overhead(run: Run, target: str) -> str:
    for r in _load_runs(run):
        if r.get("target") == target and r.get("clients") == 1:
            if r.get("overhead_p50_ms") is None or r.get("overhead_p95_ms") is None:
                return "n/a (no successful request)"
            return f"{ms(r['overhead_p50_ms'])} / {ms(r['overhead_p95_ms'])} ms"
    return "n/a (not run)"


def _headline_rows(run: Run) -> tuple[list[tuple[str, ...]], dict[str, str]]:
    notes = {
        "interval": NOTES["interval"],
        "restore": NOTES["restore"],
        "overhead": NOTES["overhead"],
        "utility": NOTES["utility"],
    }
    nona = obj(obj(run.bench["nona"].get("restoration")).get("coverage"))
    notes["subset"] = (
        f"Over the {nona.get('used')} of {nona.get('recorded')} recorded answers whose request Nona without "
        "NER sends unchanged: the answers were recorded once, against Nona with NER."
    )
    extraction = _extraction(run)
    rows: list[tuple[str, ...]] = []
    for system in ROWS:
        b = run.bench[system]
        if system == "identity":
            utility = "baseline"
        elif system in _EXTRACTION_NAME:
            utility = loss_cell(obj(extraction.get(_EXTRACTION_NAME[system], {}).get("loss")).get("all"))
        else:
            utility = "not measured[^utility]"
        if system in _PROXIES:
            restoration = rate_cell(obj(b.get("restoration")).get("failure_rate"))
            if system == "nona":
                restoration += "[^subset]"
            overhead = _overhead(run, system)
        else:
            restoration = "n/a[^restore]"
            overhead = "n/a[^overhead]"
        rows.append(
            (
                LABELS[system],
                # raw sends every mention as written: 100% by construction, not a sample
                *(
                    (rate_cell if system == "identity" else interval_cell)(b.get(key))
                    for key in ("leak_rate", "held_out_person_leak_rate")
                ),
                rate_cell(obj(b.get("over_masking")).get("tokens")),
                utility,
                restoration,
                overhead,
            )
        )
    return rows, notes


# The versions that say what ran, per system: each runs in its own environment (LLM Guard's pins its own
# Presidio), so they are named apart. The page lists every version under its system.
_KEY_VERSIONS = (
    ("Nona", "nona-ner", ("ner_model", "ner_encoder")),
    ("Presidio", "presidio", ("presidio-analyzer",)),
    ("LLM Guard", "llmguard", ("llm-guard", "model")),
)


def _version(key: str, value: object) -> str:
    return str(value) if key.startswith("ner_") else f"{key} {value}"


def _versions(run: Run) -> str:
    parts: list[str] = []
    for label, system, keys in _KEY_VERSIONS:
        versions = obj(run.bench[system].get("versions"))
        shown = [_version(k, versions[k]) for k in keys if k in versions]
        if shown:
            parts.append(f"{label}: {', '.join(shown)}")
    return escape("; ".join(parts))


def _all_versions(run: Run) -> list[str]:
    lines: list[str] = []
    for system in ROWS:
        versions = obj(run.bench[system].get("versions"))
        if versions:
            shown = ", ".join(_version(k, v) for k, v in sorted(versions.items()))
            lines.append(f"- {escape(LABELS[system])}: {escape(shown)}")
    return lines


def _footer(run: Run) -> str:
    dataset = obj(run.bench[ROWS[0]].get("dataset"))
    meta = obj(run.load.get("meta"))
    return (
        f"<sub>Commit `{run.commit[:12]}`, `{run.split}` dataset sha256 `{str(dataset.get('sha256'))[:12]}`. "
        f"Versions: {_versions(run)}. Load measured on {escape(str(meta.get('cpu')))}, "
        f"{meta.get('ram_gb')} GB, with {escape(str(meta.get('k6')))} on the same machine.</sub>"
    )


def render_headline(run: Run) -> str:
    """The README block: what was measured, the headline table, its notes and its footer."""
    rows, notes = _headline_rows(run)
    dataset = obj(run.bench[ROWS[0]].get("dataset"))
    what = (
        f"Measured once on the frozen `{run.split}` split"
        if run.split == "test"
        else (f"A rehearsal on the `{run.split}` split, not the published numbers")
    )
    intro = (
        f"{what}: {dataset.get('conversations')} synthetic "
        f"conversations, {dataset.get('mentions')} labelled mentions. Leak rate counts direct identifiers "
        "only (names, e-mails, phones, IBAN, RIB, cards, national IDs, IPs) found in what reaches the model; "
        "lower is better in every column."
    )
    lines = [
        intro,
        "",
        _table(_HEADER, [tuple(escape(c) if i == 0 else c for i, c in enumerate(r)) for r in rows]),
    ]
    lines += ["", "Full results, by language and entity type: [results/README.md](results/README.md).", ""]
    lines += [f"[^{key}]: {text}" for key, text in notes.items()]
    lines += ["", _footer(run)]
    return "\n".join(lines) + "\n"


def _by_language(run: Run) -> str:
    out: list[str] = []
    for system in ROWS:
        table = obj(run.bench[system].get("leak_rate_by_language_and_type"))
        types = sorted({t for row in table.values() for t in obj(row)})
        rows = [
            (
                escape(lang),
                *(rate_cell(obj(obj(row).get(t)) or None) if t in obj(row) else "—" for t in types),
            )
            for lang, row in sorted(table.items())
        ]
        out += [f"### {escape(LABELS[system])}", "", _table(("Language", *types), rows), ""]
    return "\n".join(out)


def render_page(run: Run) -> str:
    """`results/README.md`: everything the run measured, failures next to wins (NFR-11)."""
    rows, notes = _headline_rows(run)
    sections: list[str] = [
        "# Results",
        "",
        f"Generated by `python -m nona.bench.report` from the files in this folder: one run on the frozen "
        f"`{run.split}` split, commit `{run.commit}`. Do not edit by hand.",
        "",
        "## Headline",
        "",
        _table(_HEADER, rows),
        "",
        *[f"[^{key}]: {text}" for key, text in notes.items()],
        "",
        "## Leak rate by language and entity type",
        "",
        _by_language(run),
        "## Other leak rates",
        "",
        _table(
            (
                "System",
                "Partial",
                "Obfuscated",
                "Deleted",
                "Held-out names",
                "Re-sent assistant turns",
                "Locations and organizations",
            ),
            [
                (
                    escape(LABELS[s]),
                    *(
                        rate_cell(run.bench[s].get(k))
                        for k in (
                            "partial_leak_rate",
                            "obfuscated_rate",
                            "deleted_rate",
                            "held_out_person_leak_rate",
                            "assistant_turn_leak_rate",
                            "location_organization_leak_rate",
                        )
                    ),
                )
                for s in ROWS
            ],
        ),
        "",
        "## Over-masking",
        "",
        _table(
            ("System", "Tokens replaced", "Distractors masked"),
            [
                (
                    escape(LABELS[s]),
                    rate_cell(obj(run.bench[s].get("over_masking")).get("tokens")),
                    rate_cell(obj(run.bench[s].get("over_masking")).get("distractors")),
                )
                for s in ROWS
            ],
        ),
        "",
        "## Linking",
        "",
    ]
    for scope in ("all", "PERSON"):
        keys = ("mentions_with_placeholder", "partly_leaking", "wrong_merge", "wrong_split", "ambiguity")
        sections += [
            f"### {'All types' if scope == 'all' else 'PERSON'}",
            "",
            _table(
                ("System", "With a placeholder", "Partly leaking", "Wrong merge", "Wrong split", "Ambiguity"),
                [
                    (
                        escape(LABELS[s]),
                        *(rate_cell(obj(obj(run.bench[s].get("linking")).get(scope)).get(k)) for k in keys),
                    )
                    for s in ROWS
                ],
            ),
            "",
        ]
    restoration_rows: list[tuple[str, ...]] = []
    for s in _PROXIES:
        r = obj(run.bench[s].get("restoration"))
        coverage = obj(r.get("coverage"))
        misses = obj(r.get("misses"))
        mismatches = [str(m) for m in r.get("stream_mismatches") or []]
        restoration_rows.append(
            (
                escape(LABELS[s]),
                rate_cell(obj(r.get("failure_rate"))),
                str(misses.get("restorable_spelling")),
                str(misses.get("other_spelling")),
                str(r.get("unknown_placeholders")),
                escape(", ".join(mismatches)) or "0",
                f"{coverage.get('used')} / {coverage.get('recorded')} / {coverage.get('conversations')}",
                escape("; ".join(str(a) for a in r.get("answers_by") or [])),
            )
        )
    sections += [
        "## Restoration",
        "",
        _table(
            (
                "System",
                "Failure rate",
                "Restorable spelling",
                "Other spelling",
                "Unknown placeholders",
                "Stream mismatches",
                "Answers used / recorded / conversations",
                "Answers by",
            ),
            restoration_rows,
        ),
        "",
    ]
    extraction = _extraction(run)
    utility_rows: list[tuple[str, ...]] = []
    for s in ROWS:
        name = _EXTRACTION_NAME.get(s)
        if name is None:
            continue
        e = extraction.get(name, {})
        fields = obj(e.get("fields"))
        loss = obj(e.get("loss"))
        utility_rows.append(
            (
                escape(LABELS[s]),
                *(rate_cell(obj(fields.get(f))) for f in ("who", "when", "phone", "all")),
                "baseline" if s == "identity" else loss_cell(obj(loss.get("all")) or None),
                str(e.get("unparseable")),
            )
        )
    sections += [
        "## Utility",
        "",
        f"Task 1, extraction: {run.extraction.get('conversations')} conversations; accuracy per field, and "
        "the loss against raw in points with a 95% paired bootstrap interval.",
        "",
        _table(
            ("System", "Who", "When", "Phone", "All three", "Loss (all) [95% CI]", "Unparseable"),
            utility_rows,
        ),
        "",
    ]
    meta = obj(run.load.get("meta"))
    load_rows = [
        (
            escape(str(r.get("target"))),
            str(r.get("clients")),
            f"{r.get('ok')} / {r.get('requests')}",
            f"{r.get('rps')}",
            ms(r.get("p50_ms")),
            ms(r.get("p95_ms")),
            ms(r.get("overhead_p50_ms")),
            ms(r.get("overhead_p95_ms")),
            ", ".join(f"{code}: {n}" for code, n in obj(r.get("errors")).items() if n) or "0",
        )
        for r in _load_runs(run)
    ]
    sections += [
        "## Load",
        "",
        f"k6 against a mock upstream ([load/README.md](../load/README.md)): {meta.get('chats')} chats of "
        f"{meta.get('user_messages_per_chat')} user messages (median {meta.get('median_chars_per_message')} "
        "characters), every message new to the proxy, replies kept in the history. Latency in ms over "
        "successful requests; overhead = the target's percentile minus `direct`'s at the same client count.",
        "",
        _table(
            (
                "Target",
                "Clients",
                "OK / sent",
                "Requests/s",
                "p50",
                "p95",
                "Overhead p50",
                "Overhead p95",
                "Errors",
            ),
            load_rows,
        ),
        "",
    ]
    provenance = [
        f"- Commit `{run.commit}`; Nona {run.bench[ROWS[0]].get('nona_version')}, "
        f"Python {run.bench[ROWS[0]].get('python')}.",
        f"- `{run.split}` dataset sha256 `{obj(run.bench[ROWS[0]].get('dataset')).get('sha256')}`.",
        "- Versions, per system:",
        *[f"  {line}" for line in _all_versions(run)],
        "- Extraction data sha256: "
        + ", ".join(
            f"`{escape(k)}` `{str(v)[:12]}`" for k, v in sorted(obj(run.extraction.get("sha256")).items())
        )
        + ".",
        "- Extraction answers by: "
        + escape("; ".join(sorted({str(a) for e in extraction.values() for a in e.get("authors") or []})))
        + ".",
        f"- Load: `{escape(run.load_name)}`, {escape(str(meta.get('k6')))}, script sha256 "
        f"`{str(meta.get('k6_script_sha256'))[:12]}`, on {escape(str(meta.get('cpu')))}, {meta.get('cores')} "
        f"cores, {meta.get('ram_gb')} GB, {escape(str(meta.get('os')))}.",
    ]
    sections += ["## Provenance", "", *provenance, ""]
    return "\n".join(sections)


# --------------------------------------------------------------------------- the CLI

START = "<!-- nona:results:start -->"
END = "<!-- nona:results:end -->"


def write_block(readme: str, block: str) -> str:
    """`readme` with what lies between the markers replaced by `block`; everything else untouched."""
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ReportError(f"README needs each results marker exactly once: {START} and {END}")
    head, rest = readme.split(START, 1)
    if END in head or not rest.startswith("\n"):
        raise ReportError(f"README results markers out of order: {START} must come first, on its own line")
    tail = rest.split(END, 1)[1]
    return f"{head}{START}\n{block}{END}{tail}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nona.bench.report", description="The comparison table.")
    parser.add_argument(
        "--results", type=Path, default=Path("results/published"), help="the run's result files"
    )
    parser.add_argument("--split", default="test", help="test for the published run; dev for a rehearsal")
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--page", type=Path, default=Path("results/README.md"))
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 if a file differs")
    args = parser.parse_args(argv)
    try:
        run = load_run(args.results, args.split)
        readme_text = args.readme.read_text(encoding="utf-8")
        wanted = {args.readme: write_block(readme_text, render_headline(run)), args.page: render_page(run)}
    except (ReportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.check:
        stale = [p for p, text in wanted.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
        for path in stale:
            print(f"error: {path} differs from what report.py renders from {args.results}", file=sys.stderr)
        return 1 if stale else 0
    for path, text in wanted.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
