"""Coverage-guided fuzzing of Nona's core properties (#191). Atheris feeds bytes to a Hypothesis property
test through `fuzz_one_input`: the fuzzer checks the suite's assertions with its strategies, and steers by
the coverage of `nona` itself.

    uv run --no-sync python fuzz/fuzz_properties.py <target> [libFuzzer flags]  # Linux x86-64, 3.12+
    uv run python fuzz/fuzz_properties.py <target> --replay <file>               # anywhere, no Atheris

`--replay` runs one saved input (a crash file from CI) through the same test. If it fails, Hypothesis runs the
test again from that input, shrinks it and prints the failing test case. Targets: see TARGETS.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, settings
from hypothesis.database import ExampleDatabase, InMemoryExampleDatabase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the `tests` package

TARGETS = {
    # FR-8: restore(anonymize(x)) gives x back, up to linking.
    "round-trip": ("tests.core.test_pipeline", "test_restore_inverts_anonymize_on_arbitrary_text"),
    "deterministic": ("tests.core.test_pipeline", "test_anonymize_is_deterministic"),
    # The streaming restorer: an answer split anywhere restores like the whole answer (many placeholders).
    "stream-split": ("tests.core.test_stream_restore", "test_any_split_restores_like_the_whole_text"),
    # The same, on any text at all.
    "stream-any-text": ("tests.core.test_stream_restore", "test_arbitrary_text_any_split"),
}


def _load_profile(database: ExampleDatabase | None) -> None:
    """For tests that don't set their own: no deadline (instrumented code is slower, and a slow input is not a
    bug here), no health checks (the bytes are libFuzzer's, not Hypothesis's). An example database only to
    replay, where the failing input is saved, then run again and shrunk. Loaded before the tests are imported,
    so their own @settings inherit it."""
    settings.register_profile(
        "fuzz", deadline=None, database=database, suppress_health_check=list(HealthCheck)
    )
    settings.load_profile("fuzz")


def _test(name: str) -> Any:
    module, function = TARGETS[name]
    return getattr(import_module(module), function)


def _replay(name: str, path: Path) -> None:
    _load_profile(InMemoryExampleDatabase())
    test = _test(name)
    try:
        ran = test.hypothesis.fuzz_one_input(path.read_bytes())  # saves the input to the database if it fails
    except Exception:
        print(f"{name}: {path} fails; replaying it through Hypothesis:", file=sys.stderr)
        test()  # reuses the saved input, shrinks it, prints the failing test case and raises
        sys.exit(f"{name}: {path} failed once but not when replayed (flaky?)")
    if ran is None:  # the bytes ran out before the test body, or an assume() rejected them
        sys.exit(f"{name}: {path} never reached the test (rejected or too short): wrong target or file?")
    print(f"{name}: {path} passes")


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[1] not in TARGETS:
        sys.exit(f"usage: {argv[0]} {{{','.join(TARGETS)}}} [--replay FILE | libFuzzer flags]")
    name, rest = argv[1], [argv[0], *argv[2:]]
    if rest[1:2] == ["--replay"]:
        if len(rest) != 3:
            sys.exit(f"usage: {argv[0]} {name} --replay FILE")
        _replay(name, Path(rest[2]))
        return

    # Only here: Linux x86-64, Python 3.12+ (the `fuzz` group). typeshed's stubs lack instrument_imports.
    import atheris  # pyright: ignore[reportMissingModuleSource]

    _load_profile(None)  # inputs live in the libFuzzer corpus
    with atheris.instrument_imports(include=["nona"]):  # pyright: ignore[reportAttributeAccessIssue]
        fuzz_one_input = _test(name).hypothesis.fuzz_one_input

    def one_input(data: bytes) -> None:
        fuzz_one_input(data)

    atheris.Setup(rest, one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main(sys.argv)
