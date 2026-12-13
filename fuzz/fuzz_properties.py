"""Coverage-guided fuzzing of Nona's core properties (#191). Atheris feeds bytes to a Hypothesis property
test through `fuzz_one_input`: the fuzzer checks the suite's assertions with its strategies, and steers by
the coverage of `nona` itself.

    uv run --no-sync python fuzz/fuzz_properties.py <target> [libFuzzer flags]  # Linux x86-64, 3.12+
    uv run python fuzz/fuzz_properties.py <target> --replay <file>               # anywhere, no Atheris

`--replay` runs one saved input (a crash file from CI) through the same test and prints Hypothesis's
falsifying example. Targets: see TARGETS.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

from hypothesis import HealthCheck, settings

# For tests that don't set their own: no deadline (instrumented code is slower, and a slow input is not a bug
# here), no example database (inputs live in the libFuzzer corpus), no health checks (the bytes are not
# Hypothesis's). Loaded before the tests are imported, so their own @settings inherit it.
settings.register_profile("fuzz", deadline=None, database=None, suppress_health_check=list(HealthCheck))
settings.load_profile("fuzz")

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


def _target(name: str) -> Callable[[bytes], object]:
    module, function = TARGETS[name]
    return getattr(import_module(module), function).hypothesis.fuzz_one_input


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[1] not in TARGETS:
        sys.exit(f"usage: {argv[0]} {{{','.join(TARGETS)}}} [--replay FILE | libFuzzer flags]")
    name, rest = argv[1], [argv[0], *argv[2:]]
    if rest[1:2] == ["--replay"]:
        if len(rest) != 3:
            sys.exit(f"usage: {argv[0]} {name} --replay FILE")
        _target(name)(Path(rest[2]).read_bytes())  # raises, with the falsifying example, if the input fails
        print(f"{name}: {rest[2]} passes")
        return

    # Only here: Linux x86-64, Python 3.12+ (the `fuzz` group). typeshed's stubs lack instrument_imports.
    import atheris  # pyright: ignore[reportMissingModuleSource]

    with atheris.instrument_imports(include=["nona"]):  # pyright: ignore[reportAttributeAccessIssue]
        fuzz_one_input = _target(name)

    def one_input(data: bytes) -> None:
        fuzz_one_input(data)

    atheris.Setup(rest, one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main(sys.argv)
