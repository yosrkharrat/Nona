# Fuzzing

[`fuzz_properties.py`](fuzz_properties.py) runs Nona's core property tests under
[Atheris](https://github.com/google/atheris), a coverage-guided fuzzer for Python (#191). Each target is a
Hypothesis test from `tests/core`, driven through its `fuzz_one_input`. The fuzzer checks the same assertions with
the same strategies as `pytest`, but steers its inputs by which lines of `nona` they reach, for as long as you let
it run.

| Target | Property |
|---|---|
| `round-trip` | `restore(anonymize(x))` gives `x` back, up to linking (FR-8) |
| `deterministic` | the same text is anonymized the same way twice |
| `stream-split` | an answer full of placeholders, split anywhere, restores like the whole answer |
| `stream-any-text` | the same, on any text |

[`fuzz.yml`](../.github/workflows/fuzz.yml) runs each target for 3 minutes, every Monday and on PRs that touch
the library. Atheris ships Linux x86-64 wheels only, for Python 3.12 and later:

```bash
uv sync --group fuzz
uv run --no-sync python fuzz/fuzz_properties.py round-trip -max_total_time=60
```

When CI finds a failing input, it keeps it as the run's `crashes-<target>` artifact. Replay it on any machine,
without Atheris: Hypothesis runs the test again from that input, shrinks it, and prints the failing test case.

```bash
uv run python fuzz/fuzz_properties.py round-trip --replay crash-<sha1>
```

`--replay` says so when the file never reaches the test (too short, or rejected by an `assume`), which usually
means the wrong target.

Then add that example to the test as an `@example`, and fix it there.
