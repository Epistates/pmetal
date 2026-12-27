# Streaming stop filter

PMetal's reply assembler owns each decoded delta. Optimize the filter in
`crates/pmetal-serve/src/stop.rs` while preserving when text becomes visible,
which stop wins and how end of stream resolves incomplete matches.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/stream-stop/check.py
cargo test --locked --profile ci -p pmetal-serve --lib -- --test-threads=1
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install. Review both revisions before
running paired comparisons, keep the inputs fixed, and replace the base below
with your trusted starting revision when developing a new change.

```sh
aptllm --challenge stream-stop guide
aptllm --challenge stream-stop check
aptllm --challenge stream-stop baseline
aptllm --challenge stream-stop compare --base HEAD --dry-run
aptllm --challenge stream-stop compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

Lower is better. The single-threaded probe counts requested heap bytes inside
push and finish, including the full requested size of reallocations. Input
creation, filter construction, token decoding, and the independent prefix
oracle are outside the counter. The legacy adapter calls the original borrowed
API on older revisions. Keep the assembler using the same owned entry point
tested here. Check the fingerprint, changed inputs and every pair before
reporting results. CI gates semantics only. Compare bytes on the same target
and compiler and verify latency separately on a quiet host.

## Optimization ideas

- Avoid reallocating or cloning the owned `String` when no stop prefix is active
  and the entire delta can pass straight through.
- Reuse the internal pending-suffix scratch buffer across partial-match windows
  instead of clearing/dropping and reallocating it.
- Short-circuit multi-stop matching using a precomputed byte/length table or
  Aho-Corasick-style prefix check without allocating during `push_owned`.
- Keep `cargo test -p pmetal-serve --lib` green after edits.

## Recorded reference comparison

On arm64 macOS with Rust 1.101.0 the base `4cd86040f40135af7e0ce6c5ec36c1a16f302cc7`
requested 4,757 bytes in each of three pairs. The current owned path requested
997 in each. The three new challenge files were absent at base and supplied to
both revisions.
Benchmark `9d274373468903731b224c886921fedb9ce3298661475d65f85ab38e29eed295`.
Candidate SHA-256 `1bdfcbf25c8cdbaa5ef861bb4a0181ab40e48256a8f87ac45d7d05a639b6812f`.

A separate three-pair comparison isolated partial-match buffer reuse.
The previous owned implementation (SHA-256
`139149747f7782083c69c5d6561d703846e910a83f4e4e5eaef1b78c96336487`) was
frozen in a temporary local clone at `a5a308419d05694a134d7cdaa6933e6f3e68ff2d`.
All pairs measured 1,092 to 997 bytes with no changed inputs. The temporary
commit is local. Use the main revision above for a portable comparison.
