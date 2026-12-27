# Performance receipt scoring

`scripts/perf_receipt.py` implements PMetal's stdlib-only
`pmetal.perf_receipt.v3` ABBA benchmark receipt builder, SHA-256 tamper
verifier, macOS quiet-host gate (`host_ready`), and full qualification
re-scorer (`qualifies`).

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with Python 3 (stdlib only, isolated mode). No Rust
toolchain, models, network, or GPU required:

```sh
python3 -I -B challenges/perf-receipt-scoring/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge perf-receipt-scoring guide
aptllm --challenge perf-receipt-scoring check
aptllm --challenge perf-receipt-scoring baseline
aptllm --challenge perf-receipt-scoring compare --base HEAD --dry-run
aptllm --challenge perf-receipt-scoring compare --base HEAD --repeat 3 --progress
```

## Metric & Correctness Oracle

- **Metric**: Peak traced Python heap bytes (`min`) measured via `tracemalloc`
  across two consecutive passes of `run_self_test()` and the full qualification
  oracle.
- **Oracle**: Verifies `pmetal.perf_receipt.v3` schema, canonical JSON NaN
  rejection, exact `percentile`/`summarize_samples`/`abba_schedule` outputs,
  `host_ready` boundary checks, valid 26-trial ABBA qualification (including
  `ci95` lower bound and `snapshot_sha256`), manual-import rejection, unsigned
  and re-signed tamper rejection, token parity mismatch rejection, single-trial
  idle-gate failure rejection, short-schedule/sub-1.0 speedup rejection, and
  all `score_trials` determinism and configuration mismatch checks.

## Optimization Ideas

- Avoid repeated `canonical_json_bytes` serialization and dict copying in
  `score_trials`, `build_receipt`, and `qualifies` (e.g., digest the trace
  identity fields directly without allocating full intermediate copies).
- Stream SHA-256 hashing over `json.JSONEncoder.iterencode` chunks instead of
  materializing the full canonical JSON `str` and UTF-8 `bytes` copy in memory
  for large 26-trial receipts.
- Reuse normalized trace dicts inside `qualifies` instead of re-validating and
  rebuilding full copies of all 26 trials just to compare summaries.
