# Host AdamW step

`crates/pmetal-core/src/adamw.rs` implements the host-side AdamW scalar
schedule and parameter update. It **must match the device Metal kernel
bit-for-bit in `f32`**: scalars are computed in `f64` and rounded once to
`f32`, and parameter/moment updates run in `f32` in the exact operation order
of `pmetal_runtime::optimizer::AdamW`.

This challenge measures **reachable LLVM IR work units** while enforcing
bit-exact `f32` parity and strictly zero heap allocations.

> **Metric rotation note:** Earlier revisions scored `max_abs_err` against an
> `f64` trajectory, which rewarded widening `adamw_update` intermediates to
> `f64` and broke PMetal's bit-exact `f32` parity tests against the Metal
> kernel. The benchmark intentionally rotated to `ir_work_units` +
> `alloc_bytes == 0` with a bit-exact `f32::to_bits()` oracle.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/host-adamw-step/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge host-adamw-step guide
aptllm --challenge host-adamw-step check
aptllm --challenge host-adamw-step baseline
aptllm --challenge host-adamw-step compare --base HEAD --dry-run
aptllm --challenge host-adamw-step compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-metric `criteria`:
- `ir_work_units` (`min`, `weight: 1`): reachable LLVM IR instruction count
  across `AdamWStepScalars::new` and `adamw_update` (with explicit cost
  penalties on `pow`/`powi`/`exp`/`log` intrinsics and libm calls). Inline
  assembly and opaque external calls are rejected.
- `alloc_bytes` (`min`, `weight: 0`, `max: 0`): requested heap bytes inside
  `AdamWStepScalars::new` and `adamw_update` must remain strictly `0`.
- Bit-exact `f32::to_bits()` oracle checks:
  - Two independent 200-step deterministic SplitMix64 trajectories (64 params)
    across two hyperparameter regimes
  - Huge step counts (`1`, `1_000`, `u32::MAX`, `10_000_000_000` past
    `i32::MAX`, catching `powi` wrapping bugs)
  - `t == 0` panic check, mismatched slice length panic check, zero-gradient
    weight-decay sanity, finite outputs, and zero leaked live bytes.

## Owning Tests

- `cargo test --locked --offline --profile ci -p pmetal-core --lib -- adamw`
- `cargo test --locked --offline --profile ci -p pmetal-runtime --lib -- the_host_update_in_core_matches_the_device_update_exactly`
- `cargo test --locked --offline --profile ci -p pmetal-distributed --lib -- the_sharded_update_is_the_device_adamw_bit_for_bit`
