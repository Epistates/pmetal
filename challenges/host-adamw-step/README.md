# Host AdamW step

`crates/pmetal-core/src/adamw.rs` implements the host-side AdamW scalar
schedule and parameter update shared in semantics with the Metal kernel and
`torch.optim.AdamW`. Minimize numerical drift against an `f64` reference while
performing zero heap allocations.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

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
- `max_abs_err` (`min`, `weight: 1`, `scale: 1e-6`, `max: 1e-5`): maximum
  absolute error on weights and step scalars vs an independent `f64`
  `torch.optim.AdamW` reference across:
  - Two independent 200-step deterministic SplitMix64 trajectories (64 params)
  - Huge step counts (`1`, `1_000`, `u32::MAX`, `10_000_000_000` past
    `i32::MAX`, catching `powi` wrapping bugs)
- `alloc_bytes` (`min`, `weight: 0`, `max: 0`): requested heap bytes inside
  `AdamWStepScalars::new` and `adamw_update` must remain strictly `0`.
- Also verifies `t == 0` panics, zero-gradient weight decay sanity, finite
  outputs, and zero leaked live bytes.

## Optimization Ideas

- Keep all arithmetic strictly zero-allocation and branch-free in the inner
  loop; avoid introducing temporary `Vec` buffers.
- Precompute `inv_bias_correction2_sqrt = 1.0 / bias_correction2_sqrt` if
  preserving `f32` parity within the error bound (test carefully against the
  device Metal kernel!).
- Compute `m_hat` / `v_hat` terms carefully to minimize rounding drift without
  breaking exact `torch.optim.AdamW` decoupled weight-decay ordering.
- Retain `f64::powf(t as f64)` (or an exact non-wrapping equivalent) so steps
  past `i32::MAX` never wrap.
