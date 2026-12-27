# ANE FP16 preflight

`crates/pmetal-metal/src/ane/fp16_preflight.rs` detects FP16 overflow risk for
Apple Neural Engine execution and applies zero-runtime-overhead residual weight
scaling for standard and Gemma-style RMSNorm architectures.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/ane-fp16-preflight/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge ane-fp16-preflight guide
aptllm --challenge ane-fp16-preflight check
aptllm --challenge ane-fp16-preflight baseline
aptllm --challenge ane-fp16-preflight compare --base HEAD --dry-run
aptllm --challenge ane-fp16-preflight compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-metric `criteria`:
- `alloc_bytes` (`min`, `weight: 1`, `max: 0`): requested heap bytes across
  two independent deterministic SplitMix64 passes must stay strictly `0`.
- `max_rel_err` (`min`, `weight: 0`, `max: 1e-6`): maximum relative error of
  scaled vs unscaled RMSNorm outputs against an independent `f64` oracle.
- Hard invariants enforced by `probe.rs`:
  - `NaN`, `+Inf`, `-Inf`, and `> FP16_MAX` weights are flagged in
    `overflowing_tensors` and set `needs_scaling = true`.
  - Safe tensors with no overflow return `needs_scaling = false` and
    `recommended_alpha = 1.0`.
  - Extreme peaks (`5_000_000.0`, `50_000_000.0`, `1_000_000_000.0`) must
    round down to an exact binary power `2^-k` and satisfy
    `dominant * recommended_alpha <= safe_ceiling` (catching the old `1/64`
    clamp bug on `HEAD`).
  - Both `apply_gemma_weight_scaling` and `apply_rmsnorm_weight_scaling` panic
    on invalid `alpha` values (`<= 0`, `> 1`, `NaN`, `Inf`).

## Optimization Ideas

- Keep `analyze_fp16_compatibility`, `apply_gemma_weight_scaling`, and
  `apply_rmsnorm_weight_scaling` strictly zero-allocation and branch-light.
- Replace per-element `is_finite()` + `abs()` branches with branchless
  bit/SIMD-friendly max accumulation while still flagging `NaN`/`Inf` per
  tensor.
- Preserve exact binary-fraction quantization (`1/64` steps above `1/64`, exact
  powers of two below `1/64`) so `dominant * recommended_alpha <= safe_ceiling`
  always holds.
