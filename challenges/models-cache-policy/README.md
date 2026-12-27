# Model KV cache budget and selection policy

`crates/pmetal-models/src/cache_budget.rs` holds the pure-`std` KV-cache
memory footprint math, affine/TurboQuant config sanitization, weight byte
estimation, context-length binary search, and auto-cache-mode selection policy.
`crates/pmetal-models/src/cache_policy.rs` converts `pmetal_cache`,
`pmetal_runtime`, and `pmetal_hub` types at the boundary and delegates every
calculation here.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/models-cache-policy/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge models-cache-policy guide
aptllm --challenge models-cache-policy check
aptllm --challenge models-cache-policy baseline
aptllm --challenge models-cache-policy compare --base HEAD --dry-run
aptllm --challenge models-cache-policy compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-metric `criteria`:
- `ir_work_units` (`min`, `weight: 1`): reachable LLVM IR instruction count
  across `kv_memory_footprint`, `select_cache_mode_with_working_set`,
  `context_that_fits`, `estimate_weight_bytes_from_param_count`,
  `estimate_local_model_weight_bytes`, `sanitize_cache_mode_for_dims`,
  `turboquant_row_bytes`, and `default_context_tokens`.
- `alloc_bytes` (`min`, `weight: 0`, `max: 0`): heap bytes requested across two
  consecutive independent passes must remain strictly `0`.

Hard invariants enforced by `probe.rs`:
- Reference parity across 250+ dense, GQA, MLA, hybrid, sliding-window,
  rotating, asymmetric, heterogeneous shared-KV, and TurboQuant (uniform, mixed,
  `q2_5`, `q3_5`) model + RAM + context configurations.
- Exact `context_that_fits` binary search parity including zero-sequence clamp
  and mixed global/windowed layers.
- Exact weight byte estimation and `default_context_tokens` 1024-token rounding
  and `MIN_DEFAULT_CONTEXT` floor.
- Two consecutive independent passes and `LIVE_after == LIVE_before` leak check.

## Owning Tests

- `crates/pmetal-models/src/cache_policy.rs` (`mod tests`, run with
  `cargo test -p pmetal-models --lib cache_policy`).
