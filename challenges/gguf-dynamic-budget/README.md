# Minimize dynamic quantization planner heap allocations

Edit [the dynamic planner](../../crates/pmetal-gguf/src/dynamic_plan.rs).
It implements pure-`std` planning math delegated to by `dynamic.rs`: logit-space
KL divergence and top-1 flip rate (`logit_kld`), importance-weighted
reconstruction loss (`reconstruction_loss` and `Importance`), importance sums,
ranking and percentile thresholds (`tensor_importance`,
`sort_by_importance_desc`, `importance_threshold`), tensor-name classification
(`is_critical_layer`, `is_attention_layer`, `extract_layer_index`), and the
bits-per-weight budget solver (`bits_per_element`, `enforce_bpw_budget`).

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 -I -B challenges/gguf-dynamic-budget/check.py
```

The manifest evaluates seeds `[7, 19, 31, 47]` and prints one sample per seed
with two metrics:

- `alloc_bytes` (minimize, weight `1`, scale `10000`): total heap bytes
  requested from the global allocator across the solution calls in one pass.
  Lower is better.
- `max_kld_err` (minimize, weight `0`, max `1e-6`): worst error of KL-type
  metrics (`mean_kl`, `max_kl`, `reconstruction_loss`) against an independent
  `f64` oracle using Neumaier compensated summation (`|got - want| / max(1, |want|)`).
  Every seed must satisfy the limit independently.

The probe compiles `dynamic_plan.rs` standalone via relative `#[path]`, uses
`std::hint::black_box`, installs a counting global allocator that asserts
`LIVE_after == LIVE_before`, and runs two consecutive independent passes per
seed asserting identical results. Across deterministic SplitMix64 regimes it
checks:

- Logit KL divergence and validation errors across peaked, flat, near-identical
  (1-ULP), shared and one-sided `-inf`, large-magnitude (`±1e30`), tied-integer,
  and unrelated logits, plus dead rows (`-inf`, `+inf`, `NaN`).
- Unweighted and `Importance`-weighted reconstruction loss including zero,
  flipped, identical, outlier, empty, and single-element inputs.
- Tensor importance sums (including empty and signed zeros), stable descending
  ranking with ties and infinities, and percentile thresholds across empty,
  single-element, tie-heavy, and exact `k/n` boundary cases.
- GGUF and Hugging Face tensor-name classification (`blk.N.`, `model.layers.N.`,
  `layer.`, `h.`, `blocks.`, `output`, `token_embd`, `lm_head`, norms, Unicode,
  and overflow edges).
- `bits_per_element` and `enforce_bpw_budget` under tight, unreachable, loose,
  boundary, tie-heavy, missing-size, `NaN`, and zero-element budgets.

Discrete outputs (errors and messages, flip rates, layer indices, flags,
rankings, thresholds, sums, and budget tier selections/scores) must match the
oracle bit-for-bit or the probe panics.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-gguf --lib -- dynamic`.
