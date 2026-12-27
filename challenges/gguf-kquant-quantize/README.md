# Minimize GGUF K-quant quantizer IR work without losing quality

Edit [the K-quant quantizer](../../crates/pmetal-gguf/src/k_quant_quantize.rs).
It implements pure-`std` IEEE-754 `f32_to_f16` (round to nearest, ties to
even, matching `half::f16::from_f32`), the reference scale searches
(`nearest_int`, `make_qx_quants`, `make_q3_quants`, `make_qkx2_quants`,
`make_qp_quants`, `ScaleSearch`), and the block quantizers for `Q2_K`,
`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_K`, with and without an importance
vector. `k_quants.rs` and `quantize.rs` delegate to it.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 -I -B challenges/run.py gguf-kquant-quantize
```

## Metrics

The challenge runs four seeds (`11`, `23`, `37`, `53`) and reports per-seed
`criteria`; lower is better for all three.

- `weighted_mse` (`weight: 2`, `scale: 0.001`, `max: 0.0175`): mean over the
  six formats of the relative reconstruction error `Σ w (x - y)² / Σ w x²`,
  averaged over Gaussian, outlier-heavy, Laplace, and uniform rows of eight
  256-value blocks, each quantized without importance (`w = 1`) and with a
  log-normal importance vector (`w = importance`). The probe also enforces a
  per-seed, per-format ceiling of 1.05x the reference quantizers' error, so no
  format may trade quality for work.
- `ir_work_units` (`weight: 1`, `scale: 500`): reachable LLVM IR work units
  across the six C-ABI quantizer entrypoints compiled with
  `rustc --edition=2024 -O --crate-type=lib --emit=llvm-ir`. Lifetime and debug
  intrinsics are excluded; non-trivial math intrinsics carry deterministic
  penalties, and inline assembly or opaque external calls are disallowed.
- `alloc_bytes` (`weight: 0`, `max: 0`): heap bytes requested inside the
  quantizers must stay `0`.

The evaluator also emits a `pmetal.challenge_receipt.v1` receipt with the
solution and probe hashes, the toolchain, per-format errors, and a digest of
every emitted block.

## Correctness Oracle

The probe decodes every emitted block with an independent, element-indexed
reference decoder written from the ggml block layouts (including ggml's
`kmask` unpacking of the `Q3_K` scales and a `Q8_K` `bsums` check), and
asserts:

- exact block lengths (`84`/`110`/`144`/`176`/`210`/`292` bytes): nothing
  past the row is written and every byte inside it is, and a multi-block row
  equals its blocks quantized one at a time;
- finite reconstructions, and edge rows (zero, constant, ramps, tiny, single
  spike, sparse outliers) that decode within range, zero blocks to zero;
- `f32_to_f16` bit parity with an independent nearest-value search across
  every binary16 value, every rounding tie and its neighbours, f32
  subnormals, underflow ties, the overflow boundary, infinities, NaN payloads,
  and random bit patterns;
- zero heap allocation inside the quantizers, no leaked live bytes, and two
  consecutive passes per seed that emit identical bytes and errors, all under
  `std::hint::black_box` with deterministic SplitMix64 inputs.

Try hoisting the per-candidate weight selection out of the scale searches,
sharing sub-block statistics between the candidate loop and the final pass,
replacing the `f16` round trip in the re-quantization pass with direct bit
manipulation, and flattening the packing loops, while preserving each
format's reconstruction error.

## Owning Tests

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run:

- `cargo test --locked --profile ci -p pmetal-gguf --lib -- quantize`
- `cargo test --locked --profile ci -p pmetal-gguf --test integration`
