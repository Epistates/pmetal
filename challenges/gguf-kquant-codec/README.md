# Minimize GGUF K-quant block decoder IR work

Edit [the K-quant dequantizer](../../crates/pmetal-gguf/src/k_quant_dequant.rs).
It implements pure-`std` IEEE-754 `f16_to_f32`, the packed 6-bit scale/min
helper `get_scale_min_k4`, and the block decoders for `Q2_K`, `Q3_K`, `Q4_K`,
`Q5_K`, `Q6_K`, and `Q8_K`.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 -I -B challenges/run.py gguf-kquant-codec
```

The score counts reachable LLVM IR work units across the eight C-ABI
entrypoints compiled with `rustc --edition=2024 -O --crate-type=lib --emit=llvm-ir`.
Lower is better. Lifetime and debug intrinsics are excluded; non-trivial math
intrinsics carry deterministic penalties, and inline assembly or opaque
external calls are disallowed.

The probe asserts zero heap allocations across two deterministic SplitMix64
passes with `std::hint::black_box`. It checks `f16_to_f32` bit-for-bit across
all 65,536 `u16` values (including signed zeros, subnormals, infinities, and
NaN payloads), checks `get_scale_min_k4` across edge and randomized inputs, and
verifies bit-exact output for `Q2_K` through `Q8_K` across zero, all-`0xff`,
edge-scale, and randomized blocks.

Try simplifying `f16_to_f32` branch structure, eliminating bounds checks and
intermediate arrays in `Q3_K` scale unpacking, hoisting sub-block scales and
flattening loops across `Q2_K`–`Q8_K`, and preserving the exact floating-point
operation order so every non-zero sign, subnormal, and rounding bit stays
identical.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-gguf --lib`.
