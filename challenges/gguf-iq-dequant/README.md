# GGUF IQ Block Decoders

`crates/pmetal-gguf/src/iq_dequant.rs` holds the pure-`std` block decoders for
the nine ggml IQ formats — `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
`IQ3_XXS`, `IQ3_S`, `IQ1_S`, and `IQ1_M` — plus its own `f16_to_f32` and the
shared `KSIGNS_IQ2XS`, `KVALUES_IQ4NL`, and `IQ1S_DELTA` tables, which
`iq_quants.rs` re-exports. The codebook grids in
`crates/pmetal-gguf/src/iq_grids.rs` are a fixed input and must not change.

From the repository root, use Python 3.11+ and the pinned Rust toolchain. No
models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/gguf-iq-dequant/check.py
python3 -I -B challenges/run.py gguf-iq-dequant
```

## AptLLM Workflow

```sh
aptllm --challenge gguf-iq-dequant guide
aptllm --challenge gguf-iq-dequant check
aptllm --challenge gguf-iq-dequant baseline
aptllm --challenge gguf-iq-dequant compare --base HEAD --dry-run
aptllm --challenge gguf-iq-dequant compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-metric `criteria`:

- `ir_work_units` (`min`, `weight: 1`): reachable LLVM IR work units across
  nine C-ABI entrypoints (one per decoder, taking `&[u8; BLOCK_BYTES]` and
  `&mut [f32; 256]`, or `32` for `IQ4_NL`) compiled with
  `rustc --edition=2024 -O --crate-type=lib --emit=llvm-ir`. Lifetime and debug
  intrinsics are excluded; non-trivial math intrinsics and libm calls carry
  deterministic penalties; inline assembly and opaque external calls are
  rejected.
- `alloc_bytes` (`min`, `weight: 0`, `max: 0`): requested heap bytes across
  every probe pass must remain strictly `0`.

The probe (`probe.rs`) mounts `iq_grids.rs` and `iq_dequant.rs` by relative
`#[path]` and compares every output with `f32::to_bits()` against an
independent reference written from ggml's `dequantize_row_iq*`:

- Two consecutive passes, each over three SplitMix64 seeds, with
  `std::hint::black_box` on every decoder input and output.
- Per decoder and seed, 72 blocks: all-zero, all-`0xff`, `0x55`, `0xaa`,
  random payloads with 16 edge `f16` scales (signed zeros, subnormals, max
  finite, ±infinity, quiet and signalling NaN), random finite scales, and
  fully random scale bits. `IQ1_M` gets its scale written into the top
  nibbles of its four scale words.
- An exhaustive sweep of all 65,536 `f16` scale patterns through `IQ4_NL`
  (every nibble in both halves), plus subnormal/inf/NaN and strided patterns
  through `IQ1_M`.
- The values of `KSIGNS_IQ2XS`, `KVALUES_IQ4NL`, and `IQ1S_DELTA`.
- A counting global allocator: requested bytes are reported, and live bytes
  must be unchanged across each pass.

The nine function signatures and the three `pub const` items are an API
contract: `iq_quants.rs` re-exports them and `dequant.rs` dispatches to the
decoders. Keep them, keep the module pure `std`, and keep `iq_grids` reached
through `super::iq_grids`.

Try hoisting the sign table and grid lookups, replacing the `±1.0` multiply
with a sign-bit XOR where it is bit-identical, removing bounds checks with
fixed-size array views, and flattening the per-group loops, while preserving
the exact floating-point operation order so every sign, subnormal, and
rounding bit stays identical.

## Owning Tests

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run:

- `cargo test --locked --profile ci -p pmetal-gguf --lib -- iq`
- `cargo test --locked --profile ci -p pmetal-gguf --lib -- dequant`
