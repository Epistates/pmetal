# GGUF MXFP4 / UE4M3 / E8M0 codec

`crates/pmetal-gguf/src/fp4.rs` implements the scalar scale converters
(`e8m0_to_fp32_half`, `ue4m3_to_fp32`, `fp32_to_ue4m3`) and MXFP4 nearest-code
quantizer (`best_index_mxfp4`).

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/gguf-fp4-codec/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge gguf-fp4-codec guide
aptllm --challenge gguf-fp4-codec check
aptllm --challenge gguf-fp4-codec baseline
aptllm --challenge gguf-fp4-codec compare --base HEAD --dry-run
aptllm --challenge gguf-fp4-codec compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Reachable LLVM IR work units (`min`, lower is better). Because
  this codec is pure and non-allocating, `check.py` compiles a thin C-ABI
  wrapper with `rustc --edition=2024 -O --crate-type=lib --emit=llvm-ir` and
  counts reachable IR instructions across the 4 codec entrypoints (excluding
  `llvm.lifetime.*`/`llvm.dbg.*`, assigning deterministic costs to non-trivial
  math intrinsics such as `llvm.powi.f32.i32`, and disallowing inline asm or
  opaque external calls).
- **Anti-cheat**: `probe.rs` asserts **zero heap allocations**, uses
  `std::hint::black_box`, and runs two independent SplitMix64 passes.
- **Oracle**: Exhaustive 256-entry IEEE-754 bit-exact verification for
  `e8m0_to_fp32_half` and `ue4m3_to_fp32`; boundary + `exp=15` octave (`256..=448`,
  `>448 -> 0x7e`, never `0x7f`) + randomized verification for `fp32_to_ue4m3`;
  and exact tie-break/edge-scale verification for `best_index_mxfp4`.

## Optimization ideas

- Replace `ue4m3_to_fp32`'s `2.0f32.powi(...)` calls and branches with a 128-entry
  `const [f32; 128]` lookup table (512 bytes) indexed by `(x & 0x7f) as usize`.
- Replace `fp32_to_ue4m3`'s float subnormal multiply `(x * 512.0 + 0.5) as i32`
  and layered branches with compact bit-level rounding while preserving exact
  `exp=15` finite clamping (`0x7e`).
- Simplify `best_index_mxfp4` using the sign symmetry of `KVALUES_MXFP4`
  (searching only the 8 non-negative magnitudes once and setting bit 3 for
  negative `value * scale`, carefully preserving exact tie-break parity on
  zero/negative/NaN scales).
- Replace `e8m0_to_fp32_half`'s branch with branchless bit arithmetic.
- Keep `cargo test -p pmetal-gguf --lib` green after edits.
