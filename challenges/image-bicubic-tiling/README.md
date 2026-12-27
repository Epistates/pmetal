# Image bicubic tiling math

`crates/pmetal-image/src/tiling_math.rs` holds the pure-`std` kernels extracted
from `crates/pmetal-image/src/tiling.rs`:

- `tile_positions`: top/left tile start coordinates with edge snapping
- `pad_to_min_tile_rgb`: bottom/right replicate padding with zero-copy `Cow::Borrowed`
  fast path when padding is unnecessary
- `bicubic_resize_channels_f32_seq`: single-threaded PyTorch-compatible
  `F.interpolate(..., mode="bicubic", align_corners=False).clamp(0.0, 1.0)`
- `boundary_aware_window`: boundary-aware Hanning blend weights

`crates/pmetal-image/src/tiling.rs` keeps the public API and the `rayon`-parallel
`bicubic_resize_channels_f32` wrapper, delegating to `tiling_math`.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/image-bicubic-tiling/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge image-bicubic-tiling check
aptllm --challenge image-bicubic-tiling baseline
aptllm --challenge image-bicubic-tiling compare --base HEAD --dry-run
aptllm --challenge image-bicubic-tiling compare --base HEAD --repeat 3 --progress
```

## Metrics & Correctness Oracle

`aptllm.json` uses multi-metric `criteria`:
- `ir_work_units` (`min`, `weight: 1`, `scale: 300`): reachable LLVM IR work units
  across `pmetal_bench_tile_positions`, `pmetal_bench_pad_to_min_tile_rgb`,
  `pmetal_bench_bicubic_resize_rgb`, and `pmetal_bench_boundary_aware_window`,
  with explicit penalties on `pow`/`powi`/`exp`/`log`/`sin`/`cos`/`sincos`
  intrinsics (including SIMD variants) and libm calls. Inline assembly and
  opaque external calls are rejected.
- `alloc_bytes` (`min`, `weight: 1`, `scale: 50000`): requested heap bytes (via a
  counting global allocator) for one fixed workload calling all four functions.
- Independent reference oracle in `probe.rs`:
  - Exact `tile_positions` geometry across edge cases and 300 seeded SplitMix64
    cases across three regimes, plus panic checks for zero tile/stride
  - Bit-exact `pad_to_min_tile_rgb` replication, exact `Cow::Borrowed` pointer
    equality when unpadded, `Cow::Owned` when padded, plus panic checks
  - `<= 1e-6` f32 bicubic parity against an independent f64 Keys cubic
    convolution oracle (`a = -0.75`) for `C = 1, 3, 4` across random, binary,
    checkerboard, out-of-range, and constant patterns, bit-exact identity path,
    and panic checks
  - `<= 1e-6` `boundary_aware_window` parity against an independent f64 Hann
    reference, exact `1.0` boundary weights, and partition-of-unity checks for
    both bare windows and full overlapping tile grids
  - Two consecutive independent passes with different seeds, a repeat of pass 1
    asserting identical checksums, `std::hint::black_box`, and strict live-bytes
    leak checks

## Owning Tests

- `cargo test --offline -p pmetal-image --lib -- tiling`
