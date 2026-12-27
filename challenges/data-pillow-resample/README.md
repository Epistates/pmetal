# Pillow / torchvision RGB8 resampler kernel

`crates/pmetal-data/src/pillow_kernel.rs` is the pure-`std` core of
`pmetal_data::pillow_resample`: the Lanczos, bilinear and bicubic filters, tap
precomputation, the 22-bit Pillow and `int16` torchvision tap quantisation, and
the two fixed-point separable passes (horizontal first, clamp between passes).
`pillow_resample.rs` keeps the `image`, `rayon` and `serde` wrappers and calls
into the kernel, so nothing outside `pillow_kernel.rs` needs to change for an
optimisation to land.

A VLM's pixel input *is* whatever this resampler produces, so the output must
stay **byte-identical** to Pillow (`resize_rgb8_slice`) and to torchvision's
`uint8` antialiased resize (`resize_rgb8_torchvision_slice`).

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/data-pillow-resample/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency**:

```sh
aptllm --challenge data-pillow-resample guide
aptllm --challenge data-pillow-resample check
aptllm --challenge data-pillow-resample baseline
aptllm --challenge data-pillow-resample compare --base HEAD --dry-run
```

## Metrics

`aptllm.json` uses multi-metric `criteria` (both `min`, `weight: 1`):

- `ir_work_units` (`scale: 500`): reachable LLVM IR instruction count of
  `resize_rgb8_slice` and `resize_rgb8_torchvision_slice`, compiled
  standalone with `rustc -O --emit=llvm-ir` and walked from both entry points.
  Calls to allocator shims, panic handlers and `sin`/`cos` carry fixed
  penalties; inline assembly and any other external call are rejected.
- `alloc_bytes` (`scale: 50000`): requested heap bytes (every `alloc`,
  `alloc_zeroed` and full `realloc` size) inside kernel calls, summed over two
  consecutive passes. Only small, noise-image cases (at most 1024 pixels on
  either side) are metered; the large cases still run through the oracle.

`check.py` additionally rejects a kernel that contains `unsafe`, inline
assembly, `extern crate`, `include!`, `#[path]`, or any `use` outside
`std`/`core`/`alloc`.

## Correctness oracle

`probe.rs` carries an independent reference: a literal, pixel-wise
transliteration of Pillow's `ImagingResample` (22-bit `i32` taps,
`(int)(0.5 + w * 2^22)` rounding away from zero, clamp between passes) and of
torch's `_compute_index_ranges_int16_weights` (largest precision whose biggest
tap stays below `2^15`). It asserts **0/255 difference on every byte** for:

- all three filters (Lanczos, bilinear, bicubic) under both quantisations
- coprime sizes, `>20x` downscales (`1000x30 -> 40x29`, `640x480 -> 31x23`),
  upscales (`1x1 -> 9x9`, `17x13 -> 201x157`), single-axis resizes,
  identity and zero-sized resizes
- four deterministic SplitMix64 image regimes per case: noise, hard 0/255
  checkerboard edges (maximal bicubic overshoot), ramps, flat fields
- 60 additional seeded random size quadruples per pass

It also asserts flat fields stay within one level, **zero net live heap
bytes** after every pass (leak check), identical output hashes and allocation
counts across **two consecutive independent passes**, and routes all kernel
inputs through `std::hint::black_box`.

## Owning tests

- `cargo test --locked --offline --profile ci -p pmetal-data --lib -- pillow`
- `cargo test --locked --offline --profile ci -p pmetal-data --test integration -- pillow_resample`
