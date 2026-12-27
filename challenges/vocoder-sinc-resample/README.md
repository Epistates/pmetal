# Vocoder sinc resampling kernel

`build_resample_kernel` and `resample_output_len` in
`crates/pmetal-vocoder/src/audio/resample_kernel.rs` are the pure-`std` core of
`Resampler`: they validate the request, reduce `orig -> new` by their gcd, and
generate the polyphase filter bank (one Hann-windowed sinc filter per output
phase, computed the way `torchaudio.functional.resample` does) plus the exact
output length `ceil(samples * new / orig)`. `Resampler` in `resample.rs` only
delegates to them and uploads the result as an `Array`.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/vocoder-sinc-resample/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install `@aptllm/cli` per https://github.com/aptllm/aptllm-cli#install,
then run:

```sh
aptllm --challenge vocoder-sinc-resample guide
aptllm --challenge vocoder-sinc-resample check
aptllm --challenge vocoder-sinc-resample baseline
aptllm --challenge vocoder-sinc-resample compare --base HEAD --dry-run
```

## Metrics & oracle

`aptllm.json` uses multi-metric `criteria`:

- `alloc_bytes` (`min`, `weight: 1`, `scale: 10000`): requested heap bytes
  (every `alloc` and full `realloc` size) inside `build_resample_kernel` only;
  the oracle's own allocations are excluded. Summed over one pass of every
  standard ordered pair of 8/16/22.05/24/44.1/48 kHz plus extra pairs, 36
  seeded random rate/width/rolloff cases, and the fail-closed requests.
- `ir_work_units` (`min`, `weight: 1`, `scale: 300`): reachable LLVM IR work
  units across `build_resample_kernel` and `resample_output_len`, compiled by
  a temporary `wrapper.rs` that `check.py` writes (the only place with
  `#[unsafe(no_mangle)]`). Transcendentals (`sin`, `cos`, `pow`, `exp`, `log`)
  carry fixed penalties, inline assembly and opaque external calls are rejected.

Correctness oracle (any failure aborts the probe with a non-zero exit code):

- Every kernel value, for every phase and tap, matches an independent `f64`
  Hann-windowed sinc reference within `1e-6` (the phase offset is rounded to
  `f32` first, as torch builds it). The reduced rates, half-width and taps per
  phase must match exactly, and for 6+ zero crossings each phase must have
  unit DC gain.
- `resample_output_len` equals an `i128` exact `ceil(samples * new / orig)`,
  including negative samples and `i32` boundaries.
- Invalid settings, width overflow, and oversize filter banks (including the
  coprime-rate DoS cases and a request just past the 16 Mi-element cap) are rejected
  with the right error class and fail-closed.
- Zero leaked live bytes after each call and after each pass; two consecutive
  independent passes must request identical bytes (a cache across calls would
  fail the leak check or the equality check); inputs/outputs go through
  `std::hint::black_box`.
