# Vocoder CQT basis allocation probe

`build_cqt_basis` in `crates/pmetal-vocoder/src/audio/cqt_basis.rs` is the
pure-`std` host-side core of the constant-Q transform (`Cqt` in `cqt.rs`,
available with the `train` feature): it validates a `CqtConfig`, plans the
octaves (octave count, early-downsampling factor, hop, per-bin window
lengths), and synthesises the complex Hann-windowed kernel bank of the top
octave as `[real, -imag]` rows plus its transposed `[fft_len, 2 * n_filters]`
matrix and the per-bin `sqrt(length)` scales. `Cqt::new` only delegates to it
and uploads the results as `Array`s.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/vocoder-cqt-basis/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install `@aptllm/cli` per https://github.com/aptllm/aptllm-cli#install,
then run:

```sh
aptllm --challenge vocoder-cqt-basis guide
aptllm --challenge vocoder-cqt-basis check
aptllm --challenge vocoder-cqt-basis baseline
aptllm --challenge vocoder-cqt-basis compare --base HEAD --dry-run
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size inside `build_cqt_basis` only (the oracle's
  own allocations are excluded), over two consecutive independent passes of
  15 named configs (BigVGAN-v2 24 kHz, 44.1/48 kHz music at 12 and 24 bins per
  octave, speech, single-octave, partial-octave, single-bin, no early
  downsample, filter scales, other `fmin`), 40 seeded random configs, and the
  fail-closed requests.
- **Oracle**: An independent `f64` reference derives the octave plan
  (octave count, early-downsampling factor via integer `log2`, hop, top-octave
  frequencies, FFT window) and every kernel value (`sin^2` Hann window, integer
  window placement and time origin) and checks, per bin, `1e-6` of the bin's
  peak (and hence `<= 1e-6` absolute) agreement for the real and negated
  imaginary rows, a bit-identical transposed matrix, exact per-bin window
  lengths and `sqrt(length) * factor` scales, and a unit complex L1 norm.
- **Fail-closed**: non-positive settings, a top bin above Nyquist, and a hop
  that falls below one sample after early downsampling must each be rejected
  with the right error class.
- **Anti-cheat**: Asserts zero net live-byte delta after each call and after
  each pass, uses `std::hint::black_box`, and requires the two consecutive
  passes to request identical bytes (a cache across calls fails the leak or
  equality check).
