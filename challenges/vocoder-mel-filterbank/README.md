# Vocoder mel filterbank allocation probe

`hz_to_mel`, `mel_to_hz`, `hann_window`, and `mel_filterbank_values` in
`crates/pmetal-vocoder/src/audio/mel_filterbank.rs` provide pure-`std` mel
scale conversions, periodic/symmetric Hann windows, and librosa-compatible
Slaney/HTK triangular mel filterbanks.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/vocoder-mel-filterbank/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install `@aptllm/cli` per https://github.com/aptllm/aptllm-cli#install,
then run:

```sh
aptllm --challenge vocoder-mel-filterbank guide
aptllm --challenge vocoder-mel-filterbank check
aptllm --challenge vocoder-mel-filterbank baseline
aptllm --challenge vocoder-mel-filterbank compare --base HEAD --dry-run
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `hz_to_mel`, `mel_to_hz`,
  `hann_window`, and `mel_filterbank_values` over two consecutive independent
  passes spanning speech (16/22.05/24 kHz) and music (44.1/48 kHz) configs,
  Slaney and HTK scales, and both `MelNorm::Slaney` and `MelNorm::None`.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping outputs, uses
  `std::hint::black_box`, and runs two consecutive rounds.
- **Oracle**: An independent `f64` reference validates element-wise filterbank
  weights, exact Slaney unit-area normalization on well-resolved bands, exact
  `1 kHz` Slaney knot continuity, round-trip accuracy, strict monotonicity,
  periodic/symmetric Hann window symmetry, and fail-closed validation errors.
