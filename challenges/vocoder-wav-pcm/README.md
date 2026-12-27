# Vocoder WAV PCM & float decoder

`crates/pmetal-vocoder/src/audio/wav.rs` parses RIFF/WAVE headers, decodes
8/16/24/32-bit integer PCM, 32-bit float, and `FORMAT_EXTENSIBLE` streams,
mixes multi-channel audio to mono, and writes mono 16-bit PCM WAV files.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/vocoder-wav-pcm/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge vocoder-wav-pcm guide
aptllm --challenge vocoder-wav-pcm check
aptllm --challenge vocoder-wav-pcm baseline
aptllm --challenge vocoder-wav-pcm compare --base HEAD --dry-run
aptllm --challenge vocoder-wav-pcm compare --base HEAD --repeat 3 --progress
```

## Metric & Correctness Oracle

- **Metric**: Requested heap bytes (`min`) summed across two independent
  deterministic SplitMix64 passes covering `wav_header_frames`, `read_wav`, and
  `Wav::mono` over 11 WAV cases (8/16/24/32-bit PCM, 32-bit float,
  `FORMAT_EXTENSIBLE`, multi-channel mixdown, odd-length `LIST` padding, and a
  cut-off recording). Asserts zero leaked live bytes after dropping each
  decoded buffer.
- **Oracle**: Bit-exact (`f32::to_bits`) golden sample arrays for every format
  and mono mixdown, exact `(frames, sample_rate)` header pre-check parity,
  `write_wav_pcm16` round-trip parity, and rejection of non-RIFF, wrong form
  type, missing/short chunks, zero rate/channels, unsupported tags/bit-depths,
  and declared `u32::MAX` lengths.

## Optimization Ideas

- Truncate `data` to whole frames *before* decoding and allocating `samples`
  instead of decoding trailing incomplete-frame samples and calling
  `samples.truncate(whole)`.
- Allocate `Vec::with_capacity(whole)` (or use `collect` on an exact-size
  slice iterator over `data[..whole_bytes]`) so `read_wav` never over-allocates
  or reallocates.
- Decode directly into the output `Vec<f32>` in tight typed loops with
  precomputed reciprocal multipliers (`1.0 / 32768.0`, etc.) while keeping
  bit-exact parity (`f32::to_bits`).
- Pre-reserve exact frame count in `Wav::mono` (or check if callers can reuse a
  caller-provided buffer while keeping the existing public signature intact).
