# Qwen3 ASR audio chunking

`crates/pmetal-speech/src/stt/qwen3_asr/chunks.rs` splits long recordings at
the quietest sample inside the quietest 100 ms window near each chunk limit,
pads short split chunks, normalizes peaks, and merges chunk transcripts and
languages.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/qwen3-asr-chunks/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge qwen3-asr-chunks guide
aptllm --challenge qwen3-asr-chunks check
aptllm --challenge qwen3-asr-chunks baseline
aptllm --challenge qwen3-asr-chunks compare --base HEAD --dry-run
aptllm --challenge qwen3-asr-chunks compare --base HEAD --repeat 3 --progress
```

> **Note on base `0614182d`**: That earlier revision allocated `O(range.len())`
> bytes in `quietest` and used running subtraction (`sum += new - old`), so it
> fails the `1e10` spike cancellation and `NaN`/`Inf` poisoning oracle in
> `probe.rs` (expected fail-vs-pass safety catch). Compare future commits
> against a revision that already includes the spike-safe `SlidingLoudness` fix
> to get numeric before/after byte deltas.

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `split`, `quietest` (including a
  5-second, 16 kHz window of 80,000 samples), `chunk_samples`, `normalized`,
  `join`, and `merge_languages` over two independent SplitMix64 passes.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping outputs, uses
  `std::hint::black_box`, and runs two independent seeds/sample rates.
- **Oracle**: An independent exact-window reference (zero subtractions,
  explicit non-finite count) verifies exact chunk boundaries, quietest sample
  selection, `1e10` spike immunity, `NaN`/`Inf` poisoning immunity, normalized
  clamping, padding, CJK-aware transcript joining, and language deduplication.

## Optimization ideas

- In `SlidingLoudness`, store `f64` values separately from non-finite tracking
  (e.g., store a ring of `f64` or sparse non-finite indices) to halve element
  size from `(usize, f64)` (16 bytes) to 8 bytes on finite audio.
- Use a single circular buffer of length `window` plus lazy block aggregation
  (`O(sqrt(window))` summary blocks) instead of two `Vec` stacks of length
  `window`, cutting peak bytes by >8x while staying subtraction-free and `O(n)`.
- Pre-compute exact capacity in `join` (sum of trimmed chunk lengths plus at
  most `chunks.len() - 1` spaces) and `merge_languages` to eliminate `String`/
  `Vec` growth reallocations.
- Reuse scratch storage in `split` when searching multiple chunk boundaries.
- Keep `cargo test -p pmetal-speech --lib` green after edits.
