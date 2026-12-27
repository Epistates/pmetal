# Split ASR words and repair timestamps with less allocation

Edit [the word splitter](../../crates/pmetal-speech/src/stt/qwen3_asr/word_split.rs).
It splits multilingual transcripts into the words Qwen3-ForcedAligner times
(keeping hyphens and apostrophes inside words, splitting at whitespace and
en/em/horizontal-bar dashes, separating every CJK ideograph, and stripping outer
punctuation) and repairs non-monotonic millisecond timestamps.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 -I -B challenges/run.py speech-word-split
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe builds its inputs and expected
oracle outputs before counting. It checks that live bytes return to their
starting value after each pass, runs two independent seeded passes, and wraps
inputs in `std::hint::black_box`.

Try reducing intermediate allocations in `extract_kept`, `words`, and
`fix_timestamps`. Preserve exact written spans (including inner punctuation
like `state-of-the-art` and `3.14`), aligner-read text (letters, digits, and
apostrophes), CJK ideograph splitting (including Extension B and compatibility
ideographs), en/em/horizontal-bar dash separation, longest non-decreasing
subsequence tie-breaking (earliest-ending run stands), nearest-neighbour fills
for gaps of 1 or 2 (left on tie), and linear interpolation truncated to `i64`
for gaps of 3 or more.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-speech`.
