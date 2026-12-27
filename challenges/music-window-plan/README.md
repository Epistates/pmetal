# Plan streaming music windows without allocation

Edit [the music window planner](../../crates/pmetal-music/src/window_plan.rs).
It tracks frame, sample, and window cursors for overlapping 768-frame DiT
streaming windows at 25 Hz tokens and 48 kHz stereo audio.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py music-window-plan
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe checks that live bytes return to
their starting value after each pass and runs two independent seeded passes.

Preserve the streaming constants, exact seam continuity (`start + overlap ==
previous emitted_frames`), overlap and redo clamping, hold behavior on final vs
non-final windows, decoder context bounds, `window_seed` stepping, and exact
final frame and sample totals across short songs, boundary lengths, long
5-minute songs, `redo` values 12/16/32, and early finishes.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-music`.
