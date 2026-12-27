# Wrap and slice TUI logs with less allocation

Edit [the pure-std log buffer](../../crates/pmetal/src/tui/widgets/log_wrap.rs).
It stores a bounded ring of log entries, wraps lines by terminal column width
(including wide CJK/emoji and zero-width combining/control characters), keeps
the reader anchored when scrolled back as new output arrives, and slices the
visible tail without wrapping the entire log.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py tui-log-wrap
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe runs two independent rounds
covering ASCII, CJK wide characters, fullwidth/Hangul/emoji, combining marks,
control characters, empty lines, width `0`/`1`/narrow/wide boundaries,
scroll-back anchoring during live pushes, clamping at the start of the log,
cap eviction, `stderr` flags, and tail slicing on 5,000-line logs. It checks
every result against an independent oracle and asserts zero net live-byte
delta.

Preserve exact wrap boundaries, scroll-back anchoring, cap eviction counts,
`stderr` flags, tail ordering, and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal --features dashboard`.
