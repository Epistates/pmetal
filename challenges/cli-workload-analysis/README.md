# Summarize workload benchmark lengths with less allocation

Edit [the pure-std workload math](../../crates/pmetal/src/commands/bench/workload_math.rs).
`pmetal bench workload` samples a corpus, tokenizes it, and uses these helpers
to pick sequence-length caps and to report prompt-length order statistics
(median, p95, max, truncated share), automatic-context labels, and throughput
statistics (`tok_per_sec`, `ms_per_token`, `mean`, `median`, `max_abs_diff`).
`workload_analysis.rs` delegates to it.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py cli-workload-analysis
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe runs two independent rounds over
`length_stats` (280 PRNG-driven length sets per round: tie-heavy, constant,
sorted, reverse-sorted, cap-boundary, log-uniform to 1M tokens and `usize::MAX`
extremes, with caps at, below and above every edge), the auto-cap and label
helpers (including `usize::MAX` window and decode-step saturation), and the
float helpers on NaN-free, infinite, denormal, signed-zero and cancelling
inputs. Every result is checked against an independent oracle (a histogram
order-statistic walk and sequential float folds), bit-exact for `truncated_pct`,
and the probe asserts zero net live-byte delta after the outputs are dropped.

Preserve the public signatures, exact outputs (including `p95 = ceil(0.95 n) -
1`, the `32..=1024` and `64..=2048` clamps, the label texts, and `median`
sorting the slice it is given), and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal bench::tests`.
