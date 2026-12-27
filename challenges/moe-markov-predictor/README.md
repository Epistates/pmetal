# MoE Markov expert predictor

`crates/pmetal-models/src/expert_markov.rs` implements the pure-`std` bounded
first-order Markov predictor (`MarkovExpertPredictor`) tracking
`layer -> layer + 1` MoE expert co-activation with bounded layers, sources, and
target tables.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/moe-markov-predictor/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge moe-markov-predictor guide
aptllm --challenge moe-markov-predictor check
aptllm --challenge moe-markov-predictor baseline
aptllm --challenge moe-markov-predictor compare --base HEAD --dry-run
aptllm --challenge moe-markov-predictor compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `MarkovExpertPredictor::with_bounds`,
  `record_route`, `predict_next_layer`, and `predict_next_layer_from` over
  multi-layer routing traces combining hot expert clusters, cold churn,
  duplicate IDs, and tight bound evictions across two independent seeds.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping predictors,
  uses `std::hint::black_box`, runs independent passes, and validates empty
  routes, non-consecutive jumps, `usize::MAX` layer overflow safety, 32-expert
  truncation, unseen-source fallback, and decrement-on-full target eviction.
- **Oracle**: An independent `BTreeMap` transition-table oracle verifies exact
  equality on every prediction, tie-break rule (source eviction by smallest
  `(sum, id)`, target eviction by smallest `(count, Reverse(id))`, ranking by
  `(Reverse(score), id)`), `tracked_sources`, `tracked_transitions`, and
  memory bounds.

## Optimization ideas

- Replace triple-nested `HashMap<usize, HashMap<usize, HashMap<usize, u64>>>`
  with flat slot arrays / compact per-layer tables sized from bounds.
- Reuse the deduplication scratch buffer in `record_route` (or stack-allocate
  `[usize; 32]`) and avoid cloning `prev_experts` on every layer transition.
- Avoid allocating a transient `HashMap` + `Vec` on every `predict_next_layer`
  call by maintaining a reusable scratch buffer or small sorted array.
- Keep `cargo test -p pmetal-models --lib` green after edits.
