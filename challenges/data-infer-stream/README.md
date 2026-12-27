# Inference stream parser

`InferStream` in `crates/pmetal-data/src/infer_stream.rs` incrementally parses
`pmetal infer` output into banner, generated text (preserving `[thinking]` /
`[answer]` labels), and the `---` statistics footer.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/data-infer-stream/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge data-infer-stream guide
aptllm --challenge data-infer-stream check
aptllm --challenge data-infer-stream baseline
aptllm --challenge data-infer-stream compare --base HEAD --dry-run
aptllm --challenge data-infer-stream compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better) across
  `InferStream::new`/`default`, `push`, `finish`, and `stats` over two
  independent deterministic SplitMix64 rounds of 1..19B (plus 1B fixed) UTF-8
  chunks spanning long banners, thinking/answer labels, Unicode, dashes, empty
  replies, truncated streams, and full/fallback footers.
- **Shim**: `probe.rs` supplies an exact 2-const `mod stream_format` shim
  (`THINKING_LABEL`, `ANSWER_LABEL`) matching
  `crates/pmetal-data/src/stream_format.rs` without pulling in tokenizer or
  tracing dependencies.
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc` and full
  `realloc` sizes, asserts zero net live-byte delta after dropping each stream,
  uses `std::hint::black_box`, and runs two independent deterministic seeds.
- **Oracle**: An independent whole-buffer reference parser checks mid-stream
  monotonic prefix safety (never leaking banners or partial footer markers),
  `push() == text()`, exact final text, `is_complete()`, `GenerationStats`,
  `split_reasoning`, and `split_reasoning_streaming` at every char boundary.
