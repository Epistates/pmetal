# Reasoning splitter state machine

`ReasoningSplitter` in `crates/pmetal-data/src/reasoning_state.rs` is the
pure-`std` per-token state machine that sorts generated tokens into
`Route::Reasoning`, `Route::Answer`, or `Route::Markup` across Qwen 3 /
DeepSeek R1 / Magistral (`<think>` / `[THINK]`), Gemma 4 (`<|channel>`),
Harmony / gpt-oss (`<|channel|>`), Inkling 2 (`<|message_model|>` /
`<|content_*|>`), and Muse Glimmer recipient headers. Tokenizer resolution
stays in `crates/pmetal-data/src/stream_format.rs`, which re-exports
`ReasoningSplitter` and `Route` with unchanged public paths and behavior.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/data-reasoning-stream/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge data-reasoning-stream guide
aptllm --challenge data-reasoning-stream check
aptllm --challenge data-reasoning-stream baseline
aptllm --challenge data-reasoning-stream compare --base HEAD --dry-run
aptllm --challenge data-reasoning-stream compare --base HEAD --repeat 3 --progress
```

## Metrics & oracle

- **Metrics**:
  - `alloc_bytes` (`min`, weight `1`, scale `1000`): requested heap bytes
    across `Glimmer::new`, `ReasoningSplitter::from_markers`, `prime`, and
    `route` over two consecutive independent deterministic passes (24
    hand-checked literal cases plus 160 SplitMix64-generated scenarios across
    8 regimes per pass).
  - `ir_work_units` (`min`, weight `1`, scale `200`): reachable LLVM IR work
    units emitted from a temporary `wrapper.rs` exposing
    `#[unsafe(no_mangle)] extern "C"` entrypoints for `route` and `prime`.
- **Guards**: `check.py` forbids `unsafe`, `#[global_allocator]`,
  `extern crate`, `include!`, inline assembly, `#[path]`, `std` I/O / process
  modules, `thread_local!`, and `static mut` in `reasoning_state.rs`.
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc`,
  `alloc_zeroed`, and full `realloc` sizes, asserts zero net live-byte delta
  after dropping each splitter, wraps inputs and outputs in
  `std::hint::black_box`, runs two independent deterministic seeds with
  distinct fingerprints, checks literal-case byte stability between passes,
  and verifies exact seed replay.
- **Oracle**: An independent reference router written against classified token
  kinds verifies every token's `Route` plus `in_reasoning()`,
  `awaiting_recipient()`, and `recipient_message_end()` after `prime` and
  after every routed token (including mid-stream clones) across all five
  model families, mixed vocabularies, multi-turn resets, prompt priming,
  malformed/oversized headers, and marker-less tokenizers. Literal expected
  route strings pin the reference itself to hand-checked cases.
