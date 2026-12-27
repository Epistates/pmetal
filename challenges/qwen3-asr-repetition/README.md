# Qwen3-ASR repetition cleanup

PMetal post-processes ASR transcripts in
`crates/pmetal-speech/src/stt/qwen3_asr/repetition.rs` to collapse stuck loops
(character runs longer than 20 and patterns of 1–20 chars repeated at least 20
times). Optimize heap allocations while matching the reference behavior on
ASCII, CJK, emoji, boundary cases, and multi-block transcripts.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/qwen3-asr-repetition/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge qwen3-asr-repetition guide
aptllm --challenge qwen3-asr-repetition check
aptllm --challenge qwen3-asr-repetition baseline
aptllm --challenge qwen3-asr-repetition compare --base HEAD --dry-run
aptllm --challenge qwen3-asr-repetition compare --base HEAD --repeat 3 --progress
```

## Metric & Correctness Oracle

- **Metric**: Requested heap bytes (`min`) summed across two independent
  deterministic SplitMix64 passes inside `fix_repetitions`. The single-threaded
  global allocator counts every `alloc` and full requested `realloc` size and
  verifies zero leaked live bytes after each return value is dropped.
- **Oracle**: An independent two-stage reference implementation in `probe.rs`
  validates exact equality on:
  - Single-char run boundaries (20 preserved, 21+ collapsed)
  - Pattern repeat boundaries (`k` in `1..=20`, 19 preserved, 20+ collapsed;
    `k = 21` preserved)
  - Stage-1 collapse interaction with stage-2 pattern scanning
  - Multi-byte Unicode (CJK, accented Latin, emoji)
  - Many distinct repeat blocks in a single transcript (catches recursive
    `Vec::with_capacity` storms)

## Optimization Ideas

- Avoid collecting into intermediate `Vec<char>` buffers when no loop exists:
  a zero-copy fast path can return `text.to_owned()` if no run/pattern repeats.
- Operate directly on UTF-8 bytes or reuse a single scratch buffer between
  stage 1 and stage 2 instead of allocating three separate `Vec`/`String`
  buffers (`chars`, `stage1`, `stage2`).
- Shrink/skip worst-case preallocation when collapsing shrinks the output, or
  stream directly into the output `String` in stage 2.
- Pre-filter candidate pattern lengths using a cheap byte/char equality check
  before scanning all 20 repetitions.
