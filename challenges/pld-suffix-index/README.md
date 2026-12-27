# PLD suffix index

`crates/pmetal-models/src/pld_index.rs` implements the pure-`std` Prompt
Lookup Decoding (PLD) components: `IndexedSuffixDrafter`,
`PromptLookupDrafter`, `prompt_3gram_repetition_score`,
`should_enable_pld_for_prompt`, and `PldBackoff`.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/pld-suffix-index/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge pld-suffix-index guide
aptllm --challenge pld-suffix-index check
aptllm --challenge pld-suffix-index baseline
aptllm --challenge pld-suffix-index compare --base HEAD --dry-run
aptllm --challenge pld-suffix-index compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `IndexedSuffixDrafter` (code, doc,
  RAG, and novel token streams, ring wrap-around, and `min_corroborations` = 1
  and 2), `prompt_3gram_repetition_score`, `should_enable_pld_for_prompt`,
  `PromptLookupDrafter::draft`, and `PldBackoff` over two independent
  deterministic SplitMix64 passes.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping instances,
  uses `std::hint::black_box`, runs two independent passes, and verifies
  corroboration, longest-width precedence (`10 > 5 > 4 > 3`), wrap-around
  eviction, all-same-token handling, and backoff bounds (`2..=256`).
- **Oracle**: An independent `VecDeque` linear-scan suffix-match oracle and
  sort-based 3-gram repetition oracle assert exact equality on every draft,
  matched width, repetition score, gating decision, and backoff state.

## Optimization ideas

- Replace per-width `HashMap<u64, u64>` in `IndexedSuffixDrafter` with a
  fixed-size open-addressed table keyed by hash + generation or bounded Robin
  Hood slots to eliminate dynamic rehashing and `retain` churn.
- Pre-reserve or reuse draft output buffers / avoid allocating an intermediate
  `Vec` when no match exists (already `None`), and keep `u32` ring offsets
  compact.
- Replace `HashSet<[u32; 3]>` in `prompt_3gram_repetition_score` with a compact
  open-addressed table sized for the prompt length or a packed `u128` hash set.
- Keep `cargo test -p pmetal-models --lib` green after edits.
