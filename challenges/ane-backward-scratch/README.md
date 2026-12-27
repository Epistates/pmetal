# ANE backward scratch pool

`BackwardScratch` in `crates/pmetal-metal/src/ane/scratch.rs` pre-allocates a
single contiguous `f32` scratch pool for backward-pass CPU operations and
carves it into 13 named regions via zero-cost `ScratchId` handles.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/ane-backward-scratch/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge ane-backward-scratch guide
aptllm --challenge ane-backward-scratch check
aptllm --challenge ane-backward-scratch baseline
aptllm --challenge ane-backward-scratch compare --base HEAD --dry-run
aptllm --challenge ane-backward-scratch compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Total `BackwardScratch::size_bytes()` plus requested heap bytes
  (`min`, lower is better) across `backward_scratch_entries`,
  `backward_scratch_ids`, and `BackwardScratch::build` over two independent
  rounds of realistic GQA/MHA transformer geometries (6 configurations total).
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc` and full
  `realloc` sizes, asserts zero net live-byte delta after dropping each pool,
  enforces zero heap allocations during hot-path `get_and_mut` and
  `get2_and_mut` borrows, and uses `std::hint::black_box`.
- **Oracle**: Verifies tight single-buffer contiguity, alignment, pairwise
  non-overlap across all 13 `BackwardScratchIds`, bit-exact overwrite
  independence, all `get_and_mut`/`get2_and_mut` ordering combinations, and
  `read == write` / unknown-region panic guards via `std::panic::catch_unwind`
  outside the measured allocation window.
