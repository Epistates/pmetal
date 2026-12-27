# Sequence packing planner

`crates/pmetal-data/src/pack_plan.rs` provides the pure-`std` bin-packing
planner (`plan_greedy`, `plan_first_fit`, `plan_best_fit`, `plan_bins`) and
cumulative offset builder (`cu_seqlens`) used to pack variable-length training
sequences into rows without depending on runtime or tensor crates.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/data-pack-plan/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge data-pack-plan guide
aptllm --challenge data-pack-plan check
aptllm --challenge data-pack-plan baseline
aptllm --challenge data-pack-plan compare --base HEAD --dry-run
aptllm --challenge data-pack-plan compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `plan_bins` (Greedy, FFD, BFD),
  bimodal overflow packing up to `cap`, direct `plan_greedy` / `plan_first_fit`
  / `plan_best_fit` calls, and `cu_seqlens` (with and without trailing padding)
  over two independent deterministic SplitMix64 passes.
- **Anti-cheat**: Asserts zero net live-byte delta after dropping outputs, uses
  `std::hint::black_box`, runs two independent passes, and validates boundary
  error paths (`InvalidMaxLength`, `InvalidMaxSeqLength`, `OffsetOverflow`).
- **Oracle**: An independent linear-scan reference oracle verifies exact bin
  assignments, zero drops beyond `min_length.max(1)`, exact `truncated` and
  `dropped` counts, bin sums `<= width` (ordinary) and `<= cap` (overflow), and
  exact `cu_seqlens` offsets.

## Optimization ideas

- Avoid allocating a separate `Vec<u32>` per bin during planning by building a
  CSR/flat storage layout or counting bin sizes before materializing `PackedBin`.
- Replace `BTreeSet<(usize, usize)>` in `plan_best_fit` with a flat segment
  tree or indexed bucket structure to cut node allocations.
- Grow `FirstFitTree` in place via `resize` / tighter initial capacity instead
  of `std::mem::take` + fresh `vec!`.
- Keep `cargo test -p pmetal-data --lib` green after edits.
