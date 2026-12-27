# ZeRO flat parameter layout

`ZeroLayout` in `crates/pmetal-distributed/src/zero/layout.rs` lays model
parameters end-to-end in canonical name order, partitions the flat `f32` vector
across ranks with `chunk_range`, and handles `flatten`/`unflatten` round-trips.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/dist-zero-layout/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge dist-zero-layout guide
aptllm --challenge dist-zero-layout check
aptllm --challenge dist-zero-layout baseline
aptllm --challenge dist-zero-layout compare --base HEAD --dry-run
aptllm --challenge dist-zero-layout compare --base HEAD --repeat 3 --progress
```

## Metric & Correctness Oracle

- **Metric**: Requested heap bytes (`min`) summed across two independent
  deterministic SplitMix64 passes covering `ZeroLayout::new`, `owner_of`,
  `flatten`, and `unflatten` for 1,000 shuffled parameters across 8 ranks.
  Counts every `alloc` and full requested `realloc` size and verifies zero
  leaked live bytes after each rank's layout and buffers drop.
- **Oracle**: An independent sorted-range bijection oracle verifies exact
  canonical ordering, contiguous chunk coverage, `O(1)` inverse `owner_of`,
  bit-exact `flatten`/`unflatten` round-trips, and rejection of invalid
  ranks/worlds, duplicate names, missing parameters, and length mismatches.

## Optimization Ideas

- Replace `owner_of`'s linear scan over `0..world_size` with the closed-form
  `O(1)` inverse of `chunk_range`.
- Use binary search (`partition_point` / `binary_search_by`) in `range_of`
  since `entries` is already sorted by name.
- Pre-size the `HashMap` returned by `unflatten` with
  `HashMap::with_capacity(self.entries.len())` instead of growing repeatedly
  inside `.collect()`.
- Reduce intermediate sorting allocations in `ZeroLayout::new` or store
  parameter names in a single packed `String` arena with byte offsets (keeping
  the public `entries(&self) -> &[(String, Range<usize>)]` API intact).
