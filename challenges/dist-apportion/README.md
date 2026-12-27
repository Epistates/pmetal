# Distributed largest-remainder apportionment

`crates/pmetal-distributed/src/apportion.rs` splits indivisible layers and
experts across heterogeneous Macs in proportion to node weights using exact
`u128` largest-remainder arithmetic. Optimize requested heap bytes while
preserving exact sums, zero-weight handling, all-zero even splits, and
lower-index tie-breaking.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/dist-apportion/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge dist-apportion guide
aptllm --challenge dist-apportion check
aptllm --challenge dist-apportion baseline
aptllm --challenge dist-apportion compare --base HEAD --dry-run
aptllm --challenge dist-apportion compare --base HEAD --repeat 3 --progress
```

## Metric & Correctness Oracle

- **Metric**: Requested heap bytes (`min`) summed across two independent
  deterministic SplitMix64 passes of `largest_remainder`. The single-threaded
  global allocator counts every `alloc` and full requested `realloc` size and
  verifies zero leaked live bytes after each returned `Vec` is dropped.
- **Oracle**: An independent exact `u128` selection oracle in `probe.rs` checks
  every output across empty weights, zero totals, all-zero weights, mixed zeros,
  exact ties, `u64::MAX`-scale weights, and 480 randomized vectors of lengths
  `1..=128`.

## Optimization Ideas

- Handle `leftover == 0` immediately without allocating `remainders` or `order`.
- Handle the `all_zero` case in closed form (`q = total / n`, `r = total % n`,
  first `r` entries get `q + 1`) with only the returned `parts` vector.
- Replace the two extra heap allocations (`remainders: Vec<u128>` and
  `order: Vec<usize>`) with a small stack buffer for common cluster sizes
  (`n <= 32` or `n <= 64`) or maintain only a top-`leftover` selection when
  `leftover` is small.
- Avoid `Vec::with_capacity` + `sort_by` allocations when `n == 1` or when
  `leftover == 1` (single linear scan).
