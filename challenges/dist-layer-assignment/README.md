# Distributed layer assignment DP

`crates/pmetal-distributed/src/layer_assignment.rs` partitions decoder layers
across heterogeneous pipeline-parallel nodes using exact `O(N L^2)` dynamic
programming under per-node RAM limits (including embedding and output-head
overhead) to minimize the slowest stage time, breaking ties by evenness.

This challenge uses the external [`@aptllm/cli`](https://github.com/aptllm/aptllm-cli#install)
tool with zero AptLLM dependencies in any PMetal manifest.

## Standalone Check

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
No models, network, GPU, account, or Cargo build required:

```sh
python3 -I -B challenges/dist-layer-assignment/check.py
```

## AptLLM Workflow

```sh
aptllm --challenge dist-layer-assignment guide
aptllm --challenge dist-layer-assignment check
aptllm --challenge dist-layer-assignment baseline
aptllm --challenge dist-layer-assignment compare --base HEAD --dry-run
aptllm --challenge dist-layer-assignment compare --base HEAD --repeat 3 --progress
```

## Metric & Correctness Oracle

- **Metric**: Requested heap bytes (`min`) summed across two independent
  deterministic SplitMix64 passes of 20 heterogeneous cluster DP instances
  (`L = 4..80`, `N = 1..8`). Counts every `alloc` and full requested `realloc`
  size and asserts zero leaked live bytes after dropping each result.
- **Oracle**:
  - Exhaustive brute-force partition oracle for all small instances
    (`L <= 12`, `N <= 4`).
  - Independent flat-buffer DP oracle for larger instances (`L = 16..80`,
    `N = 2..8`), verifying contiguous non-empty coverage, exact `u128` RAM
    limits, optimal slowest-stage time, and sum-of-squares tie-breaking.
  - Edge-case rejection checks covering `u128` overflow traps, invalid costs
    and speeds, infeasible RAM, `assign_layers_proportional`, and
    `best_ring_order`.

## Optimization Ideas

- Flatten `best: Vec<Vec<Option<(Score, usize)>>>` into a single contiguous
  `Vec` (or two rolling rows if storing split indices in a compact `Vec<u16>`
  backpointer table) instead of `N` separate inner `Vec` allocations.
- Replace `Option<(Score, usize)>` (24+ bytes with padding) with compact parallel
  arrays (`f64::INFINITY` sentinel for unreachable states and `u32`/`u16` split
  backpointers) to shrink the DP table drastically.
- Skip allocating `p_cost` when `layer_cost` is `None` (cost is just
  `(to - from) as f64`), and avoid `u128` prefix-sum heap allocation for small
  `L` via stack storage or inline checks.
- Pre-compute exact feasible `[min_k, max_k]` bounds per `(s, l)` to avoid
  scanning unreachable states.
