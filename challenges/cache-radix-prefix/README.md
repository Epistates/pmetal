# Prefix radix index

`RadixNode<T>` in `crates/pmetal-cache/src/radix_index.rs` is the pure-`std`
compressed Patricia radix tree shared by the RAM (`prefix_cache`) and SSD
(`prefix_disk`) prefix-cache tiers. It stores a `Vec<T>` of entry IDs per
terminal node (so identical token sequences under distinct model, adapter, or
KV fingerprints coexist) and maintains a subtree `prefix_eligible_count` so
partial-prefix candidate search can skip ineligible subtrees.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/cache-radix-prefix/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge cache-radix-prefix guide
aptllm --challenge cache-radix-prefix check
aptllm --challenge cache-radix-prefix baseline
aptllm --challenge cache-radix-prefix compare --base HEAD --dry-run
aptllm --challenge cache-radix-prefix compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Criteria**:
  - `alloc_bytes` (`min`, weight `1`, scale `50000`): total requested heap bytes
    across `RadixNode::insert`, `remove`, `entries_at`, and `find_candidates`
    (counted across two consecutive independent passes per seed).
  - `live_bytes_leak` (`min`, weight `0`, max `0`): net live-byte delta after
    dropping all radix trees; must be exactly `0` on every seed.
- **Seeds**: `[3, 17, 41, 73]`, driving a deterministic SplitMix64 multi-tenant
  workload with shared headers/system prompts, edge splits, cascading merges,
  duplicate-token fingerprints, empty sequences, full-range `u32` tokens, long
  documents, stateless and multi-mark recurrent entries, bogus removals, full
  drain + regrowth, and two interleaved instances sharing the same ID space.
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc`,
  `alloc_zeroed`, and full `realloc` sizes, asserts zero net live-byte delta
  after dropping each pass, uses `std::hint::black_box`, warms up `std`'s
  per-thread HashMap hasher state before measuring, and checks that two
  consecutive independent passes produce identical checksums.
- **Oracle**: An independent flat-vector brute-force oracle checks every
  `entries_at`, `remove`, `find_candidates` result set and `(usable desc,
  stored_len asc)` ordering, plus `common_prefix`.
