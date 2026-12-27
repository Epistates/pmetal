# Paged KV block pool

`GlobalKvBlockPool` in `crates/pmetal-cache/src/paged_kv.rs` manages the global
exact-LRU KV block pool shared across offloaded layers and concurrent request
histories, including 256-slot cold-to-hot LRU chunks, pinning, and generation-
stamped history invalidation.

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/paged-kv-pool/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge paged-kv-pool guide
aptllm --challenge paged-kv-pool check
aptllm --challenge paged-kv-pool baseline
aptllm --challenge paged-kv-pool compare --base HEAD --dry-run
aptllm --challenge paged-kv-pool compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Metric**: Requested heap bytes (`min`, lower is better). Counts every
  `alloc` and full `realloc` size across `GlobalKvBlockPool::new`,
  `plan_layer`, `insert_or_touch`, `pin_block`, `unpin_block`, `free_history`,
  and `install_warmup_blocks` over two independent SplitMix64 passes (`cap=64`
  high-churn compaction and `cap=300` multi-chunk skewed access).
- **Anti-cheat**: Asserts zero net live-byte delta after dropping the pool
  (defeats `Box::leak`/static caches), uses `std::hint::black_box`, and runs two
  independent deterministic seeds.
- **Oracle**: An independent exact-LRU reference model verifies slot bounds,
  zero aliasing, hit-slot stability, deduplicated `slot_map` order, exact LRU
  eviction order, pin/unpin semantics, `PoolExhausted`, lazy `free_history`
  invalidation, and `install_warmup_blocks` results.

## Optimization ideas

- Reuse scratch buffers on `GlobalKvBlockPool` (dedup set, `resolved`,
  `protected`, and `deferred_protected`) across `plan_layer` and
  `install_warmup_blocks` calls instead of allocating fresh `Vec`/`HashSet`
  instances per layer step.
- Replace per-history `HashSet<PoolSlotId>` in `pinned_by_history` with a small
  intrusive slot list or flat `Vec` index.
- Compact `LruChunk` descriptors in place or recycle chunk buffers instead of
  allocating a brand new `Vec<LruChunk>` on every compaction.
- Pre-size or replace `key_to_slot` growth churn while preserving exact-LRU
  semantics and `free_history` reclamation guarantees.
- Keep `cargo test -p pmetal-cache --lib` green after edits.
