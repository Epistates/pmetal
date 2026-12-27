# Recall index store

`RecallIndex` in `crates/pmetal-serve/src/recall/index.rs` holds the pure-`std`
bounded n-gram -> continuation recall table, its IEEE CRC-32 checksum, and the
self-verifying `PMRC` wire format used by `RecallStore` (`store.rs` retains
atomic `0o600` filesystem I/O and SHA-256 tokenizer artifact hashing).

Run from the repo root with the pinned Rust toolchain and Python 3 installed.
The standalone check needs no models, network, GPU, account, or Cargo build.

```sh
python3 -I -B challenges/serve-recall-store/check.py
```

AptLLM is an **external CLI** with **zero PMetal manifest dependency** (nothing
is added to `Cargo.toml`, `pyproject.toml`, or `pmetal-gui/package.json`).
Install the latest `@aptllm/cli` per
https://github.com/aptllm/aptllm-cli#install, then run:

```sh
aptllm --challenge serve-recall-store guide
aptllm --challenge serve-recall-store check
aptllm --challenge serve-recall-store baseline
aptllm --challenge serve-recall-store compare --base HEAD --dry-run
aptllm --challenge serve-recall-store compare --base HEAD --repeat 3 --progress
```

## Metric & oracle

- **Criteria**: Weighted minimization (`direction: "min"`) across seeds
  `[5, 15, 25, 35]`:
  - `alloc_bytes` (`min`, weight `1`, scale `50000`): requested heap bytes
    across `RecallIndex::new`, `record_ngram`, `observe_tokens`, `draft`,
    `draft_readonly`, `to_bytes`, and `from_bytes` with pre-reserved driver logs.
  - `serialized_bytes` (`min`, weight `1`, scale `10000`): total `PMRC` wire
    bytes across all periodic checkpoints per seed.
  - `accepted_drafts` (`max`, weight `0`, `min: 350`): guard floor on accepted
    speculative draft tokens so optimizations cannot drop draft quality (set to
    the minimum per-seed baseline count).
- **Receipt**: Emits a `pmetal.challenge_receipt.v1` JSON string recording the
  per-seed sample metrics alongside `samples`.
- **Anti-cheat**: Single-threaded `#[global_allocator]` counts `alloc`,
  `alloc_zeroed`, and full `realloc` sizes, asserts zero net live-byte leak per
  regime and per pass, verifies pre-reserved driver logs never grow, uses
  `std::hint::black_box`, runs two consecutive independent passes per seed
  asserting identical metrics, and covers 7 SplitMix64 regimes (boilerplate,
  tight-LRU, edge-normalize, inverted-bounds, zero-entries, disk-bound,
  tiny-disk).
- **Oracle**: An independent `BTreeMap` reference model checks exact
  `RecallEntry` state (`key`, `continuation`, `count`, `last_tick`), draft
  tokens, accepted-draft counts, `record_ngram` return values, shrink-on-load
  eviction, and `RecallConfig::normalized` edge cases. Wire checks verify
  `to_bytes(from_bytes(b)) == b`, `serialized_bytes() == to_bytes().len()`,
  `max_entries`/`max_disk_bytes` caps, tokenizer-hash mismatch rejection,
  oversize rejection, single-bit flips across header/tail/random payload bytes,
  truncation, trailing bytes, and CRC-32 IEEE test vectors against a bitwise
  reference.
