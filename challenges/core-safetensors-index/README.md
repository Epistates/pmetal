# Parse, validate and format safetensors shard indexes with less allocation

Edit [the safetensors shard index module](../../crates/pmetal-core/src/safetensors_index.rs).
It parses `model.safetensors.index.json`, refuses unsafe shard paths, lists
deduplicated shards in name order, looks up shards by tensor name, formats
pretty-printed JSON, writes indexes atomically, and exposes the safetensors
dtype bit-width table.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py core-safetensors-index
```

The module uses `serde_json` and `thiserror::Error`, which the offline checker
cannot fetch. [`serde_json_shim.rs`](serde_json_shim.rs) and
[`thiserror_shim.rs`](thiserror_shim.rs) are small std-only stand-ins built by
`check.py` with `rustc`, then linked via `--extern` when compiling the probe
against the unmodified module. Leave the shims, probe and checker unchanged.

The score counts requested heap bytes, including the full requested size of
each reallocation, across calls to `ShardIndex::parse`, `shards`, `shard_of`,
`to_json`, `new`, `write` (escaping-shard rejection), `is_safe_relative_path`,
and `dtype_bits`. Lower is better. Two independent passes, each with a
different deterministic PRNG stream, cover:

- Tiny, small, layered mid-size, single-shard, and multi-thousand-tensor
  `weight_map` documents in compact, pretty, and messy (shuffled keys,
  equivalent escapes, surrogate pairs, stale duplicate keys, extra metadata)
  styles.
- Hand-written valid and malformed JSON cases, strict prefix truncation,
  trailing garbage, deep nesting, duplicate keys, non-string shards, and
  missing `weight_map`.
- Path traversal checks covering `..`, `.`, empty/double/leading/trailing
  slashes, `/abs`, `\`, `\0`, `C:\x`, and valid relative names (`C:` and
  `C:/x` are accepted by the current `/`-separated rule because they contain
  no `\`, `\0`, empty, `.`, or `..` segments; `C:\x` is rejected).
- `to_json()` byte-for-byte parity against an independent JSON pretty-printer
  oracle and `to_json()` -> `parse()` round trips.
- Exact `dtype_bits` table checks and an unmeasured drop-guarded temporary
  directory round-trip verifying atomic `write()` / `read()`.
- Zero net live-byte delta assertion after releasing outputs in each pass.

Preserve the exact JSON output, path rejection rules, error variants and
messages (including `IndexError::Json`'s `source()`), dtype widths, atomic
write behavior, and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-core --lib safetensors_index`.
