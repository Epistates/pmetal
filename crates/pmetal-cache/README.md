# pmetal-cache

Manage decoder state across generation steps and requests. This crate implements attention KV caches, recurrent state, prompt prefix reuse, and state tracking for speculative decoding.

## Overview

`pmetal-runtime` owns the arrays, the ops and the fused kernels. This crate
holds the state a decoder carries from one step to the next: the key-value
caches of attention layers, the recurrent state of linear-attention and Mamba
layers, the reuse of a shared prompt prefix across requests, and what a target
model records for speculative decoding.

`pmetal-models`, `pmetal-lora`, `pmetal-trainer`, `pmetal-serve`, `pmetal-music`,
`pmetal-speech`, and `pmetal-ffi` (with `native`) build their decode paths on it.

## Features

- **KV cache**: standard, sliding-window, rotating (with attention sinks), affine-quantized, asymmetric-quantized, TurboQuant, and recurrent-state caches
- **Quantized continuous batching**: `FusedBatchKVCache` supports `Standard`, `Quantized`, `AsymmetricQuantized`, and `TurboQuant` (`fused_turbo`) uniform full-history caches
- **Prefix cache & SSD integrity**: in-memory prefix reuse, block-paged RAM+SSD caching (`paged_prefix`), SSD spill (`prefix_disk`), and sparse KV offload (`sparse_kv_store`) with rolling SHA-256 block chains, config fingerprinting, and atomic manifest writes
- **Speculative decoding state**: hidden states a draft model reads and recurrent-layer inputs a rollback replays

## Installation

```toml
[dependencies]
pmetal-cache = "0.14"
```

## Usage

```rust
use pmetal_cache::{KVCache, KVCacheConfig};
use pmetal_runtime::compat::{Dtype, ops};

// Two layers, room for 128 tokens, 4 KV heads of 64 channels.
let mut cache = KVCache::new(KVCacheConfig::new(2, 128, 4, 64));

// Keys and values are [batch, kv_heads, seq, head_dim]; a layer appends its
// new tokens and gets back everything cached so far.
let keys = ops::zeros(&[1, 4, 10, 64], Dtype::Float32);
let values = ops::zeros(&[1, 4, 10, 64], Dtype::Float32);
let (k, v) = cache.update_and_fetch(0, &keys, &values).unwrap();
assert_eq!((k.dim(2), v.dim(2)), (10, 10));
assert_eq!(cache.seq_len(), 10);

// Speculative decoding gives back the tokens the target rejected, and a
// fork shares the arrays with an independent copy (prefix reuse).
let fork = cache.fork();
cache.rollback(4);
assert_eq!(cache.seq_len(), 6);
assert_eq!(fork.seq_len(), 10);
```

### Asymmetric quantized KV cache and prefix reuse

```rust
use pmetal_cache::{KVCache, KVCacheConfig, PrefixCache};
use pmetal_runtime::compat::{Dtype, ops};

// 4-bit keys, 2-bit values with group size 64.
let kv_cfg = KVCacheConfig::new(1, 64, 2, 64).with_asymmetric_quantized(4, 2, 64);
let mut qcache = KVCache::new(kv_cfg.clone());
let k = ops::zeros(&[1, 2, 4, 64], Dtype::Float32);
let v = ops::zeros(&[1, 2, 4, 64], Dtype::Float32);
let _ = qcache.update_and_fetch(0, &k, &v).unwrap();

// Store a prompt prefix and match a later continuation that shares its leading tokens.
let mut prefixes = PrefixCache::new(16, 64 * 1024 * 1024);
prefixes.insert(&[10, 20, 30, 40], &qcache);
let hit = prefixes.find_longest_prefix(&[10, 20, 30, 99], &kv_cfg).unwrap().unwrap();
assert_eq!(hit.prefix_len, 3);
assert_eq!(hit.restored_cache.seq_len(), 3);
```

## Modules

| Module | Description |
|--------|-------------|
| `kv_cache` | Key-value caches for inference (incl. `FusedBatchKVCache` and `fused_turbo`) |
| `paged_kv` | Global exact-LRU KV block pool (`GlobalKvBlockPool`) and layer cache planner |
| `paged_prefix` | Unified block-paged RAM + SSD prefix cache with rolling SHA-256 block chains and atomic manifests |
| `prefix_cache` | Prompt-prefix reuse |
| `prefix_disk` | SSD-backed spill and reload tier for `PrefixCache` |
| `sparse_kv_store` | 16 KiB page-aligned SSD sparse KV offload store |
| `speculative` | `SpecCapture`, the state a target's forward pass records for speculative decoding |
| `test_utils` | Parity and numerical-comparison helpers for tests (behind the `test-utils` feature) |

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `test-utils` | no | The `test_utils` module, for parity tests in downstream crates |

## Requirements

- Rust 1.95 or later
- Apple Silicon Mac: the caches hold `pmetal-runtime` arrays

## License

MIT OR Apache-2.0
