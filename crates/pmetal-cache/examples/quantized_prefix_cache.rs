//! Offline quantized KV cache and radix prefix cache hit + rollback demo.
//!
//! Run with:
//! `cargo run -p pmetal-cache --example quantized_prefix_cache`

use pmetal_cache::{CacheMode, KVCache, KVCacheConfig, PrefixCache};
use pmetal_runtime::compat::{Dtype, ops};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let kv_cfg = KVCacheConfig::new(2, 64, 2, 64)
        .with_dtype(Dtype::Float16)
        .with_mode(CacheMode::Quantized {
            bits: 8,
            group_size: 64,
        });

    let mut cache = KVCache::new(kv_cfg.clone());
    let prompt_tokens = [101u32, 202, 303, 404, 505, 606];
    for pos in 0..prompt_tokens.len() {
        let k = ops::ones(&[1, 2, 1, 64], Dtype::Float16);
        let v = ops::ones(&[1, 2, 1, 64], Dtype::Float16);
        let _ = (
            pos,
            cache.update_and_fetch(0, &k, &v)?,
            cache.update_and_fetch(1, &k, &v)?,
        );
    }
    assert_eq!(cache.total_tokens(), prompt_tokens.len());

    let mut prefix_cache = PrefixCache::new(8, 0).with_model_namespace("demo-q8");
    prefix_cache.insert(&prompt_tokens, &cache);

    // A diverging follow-up prompt shares the first 4 tokens with `prompt_tokens`.
    let incoming = [101u32, 202, 303, 404, 999, 1000];
    let hit = prefix_cache
        .find_longest_prefix(&incoming, &kv_cfg)?
        .expect("expected prefix cache hit on shared leading tokens");

    println!(
        "Prefix cache hit: matched {} / {} incoming tokens; restored rope_offset={}",
        hit.prefix_len,
        incoming.len(),
        hit.restored_cache.rope_offset_for(0)
    );
    assert_eq!(hit.prefix_len, 4);
    assert_eq!(hit.restored_cache.rope_offset_for(0), 4);

    Ok(())
}
