//! Unified KV cache and model memory budget estimation.
//!
//! Consolidates the KV/memory estimators previously duplicated across
//! `dispatcher::stream_load`, `offload_plan`, and `cache_policy`.

use std::path::Path;

use pmetal_cache::kv_cache::KVCacheConfig;

const MIB: u64 = 1024 * 1024;

/// Unified memory budget calculator shared by layer streaming, MoE offload
/// planning, and automatic cache-mode selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Total KV cache bytes required across all active sequences.
    pub kv_bytes: u64,
    /// Optional recurrent / Mamba / GDN state bytes.
    pub recurrent_bytes: u64,
    /// Estimated fixed non-streamable weight bytes.
    pub weight_bytes: u64,
}

impl MemoryBudget {
    /// Total estimated working set (`weight_bytes + kv_bytes + recurrent_bytes`).
    pub fn total_bytes(&self) -> u64 {
        self.weight_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.recurrent_bytes)
    }

    /// Estimate exact KV cache bytes for a [`KVCacheConfig`] across `sequences`
    /// concurrent slots at `context_len`, using the cache's configured element
    /// width (`dtype_bytes`: `2` for BF16/FP16, `4` for FP32, or compressed
    /// footprint when quantized/TurboQuant).
    pub fn kv_bytes_for_config(
        cache: &KVCacheConfig,
        context_len: usize,
        sequences: usize,
        dtype_bytes: u64,
    ) -> Option<u64> {
        // When `cache` already carries the target max_seq_len and matching
        // element width, delegate straight to `pmetal_cache`'s canonical estimator.
        if cache.dtype.size_in_bytes() as u64 == dtype_bytes
            && cache.max_seq_len == context_len
            && cache.num_layers > 0
            && sequences == 1
        {
            return Some(cache.peak_memory_footprint() as u64);
        }
        let mut total = 0u64;
        for i in 0..cache.num_layers {
            let (heads, k, v) = cache.layer_shape(i);
            let len = cache
                .sliding_window_for(i)
                .unwrap_or(context_len)
                .min(context_len);
            let bytes = [heads as u64, len as u64, sequences as u64, dtype_bytes]
                .into_iter()
                .try_fold((k as u64).checked_add(v as u64)?, |acc, m| {
                    acc.checked_mul(m)
                })?;
            total = total.checked_add(bytes)?;
        }
        Some(total)
    }

    /// Estimate KV cache bytes from a HuggingFace checkpoint's `config.json`
    /// assuming BF16/FP16 KV tensors (2 bytes per element).
    pub fn estimate_kv_from_config(model_dir: &Path, context_len: usize) -> u64 {
        let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
            return 256 * MIB;
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return 256 * MIB;
        };
        let cfg = root.get("text_config").unwrap_or(&root);
        let num_layers = cfg
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        let attn_interval = cfg
            .get("full_attention_interval")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .max(1);
        let attn_layers = if cfg.get("linear_num_key_heads").is_some() {
            (num_layers / attn_interval).max(1)
        } else {
            num_layers
        };
        let kv_heads = cfg
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(2);
        let head_dim = cfg.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(128);
        // MiniMax stores one extra index key and a single dummy value per layer.
        let index_bytes = cfg
            .pointer("/sparse_attention_config/sparse_index_dim")
            .and_then(|v| v.as_u64())
            .map_or(0, |dim| {
                dim.saturating_add(1)
                    .saturating_mul(2)
                    .saturating_mul(num_layers)
            });
        // 2 tensors (K+V) * 2 bytes (bf16/fp16) per token per attention layer.
        attn_layers
            .saturating_mul(kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(4)
            .saturating_add(index_bytes)
            .saturating_mul(context_len as u64)
    }

    /// Estimate dense KV bytes for a single sequence in BF16/FP16 (`2` bytes).
    pub fn fp16_kv_bytes(cache: &KVCacheConfig) -> u64 {
        Self::kv_bytes_for_config(cache, cache.max_seq_len, 1, 2).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_bytes_scales_with_dtype_bytes_instead_of_hardcoding_f32() {
        let cfg = KVCacheConfig::new(4, 2048, 4, 64);
        let bf16 = MemoryBudget::kv_bytes_for_config(&cfg, 2048, 1, 2).unwrap();
        let f32_b = MemoryBudget::kv_bytes_for_config(&cfg, 2048, 1, 4).unwrap();
        assert_eq!(f32_b, bf16 * 2);
        assert_eq!(bf16, 4 * 4 * 2048 * (64 + 64) * 2);
    }
}
