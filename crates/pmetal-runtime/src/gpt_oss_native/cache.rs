//! KV caches — a ring of `sliding_window` slots for sliding-window layers,
//! unbounded growth for full-attention layers (with optional zero-overhead
//! affine quantization), plus the shared `NativeCache` wrapper.

use crate::InlineArray;
use crate::inline_array as bridge;

use super::weights::NativeWeights;

/// KV cache for one attention layer.
///
/// GPT-OSS uses two kinds:
///   - Full attention: unbounded growth (chunked reallocation).
///   - Sliding attention: a ring of `window` slots, position `p` in slot
///     `p % window`, so the ring always holds the last `window` positions and
///     a token's write never moves the others. Attention over the ring needs
///     no order (keys are rotated before they are stored), only the count of
///     filled slots.
///
/// Zero-overhead affine quantization and TurboQuant (with per-head attention
/// sinks) are supported for full-attention layers.
#[derive(Clone)]
pub struct KvLayerCache {
    pub keys: Option<InlineArray>, // [B, H, MAX_T, D] (or [B, H, window, D] for sliding)
    pub values: Option<InlineArray>, // [B, H, MAX_T, D]
    pub offset: i32,               // total tokens written
    pub is_sliding: bool,
    pub window: i32, // sliding window size (ignored when is_sliding=false)
    /// Zero-overhead affine-quantized cache (full-attention layers only).
    pub quantized_keys: Option<crate::qwen3_native::QuantizedTuple>,
    pub quantized_values: Option<crate::qwen3_native::QuantizedTuple>,
    /// None on sliding-window layers or when bf16 cache is used.
    pub quant_config: Option<crate::qwen3_native::QuantCacheConfig>,
    /// TurboQuant KV cache (full-attention layers only; fused kernel applies per-head sinks).
    pub turboquant: Option<crate::turboquant::QuantizedKvCache>,
}

/// Full model cache — one KV entry per layer.
#[derive(Clone)]
pub struct NativeCache {
    pub kv_caches: Vec<KvLayerCache>,
    pub rope_offset: i32,
    /// Shared TurboQuant runtime state (rotation matrices, codebooks) built once
    /// and shared across all full-attention layers.
    pub turboquant_state: Option<std::sync::Arc<crate::turboquant::TurboQuantState>>,
}

impl NativeCache {
    /// Return a cheap branch of this cache for prefix reuse.
    ///
    /// `InlineArray` clones are MLX reference bumps, not deep copies. Mutating
    /// the fork writes new cache buffers through the normal slice_set paths,
    /// so stored prefixes can be reused across requests without duplicating
    /// the prefill tensors up front.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Evaluate and detach all cache state arrays in one GPU submission.
    ///
    /// Must be called after the prefill forward pass and before decode.
    /// Full-attention buffers are trimmed to the tokens written; a sliding
    /// ring keeps all its slots, since the next writes land in them.
    pub fn eval_and_detach_states(&mut self) {
        let mut to_eval: Vec<&mut InlineArray> = Vec::new();
        for c in &mut self.kv_caches {
            if !c.is_sliding {
                crate::native_common::kv_cache::trim_pair_and_collect(
                    &mut c.keys,
                    &mut c.values,
                    c.offset,
                    &mut to_eval,
                );
            } else {
                if let Some(ref mut k) = c.keys {
                    to_eval.push(k);
                }
                if let Some(ref mut v) = c.values {
                    to_eval.push(v);
                }
            }
            if let Some(ref mut q) = c.quantized_keys {
                q.collect_mut(&mut to_eval);
            }
            if let Some(ref mut q) = c.quantized_values {
                q.collect_mut(&mut to_eval);
            }
            if let Some(ref mut tq) = c.turboquant {
                tq.collect_gpu_state_mut(&mut to_eval);
            }
        }
        bridge::eval_and_detach_many(&mut to_eval);
    }

    /// Create a fresh, empty cache for the given weight set.
    pub fn new_empty(weights: &NativeWeights) -> Self {
        Self::new_with_quant(weights, None)
    }

    /// Create a cache with optional affine KV quantization.
    ///
    /// Quantization applies to full-attention layers only; sliding-window
    /// layers keep their ring in the model dtype.
    pub fn new_with_quant(
        weights: &NativeWeights,
        quant_config: Option<crate::qwen3_native::QuantCacheConfig>,
    ) -> Self {
        let kv_caches = weights
            .layers
            .iter()
            .map(|lw| KvLayerCache {
                keys: None,
                values: None,
                offset: 0,
                is_sliding: lw.attn_is_sliding,
                window: lw.attn_sliding_window,
                quantized_keys: None,
                quantized_values: None,
                quant_config: if lw.attn_is_sliding {
                    None
                } else {
                    quant_config
                },
                turboquant: None,
            })
            .collect();

        NativeCache {
            kv_caches,
            rope_offset: 0,
            turboquant_state: None,
        }
    }

    /// Create a cache with TurboQuant compression on full-attention layers.
    ///
    /// Sliding-window layers keep their fixed-size ring in the model dtype;
    /// full-attention layers share one [`crate::turboquant::TurboQuantState`]
    /// (rotation matrices and codebooks) instead of duplicating them per layer.
    pub fn new_with_turboquant(
        weights: &NativeWeights,
        config: crate::turboquant::TurboQuantConfig,
    ) -> Self {
        let tq_state = weights
            .layers
            .iter()
            .find(|lw| !lw.attn_is_sliding)
            .map(|lw| {
                let head_dim = lw.attn_head_dim as usize;
                crate::turboquant::build_state(head_dim, head_dim, config)
            });

        let kv_caches = weights
            .layers
            .iter()
            .map(|lw| KvLayerCache {
                keys: None,
                values: None,
                offset: 0,
                is_sliding: lw.attn_is_sliding,
                window: lw.attn_sliding_window,
                quantized_keys: None,
                quantized_values: None,
                quant_config: None,
                turboquant: if lw.attn_is_sliding {
                    None
                } else {
                    tq_state.as_ref().map(|state| {
                        crate::turboquant::new_cache_with_state(
                            config,
                            std::sync::Arc::clone(state),
                        )
                    })
                },
            })
            .collect();

        NativeCache {
            kv_caches,
            rope_offset: 0,
            turboquant_state: tq_state,
        }
    }
}

impl std::fmt::Debug for NativeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeCache")
            .field("layers", &self.kv_caches.len())
            .field("rope_offset", &self.rope_offset)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::weights::LayerWeights;
    use super::super::{GptOssConfig, GptOssExperts};
    use super::*;
    use crate::compat::Dtype;
    use crate::native_weight::{EmbeddingWeight, LayerWeight};
    use crate::turboquant::TurboQuantConfig;

    fn synthetic_weights(layer_sliding: &[bool], head_dim: i32) -> NativeWeights {
        let dtype = Dtype::Float32.as_i32();
        let cfg: GptOssConfig = serde_json::from_value(serde_json::json!({ "head_dim": head_dim }))
            .expect("synthetic gpt_oss config");
        let rotary = cfg.rotary().expect("rotary");
        let z1 = || InlineArray::zeros(&[1], dtype);
        let z2 = || InlineArray::zeros(&[1, 1], dtype);
        let z3 = || InlineArray::zeros(&[1, 1, 1], dtype);

        let layers = layer_sliding
            .iter()
            .map(|&is_sliding| LayerWeights {
                input_ln_w: z1(),
                input_ln_eps: 1e-5,
                post_ln_w: z1(),
                post_ln_eps: 1e-5,
                attn_q: LayerWeight::Dense(z2()),
                attn_q_b: None,
                attn_k: LayerWeight::Dense(z2()),
                attn_k_b: None,
                attn_v: LayerWeight::Dense(z2()),
                attn_v_b: None,
                attn_o: LayerWeight::Dense(z2()),
                attn_o_b: None,
                attn_sinks: z1(),
                attn_n_heads: 2,
                attn_n_kv_heads: 2,
                attn_head_dim: head_dim,
                attn_scale: 1.0 / (head_dim as f32).sqrt(),
                attn_rotary: rotary.clone(),
                attn_is_sliding: is_sliding,
                attn_sliding_window: 128,
                moe_router: LayerWeight::Dense(z2()),
                moe_router_b: z1(),
                moe_experts: GptOssExperts {
                    gate: LayerWeight::Dense(z3()),
                    up: LayerWeight::Dense(z3()),
                    down: LayerWeight::Dense(z3()),
                    gate_bias: z2(),
                    up_bias: z2(),
                    down_bias: z2(),
                },
                moe_top_k: 1,
                swiglu_alpha: 1.702,
                swiglu_limit: 7.0,
            })
            .collect();

        NativeWeights {
            embed_w: EmbeddingWeight::Dense(z2()),
            final_norm_w: z1(),
            final_norm_eps: 1e-5,
            lm_head_w: None,
            tie_word_embeddings: true,
            layers,
            model_dtype: dtype,
        }
    }

    #[test]
    fn turboquant_shares_one_state_arc_across_all_full_attention_layers() {
        let weights = synthetic_weights(&[true, false, true, false, false], 64);
        let cfg = TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(32))
            .with_sink_tokens(4);
        let mut cache = NativeCache::new_with_turboquant(&weights, cfg);

        let shared = cache
            .turboquant_state
            .as_ref()
            .expect("shared TurboQuantState must be constructed once");
        assert!(cache.kv_caches[0].turboquant.is_none());
        assert!(cache.kv_caches[2].turboquant.is_none());

        let full_layers = [1usize, 3, 4];
        for &idx in &full_layers {
            let tq = cache.kv_caches[idx]
                .turboquant
                .as_ref()
                .expect("full-attention layer must hold TurboQuant cache");
            let layer_state = tq.state.as_ref().expect("pre-attached shared state");
            assert!(
                Arc::ptr_eq(shared, layer_state),
                "layer {idx} must share the exact same Arc<TurboQuantState>"
            );
        }

        // Exercise batched `eval_and_detach_states` across all layers at once.
        let k = InlineArray::zeros(&[1, 2, 8, 64], Dtype::Float32.as_i32());
        let v = InlineArray::zeros(&[1, 2, 8, 64], Dtype::Float32.as_i32());
        for &idx in &full_layers {
            cache.kv_caches[idx]
                .turboquant
                .as_mut()
                .expect("tq")
                .append(&k, &v)
                .expect("append");
        }
        cache.eval_and_detach_states();
        for &idx in &full_layers {
            assert_eq!(
                cache.kv_caches[idx].turboquant.as_ref().expect("tq").len(),
                8
            );
        }
        crate::check_unobserved_error().expect("no bridge op failed");
    }
}
