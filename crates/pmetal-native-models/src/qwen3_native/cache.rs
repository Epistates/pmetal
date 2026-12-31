//! GDN + attention KV caches. Includes TurboQuant integration plus the
//! zero-overhead affine-quantized layout shared with `gpt_oss_native`,
//! `llama4_native`, and `deepseek_native`.

use pmetal_runtime::InlineArray;
use pmetal_runtime::inline_array as bridge;
use pmetal_runtime::native_common::kv_cache::CHUNK_TOKENS;

use super::weights::NativeWeights;

// ============================================================================
// Caches
// ============================================================================

/// GDN layer cache state (conv + SSM).
#[derive(Clone)]
pub struct GdnCache {
    pub conv_state: Option<InlineArray>,
    pub ssm_state: Option<InlineArray>,
}

/// Affine-quantized KV cache tuple and configuration types shared with
/// `pmetal-cache` and all native inference engines.
pub use pmetal_runtime::native_common::kv_cache::{
    MixedBitConfig, QuantCacheConfig, QuantizedTuple,
};

/// Per-layer KV cache using pre-allocated buffers with O(1) slice_set updates.
#[derive(Clone)]
pub struct KvLayerCache {
    pub keys: Option<InlineArray>,   // [B, H, MAX_T, D] pre-allocated
    pub values: Option<InlineArray>, // [B, H, MAX_T, D] pre-allocated
    pub offset: i32,                 // number of valid tokens
    /// TurboQuant compressed cache (replaces keys/values when enabled)
    pub turboquant: Option<pmetal_runtime::turboquant::QuantizedKvCache>,
    /// Pre-verify snapshot checkpoint for exact TurboQuant rollback across
    /// ring evictions during speculative verification.
    pub(crate) turboquant_checkpoint: Option<pmetal_runtime::turboquant::TurboQuantCheckpoint>,
    /// Zero-overhead affine-quantized cache — regular channels (lower bits)
    pub quantized_keys: Option<QuantizedTuple>,
    pub quantized_values: Option<QuantizedTuple>,
    /// Mixed-bit outlier channels (higher bits). `None` in uniform-quantization mode.
    pub quantized_keys_hi: Option<QuantizedTuple>,
    pub quantized_values_hi: Option<QuantizedTuple>,
    pub quant_config: Option<QuantCacheConfig>,
    /// QJL residual correction for key inner products (uniform Q2-Q3 only).
    ///
    /// `qjl_signs`: `[B, H, MAX_T, D]` bf16 ±1.0 — sign(S · residual).
    /// `qjl_residual_norms`: `[B, H, MAX_T, 1]` f32 — L2 norm of residual.
    ///
    /// Both `None` when QJL is disabled or cache is empty.
    pub qjl_signs: Option<InlineArray>, // [B, H, MAX_T, D] model_dtype ±1.0
    pub qjl_residual_norms: Option<InlineArray>, // [B, H, MAX_T, 1] f32
}

/// Full model cache — both GDN and KV layers.
#[derive(Clone)]
pub struct NativeCache {
    pub gdn_caches: Vec<GdnCache>,
    pub kv_caches: Vec<KvLayerCache>,
    pub rope_offset: i32,
    /// Shared TurboQuant state (rotation matrices, codebooks) — None = bf16 cache
    pub turboquant_state: Option<std::sync::Arc<pmetal_runtime::turboquant::TurboQuantState>>,
}

/// Multi-layer TurboQuant snapshot taken before speculative verification.
#[derive(Debug, Clone)]
pub struct NativeTurboQuantCheckpoint {
    pub(crate) rope_offset: i32,
    pub(crate) layers: Vec<Option<pmetal_runtime::turboquant::TurboQuantCheckpoint>>,
}

impl NativeCache {
    /// Capture a lightweight snapshot checkpoint across all TurboQuant KV
    /// layers so speculative verification can roll back cleanly even when
    /// drafting pushes older ring entries into the cold store.
    ///
    /// Returns `None` when no layer uses TurboQuant.
    pub fn checkpoint_turboquant(&self) -> Option<NativeTurboQuantCheckpoint> {
        if !self.kv_caches.iter().any(|kv| kv.turboquant.is_some()) {
            return None;
        }
        let layers = self
            .kv_caches
            .iter()
            .map(|kv| kv.turboquant.as_ref().map(|tq| tq.checkpoint()))
            .collect();
        Some(NativeTurboQuantCheckpoint {
            rope_offset: self.rope_offset,
            layers,
        })
    }

    /// Restore all TurboQuant KV layers and `rope_offset` from `checkpoint`.
    pub fn restore_turboquant_checkpoint(&mut self, checkpoint: &NativeTurboQuantCheckpoint) {
        self.rope_offset = checkpoint.rope_offset;
        for (kv, cp) in self.kv_caches.iter_mut().zip(&checkpoint.layers) {
            if let (Some(tq), Some(layer_cp)) = (kv.turboquant.as_mut(), cp.as_ref()) {
                tq.restore_checkpoint(layer_cp);
                kv.offset = tq.offset as i32;
                kv.turboquant_checkpoint = None;
            }
        }
    }

    /// Return a cheap branch of this cache for prefix reuse.
    ///
    /// `InlineArray` and TurboQuant cache clones are MLX reference bumps, not
    /// deep copies. Mutating the fork appends new cache buffers through normal
    /// slice_set/append paths, so stored prefixes can be reused across requests
    /// without duplicating the prefill tensors up front.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Evaluate all cache states in-place and detach them from their computation
    /// graph.  Must be called after the prefill forward pass and before decode.
    ///
    /// Python's `generate_step` does `mx.eval([c.state for c in prompt_cache])`
    /// at this point.  Without this, the unevaluated prefill SSM states have the
    /// entire prefill graph attached; when decode builds its graph those prefill
    /// nodes are included, adding hundreds of extra AsType/Matmul/etc. nodes.
    pub fn eval_and_detach_states(&mut self) {
        self.materialize_states(true);
    }

    // Intermediate chunks must retain spare capacity for subsequent writes.
    pub(super) fn materialize_states(&mut self, trim_dense: bool) {
        // Collect all non-None state arrays into a temporary vec for batch eval.
        let mut to_eval: Vec<&mut InlineArray> = Vec::new();
        for c in &mut self.gdn_caches {
            if let Some(ref mut s) = c.ssm_state {
                to_eval.push(s);
            }
            if let Some(ref mut s) = c.conv_state {
                to_eval.push(s);
            }
        }
        for c in &mut self.kv_caches {
            pmetal_runtime::native_common::kv_cache::collect_kv_layer_state(
                &mut c.keys,
                &mut c.values,
                c.offset,
                trim_dense,
                [
                    c.quantized_keys.as_mut(),
                    c.quantized_values.as_mut(),
                    c.quantized_keys_hi.as_mut(),
                    c.quantized_values_hi.as_mut(),
                ]
                .into_iter()
                .flatten(),
                c.turboquant.as_mut(),
                &mut to_eval,
            );
            if let Some(ref mut s) = c.qjl_signs {
                to_eval.push(s);
            }
            if let Some(ref mut n) = c.qjl_residual_norms {
                to_eval.push(n);
            }
        }
        // Batch eval then detach each.
        bridge::eval_and_detach_many(&mut to_eval);
    }

    /// Create a fresh, empty cache for the given weight set.
    pub fn new_empty(weights: &NativeWeights) -> Self {
        Self::new_with_turboquant(weights, None)
    }

    /// Create cache with optional TurboQuant KV compression.
    ///
    /// TurboQuant states are keyed by `(dk, dv)` so architectures with
    /// heterogeneous attention head dimensions get matching rotation tables
    /// and codebooks while layers sharing geometry reuse the same `Arc`.
    pub fn new_with_turboquant(
        weights: &NativeWeights,
        tq_config: Option<pmetal_runtime::turboquant::TurboQuantConfig>,
    ) -> Self {
        let mut gdn_caches = Vec::new();
        let mut kv_caches = Vec::new();
        let mut tq_states = std::collections::HashMap::new();
        let mut primary_tq_state: Option<
            std::sync::Arc<pmetal_runtime::turboquant::TurboQuantState>,
        > = None;

        for lw in &weights.layers {
            if lw.is_linear {
                gdn_caches.push(GdnCache {
                    conv_state: None,
                    ssm_state: None,
                });
            } else {
                let tq_cache = tq_config.map(|cfg| {
                    let dk = lw.attn_head_dim.max(1) as usize;
                    let dv = dk;
                    let state = tq_state_for_dims(&mut tq_states, dk, dv, cfg);
                    if primary_tq_state.is_none() {
                        primary_tq_state = Some(std::sync::Arc::clone(&state));
                    }
                    pmetal_runtime::native_common::kv_cache::new_turboquant_layer_cache(cfg, &state)
                });
                kv_caches.push(KvLayerCache {
                    keys: None,
                    values: None,
                    offset: 0,
                    turboquant: tq_cache,
                    turboquant_checkpoint: None,
                    quantized_keys: None,
                    quantized_values: None,
                    quantized_keys_hi: None,
                    quantized_values_hi: None,
                    quant_config: None,
                    qjl_signs: None,
                    qjl_residual_norms: None,
                });
            }
        }

        NativeCache {
            gdn_caches,
            kv_caches,
            rope_offset: 0,
            turboquant_state: primary_tq_state,
        }
    }

    pub(super) fn reserve_decode_inputs(&mut self, additional_tokens: i32, dtype: i32) {
        // Changing the padded SDPA shape can alter rounding and greedy IDs.
        // Preserve the established shape unless explicitly benchmarking growth.
        let grow = crate::env_flag::env_flag!("PMETAL_QWEN3_GROW_KV");
        self.reserve_with_growth_policy(additional_tokens, dtype, grow);
    }

    pub(super) fn reserve_with_growth_policy(
        &mut self,
        additional_tokens: i32,
        dtype: i32,
        grow: bool,
    ) {
        if additional_tokens <= 0 {
            return;
        }

        let mut changed_indices = Vec::new();
        for (idx, cache) in self.kv_caches.iter_mut().enumerate() {
            if cache.turboquant.is_some() {
                continue;
            }
            // Compiled attention masks unused slots but still runs SDPA over
            // the entire allocation. A large output limit on a short prompt
            // would therefore make even the first decode step scan that limit.
            // Reserve short runs exactly. Beyond one normal growth step (one
            // chunk or doubling the live prefix), let attention grow on demand.
            if grow && additional_tokens > cache.offset.max(CHUNK_TOKENS) {
                continue;
            }
            if pmetal_runtime::native_common::kv_cache::reserve_dense_kv_layer(
                &mut cache.keys,
                &mut cache.values,
                cache.offset,
                additional_tokens,
                dtype,
            ) {
                changed_indices.push(idx);
            }
        }

        if changed_indices.is_empty() {
            return;
        }

        let mut is_changed = vec![false; self.kv_caches.len()];
        for idx in changed_indices {
            is_changed[idx] = true;
        }

        let mut to_eval: Vec<&mut InlineArray> = Vec::new();
        for (idx, cache) in self.kv_caches.iter_mut().enumerate() {
            if !is_changed[idx] {
                continue;
            }
            if let Some(ref mut keys) = cache.keys {
                to_eval.push(keys);
            }
            if let Some(ref mut values) = cache.values {
                to_eval.push(values);
            }
        }
        bridge::eval_and_detach_many(&mut to_eval);
    }

    /// Perform sliding-window KV surgery across all plain-dense attention KV
    /// layers, preserving `[0..sink_tokens]` and `[offset - keep_recent..offset]`
    /// while leaving `gdn_caches` and `rope_offset` untouched.
    ///
    /// Returns the number of tokens evicted from each compacted layer (`0` when
    /// no layer exceeded `sink_tokens + keep_recent`).
    pub fn trim_sliding_window(&mut self, sink_tokens: usize, keep_recent: usize) -> usize {
        let target_keep = sink_tokens.saturating_add(keep_recent);
        let mut max_dropped = 0usize;
        let mut changed: Vec<usize> = Vec::new();
        for (idx, kv) in self.kv_caches.iter_mut().enumerate() {
            if kv.turboquant.is_some()
                || kv.quant_config.is_some()
                || kv.quantized_keys.is_some()
                || kv.quantized_values.is_some()
            {
                continue;
            }
            let held = kv.offset.max(0) as usize;
            if held <= target_keep {
                continue;
            }
            let dropped = held - target_keep;
            max_dropped = max_dropped.max(dropped);
            if target_keep == 0 {
                kv.keys = None;
                kv.values = None;
                kv.offset = 0;
                continue;
            }
            let compact = |buf: InlineArray| -> InlineArray {
                let b = buf.dim(0);
                let h = buf.dim(1);
                let old_cap = buf.dim(2) as usize;
                let d = buf.dim(3);
                let dt = buf.dtype_raw();
                let mut parts: Vec<InlineArray> = Vec::with_capacity(3);
                if sink_tokens > 0 {
                    parts.push(buf.slice(&[0, 0, 0, 0], &[b, h, sink_tokens as i32, d]));
                }
                if keep_recent > 0 {
                    let tail_start = (held - keep_recent) as i32;
                    parts.push(buf.slice(&[0, 0, tail_start, 0], &[b, h, held as i32, d]));
                }
                let new_cap = target_keep
                    .div_ceil(CHUNK_TOKENS as usize)
                    .max(1)
                    .saturating_mul(CHUNK_TOKENS as usize)
                    .min(old_cap.max(target_keep));
                if new_cap > target_keep {
                    parts.push(InlineArray::zeros(
                        &[b, h, (new_cap - target_keep) as i32, d],
                        dt,
                    ));
                }
                let refs: Vec<&InlineArray> = parts.iter().collect();
                if refs.len() == 1 {
                    parts.remove(0)
                } else {
                    pmetal_runtime::compat::ops::concatenate_axis(&refs, 2)
                }
            };
            if let Some(k) = kv.keys.take() {
                kv.keys = Some(compact(k));
            }
            if let Some(v) = kv.values.take() {
                kv.values = Some(compact(v));
            }
            kv.offset = target_keep as i32;
            changed.push(idx);
        }
        if !changed.is_empty() {
            let mut to_eval: Vec<&mut InlineArray> = Vec::new();
            for (idx, kv) in self.kv_caches.iter_mut().enumerate() {
                if !changed.contains(&idx) {
                    continue;
                }
                if let Some(ref mut k) = kv.keys {
                    to_eval.push(k);
                }
                if let Some(ref mut v) = kv.values {
                    to_eval.push(v);
                }
            }
            bridge::eval_and_detach_many(&mut to_eval);
        }
        max_dropped
    }
}

impl std::fmt::Debug for NativeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeCache")
            .field("gdn_layers", &self.gdn_caches.len())
            .field("attn_layers", &self.kv_caches.len())
            .field("rope_offset", &self.rope_offset)
            .finish()
    }
}

fn tq_state_for_dims(
    states: &mut std::collections::HashMap<
        (usize, usize),
        std::sync::Arc<pmetal_runtime::turboquant::TurboQuantState>,
    >,
    dk: usize,
    dv: usize,
    cfg: pmetal_runtime::turboquant::TurboQuantConfig,
) -> std::sync::Arc<pmetal_runtime::turboquant::TurboQuantState> {
    std::sync::Arc::clone(states.entry((dk, dv)).or_insert_with(|| {
        pmetal_runtime::native_common::kv_cache::build_shared_turboquant_state(dk, dv, cfg)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turboquant_states_are_keyed_by_key_and_value_head_dims() {
        let cfg = pmetal_runtime::turboquant::TurboQuantConfig::uniform(4, 4);
        let mut states = std::collections::HashMap::new();

        let s128_a = tq_state_for_dims(&mut states, 128, 128, cfg);
        let s256 = tq_state_for_dims(&mut states, 256, 256, cfg);
        let s128_b = tq_state_for_dims(&mut states, 128, 128, cfg);
        let s_asym = tq_state_for_dims(&mut states, 128, 256, cfg);

        assert_eq!(states.len(), 3);
        assert!(std::sync::Arc::ptr_eq(&s128_a, &s128_b));
        assert!(!std::sync::Arc::ptr_eq(&s128_a, &s256));
        assert!(!std::sync::Arc::ptr_eq(&s128_a, &s_asym));
        assert_eq!(s128_a.keys().dim(), 128);
        assert_eq!(s128_a.values().dim(), 128);
        assert_eq!(s256.keys().dim(), 256);
        assert_eq!(s256.values().dim(), 256);
        assert_eq!(s_asym.keys().dim(), 128);
        assert_eq!(s_asym.values().dim(), 256);
    }

    #[test]
    fn native_cache_trim_sliding_window_preserves_sink_tail_and_rope_offset() {
        let mut vals = Vec::with_capacity(20);
        for i in 0..10 {
            vals.push(i as f32);
            vals.push(i as f32 + 100.0);
        }
        let k = InlineArray::from_f32_slice(&vals, &[1, 1, 10, 2]);
        let v = InlineArray::from_f32_slice(
            &vals.iter().map(|x| -x).collect::<Vec<_>>(),
            &[1, 1, 10, 2],
        );
        let mut cache = NativeCache {
            gdn_caches: vec![GdnCache {
                conv_state: None,
                ssm_state: None,
            }],
            kv_caches: vec![KvLayerCache {
                keys: Some(k),
                values: Some(v),
                offset: 10,
                turboquant: None,
                turboquant_checkpoint: None,
                quantized_keys: None,
                quantized_values: None,
                quantized_keys_hi: None,
                quantized_values_hi: None,
                quant_config: None,
                qjl_signs: None,
                qjl_residual_norms: None,
            }],
            rope_offset: 10,
            turboquant_state: None,
        };

        let dropped = cache.trim_sliding_window(2, 3);
        assert_eq!(dropped, 5);
        assert_eq!(cache.rope_offset, 10);
        assert_eq!(cache.kv_caches[0].offset, 5);
        let retained_k = cache.kv_caches[0].keys.as_ref().expect("keys");
        retained_k.eval();
        let got = retained_k.as_slice::<f32>();
        let want = [0.0f32, 1.0, 7.0, 8.0, 9.0];
        for (slot, &tok) in want.iter().enumerate() {
            assert_eq!(got[slot * 2], tok);
            assert_eq!(got[slot * 2 + 1], tok + 100.0);
        }
    }
}
