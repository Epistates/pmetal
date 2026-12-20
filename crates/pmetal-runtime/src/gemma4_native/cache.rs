use super::config::Gemma4Config;
use super::weights::NativeWeights;
use crate::InlineArray;

/// Slots a sliding layer's decode buffer holds beyond the window it keeps, so
/// that it is moved forward once per this many tokens rather than every one.
pub const SLIDING_SLACK: i32 = 256;

/// Per-layer KV cache: keys and values `[B, n_kv, L, D]` where slot `j` holds
/// absolute position `base + j`.
///
/// A layer that attends to everything (`window` is `None`) keeps every key,
/// with `base` 0 and `L` growing in
/// [`CHUNK_TOKENS`](crate::native_common::kv_cache::CHUNK_TOKENS)-token
/// chunks. A sliding layer never reads further back than its window, so it
/// keeps the window and a little more, and moves `base` forward as the
/// prompt and the decode go on: the cache of a long context is the full
/// layers' keys plus `window` per sliding layer, not every key of every layer.
pub struct LayerCache {
    pub keys: Option<InlineArray>,
    pub values: Option<InlineArray>,
    /// Tokens this layer has been fed: the absolute position of the next one.
    pub offset: usize,
    /// Absolute position of slot 0.
    pub base: usize,
    /// How far back the layer attends, `None` for a full-attention layer.
    pub window: Option<i32>,
    /// Slots a sliding layer's decode buffer holds past its window; see
    /// [`SLIDING_SLACK`]. A field so a test can make the buffer move often.
    pub slack: i32,
}

impl LayerCache {
    fn new(window: Option<i32>) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            base: 0,
            window,
            slack: SLIDING_SLACK,
        }
    }

    /// Slots written: the tokens from `base` to `offset`.
    pub(super) fn filled(&self) -> i32 {
        (self.offset - self.base) as i32
    }

    /// Make room for `tokens` more tokens in the buffer without changing what
    /// the layer attends to, assuming symmetric key/value head dimensions.
    ///
    /// Delegates to [`Self::make_room_kv`].
    pub(super) fn make_room(
        &mut self,
        batch: i32,
        kv_heads: i32,
        head_dim: i32,
        tokens: i32,
        dtype: i32,
    ) {
        self.make_room_kv(batch, kv_heads, head_dim, head_dim, tokens, dtype);
    }

    /// Make room for `tokens` more tokens in the buffer without changing what
    /// the layer attends to, supporting distinct key (`head_dim_k`) and value
    /// (`head_dim_v`) head dimensions.
    ///
    /// A full layer grows its buffer. A sliding layer whose buffer is full
    /// drops what the window no longer reaches and moves `base` forward,
    /// keeping the last `window` keys (the next token needs `window - 1` of
    /// them) in a buffer with `max(tokens, slack)` free slots after them.
    pub(super) fn make_room_kv(
        &mut self,
        batch: i32,
        kv_heads: i32,
        head_dim_k: i32,
        head_dim_v: i32,
        tokens: i32,
        dtype: i32,
    ) {
        let Some(window) = self.window else {
            let target = self.offset as i32 + tokens;
            if head_dim_k == head_dim_v {
                crate::native_common::kv_cache::alloc_or_grow_kv(
                    crate::native_common::kv_cache::GrowthPolicy::AmortizedChunked,
                    &mut self.keys,
                    &mut self.values,
                    batch,
                    kv_heads,
                    target,
                    head_dim_k,
                    dtype,
                );
            } else {
                let grow_one = |slot: &mut Option<InlineArray>, hd: i32| {
                    let chunk = crate::native_common::kv_cache::CHUNK_TOKENS;
                    match slot {
                        None => {
                            let cap = ((target + chunk - 1) / chunk).max(1) * chunk;
                            *slot = Some(InlineArray::zeros(&[batch, kv_heads, cap, hd], dtype));
                        }
                        Some(existing) if target > existing.dim(2) => {
                            let cur = existing.dim(2);
                            let cap = ((target + chunk - 1) / chunk).max(1) * chunk;
                            let ext = InlineArray::zeros(&[batch, kv_heads, cap - cur, hd], dtype);
                            let grown = existing.kv_cache_append(&ext, 2);
                            *existing = grown;
                        }
                        Some(_) => {}
                    }
                };
                grow_one(&mut self.keys, head_dim_k);
                grow_one(&mut self.values, head_dim_v);
            }
            return;
        };
        let filled = self.filled();
        let k_capacity = self.keys.as_ref().map_or(0, |k| k.dim(2));
        let v_capacity = self.values.as_ref().map_or(0, |v| v.dim(2));
        if self.keys.is_some()
            && self.values.is_some()
            && filled + tokens <= k_capacity.min(v_capacity)
        {
            return;
        }
        let keep = filled.min(window);
        let capacity = keep + tokens.max(self.slack);
        // Allocate only the needed buffer once: when `old` is absent or `keep == 0`,
        // allocate `[..., capacity, hd]` directly instead of allocating a discarded
        // `fresh` buffer first.
        let rebase = |old: Option<InlineArray>, hd: i32| -> InlineArray {
            match old {
                Some(old) if keep > 0 => {
                    let fresh = InlineArray::zeros(&[batch, kv_heads, capacity - keep, hd], dtype);
                    old.slice(&[0, 0, filled - keep, 0], &[batch, kv_heads, filled, hd])
                        .kv_cache_append(&fresh, 2)
                }
                _ => InlineArray::zeros(&[batch, kv_heads, capacity, hd], dtype),
            }
        };
        self.keys = Some(rebase(self.keys.take(), head_dim_k));
        self.values = Some(rebase(self.values.take(), head_dim_v));
        self.base += (filled - keep) as usize;
    }
}

/// Full-model cache. `rope_offset` mirrors the layer offsets — for Gemma 4
/// all layers share the same position counter.
pub struct NativeCache {
    pub layers: Vec<LayerCache>,
    pub rope_offset: i32,
}

impl NativeCache {
    /// Evaluate every layer's KV buffer and **trim** it before decode starts:
    /// a full layer down to the tokens it holds, a sliding layer to its window.
    /// That drops the unused trailing slots of the prefill allocation, so
    /// decode-time SDPA doesn't process them under a validity mask every step,
    /// and the keys a window can no longer reach.
    /// Mirrors `qwen3_native::NativeCache::eval_and_detach_states`.
    pub fn eval_and_detach_states(&mut self) {
        let mut to_eval: Vec<&mut InlineArray> = Vec::new();
        for layer in self.layers.iter_mut() {
            let filled = layer.filled();
            if filled <= 0 {
                continue;
            }
            let keep = layer.window.map_or(filled, |w| filled.min(w));
            let dropped = filled - keep;
            let trim = |a: InlineArray| {
                if dropped > 0 || filled < a.dim(2) {
                    a.slice(&[0, 0, dropped, 0], &[a.dim(0), a.dim(1), filled, a.dim(3)])
                } else {
                    a
                }
            };
            layer.keys = layer.keys.take().map(trim);
            layer.values = layer.values.take().map(trim);
            layer.base += dropped as usize;
            if let Some(ref mut k) = layer.keys {
                to_eval.push(k);
            }
            if let Some(ref mut v) = layer.values {
                to_eval.push(v);
            }
        }
        crate::inline_array::eval_and_detach_many(&mut to_eval);
    }

    /// Prepare every layer's buffer for a decode run of `additional_tokens`
    /// tokens. A full layer grows to exactly `offset + additional_tokens`
    /// slots, so the decode loop never grows it and per-step SDPA only
    /// processes the tokens held instead of a buffer rounded up to the next
    /// 256. A sliding layer gets room for as many as its slack holds (the
    /// decode moves it forward when that runs out).
    pub fn reserve_decode_inputs(&mut self, additional_tokens: i32, dtype: i32) {
        if additional_tokens <= 0 {
            return;
        }
        for layer in self.layers.iter_mut() {
            let (Some(keys), Some(values)) = (layer.keys.as_ref(), layer.values.as_ref()) else {
                continue;
            };
            let (b, nkv, hd_k, hd_v) = (keys.dim(0), keys.dim(1), keys.dim(3), values.dim(3));
            if layer.window.is_some() {
                layer.make_room_kv(
                    b,
                    nkv,
                    hd_k,
                    hd_v,
                    additional_tokens.min(layer.slack),
                    dtype,
                );
                continue;
            }
            let current = keys.dim(2);
            let target = layer.offset as i32 + additional_tokens;
            if target <= current {
                continue;
            }
            let extend = target - current;
            let ext_k = InlineArray::zeros(&[b, nkv, extend, hd_k], dtype);
            let ext_v = InlineArray::zeros(&[b, nkv, extend, hd_v], dtype);
            layer.keys = layer.keys.take().map(|k| k.kv_cache_append(&ext_k, 2));
            layer.values = layer.values.take().map(|v| v.kv_cache_append(&ext_v, 2));
        }
    }
}

pub fn build_cache(_weights: &NativeWeights, config: &Gemma4Config) -> NativeCache {
    NativeCache {
        layers: (0..config.num_hidden_layers as usize)
            .map(|i| {
                LayerCache::new((!config.is_full_attention(i)).then_some(config.sliding_window))
            })
            .collect(),
        rope_offset: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::Dtype;

    #[test]
    fn sliding_empty_rebase_allocates_exact_asymmetric_shapes() {
        let f32_dt = Dtype::Float32.as_i32();
        let mut layer = LayerCache::new(Some(8));
        layer.slack = 4;
        layer.make_room_kv(1, 2, 16, 12, 3, f32_dt);

        let k = layer.keys.as_ref().expect("keys allocated");
        let v = layer.values.as_ref().expect("values allocated");
        assert_eq!(k.shape(), &[1, 2, 4, 16]);
        assert_eq!(v.shape(), &[1, 2, 4, 12]);
        assert_eq!(layer.base, 0);
        crate::check_unobserved_error().unwrap();
    }

    #[test]
    fn sliding_reserve_and_rebase_preserve_asymmetric_hd_v() {
        let f32_dt = Dtype::Float32.as_i32();
        let (b, nkv, hd_k, hd_v, seq, window) = (1i32, 2i32, 16i32, 12i32, 10i32, 4i32);

        let k_vals: Vec<f32> = (0..(b * nkv * seq * hd_k) as usize)
            .map(|i| i as f32 * 0.25)
            .collect();
        let v_vals: Vec<f32> = (0..(b * nkv * seq * hd_v) as usize)
            .map(|i| -(i as f32) * 0.5)
            .collect();

        let mut layer = LayerCache::new(Some(window));
        layer.slack = 4;
        layer.keys = Some(InlineArray::from_f32_slice(&k_vals, &[b, nkv, seq, hd_k]));
        layer.values = Some(InlineArray::from_f32_slice(&v_vals, &[b, nkv, seq, hd_v]));
        layer.offset = seq as usize;

        let mut cache = NativeCache {
            layers: vec![layer],
            rope_offset: seq,
        };
        // Reserve 3 more decode tokens; filled=10, cap=10 -> triggers sliding rebase
        // keeping the last `window=4` tokens and adding `slack=4` slots => cap=8.
        cache.reserve_decode_inputs(3, f32_dt);

        let l = &cache.layers[0];
        assert_eq!(l.base, (seq - window) as usize);
        let k = l.keys.as_ref().expect("keys");
        let v = l.values.as_ref().expect("values");
        assert_eq!(k.shape(), &[b, nkv, window + 4, hd_k]);
        assert_eq!(v.shape(), &[b, nkv, window + 4, hd_v]);

        let k_kept = k.slice(&[0, 0, 0, 0], &[b, nkv, window, hd_k]);
        let v_kept = v.slice(&[0, 0, 0, 0], &[b, nkv, window, hd_v]);
        k_kept.eval();
        v_kept.eval();

        // Check kept slice matches tokens [seq - window .. seq) for every KV head.
        let got_k = k_kept.as_slice::<f32>();
        let got_v = v_kept.as_slice::<f32>();
        for h in 0..nkv as usize {
            for t in 0..window as usize {
                let src_t = (seq - window) as usize + t;
                let k_dst = (h * window as usize + t) * hd_k as usize;
                let k_src = (h * seq as usize + src_t) * hd_k as usize;
                assert_eq!(
                    &got_k[k_dst..k_dst + hd_k as usize],
                    &k_vals[k_src..k_src + hd_k as usize]
                );
                let v_dst = (h * window as usize + t) * hd_v as usize;
                let v_src = (h * seq as usize + src_t) * hd_v as usize;
                assert_eq!(
                    &got_v[v_dst..v_dst + hd_v as usize],
                    &v_vals[v_src..v_src + hd_v as usize]
                );
            }
        }
        crate::check_unobserved_error().unwrap();
    }
}
