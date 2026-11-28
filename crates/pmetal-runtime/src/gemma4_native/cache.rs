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
    /// the layer attends to.
    ///
    /// A full layer grows its buffer. A sliding layer whose buffer is full
    /// drops what the window no longer reaches and moves `base` forward,
    /// keeping the last `window` keys (the next token needs `window - 1` of
    /// them) in a buffer with `max(tokens, slack)` free slots after them.
    pub(super) fn make_room(
        &mut self,
        batch: i32,
        kv_heads: i32,
        head_dim: i32,
        tokens: i32,
        dtype: i32,
    ) {
        let Some(window) = self.window else {
            crate::native_common::kv_cache::alloc_or_grow_kv(
                crate::native_common::kv_cache::GrowthPolicy::AmortizedChunked,
                &mut self.keys,
                &mut self.values,
                batch,
                kv_heads,
                self.offset as i32 + tokens,
                head_dim,
                dtype,
            );
            return;
        };
        let filled = self.filled();
        let capacity = self.keys.as_ref().map_or(0, |k| k.dim(2));
        if self.keys.is_some() && filled + tokens <= capacity {
            return;
        }
        let keep = filled.min(window);
        let capacity = keep + tokens.max(self.slack);
        let rebase = |old: Option<InlineArray>| -> InlineArray {
            let fresh = InlineArray::zeros(&[batch, kv_heads, capacity - keep, head_dim], dtype);
            match old {
                Some(old) if keep > 0 => old
                    .slice(
                        &[0, 0, filled - keep, 0],
                        &[batch, kv_heads, filled, head_dim],
                    )
                    .kv_cache_append(&fresh, 2),
                _ => InlineArray::zeros(&[batch, kv_heads, capacity, head_dim], dtype),
            }
        };
        self.keys = Some(rebase(self.keys.take()));
        self.values = Some(rebase(self.values.take()));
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
                layer.make_room(b, nkv, hd_k, additional_tokens.min(layer.slack), dtype);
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
