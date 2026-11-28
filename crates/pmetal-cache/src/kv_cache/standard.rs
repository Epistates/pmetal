//! The KV cache every model's layers share.

use pmetal_runtime::compat::{Array, Exception};

use pmetal_runtime::nn::FusedAttentionConfig;

use super::affine::AffineLayer;
use super::dense::{DenseLayer, Window};
use super::turbo::{TurboLayer, TurboShared};
use super::{CacheMode, KVCacheConfig};

/// Key-Value cache for transformer inference.
///
/// Stores computed key and value tensors across generation steps,
/// enabling efficient autoregressive generation. The mode in the
/// [`KVCacheConfig`] picks how: every token in the model's dtype, a sliding
/// window with attention sinks, or a quantized store.
#[derive(Debug, Clone)]
pub struct KVCache {
    /// Configuration.
    config: KVCacheConfig,
    /// The window of a sliding or rotating mode.
    window: Option<Window>,
    /// Per-layer dense entries.
    layer_caches: Vec<DenseLayer>,
    /// Quantized per-layer caches (used when mode is Quantized or AsymmetricQuantized).
    quantized_layers: Option<Vec<AffineLayer>>,
    /// TurboQuant per-layer caches.
    turboquant_layers: Option<Vec<TurboLayer>>,
    /// Total number of tokens processed.
    total_tokens: usize,
    /// First layer index that received tokens (layer 0 on dense models; the
    /// first attention layer on hybrid GDN/Mamba models where layer 0 has no KV).
    token_count_layer: Option<usize>,
}

impl KVCache {
    /// Create a new KV cache with the given configuration. Buffers are
    /// allocated as tokens arrive.
    pub fn new(config: KVCacheConfig) -> Self {
        let layer_caches = (0..config.num_layers)
            .map(|_| DenseLayer::default())
            .collect();

        let quantized_layers = match config.mode {
            CacheMode::Quantized { bits, group_size } => Some(
                (0..config.num_layers)
                    .map(|_| AffineLayer::new(bits, bits, group_size))
                    .collect(),
            ),
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => Some(
                (0..config.num_layers)
                    .map(|_| AffineLayer::new(key_bits, value_bits, group_size))
                    .collect(),
            ),
            _ => None,
        };
        let turboquant_layers = match config.mode {
            CacheMode::TurboQuant { config: turboquant } => {
                // One set of rotations and codebooks for every layer.
                let shared = TurboShared::new(config.head_dim, config.value_head_dim, turboquant);
                Some(
                    (0..config.num_layers)
                        .map(|_| TurboLayer::new(turboquant, &shared))
                        .collect(),
                )
            }
            _ => None,
        };

        Self {
            window: Window::of(config.mode),
            config,
            layer_caches,
            quantized_layers,
            turboquant_layers,
            total_tokens: 0,
            token_count_layer: None,
        }
    }

    /// Get the cache configuration.
    pub fn config(&self) -> &KVCacheConfig {
        &self.config
    }

    /// Returns `true` when the cache is in TurboQuant mode and at least one
    /// layer has actually compressed history.
    pub fn turboquant_compression_active(&self) -> bool {
        if !matches!(self.config.mode, CacheMode::TurboQuant { .. }) {
            return false;
        }
        match self.turboquant_layers.as_ref() {
            Some(layers) => layers.iter().any(|layer| layer.cold_len() > 0),
            None => false,
        }
    }

    /// Cheaply fork this cache for serving prefix reuse.
    ///
    /// `Array` clones are MLX handle clones, so dense K/V tensors are shared
    /// until the fork diverges. Quantized and TurboQuant layers clone their
    /// compressed metadata directly, preserving the active cache mode instead
    /// of round-tripping through dense fp16 snapshots.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// This cache for a batch of `n` identical rows: every row holds what
    /// this one-row cache holds, so a prompt prefilled once serves `n`
    /// completions that decode together as one `[n, 1]` forward. The rows
    /// share the buffers until their first write.
    ///
    /// # Errors
    /// When the cache holds more than one row, or its mode is TurboQuant,
    /// whose rotated, compressed blocks have no batched layout.
    pub fn repeat_batch(&self, n: usize) -> Result<Self, Exception> {
        if n == 0 {
            return Err(Exception::custom("KV cache: a batch of zero rows"));
        }
        if self.turboquant_layers.is_some() {
            return Err(Exception::custom(
                "KV cache: a TurboQuant cache does not repeat into a batch",
            ));
        }
        let layer_caches = self
            .layer_caches
            .iter()
            .map(|layer| layer.repeat_batch(n))
            .collect::<Result<Vec<_>, _>>()?;
        let quantized_layers = match &self.quantized_layers {
            Some(layers) => Some(
                layers
                    .iter()
                    .map(|layer| layer.repeat_batch(n))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            None => None,
        };
        Ok(Self {
            layer_caches,
            quantized_layers,
            ..self.clone()
        })
    }

    /// Tokens the cache can serve a single-token step from: all of them, or
    /// at most the window of a sliding or rotating mode.
    pub fn seq_len(&self) -> usize {
        if let Some(ref q_layers) = self.quantized_layers {
            q_layers.iter().map(|c| c.len()).max().unwrap_or(0)
        } else if let Some(ref tq_layers) = self.turboquant_layers {
            tq_layers.iter().map(|c| c.len()).max().unwrap_or(0)
        } else {
            self.layer_caches
                .iter()
                .map(|layer| layer.retained(self.window))
                .max()
                .unwrap_or(0)
        }
    }

    /// Get total tokens processed (may differ from seq_len with sliding window).
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Check if the cache is empty (no tokens stored).
    pub fn is_empty(&self) -> bool {
        if let Some(ref q_layers) = self.quantized_layers {
            q_layers.iter().all(|c| c.is_empty())
        } else if let Some(ref tq_layers) = self.turboquant_layers {
            tq_layers.iter().all(|c| c.is_empty())
        } else {
            self.layer_caches.iter().all(DenseLayer::is_empty)
        }
    }

    /// Reset the cache for a new generation. Every layer's buffers are
    /// released.
    pub fn reset(&mut self) {
        if let Some(ref mut q_layers) = self.quantized_layers {
            for cache in q_layers {
                cache.reset();
            }
        } else if let Some(ref mut tq_layers) = self.turboquant_layers {
            for cache in tq_layers {
                cache.reset();
            }
        } else {
            for cache in &mut self.layer_caches {
                cache.reset();
            }
        }
        self.total_tokens = 0;
        self.token_count_layer = None;
    }

    /// Roll back (discard) the last `n` tokens from every layer in the cache
    /// and return the count actually removed (clamped to the current length).
    ///
    /// This is the speculative-decoding primitive: after a verify step that
    /// accepted only some of the drafted tokens, call `rollback(rejected)` to
    /// reclaim the trailing positions. The return value is the same contract
    /// as the reference `trim()` — callers can assert it matches the
    /// expected discard count.
    ///
    /// For the dense path this is an O(1) offset decrement; the buffer is
    /// left in place and the orphaned region is overwritten on the next
    /// `update_and_fetch`. A sliding or rotating mode can only give back
    /// tokens its window still covers: once it has dropped old tokens it
    /// refuses a rollback that would leave the next token short of its
    /// window, and returns the smaller count it did remove. Quantized /
    /// TurboQuant variants physically reclaim storage via sliced
    /// re-assignment.
    pub fn rollback(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let current_seq = self.seq_len();
        let trimmed = if let Some(ref mut q_layers) = self.quantized_layers {
            let trimmed = n.min(current_seq);
            if trimmed == 0 {
                return 0;
            }
            for cache in q_layers {
                cache.rollback(trimmed);
            }
            trimmed
        } else if let Some(ref mut tq_layers) = self.turboquant_layers {
            let trimmed = n.min(current_seq);
            if trimmed == 0 {
                return 0;
            }
            for cache in tq_layers {
                cache.truncate(trimmed);
            }
            trimmed
        } else {
            // Un-compacted windowed layers can roll back up to `max_rollback`
            // (`self.seen`), which may exceed `window.size()` (`self.seq_len()`).
            let mut trimmed = if self.window.is_some() {
                n.min(self.total_tokens)
            } else {
                n.min(current_seq)
            };
            if let Some(window) = self.window {
                // Every layer must give back the same count.
                trimmed = self
                    .layer_caches
                    .iter()
                    .filter(|layer| !layer.is_empty())
                    .map(|layer| layer.max_rollback(Some(window)))
                    .fold(trimmed, usize::min);
            }
            if trimmed == 0 {
                return 0;
            }
            for layer in &mut self.layer_caches {
                layer.rollback(trimmed, self.window);
            }
            trimmed
        };
        if trimmed == 0 {
            return 0;
        }
        self.total_tokens = self.total_tokens.saturating_sub(trimmed);
        trimmed
    }

    /// Update the cache with new keys and values for a layer.
    ///
    /// Keys/values are expected in **attention format** `[B, heads, seq, head_dim]`
    /// where axis 2 is the sequence dimension.
    ///
    /// A token is one in-place slice write into a buffer that grows by
    /// doubling, so the cost per token does not grow with the context.
    ///
    /// # Arguments
    /// * `layer_idx` - Layer index
    /// * `new_keys` - New keys [batch, heads, new_seq, head_dim]
    /// * `new_values` - New values [batch, heads, new_seq, head_dim]
    ///
    /// # Returns
    /// The keys and values the new tokens attend to. With every token kept
    /// that is the whole cache. A sliding or rotating mode returns the sinks
    /// and the `window - 1` tokens before the first new one, then the new
    /// ones: for a single token exactly the `window` it attends to, for a
    /// longer chunk some keys an early query is not meant to see, which
    /// [`Self::window_mask`] hides.
    pub fn update_and_fetch(
        &mut self,
        layer_idx: usize,
        new_keys: &Array,
        new_values: &Array,
    ) -> Result<(Array, Array), Exception> {
        if layer_idx >= self.config.num_layers {
            return Err(Exception::custom(format!(
                "Layer index {} out of range (num_layers={})",
                layer_idx, self.config.num_layers
            )));
        }

        if new_keys.ndim() != 4 || new_values.ndim() != 4 {
            return Err(Exception::custom(format!(
                "KV cache expects 4D [B, heads, seq, head_dim] tensors, got keys {:?} and values {:?}",
                new_keys.shape(),
                new_values.shape()
            )));
        }
        let new_len = new_keys.dim(2) as usize;
        let is_count_layer = match self.token_count_layer {
            Some(idx) => idx == layer_idx,
            None => {
                self.token_count_layer = Some(layer_idx);
                true
            }
        };

        // Quantized path: delegate to the per-layer affine cache
        if let Some(ref mut q_layers) = self.quantized_layers {
            let projected = q_layers[layer_idx].len() + new_len;
            if projected > self.config.max_seq_len {
                return Err(Exception::custom(format!(
                    "KV cache overflow: {projected} tokens exceed max_seq_len {}",
                    self.config.max_seq_len
                )));
            }
            let fetched = q_layers[layer_idx].update(new_keys, new_values)?;
            if is_count_layer {
                self.total_tokens += new_len;
            }
            return Ok(fetched);
        }
        if let Some(ref mut tq_layers) = self.turboquant_layers {
            let projected = tq_layers[layer_idx].len() + new_len;
            if projected > self.config.max_seq_len {
                return Err(Exception::custom(format!(
                    "KV cache overflow: {projected} tokens exceed max_seq_len {}",
                    self.config.max_seq_len
                )));
            }
            let fetched = tq_layers[layer_idx].update(new_keys, new_values)?;
            if is_count_layer {
                self.total_tokens += new_len;
            }
            return Ok(fetched);
        }

        let fetched = self.layer_caches[layer_idx].update(
            new_keys,
            new_values,
            self.window,
            self.config.max_seq_len,
        )?;
        if is_count_layer {
            self.total_tokens += new_len;
        }
        Ok(fetched)
    }

    /// The additive attention mask for the keys the last
    /// [`update_and_fetch`](Self::update_and_fetch) of `layer_idx` returned,
    /// which added `new_len` tokens: `[1, 1, new_len, keys]`, 0 where a query
    /// sees a key and -inf where its window does not reach it.
    ///
    /// `None` when no mask is needed: a mode that keeps every token (causal
    /// attention does the rest), or a single new token, which sees every key
    /// returned.
    pub fn window_mask(&self, layer_idx: usize, new_len: usize) -> Option<Array> {
        self.layer_caches
            .get(layer_idx)?
            .window_mask(self.window, new_len)
    }

    /// Attend a single decode token straight to a compressed cache.
    ///
    /// Returns `Ok(Some(output))` `[B, Hq, 1, Dv]` when the cache stores its
    /// tokens quantized and the call is one the packed attention kernels
    /// serve: one new token, causal attention or a sliding window, no logit
    /// softcapping. The new token is appended in the process, so the caller
    /// must not also call [`update_and_fetch`](Self::update_and_fetch) for
    /// it. Returns `Ok(None)`, leaving the cache untouched, for everything
    /// else: the caller then takes the [`update_and_fetch`](Self::update_and_fetch) path, which
    /// works for every mode.
    pub fn try_compressed_attention(
        &mut self,
        layer_idx: usize,
        queries: &Array,
        new_keys: &Array,
        new_values: &Array,
        attn_config: &FusedAttentionConfig,
    ) -> Result<Option<Array>, Exception> {
        if layer_idx >= self.config.num_layers {
            return Err(Exception::custom(format!(
                "Layer index {} out of range (num_layers={})",
                layer_idx, self.config.num_layers
            )));
        }
        use pmetal_runtime::nn::AttentionMaskType;
        let single_token = queries.ndim() == 4
            && queries.dim(2) == 1
            && new_keys.ndim() == 4
            && new_keys.dim(2) == 1
            && new_values.ndim() == 4
            && new_values.dim(2) == 1;
        let window = match attn_config.mask_type {
            AttentionMaskType::None | AttentionMaskType::Causal => None,
            AttentionMaskType::SlidingWindow(w) => Some(w.max(1) as usize),
        };
        if !single_token || attn_config.logit_softcapping.is_some() || new_keys.dim(1) == 0 {
            return Ok(None);
        }

        let output = if let Some(q_layers) = self.quantized_layers.as_mut() {
            if q_layers[layer_idx].len() + 1 > self.config.max_seq_len {
                return Err(Exception::custom(format!(
                    "KV cache overflow: {} tokens exceed max_seq_len {}",
                    q_layers[layer_idx].len() + 1,
                    self.config.max_seq_len
                )));
            }
            q_layers[layer_idx].attend(queries, new_keys, new_values, attn_config.scale, window)?
        } else if let Some(tq_layers) = self.turboquant_layers.as_mut() {
            let layer = &mut tq_layers[layer_idx];
            // A TurboQuant layer scores `Hq` query heads against `Hkv`
            // cached ones.
            if !layer.attends_packed() || queries.dim(1) % new_keys.dim(1) != 0 {
                return Ok(None);
            }
            if layer.len() + 1 > self.config.max_seq_len {
                return Err(Exception::custom(format!(
                    "KV cache overflow: {} tokens exceed max_seq_len {}",
                    layer.len() + 1,
                    self.config.max_seq_len
                )));
            }
            layer.attend(queries, new_keys, new_values, attn_config.scale, window)?
        } else {
            return Ok(None);
        };
        let is_count_layer = match self.token_count_layer {
            Some(idx) => idx == layer_idx,
            None => {
                self.token_count_layer = Some(layer_idx);
                true
            }
        };
        if is_count_layer {
            self.total_tokens += 1;
        }
        Ok(Some(output))
    }

    /// The cached keys and values of a layer as a single-token step would
    /// see them, or `None` while the layer is empty.
    ///
    /// A quantized layer's history comes back dequantized.
    pub fn get(&self, layer_idx: usize) -> Option<(Array, Array)> {
        if let Some(q_layers) = &self.quantized_layers {
            return q_layers.get(layer_idx)?.dequantized();
        }
        if let Some(tq_layers) = &self.turboquant_layers {
            return tq_layers.get(layer_idx)?.current();
        }
        self.layer_caches.get(layer_idx)?.current(self.window)
    }

    /// The dense key buffer of a layer, for tests that watch where it lives.
    #[cfg(test)]
    pub(super) fn layer_key_buffer(&self, layer_idx: usize) -> Option<&Array> {
        self.layer_caches.get(layer_idx)?.key_buffer()
    }

    /// The absolute position of this layer's next token, for RoPE.
    ///
    /// **Per layer, and read before that layer's own
    /// [`update_and_fetch`](Self::update_and_fetch).** Every layer advances its
    /// own offset during the same forward pass, so a whole-cache reading is
    /// already one chunk ahead by the time layer 1 asks: layer 0 would rotate
    /// its new token at the right position and every layer after it one step
    /// too far. Prefill hides that — shifting a whole layer uniformly is
    /// invisible to relative RoPE — but the first decode step lands the new
    /// token inside the range its own cached keys already occupy, and the error
    /// compounds with depth.
    ///
    /// Sliding and rotating modes drop the oldest entries, so the number of
    /// tokens held stops being the absolute position; the tokens the layer has
    /// been given is what RoPE wants, and it is what this returns.
    pub fn rope_offset_for(&self, layer_idx: usize) -> i32 {
        if let Some(ref q_layers) = self.quantized_layers {
            return q_layers.get(layer_idx).map_or(0, |c| c.len()) as i32;
        }
        if let Some(ref tq_layers) = self.turboquant_layers {
            return tq_layers.get(layer_idx).map_or(0, |c| c.len()) as i32;
        }
        self.layer_caches
            .get(layer_idx)
            .map_or(0, |layer| layer.seen() as i32)
    }

    /// Bytes the cache holds now: the arrays it keeps, in the dtype they are
    /// in, buffer slack included.
    pub fn memory_usage(&self) -> usize {
        if let Some(ref q_layers) = self.quantized_layers {
            return q_layers.iter().map(AffineLayer::nbytes).sum();
        }
        if let Some(ref tq_layers) = self.turboquant_layers {
            return tq_layers.iter().map(TurboLayer::nbytes).sum();
        }
        self.layer_caches.iter().map(DenseLayer::nbytes).sum()
    }

    /// Estimate maximum memory usage for the configured cache.
    pub fn max_memory_usage(&self) -> usize {
        self.config.memory_footprint()
    }

    /// Fetch cached keys/values for a layer, for a decode path that keeps
    /// its own copy of the cache.
    pub fn fetch_for_compiled_decode(&self, layer_idx: usize) -> Result<(Array, Array), Exception> {
        self.get(layer_idx).ok_or_else(|| {
            Exception::custom(format!(
                "KV cache for layer {layer_idx} not initialized — run prefill first"
            ))
        })
    }
}

/// Batch of KV caches for parallel generation.
#[derive(Debug, Clone)]
pub struct BatchKVCache {
    /// Individual caches per batch entry.
    pub(crate) caches: Vec<KVCache>,
}

impl BatchKVCache {
    /// Create a new batch of KV caches.
    pub fn new(batch_size: usize, config: KVCacheConfig) -> Self {
        let caches = (0..batch_size)
            .map(|_| KVCache::new(config.clone()))
            .collect();
        Self { caches }
    }

    /// Get the batch size.
    pub fn batch_size(&self) -> usize {
        self.caches.len()
    }

    /// Get a mutable reference to a specific cache.
    pub fn get_mut(&mut self, batch_idx: usize) -> Option<&mut KVCache> {
        self.caches.get_mut(batch_idx)
    }

    /// Replace one batch row with a forked/restored cache.
    pub fn replace(&mut self, batch_idx: usize, cache: KVCache) -> Result<(), Exception> {
        let batch_size = self.caches.len();
        let Some(existing) = self.caches.get_mut(batch_idx) else {
            return Err(Exception::custom(format!(
                "batch index {batch_idx} out of range (batch_size={batch_size})",
            )));
        };
        if existing.config() != cache.config() {
            return Err(Exception::custom(
                "cannot replace batch KV cache row with mismatched KVCacheConfig",
            ));
        }
        *existing = cache;
        Ok(())
    }

    /// Reset all caches.
    pub fn reset(&mut self) {
        for cache in &mut self.caches {
            cache.reset();
        }
    }

    /// Reset specific cache entries (for finished sequences).
    pub fn reset_indices(&mut self, indices: &[usize]) {
        for &idx in indices {
            if let Some(cache) = self.caches.get_mut(idx) {
                cache.reset();
            }
        }
    }

    /// Total memory usage across all caches.
    pub fn memory_usage(&self) -> usize {
        self.caches.iter().map(|c| c.memory_usage()).sum()
    }
}
