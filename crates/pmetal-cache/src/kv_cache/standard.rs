//! The KV cache every model's layers share.

use std::collections::HashMap;

use pmetal_runtime::compat::{Array, Exception};
use pmetal_runtime::native_common::kv_cache::QuantizedTuple;
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig};
use serde::{Deserialize, Serialize};

use super::affine::{self, AffineLayer};
use super::dense::{DenseLayer, Window};
use super::turbo::{TurboLayer, TurboShared};
use super::{CacheMode, KVCacheConfig};

/// Keys, values, and valid token count for one KV cache segment.
pub type KvSegmentSlices = (Array, Array, usize);

/// A layer's frozen shared prefix segment and optional private tail segment.
pub type LayerPrefixAndTail = (Array, Array, usize, Option<KvSegmentSlices>);

/// Two-segment KV tensors returned by [`KVCache::append_two_segment`]: an
/// immutable read-only shared prefix alongside a tiny mutable private tail.
#[derive(Debug)]
pub struct TwoSegmentKv {
    /// Immutable shared prefix keys `[Bp, num_kv_heads, prefix_len, head_dim]`.
    pub prefix_k: Array,
    /// Immutable shared prefix values `[Bp, num_kv_heads, prefix_len, value_head_dim]`.
    pub prefix_v: Array,
    /// Valid token count in the shared prefix segment.
    pub prefix_len: usize,
    /// Private mutable tail keys `[B, num_kv_heads, tail_len, head_dim]`.
    pub tail_k: Array,
    /// Private mutable tail values `[B, num_kv_heads, tail_len, value_head_dim]`.
    pub tail_v: Array,
    /// Valid token count in the private tail segment.
    pub tail_len: usize,
}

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
    /// At least one layer can evict history.
    windowed: bool,
    /// Per-layer dense entries.
    layer_caches: Vec<DenseLayer>,
    /// Identifier of the frozen shared prefix when two-segment mode is active.
    shared_prefix_id: Option<u64>,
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
                // Reuse rotations for layers of equal width. Gemma 4 local
                // and global heads can have different dimensions.
                let mut shared = std::collections::HashMap::new();
                Some(
                    (0..config.num_layers)
                        .map(|i| {
                            let (_, k, v) = config.layer_shape(i);
                            let tables = shared
                                .entry((k, v))
                                .or_insert_with(|| TurboShared::new(k, v, turboquant));
                            TurboLayer::new(turboquant, tables)
                        })
                        .collect(),
                )
            }
            _ => None,
        };

        Self {
            windowed: Window::of(config.mode).is_some() || config.layer_windows().is_some(),
            config,
            layer_caches,
            shared_prefix_id: None,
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
            .enumerate()
            .map(|(i, layer)| layer.repeat_batch(n, self.config.layer_window(i)))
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
                .enumerate()
                .map(|(i, layer)| layer.retained(self.config.layer_window(i)))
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
        self.shared_prefix_id = None;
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
            let trimmed = q_layers
                .iter()
                .filter(|layer| !layer.is_empty())
                .map(AffineLayer::len)
                .fold(n.min(current_seq), usize::min);
            if trimmed == 0 {
                return 0;
            }
            for cache in q_layers.iter_mut().filter(|layer| !layer.is_empty()) {
                let removed = cache.rollback(trimmed);
                debug_assert_eq!(
                    removed, trimmed,
                    "quantized KV layer rollback diverged from lockstep count"
                );
            }
            trimmed
        } else if let Some(ref mut tq_layers) = self.turboquant_layers {
            let trimmed = tq_layers
                .iter()
                .filter(|layer| !layer.is_empty())
                .map(TurboLayer::len)
                .fold(n.min(current_seq), usize::min);
            if trimmed == 0 {
                return 0;
            }
            for cache in tq_layers.iter_mut().filter(|layer| !layer.is_empty()) {
                let removed = cache.truncate(trimmed);
                debug_assert_eq!(
                    removed, trimmed,
                    "TurboQuant KV layer truncate diverged from lockstep count"
                );
            }
            trimmed
        } else {
            // Un-compacted windowed layers can roll back up to `max_rollback`
            // (`self.seen`), which may exceed `window.size()` (`self.seq_len()`).
            let mut trimmed = if self.windowed {
                n.min(self.total_tokens)
            } else {
                n.min(current_seq)
            };
            if self.windowed {
                // Every layer must give back the same count.
                trimmed = self
                    .layer_caches
                    .iter()
                    .enumerate()
                    .filter(|(_, layer)| !layer.is_empty())
                    .map(|(i, layer)| layer.max_rollback(self.config.layer_window(i)))
                    .fold(trimmed, usize::min);
            }
            if trimmed == 0 {
                return 0;
            }
            for (i, layer) in self.layer_caches.iter_mut().enumerate() {
                layer.rollback(trimmed, self.config.layer_window(i));
            }
            trimmed
        };
        if trimmed == 0 {
            return 0;
        }
        self.total_tokens = self.total_tokens.saturating_sub(trimmed);
        if self.total_tokens == 0 {
            self.shared_prefix_id = None;
        }
        trimmed
    }

    /// Freeze current non-empty layers as an immutable shared-prefix segment.
    ///
    /// No-op for quantized, TurboQuant, or windowed modes, or if this cache
    /// already holds a frozen shared prefix (avoiding copy-on-write on
    /// multi-turn saves).
    pub fn freeze_shared_prefix(&mut self, prefix_id: u64) {
        if self.windowed || self.quantized_layers.is_some() || self.turboquant_layers.is_some() {
            return;
        }
        if self.shared_prefix_id.is_some()
            || self.layer_caches.iter().any(DenseLayer::has_shared_prefix)
        {
            return;
        }
        let mut froze_any = false;
        for layer in &mut self.layer_caches {
            layer.freeze_as_shared_prefix(None);
            froze_any |= layer.has_shared_prefix();
        }
        if froze_any {
            self.shared_prefix_id = Some(prefix_id);
        }
    }

    /// Shared-prefix identity if this cache holds a frozen two-segment prefix.
    pub fn shared_prefix_id(&self) -> Option<u64> {
        self.shared_prefix_id
    }

    /// Whether `layer_idx` currently stores an immutable shared-prefix segment.
    pub fn is_two_segment(&self, layer_idx: usize) -> bool {
        self.config.layer_window(layer_idx).is_none()
            && self.quantized_layers.is_none()
            && self.turboquant_layers.is_none()
            && self
                .layer_caches
                .get(layer_idx)
                .is_some_and(DenseLayer::has_shared_prefix)
    }

    /// Length of the frozen shared prefix across populated layers (`0` if none).
    pub fn shared_prefix_len(&self) -> usize {
        self.layer_caches
            .iter()
            .map(DenseLayer::prefix_len)
            .max()
            .unwrap_or(0)
    }

    /// Bytes held by private mutable buffers only (excluding the immutable
    /// shared prefix segment).
    pub fn private_memory_usage(&self) -> usize {
        if let Some(ref q_layers) = self.quantized_layers {
            return q_layers.iter().map(AffineLayer::nbytes).sum();
        }
        if let Some(ref tq_layers) = self.turboquant_layers {
            return tq_layers.iter().map(TurboLayer::nbytes).sum();
        }
        self.layer_caches
            .iter()
            .map(DenseLayer::private_nbytes)
            .sum()
    }

    /// Inspect a layer's frozen shared prefix and optional private tail without
    /// concatenating them.
    pub fn layer_prefix_and_tail(&self, layer_idx: usize) -> Option<LayerPrefixAndTail> {
        let layer = self.layer_caches.get(layer_idx)?;
        let (pk, pv, plen) = layer.prefix_slices()?;
        Some((pk, pv, plen, layer.tail_slices()))
    }

    /// Append `new_keys` and `new_values` into `layer_idx`'s private mutable tail
    /// and return both segments without copying or concatenating the prefix.
    pub fn append_two_segment(
        &mut self,
        layer_idx: usize,
        new_keys: &Array,
        new_values: &Array,
    ) -> Result<TwoSegmentKv, Exception> {
        if layer_idx >= self.config.num_layers {
            return Err(Exception::custom(format!(
                "Layer index {} out of range (num_layers={})",
                layer_idx, self.config.num_layers
            )));
        }
        if !self.is_two_segment(layer_idx) {
            return Err(Exception::custom(format!(
                "KV cache layer {layer_idx} does not have a frozen shared prefix"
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
        let view = self.layer_caches[layer_idx].append_two_segment(
            new_keys,
            new_values,
            self.config.max_seq_len,
        )?;
        if is_count_layer {
            self.total_tokens += new_len;
        }
        Ok(TwoSegmentKv {
            prefix_k: view.prefix_k,
            prefix_v: view.prefix_v,
            prefix_len: view.prefix_len,
            tail_k: view.tail_k,
            tail_v: view.tail_v,
            tail_len: view.tail_len,
        })
    }

    /// Attend using the two-segment Metal kernel directly over `(prefix, tail)`
    /// without concatenating or copying the shared prefix, when `mask` is `None`
    /// and `layer_idx` holds a frozen shared prefix.
    pub fn try_two_segment_attention(
        &mut self,
        layer_idx: usize,
        queries: &Array,
        new_keys: &Array,
        new_values: &Array,
        attn_config: &FusedAttentionConfig,
        mask: Option<&Array>,
    ) -> Result<Option<Array>, Exception> {
        if mask.is_some() || !self.is_two_segment(layer_idx) {
            return Ok(None);
        }
        let (is_causal, sliding_window) = match attn_config.mask_type {
            AttentionMaskType::None => (false, None),
            AttentionMaskType::Causal => (true, None),
            AttentionMaskType::SlidingWindow(w) => (true, Some(w)),
        };
        let seg = self.append_two_segment(layer_idx, new_keys, new_values)?;
        let out = pmetal_runtime::two_segment_sdpa::two_segment_sdpa(
            queries,
            &seg.prefix_k,
            &seg.prefix_v,
            &seg.tail_k,
            &seg.tail_v,
            None,
            None,
            attn_config.scale,
            is_causal,
            sliding_window,
            attn_config.logit_softcapping,
        )?;
        Ok(Some(out))
    }

    /// Compact a tree-verify suffix `[past_length..past_length+tree_length]` in every
    /// populated layer down to the accepted branch positions `accepted_indices`, placed
    /// contiguously at `past_length..past_length+accepted_indices.len()`.
    ///
    /// Supported on dense and windowed (sliding/rotating/layer-window) caches.
    pub fn compact_tree_suffix(
        &mut self,
        past_length: usize,
        tree_length: usize,
        accepted_indices: &[usize],
    ) -> Result<(), Exception> {
        if self.quantized_layers.is_some() || self.turboquant_layers.is_some() {
            return Err(Exception::custom(
                "KVCache::compact_tree_suffix requires dense or windowed KV caches",
            ));
        }
        if tree_length == 0 {
            return Ok(());
        }
        for (idx, layer) in self.layer_caches.iter_mut().enumerate() {
            if !layer.is_empty() {
                layer.compact_tree_suffix(
                    past_length,
                    tree_length,
                    accepted_indices,
                    self.config.layer_window(idx),
                )?;
            }
        }
        self.total_tokens = past_length + accepted_indices.len();
        Ok(())
    }

    /// Perform sliding-window KV surgery in place, preserving the leading
    /// `sink_tokens` and the trailing `keep_recent` tokens across every
    /// populated full-attention layer while leaving empty hybrid GDN slots and
    /// monotonic RoPE offsets (`rope_offset_for`) untouched.
    ///
    /// Returns the number of tokens evicted from each populated layer (`0` when
    /// the cache is already within `sink_tokens + keep_recent`).
    pub fn trim_sliding_window(
        &mut self,
        sink_tokens: usize,
        keep_recent: usize,
    ) -> Result<usize, Exception> {
        if self.quantized_layers.is_some() || self.turboquant_layers.is_some() || self.windowed {
            return Err(Exception::custom(
                "KVCache::trim_sliding_window requires non-windowed dense KV caches",
            ));
        }
        let mut evicted: Option<usize> = None;
        for (idx, layer) in self.layer_caches.iter_mut().enumerate() {
            if layer.is_empty() {
                continue;
            }
            let dropped =
                layer.evict_middle(sink_tokens, keep_recent, self.config.layer_window(idx))?;
            if let Some(prev) = evicted {
                debug_assert_eq!(
                    prev, dropped,
                    "KV layer {idx} evicted {dropped} tokens, expected {prev}"
                );
            } else {
                evicted = Some(dropped);
            }
        }
        let dropped = evicted.unwrap_or(0);
        if dropped > 0 {
            self.shared_prefix_id = None;
        }
        Ok(dropped)
    }

    /// Evict tokens in the contiguous logical range `[start..end)` from every
    /// populated dense attention layer, preserving `[0..start)` and
    /// `[end..seq_len)` while keeping RoPE offsets monotonic.
    pub fn evict_range(&mut self, start: usize, end: usize) -> Result<usize, Exception> {
        if start > end {
            return Err(Exception::custom(format!(
                "KVCache::evict_range invalid range [{start}..{end})"
            )));
        }
        if start == end {
            return Ok(0);
        }
        let held = self.seq_len();
        if end > held {
            return Err(Exception::custom(format!(
                "KVCache::evict_range end={end} exceeds cached seq_len={held}"
            )));
        }
        self.trim_sliding_window(start, held - end)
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
            self.config.layer_window(layer_idx),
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
            .window_mask(self.config.layer_window(layer_idx), new_len)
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
        self.layer_caches
            .get(layer_idx)?
            .current(self.config.layer_window(layer_idx))
    }

    /// Read the keys visible to all queries in the most recent append.
    /// A shared-KV layer needs the history before the first query as well
    /// as the new keys. Returns None if that history was already evicted.
    pub fn get_for_chunk(&self, layer_idx: usize, len: usize) -> Option<(Array, Array)> {
        if len == 0 || len > self.rope_offset_for(layer_idx) as usize {
            return None;
        }
        match self.config.layer_window(layer_idx) {
            Some(window) => self.layer_caches.get(layer_idx)?.chunk_view(window, len),
            None => self.get(layer_idx),
        }
    }

    /// The dense key buffer of a layer, for tests that watch where it lives.
    #[cfg(test)]
    pub(super) fn layer_key_buffer(&self, layer_idx: usize) -> Option<&Array> {
        self.layer_caches.get(layer_idx)?.key_buffer()
    }

    /// Borrow a layer's affine-quantized storage when the cache is affine.
    pub(super) fn quantized_layer(&self, layer_idx: usize) -> Option<&AffineLayer> {
        self.quantized_layers.as_ref()?.get(layer_idx)
    }

    /// Borrow a layer's TurboQuant storage when the cache is TurboQuant.
    pub(super) fn turboquant_layer(&self, layer_idx: usize) -> Option<&TurboLayer> {
        self.turboquant_layers.as_ref()?.get(layer_idx)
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

    /// Export active K/V tensors and per-layer metadata for disk tiering,
    /// including dense, affine-quantized, and TurboQuant (2–4 bit uniform and
    /// mixed-precision outlier-split) caches.
    pub fn export_tensors(&self) -> Option<ExportedKVCache> {
        let mut tensors = Vec::new();
        let mut layers = Vec::with_capacity(self.config.num_layers);
        if let Some(tq_layers) = &self.turboquant_layers {
            for (idx, layer) in tq_layers.iter().enumerate() {
                if let Some((pairs, meta)) = layer.export_active(idx) {
                    tensors.extend(pairs);
                    layers.push(meta);
                } else {
                    layers.push(ExportedLayerMeta::Empty);
                }
            }
        } else if let Some(q_layers) = &self.quantized_layers {
            for (idx, layer) in q_layers.iter().enumerate() {
                if let Some((pairs, offset, dtype_raw)) = layer.export_active() {
                    for (suffix, arr) in pairs {
                        tensors.push((format!("kv.l{idx}.{suffix}"), arr));
                    }
                    layers.push(ExportedLayerMeta::Affine { offset, dtype_raw });
                } else {
                    layers.push(ExportedLayerMeta::Empty);
                }
            }
        } else {
            for (idx, layer) in self.layer_caches.iter().enumerate() {
                if let Some((k, v, filled, seen, evicted)) = layer.export_active() {
                    tensors.push((format!("kv.l{idx}.k"), k));
                    tensors.push((format!("kv.l{idx}.v"), v));
                    layers.push(ExportedLayerMeta::Dense {
                        filled,
                        seen,
                        evicted,
                    });
                } else {
                    layers.push(ExportedLayerMeta::Empty);
                }
            }
        }
        Some(ExportedKVCache {
            tensors,
            total_tokens: self.total_tokens,
            token_count_layer: self.token_count_layer,
            layers,
        })
    }

    /// Finish the updated layer before releasing its streamed projection weights.
    pub fn eval_layer(&self, index: usize) -> Result<(), Exception> {
        if index >= self.config.num_layers {
            return Err(Exception::custom(format!("KV cache has no layer {index}")));
        }
        self.eval_layer_unchecked(index);
        Ok(())
    }

    fn eval_layer_unchecked(&self, index: usize) {
        if let Some(layers) = &self.quantized_layers {
            if let Some((pairs, _, _)) = layers[index].export_active() {
                for (_, arr) in pairs {
                    arr.eval();
                }
            }
        } else if let Some(layers) = &self.turboquant_layers {
            layers[index].eval_arrays();
        } else {
            self.layer_caches[index].eval_arrays();
        }
    }

    /// Materialize all lazy MLX arrays held across layers so prefix-cache
    /// snapshots do not pin full prefill computation graphs in memory.
    pub fn eval(&self) {
        for index in 0..self.config.num_layers {
            self.eval_layer_unchecked(index);
        }
    }

    /// Reconstruct a [`KVCache`] from tensors and metadata produced by
    /// [`Self::export_tensors`].
    pub fn import_tensors(
        config: KVCacheConfig,
        total_tokens: usize,
        token_count_layer: Option<usize>,
        layer_metas: &[ExportedLayerMeta],
        tensors: &HashMap<String, Array>,
    ) -> Result<Self, Exception> {
        if layer_metas.len() != config.num_layers {
            return Err(Exception::custom(format!(
                "KV cache import: expected {} layers, got {}",
                config.num_layers,
                layer_metas.len()
            )));
        }
        if let Some(layer_idx) = token_count_layer
            && layer_idx >= config.num_layers
        {
            return Err(Exception::custom(format!(
                "KV cache import: token_count_layer {layer_idx} out of range (num_layers={})",
                config.num_layers
            )));
        }
        if total_tokens > config.max_seq_len {
            return Err(Exception::custom(format!(
                "KV cache import: total_tokens {total_tokens} exceeds max_seq_len {}",
                config.max_seq_len
            )));
        }
        if total_tokens > 0
            && layer_metas
                .iter()
                .all(|m| matches!(m, ExportedLayerMeta::Empty))
        {
            return Err(Exception::custom(
                "KV cache import: non-zero total_tokens with all empty layers",
            ));
        }
        let mut cache = Self::new(config.clone());
        cache.total_tokens = total_tokens;
        cache.token_count_layer = token_count_layer;

        if let Some(tq_layers) = cache.turboquant_layers.as_mut() {
            let CacheMode::TurboQuant { config: tq_cfg } = config.mode else {
                unreachable!("turboquant_layers only built for TurboQuant mode");
            };
            let mut shared_map: HashMap<(usize, usize), TurboShared> = HashMap::new();
            for (idx, meta) in layer_metas.iter().enumerate() {
                let (heads, kd, vd) = config.layer_shape(idx);
                match meta {
                    ExportedLayerMeta::Empty => {}
                    ExportedLayerMeta::TurboUniform { .. } => {
                        let shared = shared_map
                            .entry((kd, vd))
                            .or_insert_with(|| TurboShared::new(kd, vd, tq_cfg));
                        tq_layers[idx] = TurboLayer::from_exported_uniform(
                            idx,
                            tq_cfg,
                            heads,
                            kd,
                            vd,
                            config.max_seq_len,
                            meta,
                            tensors,
                            shared.uniform_state(),
                        )?;
                    }
                    ExportedLayerMeta::TurboMixed { .. } => {
                        let shared = shared_map
                            .entry((kd, vd))
                            .or_insert_with(|| TurboShared::new(kd, vd, tq_cfg));
                        tq_layers[idx] = TurboLayer::from_exported_mixed(
                            idx,
                            tq_cfg,
                            heads,
                            kd,
                            vd,
                            config.max_seq_len,
                            meta,
                            tensors,
                            shared.mixed_state(),
                        )?;
                    }
                    ExportedLayerMeta::Dense { .. } | ExportedLayerMeta::Affine { .. } => {
                        return Err(Exception::custom(
                            "KV cache import: non-TurboQuant layer metadata for TurboQuant cache",
                        ));
                    }
                }
            }
        } else if let Some(q_layers) = cache.quantized_layers.as_mut() {
            let (key_bits, value_bits, group_size) = match config.mode {
                CacheMode::Quantized { bits, group_size } => (bits, bits, group_size),
                CacheMode::AsymmetricQuantized {
                    key_bits,
                    value_bits,
                    group_size,
                } => (key_bits, value_bits, group_size),
                _ => unreachable!("quantized_layers only built for Affine modes"),
            };
            for (idx, meta) in layer_metas.iter().enumerate() {
                match *meta {
                    ExportedLayerMeta::Empty => {}
                    ExportedLayerMeta::Affine { offset, dtype_raw } => {
                        if offset > config.max_seq_len {
                            return Err(Exception::custom(format!(
                                "KV cache import: affine offset {offset} exceeds max_seq_len {}",
                                config.max_seq_len
                            )));
                        }
                        if dtype_raw != config.dtype.as_i32() {
                            return Err(Exception::custom(format!(
                                "KV cache import: affine dtype_raw {dtype_raw} does not match config dtype {:?}",
                                config.dtype
                            )));
                        }
                        let (heads, kd, vd) = config.layer_shape(idx);
                        if group_size == 0 || kd % group_size != 0 || vd % group_size != 0 {
                            return Err(Exception::custom(format!(
                                "KV cache import: head dims ({kd}, {vd}) not divisible by group_size {group_size}"
                            )));
                        }
                        let expected_k_packed = affine::packed_words(kd, key_bits) as i32;
                        let expected_v_packed = affine::packed_words(vd, value_bits) as i32;
                        let expected_k_groups = (kd / group_size) as i32;
                        let expected_v_groups = (vd / group_size) as i32;
                        let req = |suffix: &str| -> Result<Array, Exception> {
                            tensors
                                .get(&format!("kv.l{idx}.{suffix}"))
                                .cloned()
                                .ok_or_else(|| {
                                    Exception::custom(format!(
                                        "KV cache import: missing tensor kv.l{idx}.{suffix}"
                                    ))
                                })
                        };
                        let k_tuple = QuantizedTuple {
                            packed: req("k.packed")?,
                            scales: req("k.scales")?,
                            biases: req("k.biases")?,
                        };
                        let v_tuple = QuantizedTuple {
                            packed: req("v.packed")?,
                            scales: req("v.scales")?,
                            biases: req("v.biases")?,
                        };
                        for (name, arr, expected_last, is_packed) in [
                            ("k.packed", &k_tuple.packed, expected_k_packed, true),
                            ("k.scales", &k_tuple.scales, expected_k_groups, false),
                            ("k.biases", &k_tuple.biases, expected_k_groups, false),
                            ("v.packed", &v_tuple.packed, expected_v_packed, true),
                            ("v.scales", &v_tuple.scales, expected_v_groups, false),
                            ("v.biases", &v_tuple.biases, expected_v_groups, false),
                        ] {
                            let dtype_ok = if is_packed {
                                arr.dtype() == pmetal_runtime::compat::Dtype::Uint32
                            } else {
                                arr.dtype() == config.dtype
                            };
                            if arr.ndim() != 4
                                || arr.dim(0) != 1
                                || arr.dim(1) != heads as i32
                                || (arr.dim(2) as usize) < offset
                                || arr.dim(3) != expected_last
                                || !dtype_ok
                            {
                                return Err(Exception::custom(format!(
                                    "KV cache import: invalid tensor kv.l{idx}.{name} shape={:?} dtype={:?} (expected last={expected_last}, heads={heads}, offset={offset})",
                                    arr.shape(),
                                    arr.dtype(),
                                )));
                            }
                        }
                        q_layers[idx] = AffineLayer::from_exported(
                            key_bits,
                            value_bits,
                            group_size,
                            offset,
                            dtype_raw,
                            Some(k_tuple),
                            Some(v_tuple),
                        );
                    }
                    ExportedLayerMeta::Dense { .. }
                    | ExportedLayerMeta::TurboUniform { .. }
                    | ExportedLayerMeta::TurboMixed { .. } => {
                        return Err(Exception::custom(
                            "KV cache import: non-affine layer metadata for quantized cache",
                        ));
                    }
                }
            }
        } else {
            for (idx, meta) in layer_metas.iter().enumerate() {
                match *meta {
                    ExportedLayerMeta::Empty => {}
                    ExportedLayerMeta::Dense {
                        filled,
                        seen,
                        evicted,
                    } => {
                        let req = |suffix: &str| -> Result<Array, Exception> {
                            tensors
                                .get(&format!("kv.l{idx}.{suffix}"))
                                .cloned()
                                .ok_or_else(|| {
                                    Exception::custom(format!(
                                        "KV cache import: missing tensor kv.l{idx}.{suffix}"
                                    ))
                                })
                        };
                        let (heads, kd, vd) = config.layer_shape(idx);
                        let k = req("k")?;
                        let v = req("v")?;
                        if k.ndim() != 4
                            || v.ndim() != 4
                            || k.dim(0) != 1
                            || v.dim(0) != 1
                            || k.dim(1) != heads as i32
                            || v.dim(1) != heads as i32
                            || k.dim(2) != v.dim(2)
                            || k.dim(3) != kd as i32
                            || v.dim(3) != vd as i32
                            || k.dtype() != config.dtype
                            || v.dtype() != config.dtype
                            || seen > config.max_seq_len
                            || filled > k.dim(2) as usize
                            || filled > seen
                            || evicted > seen
                        {
                            return Err(Exception::custom(format!(
                                "KV cache import: invalid dense tensor shape/dtype/bounds k={:?}({:?}) v={:?}({:?}) (filled={filled}, seen={seen}, evicted={evicted}, max_seq_len={})",
                                k.shape(),
                                k.dtype(),
                                v.shape(),
                                v.dtype(),
                                config.max_seq_len,
                            )));
                        }
                        cache.layer_caches[idx] =
                            DenseLayer::from_exported(k, v, filled, seen, evicted);
                    }
                    ExportedLayerMeta::Affine { .. }
                    | ExportedLayerMeta::TurboUniform { .. }
                    | ExportedLayerMeta::TurboMixed { .. } => {
                        return Err(Exception::custom(
                            "KV cache import: non-dense layer metadata for dense cache",
                        ));
                    }
                }
            }
        }
        Ok(cache)
    }
}

/// Per-layer metadata recorded alongside exported safetensors shards.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedLayerMeta {
    /// Layer had not received any tokens.
    Empty,
    /// Dense / sliding / rotating active key-value slices.
    Dense {
        /// Number of slots filled (`0..filled` active in the tensor slice).
        filled: usize,
        /// Total tokens processed by this layer.
        seen: usize,
        /// Tokens evicted between sinks and tail.
        evicted: usize,
    },
    /// Affine quantized key-value layer.
    Affine {
        /// Number of quantized tokens stored.
        offset: usize,
        /// Raw MLX dtype discriminant of the stored activations.
        dtype_raw: i32,
    },
    /// Uniform TurboQuant (2–4 bit rotated Lloyd-Max) layer.
    TurboUniform {
        /// Batch dimension (`1`).
        batch: usize,
        /// Number of KV heads.
        heads: usize,
        /// Key head dimension.
        dim: usize,
        /// Value head dimension.
        value_dim: usize,
        /// Raw MLX dtype discriminant of dense sink/ring activations.
        dtype_raw: i32,
        /// Total logical tokens stored in this layer.
        offset: usize,
        /// Active compressed tokens held in packed cold buffers.
        cold_len: usize,
        /// Dense attention-sink capacity.
        sink_capacity: usize,
        /// Active dense attention sinks.
        sink_len: usize,
        /// Dense recent-ring capacity.
        ring_capacity: usize,
        /// Active tokens in the recent ring (serialized unwrapped).
        ring_len: usize,
        /// Whether a key-conditioning center vector is stored.
        has_frame_center: bool,
        /// Whether a per-channel key-conditioning scale vector is stored.
        has_frame_scale: bool,
        /// Deterministic Haar-orthogonal rotation seed.
        rotation_seed: u64,
        /// Bits per quantized key coordinate.
        key_bits: u8,
        /// Bits per quantized value coordinate.
        value_bits: u8,
    },
    /// Mixed-precision TurboQuant (outlier-split 2.5/3.5-bit) layer.
    TurboMixed {
        /// Batch dimension (`1`).
        batch: usize,
        /// Number of KV heads.
        heads: usize,
        /// Key head dimension.
        dim: usize,
        /// Value head dimension.
        value_dim: usize,
        /// Raw MLX dtype discriminant of dense sink/ring activations.
        dtype_raw: i32,
        /// Total logical tokens stored in this layer.
        offset: usize,
        /// Active compressed tokens in outlier cold buffers.
        cold_len_out: usize,
        /// Active compressed tokens in regular cold buffers.
        cold_len_reg: usize,
        /// Dense attention-sink capacity.
        sink_capacity: usize,
        /// Active dense attention sinks.
        sink_len: usize,
        /// Dense recent-ring capacity.
        ring_capacity: usize,
        /// Active tokens in the recent ring (serialized unwrapped).
        ring_len: usize,
        /// Whether outlier key-conditioning center is stored.
        has_frame_center_out: bool,
        /// Whether outlier per-channel key scale is stored.
        has_frame_scale_out: bool,
        /// Whether regular key-conditioning center is stored.
        has_frame_center_reg: bool,
        /// Whether regular per-channel key scale is stored.
        has_frame_scale_reg: bool,
        /// Deterministic Haar-orthogonal rotation seed.
        rotation_seed: u64,
        /// Regular key channel bits.
        key_regular_bits: u8,
        /// Outlier key channel bits.
        key_outlier_bits: u8,
        /// Number of outlier key channels.
        key_outlier_count: usize,
        /// Regular value channel bits.
        value_regular_bits: u8,
        /// Outlier value channel bits.
        value_outlier_bits: u8,
        /// Number of outlier value channels.
        value_outlier_count: usize,
    },
}

/// Exported active tensors and bookkeeping for persisting a [`KVCache`].
#[derive(Debug)]
pub struct ExportedKVCache {
    /// Named active arrays to store in a `.safetensors` file.
    pub tensors: Vec<(String, Array)>,
    /// Total tokens processed by the cache.
    pub total_tokens: usize,
    /// First layer that recorded token counts.
    pub token_count_layer: Option<usize>,
    /// Per-layer reconstruction metadata.
    pub layers: Vec<ExportedLayerMeta>,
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

#[cfg(test)]
mod sliding_surgery_tests {
    use super::*;
    use pmetal_runtime::compat::Dtype;

    #[test]
    fn trim_sliding_window_and_evict_range_preserve_sinks_tail_and_rope_offset() {
        // Hybrid 4-layer cache: layers 0,1,2 stay empty (GDN); layer 3 holds attention KV.
        let cfg = KVCacheConfig::new(4, 16, 1, 2).with_dtype(Dtype::Float32);
        let mut cache = KVCache::new(cfg);

        // Append 12 tokens with distinguishable values: token i -> [i, i + 100].
        let mut k_vals = Vec::with_capacity(24);
        let mut v_vals = Vec::with_capacity(24);
        for i in 0..12 {
            k_vals.push(i as f32);
            k_vals.push(i as f32 + 100.0);
            v_vals.push(-(i as f32));
            v_vals.push(i as f32 + 200.0);
        }
        let k = Array::from_f32_slice(&k_vals, &[1, 1, 12, 2]);
        let v = Array::from_f32_slice(&v_vals, &[1, 1, 12, 2]);
        let _ = cache.update_and_fetch(3, &k, &v).expect("append 12");
        assert_eq!(cache.seq_len(), 12);
        assert_eq!(cache.rope_offset_for(3), 12);

        // Keep 2 sink tokens (0,1) and 4 recent tokens (8,9,10,11) -> evict 6.
        let evicted = cache.trim_sliding_window(2, 4).expect("trim");
        assert_eq!(evicted, 6);
        assert_eq!(cache.seq_len(), 6);
        assert_eq!(cache.rope_offset_for(3), 12);
        assert_eq!(cache.rope_offset_for(0), 0);

        let (ck, cv) = cache.get(3).expect("retained layer 3");
        ck.eval();
        cv.eval();
        assert_eq!(ck.shape(), &[1, 1, 6, 2]);
        let got_k = ck.as_slice::<f32>();
        let got_v = cv.as_slice::<f32>();
        let expected_ids = [0.0f32, 1.0, 8.0, 9.0, 10.0, 11.0];
        for (slot, &tok) in expected_ids.iter().enumerate() {
            assert_eq!(got_k[slot * 2], tok);
            assert_eq!(got_k[slot * 2 + 1], tok + 100.0);
            assert_eq!(got_v[slot * 2], -tok);
            assert_eq!(got_v[slot * 2 + 1], tok + 200.0);
        }

        // Append 8 more tokens (total_tokens=20 > max_seq_len=16, retained=14 <= 16).
        let k2 = Array::from_f32_slice(&[50.0; 16], &[1, 1, 8, 2]);
        let v2 = Array::from_f32_slice(&[60.0; 16], &[1, 1, 8, 2]);
        let _ = cache
            .update_and_fetch(3, &k2, &v2)
            .expect("post-evict append");
        assert_eq!(cache.seq_len(), 14);
        assert_eq!(cache.rope_offset_for(3), 20);
        assert_eq!(cache.total_tokens(), 20);

        // evict_range drops [2..6) cleanly (4 tokens).
        let evicted2 = cache.evict_range(2, 6).expect("evict_range");
        assert_eq!(evicted2, 4);
        assert_eq!(cache.seq_len(), 10);
        assert_eq!(cache.rope_offset_for(3), 20);

        // rollback works post-eviction without underflow.
        assert_eq!(cache.rollback(3), 3);
        assert_eq!(cache.seq_len(), 7);
        assert_eq!(cache.rollback(100), 7);
        assert_eq!(cache.seq_len(), 0);
    }

    #[test]
    fn trim_sliding_window_rejects_windowed_cache() {
        let cfg = KVCacheConfig::new(2, 16, 1, 2)
            .with_dtype(Dtype::Float32)
            .with_mode(CacheMode::SlidingWindow { window_size: 8 });
        let mut cache = KVCache::new(cfg);
        assert!(cache.trim_sliding_window(2, 4).is_err());
    }
}
