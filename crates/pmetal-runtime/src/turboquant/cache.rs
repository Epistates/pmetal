//! [`QuantizedKvCache`]: one attention layer's TurboQuant KV cache.
//!
//! A sequence is stored in three parts, oldest first:
//!
//! ```text
//!  sinks        the first `sink_tokens` tokens, uncompressed
//!  cold         everything older than the recent window, quantized
//!  recent ring  the newest `recent_window` tokens (up to one eviction chunk
//!               more), uncompressed
//! ```
//!
//! The sinks are the tokens attention concentrates on whatever the
//! query is, so they are the ones whose quantization noise is multiplied by
//! the largest weights. The recent window is kept exact for the same reason
//! the first tokens are: locality puts most of the weight there. When the ring
//! fills, its oldest `eviction chunk` tokens are quantized into the cold
//! store in one batch.
//!
//! A decode step attends to all three parts in one pass (see
//! `cpp/bridge_turboquant_attention.cpp`), reading the cold part packed.

use crate::{RuntimeError, RuntimeResult};
use std::sync::Arc;

use crate::InlineArray;
use crate::compat::Dtype;

use super::attention::{DecodeShape, Visibility, decode_attention};
use super::config::{ENCODE_PIECE_TOKENS, FRAME_MIN_TOKENS, TurboQuantConfig};
use super::state::TurboQuantState;
use super::store::{ColdStore, DenseStore, KeyFrame};

/// Shape of what the cache holds, fixed by the first append.
#[derive(Debug, Clone, Copy)]
struct Layout {
    batch: usize,
    heads: usize,
    dim: usize,
    value_dim: usize,
    /// dtype of the uncompressed tokens (that of the first keys appended).
    dtype: i32,
}

impl Layout {
    fn kv_rows(&self) -> usize {
        self.batch * self.heads
    }
}

/// Compressed KV cache of one attention layer.
#[derive(Debug, Clone)]
pub struct QuantizedKvCache {
    /// Tokens cached: sinks, cold and recent together.
    pub offset: usize,
    /// The configuration the cache was built with.
    pub config: TurboQuantConfig,
    /// Rotations and codebooks, shared between the layers of a model.
    pub state: Option<Arc<TurboQuantState>>,
    layout: Option<Layout>,
    cold: Option<ColdStore>,
    dense: Option<DenseStore>,
}

impl QuantizedKvCache {
    /// An empty cache that builds its quantizers on the first append.
    pub fn new(config: TurboQuantConfig) -> Self {
        Self {
            offset: 0,
            config,
            state: None,
            layout: None,
            cold: None,
            dense: None,
        }
    }

    /// An empty cache that uses `state`, built once for the model and shared
    /// by every layer.
    pub fn with_state(config: TurboQuantConfig, state: Arc<TurboQuantState>) -> Self {
        let mut cache = Self::new(config);
        cache.state = Some(state);
        cache
    }

    /// Tokens cached.
    pub fn len(&self) -> usize {
        self.offset
    }

    /// True when nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.offset == 0
    }

    /// Tokens held uncompressed: the sinks and the recent ring.
    pub fn hot_len(&self) -> usize {
        self.dense.as_ref().map_or(0, DenseStore::tokens)
    }

    /// Tokens held quantized.
    pub fn cold_len(&self) -> usize {
        self.cold.as_ref().map_or(0, |c| c.len)
    }

    /// Bytes of device memory the cached tokens occupy (capacity included).
    pub fn nbytes(&self) -> usize {
        let cold = self.cold.as_ref().map_or(0, |c| {
            c.k.packed.nbytes()
                + c.k.scales.nbytes()
                + c.v.packed.nbytes()
                + c.v.scales.nbytes()
                + c.frame.as_ref().map_or(0, |f| {
                    f.center.nbytes() + f.scale.as_ref().map_or(0, InlineArray::nbytes)
                })
        });
        let dense = self
            .dense
            .as_ref()
            .map_or(0, |d| d.keys.nbytes() + d.values.nbytes());
        cold + dense
    }

    /// Forget every cached token, keeping the configuration and the state.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.layout = None;
        self.cold = None;
        self.dense = None;
    }

    /// Snapshot the current dense ring cursor, cold token count, and backing
    /// dense ring handles (zero-cost MLX refcount bump; copy-on-write only
    /// if a subsequent verify pass overwrites them) so speculative rejection
    /// can roll back cleanly even across ring eviction boundaries.
    pub fn checkpoint(&self) -> TurboQuantCheckpoint {
        let (sink_len, ring_start, ring_len, saved_dense_keys, saved_dense_values) =
            match self.dense.as_ref() {
                Some(d) => (
                    d.sink_len,
                    d.ring_start,
                    d.ring_len,
                    Some(d.keys.clone()),
                    Some(d.values.clone()),
                ),
                None => (0, 0, 0, None, None),
            };
        let (cold_len, saved_frame) = match self.cold.as_ref() {
            Some(c) => (c.len, c.frame.clone()),
            None => (0, None),
        };
        TurboQuantCheckpoint {
            offset: self.offset,
            cold_len,
            sink_len,
            ring_start,
            ring_len,
            has_layout: self.layout.is_some(),
            saved_dense_keys,
            saved_dense_values,
            saved_frame,
        }
    }

    /// True when dropping the newest `n` tokens via [`Self::truncate`] leaves
    /// every token up to `self.offset - n` exact without needing to restore
    /// evicted ring slots from `checkpoint`.
    pub fn can_truncate_exact(&self, checkpoint: &TurboQuantCheckpoint, n: usize) -> bool {
        if self.offset < checkpoint.offset || n > self.offset - checkpoint.offset {
            return false;
        }
        self.cold_len() == checkpoint.cold_len
            && self.dense.as_ref().map_or(0, |d| d.ring_start) == checkpoint.ring_start
            && self.dense.as_ref().map_or(0, |d| d.sink_len) >= checkpoint.sink_len
    }

    /// Restore this cache to the exact state captured by `checkpoint`.
    pub fn restore_checkpoint(&mut self, checkpoint: &TurboQuantCheckpoint) {
        if !checkpoint.has_layout {
            self.reset();
            return;
        }
        self.offset = checkpoint.offset;
        if let Some(cold) = self.cold.as_mut() {
            cold.len = checkpoint.cold_len;
            cold.frame = checkpoint.saved_frame.clone();
        }
        if let Some(dense) = self.dense.as_mut() {
            dense.sink_len = checkpoint.sink_len;
            dense.ring_start = checkpoint.ring_start;
            dense.ring_len = checkpoint.ring_len;
            if let (Some(k), Some(v)) = (
                checkpoint.saved_dense_keys.as_ref(),
                checkpoint.saved_dense_values.as_ref(),
            ) {
                dense.keys = k.clone();
                dense.values = v.clone();
            }
        }
    }

    /// Roll back `n` tokens using `checkpoint`: full restore when returning
    /// to `checkpoint.offset`, exact O(1) cursor truncate when no ring
    /// eviction occurred during verify, or clean full restore if eviction
    /// invalidated the ring cursor.
    ///
    /// Returns the number of tokens removed.
    pub fn rollback_to_checkpoint(&mut self, checkpoint: &TurboQuantCheckpoint, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let appended = self.offset.saturating_sub(checkpoint.offset);
        if n >= appended && self.offset >= checkpoint.offset {
            self.restore_checkpoint(checkpoint);
            return appended;
        }
        if self.can_truncate_exact(checkpoint, n) {
            return self.truncate(n);
        }
        self.truncate(n)
    }

    /// Take back the newest `n` tokens (all of them if fewer are cached) and
    /// return how many went: the speculative-decoding rollback.
    ///
    /// The ring gives its tokens back exact; tokens already quantized stay
    /// quantized, so after a deep cut the newest tokens are no longer the
    /// exact ones. The sinks are only touched once everything after them is
    /// gone.
    pub fn truncate(&mut self, n: usize) -> usize {
        let n = n.min(self.offset);
        if n == self.offset {
            self.reset();
            return n;
        }
        let mut left = n;
        if let Some(dense) = self.dense.as_mut() {
            left -= dense.drop_newest_ring(left);
        }
        if let Some(cold) = self.cold.as_mut() {
            left -= cold.drop_newest(left);
        }
        if let Some(dense) = self.dense.as_mut() {
            left -= dense.drop_newest_sinks(left);
        }
        debug_assert_eq!(left, 0, "{n} tokens taken back from {} cached", self.offset);
        self.offset -= n;
        n
    }

    /// An independent copy that shares storage with this cache until either
    /// side appends. MLX arrays are immutable values and every write makes a
    /// new one, so this costs a reference count per array, however long the
    /// cached sequence: the cheap prefix share a serving prefix cache needs.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Append mutable references to every live GPU array backing this cache
    /// into `out` so a multi-layer model can evaluate and detach all layers
    /// in a single batched GPU submission via
    /// [`crate::inline_array::eval_and_detach_many`].
    pub fn collect_gpu_state_mut<'a>(&'a mut self, out: &mut Vec<&'a mut InlineArray>) {
        if let Some(cold) = self.cold.as_mut() {
            out.extend(cold.arrays_mut());
        }
        if let Some(dense) = self.dense.as_mut() {
            out.extend(dense.arrays_mut());
        }
    }

    /// Cut the lazy graph behind the cached arrays by evaluating them.
    pub fn eval_and_detach_gpu_state(&mut self) {
        let mut pending: Vec<&mut InlineArray> = Vec::new();
        self.collect_gpu_state_mut(&mut pending);
        if !pending.is_empty() {
            crate::inline_array::eval_and_detach_many(&mut pending);
        }
    }

    fn ensure_layout(&mut self, keys: &InlineArray, values: &InlineArray) -> RuntimeResult<Layout> {
        if keys.ndim() != 4 || values.ndim() != 4 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: expected [B, H, S, D] keys and values, got {} and {} dimensions",
                keys.ndim(),
                values.ndim()
            )));
        }
        if keys.dim(0) != values.dim(0)
            || keys.dim(1) != values.dim(1)
            || keys.dim(2) != values.dim(2)
        {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: keys {:?} and values {:?} disagree on batch, heads or length",
                keys.shape(),
                values.shape()
            )));
        }
        let seen = (
            keys.dim(0) as usize,
            keys.dim(1) as usize,
            keys.dim(3) as usize,
            values.dim(3) as usize,
        );
        if seen.2 % 4 != 0 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: the key head dimension must be a multiple of 4, got {}",
                seen.2
            )));
        }
        if let Some(layout) = self.layout {
            if (layout.batch, layout.heads, layout.dim, layout.value_dim) != seen {
                return Err(RuntimeError::Config(format!(
                    "TurboQuant: the cache holds [{}, {}, *, {}] keys and [.., {}] values, \
                 cannot append [{}, {}, *, {}] keys and [.., {}] values",
                    layout.batch,
                    layout.heads,
                    layout.dim,
                    layout.value_dim,
                    seen.0,
                    seen.1,
                    seen.2,
                    seen.3
                )));
            }
            return Ok(layout);
        }
        let layout = Layout {
            batch: seen.0,
            heads: seen.1,
            dim: seen.2,
            value_dim: seen.3,
            dtype: keys.dtype_raw(),
        };
        let state = match &self.state {
            Some(state) => Arc::clone(state),
            None => {
                let state = Arc::new(TurboQuantState::new(
                    layout.dim,
                    layout.value_dim,
                    self.config,
                )?);
                self.state = Some(Arc::clone(&state));
                state
            }
        };
        if state.keys.dim() != layout.dim || state.values.dim() != layout.value_dim {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: the shared state quantizes {}-wide keys and {}-wide values, \
             the cache is being given {} and {}",
                state.keys.dim(),
                state.values.dim(),
                layout.dim,
                layout.value_dim
            )));
        }
        let ring_capacity = self.config.ring_capacity()?;
        self.dense = Some(DenseStore::new(
            layout.kv_rows(),
            layout.dim,
            layout.value_dim,
            layout.dtype,
            self.config.sink_tokens,
            ring_capacity,
        ));
        self.cold = Some(ColdStore::empty(
            layout.kv_rows(),
            &state.keys,
            &state.values,
        ));
        // `empty` is a placeholder with room for one token; the first append
        // allocates for real.
        if let Some(cold) = self.cold.as_mut() {
            cold.len = 0;
        }
        self.layout = Some(layout);
        Ok(layout)
    }

    /// Append `[B, H, S, D]` keys and `[B, H, S, Dv]` values.
    pub fn append(&mut self, keys: &InlineArray, values: &InlineArray) -> RuntimeResult<()> {
        let layout = self.ensure_layout(keys, values)?;
        let seq = keys.dim(2) as usize;
        if seq == 0 {
            return Ok(());
        }
        let kv_rows = layout.kv_rows() as i32;
        let keys = keys
            .as_dtype(layout.dtype)
            .reshape(&[kv_rows, seq as i32, layout.dim as i32]);
        let values =
            values
                .as_dtype(layout.dtype)
                .reshape(&[kv_rows, seq as i32, layout.value_dim as i32]);

        let (sink_room, ring_capacity, ring_len, window) = {
            let dense = self
                .dense
                .as_ref()
                .expect("dense store exists after layout");
            (
                dense.sink_room(),
                dense.ring_capacity,
                dense.ring_len,
                self.config.recent_window,
            )
        };
        let to_sink = seq.min(sink_room);
        if to_sink > 0 {
            let dense = self.dense.as_mut().expect("dense store");
            dense.push(
                &slice_tokens(&keys, layout, 0, to_sink, true),
                &slice_tokens(&values, layout, 0, to_sink, false),
                to_sink,
            );
        }
        let rest = seq - to_sink;
        if rest > 0 {
            let rest_k = slice_tokens(&keys, layout, to_sink, seq, true);
            let rest_v = slice_tokens(&values, layout, to_sink, seq, false);
            match window {
                None => {
                    let conditioned = self.config.conditions_keys();
                    let need_frame =
                        conditioned && self.cold.as_ref().is_some_and(|c| c.frame.is_none());
                    if need_frame && ring_len + rest < FRAME_MIN_TOKENS {
                        // Buffer short prompts in the dense store until enough
                        // tokens accumulate to calibrate a real KeyFrame.
                        self.push_ring(&rest_k, &rest_v, rest);
                    } else if need_frame && ring_len > 0 {
                        let (prev_k, prev_v) =
                            self.dense.as_mut().expect("dense store").evict(ring_len);
                        let all_k = prev_k.concatenate_2(&rest_k, 1);
                        let all_v = prev_v.concatenate_2(&rest_v, 1);
                        self.compress(&all_k, &all_v, ring_len + rest)?;
                    } else {
                        self.compress(&rest_k, &rest_v, rest)?;
                    }
                }
                Some(window) => {
                    if ring_len + rest > ring_capacity {
                        if rest >= window {
                            // The new tokens alone fill the window: everything
                            // already in the ring goes cold, then all of the new
                            // tokens but the last `window`.
                            self.evict_ring(ring_len)?;
                            let direct = rest - window;
                            if direct > 0 {
                                self.compress(
                                    &slice_tokens(&rest_k, layout, 0, direct, true),
                                    &slice_tokens(&rest_v, layout, 0, direct, false),
                                    direct,
                                )?;
                            }
                            self.push_ring(
                                &slice_tokens(&rest_k, layout, direct, rest, true),
                                &slice_tokens(&rest_v, layout, direct, rest, false),
                                window,
                            );
                        } else {
                            self.evict_ring(ring_len + rest - window)?;
                            self.push_ring(&rest_k, &rest_v, rest);
                        }
                    } else {
                        self.push_ring(&rest_k, &rest_v, rest);
                    }
                }
            }
        }
        self.offset += seq;
        Ok(())
    }

    fn push_ring(&mut self, keys: &InlineArray, values: &InlineArray, n: usize) {
        self.dense
            .as_mut()
            .expect("dense store")
            .push(keys, values, n);
    }

    /// Move the `n` oldest recent tokens into the cold store.
    fn evict_ring(&mut self, n: usize) -> RuntimeResult<()> {
        if n == 0 {
            return Ok(());
        }
        let (keys, values) = self.dense.as_mut().expect("dense store").evict(n);
        self.compress(&keys, &values, n)
    }

    /// Quantize `n` tokens (`[KV, n, D]` and `[KV, n, Dv]`) onto the cold store.
    fn compress(
        &mut self,
        keys: &InlineArray,
        values: &InlineArray,
        n: usize,
    ) -> RuntimeResult<()> {
        let layout = self.layout.expect("layout");
        let state = Arc::clone(self.state.as_ref().expect("state"));
        let cold = self.cold.as_mut().expect("cold store");
        // One allocation for the whole run, then fixed-size pieces: each is
        // rotated into f32 and packed, and its temporaries are released
        // before the next, so a long prompt never holds more than a piece's.
        cold.reserve(&state.keys, &state.values, n);
        let conditioned = self.config.conditions_keys();
        if conditioned && cold.frame.is_none() {
            // Calibrated on the first tokens that go cold. Any frame gives
            // exact attention; this one removes the component the keys share
            // and evens out the channels, which is what it is for. A frame
            // taken from a few tokens would be mostly those tokens' own
            // content, which it would then add to every later key, so a
            // first run that short is stored as it is.
            cold.frame = Some(if n < FRAME_MIN_TOKENS {
                KeyFrame::calibrate(
                    &InlineArray::zeros(
                        &[layout.kv_rows() as i32, 1, layout.dim as i32],
                        Dtype::Float32.as_i32(),
                    ),
                    false,
                    false,
                )
            } else {
                let first = n.min(ENCODE_PIECE_TOKENS);
                KeyFrame::calibrate(
                    &keys.slice(
                        &[0, 0, 0],
                        &[layout.kv_rows() as i32, first as i32, layout.dim as i32],
                    ),
                    self.config.center_keys,
                    self.config.scale_key_channels,
                )
            });
        }
        let mut done = 0;
        while done < n {
            let piece = (n - done).min(ENCODE_PIECE_TOKENS);
            let rows = (layout.kv_rows() * piece) as i32;
            let take = |a: &InlineArray, width: usize| {
                a.slice(
                    &[0, done as i32, 0],
                    &[layout.kv_rows() as i32, (done + piece) as i32, width as i32],
                )
            };
            let take_keys = {
                let k = take(keys, layout.dim);
                match &cold.frame {
                    Some(frame) => frame.apply(&k),
                    None => k,
                }
            }
            .reshape(&[rows, layout.dim as i32]);
            let take_values =
                take(values, layout.value_dim).reshape(&[rows, layout.value_dim as i32]);
            let k = state.keys.encode(&take_keys)?;
            let v = state.values.encode(&take_values)?;
            cold.append(&state.keys, &state.values, &k, &v, piece);
            if n > ENCODE_PIECE_TOKENS {
                let mut pending = cold.arrays_mut();
                crate::inline_array::eval_and_detach_many(&mut pending);
            }
            done += piece;
        }
        Ok(())
    }

    /// Append one token and return the attention output of `queries` over the
    /// whole cache, `[B, Hq, 1, Dv]`. `keys` and `values` are `[B, H, 1, D]`.
    pub fn append_and_compute_attention(
        &mut self,
        queries: &InlineArray,
        keys: &InlineArray,
        values: &InlineArray,
        scale: f32,
    ) -> RuntimeResult<InlineArray> {
        if keys.ndim() != 4 || keys.dim(2) != 1 || values.dim(2) != 1 || queries.dim(2) != 1 {
            return Err(RuntimeError::Config(
                "TurboQuant direct attention requires [B, H, 1, D] single-token decode inputs"
                    .to_string(),
            ));
        }
        self.append(keys, values)?;
        self.compute_attention(queries, scale, 0, None)
    }

    /// Attention of one query token per head, `queries` `[B, Hq, 1, D]`, over
    /// the cached tokens at absolute positions `first_token..`, without
    /// appending anything. `sink_logits` is one logit per query head that
    /// joins the softmax normaliser without contributing a value.
    pub fn compute_attention(
        &self,
        queries: &InlineArray,
        scale: f32,
        first_token: usize,
        sink_logits: Option<&InlineArray>,
    ) -> RuntimeResult<InlineArray> {
        let layout = self.layout.ok_or_else(|| {
            RuntimeError::Config("TurboQuant: attention over an empty cache".to_string())
        })?;
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| RuntimeError::Config("TurboQuant: no state".to_string()))?;
        if queries.ndim() != 4 || queries.dim(2) != 1 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant decode attention takes [B, Hq, 1, D] queries, got {:?}",
                queries.shape()
            )));
        }
        if queries.dim(0) as usize != layout.batch || queries.dim(3) as usize != layout.dim {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: queries {:?} do not fit a cache of [{}, {}, *, {}]",
                queries.shape(),
                layout.batch,
                layout.heads,
                layout.dim
            )));
        }
        if queries.dim(1) as usize % layout.heads != 0 {
            return Err(RuntimeError::Config(format!(
                "TurboQuant: {} query heads is not a multiple of {} KV heads",
                queries.dim(1),
                layout.heads
            )));
        }
        let dense = self.dense.as_ref().expect("dense store");
        // Nothing quantized yet, nothing masked: the tokens are dense and
        // contiguous (the sinks, then the ring, which has not been evicted
        // from), so MLX's own SDPA reads them in place.
        if self.cold_len() == 0 && first_token == 0 && dense.tokens() > 0 {
            return self.dense_only_attention(queries, scale, sink_logits, layout, dense);
        }
        let shape = DecodeShape {
            batch: layout.batch,
            q_heads: queries.dim(1) as usize,
            kv_heads: layout.heads,
            dim: layout.dim,
            value_dim: layout.value_dim,
        };
        decode_attention(
            queries,
            scale,
            Visibility {
                first_token,
                sink_logits,
            },
            &shape,
            &state.keys,
            &state.values,
            self.cold.as_ref().filter(|c| c.len > 0),
            self.dense.as_ref().expect("dense store"),
        )
    }

    /// Decode attention when every cached token is dense: MLX's fused SDPA
    /// over the first `tokens` slots of the dense store.
    fn dense_only_attention(
        &self,
        queries: &InlineArray,
        scale: f32,
        sink_logits: Option<&InlineArray>,
        layout: Layout,
        dense: &DenseStore,
    ) -> RuntimeResult<InlineArray> {
        let tokens = dense.tokens() as i32;
        let view = |store: &InlineArray, width: usize| -> InlineArray {
            let used = store
                .slice(&[0, 0, 0], &[layout.kv_rows() as i32, tokens, width as i32])
                .reshape(&[
                    layout.batch as i32,
                    layout.heads as i32,
                    tokens,
                    width as i32,
                ]);
            if used.dtype_raw() == queries.dtype_raw() {
                used
            } else {
                used.as_dtype(queries.dtype_raw())
            }
        };
        let keys = view(&dense.keys, layout.dim);
        let values = view(&dense.values, layout.value_dim);
        let out = match sink_logits {
            None => queries.sdpa(&keys, &values, scale, ""),
            Some(sinks) => queries.sdpa_with_sinks(
                &keys,
                &values,
                scale,
                "",
                None,
                &sinks.as_dtype(Dtype::Float32.as_i32()),
            ),
        };
        crate::error::check_last_error()?;
        Ok(out)
    }

    /// Every cached key as `[B, H, T, D]`, in the dtype the keys were appended
    /// in: the sinks and recent tokens exact, the rest dequantized.
    pub fn dequantize_keys(&self) -> Option<InlineArray> {
        self.dequantized(true)
    }

    /// Every cached value as `[B, H, T, Dv]`; see [`Self::dequantize_keys`].
    pub fn dequantize_values(&self) -> Option<InlineArray> {
        self.dequantized(false)
    }

    fn dequantized(&self, keys: bool) -> Option<InlineArray> {
        let layout = self.layout?;
        let state = self.state.as_ref()?;
        let dense = self.dense.as_ref()?;
        let cold = self.cold.as_ref().filter(|c| c.len > 0);
        let cold_part = match cold {
            Some(c) => {
                let (k, v) = c.dequantize(&state.keys, &state.values).ok()?;
                Some(if keys { k } else { v }.as_dtype(layout.dtype))
            }
            None => None,
        };
        let ordered = dense.ordered().map(|(k, v)| if keys { k } else { v });
        // Sinks first, then the cold store, then the ring.
        let sinks = dense.sink_len;
        let width = if keys { layout.dim } else { layout.value_dim };
        let parts: Vec<InlineArray> = match (ordered, cold_part) {
            (Some(all), Some(cold)) => {
                let kv = layout.kv_rows() as i32;
                let total = dense.tokens() as i32;
                let sink = all.slice(&[0, 0, 0], &[kv, sinks as i32, width as i32]);
                let ring = all.slice(&[0, sinks as i32, 0], &[kv, total, width as i32]);
                let mut parts = Vec::new();
                if sinks > 0 {
                    parts.push(sink);
                }
                parts.push(cold);
                if total as usize > sinks {
                    parts.push(ring);
                }
                parts
            }
            (Some(all), None) => vec![all],
            (None, Some(cold)) => vec![cold],
            (None, None) => return None,
        };
        let mut iter = parts.into_iter();
        let mut out = iter.next()?;
        for part in iter {
            out = out.concatenate_2(&part, 1);
        }
        Some(out.reshape(&[
            layout.batch as i32,
            layout.heads as i32,
            self.offset as i32,
            width as i32,
        ]))
    }

    /// Export zero-copy packed/dense/frame arrays and ring metadata for
    /// loading into a batched TurboQuant cache without dequantizing.
    pub fn export_snapshot(&self) -> Option<UniformTurboSnapshot> {
        let layout = self.layout?;
        let state = Arc::clone(self.state.as_ref()?);
        let cold = self.cold.as_ref()?;
        let dense = self.dense.as_ref()?;
        let (frame_center, frame_scale) = match &cold.frame {
            Some(f) => (Some(f.center.clone()), f.scale.clone()),
            None => (None, None),
        };
        Some(UniformTurboSnapshot {
            batch: layout.batch,
            heads: layout.heads,
            dim: layout.dim,
            value_dim: layout.value_dim,
            dtype: layout.dtype,
            offset: self.offset,
            state,
            k_packed: cold.k.packed.clone(),
            k_scale: cold.k.scales.clone(),
            v_packed: cold.v.packed.clone(),
            v_scale: cold.v.scales.clone(),
            cold_len: cold.len,
            cold_capacity: cold.capacity,
            frame_center,
            frame_scale,
            dense_keys: dense.keys.clone(),
            dense_values: dense.values.clone(),
            dense_capacity: dense.capacity,
            sink_capacity: dense.sink_capacity,
            sink_len: dense.sink_len,
            ring_capacity: dense.ring_capacity,
            ring_start: dense.ring_start,
            ring_len: dense.ring_len,
        })
    }

    /// Dtype of the uncompressed tokens, once something has been appended.
    pub fn dtype(&self) -> Option<Dtype> {
        self.layout.map(|l| Dtype::from_raw(l.dtype))
    }
}

/// Snapshot of a [`QuantizedKvCache`] taken before speculative verification.
///
/// Captures the dense ring cursor (`sink_len`, `ring_start`, `ring_len`),
/// cold token count (`cold_len`), key-conditioning frame, and copy-on-write
/// MLX references to the dense ring tensors.
#[derive(Debug, Clone)]
pub struct TurboQuantCheckpoint {
    pub offset: usize,
    pub cold_len: usize,
    pub sink_len: usize,
    pub ring_start: usize,
    pub ring_len: usize,
    has_layout: bool,
    saved_dense_keys: Option<InlineArray>,
    saved_dense_values: Option<InlineArray>,
    saved_frame: Option<KeyFrame>,
}

/// Zero-copy snapshot of a populated uniform [`QuantizedKvCache`].
#[derive(Debug, Clone)]
pub struct UniformTurboSnapshot {
    pub batch: usize,
    pub heads: usize,
    pub dim: usize,
    pub value_dim: usize,
    pub dtype: i32,
    pub offset: usize,
    pub state: Arc<TurboQuantState>,
    pub k_packed: InlineArray,
    pub k_scale: InlineArray,
    pub v_packed: InlineArray,
    pub v_scale: InlineArray,
    pub cold_len: usize,
    pub cold_capacity: usize,
    pub frame_center: Option<InlineArray>,
    pub frame_scale: Option<InlineArray>,
    pub dense_keys: InlineArray,
    pub dense_values: InlineArray,
    pub dense_capacity: usize,
    pub sink_capacity: usize,
    pub sink_len: usize,
    pub ring_capacity: usize,
    pub ring_start: usize,
    pub ring_len: usize,
}

/// Tokens `lo..hi` of a `[KV, S, width]` array.
fn slice_tokens(a: &InlineArray, layout: Layout, lo: usize, hi: usize, keys: bool) -> InlineArray {
    let width = if keys { layout.dim } else { layout.value_dim };
    a.slice(
        &[0, lo as i32, 0],
        &[layout.kv_rows() as i32, hi as i32, width as i32],
    )
}

#[cfg(test)]
mod tests {
    use super::super::kernels::{self, PartialsArgs, param};
    use super::super::reference_tests::{Workload, relative_error, to_host};
    use super::*;

    #[test]
    fn lds_guard_accepts_g32_d256_half4_and_rejects_overflow() {
        // `lds_q` holds `G * D` half values (2 bytes/elem):
        //   G=32, D=256, kbits=4, vbits=4 -> 32*256*2 + 4*(16+16) = 16512 <= 32768.
        let dim = 256usize;
        let value_dim = 32usize;
        let key_bits = 4u8;
        let value_bits = 4u8;
        let words_k = (dim * usize::from(key_bits)).div_ceil(32) as i32;
        let words_v = (value_dim * usize::from(value_bits)).div_ceil(32) as i32;
        let f32_dt = Dtype::Float32.as_i32();
        let u32_dt = Dtype::Uint32.as_i32();

        let make_args = |groups: usize| {
            let q = InlineArray::zeros(&[groups as i32, dim as i32], f32_dt);
            let q_rot = InlineArray::zeros(&[groups as i32, dim as i32], f32_dt);
            let k_packed = InlineArray::zeros(&[1, 4, words_k], u32_dt);
            let k_scale = InlineArray::ones(&[1, 4], f32_dt);
            let v_packed = InlineArray::zeros(&[1, 4, words_v], u32_dt);
            let v_scale = InlineArray::ones(&[1, 4], f32_dt);
            let cb_k = InlineArray::zeros(&[1 << key_bits], f32_dt);
            let cb_v = InlineArray::zeros(&[1 << value_bits], f32_dt);
            let dense_k = InlineArray::zeros(&[1, 4, dim as i32], f32_dt);
            let dense_v = InlineArray::zeros(&[1, 4, value_dim as i32], f32_dt);
            let center = InlineArray::zeros(&[1, dim as i32], f32_dt);
            let mut p = [0i32; param::COUNT];
            p[param::COLD_TOKENS] = 4;
            p[param::RING_CAPACITY] = 4;
            p[param::TOKENS_PER_BLOCK] = 128;
            p[param::COLD_BLOCKS] = 1;
            p[param::SCALE_BITS] =
                ((1.0_f32 / (dim as f32).sqrt()) * std::f32::consts::LOG2_E).to_bits() as i32;
            p[param::COLD_CAPACITY] = 4;
            p[param::DENSE_CAPACITY] = 4;
            p[param::TOTAL_BLOCKS] = 1;
            let params = InlineArray::from_i32_slice(&p);
            (
                q, q_rot, k_packed, k_scale, v_packed, v_scale, cb_k, cb_v, dense_k, dense_v,
                params, center,
            )
        };

        let (q, q_rot, kp, ks, vp, vs, cbk, cbv, dk, dv, params, center) = make_args(32);
        let partials = kernels::attention_partials(&PartialsArgs {
            q: &q,
            q_rot: &q_rot,
            k_packed: &kp,
            k_scale: &ks,
            v_packed: &vp,
            v_scale: &vs,
            cb_k: &cbk,
            cb_v: &cbv,
            dense_k: &dk,
            dense_v: &dv,
            params: &params,
            center: &center,
            dim,
            value_dim,
            key_bits,
            value_bits,
            kv_heads: 1,
            groups: 32,
            n_rows: 32,
            n_kv_rows: 1,
            n_blocks: 1,
        })
        .expect("G=32, D=256 (16512 B LDS) must pass host LDS guard");
        partials.m.eval();
        partials.acc.eval();
        crate::check_unobserved_error().expect("G=32, D=256 kernel should execute cleanly");

        // G=64, D=256 -> 64*256*2 + 128 = 32896 > 32768 must still be rejected.
        let (q, q_rot, kp, ks, vp, vs, cbk, cbv, dk, dv, params, center) = make_args(64);
        let err = crate::expect_runtime_errors(|| {
            kernels::attention_partials(&PartialsArgs {
                q: &q,
                q_rot: &q_rot,
                k_packed: &kp,
                k_scale: &ks,
                v_packed: &vp,
                v_scale: &vs,
                cb_k: &cbk,
                cb_v: &cbv,
                dense_k: &dk,
                dense_v: &dv,
                params: &params,
                center: &center,
                dim,
                value_dim,
                key_bits,
                value_bits,
                kv_heads: 1,
                groups: 64,
                n_rows: 64,
                n_kv_rows: 1,
                n_blocks: 1,
            })
        })
        .err()
        .expect("G=64, D=256 exceeds 32 KiB threadgroup memory");
        assert!(
            err.to_string().contains("threadgroup memory"),
            "unexpected error: {err}"
        );
        crate::check_unobserved_error().expect("no unobserved error left behind");
    }

    #[test]
    fn centred_multi_block_cold_attention_skips_redundant_shift_accurately() {
        // 500 tokens with recent_window=32, sink_tokens=4 leaves ~464 cold tokens
        // across >= 4 cold Split-K blocks (blk == 0 and blk > 0) plus a dense block.
        let w = Workload::new(1, 4, 2, 500, 64, 31).with_key_bias(18.0, 32);
        let cfg = TurboQuantConfig::uniform(8, 8)
            .with_recent_window(Some(32))
            .with_sink_tokens(4)
            .with_center_keys(true);
        let mut cache = QuantizedKvCache::new(cfg);
        cache
            .append(&w.kv_slice(false, 0, 500), &w.kv_slice(true, 0, 500))
            .expect("append");
        assert!(cache.cold_len() > 256, "need multiple cold Split-K blocks");
        let out = cache
            .compute_attention(&w.queries_array(), w.scale(), 0, None)
            .expect("compute_attention");
        let k = to_host(&cache.dequantize_keys().expect("dequantize_keys"));
        let v = to_host(&cache.dequantize_values().expect("dequantize_values"));
        let want = w.reference_over(&k, &v, 500, 500);
        let err = relative_error(&to_host(&out), &want);
        assert!(
            err < 3e-3,
            "multi-block centred cold attention relative error too high: {err:.3e}"
        );
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn collect_gpu_state_mut_batches_multi_layer_detach_into_single_eval() {
        let cfg = TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(32))
            .with_sink_tokens(4)
            .with_center_keys(true);
        let state = Arc::new(TurboQuantState::new(64, 64, cfg).expect("state"));
        let w = Workload::new(1, 2, 2, 120, 64, 17);

        let mut layers: Vec<QuantizedKvCache> = (0..4)
            .map(|_| QuantizedKvCache::with_state(cfg, Arc::clone(&state)))
            .collect();
        for layer in &mut layers {
            layer
                .append(&w.kv_slice(false, 0, 120), &w.kv_slice(true, 0, 120))
                .expect("append");
        }

        let mut pending: Vec<&mut InlineArray> = Vec::new();
        for layer in &mut layers {
            layer.collect_gpu_state_mut(&mut pending);
        }
        // Each layer has 4 cold arrays + 2 dense arrays (+ 1 center frame array).
        assert!(
            pending.len() >= 4 * 6,
            "expected all layers' cold+dense arrays collected, got {}",
            pending.len()
        );
        crate::inline_array::eval_and_detach_many(&mut pending);

        for layer in &layers {
            assert_eq!(layer.len(), 120);
            let out = layer
                .compute_attention(&w.queries_array(), w.scale(), 0, None)
                .expect("attention after batched detach");
            out.eval();
        }
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn checkpoint_rollback_restores_exact_state_across_ring_eviction() {
        let cfg = TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(16))
            .with_sink_tokens(4)
            .with_center_keys(true);
        let state = Arc::new(TurboQuantState::new(64, 64, cfg).expect("state"));
        // `recent_window=16` has `eviction_chunk=16`, so `ring_capacity=32`
        // (+ 4 sinks = 36 dense slots before first eviction).
        let w = Workload::new(1, 2, 2, 64, 64, 99);

        let mut cache = QuantizedKvCache::with_state(cfg, Arc::clone(&state));
        let empty_cp = cache.checkpoint();
        cache
            .append(&w.kv_slice(false, 0, 12), &w.kv_slice(true, 0, 12))
            .expect("initial append");
        cache.restore_checkpoint(&empty_cp);
        assert!(cache.is_empty());

        // Fill sinks (4) + most of ring (30 of 32), leaving cold empty.
        cache
            .append(&w.kv_slice(false, 0, 34), &w.kv_slice(true, 0, 34))
            .expect("prefill");
        assert_eq!(cache.offset, 34);
        assert_eq!(cache.cold_len(), 0);
        let cp = cache.checkpoint();
        let before_k = to_host(&cache.dequantize_keys().unwrap());
        let before_out = to_host(
            &cache
                .compute_attention(&w.queries_array(), w.scale(), 0, None)
                .unwrap(),
        );

        // Append 12 tokens: 30 + 12 = 42 > 32, forcing ring eviction into cold
        // store and calibrating KeyFrame.
        cache
            .append(&w.kv_slice(false, 34, 46), &w.kv_slice(true, 34, 46))
            .expect("verify append");
        assert_eq!(cache.offset, 46);
        assert!(cache.cold_len() > 0);
        assert!(!cache.can_truncate_exact(&cp, 12));

        // Full rejection restores exact pre-eviction ring, cold_len == 0, and keys!
        let rolled = cache.rollback_to_checkpoint(&cp, 12);
        assert_eq!(rolled, 12);
        assert_eq!(cache.offset, 34);
        assert_eq!(cache.cold_len(), 0);
        let after_k = to_host(&cache.dequantize_keys().unwrap());
        let after_out = to_host(
            &cache
                .compute_attention(&w.queries_array(), w.scale(), 0, None)
                .unwrap(),
        );
        assert_eq!(before_k, after_k);
        assert_eq!(before_out, after_out);

        // Partial acceptance without eviction uses exact truncate cleanly.
        let cp2 = cache.checkpoint();
        cache
            .append(&w.kv_slice(false, 34, 36), &w.kv_slice(true, 34, 36))
            .expect("non-evicting append");
        assert!(cache.can_truncate_exact(&cp2, 1));
        assert_eq!(cache.rollback_to_checkpoint(&cp2, 1), 1);
        assert_eq!(cache.offset, 35);
        crate::check_unobserved_error().expect("no bridge op failed");
    }
}
