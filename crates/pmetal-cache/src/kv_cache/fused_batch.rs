//! Fused batched KV cache for continuous-batching decode.
//!
//! # Why this exists
//!
//! The per-slot `BatchKVCache` (`Vec<KVCache>`) runs one forward per slot
//! per decode step. On Apple Silicon a decode step is bound by reading the
//! weights, so `N` forwards read them `N` times. `FusedBatchKVCache` keeps
//! the K/V of every active request in one `[rows, heads, capacity, D]` buffer
//! per layer so the model can run one `[N, 1]` forward per step: the weights
//! are read once for all `N` requests (the iteration-level batching of Orca,
//! Yu et al., OSDI 2022, with the requests' K/V padded to a common length and
//! masked, as a contiguous batch needs).
//!
//! # Layout
//!
//! Per layer:
//! - `layer_keys[i]: [rows, num_kv_heads, capacity, head_dim]`
//! - `layer_values[i]: [rows, num_kv_heads, capacity, value_head_dim]`
//!
//! Per row (one request):
//! - `offsets[layer][row]: usize` — number of valid tokens written so far.
//!
//! The buffers start empty and grow as requests arrive and lengthen: `rows`
//! in steps of [`ROW_STEP`] up to `max_slots`, `capacity` in steps of
//! [`CAPACITY_STEP`] up to the configuration's `max_seq_len`. Memory is
//! therefore `rows * capacity` positions, set by the longest request and the
//! most requests that have been in flight together, not by `max_slots *
//! max_seq_len`. [`release_if_idle`](FusedBatchKVCache::release_if_idle)
//! gives all of it back once no request is running.
//!
//! # Update protocol
//!
//! Each decode step the caller passes:
//! - `active_indices: &[usize]` — batch rows currently being decoded.
//! - `new_k, new_v: [N_active, heads, 1, D]` — freshly projected K/V.
//!
//! `update_and_fetch_batched` returns:
//! - `K: [N_active, heads, T_max, D]`
//! - `V: [N_active, heads, T_max, D_v]`
//! - `mask: Option<[N_active, 1, 1, T_max]>` — additive mask, `-inf` at
//!   positions `t >= new_offset[slot]` (per-slot padding against the shared
//!   `T_max`); `None` when no row is padded, which is always the case for a
//!   lone request.
//!
//! The new tokens go in with one scatter per buffer, in place (the buffer has
//! a single owner while it is written), so a step costs the tokens it adds
//! and not the cache, whatever the number of requests. Rows that are not in
//! `active_indices` get a zero written at their own next position, which no
//! attention reads and a later token overwrites.
//!
//! A request enters the cache with [`load_slot`](FusedBatchKVCache::load_slot),
//! which copies what a single-request prefill left in an ordinary
//! [`KVCache`].
//!
//! # Scope
//!
//! Uniform full-history caches (`Standard`, `Quantized`,
//! `AsymmetricQuantized`, and `TurboQuant`). Sliding-window and
//! heterogeneous-shape caches stay on the per-slot path.

use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
use pmetal_runtime::decode::quantized_sdpa_kv_with_mask;
use pmetal_runtime::native_common::kv_cache::QuantizedTuple;

use super::affine;
use super::fused_turbo::BatchedTurboLayer;
use super::{CacheMode, KVCache, KVCacheConfig, turboquant_row_bytes};

/// Rows are allocated this many at a time.
pub const ROW_STEP: usize = 4;

/// Positions per row are allocated this many at a time.
pub const CAPACITY_STEP: usize = 256;

/// An array built from the rows of a step and their offsets, kept for the
/// layers after the first, which ask for the same one: every layer of a step
/// has the same rows at the same offsets.
#[derive(Debug)]
struct PerStep {
    active: Vec<usize>,
    offsets: Vec<usize>,
    array: Array,
}

impl PerStep {
    fn get(memo: &Option<Self>, active: &[usize], offsets: &[usize]) -> Option<Array> {
        memo.as_ref()
            .filter(|m| m.active == active && m.offsets == offsets)
            .map(|m| m.array.clone())
    }
}

/// Two-segment batched KV output from
/// [`FusedBatchKVCache::update_and_fetch_two_segment_batched`].
#[derive(Debug)]
pub struct TwoSegmentBatchedKv {
    /// Immutable shared prefix `[1, num_kv_heads, prefix_len, head_dim]`.
    pub prefix_k: Array,
    /// Immutable shared prefix `[1, num_kv_heads, prefix_len, value_head_dim]`.
    pub prefix_v: Array,
    /// Valid tokens in the shared prefix segment.
    pub prefix_len: usize,
    /// Private mutable tails `[N_active, num_kv_heads, t_tail_max, head_dim]`.
    pub tail_k: Array,
    /// Private mutable tails `[N_active, num_kv_heads, t_tail_max, value_head_dim]`.
    pub tail_v: Array,
    /// Per-row valid length inside the private tail `[N_active]` i32.
    pub tail_lengths: Array,
    /// Per-row logical position of the query token `[N_active]` i32.
    pub query_offsets: Array,
}

struct BatchedAffineSide {
    bits: u8,
    tuple: Option<QuantizedTuple>,
}

impl std::fmt::Debug for BatchedAffineSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedAffineSide")
            .field("bits", &self.bits)
            .field("allocated", &self.tuple.is_some())
            .finish()
    }
}

impl BatchedAffineSide {
    fn new(bits: u8) -> Self {
        Self { bits, tuple: None }
    }

    fn nbytes(&self) -> usize {
        self.tuple.as_ref().map_or(0, |t| {
            t.packed.nbytes() + t.scales.nbytes() + t.biases.nbytes()
        })
    }

    fn clear(&mut self) {
        self.tuple = None;
    }

    fn fit(
        &mut self,
        rows: usize,
        capacity: usize,
        heads: i32,
        dim: i32,
        group_size: usize,
        scale_dtype: i32,
    ) {
        let rows_i = rows as i32;
        let cap_i = capacity as i32;
        let words = affine::packed_words(dim as usize, self.bits) as i32;
        let groups = (dim as usize / group_size) as i32;
        let target_packed = [rows_i, heads, cap_i, words];
        let target_meta = [rows_i, heads, cap_i, groups];
        match self.tuple.take() {
            None => {
                let s_dt = Dtype::from_raw(scale_dtype);
                self.tuple = Some(QuantizedTuple {
                    packed: ops::zeros(&target_packed, Dtype::Uint32),
                    scales: ops::zeros(&target_meta, s_dt),
                    biases: ops::zeros(&target_meta, s_dt),
                });
            }
            Some(mut t) => {
                let have_r = t.packed.dim(0);
                let have_c = t.packed.dim(2);
                let s_dt = Dtype::from_raw(t.scales.dtype_raw());
                if have_c < cap_i {
                    let extra_c = cap_i - have_c;
                    let pp = ops::zeros(&[have_r, heads, extra_c, words], Dtype::Uint32);
                    let sp = ops::zeros(&[have_r, heads, extra_c, groups], s_dt);
                    let bp = ops::zeros(&[have_r, heads, extra_c, groups], s_dt);
                    t.packed = ops::concatenate_axis(&[&t.packed, &pp], 2);
                    t.scales = ops::concatenate_axis(&[&t.scales, &sp], 2);
                    t.biases = ops::concatenate_axis(&[&t.biases, &bp], 2);
                }
                if have_r < rows_i {
                    let extra_r = rows_i - have_r;
                    let pp = ops::zeros(&[extra_r, heads, cap_i, words], Dtype::Uint32);
                    let sp = ops::zeros(&[extra_r, heads, cap_i, groups], s_dt);
                    let bp = ops::zeros(&[extra_r, heads, cap_i, groups], s_dt);
                    t.packed = ops::concatenate_axis(&[&t.packed, &pp], 0);
                    t.scales = ops::concatenate_axis(&[&t.scales, &sp], 0);
                    t.biases = ops::concatenate_axis(&[&t.biases, &bp], 0);
                }
                self.tuple = Some(t);
            }
        }
    }

    fn write_slot_slice(
        &mut self,
        slot: i32,
        heads: i32,
        at: i32,
        packed: &Array,
        scales: &Array,
        biases: &Array,
    ) {
        let len = packed.dim(2);
        let t = self.tuple.as_mut().expect("affine side fitted");
        let s_dt = t.scales.dtype_raw();
        let scales = if scales.dtype_raw() == s_dt {
            scales.clone()
        } else {
            scales.as_dtype(s_dt)
        };
        let biases = if biases.dtype_raw() == s_dt {
            biases.clone()
        } else {
            biases.as_dtype(s_dt)
        };
        t.packed = t.packed.slice_set(
            packed,
            &[slot, 0, at, 0],
            &[slot + 1, heads, at + len, packed.dim(3)],
        );
        t.scales = t.scales.slice_set(
            &scales,
            &[slot, 0, at, 0],
            &[slot + 1, heads, at + len, scales.dim(3)],
        );
        t.biases = t.biases.slice_set(
            &biases,
            &[slot, 0, at, 0],
            &[slot + 1, heads, at + len, biases.dim(3)],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn write_active(
        &mut self,
        rows: usize,
        heads: i32,
        active_indices: &[usize],
        positions: &[i32],
        has_full_inactive: bool,
        in_order: bool,
        source: Option<&Array>,
        packed: &Array,
        scales: &Array,
        biases: &Array,
    ) {
        let n_active = active_indices.len();
        if n_active == 1 {
            self.write_slot_slice(
                active_indices[0] as i32,
                heads,
                positions[active_indices[0]],
                packed,
                scales,
                biases,
            );
            return;
        }
        if has_full_inactive {
            let pw = packed.dim(3);
            let gw = scales.dim(3);
            for (n, &slot_idx) in active_indices.iter().enumerate() {
                let n_i = n as i32;
                let p_row = packed.slice(&[n_i, 0, 0, 0], &[n_i + 1, heads, 1, pw]);
                let s_row = scales.slice(&[n_i, 0, 0, 0], &[n_i + 1, heads, 1, gw]);
                let b_row = biases.slice(&[n_i, 0, 0, 0], &[n_i + 1, heads, 1, gw]);
                self.write_slot_slice(
                    slot_idx as i32,
                    heads,
                    positions[slot_idx],
                    &p_row,
                    &s_row,
                    &b_row,
                );
            }
            return;
        }

        let t = self.tuple.as_mut().expect("affine side fitted");
        let s_dt = t.scales.dtype_raw();
        let spread = |new: &Array, last: i32, dtype: Dtype| -> Array {
            let new = new.as_dtype(dtype.as_i32());
            let Some(src) = source else { return new };
            if in_order || n_active == rows {
                return new.take_axis(src, 0);
            }
            let zero_row = ops::zeros(&[1, heads, 1, last], dtype);
            ops::concatenate_axis(&[&new, &zero_row], 0).take_axis(src, 0)
        };
        let at = Array::from_i32_slice_shaped(positions, &[rows as i32, 1, 1, 1]).broadcast_to(&[
            rows as i32,
            heads,
            1,
            1,
        ]);
        let pw = packed.dim(3);
        let gw = scales.dim(3);
        let p_rows = spread(packed, pw, Dtype::Uint32);
        let s_rows = spread(scales, gw, Dtype::from_raw(s_dt));
        let b_rows = spread(biases, gw, Dtype::from_raw(s_dt));
        t.packed =
            t.packed
                .put_along_axis_op(&at.broadcast_to(&[rows as i32, heads, 1, pw]), &p_rows, 2);
        t.scales =
            t.scales
                .put_along_axis_op(&at.broadcast_to(&[rows as i32, heads, 1, gw]), &s_rows, 2);
        t.biases =
            t.biases
                .put_along_axis_op(&at.broadcast_to(&[rows as i32, heads, 1, gw]), &b_rows, 2);
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_active(
        &self,
        rows: i32,
        heads: i32,
        first: i32,
        n_active: i32,
        gather: Option<&Array>,
        from: i32,
        to: i32,
    ) -> (Array, Array, Array) {
        let t = self.tuple.as_ref().expect("affine side fitted");
        let cut = |buf: &Array| -> Array {
            let w = buf.dim(3);
            if let Some(idx) = gather {
                buf.slice(&[0, 0, from, 0], &[rows, heads, to, w])
                    .take_axis(idx, 0)
            } else {
                buf.slice(&[first, 0, from, 0], &[first + n_active, heads, to, w])
            }
        };
        (cut(&t.packed), cut(&t.scales), cut(&t.biases))
    }
}

#[derive(Debug)]
struct BatchedAffineLayer {
    keys: BatchedAffineSide,
    values: BatchedAffineSide,
}

impl BatchedAffineLayer {
    fn new(key_bits: u8, value_bits: u8) -> Self {
        Self {
            keys: BatchedAffineSide::new(key_bits),
            values: BatchedAffineSide::new(value_bits),
        }
    }

    fn nbytes(&self) -> usize {
        self.keys.nbytes() + self.values.nbytes()
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }
}

#[derive(Debug)]
enum FusedStorage {
    Dense {
        /// Shared prefix ID when all active slots share one frozen prefix.
        shared_prefix_id: Option<u64>,
        /// Shared prefix token length (`0` when contiguous).
        shared_prefix_len: usize,
        /// Per-layer immutable shared prefix keys `[1, heads, prefix_len, head_dim]`.
        prefix_keys: Vec<Option<Array>>,
        /// Per-layer immutable shared prefix values `[1, heads, prefix_len, value_head_dim]`.
        prefix_values: Vec<Option<Array>>,
        /// Tracks whether each slot holds tokens backed by `shared_prefix_id`.
        slot_has_shared_prefix: Vec<bool>,
        /// Per-layer K buffer: `[rows, num_kv_heads, capacity, head_dim]`, once
        /// the layer is first written.
        layer_keys: Vec<Option<Array>>,
        /// Per-layer V buffer: `[rows, num_kv_heads, capacity, value_head_dim]`.
        layer_values: Vec<Option<Array>>,
    },
    Affine {
        key_bits: u8,
        value_bits: u8,
        group_size: usize,
        layers: Vec<BatchedAffineLayer>,
    },
    TurboQuant {
        layers: Vec<BatchedTurboLayer>,
    },
}

/// Fused per-layer batched KV cache.
///
/// Offsets are `[num_layers][max_slots]` — each layer tracks its own
/// per-slot token count. This matches the serial `KVCache` semantics
/// (every layer advances its own offset independently during a forward)
/// so fused RoPE / update-and-fetch behave identically to the per-slot
/// path.
#[derive(Debug)]
pub struct FusedBatchKVCache {
    config: KVCacheConfig,
    max_slots: usize,
    /// Rows every layer's buffers have, or will have when next touched.
    rows: usize,
    /// Positions per row every layer's buffers have, or will have when next
    /// touched.
    capacity: usize,
    storage: FusedStorage,
    /// Per-layer per-slot offsets: `offsets[layer_idx][batch_idx]`.
    offsets: Vec<Vec<usize>>,
    padding_mask: Option<PerStep>,
    positions: Option<PerStep>,
}

fn round_up(n: usize, step: usize) -> usize {
    n.div_ceil(step) * step
}

impl FusedBatchKVCache {
    /// Create an empty fused batched cache for up to `max_slots` requests.
    /// Nothing is allocated until requests arrive.
    ///
    /// Supports uniform full-history `Standard`, `Quantized`,
    /// `AsymmetricQuantized`, and `TurboQuant` configurations (see
    /// [`KVCacheConfig::supports_fused_batch`]).
    pub fn new(config: KVCacheConfig, max_slots: usize) -> Result<Self, Exception> {
        if !config.supports_fused_batch() {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache does not support {:?} with per-layer windows or shapes",
                config.mode,
            )));
        }
        if max_slots == 0 {
            return Err(Exception::custom(
                "FusedBatchKVCache::new: max_slots must be >= 1",
            ));
        }
        let storage = match config.mode {
            CacheMode::Standard => FusedStorage::Dense {
                shared_prefix_id: None,
                shared_prefix_len: 0,
                prefix_keys: (0..config.num_layers).map(|_| None).collect(),
                prefix_values: (0..config.num_layers).map(|_| None).collect(),
                slot_has_shared_prefix: vec![false; max_slots],
                layer_keys: (0..config.num_layers).map(|_| None).collect(),
                layer_values: (0..config.num_layers).map(|_| None).collect(),
            },
            CacheMode::Quantized { bits, group_size } => {
                validate_affine_config(&config, bits, bits, group_size)?;
                FusedStorage::Affine {
                    key_bits: bits,
                    value_bits: bits,
                    group_size,
                    layers: (0..config.num_layers)
                        .map(|_| BatchedAffineLayer::new(bits, bits))
                        .collect(),
                }
            }
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => {
                validate_affine_config(&config, key_bits, value_bits, group_size)?;
                FusedStorage::Affine {
                    key_bits,
                    value_bits,
                    group_size,
                    layers: (0..config.num_layers)
                        .map(|_| BatchedAffineLayer::new(key_bits, value_bits))
                        .collect(),
                }
            }
            CacheMode::TurboQuant { config: tq } => {
                if tq.is_mixed() {
                    pmetal_runtime::turboquant::MixedTurboQuantState::new(
                        config.head_dim,
                        config.value_head_dim,
                        tq,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                } else {
                    tq.validate()
                        .map_err(|e| Exception::custom(e.to_string()))?;
                }
                FusedStorage::TurboQuant {
                    layers: (0..config.num_layers)
                        .map(|_| {
                            BatchedTurboLayer::new(
                                tq,
                                config.num_kv_heads,
                                config.head_dim,
                                config.value_head_dim,
                                config.dtype,
                                max_slots,
                            )
                        })
                        .collect(),
                }
            }
            other => {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache does not support {other:?}"
                )));
            }
        };
        let offsets = (0..config.num_layers).map(|_| vec![0; max_slots]).collect();
        Ok(Self {
            config,
            max_slots,
            rows: 0,
            capacity: 0,
            storage,
            offsets,
            padding_mask: None,
            positions: None,
        })
    }

    /// Configuration used to construct this cache.
    pub fn config(&self) -> &KVCacheConfig {
        &self.config
    }

    /// Number of batch rows the cache can hold.
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Rows currently allocated.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Positions per row currently allocated.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes of K/V the cache holds now (shared prefix counted once plus
    /// private tails across rows; actual allocated device bytes for affine and
    /// TurboQuant stores).
    pub fn memory_usage(&self) -> usize {
        match &self.storage {
            FusedStorage::Dense {
                prefix_keys,
                prefix_values,
                ..
            } => {
                let shared_bytes: usize = prefix_keys
                    .iter()
                    .flatten()
                    .map(Array::nbytes)
                    .sum::<usize>()
                    + prefix_values
                        .iter()
                        .flatten()
                        .map(Array::nbytes)
                        .sum::<usize>();
                shared_bytes + Self::bytes_for(&self.config, self.rows, self.capacity)
            }
            FusedStorage::Affine { layers, .. } => {
                layers.iter().map(BatchedAffineLayer::nbytes).sum()
            }
            FusedStorage::TurboQuant { layers } => {
                layers.iter().map(BatchedTurboLayer::nbytes).sum()
            }
        }
    }

    /// Whether the batch is currently backed by a single immutable shared prefix
    /// with per-slot private tails.
    pub fn has_shared_prefix(&self) -> bool {
        matches!(
            &self.storage,
            FusedStorage::Dense {
                shared_prefix_id: Some(_),
                shared_prefix_len,
                ..
            } if *shared_prefix_len > 0
        )
    }

    fn is_slot_occupied(&self, batch_idx: usize) -> bool {
        let has_prefix = match &self.storage {
            FusedStorage::Dense {
                slot_has_shared_prefix,
                ..
            } => slot_has_shared_prefix
                .get(batch_idx)
                .copied()
                .unwrap_or(false),
            _ => false,
        };
        has_prefix
            || self
                .offsets
                .iter()
                .any(|layer| layer.get(batch_idx).copied().unwrap_or(0) > 0)
    }

    /// Bytes `rows` rows of `capacity` positions take for `config`'s model.
    pub fn bytes_for(config: &KVCacheConfig, rows: usize, capacity: usize) -> usize {
        let scalar = match config.dtype {
            Dtype::Float16 | Dtype::Bfloat16 => 2,
            Dtype::Float32 => 4,
            _ => 2,
        };
        let affine_row = |dim: usize, bits: u8, group_size: usize| {
            let g = group_size.max(1);
            4 * affine::packed_words(dim, bits) + 2 * scalar * dim.div_ceil(g)
        };
        let per_position = match config.mode {
            CacheMode::Quantized { bits, group_size } => {
                config.num_layers
                    * config.num_kv_heads
                    * (affine_row(config.head_dim, bits, group_size)
                        + affine_row(config.value_head_dim, bits, group_size))
            }
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => {
                config.num_layers
                    * config.num_kv_heads
                    * (affine_row(config.head_dim, key_bits, group_size)
                        + affine_row(config.value_head_dim, value_bits, group_size))
            }
            CacheMode::TurboQuant { config: tq } => {
                let dense_row = (config.head_dim + config.value_head_dim) * scalar;
                let dense_tokens = (tq.sink_tokens + tq.recent_window.unwrap_or(0)).min(capacity);
                let packed_row = turboquant_row_bytes(tq.keys, config.head_dim)
                    + turboquant_row_bytes(tq.values, config.value_head_dim);
                let per_head =
                    dense_tokens * dense_row + capacity.saturating_sub(dense_tokens) * packed_row;
                return rows * config.num_layers * config.num_kv_heads * per_head;
            }
            _ => {
                config.num_layers
                    * config.num_kv_heads
                    * (config.head_dim + config.value_head_dim)
                    * scalar
            }
        };
        rows * capacity * per_position
    }

    /// Layer-0 token offset for `batch_idx`.
    ///
    /// Every layer's offset advances in lockstep during a forward, so this is
    /// the position of the token being written only before layer 0's update;
    /// a layer reads its own with [`offset_for`](Self::offset_for) before its
    /// update.
    pub fn offset(&self, batch_idx: usize) -> usize {
        self.offset_for(0, batch_idx)
    }

    /// Per-layer per-slot offset. Returns 0 for out-of-range indices.
    pub fn offset_for(&self, layer_idx: usize, batch_idx: usize) -> usize {
        self.offsets
            .get(layer_idx)
            .and_then(|layer| layer.get(batch_idx).copied())
            .unwrap_or(0)
    }

    /// Layer-0 offsets for all slots, indexed by batch row.
    pub fn offsets(&self) -> &[usize] {
        self.offsets.first().map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Largest layer-0 offset among `active_indices`. Returns 0 on empty input.
    pub fn max_offset_for(&self, active_indices: &[usize]) -> usize {
        active_indices
            .iter()
            .map(|&i| self.offset_for(0, i))
            .max()
            .unwrap_or(0)
    }

    /// Make room for row `batch_idx`.
    fn reserve_row(&mut self, batch_idx: usize) -> Result<(), Exception> {
        if batch_idx >= self.max_slots {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache: batch_idx {} out of range (max_slots {})",
                batch_idx, self.max_slots,
            )));
        }
        self.rows = self
            .rows
            .max(round_up(batch_idx + 1, ROW_STEP).min(self.max_slots));
        Ok(())
    }

    /// Make room for `tokens` positions in every row.
    fn reserve_positions(&mut self, tokens: usize) -> Result<(), Exception> {
        if tokens > self.config.max_seq_len {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache: {tokens} positions exceed max_seq_len {}",
                self.config.max_seq_len,
            )));
        }
        self.capacity = self
            .capacity
            .max(round_up(tokens, CAPACITY_STEP).min(self.config.max_seq_len));
        Ok(())
    }

    /// Reset a slot's offset back to 0 across all layers and make sure it has
    /// a row. No buffer zeroing — the next write overwrites position 0.
    pub fn admit(&mut self, batch_idx: usize) -> Result<(), Exception> {
        self.reserve_row(batch_idx)?;
        self.release(batch_idx);
        Ok(())
    }

    /// Release a slot; offset reset to 0 across all layers so the next admit starts clean.
    pub fn release(&mut self, batch_idx: usize) {
        for layer in self.offsets.iter_mut() {
            if let Some(off) = layer.get_mut(batch_idx) {
                *off = 0;
            }
        }
        match &mut self.storage {
            FusedStorage::Dense {
                shared_prefix_id,
                shared_prefix_len,
                prefix_keys,
                prefix_values,
                slot_has_shared_prefix,
                ..
            } => {
                if let Some(flag) = slot_has_shared_prefix.get_mut(batch_idx) {
                    *flag = false;
                }
                let any_occupied = slot_has_shared_prefix.iter().any(|&f| f)
                    || self
                        .offsets
                        .iter()
                        .any(|layer| layer.iter().any(|&o| o > 0));
                if !any_occupied {
                    *shared_prefix_id = None;
                    *shared_prefix_len = 0;
                    prefix_keys.iter_mut().for_each(|p| *p = None);
                    prefix_values.iter_mut().for_each(|p| *p = None);
                }
            }
            FusedStorage::Affine { .. } => {}
            FusedStorage::TurboQuant { layers } => {
                for layer in layers.iter_mut() {
                    layer.release_slot(batch_idx);
                }
            }
        }
        self.padding_mask = None;
        self.positions = None;
    }

    /// Free every buffer when no slot holds a token, so a server with no
    /// request in flight holds no K/V. Returns whether it did.
    pub fn release_if_idle(&mut self) -> bool {
        if self.offsets.iter().flatten().any(|&o| o > 0) {
            return false;
        }
        match &mut self.storage {
            FusedStorage::Dense {
                shared_prefix_id,
                shared_prefix_len,
                prefix_keys,
                prefix_values,
                slot_has_shared_prefix,
                layer_keys,
                layer_values,
            } => {
                layer_keys.iter_mut().for_each(|b| *b = None);
                layer_values.iter_mut().for_each(|b| *b = None);
                prefix_keys.iter_mut().for_each(|b| *b = None);
                prefix_values.iter_mut().for_each(|b| *b = None);
                *shared_prefix_id = None;
                *shared_prefix_len = 0;
                slot_has_shared_prefix.fill(false);
            }
            FusedStorage::Affine { layers, .. } => {
                for layer in layers.iter_mut() {
                    layer.clear();
                }
            }
            FusedStorage::TurboQuant { layers } => {
                for layer in layers.iter_mut() {
                    layer.clear();
                }
            }
        }
        self.rows = 0;
        self.capacity = 0;
        self.padding_mask = None;
        self.positions = None;
        true
    }

    /// Bring layer `layer_idx`'s dense buffers to the cache's current `rows` and
    /// `capacity`, allocating them on first use and growing them since.
    fn fit_layer(&mut self, layer_idx: usize) {
        let heads = self.config.num_kv_heads as i32;
        let (rows, capacity) = (self.rows as i32, self.capacity as i32);
        let dtype = self.config.dtype;
        let FusedStorage::Dense {
            layer_keys,
            layer_values,
            ..
        } = &mut self.storage
        else {
            unreachable!("fit_layer only called for Dense storage");
        };
        for (slot, dim) in [
            (&mut layer_keys[layer_idx], self.config.head_dim as i32),
            (
                &mut layer_values[layer_idx],
                self.config.value_head_dim as i32,
            ),
        ] {
            let want = [rows, heads, capacity, dim];
            let fitted = match slot.take() {
                None => ops::zeros(&want, dtype),
                Some(buffer) if buffer.shape() == want => buffer,
                Some(mut buffer) => {
                    let have = buffer.shape().to_vec();
                    if have[2] < capacity {
                        let pad = ops::zeros(&[have[0], heads, capacity - have[2], dim], dtype);
                        buffer = ops::concatenate_axis(&[&buffer, &pad], 2);
                    }
                    if have[0] < rows {
                        let pad = ops::zeros(&[rows - have[0], heads, capacity, dim], dtype);
                        buffer = ops::concatenate_axis(&[&buffer, &pad], 0);
                    }
                    buffer
                }
            };
            *slot = Some(fitted);
        }
    }

    /// Materialize any frozen shared prefix into contiguous per-row buffers so a
    /// heterogeneous request can share the batch.
    fn materialize_shared_prefix(&mut self) -> Result<(), Exception> {
        let (plen, old_cap, rows, new_cap) = match &self.storage {
            FusedStorage::Dense {
                shared_prefix_id: Some(_),
                shared_prefix_len,
                ..
            } if *shared_prefix_len > 0 => {
                let plen = *shared_prefix_len;
                let max_total = self.offsets.iter().flatten().copied().max().unwrap_or(plen);
                let new_cap =
                    round_up((max_total + 1).max(plen), CAPACITY_STEP).min(self.config.max_seq_len);
                (plen, self.capacity, self.rows.max(1), new_cap)
            }
            _ => return Ok(()),
        };
        let plen_i = plen as i32;
        let heads = self.config.num_kv_heads as i32;
        let (dk, dv) = (
            self.config.head_dim as i32,
            self.config.value_head_dim as i32,
        );
        self.rows = rows;
        self.capacity = new_cap;
        let dtype = self.config.dtype;

        let FusedStorage::Dense {
            shared_prefix_id,
            shared_prefix_len,
            prefix_keys,
            prefix_values,
            slot_has_shared_prefix,
            layer_keys,
            layer_values,
        } = &mut self.storage
        else {
            unreachable!("checked Dense above");
        };

        for layer in 0..self.config.num_layers {
            let pk = prefix_keys[layer].take();
            let pv = prefix_values[layer].take();
            let old_k = layer_keys[layer].take();
            let old_v = layer_values[layer].take();

            let rebuild = |pref: Option<Array>, tail: Option<Array>, dim: i32| -> Option<Array> {
                let pref = pref?;
                let mut buf = ops::zeros(&[rows as i32, heads, new_cap as i32, dim], dtype);
                let pref = pref.as_dtype(dtype.as_i32());
                let pref_b = pref.broadcast_to(&[rows as i32, heads, plen_i, dim]);
                buf = buf.slice_set(&pref_b, &[0, 0, 0, 0], &[rows as i32, heads, plen_i, dim]);
                if let Some(tail) = tail
                    && old_cap > 0
                {
                    let max_layer_tail = self.offsets[layer]
                        .iter()
                        .map(|&o| o.saturating_sub(plen))
                        .max()
                        .unwrap_or(0)
                        .min(old_cap);
                    if max_layer_tail > 0 {
                        let copy_rows = tail.dim(0).min(rows as i32);
                        let tail_slice = tail.slice(
                            &[0, 0, 0, 0],
                            &[copy_rows, heads, max_layer_tail as i32, dim],
                        );
                        buf = buf.slice_set(
                            &tail_slice,
                            &[0, 0, plen_i, 0],
                            &[copy_rows, heads, (plen + max_layer_tail) as i32, dim],
                        );
                    }
                }
                Some(buf)
            };

            layer_keys[layer] = rebuild(pk, old_k, dk);
            layer_values[layer] = rebuild(pv, old_v, dv);
        }

        *shared_prefix_id = None;
        *shared_prefix_len = 0;
        slot_has_shared_prefix.fill(false);
        self.padding_mask = None;
        self.positions = None;
        Ok(())
    }

    /// Copy what an ordinary single-request [`KVCache`] holds (a prefill, or a
    /// prefix restored from the prefix cache) into row `batch_idx`, which
    /// then decodes on from it.
    ///
    /// - For `Standard`, dense K/V are copied directly (or attached via
    ///   zero-copy two-segment shared prefix when all active slots share it).
    /// - For `Quantized` / `AsymmetricQuantized`, packed K/V tuples are read
    ///   zero-copy via `export_active()` (no dequant/requant).
    /// - For `TurboQuant`, cold packed stores, dense sink+ring stores, key
    ///   frames, and (for mixed presets) channel-order permutations are copied
    ///   zero-copy from the runtime snapshot.
    ///
    /// # Errors
    /// When the source mode or geometry does not match, holds no tokens, or
    /// holds no room for the next token; or `batch_idx` is out of range.
    pub fn load_slot(&mut self, batch_idx: usize, source: &KVCache) -> Result<(), Exception> {
        if batch_idx >= self.max_slots {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache: batch_idx {} out of range (max_slots {})",
                batch_idx, self.max_slots,
            )));
        }
        if !source.config().supports_fused_batch() || source.config().mode != self.config.mode {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache::load_slot: cannot load {:?} cache into {:?}",
                source.config().mode,
                self.config.mode,
            )));
        }
        if source.config().num_layers < self.config.num_layers
            || source.config().num_kv_heads != self.config.num_kv_heads
            || source.config().head_dim != self.config.head_dim
            || source.config().value_head_dim != self.config.value_head_dim
        {
            return Err(Exception::custom(
                "FusedBatchKVCache::load_slot: source geometry does not match fused cache",
            ));
        }

        match &self.storage {
            FusedStorage::Dense { .. } => self.load_dense_slot(batch_idx, source),
            FusedStorage::Affine { .. } => self.load_affine_slot(batch_idx, source),
            FusedStorage::TurboQuant { .. } => self.load_turbo_slot(batch_idx, source),
        }
    }

    fn load_affine_slot(&mut self, batch_idx: usize, source: &KVCache) -> Result<(), Exception> {
        let heads = self.config.num_kv_heads as i32;
        let (dk, dv) = (self.config.head_dim, self.config.value_head_dim);
        let (key_bits, value_bits, group_size) = match &self.storage {
            FusedStorage::Affine {
                key_bits,
                value_bits,
                group_size,
                ..
            } => (*key_bits, *value_bits, *group_size),
            _ => unreachable!("load_affine_slot called on non-Affine storage"),
        };
        let mut exported = Vec::with_capacity(self.config.num_layers);
        for layer in 0..self.config.num_layers {
            let src_layer = source.quantized_layer(layer).ok_or_else(|| {
                Exception::custom(format!(
                    "FusedBatchKVCache::load_slot: source layer {layer} is not affine-quantized"
                ))
            })?;
            let (pairs, offset, _dtype_raw) = src_layer.export_active().ok_or_else(|| {
                Exception::custom(format!(
                    "FusedBatchKVCache::load_slot: layer {layer} of the source holds no tokens"
                ))
            })?;
            if offset + 1 > self.config.max_seq_len {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache: {} positions exceed max_seq_len {}",
                    offset + 1,
                    self.config.max_seq_len,
                )));
            }
            let kp = &pairs[0].1;
            let ks = &pairs[1].1;
            let vp = &pairs[3].1;
            let expected_kw = affine::packed_words(dk, key_bits) as i32;
            let expected_vw = affine::packed_words(dv, value_bits) as i32;
            if kp.shape() != [1, heads, offset as i32, expected_kw]
                || vp.shape() != [1, heads, offset as i32, expected_vw]
            {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache::load_slot: affine layer {layer} shape mismatch kp={:?} vp={:?}",
                    kp.shape(),
                    vp.shape(),
                )));
            }
            let scale_dtype = ks.dtype_raw();
            exported.push((pairs, offset, scale_dtype));
        }

        let longest = exported.iter().map(|(_, off, _)| *off).max().unwrap_or(0);
        self.reserve_row(batch_idx)?;
        self.reserve_positions(longest + 1)?;
        let rows = self.rows;
        let capacity = self.capacity;
        let slot = batch_idx as i32;
        let FusedStorage::Affine { layers, .. } = &mut self.storage else {
            unreachable!("checked Affine above");
        };
        for (layer_idx, (pairs, offset, scale_dtype)) in exported.into_iter().enumerate() {
            let [(_, kp), (_, ks), (_, kb), (_, vp), (_, vs), (_, vb)] = pairs;
            let l = &mut layers[layer_idx];
            l.keys
                .fit(rows, capacity, heads, dk as i32, group_size, scale_dtype);
            l.values
                .fit(rows, capacity, heads, dv as i32, group_size, scale_dtype);
            l.keys.write_slot_slice(slot, heads, 0, &kp, &ks, &kb);
            l.values.write_slot_slice(slot, heads, 0, &vp, &vs, &vb);
            self.offsets[layer_idx][batch_idx] = offset;
        }
        self.padding_mask = None;
        self.positions = None;
        Ok(())
    }

    fn load_turbo_slot(&mut self, batch_idx: usize, source: &KVCache) -> Result<(), Exception> {
        let mut longest = 0usize;
        let is_mixed = matches!(
            self.config.mode,
            CacheMode::TurboQuant { config } if config.is_mixed()
        );
        if is_mixed {
            let mut snaps = Vec::with_capacity(self.config.num_layers);
            for layer in 0..self.config.num_layers {
                let src_layer = source.turboquant_layer(layer).ok_or_else(|| {
                    Exception::custom(format!(
                        "FusedBatchKVCache::load_slot: source layer {layer} is not TurboQuant"
                    ))
                })?;
                let snap = src_layer.export_mixed_snapshot().ok_or_else(|| {
                    Exception::custom(format!(
                        "FusedBatchKVCache::load_slot: layer {layer} of the source holds no tokens"
                    ))
                })?;
                if snap.offset + 1 > self.config.max_seq_len {
                    return Err(Exception::custom(format!(
                        "FusedBatchKVCache: {} positions exceed max_seq_len {}",
                        snap.offset + 1,
                        self.config.max_seq_len,
                    )));
                }
                longest = longest.max(snap.offset);
                snaps.push(snap);
            }
            self.reserve_row(batch_idx)?;
            self.reserve_positions(longest + 1)?;
            let rows = self.rows;
            let FusedStorage::TurboQuant { layers } = &mut self.storage else {
                unreachable!("checked TurboQuant above");
            };
            for (layer_idx, snap) in snaps.into_iter().enumerate() {
                let offset = layers[layer_idx].load_mixed_slot(batch_idx, rows, snap)?;
                self.offsets[layer_idx][batch_idx] = offset;
            }
        } else {
            let mut snaps = Vec::with_capacity(self.config.num_layers);
            for layer in 0..self.config.num_layers {
                let src_layer = source.turboquant_layer(layer).ok_or_else(|| {
                    Exception::custom(format!(
                        "FusedBatchKVCache::load_slot: source layer {layer} is not TurboQuant"
                    ))
                })?;
                let snap = src_layer.export_uniform_snapshot().ok_or_else(|| {
                    Exception::custom(format!(
                        "FusedBatchKVCache::load_slot: layer {layer} of the source holds no tokens"
                    ))
                })?;
                if snap.offset + 1 > self.config.max_seq_len {
                    return Err(Exception::custom(format!(
                        "FusedBatchKVCache: {} positions exceed max_seq_len {}",
                        snap.offset + 1,
                        self.config.max_seq_len,
                    )));
                }
                longest = longest.max(snap.offset);
                snaps.push(snap);
            }
            self.reserve_row(batch_idx)?;
            self.reserve_positions(longest + 1)?;
            let rows = self.rows;
            let FusedStorage::TurboQuant { layers } = &mut self.storage else {
                unreachable!("checked TurboQuant above");
            };
            for (layer_idx, snap) in snaps.into_iter().enumerate() {
                let offset = layers[layer_idx].load_uniform_slot(batch_idx, rows, snap)?;
                self.offsets[layer_idx][batch_idx] = offset;
            }
        }
        self.padding_mask = None;
        self.positions = None;
        Ok(())
    }

    fn load_dense_slot(&mut self, batch_idx: usize, source: &KVCache) -> Result<(), Exception> {
        let heads = self.config.num_kv_heads as i32;
        let (dk, dv) = (
            self.config.head_dim as i32,
            self.config.value_head_dim as i32,
        );

        let other_occupied =
            (0..self.max_slots).any(|idx| idx != batch_idx && self.is_slot_occupied(idx));

        if let Some(pid) = source.shared_prefix_id()
            && source.shared_prefix_len() > 0
        {
            let plen = source.shared_prefix_len();
            let prefix_compatible = match &self.storage {
                FusedStorage::Dense {
                    shared_prefix_id,
                    shared_prefix_len,
                    ..
                } => {
                    !other_occupied
                        || (*shared_prefix_id == Some(pid) && *shared_prefix_len == plen)
                }
                _ => false,
            };
            if prefix_compatible {
                let mut two_seg_layers = Vec::with_capacity(self.config.num_layers);
                let mut all_valid = true;
                for layer in 0..self.config.num_layers {
                    let Some((pk, pv, layer_plen, tail)) = source.layer_prefix_and_tail(layer)
                    else {
                        all_valid = false;
                        break;
                    };
                    if layer_plen != plen
                        || pk.shape() != [1, heads, plen as i32, dk]
                        || pv.shape() != [1, heads, plen as i32, dv]
                    {
                        all_valid = false;
                        break;
                    }
                    if let Some((ref tk, ref tv, tlen)) = tail
                        && (tk.shape() != [1, heads, tlen as i32, dk]
                            || tv.shape() != [1, heads, tlen as i32, dv])
                    {
                        all_valid = false;
                        break;
                    }
                    two_seg_layers.push((pk, pv, tail));
                }
                if all_valid {
                    let max_tail = two_seg_layers
                        .iter()
                        .map(|(_, _, t)| t.as_ref().map_or(0, |x| x.2))
                        .max()
                        .unwrap_or(0);
                    if plen + max_tail + 1 > self.config.max_seq_len {
                        return Err(Exception::custom(format!(
                            "FusedBatchKVCache: {} positions exceed max_seq_len {}",
                            plen + max_tail + 1,
                            self.config.max_seq_len,
                        )));
                    }
                    self.reserve_row(batch_idx)?;
                    self.reserve_positions((max_tail + 1).max(1))?;
                    let slot = batch_idx as i32;
                    for (layer, (pk, pv, tail)) in two_seg_layers.into_iter().enumerate() {
                        self.fit_layer(layer);
                        let FusedStorage::Dense {
                            prefix_keys,
                            prefix_values,
                            layer_keys,
                            layer_values,
                            ..
                        } = &mut self.storage
                        else {
                            unreachable!("checked Dense above");
                        };
                        if prefix_keys[layer].is_none() {
                            prefix_keys[layer] = Some(pk);
                        }
                        if prefix_values[layer].is_none() {
                            prefix_values[layer] = Some(pv);
                        }
                        if let Some((tk, tv, tlen)) = tail
                            && tlen > 0
                        {
                            let tlen_i = tlen as i32;
                            let dtype_k = layer_keys[layer].as_ref().map(Array::dtype_raw);
                            let dtype_v = layer_values[layer].as_ref().map(Array::dtype_raw);
                            let tk = tk.as_dtype(dtype_k.expect("fitted"));
                            let tv = tv.as_dtype(dtype_v.expect("fitted"));
                            let keys = layer_keys[layer].take().expect("fitted");
                            let values = layer_values[layer].take().expect("fitted");
                            layer_keys[layer] = Some(keys.slice_set(
                                &tk,
                                &[slot, 0, 0, 0],
                                &[slot + 1, heads, tlen_i, dk],
                            ));
                            layer_values[layer] = Some(values.slice_set(
                                &tv,
                                &[slot, 0, 0, 0],
                                &[slot + 1, heads, tlen_i, dv],
                            ));
                            self.offsets[layer][batch_idx] = plen + tlen;
                        } else {
                            self.offsets[layer][batch_idx] = plen;
                        }
                    }
                    if let FusedStorage::Dense {
                        shared_prefix_id,
                        shared_prefix_len,
                        slot_has_shared_prefix,
                        ..
                    } = &mut self.storage
                    {
                        *shared_prefix_id = Some(pid);
                        *shared_prefix_len = plen;
                        slot_has_shared_prefix[batch_idx] = true;
                    }
                    self.padding_mask = None;
                    self.positions = None;
                    return Ok(());
                }
            }
        }

        // Heterogeneous or unshared slot: materialize shared prefix if present so all
        // rows run uniformly in contiguous buffers.
        if self.has_shared_prefix() {
            self.materialize_shared_prefix()?;
        }

        let mut layers = Vec::with_capacity(self.config.num_layers);
        for layer in 0..self.config.num_layers {
            let (k, v) = source.get(layer).ok_or_else(|| {
                Exception::custom(format!(
                    "FusedBatchKVCache::load_slot: layer {layer} of the source holds no tokens"
                ))
            })?;
            if k.ndim() != 4 || v.ndim() != 4 {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache::load_slot: layer {layer} holds non-4D {:?} / {:?}",
                    k.shape(),
                    v.shape(),
                )));
            }
            let have = k.dim(2);
            if k.shape() != [1, heads, have, dk] || v.shape() != [1, heads, have, dv] {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache::load_slot: layer {layer} holds {:?} / {:?}, \
                     expected [1, {heads}, {have}, {dk}] / [1, {heads}, {have}, {dv}]",
                    k.shape(),
                    v.shape(),
                )));
            }
            layers.push((k, v, have as usize));
        }
        // Validate capacity BEFORE mutating `self.rows` or `self.capacity`.
        let longest = layers.iter().map(|&(.., n)| n).max().unwrap_or(0);
        if longest + 1 > self.config.max_seq_len {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache: {} positions exceed max_seq_len {}",
                longest + 1,
                self.config.max_seq_len,
            )));
        }
        self.reserve_row(batch_idx)?;
        self.reserve_positions(longest + 1)?;
        let slot = batch_idx as i32;
        for (layer, (k, v, have)) in layers.into_iter().enumerate() {
            self.fit_layer(layer);
            let have_i = have as i32;
            let (dk, dv) = (
                self.config.head_dim as i32,
                self.config.value_head_dim as i32,
            );
            let FusedStorage::Dense {
                layer_keys,
                layer_values,
                ..
            } = &mut self.storage
            else {
                unreachable!("checked Dense above");
            };
            let dtype_k = layer_keys[layer].as_ref().map(Array::dtype_raw);
            let dtype_v = layer_values[layer].as_ref().map(Array::dtype_raw);
            let (k, v) = (
                k.as_dtype(dtype_k.expect("fitted")),
                v.as_dtype(dtype_v.expect("fitted")),
            );
            let keys = layer_keys[layer].take().expect("fitted");
            let values = layer_values[layer].take().expect("fitted");
            layer_keys[layer] =
                Some(keys.slice_set(&k, &[slot, 0, 0, 0], &[slot + 1, heads, have_i, dk]));
            layer_values[layer] =
                Some(values.slice_set(&v, &[slot, 0, 0, 0], &[slot + 1, heads, have_i, dv]));
            self.offsets[layer][batch_idx] = have;
        }
        self.padding_mask = None;
        self.positions = None;
        Ok(())
    }

    /// The position each of rows `active` is about to write in layer
    /// `layer_idx`, `[N]` int32: what the layer's RoPE rotates the new token
    /// by. Read it before that layer's update.
    pub fn positions(&mut self, layer_idx: usize, active: &[usize]) -> Array {
        if let Some(memo) = &self.positions
            && memo.active == active
            && active
                .iter()
                .map(|&row| self.offset_for(layer_idx, row))
                .eq(memo.offsets.iter().copied())
        {
            return memo.array.clone();
        }
        let offsets: Vec<_> = active
            .iter()
            .map(|&row| self.offset_for(layer_idx, row))
            .collect();
        let as_i32: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
        let array = Array::from_i32_slice(&as_i32);
        self.positions = Some(PerStep {
            active: active.to_vec(),
            offsets,
            array: array.clone(),
        });
        array
    }

    /// The additive padding mask `[N, 1, 1, t_max]` for rows `active` whose
    /// offsets are `offsets` (after the step's write): `0` where a position
    /// is in the row, `-inf` past it.
    fn padding_mask(&mut self, active: &[usize], offsets: &[usize], t_max: i32) -> Array {
        if let Some(mask) = PerStep::get(&self.padding_mask, active, offsets) {
            return mask;
        }
        let n_active = active.len() as i32;
        let off_i32: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
        let offs = Array::from_i32_slice_shaped(&off_i32, &[n_active, 1, 1, 1]);
        let positions = ops::arange_range(0, t_max).reshape(&[1, 1, 1, t_max]);
        let valid = ops::less(&positions, &offs);
        // In the cache's dtype, which is the queries' for a model that keeps
        // its cache in its own: attention takes it as it is.
        let zero = Array::from_f32(0.0).as_dtype(self.config.dtype.as_i32());
        let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(self.config.dtype.as_i32());
        let mask = ops::r#where(&valid, &zero, &neg_inf);
        self.padding_mask = Some(PerStep {
            active: active.to_vec(),
            offsets: offsets.to_vec(),
            array: mask.clone(),
        });
        mask
    }

    /// Update ONLY each active slot's private tail and return two-segment K/V
    /// references without touching or copying the shared prefix segment.
    ///
    /// Returns `Ok(None)` when the batch does not currently share a frozen
    /// prefix (in which case callers use [`Self::update_and_fetch_batched`]).
    pub fn update_and_fetch_two_segment_batched(
        &mut self,
        layer_idx: usize,
        active_indices: &[usize],
        new_k: &Array,
        new_v: &Array,
    ) -> Result<Option<TwoSegmentBatchedKv>, Exception> {
        if !self.has_shared_prefix() {
            return Ok(None);
        }
        let sorted = self.validate_append(layer_idx, active_indices, new_k, new_v)?;
        let (plen, has_prefix_layer) = match &self.storage {
            FusedStorage::Dense {
                shared_prefix_len,
                prefix_keys,
                prefix_values,
                ..
            } => (
                *shared_prefix_len,
                prefix_keys[layer_idx].is_some() && prefix_values[layer_idx].is_some(),
            ),
            _ => unreachable!("checked has_shared_prefix above"),
        };
        if active_indices
            .iter()
            .any(|&idx| self.offsets[layer_idx][idx] < plen)
            || !has_prefix_layer
        {
            self.materialize_shared_prefix()?;
            return Ok(None);
        }

        let query_offsets = self.positions(layer_idx, active_indices);
        let (tail_k, tail_v, _) =
            self.append_rows(layer_idx, active_indices, new_k, new_v, plen, sorted)?;
        let tail_len_vec: Vec<i32> = active_indices
            .iter()
            .map(|&i| (self.offsets[layer_idx][i] - plen) as i32)
            .collect();
        let FusedStorage::Dense {
            prefix_keys,
            prefix_values,
            ..
        } = &self.storage
        else {
            unreachable!("checked has_shared_prefix above");
        };
        let prefix_k = prefix_keys[layer_idx]
            .as_ref()
            .expect("prefix_keys present")
            .clone();
        let prefix_v = prefix_values[layer_idx]
            .as_ref()
            .expect("prefix_values present")
            .clone();

        Ok(Some(TwoSegmentBatchedKv {
            prefix_k,
            prefix_v,
            prefix_len: plen,
            tail_k,
            tail_v,
            tail_lengths: Array::from_i32_slice(&tail_len_vec),
            query_offsets,
        }))
    }

    /// Write `new_k`/`new_v` at each active slot's current offset,
    /// advance offsets, and return compact K/V + padding mask.
    ///
    /// # Shapes
    /// - `new_k: [N_active, num_kv_heads, 1, head_dim]`
    /// - `new_v: [N_active, num_kv_heads, 1, value_head_dim]`
    /// - `active_indices.len() == N_active`, each in `0..max_slots`.
    ///
    /// Returns `(K, V, mask)` where
    /// - `K: [N_active, num_kv_heads, T_max, head_dim]`
    /// - `V: [N_active, num_kv_heads, T_max, value_head_dim]`
    /// - `mask: [N_active, 1, 1, T_max]` additive `-inf`/`0.0`, or `None`
    ///   when every active row reaches `T_max` and nothing is padded.
    pub fn update_and_fetch_batched(
        &mut self,
        layer_idx: usize,
        active_indices: &[usize],
        new_k: &Array,
        new_v: &Array,
    ) -> Result<(Array, Array, Option<Array>), Exception> {
        if !matches!(self.storage, FusedStorage::Dense { .. }) {
            return Err(Exception::custom(
                "FusedBatchKVCache::update_and_fetch_batched only supports CacheMode::Standard; \
                 use attend_compressed_batched for quantized/TurboQuant caches",
            ));
        }
        let sorted = self.validate_append(layer_idx, active_indices, new_k, new_v)?;
        if self.has_shared_prefix() {
            self.materialize_shared_prefix()?;
        }
        let (k, v, t_max) = self.append_rows(layer_idx, active_indices, new_k, new_v, 0, sorted)?;
        // Equal lengths (including singletons) need neither a mask nor
        // a temporary vector of offsets.
        let mask = if active_indices
            .iter()
            .all(|&i| self.offsets[layer_idx][i] == t_max)
        {
            None
        } else {
            let offsets: Vec<_> = active_indices
                .iter()
                .map(|&i| self.offsets[layer_idx][i])
                .collect();
            Some(self.padding_mask(active_indices, &offsets, t_max as i32))
        };
        Ok((k, v, mask))
    }

    /// Append one decode token per active slot and attend `queries`
    /// `[N_active, Hq, 1, D]` directly against the compressed cache.
    ///
    /// - Returns `Ok(None)` in `Standard` (dense) mode, or in `TurboQuant`
    ///   mode when `logit_softcap` is `Some(_)` (leaving the cache untouched).
    /// - Returns `Ok(Some(output))` `[N_active, Hq, 1, Dv]` in `Quantized`,
    ///   `AsymmetricQuantized`, and `TurboQuant` modes.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_compressed_batched(
        &mut self,
        layer_idx: usize,
        active_indices: &[usize],
        queries: &Array,
        new_k: &Array,
        new_v: &Array,
        scale: f32,
        sliding_window: Option<usize>,
        logit_softcap: Option<f32>,
    ) -> Result<Option<Array>, Exception> {
        match &self.storage {
            FusedStorage::Dense { .. } => return Ok(None),
            FusedStorage::TurboQuant { .. } if logit_softcap.is_some() => return Ok(None),
            _ => {}
        }
        let sorted = self.validate_append(layer_idx, active_indices, new_k, new_v)?;
        let n_active = active_indices.len();
        let heads = self.config.num_kv_heads as i32;
        let d_k = self.config.head_dim as i32;
        if queries.ndim() != 4
            || queries.dim(0) != n_active as i32
            || queries.dim(2) != 1
            || queries.dim(3) != d_k
            || queries.dim(1) <= 0
            || queries.dim(1) % heads != 0
        {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache::attend_compressed_batched: queries {:?} do not fit \
                 [{n_active}, {heads}*g, 1, {d_k}]",
                queries.shape()
            )));
        }
        for &idx in active_indices {
            self.reserve_row(idx)?;
        }
        let deepest_active = active_indices
            .iter()
            .map(|&idx| self.offsets[layer_idx][idx])
            .max()
            .unwrap_or(0);
        let t_max = deepest_active + 1;
        self.reserve_positions(t_max)?;
        let rows = self.rows;

        match &mut self.storage {
            FusedStorage::Dense { .. } => unreachable!("returned Ok(None) above"),
            FusedStorage::Affine {
                key_bits,
                value_bits,
                group_size,
                layers,
            } => {
                let (key_bits, value_bits, group_size) = (*key_bits, *value_bits, *group_size);
                let (kp, ks, kb) = new_k.quantize_weights(group_size as i32, i32::from(key_bits));
                let (vp, vs, vb) = new_v.quantize_weights(group_size as i32, i32::from(value_bits));
                let scale_dtype = ks.dtype_raw();
                let d_v = self.config.value_head_dim as i32;
                let layer = &mut layers[layer_idx];
                layer
                    .keys
                    .fit(rows, self.capacity, heads, d_k, group_size, scale_dtype);
                layer
                    .values
                    .fit(rows, self.capacity, heads, d_v, group_size, scale_dtype);

                let position = |slot: usize| self.offsets[layer_idx][slot] as i32;
                let has_full_inactive = n_active > 1
                    && n_active < rows
                    && (0..rows).any(|r| position(r) as usize >= self.capacity);
                let in_order = sorted && n_active == rows;
                let positions_vec = (0..rows).map(position).collect::<Vec<_>>();
                let source = (n_active > 1 && !has_full_inactive && !in_order).then(|| {
                    let mut source = vec![n_active as i32; rows];
                    for (n, &slot) in active_indices.iter().enumerate() {
                        source[slot] = n as i32;
                    }
                    Array::from_i32_slice(&source)
                });
                layer.keys.write_active(
                    rows,
                    heads,
                    active_indices,
                    &positions_vec,
                    has_full_inactive,
                    in_order,
                    source.as_ref(),
                    &kp,
                    &ks,
                    &kb,
                );
                layer.values.write_active(
                    rows,
                    heads,
                    active_indices,
                    &positions_vec,
                    has_full_inactive,
                    in_order,
                    source.as_ref(),
                    &vp,
                    &vs,
                    &vb,
                );

                for &idx in active_indices {
                    self.offsets[layer_idx][idx] += 1;
                }

                let new_offsets: Vec<usize> = active_indices
                    .iter()
                    .map(|&i| self.offsets[layer_idx][i])
                    .collect();
                let (from, mask) = match sliding_window {
                    None => {
                        let need_mask = new_offsets.iter().any(|&o| o != t_max);
                        let mask = if need_mask {
                            let off_i32: Vec<i32> = new_offsets.iter().map(|&o| o as i32).collect();
                            let offs =
                                Array::from_i32_slice_shaped(&off_i32, &[n_active as i32, 1, 1, 1]);
                            let pos = ops::arange_range(0, t_max as i32).reshape(&[
                                1,
                                1,
                                1,
                                t_max as i32,
                            ]);
                            let valid = ops::less(&pos, &offs);
                            let q_dt = queries.dtype_raw();
                            let zero = Array::from_f32(0.0).as_dtype(q_dt);
                            let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(q_dt);
                            Some(ops::r#where(&valid, &zero, &neg_inf))
                        } else {
                            None
                        };
                        (0usize, mask)
                    }
                    Some(w) => {
                        let w = w.max(1);
                        let min_from = new_offsets
                            .iter()
                            .map(|&o| o.saturating_sub(w))
                            .min()
                            .unwrap_or(0);
                        let slice_len = t_max - min_from;
                        let uniform = new_offsets.iter().all(|&o| o == t_max);
                        let mask = if uniform {
                            None
                        } else {
                            let lo_i32: Vec<i32> = new_offsets
                                .iter()
                                .map(|&o| o.saturating_sub(w) as i32)
                                .collect();
                            let hi_i32: Vec<i32> = new_offsets.iter().map(|&o| o as i32).collect();
                            let lo =
                                Array::from_i32_slice_shaped(&lo_i32, &[n_active as i32, 1, 1, 1]);
                            let hi =
                                Array::from_i32_slice_shaped(&hi_i32, &[n_active as i32, 1, 1, 1]);
                            let pos = ops::arange_range(min_from as i32, t_max as i32).reshape(&[
                                1,
                                1,
                                1,
                                slice_len as i32,
                            ]);
                            let valid = ops::logical_and(
                                &ops::greater_equal(&pos, &lo),
                                &ops::less(&pos, &hi),
                            );
                            let q_dt = queries.dtype_raw();
                            let zero = Array::from_f32(0.0).as_dtype(q_dt);
                            let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(q_dt);
                            Some(ops::r#where(&valid, &zero, &neg_inf))
                        };
                        (min_from, mask)
                    }
                };

                let first = active_indices[0];
                let consecutive = active_indices
                    .iter()
                    .enumerate()
                    .all(|(row, &slot)| slot == first + row);
                let gather = (!consecutive).then(|| {
                    Array::from_i32_slice(
                        &active_indices.iter().map(|&i| i as i32).collect::<Vec<_>>(),
                    )
                });
                let (k_p, k_s, k_b) = layer.keys.fetch_active(
                    rows as i32,
                    heads,
                    first as i32,
                    n_active as i32,
                    gather.as_ref(),
                    from as i32,
                    t_max as i32,
                );
                let (v_p, v_s, v_b) = layer.values.fetch_active(
                    rows as i32,
                    heads,
                    first as i32,
                    n_active as i32,
                    gather.as_ref(),
                    from as i32,
                    t_max as i32,
                );
                let out = quantized_sdpa_kv_with_mask(
                    queries,
                    (&k_p, &k_s, &k_b),
                    (&v_p, &v_s, &v_b),
                    scale,
                    1,
                    queries.dim(1),
                    heads,
                    group_size as i32,
                    i32::from(key_bits),
                    i32::from(value_bits),
                    None,
                    mask.as_ref(),
                    logit_softcap,
                );
                Ok(Some(out))
            }
            FusedStorage::TurboQuant { layers } => {
                let out = layers[layer_idx].attend_batched(
                    rows,
                    active_indices,
                    queries,
                    new_k,
                    new_v,
                    scale,
                    sliding_window,
                )?;
                for &idx in active_indices {
                    self.offsets[layer_idx][idx] += 1;
                }
                Ok(Some(out))
            }
        }
    }

    // Reject malformed writes before materializing a shared prefix or
    // changing any layer's capacity, offsets or position metadata.
    fn validate_append(
        &self,
        layer_idx: usize,
        active_indices: &[usize],
        new_k: &Array,
        new_v: &Array,
    ) -> Result<bool, Exception> {
        if layer_idx >= self.config.num_layers {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache: layer_idx {} out of range ({})",
                layer_idx, self.config.num_layers,
            )));
        }
        let n_active = active_indices.len();
        if n_active == 0 {
            return Err(Exception::custom(
                "FusedBatchKVCache::update_and_fetch_batched: empty active_indices",
            ));
        }
        let heads = self.config.num_kv_heads as i32;
        let d_k = self.config.head_dim as i32;
        let d_v = self.config.value_head_dim as i32;

        if new_k.shape() != [n_active as i32, heads, 1, d_k]
            || new_v.shape() != [n_active as i32, heads, 1, d_v]
        {
            return Err(Exception::custom(format!(
                "FusedBatchKVCache: new_k/new_v shape mismatch (expected [{}, {}, 1, {}]/[.., {}]; got {:?}/{:?})",
                n_active,
                heads,
                d_k,
                d_v,
                new_k.shape(),
                new_v.shape(),
            )));
        }

        let sorted = active_indices.windows(2).all(|pair| pair[0] < pair[1]);
        let mut seen = if sorted {
            Vec::new()
        } else {
            vec![false; self.max_slots]
        };
        for &idx in active_indices {
            if idx >= self.max_slots {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache: active batch_idx {} out of range (max_slots {})",
                    idx, self.max_slots,
                )));
            }
            if !sorted && std::mem::replace(&mut seen[idx], true) {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache: slot {idx} appears twice in active_indices",
                )));
            }
            if self.offsets[layer_idx][idx] >= self.config.max_seq_len {
                return Err(Exception::custom(format!(
                    "FusedBatchKVCache: slot {} exceeds max_seq_len {}",
                    idx, self.config.max_seq_len,
                )));
            }
        }
        Ok(sorted)
    }

    // Both layouts store only private tokens in the mutable buffers. Offsets
    // are absolute, so subtract the immutable prefix when indexing a buffer.
    fn append_rows(
        &mut self,
        layer_idx: usize,
        active_indices: &[usize],
        new_k: &Array,
        new_v: &Array,
        prefix: usize,
        sorted: bool,
    ) -> Result<(Array, Array, usize), Exception> {
        let n_active = active_indices.len();
        let heads = self.config.num_kv_heads as i32;
        let d_k = self.config.head_dim as i32;
        let d_v = self.config.value_head_dim as i32;
        for &idx in active_indices {
            self.reserve_row(idx)?;
        }
        // Only active rows advance in this step; an inactive row sitting at
        // `max_seq_len` must not cause `reserve_positions` to fail active slots.
        let deepest_active = active_indices
            .iter()
            .map(|&idx| self.offsets[layer_idx][idx])
            .max()
            .unwrap_or(0);
        let t_max = deepest_active + 1 - prefix;
        self.reserve_positions(t_max)?;
        self.fit_layer(layer_idx);
        let rows = self.rows;
        let position = |slot: usize| self.offsets[layer_idx][slot].saturating_sub(prefix) as i32;
        // Active slots have room by construction. Only inactive rows can
        // force the scatter to fall back to per-row updates.
        let has_full_inactive = n_active > 1
            && n_active < rows
            && (0..rows).any(|r| position(r) as usize >= self.capacity);
        let in_order = sorted && n_active == rows;
        let FusedStorage::Dense {
            layer_keys,
            layer_values,
            ..
        } = &mut self.storage
        else {
            unreachable!("append_rows only called for Dense storage");
        };
        let mut k_full = layer_keys[layer_idx].take().expect("fitted");
        let mut v_full = layer_values[layer_idx].take().expect("fitted");
        if n_active == 1 {
            // One row: a slice update in place, as a single request's cache
            // does, instead of a scatter over every row.
            let (slot, at) = (active_indices[0] as i32, position(active_indices[0]));
            let k_new = new_k.as_dtype(k_full.dtype_raw());
            let v_new = new_v.as_dtype(v_full.dtype_raw());
            k_full = k_full.slice_set(&k_new, &[slot, 0, at, 0], &[slot + 1, heads, at + 1, d_k]);
            v_full = v_full.slice_set(&v_new, &[slot, 0, at, 0], &[slot + 1, heads, at + 1, d_v]);
        } else if has_full_inactive {
            // An inactive slot is already at capacity (e.g. max_seq_len), so
            // avoid scattering a placeholder past its end; update active slots
            // directly without touching inactive rows.
            let k_new = new_k.as_dtype(k_full.dtype_raw());
            let v_new = new_v.as_dtype(v_full.dtype_raw());
            for (n, &slot_idx) in active_indices.iter().enumerate() {
                let slot = slot_idx as i32;
                let at = position(slot_idx);
                let k_row = k_new.slice(&[n as i32, 0, 0, 0], &[n as i32 + 1, heads, 1, d_k]);
                let v_row = v_new.slice(&[n as i32, 0, 0, 0], &[n as i32 + 1, heads, 1, d_v]);
                k_full =
                    k_full.slice_set(&k_row, &[slot, 0, at, 0], &[slot + 1, heads, at + 1, d_k]);
                v_full =
                    v_full.slice_set(&v_row, &[slot, 0, at, 0], &[slot + 1, heads, at + 1, d_v]);
            }
        } else {
            let positions = (0..rows).map(position).collect::<Vec<_>>();
            let source = (!in_order).then(|| {
                let mut source = vec![n_active as i32; rows];
                for (n, &slot) in active_indices.iter().enumerate() {
                    source[slot] = n as i32;
                }
                Array::from_i32_slice(&source)
            });
            let spread = |new: &Array, dim: i32, dtype: i32| -> Array {
                let new = new.as_dtype(dtype);
                let Some(source) = &source else { return new };
                if n_active == rows {
                    return new.take_axis(source, 0);
                }
                let zero_row = ops::zeros(&[1, heads, 1, dim], Dtype::Float32).as_dtype(dtype);
                ops::concatenate_axis(&[&new, &zero_row], 0).take_axis(source, 0)
            };
            let at = Array::from_i32_slice_shaped(&positions, &[rows as i32, 1, 1, 1])
                .broadcast_to(&[rows as i32, heads, 1, 1]);
            let k_rows = spread(new_k, d_k, k_full.dtype_raw());
            let v_rows = spread(new_v, d_v, v_full.dtype_raw());
            k_full = k_full.put_along_axis_op(
                &at.broadcast_to(&[rows as i32, heads, 1, d_k]),
                &k_rows,
                2,
            );
            v_full = v_full.put_along_axis_op(
                &at.broadcast_to(&[rows as i32, heads, 1, d_v]),
                &v_rows,
                2,
            );
        }

        // Advance offsets for this layer only.
        for &idx in active_indices {
            self.offsets[layer_idx][idx] += 1;
        }

        // The rows to attend over, as far as the longest of them reaches
        // (T_max = max(new_offset) among active slots). Slots that are
        // consecutive and in order are a view of the buffer; any other
        // choice is gathered into a batch.
        let t_max_i32 = t_max as i32;
        let first = active_indices[0];
        let consecutive = active_indices
            .iter()
            .enumerate()
            .all(|(row, &slot)| slot == first + row);
        let gather = (!consecutive).then(|| {
            Array::from_i32_slice(&active_indices.iter().map(|&i| i as i32).collect::<Vec<_>>())
        });
        let rows_of = |buf: &Array, dim: i32| -> Array {
            if let Some(gather) = &gather {
                buf.slice(&[0, 0, 0, 0], &[rows as i32, heads, t_max_i32, dim])
                    .take_axis(gather, 0)
            } else {
                buf.slice(
                    &[first as i32, 0, 0, 0],
                    &[(first + n_active) as i32, heads, t_max_i32, dim],
                )
            }
        };
        let k_out = rows_of(&k_full, d_k);
        let v_out = rows_of(&v_full, d_v);
        let FusedStorage::Dense {
            layer_keys,
            layer_values,
            ..
        } = &mut self.storage
        else {
            unreachable!("append_rows only called for Dense storage");
        };
        layer_keys[layer_idx] = Some(k_full);
        layer_values[layer_idx] = Some(v_full);

        Ok((k_out, v_out, t_max))
    }
}

fn validate_affine_config(
    config: &KVCacheConfig,
    key_bits: u8,
    value_bits: u8,
    group_size: usize,
) -> Result<(), Exception> {
    if !affine::bits_supported(key_bits) || !affine::bits_supported(value_bits) {
        return Err(Exception::custom(format!(
            "FusedBatchKVCache: unsupported affine bits ({key_bits}, {value_bits}); supported {:?}",
            affine::SUPPORTED_BITS
        )));
    }
    if !affine::GROUP_SIZES.contains(&group_size) {
        return Err(Exception::custom(format!(
            "FusedBatchKVCache: unsupported affine group_size {group_size}; supported {:?}",
            affine::GROUP_SIZES
        )));
    }
    if config.head_dim == 0
        || config.value_head_dim == 0
        || config.head_dim % group_size != 0
        || config.value_head_dim % group_size != 0
    {
        return Err(Exception::custom(format!(
            "FusedBatchKVCache: head dims ({}, {}) must be positive multiples of group_size {group_size}",
            config.head_dim, config.value_head_dim
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(num_layers: usize, max_seq: usize, heads: usize, d: usize) -> KVCacheConfig {
        KVCacheConfig::new(num_layers, max_seq, heads, d)
    }

    #[test]
    fn fused_cache_admit_release_resets_offset() {
        let mut c = FusedBatchKVCache::new(cfg(2, 8, 2, 4), 3).unwrap();
        // Simulate two writes for slot 0 on layer 0, then release.
        c.offsets[0][0] = 2;
        c.release(0);
        assert_eq!(c.offset(0), 0);
        c.admit(0).unwrap();
        assert_eq!(c.offset(0), 0);
    }

    #[test]
    fn fused_cache_rejects_non_standard_mode() {
        let bad = cfg(1, 8, 1, 4).with_sliding_window(4);
        assert!(FusedBatchKVCache::new(bad, 2).is_err());
        let bad_rot = cfg(1, 8, 1, 4).with_rotating(4, 1);
        assert!(FusedBatchKVCache::new(bad_rot, 2).is_err());
    }

    #[test]
    fn fused_cache_update_advances_offset_and_shape() {
        let mut c = FusedBatchKVCache::new(cfg(1, 4, 2, 3), 4).unwrap();
        c.admit(0).unwrap();
        c.admit(2).unwrap();
        let new_k = Array::zeros_f32(&[2, 2, 1, 3]);
        let new_v = Array::zeros_f32(&[2, 2, 1, 3]);
        let (k, v, mask) = c
            .update_and_fetch_batched(0, &[0, 2], &new_k, &new_v)
            .unwrap();
        assert_eq!(k.shape(), &[2, 2, 1, 3]);
        assert_eq!(v.shape(), &[2, 2, 1, 3]);
        assert!(mask.is_none(), "two rows of one token each need no padding");
        assert_eq!(c.offset(0), 1);
        assert_eq!(c.offset(2), 1);
        // Slot 1 stays untouched.
        assert_eq!(c.offset(1), 0);
    }

    #[test]
    fn fused_cache_update_grows_t_max_across_steps() {
        let mut c = FusedBatchKVCache::new(cfg(1, 4, 1, 2), 2).unwrap();
        c.admit(0).unwrap();
        c.admit(1).unwrap();

        // Step 1: both active, one token each → T_max=1 on layer 0.
        let nk1 = Array::zeros_f32(&[2, 1, 1, 2]);
        let nv1 = Array::zeros_f32(&[2, 1, 1, 2]);
        let (k1, _, m1) = c.update_and_fetch_batched(0, &[0, 1], &nk1, &nv1).unwrap();
        assert_eq!(k1.shape(), &[2, 1, 1, 2]);
        assert!(m1.is_none());

        // Step 2: only slot 0 active for layer 0. Slot 0 offset becomes 2,
        // slot 1 stays at 1 → T_max on layer 0 = 2.
        let nk2 = Array::zeros_f32(&[1, 1, 1, 2]);
        let nv2 = Array::zeros_f32(&[1, 1, 1, 2]);
        let (k2, _, m2) = c.update_and_fetch_batched(0, &[0], &nk2, &nv2).unwrap();
        assert_eq!(k2.shape(), &[1, 1, 2, 2]);
        assert!(m2.is_none(), "a lone row has nothing to pad against");
        assert_eq!(c.offset(0), 2);
        assert_eq!(c.offset(1), 1);
    }

    #[test]
    fn fused_cache_offsets_are_per_layer() {
        let mut c = FusedBatchKVCache::new(cfg(2, 4, 1, 2), 1).unwrap();
        c.admit(0).unwrap();
        let nk = Array::zeros_f32(&[1, 1, 1, 2]);
        let nv = Array::zeros_f32(&[1, 1, 1, 2]);
        // Update layer 0 only — layer 1 offset must stay at 0.
        let _ = c.update_and_fetch_batched(0, &[0], &nk, &nv).unwrap();
        assert_eq!(c.offset_for(0, 0), 1);
        assert_eq!(c.offset_for(1, 0), 0);
        // Then layer 1 — independent advance.
        let _ = c.update_and_fetch_batched(1, &[0], &nk, &nv).unwrap();
        assert_eq!(c.offset_for(0, 0), 1);
        assert_eq!(c.offset_for(1, 0), 1);
    }

    use crate::kv_cache::reference_tests::{Rng, array};
    use crate::test_utils::to_f32_vec_eval;

    const H: usize = 2;
    const D: usize = 4;
    const LAYERS: usize = 3;

    /// `[layer][token][H * D]`.
    type LayerTokens = Vec<Vec<Vec<f32>>>;

    /// A dense one-row cache holding `tokens` tokens of random keys and
    /// values in every layer; also returns them as `[layer][token][H * D]`.
    fn prefilled(rng: &mut Rng, tokens: usize) -> (KVCache, LayerTokens, LayerTokens) {
        let mut cache = KVCache::new(KVCacheConfig::new(LAYERS, 2048, H, D));
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for layer in 0..LAYERS {
            let k = rng.normals(tokens * H * D, 1.0);
            let v = rng.normals(tokens * H * D, 1.0);
            // The cache's layout is [1, H, T, D]; ours is token-major.
            let to_cache = |flat: &[f32]| -> Array {
                let mut laid = vec![0.0f32; flat.len()];
                for t in 0..tokens {
                    for h in 0..H {
                        for d in 0..D {
                            laid[(h * tokens + t) * D + d] = flat[(t * H + h) * D + d];
                        }
                    }
                }
                array(&laid, &[1, H, tokens, D])
            };
            cache
                .update_and_fetch(layer, &to_cache(&k), &to_cache(&v))
                .unwrap();
            keys.push(k.chunks(H * D).map(<[f32]>::to_vec).collect());
            values.push(v.chunks(H * D).map(<[f32]>::to_vec).collect());
        }
        (cache, keys, values)
    }

    /// A row's keys as `[token][H * D]` out of a fetched `[N, H, T, D]`.
    fn row_tokens(fetched: &Array, row: usize, tokens: usize) -> Vec<Vec<f32>> {
        let t_max = fetched.dim(2) as usize;
        let flat = to_f32_vec_eval(fetched);
        (0..tokens)
            .map(|t| {
                (0..H)
                    .flat_map(|h| {
                        let base = ((row * H + h) * t_max + t) * D;
                        flat[base..base + D].to_vec()
                    })
                    .collect()
            })
            .collect()
    }

    /// Requests prefilled elsewhere and loaded into rows keep every token
    /// through decode steps that run for some rows and not others, and a row
    /// that was idle for a while picks up where it left off.
    #[test]
    fn loaded_rows_keep_their_tokens_through_uneven_decoding() {
        let mut rng = Rng::new(7);
        let lengths = [5usize, 1, 9];
        let rows = [2usize, 0, 5];
        let mut cache = FusedBatchKVCache::new(KVCacheConfig::new(LAYERS, 2048, H, D), 6).unwrap();
        let mut keys: Vec<LayerTokens> = Vec::new();
        let mut values: Vec<LayerTokens> = Vec::new();
        for (&len, &row) in lengths.iter().zip(&rows) {
            let (source, k, v) = prefilled(&mut rng, len);
            cache.admit(row).unwrap();
            cache.load_slot(row, &source).unwrap();
            assert_eq!(cache.offset(row), len);
            keys.push(k);
            values.push(v);
        }
        assert_eq!(cache.rows(), 6, "rows grow in steps, up to max_slots");

        // Steps over different subsets of the three requests.
        let schedule: [&[usize]; 5] = [&[0, 1, 2], &[2], &[1, 2], &[0], &[0, 1, 2]];
        for (step, subset) in schedule.iter().enumerate() {
            let active: Vec<usize> = subset.iter().map(|&i| rows[i]).collect();
            for layer in 0..LAYERS {
                let new: Vec<Vec<f32>> = subset.iter().map(|_| rng.normals(H * D, 1.0)).collect();
                let flat: Vec<f32> = new.iter().flatten().copied().collect();
                // [N, H, 1, D]: the token-major data is already [H][D] per row.
                let nk = array(&flat, &[subset.len(), H, 1, D]);
                let nv = nk.clone();
                let (k, v, _mask) = cache
                    .update_and_fetch_batched(layer, &active, &nk, &nv)
                    .unwrap();
                for (n, &i) in subset.iter().enumerate() {
                    keys[i][layer].push(new[n].clone());
                    values[i][layer].push(new[n].clone());
                    let have = keys[i][layer].len();
                    assert_eq!(
                        row_tokens(&k, n, have),
                        keys[i][layer],
                        "step {step}, layer {layer}: keys of request {i}"
                    );
                    assert_eq!(
                        row_tokens(&v, n, have),
                        values[i][layer],
                        "step {step}, layer {layer}: values of request {i}"
                    );
                }
            }
        }
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    #[test]
    fn buffers_grow_with_the_requests_and_are_given_back_when_idle() {
        let mut cache = FusedBatchKVCache::new(KVCacheConfig::new(LAYERS, 4096, H, D), 16).unwrap();
        assert_eq!(
            (cache.rows(), cache.capacity(), cache.memory_usage()),
            (0, 0, 0)
        );

        let mut rng = Rng::new(3);
        let (short, ..) = prefilled(&mut rng, 10);
        cache.admit(0).unwrap();
        cache.load_slot(0, &short).unwrap();
        assert_eq!((cache.rows(), cache.capacity()), (ROW_STEP, CAPACITY_STEP));
        let small = cache.memory_usage();

        // A longer request, in a later row.
        let (long, ..) = prefilled(&mut rng, 600);
        cache.admit(5).unwrap();
        cache.load_slot(5, &long).unwrap();
        assert_eq!(
            (cache.rows(), cache.capacity()),
            (2 * ROW_STEP, 3 * CAPACITY_STEP)
        );
        assert!(cache.memory_usage() > small);
        assert_eq!(
            cache.memory_usage(),
            FusedBatchKVCache::bytes_for(cache.config(), cache.rows(), cache.capacity())
        );

        assert!(!cache.release_if_idle(), "requests still hold tokens");
        cache.release(0);
        assert!(!cache.release_if_idle());
        cache.release(5);
        assert!(cache.release_if_idle());
        assert_eq!((cache.rows(), cache.capacity()), (0, 0));
    }

    #[test]
    fn a_cache_that_is_not_plain_dense_cannot_be_loaded() {
        let mut cache = FusedBatchKVCache::new(KVCacheConfig::new(1, 64, H, D), 2).unwrap();
        let quantized = KVCache::new(KVCacheConfig::new(1, 64, H, D).with_quantized(8, 64));
        assert!(cache.load_slot(0, &quantized).is_err());
        let empty = KVCache::new(KVCacheConfig::new(1, 64, H, D));
        assert!(cache.load_slot(0, &empty).is_err());
    }

    /// A decode step writes into the buffer it already has: the K/V of every
    /// request is not copied per token.
    #[test]
    fn a_decode_step_writes_in_place() {
        let mut rng = Rng::new(11);
        let mut cache = FusedBatchKVCache::new(KVCacheConfig::new(1, 2048, H, D), 4).unwrap();
        for row in 0..3 {
            let (source, ..) = prefilled(&mut rng, 20);
            cache.admit(row).unwrap();
            cache.load_slot(row, &source).unwrap();
        }
        let active = [0usize, 1, 2];
        let address = |cache: &FusedBatchKVCache| match &cache.storage {
            FusedStorage::Dense { layer_keys, .. } => layer_keys[0].as_ref().unwrap().data_ptr(),
            _ => unreachable!("expected Dense"),
        };
        let mut moves = 0;
        for _ in 0..24 {
            let before = address(&cache);
            let nk = array(&rng.normals(3 * H * D, 1.0), &[3, H, 1, D]);
            let (k, v, m) = cache
                .update_and_fetch_batched(0, &active, &nk, &nk)
                .unwrap();
            k.eval();
            v.eval();
            assert!(m.is_none());
            drop((k, v, m));
            if address(&cache) != before {
                moves += 1;
            }
        }
        // MLX hands a buffer over once the previous command buffer has let
        // go of it, which on a loaded machine is sometimes later than the next
        // write; a cache that copies every step moves at all of them.
        assert!(moves <= 6, "{moves} of 24 steps moved the buffer");
    }

    #[test]
    fn fused_cache_rejects_shape_mismatch() {
        let mut c = FusedBatchKVCache::new(cfg(1, 4, 2, 3), 2).unwrap();
        c.admit(0).unwrap();
        let bad_k = Array::zeros_f32(&[1, 2, 1, 4]); // wrong head_dim
        let good_v = Array::zeros_f32(&[1, 2, 1, 3]);
        assert!(
            c.update_and_fetch_batched(0, &[0], &bad_k, &good_v)
                .is_err()
        );
    }

    #[test]
    fn fused_cache_shares_frozen_prefix_without_cow_and_falls_back_when_mixed() {
        let mut rng = Rng::new(42);
        let (mut prefix_cache, ..) = prefilled(&mut rng, 128);
        prefix_cache.freeze_shared_prefix(99);
        assert_eq!(prefix_cache.shared_prefix_id(), Some(99));
        assert_eq!(prefix_cache.shared_prefix_len(), 128);
        let prefix_ptr = prefix_cache.layer_prefix_and_tail(0).unwrap().0.data_ptr();

        let mut fused = FusedBatchKVCache::new(KVCacheConfig::new(1, 512, H, D), 12).unwrap();
        // Admit 4 slots from the same frozen prefix (two with small private tails).
        for row in 0..4usize {
            let mut slot_cache = prefix_cache.fork();
            if row % 2 == 1 {
                let extra = array(&rng.normals((row + 1) * H * D, 1.0), &[1, H, row + 1, D]);
                let _ = slot_cache.append_two_segment(0, &extra, &extra).unwrap();
            }
            fused.admit(row).unwrap();
            fused.load_slot(row, &slot_cache).unwrap();
        }
        assert!(fused.has_shared_prefix());
        let stored_ptr = match &fused.storage {
            FusedStorage::Dense { prefix_keys, .. } => prefix_keys[0].as_ref().unwrap().data_ptr(),
            _ => unreachable!("expected Dense"),
        };
        assert_eq!(
            stored_ptr, prefix_ptr,
            "shared prefix buffer must stay immutable at original pointer"
        );
        // Only the small private tail capacity (~64/256 positions) is allocated across rows,
        // NOT 4 * 128 prefix tokens.
        assert!(fused.capacity() <= CAPACITY_STEP);

        // Two-segment decode step across all 4 active slots leaves prefix pointer untouched.
        let active = [0usize, 1, 2, 3];
        let nk = array(&rng.normals(4 * H * D, 1.0), &[4, H, 1, D]);
        let nv = array(&rng.normals(4 * H * D, 1.0), &[4, H, 1, D]);
        let seg = fused
            .update_and_fetch_two_segment_batched(0, &active, &nk, &nv)
            .unwrap()
            .expect("should stay in two-segment mode");
        assert_eq!(seg.prefix_len, 128);
        assert_eq!(seg.prefix_k.data_ptr(), prefix_ptr);
        seg.tail_lengths.eval();
        assert_eq!(seg.tail_lengths.as_slice::<i32>(), &[1, 3, 1, 5]);

        assert_eq!(seg.query_offsets.as_slice::<i32>(), &[128, 130, 128, 132]);
        let before = fused.offsets().to_vec();
        for invalid in [[0, 1, 1, 3], [0, 1, 2, 12]] {
            assert!(
                fused
                    .update_and_fetch_two_segment_batched(0, &invalid, &nk, &nv)
                    .is_err()
            );
            assert!(
                fused
                    .update_and_fetch_batched(0, &invalid, &nk, &nv)
                    .is_err()
            );
            assert!(fused.has_shared_prefix());
            assert_eq!(fused.offsets(), before);
            let stored_ptr = match &fused.storage {
                FusedStorage::Dense { prefix_keys, .. } => {
                    prefix_keys[0].as_ref().unwrap().data_ptr()
                }
                _ => unreachable!("expected Dense"),
            };
            assert_eq!(stored_ptr, prefix_ptr);
        }
        let reordered = fused
            .update_and_fetch_two_segment_batched(0, &[3, 1, 0, 2], &nk, &nv)
            .unwrap()
            .unwrap();
        assert_eq!(
            reordered.query_offsets.as_slice::<i32>(),
            &[133, 131, 129, 129]
        );
        assert_eq!(reordered.tail_lengths.as_slice::<i32>(), &[6, 4, 2, 2]);

        // Adding a slot without the shared prefix cleanly materializes back to contiguous.
        let (other_src, ..) = prefilled(&mut rng, 10);
        fused.admit(4).unwrap();
        fused.load_slot(4, &other_src).unwrap();
        assert!(!fused.has_shared_prefix());
        assert_eq!(fused.offset(4), 10);
    }

    #[test]
    fn is_full_dense_remains_standard_only_while_supports_fused_batch_allows_compressed() {
        let std_cfg = KVCacheConfig::new(2, 256, 2, 64);
        assert!(std_cfg.is_full_dense());
        assert!(std_cfg.supports_fused_batch());

        let q8 = std_cfg.clone().with_quantized(8, 64);
        assert!(!q8.is_full_dense());
        assert!(q8.supports_fused_batch());

        let q4 = std_cfg.clone().with_quantized(4, 64);
        assert!(!q4.is_full_dense());
        assert!(q4.supports_fused_batch());

        let asym = std_cfg.clone().with_asymmetric_quantized(8, 4, 64);
        assert!(!asym.is_full_dense());
        assert!(asym.supports_fused_batch());

        let tq = std_cfg.clone().with_turboquant(4, 4);
        assert!(!tq.is_full_dense());
        assert!(tq.supports_fused_batch());

        let sliding = std_cfg.clone().with_sliding_window(32);
        assert!(!sliding.is_full_dense());
        assert!(!sliding.supports_fused_batch());

        let windowed = std_cfg
            .clone()
            .with_layer_windows(|i| (i == 0).then_some(32));
        assert!(!windowed.is_full_dense());
        assert!(!windowed.supports_fused_batch());

        let hetero = std_cfg.with_layer_shapes(|i| if i == 0 { (2, 64, 64) } else { (1, 32, 32) });
        assert!(!hetero.is_full_dense());
        assert!(!hetero.supports_fused_batch());
    }

    #[test]
    fn bytes_for_reports_compressed_memory_smaller_than_dense() {
        let base = KVCacheConfig::new(4, 4096, 8, 128).with_dtype(Dtype::Bfloat16);
        let dense_bytes = FusedBatchKVCache::bytes_for(&base, 4, 2048);
        let q8_bytes = FusedBatchKVCache::bytes_for(&base.clone().with_quantized(8, 64), 4, 2048);
        let q4_bytes = FusedBatchKVCache::bytes_for(&base.clone().with_quantized(4, 64), 4, 2048);
        let asym_bytes = FusedBatchKVCache::bytes_for(
            &base.clone().with_asymmetric_quantized(8, 4, 64),
            4,
            2048,
        );
        let tq_cfg = crate::kv_cache::TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(64))
            .with_sink_tokens(4);
        let tq_bytes =
            FusedBatchKVCache::bytes_for(&base.clone().with_turboquant_config(tq_cfg), 4, 2048);
        let tq_mixed_cfg = crate::kv_cache::TurboQuantConfig::preset_q3_5(128)
            .with_recent_window(Some(64))
            .with_sink_tokens(4);
        let tq_mixed_bytes =
            FusedBatchKVCache::bytes_for(&base.with_turboquant_config(tq_mixed_cfg), 4, 2048);

        assert!(q8_bytes < dense_bytes, "q8={q8_bytes} dense={dense_bytes}");
        assert!(asym_bytes < q8_bytes, "asym={asym_bytes} q8={q8_bytes}");
        assert!(q4_bytes < asym_bytes, "q4={q4_bytes} asym={asym_bytes}");
        assert!(tq_bytes < dense_bytes, "tq={tq_bytes} dense={dense_bytes}");
        assert!(
            tq_mixed_bytes < tq_bytes,
            "tq_mixed={tq_mixed_bytes} tq={tq_bytes}"
        );
    }

    #[test]
    fn attend_compressed_batched_returns_none_in_dense_mode() {
        let mut cache = FusedBatchKVCache::new(KVCacheConfig::new(1, 64, 2, 64), 2).unwrap();
        cache.admit(0).unwrap();
        let q = Array::zeros_f32(&[1, 4, 1, 64]);
        let kv = Array::zeros_f32(&[1, 2, 1, 64]);
        assert!(
            cache
                .attend_compressed_batched(0, &[0], &q, &kv, &kv, 0.125, None, None)
                .unwrap()
                .is_none()
        );
    }

    fn run_affine_ragged_parity(config: KVCacheConfig, label: &str) {
        let mut rng = Rng::new(101);
        let h_kv = config.num_kv_heads;
        let h_q = h_kv * 2; // exercise GQA broadcasting
        let d = config.head_dim;
        let scale = (d as f32).sqrt().recip();
        let attn_cfg =
            pmetal_runtime::nn::FusedAttentionConfig::new(h_q as i32, h_kv as i32, d as i32);
        let lengths = [7usize, 3, 19];
        let slots = [2usize, 0, 3]; // unsorted, non-contiguous

        let mut fused = FusedBatchKVCache::new(config.clone(), 4).unwrap();
        let mut per_slot: Vec<KVCache> = Vec::with_capacity(lengths.len());
        for (&len, &slot) in lengths.iter().zip(&slots) {
            let mut solo = KVCache::new(config.clone());
            for layer in 0..config.num_layers {
                let k = array(&rng.normals(len * h_kv * d, 0.5), &[1, h_kv, len, d]);
                let v = array(&rng.normals(len * h_kv * d, 0.5), &[1, h_kv, len, d]);
                solo.update_and_fetch(layer, &k, &v).unwrap();
            }
            fused.admit(slot).unwrap();
            fused.load_slot(slot, &solo).unwrap();
            assert_eq!(fused.offset(slot), len);
            per_slot.push(solo);
        }
        assert!(fused.memory_usage() > 0);
        let dense_equiv = KVCacheConfig::new(
            config.num_layers,
            config.max_seq_len,
            config.num_kv_heads,
            config.head_dim,
        )
        .with_dtype(config.dtype);
        assert!(
            fused.memory_usage()
                < FusedBatchKVCache::bytes_for(&dense_equiv, fused.rows(), fused.capacity()),
            "{label}: fused affine memory {} should be less than dense {}",
            fused.memory_usage(),
            FusedBatchKVCache::bytes_for(&dense_equiv, fused.rows(), fused.capacity())
        );

        // Run 4 decode steps including ragged subsets and unsorted active indices.
        let schedules: [&[usize]; 4] = [&[0, 1, 2], &[2, 0, 1], &[2], &[0, 2]];
        for (step, subset) in schedules.iter().enumerate() {
            let active: Vec<usize> = subset.iter().map(|&i| slots[i]).collect();
            for layer in 0..config.num_layers {
                let mut q_all = Vec::with_capacity(subset.len() * h_q * d);
                let mut k_all = Vec::with_capacity(subset.len() * h_kv * d);
                let mut v_all = Vec::with_capacity(subset.len() * h_kv * d);
                let mut expected_rows = Vec::with_capacity(subset.len());
                for &req in *subset {
                    let qv = rng.normals(h_q * d, 0.5);
                    let kv = rng.normals(h_kv * d, 0.5);
                    let vv = rng.normals(h_kv * d, 0.5);
                    q_all.extend_from_slice(&qv);
                    k_all.extend_from_slice(&kv);
                    v_all.extend_from_slice(&vv);
                    let q_i = array(&qv, &[1, h_q, 1, d]);
                    let k_i = array(&kv, &[1, h_kv, 1, d]);
                    let v_i = array(&vv, &[1, h_kv, 1, d]);
                    let out_i = per_slot[req]
                        .try_compressed_attention(layer, &q_i, &k_i, &v_i, &attn_cfg)
                        .unwrap()
                        .expect("affine compressed attention");
                    expected_rows.push(to_f32_vec_eval(&out_i));
                }
                let n = subset.len();
                let q_b = array(&q_all, &[n, h_q, 1, d]);
                let k_b = array(&k_all, &[n, h_kv, 1, d]);
                let v_b = array(&v_all, &[n, h_kv, 1, d]);
                let out_b = fused
                    .attend_compressed_batched(layer, &active, &q_b, &k_b, &v_b, scale, None, None)
                    .unwrap()
                    .expect("fused affine attention");
                let got = to_f32_vec_eval(&out_b);
                for (row, want) in expected_rows.iter().enumerate() {
                    let row_got = &got[row * h_q * d..(row + 1) * h_q * d];
                    let err = row_got
                        .iter()
                        .zip(want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        err < 2e-4,
                        "{label} step {step} layer {layer} row {row}: max err {err}"
                    );
                }
            }
        }
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    #[test]
    fn affine_q8_ragged_parity_with_per_slot() {
        let cfg = KVCacheConfig::new(2, 512, 2, 64).with_quantized(8, 64);
        run_affine_ragged_parity(cfg, "q8");
    }

    #[test]
    fn affine_q4_ragged_parity_with_per_slot() {
        let cfg = KVCacheConfig::new(2, 512, 2, 64).with_quantized(4, 64);
        run_affine_ragged_parity(cfg, "q4");
    }

    #[test]
    fn affine_asymmetric_k8_v4_ragged_parity_with_per_slot() {
        let cfg = KVCacheConfig::new(2, 512, 2, 64).with_asymmetric_quantized(8, 4, 64);
        run_affine_ragged_parity(cfg, "k8v4");
    }

    #[test]
    fn affine_sliding_window_and_full_inactive_guard() {
        let mut rng = Rng::new(202);
        let (h_kv, h_q, d) = (2usize, 4usize, 64usize);
        let scale = (d as f32).sqrt().recip();
        let cfg = KVCacheConfig::new(1, 32, h_kv, d).with_quantized(8, 64);
        let mut fused = FusedBatchKVCache::new(cfg.clone(), 4).unwrap();
        let mut solo_0 = KVCache::new(cfg.clone());
        let mut solo_1 = KVCache::new(cfg.clone());
        let mut solo_2 = KVCache::new(cfg.clone());

        // Slot 2 sits at max_seq_len - 1 and receives one more token to hit capacity.
        for (solo, slot, len) in [
            (&mut solo_0, 0usize, 10usize),
            (&mut solo_1, 1usize, 4usize),
            (&mut solo_2, 2usize, 31usize),
        ] {
            let k = array(&rng.normals(len * h_kv * d, 0.5), &[1, h_kv, len, d]);
            let v = array(&rng.normals(len * h_kv * d, 0.5), &[1, h_kv, len, d]);
            solo.update_and_fetch(0, &k, &v).unwrap();
            fused.admit(slot).unwrap();
            fused.load_slot(slot, solo).unwrap();
        }
        // Advance slot 2 to max_seq_len (32).
        let attn_cfg =
            pmetal_runtime::nn::FusedAttentionConfig::new(h_q as i32, h_kv as i32, d as i32);
        let q2 = array(&rng.normals(h_q * d, 0.5), &[1, h_q, 1, d]);
        let k2 = array(&rng.normals(h_kv * d, 0.5), &[1, h_kv, 1, d]);
        let v2 = array(&rng.normals(h_kv * d, 0.5), &[1, h_kv, 1, d]);
        fused
            .attend_compressed_batched(0, &[2], &q2, &k2, &v2, scale, None, None)
            .unwrap()
            .unwrap();
        assert_eq!(fused.offset(2), 32);

        // Now decode slots [0, 1] while inactive slot 2 is at capacity (triggers
        // `has_full_inactive` branch) with sliding_window = 5!
        let win = 5usize;
        let attn_win = attn_cfg.with_mask_type(
            pmetal_runtime::nn::AttentionMaskType::SlidingWindow(win as i32),
        );
        let (mut qa, mut ka, mut va, mut want_rows) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for solo in [&mut solo_0, &mut solo_1] {
            let qv = rng.normals(h_q * d, 0.5);
            let kv = rng.normals(h_kv * d, 0.5);
            let vv = rng.normals(h_kv * d, 0.5);
            qa.extend_from_slice(&qv);
            ka.extend_from_slice(&kv);
            va.extend_from_slice(&vv);
            let out_i = solo
                .try_compressed_attention(
                    0,
                    &array(&qv, &[1, h_q, 1, d]),
                    &array(&kv, &[1, h_kv, 1, d]),
                    &array(&vv, &[1, h_kv, 1, d]),
                    &attn_win,
                )
                .unwrap()
                .unwrap();
            want_rows.push(to_f32_vec_eval(&out_i));
        }
        let out = fused
            .attend_compressed_batched(
                0,
                &[0, 1],
                &array(&qa, &[2, h_q, 1, d]),
                &array(&ka, &[2, h_kv, 1, d]),
                &array(&va, &[2, h_kv, 1, d]),
                scale,
                Some(win),
                None,
            )
            .unwrap()
            .unwrap();
        let got = to_f32_vec_eval(&out);
        for (row, want) in want_rows.iter().enumerate() {
            let row_got = &got[row * h_q * d..(row + 1) * h_q * d];
            let err = row_got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 2e-4, "full-inactive sliding row {row}: max err {err}");
        }
        assert_eq!(
            fused.offset(2),
            32,
            "full inactive slot must stay untouched"
        );
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    fn run_turbo_ragged_parity(tq_cfg: crate::kv_cache::TurboQuantConfig, label: &str) {
        let mut rng = Rng::new(303);
        let (h_kv, h_q, d) = (2usize, 4usize, 64usize);
        let scale = (d as f32).sqrt().recip();
        let cfg = KVCacheConfig::new(2, 512, h_kv, d).with_turboquant_config(tq_cfg);
        let attn_cfg =
            pmetal_runtime::nn::FusedAttentionConfig::new(h_q as i32, h_kv as i32, d as i32);

        // Ragged lengths: row 0 has cold+sinks+ring, row 1 is dense-only (0 cold!),
        // row 2 has deep cold history with ring wrap-around.
        let lengths = [48usize, 6, 80];
        let slots = [2usize, 0, 1]; // unsorted, non-contiguous

        let mut fused = FusedBatchKVCache::new(cfg.clone(), 4).unwrap();
        let mut per_slot = Vec::with_capacity(lengths.len());
        for (&len, &slot) in lengths.iter().zip(&slots) {
            let mut solo = KVCache::new(cfg.clone());
            for layer in 0..cfg.num_layers {
                let k = array(&rng.normals(len * h_kv * d, 0.5), &[1, h_kv, len, d]);
                let v = array(&rng.normals(len * h_kv * d, 0.5), &[1, h_kv, len, d]);
                solo.update_and_fetch(layer, &k, &v).unwrap();
            }
            fused.admit(slot).unwrap();
            fused.load_slot(slot, &solo).unwrap();
            assert_eq!(fused.offset(slot), len);
            per_slot.push(solo);
        }

        // Verify logit_softcap cleanly declines on TurboQuant without advancing offsets.
        let q_probe = array(&rng.normals(h_q * d, 0.5), &[1, h_q, 1, d]);
        let kv_probe = array(&rng.normals(h_kv * d, 0.5), &[1, h_kv, 1, d]);
        assert!(
            fused
                .attend_compressed_batched(
                    0,
                    &[slots[0]],
                    &q_probe,
                    &kv_probe,
                    &kv_probe,
                    scale,
                    None,
                    Some(30.0)
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(fused.offset(slots[0]), lengths[0]);

        // Decode 20 steps so ring eviction fires on both fused and solo caches.
        let schedules: [&[usize]; 3] = [&[0, 1, 2], &[2, 0, 1], &[1, 2]];
        for step in 0..20usize {
            let subset = schedules[step % schedules.len()];
            let active: Vec<usize> = subset.iter().map(|&i| slots[i]).collect();
            for layer in 0..cfg.num_layers {
                let mut q_all = Vec::with_capacity(subset.len() * h_q * d);
                let mut k_all = Vec::with_capacity(subset.len() * h_kv * d);
                let mut v_all = Vec::with_capacity(subset.len() * h_kv * d);
                let mut expected_rows = Vec::with_capacity(subset.len());
                for &req in subset {
                    let qv = rng.normals(h_q * d, 0.5);
                    let kv = rng.normals(h_kv * d, 0.5);
                    let vv = rng.normals(h_kv * d, 0.5);
                    q_all.extend_from_slice(&qv);
                    k_all.extend_from_slice(&kv);
                    v_all.extend_from_slice(&vv);
                    let out_i = per_slot[req]
                        .try_compressed_attention(
                            layer,
                            &array(&qv, &[1, h_q, 1, d]),
                            &array(&kv, &[1, h_kv, 1, d]),
                            &array(&vv, &[1, h_kv, 1, d]),
                            &attn_cfg,
                        )
                        .unwrap()
                        .expect("turboquant compressed attention");
                    expected_rows.push(to_f32_vec_eval(&out_i));
                }
                let n = subset.len();
                let out_b = fused
                    .attend_compressed_batched(
                        layer,
                        &active,
                        &array(&q_all, &[n, h_q, 1, d]),
                        &array(&k_all, &[n, h_kv, 1, d]),
                        &array(&v_all, &[n, h_kv, 1, d]),
                        scale,
                        None,
                        None,
                    )
                    .unwrap()
                    .expect("fused turboquant attention");
                let got = to_f32_vec_eval(&out_b);
                for (row, want) in expected_rows.iter().enumerate() {
                    let row_got = &got[row * h_q * d..(row + 1) * h_q * d];
                    let err = row_got
                        .iter()
                        .zip(want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        err < 2e-3,
                        "{label} step {step} layer {layer} row {row}: max err {err}"
                    );
                }
            }
        }
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    #[test]
    fn turboquant_uniform_ragged_parity_with_per_slot() {
        let tq = crate::kv_cache::TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(16))
            .with_sink_tokens(4);
        run_turbo_ragged_parity(tq, "tq_uniform_4b");
    }

    #[test]
    fn turboquant_mixed_q3_5_ragged_parity_with_per_slot() {
        let tq = crate::kv_cache::TurboQuantConfig::preset_q3_5(64)
            .with_recent_window(Some(16))
            .with_sink_tokens(4);
        run_turbo_ragged_parity(tq, "tq_mixed_q3_5");
    }
}
