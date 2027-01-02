//! Key-Value cache for efficient autoregressive inference.
//!
//! KV caching stores previously computed key and value tensors during generation,
//! avoiding redundant computation of attention for past tokens.
//!
//! ## Memory-Compute Tradeoff
//!
//! - **Without KV cache**: O(n²) attention computation per token
//! - **With KV cache**: O(n) attention computation per token
//!
//! For a sequence of length n, KV caching reduces total generation complexity
//! from O(n³) to O(n²), providing significant speedups for long sequences.
//!
//! ## Tensor Format (SOTA Performance)
//!
//! Keys/values are stored in **attention format** `[B, heads, seq, head_dim]`:
//! - Axis 0: Batch dimension
//! - Axis 1: Number of KV heads
//! - Axis 2: Sequence length (grows during generation)
//! - Axis 3: Head dimension
//!
//! This eliminates transpose overhead
//! during cached generation. The sequence dimension is axis 2.
//!
//! ## Modes
//!
//! A [`KVCacheConfig`]'s [`CacheMode`] says how a layer stores its tokens:
//!
//! - **Standard**: every token, in the model's dtype, in a buffer written in
//!   place and doubled as it fills.
//! - **Sliding window / rotating**: the newest `window` tokens, and for a
//!   rotating cache the first few as attention sinks. Memory is bounded by
//!   the window; a call returns what its queries may attend to (see
//!   [`KVCache::update_and_fetch`] and [`KVCache::window_mask`]).
//! - **Quantized**: MLX affine groups of 32, 64 or 128 channels at 2 to 8
//!   bits, attended on the packed rows (`quantized_matmul`) for a decode
//!   step.
//! - **TurboQuant**: the runtime's rotation-based quantizer, with the first
//!   tokens and the newest ones kept exact; the 2.5- and 3.5-bit presets
//!   are mixed-precision.
//!
//! A model asks a compressed cache to attend itself with
//! [`KVCache::try_compressed_attention`] and falls back to
//! [`KVCache::update_and_fetch`], which works for every mode.
//!
//! [`KVCache::rollback`] gives back the newest tokens (speculative decoding),
//! [`KVCache::fork`] shares a cache's arrays with an independent copy (prefix
//! reuse, see [`crate::prefix_cache`]).
//!
//! ## Usage
//!
//! ```
//! use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
//! use pmetal_runtime::compat::{Dtype, ops};
//!
//! let mut cache = KVCache::new(KVCacheConfig::new(2, 16, 2, 4));
//! let new_keys = ops::zeros(&[1, 2, 1, 4], Dtype::Float32);
//! let new_values = ops::zeros(&[1, 2, 1, 4], Dtype::Float32);
//! for _step in 0..3 {
//!     let _offset = cache.rope_offset_for(0);
//!     let (keys, values) = cache.update_and_fetch(0, &new_keys, &new_values).unwrap();
//!     assert_eq!(values.shape(), keys.shape());
//! }
//! assert_eq!(cache.rope_offset_for(0), 3);
//! ```

mod affine;
mod dense;
mod fused_batch;
mod fused_turbo;
mod mamba;
#[cfg(test)]
mod reference_tests;
mod standard;
#[cfg(test)]
mod tests;
mod turbo;

pub use fused_batch::*;
pub use mamba::*;
pub use pmetal_runtime::turboquant::{
    DEFAULT_RECENT_WINDOW, DEFAULT_SINK_TOKENS, TurboQuantConfig, TurboQuantTensorConfig,
};
pub use standard::*;

/// Deterministic Haar-orthogonal rotation seed used by `PMKV0001` TurboQuant
/// snapshots (matches `pmetal_runtime::turboquant`).
pub(crate) const fn turbo_rotation_seed() -> u64 {
    turbo::TURBOQUANT_ROTATION_SEED
}

/// Rotation family identifier stored in `PMKV0001` TurboQuant fingerprints.
pub(crate) const fn turbo_rotation_kind() -> &'static str {
    turbo::TURBOQUANT_ROTATION_KIND
}

use pmetal_runtime::compat::Dtype;

/// Configuration for KV cache.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct KVCacheConfig {
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Number of key-value heads (for GQA/MQA).
    pub num_kv_heads: usize,
    /// Key dimension per head.
    pub head_dim: usize,
    /// Value dimension per head. Defaults to `head_dim`.
    pub value_head_dim: usize,
    /// Data type for cached tensors.
    pub dtype: Dtype,
    /// Cache mode.
    pub mode: CacheMode,
    layer_windows: Vec<Option<usize>>,
    // (KV heads, key channels, value channels). Zero heads denote a layer
    // that reuses another layer's keys instead of storing a copy.
    pub(crate) layer_shapes: Vec<(usize, usize, usize)>,
}

/// KV cache mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheMode {
    /// Standard cache - stores all past tokens.
    #[default]
    Standard,
    /// Sliding window cache: a query attends to the `window_size` newest
    /// tokens, its own included. Memory is bounded by the window however
    /// long the sequence runs.
    SlidingWindow {
        /// Tokens a query attends to, its own included.
        window_size: usize,
    },
    /// Sliding window with attention sinks: a query attends to the first
    /// `keep` tokens of the sequence and to the newest ones, `max_size` in
    /// all. Keeping the first tokens keeps the softmax stable once the
    /// window has moved past them (arXiv:2309.17453).
    Rotating {
        /// Tokens a query attends to, the sinks and its own included.
        max_size: usize,
        /// Number of initial tokens to always keep (typically prompt tokens).
        keep: usize,
    },
    /// Quantized cache - stores K/V in lower precision.
    /// Reduces memory by 2-8x depending on bits.
    Quantized {
        /// Number of bits for quantization (2, 3, 4, 5, 6, or 8).
        bits: u8,
        /// Group size for quantization (default: 64).
        group_size: usize,
    },
    /// Asymmetric quantized cache - different precision for K and V.
    /// K is more sensitive to quantization than V (community benchmarks confirm
    /// <0.4% PPL diff at q8_0, V tolerates more aggressive quantization).
    /// Recommended: K@q8, V@q4 for best quality/memory tradeoff.
    AsymmetricQuantized {
        /// Number of bits for key quantization (2, 3, 4, 5, 6, or 8).
        key_bits: u8,
        /// Number of bits for value quantization (2, 3, 4, 5, 6, or 8).
        value_bits: u8,
        /// Group size for quantization (default: 64).
        group_size: usize,
    },
    /// TurboQuant cache - orthogonal rotation + Lloyd-Max scalar quantization.
    TurboQuant {
        /// TurboQuant K/V configuration.
        config: TurboQuantConfig,
    },
}

impl CacheMode {
    /// Human-readable description of the cache mode.
    pub fn describe(&self) -> String {
        match self {
            CacheMode::Standard => "standard".to_string(),
            CacheMode::SlidingWindow { window_size } => format!("sliding-{window_size}"),
            CacheMode::Rotating { max_size, .. } => format!("rotating-{max_size}"),
            CacheMode::Quantized { bits, group_size } => format!("q{bits}_0 (group={group_size})"),
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => {
                format!("K@q{key_bits},V@q{value_bits} (group={group_size})")
            }
            CacheMode::TurboQuant { config } => format!(
                "turboquant K@{},V@{}",
                describe_turboquant_tensor(config.keys),
                describe_turboquant_tensor(config.values)
            ),
        }
    }
}

fn describe_turboquant_tensor(config: TurboQuantTensorConfig) -> String {
    match config {
        TurboQuantTensorConfig::Uniform { bits } => format!("{bits}b"),
        TurboQuantTensorConfig::Mixed {
            regular_bits,
            outlier_bits,
            outlier_count,
        } => format!("{regular_bits}/{outlier_bits}b (+{outlier_count} outliers)"),
    }
}

/// Returns whether MLX can quantize K/V cache rows of these head dimensions
/// in groups of `group_size`: a size its affine quantizer packs (32, 64 or
/// 128) that divides both.
pub fn group_size_supported_for_dims(
    key_head_dim: usize,
    value_head_dim: usize,
    group_size: usize,
) -> bool {
    affine::GROUP_SIZES.contains(&group_size)
        && (key_head_dim == 0 || key_head_dim % group_size == 0)
        && (value_head_dim == 0 || value_head_dim % group_size == 0)
}

/// The best supported quantization group size for a K/V head-dimension pair:
/// `preferred` if it works, else the largest that does. `None` when no group
/// MLX packs divides both dimensions (a head dimension of 80, say), in which
/// case the cache cannot be affine-quantized.
pub fn compatible_group_size_for_dims(
    key_head_dim: usize,
    value_head_dim: usize,
    preferred: usize,
) -> Option<usize> {
    std::iter::once(preferred)
        .chain(affine::GROUP_SIZES.into_iter().rev())
        .find(|&g| group_size_supported_for_dims(key_head_dim, value_head_dim, g))
}

/// Sanitizes a TurboQuant tensor config for a specific head dimension.
///
/// Mixed-bit configs clamp their outlier count into the valid per-head range.
/// Degenerate dimensions fall back to a uniform config using the higher bit
/// width to avoid invalid mixed schedules.
pub fn sanitize_turboquant_tensor_config(
    head_dim: usize,
    config: TurboQuantTensorConfig,
) -> TurboQuantTensorConfig {
    match config {
        TurboQuantTensorConfig::Uniform { .. } => config,
        TurboQuantTensorConfig::Mixed {
            regular_bits,
            outlier_bits,
            outlier_count,
        } => {
            if head_dim <= 1 {
                TurboQuantTensorConfig::uniform(outlier_bits.max(regular_bits))
            } else {
                TurboQuantTensorConfig::mixed(
                    regular_bits,
                    outlier_bits,
                    outlier_count.clamp(1, head_dim - 1),
                )
            }
        }
    }
}

/// Sanitizes a TurboQuant K/V config for concrete key and value head
/// dimensions.
pub fn sanitize_turboquant_config(
    key_head_dim: usize,
    value_head_dim: usize,
    config: TurboQuantConfig,
) -> TurboQuantConfig {
    TurboQuantConfig {
        keys: sanitize_turboquant_tensor_config(key_head_dim, config.keys),
        values: sanitize_turboquant_tensor_config(value_head_dim, config.values),
        ..config
    }
}

/// Sanitizes a cache mode for a concrete pair of key/value head dimensions.
///
/// This normalizes quantized group sizes and TurboQuant mixed-bit schedules so
/// all cache construction sites use the same rules.
pub fn sanitize_cache_mode_for_dims(
    key_head_dim: usize,
    value_head_dim: usize,
    mode: CacheMode,
) -> CacheMode {
    let dense = |why: &str| {
        tracing::warn!(
            key_head_dim,
            value_head_dim,
            mode = %mode.describe(),
            "KV cache: {why}; keeping the cache dense"
        );
        CacheMode::Standard
    };
    match mode {
        CacheMode::Quantized { bits, group_size } => {
            if !affine::bits_supported(bits) {
                return dense("MLX cannot pack that many bits");
            }
            match compatible_group_size_for_dims(key_head_dim, value_head_dim, group_size) {
                Some(group_size) => CacheMode::Quantized { bits, group_size },
                None => dense("no quantization group divides the head dimensions"),
            }
        }
        CacheMode::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        } => {
            if !affine::bits_supported(key_bits) || !affine::bits_supported(value_bits) {
                return dense("MLX cannot pack that many bits");
            }
            match compatible_group_size_for_dims(key_head_dim, value_head_dim, group_size) {
                Some(group_size) => CacheMode::AsymmetricQuantized {
                    key_bits,
                    value_bits,
                    group_size,
                },
                None => dense("no quantization group divides the head dimensions"),
            }
        }
        CacheMode::TurboQuant { config } => CacheMode::TurboQuant {
            config: sanitize_turboquant_config(key_head_dim, value_head_dim, config),
        },
        other => other,
    }
}

/// Sanitizes a cache mode using a base KV cache configuration.
pub fn sanitize_cache_mode_for_config(config: &KVCacheConfig, mode: CacheMode) -> CacheMode {
    let mut safe = sanitize_cache_mode_for_dims(config.head_dim, config.value_head_dim, mode);
    for &(heads, k, v) in &config.layer_shapes {
        if heads > 0 {
            safe = sanitize_cache_mode_for_dims(k, v, safe);
        }
    }
    safe
}

impl KVCacheConfig {
    /// Create a new KV cache configuration.
    pub fn new(
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            value_head_dim: head_dim,
            dtype: Dtype::Float32,
            mode: CacheMode::Standard,
            layer_windows: Vec::new(),
            layer_shapes: Vec::new(),
        }
    }

    /// Describe heterogeneous KV geometry. Supply (heads, key width, value
    /// width) for each layer and zero heads for a shared-KV consumer.
    pub fn with_layer_shapes(mut self, shape: impl FnMut(usize) -> (usize, usize, usize)) -> Self {
        self.layer_shapes = (0..self.num_layers).map(shape).collect();
        if self
            .layer_shapes
            .iter()
            .all(|&row| row == (self.num_kv_heads, self.head_dim, self.value_head_dim))
        {
            self.layer_shapes.clear();
        }
        self
    }

    /// Effective (head count, key width, value width) for a cache slot.
    pub fn layer_shape(&self, layer: usize) -> (usize, usize, usize) {
        self.layer_shapes.get(layer).copied().unwrap_or((
            self.num_kv_heads,
            self.head_dim,
            self.value_head_dim,
        ))
    }

    /// Bound the dense history of local attention layers. Return None for
    /// global attention. Explicit quantized or uniform modes take precedence.
    /// The most recent append can rewind in full. Older history may be evicted.
    pub fn with_layer_windows(mut self, mut window: impl FnMut(usize) -> Option<usize>) -> Self {
        self.layer_windows = (0..self.num_layers)
            .map(|i| {
                window(i)
                    .map(|n| n.max(1))
                    .filter(|&n| n < self.max_seq_len)
            })
            .collect();
        if self.layer_windows.iter().all(Option::is_none) {
            self.layer_windows.clear();
        }
        self
    }

    pub(crate) fn layer_windows(&self) -> Option<&[Option<usize>]> {
        (self.mode == CacheMode::Standard
            && !self.layer_windows.is_empty()
            && self.layer_windows.len() == self.num_layers)
            .then_some(&self.layer_windows)
    }

    fn layer_window(&self, layer: usize) -> Option<dense::Window> {
        match self.layer_windows() {
            Some(windows) => windows
                .get(layer)
                .copied()
                .flatten()
                .map(|recent| dense::Window { sinks: 0, recent }),
            None => dense::Window::of(self.mode),
        }
    }

    /// Size of a contiguous local window, excluding modes with attention sinks.
    pub fn sliding_window_for(&self, layer: usize) -> Option<usize> {
        self.layer_window(layer)
            .filter(|w| w.sinks == 0)
            .map(|w| w.recent)
    }

    /// True for a uniform full-history layout suitable for fused or paged storage.
    pub fn is_full_dense(&self) -> bool {
        self.mode == CacheMode::Standard
            && self.layer_windows().is_none()
            && self.layer_shapes.is_empty()
    }

    /// True for uniform full-history configurations supported by
    /// [`FusedBatchKVCache`]: `Standard`, `Quantized`, `AsymmetricQuantized`,
    /// or `TurboQuant` with no per-layer windows or heterogeneous shapes.
    pub fn supports_fused_batch(&self) -> bool {
        matches!(
            self.mode,
            CacheMode::Standard
                | CacheMode::Quantized { .. }
                | CacheMode::AsymmetricQuantized { .. }
                | CacheMode::TurboQuant { .. }
        ) && self.layer_windows().is_none()
            && self.layer_shapes.is_empty()
    }

    /// Set the data type for cached tensors.
    pub fn with_dtype(mut self, dtype: Dtype) -> Self {
        self.dtype = dtype;
        self
    }

    /// Set the cache mode.
    pub fn with_mode(mut self, mode: CacheMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set a distinct value head dimension.
    pub fn with_value_head_dim(mut self, value_head_dim: usize) -> Self {
        self.value_head_dim = value_head_dim;
        self
    }

    /// Enable sliding window mode.
    pub fn with_sliding_window(mut self, window_size: usize) -> Self {
        self.mode = CacheMode::SlidingWindow { window_size };
        self
    }

    /// Enable rotating cache mode.
    ///
    /// The rotating cache is a circular buffer that overwrites oldest entries
    /// when full, while optionally preserving `keep` initial tokens.
    ///
    /// # Arguments
    /// * `max_size` - Maximum number of tokens to store
    /// * `keep` - Number of initial tokens to always preserve (0 for none)
    pub fn with_rotating(mut self, max_size: usize, keep: usize) -> Self {
        self.mode = CacheMode::Rotating { max_size, keep };
        self
    }

    /// Enable quantized cache mode.
    ///
    /// Stores keys/values in lower precision to reduce memory usage.
    /// - 8-bit: ~2x memory reduction
    /// - 4-bit: ~4x memory reduction
    /// - 2-bit: ~8x memory reduction
    ///
    /// # Arguments
    /// * `bits` - Number of bits (2, 3, 4, 5, 6, or 8)
    /// * `group_size` - Group size for quantization (default: 64)
    pub fn with_quantized(mut self, bits: u8, group_size: usize) -> Self {
        self.mode = CacheMode::Quantized { bits, group_size };
        self
    }

    /// Enable asymmetric quantized cache mode.
    ///
    /// K is more sensitive to quantization than V. Using higher precision
    /// for keys and lower for values gives nearly the memory savings of
    /// aggressive quantization with quality closer to conservative quantization.
    ///
    /// # Arguments
    /// * `key_bits` - Number of bits for keys (2, 3, 4, 5, 6, or 8)
    /// * `value_bits` - Number of bits for values (2, 3, 4, 5, 6, or 8)
    /// * `group_size` - Group size for quantization (default: 64)
    pub fn with_asymmetric_quantized(
        mut self,
        key_bits: u8,
        value_bits: u8,
        group_size: usize,
    ) -> Self {
        self.mode = CacheMode::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        };
        self
    }

    /// Enable TurboQuant KV cache mode.
    ///
    /// Keys use TurboQuant's unbiased inner-product quantizer and values use
    /// the MSE-optimized quantizer.
    pub fn with_turboquant(mut self, key_bits: u8, value_bits: u8) -> Self {
        self.mode = CacheMode::TurboQuant {
            config: TurboQuantConfig::uniform(key_bits, value_bits),
        };
        self
    }

    /// Enable TurboQuant with an explicit configuration.
    pub fn with_turboquant_config(mut self, config: TurboQuantConfig) -> Self {
        self.mode = CacheMode::TurboQuant { config };
        self
    }

    /// Enable mixed-bit TurboQuant KV cache mode.
    pub fn with_turboquant_mixed(
        mut self,
        key_regular_bits: u8,
        key_outlier_bits: u8,
        key_outlier_count: usize,
        value_regular_bits: u8,
        value_outlier_bits: u8,
        value_outlier_count: usize,
    ) -> Self {
        self.mode = CacheMode::TurboQuant {
            config: TurboQuantConfig::mixed(
                key_regular_bits,
                key_outlier_bits,
                key_outlier_count,
                value_regular_bits,
                value_outlier_bits,
                value_outlier_count,
            ),
        };
        self
    }

    /// Charge each admitted token for all dense layers. The maximum cost
    /// occurs before any local layer starts evicting old entries or
    /// TurboQuant begins packing tokens beyond its dense sink+recent ring.
    pub fn admission_bytes_per_token(&self) -> usize {
        if self.layer_windows().is_some() || matches!(self.mode, CacheMode::TurboQuant { .. }) {
            (0..self.num_layers)
                .map(|i| {
                    let (heads, k, v) = self.layer_shape(i);
                    heads * (k + v) * self.dtype.size_in_bytes()
                })
                .sum()
        } else {
            self.memory_footprint().div_ceil(self.max_seq_len.max(1))
        }
    }

    /// Peak allocation ceiling in bytes across all layers at `max_seq_len`,
    /// including `WINDOW_SLACK` compaction headroom for sliding/rotating/local
    /// windows and TurboQuant eviction-chunk + cold-store growth slack.
    ///
    /// Unlike [`Self::memory_footprint`] (which reports logical active token
    /// capacity), this estimates the worst-case live buffer footprint on UMA.
    pub fn peak_memory_footprint(&self) -> usize {
        let windows = self.layer_windows();
        (0..self.num_layers)
            .map(|i| {
                let (heads, k, v) = self.layer_shape(i);
                let layer_win = windows.and_then(|w| w[i]);
                let len = layer_win.unwrap_or(self.max_seq_len).min(self.max_seq_len);
                let base = self.head_bytes(k, v, len);
                let scalar = self.dtype.size_in_bytes();
                let dense_row = (k + v) * scalar;
                let slack = match self.mode {
                    CacheMode::Standard => layer_win
                        .map(|w| dense::WINDOW_SLACK.min(w.max(1)) * dense_row)
                        .unwrap_or(0),
                    CacheMode::SlidingWindow { window_size } => {
                        dense::WINDOW_SLACK.min(window_size.max(1)) * dense_row
                    }
                    CacheMode::Rotating { max_size, .. } => {
                        dense::WINDOW_SLACK.min(max_size.max(1)) * dense_row
                    }
                    CacheMode::TurboQuant { config } => {
                        // Account for the eviction chunk held in the dense ring
                        // before compaction and cold-store 256-token growth step.
                        let ring_slack = config
                            .recent_window
                            .map_or(0, |w| w.clamp(16, 1024))
                            .min(self.max_seq_len);
                        let packed_row = turboquant_row_bytes(config.keys, k)
                            + turboquant_row_bytes(config.values, v);
                        let cold_slack = 256usize.min(self.max_seq_len);
                        ring_slack * dense_row + cold_slack * packed_row
                    }
                    _ => 0,
                };
                heads * (base + slack)
            })
            .sum()
    }

    /// Peak allocation ceiling in bytes including recurrent [`MambaCache`]
    /// state across hybrid SSM/GDN layers.
    pub fn peak_memory_footprint_with_mamba(&self, mamba_state_bytes: usize) -> usize {
        self.peak_memory_footprint()
            .saturating_add(mamba_state_bytes)
    }

    /// Peak per-token admission charge in bytes, accounting for `WINDOW_SLACK`,
    /// TurboQuant eviction buffers, `layer_windows`, and optional recurrent
    /// state amortized over `max_seq_len`.
    pub fn peak_admission_bytes_per_token(&self, mamba_state_bytes: usize) -> usize {
        if self.layer_windows().is_some() || matches!(self.mode, CacheMode::TurboQuant { .. }) {
            let dense_per_tok: usize = (0..self.num_layers)
                .map(|i| {
                    let (heads, k, v) = self.layer_shape(i);
                    heads * (k + v) * self.dtype.size_in_bytes()
                })
                .sum();
            dense_per_tok.saturating_add(mamba_state_bytes.div_ceil(self.max_seq_len.max(1)))
        } else {
            self.peak_memory_footprint_with_mamba(mamba_state_bytes)
                .div_ceil(self.max_seq_len.max(1))
        }
    }

    /// Calculate the memory footprint for this configuration in bytes: the
    /// cache full to `max_seq_len` tokens (a windowed mode, to its window),
    /// batch size 1.
    ///
    /// Useful for understanding memory requirements before allocation.
    pub fn memory_footprint(&self) -> usize {
        if self.layer_shapes.is_empty() && self.layer_windows().is_none() {
            return self.head_bytes(self.head_dim, self.value_head_dim, self.max_seq_len)
                * self.num_kv_heads
                * self.num_layers;
        }
        let windows = self.layer_windows();
        (0..self.num_layers)
            .map(|i| {
                let (heads, k, v) = self.layer_shape(i);
                let len = windows
                    .and_then(|w| w[i])
                    .unwrap_or(self.max_seq_len)
                    .min(self.max_seq_len);
                heads * self.head_bytes(k, v, len)
            })
            .sum()
    }

    fn head_bytes(&self, key_dim: usize, value_dim: usize, max_seq_len: usize) -> usize {
        let scalar = self.dtype.size_in_bytes();
        // One affine-quantized row of `dim` channels: the packed words, plus
        // a scale and a bias per group in the model's dtype.
        let affine_row = |dim: usize, bits: u8, group_size: usize| {
            let g = group_size.max(1);
            4 * affine::packed_words(dim, bits) + 2 * scalar * dim.div_ceil(g)
        };
        let dense_row = (key_dim + value_dim) * scalar;
        match self.mode {
            CacheMode::Quantized { bits, group_size } => {
                max_seq_len
                    * (affine_row(key_dim, bits, group_size)
                        + affine_row(value_dim, bits, group_size))
            }
            CacheMode::AsymmetricQuantized {
                key_bits,
                value_bits,
                group_size,
            } => {
                max_seq_len
                    * (affine_row(key_dim, key_bits, group_size)
                        + affine_row(value_dim, value_bits, group_size))
            }
            CacheMode::TurboQuant { config } => {
                // The sinks and the recent window stay dense; the rest of
                // the sequence is packed (the ring also holds up to one
                // eviction chunk more, which this does not count).
                let dense_tokens =
                    (config.sink_tokens + config.recent_window.unwrap_or(0)).min(max_seq_len);
                let packed_row = turboquant_row_bytes(config.keys, key_dim)
                    + turboquant_row_bytes(config.values, value_dim);
                dense_tokens * dense_row + (max_seq_len - dense_tokens) * packed_row
            }
            _ => {
                let tokens = match dense::Window::of(self.mode) {
                    Some(window) => window.size().min(max_seq_len),
                    None => max_seq_len,
                };
                tokens * dense_row
            }
        }
    }

    /// Format the memory footprint as a human-readable string.
    pub fn memory_footprint_human(&self) -> String {
        let bytes = self.memory_footprint();
        if bytes >= 1024 * 1024 * 1024 {
            format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        } else if bytes >= 1024 * 1024 {
            format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
        } else if bytes >= 1024 {
            format!("{:.2} KB", bytes as f64 / 1024.0)
        } else {
            format!("{} bytes", bytes)
        }
    }
}

/// Bytes of one packed TurboQuant row of `dim` channels: the packed words and
/// an f32 scale, for each of the two channel groups of a mixed tensor.
pub(super) fn turboquant_row_bytes(config: TurboQuantTensorConfig, dim: usize) -> usize {
    let row = |dim: usize, bits: u8| 4 * pmetal_runtime::turboquant::words_per_row(dim, bits) + 4;
    match config {
        TurboQuantTensorConfig::Uniform { bits } => row(dim, bits),
        TurboQuantTensorConfig::Mixed {
            regular_bits,
            outlier_bits,
            outlier_count,
        } => {
            let outliers = outlier_count.min(dim);
            row(outliers, outlier_bits) + row(dim - outliers, regular_bits)
        }
    }
}
