//! Pure-`std` KV-cache memory sizing, weight byte estimation, and automatic
//! cache-mode selection math.
//!
//! [`crate::cache_policy`] converts `pmetal_cache`, `pmetal_runtime`, and
//! `pmetal_core` types at the boundary and delegates every calculation here so
//! the offline `models-cache-policy` challenge can compile this module
//! standalone without any external crate.

/// Fraction of the device's recommended working set the weights and the fp16
/// KV cache may fill before auto-selection promotes the cache to 8 bits.
pub const WORKING_SET_FRACTION: f64 = 0.70;

/// Shortest default serve context length.
pub const MIN_DEFAULT_CONTEXT: usize = 4096;

/// Longest context length modelled by [`context_that_fits`].
pub const LONGEST_CONTEXT: usize = 1 << 20;

/// Bytes per parameter for FP8 weights (matches `pmetal_core::constants`).
pub const FP8_BYTES_PER_PARAM: f64 = 1.05;

/// Bytes per parameter for FP16/BF16 weights (matches `pmetal_core::constants`).
pub const FP16_BYTES_PER_PARAM: f64 = 2.0;

/// Default TurboQuant sink tokens kept dense at the start of the sequence.
pub const DEFAULT_SINK_TOKENS: usize = 4;

/// Default TurboQuant recent window kept dense at the tail of the sequence.
/// Must match `pmetal_runtime::turboquant::DEFAULT_RECENT_WINDOW`.
pub const DEFAULT_RECENT_WINDOW: usize = 512;

/// Bit widths MLX's affine quantizer packs.
#[allow(dead_code)]
pub const SUPPORTED_BITS: [u8; 6] = [2, 3, 4, 5, 6, 8];

/// Group sizes MLX's affine quantizer packs.
#[allow(dead_code)]
pub const GROUP_SIZES: [usize; 3] = [32, 64, 128];

/// Per-tensor TurboQuant bit schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboQuantTensorSpec {
    Uniform {
        bits: u8,
    },
    Mixed {
        regular_bits: u8,
        outlier_bits: u8,
        outlier_count: usize,
    },
}

/// Pure-`std` mirror of `pmetal_cache::kv_cache::TurboQuantConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurboQuantSpec {
    pub keys: TurboQuantTensorSpec,
    pub values: TurboQuantTensorSpec,
    pub recent_window: Option<usize>,
    pub sink_tokens: usize,
    pub center_keys: bool,
    pub scale_key_channels: bool,
}

impl TurboQuantSpec {
    /// Construct a uniform TurboQuant config with default sinks and recent window.
    pub const fn uniform(key_bits: u8, value_bits: u8) -> Self {
        Self {
            keys: TurboQuantTensorSpec::Uniform { bits: key_bits },
            values: TurboQuantTensorSpec::Uniform { bits: value_bits },
            recent_window: Some(DEFAULT_RECENT_WINDOW),
            sink_tokens: DEFAULT_SINK_TOKENS,
            center_keys: true,
            scale_key_channels: true,
        }
    }

    /// Construct a mixed-bit TurboQuant config with default sinks and recent window.
    pub const fn mixed(
        key_regular_bits: u8,
        key_outlier_bits: u8,
        key_outlier_count: usize,
        value_regular_bits: u8,
        value_outlier_bits: u8,
        value_outlier_count: usize,
    ) -> Self {
        Self {
            keys: TurboQuantTensorSpec::Mixed {
                regular_bits: key_regular_bits,
                outlier_bits: key_outlier_bits,
                outlier_count: key_outlier_count,
            },
            values: TurboQuantTensorSpec::Mixed {
                regular_bits: value_regular_bits,
                outlier_bits: value_outlier_bits,
                outlier_count: value_outlier_count,
            },
            recent_window: Some(DEFAULT_RECENT_WINDOW),
            sink_tokens: DEFAULT_SINK_TOKENS,
            center_keys: true,
            scale_key_channels: true,
        }
    }

    /// Outlier-aware 2.5-bit preset for `total_dim` channels.
    #[allow(dead_code)]
    pub fn preset_q2_5(total_dim: usize) -> Self {
        let outliers = recommended_outlier_count(total_dim);
        Self::mixed(2, 4, outliers, 2, 4, outliers)
    }

    /// Outlier-aware 3.5-bit preset for `total_dim` channels.
    #[allow(dead_code)]
    pub fn preset_q3_5(total_dim: usize) -> Self {
        let outliers = recommended_outlier_count(total_dim);
        Self::mixed(3, 5, outliers, 3, 5, outliers)
    }
}

/// Pure-`std` mirror of `pmetal_models::cache_policy::TurboQuantPreset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboQuantPresetSpec {
    Q2_5,
    Q3_5,
}

impl TurboQuantPresetSpec {
    /// Build a mixed-bit [`TurboQuantSpec`] matching distinct key/value head dims.
    pub fn config(self, key_head_dim: usize, value_head_dim: usize) -> TurboQuantSpec {
        let (regular_bits, outlier_bits) = match self {
            Self::Q2_5 => (2, 4),
            Self::Q3_5 => (3, 5),
        };
        TurboQuantSpec::mixed(
            regular_bits,
            outlier_bits,
            recommended_outlier_count(key_head_dim),
            regular_bits,
            outlier_bits,
            recommended_outlier_count(value_head_dim),
        )
    }
}

/// Pure-`std` mirror of `pmetal_cache::kv_cache::CacheMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheModeSpec {
    Standard,
    SlidingWindow {
        window_size: usize,
    },
    Rotating {
        max_size: usize,
        keep: usize,
    },
    Quantized {
        bits: u8,
        group_size: usize,
    },
    AsymmetricQuantized {
        key_bits: u8,
        value_bits: u8,
        group_size: usize,
    },
    TurboQuant {
        config: TurboQuantSpec,
    },
}

/// Pure-`std` mirror of `pmetal_models::cache_policy::CacheModeSource`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheModeSourceSpec {
    ForcedFp16,
    Explicit,
    AutoFp16,
    AutoQ8,
}

/// Pure-`std` mirror of `pmetal_models::cache_policy::CacheModeRequest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheModeRequestSpec {
    pub kv_quant: Option<u8>,
    pub kv_k_bits: Option<u8>,
    pub kv_v_bits: Option<u8>,
    pub kv_group_size: usize,
    pub kv_turboquant: bool,
    pub kv_turboquant_preset: Option<TurboQuantPresetSpec>,
    pub no_kv_quant: bool,
    pub fp8: bool,
}

impl Default for CacheModeRequestSpec {
    fn default() -> Self {
        Self {
            kv_quant: None,
            kv_k_bits: None,
            kv_v_bits: None,
            kv_group_size: 64,
            kv_turboquant: false,
            kv_turboquant_preset: None,
            no_kv_quant: false,
            fp8: false,
        }
    }
}

/// Pure-`std` geometry summary of a `KVCacheConfig` for zero-IO sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheBudgetConfig<'a> {
    pub num_layers: usize,
    pub max_seq_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub value_head_dim: usize,
    pub scalar_bytes: usize,
    pub mode: CacheModeSpec,
    /// Optional per-layer sliding window bounds (only consulted in `Standard` mode).
    pub layer_windows: &'a [Option<usize>],
    /// Optional per-layer `(kv_heads, key_dim, value_dim)` overrides.
    pub layer_shapes: &'a [(usize, usize, usize)],
}

/// Pure-`std` mirror of `pmetal_models::cache_policy::CacheModeSelection`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheModeSelectionSpec {
    pub mode: CacheModeSpec,
    pub source: CacheModeSourceSpec,
    pub estimated_weight_bytes: u64,
    pub estimated_fp16_kv_bytes: u64,
    pub estimated_dense_kv_bytes: u64,
    pub working_set_bytes: Option<u64>,
}

/// Pure-`std` mirror of `pmetal_core::fit::KvShape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvShapeSpec {
    pub full_layers: u64,
    pub window_layers: u64,
    pub window: u32,
    pub elements_per_token: u64,
    pub global_elements_per_token: Option<u64>,
}

impl KvShapeSpec {
    /// Cache size in bytes at `context` tokens, `bytes_per_element` per value.
    pub fn bytes(&self, context: u32, bytes_per_element: f64) -> f64 {
        let per_token = self.elements_per_token as f64 * bytes_per_element;
        let global = self
            .global_elements_per_token
            .unwrap_or(self.elements_per_token);
        let full = self.full_layers as f64 * global as f64 * bytes_per_element * f64::from(context);
        let windowed = self.window_layers as f64 * per_token * f64::from(context.min(self.window));
        full + windowed
    }
}

/// Recommended outlier channel count for mixed-bit TurboQuant presets.
#[inline]
pub fn recommended_outlier_count(total_dim: usize) -> usize {
    if total_dim <= 1 {
        0
    } else {
        total_dim.div_ceil(4)
    }
}

/// Whether `bits` is a width MLX's affine quantizer packs.
#[inline]
pub fn bits_supported(bits: u8) -> bool {
    ((0x017cu16 >> bits.min(9)) & 1) != 0
}

/// 32-bit words one packed row of `dim` channels at `bits` bits takes.
#[inline]
pub fn packed_words(dim: usize, bits: u8) -> usize {
    (dim * usize::from(bits)).div_ceil(32)
}

/// Returns whether MLX can quantize K/V cache rows of these head dimensions
/// in groups of `group_size`: a size its affine quantizer packs (32, 64 or
/// 128) that divides both.
#[allow(dead_code)]
#[inline]
pub fn group_size_supported_for_dims(
    key_head_dim: usize,
    value_head_dim: usize,
    group_size: usize,
) -> bool {
    matches!(group_size, 32 | 64 | 128) && ((key_head_dim | value_head_dim) & (group_size - 1)) == 0
}

/// Best supported quantization group size for a K/V head-dimension pair.
#[inline]
pub fn compatible_group_size_for_dims(
    key_head_dim: usize,
    value_head_dim: usize,
    preferred: usize,
) -> Option<usize> {
    let combined = key_head_dim | value_head_dim;
    if matches!(preferred, 32 | 64 | 128) && (combined & (preferred - 1)) == 0 {
        return Some(preferred);
    }
    let tz = (combined | 128).trailing_zeros();
    (tz >= 5).then_some(1usize << tz)
}

#[inline]
fn sanitize_turboquant_tensor_in_place(head_dim: usize, config: &mut TurboQuantTensorSpec) {
    if let TurboQuantTensorSpec::Mixed {
        regular_bits,
        outlier_bits,
        outlier_count,
    } = *config
    {
        if head_dim <= 1 {
            *config = TurboQuantTensorSpec::Uniform {
                bits: outlier_bits.max(regular_bits),
            };
        } else if let TurboQuantTensorSpec::Mixed {
            outlier_count: dst, ..
        } = config
        {
            *dst = outlier_count.clamp(1, head_dim - 1);
        }
    }
}

/// Sanitize a TurboQuant tensor config for a specific head dimension.
#[allow(dead_code)]
pub fn sanitize_turboquant_tensor_config(
    head_dim: usize,
    mut config: TurboQuantTensorSpec,
) -> TurboQuantTensorSpec {
    sanitize_turboquant_tensor_in_place(head_dim, &mut config);
    config
}

/// Sanitize a TurboQuant K/V config for concrete key and value head dimensions.
#[allow(dead_code)]
pub fn sanitize_turboquant_config(
    key_head_dim: usize,
    value_head_dim: usize,
    mut config: TurboQuantSpec,
) -> TurboQuantSpec {
    sanitize_turboquant_tensor_in_place(key_head_dim, &mut config.keys);
    sanitize_turboquant_tensor_in_place(value_head_dim, &mut config.values);
    config
}

/// Sanitize a cache mode for concrete key/value head dimensions.
pub fn sanitize_cache_mode_for_dims(
    key_head_dim: usize,
    value_head_dim: usize,
    mut mode: CacheModeSpec,
) -> CacheModeSpec {
    let (bits_ok, group_size) = match &mut mode {
        CacheModeSpec::Quantized { bits, group_size } => (bits_supported(*bits), group_size),
        CacheModeSpec::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        } => (
            bits_supported(*key_bits) & bits_supported(*value_bits),
            group_size,
        ),
        CacheModeSpec::TurboQuant { config } => {
            sanitize_turboquant_tensor_in_place(key_head_dim, &mut config.keys);
            sanitize_turboquant_tensor_in_place(value_head_dim, &mut config.values);
            return mode;
        }
        _ => return mode,
    };

    if bits_ok
        && let Some(g) = compatible_group_size_for_dims(key_head_dim, value_head_dim, *group_size)
    {
        *group_size = g;
        mode
    } else {
        CacheModeSpec::Standard
    }
}

/// Sanitize a cache mode against a full cache geometry including per-layer shapes.
pub fn sanitize_cache_mode_for_config(
    config: &CacheBudgetConfig<'_>,
    mode: CacheModeSpec,
) -> CacheModeSpec {
    let mut safe = sanitize_cache_mode_for_dims(config.head_dim, config.value_head_dim, mode);
    for &(heads, k, v) in config.layer_shapes {
        if heads > 0 {
            safe = sanitize_cache_mode_for_dims(k, v, safe);
        }
    }
    safe
}

/// Resolve an explicit cache mode override from a request (if any).
pub fn explicit_cache_mode_override(
    config: &CacheBudgetConfig<'_>,
    request: CacheModeRequestSpec,
) -> Option<CacheModeSpec> {
    if request.no_kv_quant || request.kv_quant == Some(0) {
        return Some(CacheModeSpec::Standard);
    }
    explicit_non_standard_override(config, request)
}

fn explicit_non_standard_override(
    config: &CacheBudgetConfig<'_>,
    request: CacheModeRequestSpec,
) -> Option<CacheModeSpec> {
    if !(request.kv_turboquant
        || request.kv_turboquant_preset.is_some()
        || request.kv_quant.is_some()
        || request.kv_k_bits.is_some()
        || request.kv_v_bits.is_some())
    {
        return None;
    }

    let mode = resolve_cache_mode(config.head_dim, config.value_head_dim, request);
    Some(sanitize_cache_mode_for_config(config, mode))
}

/// Resolve a requested cache mode without inspecting the base layer shapes.
pub fn resolve_cache_mode(
    key_head_dim: usize,
    value_head_dim: usize,
    request: CacheModeRequestSpec,
) -> CacheModeSpec {
    if request.no_kv_quant || request.kv_quant == Some(0) {
        return CacheModeSpec::Standard;
    }

    if let Some(preset) = request.kv_turboquant_preset {
        return CacheModeSpec::TurboQuant {
            config: preset.config(key_head_dim, value_head_dim),
        };
    }

    let kv_quant = request.kv_quant.unwrap_or(8);
    let k = request.kv_k_bits.unwrap_or(kv_quant);
    let v = request.kv_v_bits.unwrap_or(kv_quant);
    let both_explicit = request.kv_k_bits.is_some() && request.kv_v_bits.is_some();

    if request.kv_turboquant {
        CacheModeSpec::TurboQuant {
            config: TurboQuantSpec::uniform(k, v),
        }
    } else if k == v && !both_explicit {
        CacheModeSpec::Quantized {
            bits: k,
            group_size: request.kv_group_size,
        }
    } else {
        CacheModeSpec::AsymmetricQuantized {
            key_bits: k,
            value_bits: v,
            group_size: request.kv_group_size,
        }
    }
}

/// Bytes of one packed TurboQuant row of `dim` channels.
#[inline]
pub fn turboquant_row_bytes(config: TurboQuantTensorSpec, dim: usize) -> usize {
    let (outliers, outlier_bits, regular_bits, scales_bytes) = match config {
        TurboQuantTensorSpec::Uniform { bits } => (0, 0, bits, 4),
        TurboQuantTensorSpec::Mixed {
            regular_bits,
            outlier_bits,
            outlier_count,
        } => (outlier_count.min(dim), outlier_bits, regular_bits, 8),
    };
    4 * (packed_words(outliers, outlier_bits) + packed_words(dim - outliers, regular_bits))
        + scales_bytes
}

fn head_bytes(
    mode: &CacheModeSpec,
    scalar: usize,
    key_dim: usize,
    value_dim: usize,
    max_seq_len: usize,
) -> usize {
    let dense_row = (key_dim + value_dim) * scalar;
    let (key_bits, value_bits, group_size) = match *mode {
        CacheModeSpec::Quantized { bits, group_size } => (bits, bits, group_size),
        CacheModeSpec::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        } => (key_bits, value_bits, group_size),
        CacheModeSpec::TurboQuant { config } => {
            let dense_tokens =
                (config.sink_tokens + config.recent_window.unwrap_or(0)).min(max_seq_len);
            let packed_row = turboquant_row_bytes(config.keys, key_dim)
                + turboquant_row_bytes(config.values, value_dim);
            return dense_tokens * dense_row + (max_seq_len - dense_tokens) * packed_row;
        }
        CacheModeSpec::SlidingWindow { window_size: size }
        | CacheModeSpec::Rotating { max_size: size, .. } => {
            return size.max(1).min(max_seq_len) * dense_row;
        }
        CacheModeSpec::Standard => return max_seq_len * dense_row,
    };

    let g = group_size.max(1);
    let words = packed_words(key_dim, key_bits) + packed_words(value_dim, value_bits);
    let groups = key_dim.div_ceil(g) + value_dim.div_ceil(g);
    max_seq_len * (4 * words + 2 * scalar * groups)
}

/// Exact KV cache memory footprint in bytes (batch size 1), matching
/// `KVCacheConfig::memory_footprint`.
#[allow(dead_code)]
pub fn kv_memory_footprint(config: &CacheBudgetConfig<'_>) -> usize {
    footprint_for(config, &config.mode, config.scalar_bytes)
}

fn footprint_for(
    config: &CacheBudgetConfig<'_>,
    mode: &CacheModeSpec,
    scalar_bytes: usize,
) -> usize {
    let windows =
        if *mode == CacheModeSpec::Standard && config.layer_windows.len() == config.num_layers {
            config.layer_windows
        } else {
            &[]
        };
    if config.layer_shapes.is_empty() && windows.is_empty() {
        return head_bytes(
            mode,
            scalar_bytes,
            config.head_dim,
            config.value_head_dim,
            config.max_seq_len,
        ) * config.num_kv_heads
            * config.num_layers;
    }
    let mut total = 0usize;
    for i in 0..config.num_layers {
        let (heads, k, v) = config.layer_shapes.get(i).copied().unwrap_or((
            config.num_kv_heads,
            config.head_dim,
            config.value_head_dim,
        ));
        let len = windows
            .get(i)
            .copied()
            .flatten()
            .unwrap_or(config.max_seq_len)
            .min(config.max_seq_len);
        total += heads * head_bytes(mode, scalar_bytes, k, v, len);
    }
    total
}

/// Estimate FP16 KV cache bytes (dense standard mode, 2 bytes/element).
pub fn estimate_fp16_kv_cache_bytes(config: &CacheBudgetConfig<'_>) -> u64 {
    footprint_for(config, &CacheModeSpec::Standard, 2) as u64
}

/// Estimate weight bytes from total parameter count and FP8/FP16 rate.
pub fn estimate_weight_bytes_from_param_count(param_count: usize, fp8: bool) -> u64 {
    let bpp = if fp8 {
        FP8_BYTES_PER_PARAM
    } else {
        FP16_BYTES_PER_PARAM
    };
    (param_count as f64 * bpp) as u64
}

/// Estimate runtime weight bytes from measured on-disk weight file size.
pub fn estimate_local_model_weight_bytes(
    on_disk_bytes: u64,
    fp8: bool,
    static_fp8_checkpoint: bool,
) -> u64 {
    let factor = if static_fp8_checkpoint {
        1.05
    } else if fp8 {
        1.05 / 2.0
    } else {
        return on_disk_bytes;
    };
    ((on_disk_bytes as f64) * factor).ceil() as u64
}

/// Longest context whose fp16 KV caches, one per sequence, fit in `free` bytes.
pub fn context_that_fits(kv: &KvShapeSpec, free: u64, sequences: usize) -> usize {
    let sequences = sequences.max(1) as f64;
    let free = free as f64;
    let (mut low, mut high) = (0usize, LONGEST_CONTEXT);
    while low < high {
        let middle = (low + high + 1) >> 1;
        if kv.bytes(middle as u32, 2.0) * sequences <= free {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

/// Clamp and round down a server default context length to a multiple of 1024
/// (never under [`MIN_DEFAULT_CONTEXT`]).
pub fn default_context_tokens(context_window: Option<usize>, memory_cap: Option<usize>) -> usize {
    let tokens = match (context_window, memory_cap) {
        (Some(c), Some(m)) => c.min(m),
        (Some(c), None) => c,
        (None, Some(m)) => m,
        (None, None) => MIN_DEFAULT_CONTEXT,
    };
    (tokens / 1024 * 1024).max(MIN_DEFAULT_CONTEXT)
}

/// Choose the KV cache mode and source given model budget and working set.
pub fn select_cache_mode_with_working_set(
    config: &CacheBudgetConfig<'_>,
    estimated_weight_bytes: u64,
    request: CacheModeRequestSpec,
    working_set_bytes: Option<u64>,
) -> CacheModeSelectionSpec {
    let dense_bytes = footprint_for(config, &CacheModeSpec::Standard, config.scalar_bytes);
    let estimated_fp16_kv_bytes = if config.scalar_bytes == 2 {
        dense_bytes as u64
    } else {
        footprint_for(config, &CacheModeSpec::Standard, 2) as u64
    };

    if request.no_kv_quant || request.kv_quant == Some(0) {
        return CacheModeSelectionSpec {
            mode: CacheModeSpec::Standard,
            source: CacheModeSourceSpec::ForcedFp16,
            estimated_weight_bytes,
            estimated_fp16_kv_bytes,
            estimated_dense_kv_bytes: dense_bytes as u64,
            working_set_bytes,
        };
    }

    if let Some(mode) = explicit_non_standard_override(config, request) {
        return CacheModeSelectionSpec {
            mode,
            source: CacheModeSourceSpec::Explicit,
            estimated_weight_bytes,
            estimated_fp16_kv_bytes,
            estimated_dense_kv_bytes: dense_bytes as u64,
            working_set_bytes,
        };
    }

    let q8 = CacheModeSpec::Quantized {
        bits: 8,
        group_size: request.kv_group_size,
    };
    let prefer_q8 = working_set_bytes.is_some_and(|working_set| {
        let estimated_total = estimated_weight_bytes.saturating_add(dense_bytes as u64);
        working_set > 0
            && estimated_total > ((working_set as f64) * WORKING_SET_FRACTION) as u64
            && footprint_for(config, &q8, config.scalar_bytes) < dense_bytes
    });

    CacheModeSelectionSpec {
        mode: if prefer_q8 {
            q8
        } else {
            CacheModeSpec::Standard
        },
        source: if prefer_q8 {
            CacheModeSourceSpec::AutoQ8
        } else {
            CacheModeSourceSpec::AutoFp16
        },
        estimated_weight_bytes,
        estimated_fp16_kv_bytes,
        estimated_dense_kv_bytes: dense_bytes as u64,
        working_set_bytes,
    }
}
