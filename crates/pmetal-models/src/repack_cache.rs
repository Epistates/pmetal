//! Opt-in zero-lock-in fast-boot binary repack cache (`.pmx`).
//!
//! Transparently derives a page-aligned (**16 KiB / 64 KiB aligned**),
//! zero-copy `mmap`-ready cache file at `~/.cache/pmetal/repacked/<sha>.<chip>.pmx`
//! from open SafeTensors or GGUF checkpoints without locking the user into a
//! proprietary format.
//!
//! # Design & Competitive Guarantees
//!
//! - **Zero-copy `mmap` (`MAP_SHARED`)**: the weights blob begins on a 16 KiB
//!   or 64 KiB boundary and every `ComputeRegion::Gpu` tensor lands on a
//!   page-aligned absolute file offset so Metal can bind it directly via
//!   `newBufferWithBytesNoCopy` with zero copies.
//! - **Layer-ordered layout & readahead**: tensors are ordered
//!   `embed_tokens → layer_0 .. layer_{L-1} → final_norm → lm_head` (cold MoE
//!   experts clustered at the tail of each layer block). [`MappedPmx`] issues
//!   safe `madvise(MADV_WILLNEED)` per-layer readahead and prefill→decode
//!   warmup (preventing UBC eviction stalls on token 1) plus optional RAII
//!   `mlock` pinning for hot tensors via [`pmetal_metal::memory_lock::PinnedPageRange`].
//! - **Convert-time fusion & AWQ scale folding**: records and applies QKV row
//!   fusion, Gate+Up row fusion, and AWQ per-input-channel scale folding at
//!   repack time so forward passes pay zero transform overhead.
//! - **Canonical per-bit-width quantization spec**: enforces `q2/q3 = 32`,
//!   `q4–q6 = 64`, `q8 = 128` group-size defaults and `e4m3` scale restriction
//!   to `q8` and `nvfp4`.
//! - **`SSM_A_MATRIX` f32 + CPU safety guard**: load-time and repack-time
//!   enforcement that rejects quantizing, half-precision truncating, or placing
//!   Mamba/GDN/SSM `A_log` / state-transition decay matrices outside
//!   `PmxDtype::F32` + `ComputeRegion::Cpu`.
//! - **`--mlx-passthrough` bit-exact quant transplant**: copies pre-quantized
//!   MLX packed weights, scales, and biases verbatim byte-for-byte (refusing
//!   row-permuted or virtual stacked/split tensors that require the f32 path)
//!   so apples-to-apples KLD benchmarks isolate pure kernel speed.
//! - **Integrity & atomic publish**: 128-byte little-endian header with magic,
//!   version, canonical sorted-key JSON manifest SHA-256, payload SHA-256, and
//!   crash-safe temp-file + `fsync` + atomic `rename`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use pmetal_metal::memory_lock::{LockedStatus, PinnedPageRange};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::expert_policy_expected::madvise_willneed_slice;

/// 8-byte file magic identifying a PMetal fast-boot repack cache file (`.pmx`).
pub const PMX_MAGIC: [u8; 8] = *b"PMX\0FAST";
/// Binary container format version.
pub const PMX_VERSION: u32 = 1;
/// Fixed header byte length at offset 0.
pub const PMX_FIXED_HEADER_LEN: usize = 128;
/// Apple Silicon VM page alignment (16 KiB).
pub const PMX_ALIGN_16K: usize = 16_384;
/// Cross-platform universal page alignment (64 KiB).
pub const PMX_ALIGN_64K: usize = 65_536;
/// Maximum allowed JSON manifest length (128 MiB).
const MAX_MANIFEST_BYTES: u64 = 128 << 20;
/// Sample window for fast checkpoint content hashing (4 KiB).
const SAMPLE_WINDOW_BYTES: usize = 4096;

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Header-level structural flags (`u32` bitfield).
pub struct PmxHeaderFlags;

impl PmxHeaderFlags {
    /// Bundle contains at least one quantized tensor.
    pub const QUANTIZED: u32 = 1 << 0;
    /// Bundle contains MoE routed expert tensors.
    pub const HAS_MOE: u32 = 1 << 1;
    /// Bundle contains SSM/Mamba/GDN recurrent tensors.
    pub const HAS_SSM: u32 = 1 << 2;
    /// Bundle mixes attention and recurrent layers.
    pub const HAS_HYBRID: u32 = 1 << 3;
    /// Quantized weights were transplanted bit-exact from an MLX checkpoint.
    pub const MLX_PASSTHROUGH: u32 = 1 << 4;
    /// Attention Q/K/V projections were fused at repack time.
    pub const QKV_FUSED: u32 = 1 << 5;
    /// MLP Gate+Up projections were fused at repack time.
    pub const GATE_UP_FUSED: u32 = 1 << 6;
    /// AWQ per-input-channel scales were folded into weight matrices.
    pub const AWQ_FOLDED: u32 = 1 << 7;
    /// Weights blob starts on a 64 KiB boundary.
    pub const PAGE_ALIGNED_64K: u32 = 1 << 8;
    /// Weights blob starts on a 16 KiB boundary.
    pub const PAGE_ALIGNED_16K: u32 = 1 << 9;
    /// Output head shares weights with token embeddings.
    pub const TIED_EMBEDDINGS: u32 = 1 << 10;
    /// Raw GGUF blocks were wrapped without dequantization.
    pub const PASSTHROUGH_GGUF: u32 = 1 << 11;
}

/// Per-tensor additive flags (`u32` bitfield).
pub struct PmxTensorFlags;

impl PmxTensorFlags {
    /// Bytes are stored transposed relative to logical `shape`.
    pub const TRANSPOSED: u32 = 1 << 0;
    /// Part of an MoE expert stack.
    pub const EXPERT_WEIGHT: u32 = 1 << 1;
    /// Aliases another tensor entry.
    pub const SHARED: u32 = 1 << 2;
    /// SSM state-transition decay matrix (`A` / `A_log`): MUST be `F32` + `Cpu`.
    pub const SSM_A_MATRIX: u32 = 1 << 3;
    /// Low-rank adapter delta tensor.
    pub const LORA_DELTA: u32 = 1 << 4;
    /// Weight-tied tensor (e.g. `lm_head` ↔ `embed_tokens`).
    pub const TIED: u32 = 1 << 5;
    /// Packed codes + scales/biases transplanted verbatim from MLX checkpoint.
    pub const MLX_PASSTHROUGH: u32 = 1 << 6;
    /// Fused `[Q; K; V]` projection produced at repack time.
    pub const QKV_FUSED: u32 = 1 << 7;
    /// Fused `[Gate; Up]` SwiGLU/GeGLU projection produced at repack time.
    pub const GATE_UP_FUSED: u32 = 1 << 8;
    /// AWQ per-in-channel scales folded into weight bytes.
    pub const AWQ_FOLDED: u32 = 1 << 9;
}

/// Errors produced by `.pmx` repack building, validation, and mmap loading.
#[derive(Debug, thiserror::Error)]
pub enum RepackCacheError {
    /// Underlying filesystem or mmap I/O failure.
    #[error("repack cache I/O error: {0}")]
    Io(#[from] io::Error),
    /// Header magic, version, size, or SHA-256 digest mismatch.
    #[error("invalid .pmx header or integrity failure: {0}")]
    Integrity(String),
    /// Manifest JSON serialization/deserialization error.
    #[error("repack cache manifest JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// SafeTensors or GGUF source parsing failure.
    #[error("source checkpoint error: {0}")]
    Source(String),
    /// Load-time or build-time violation of the `SSM_A_MATRIX` f32 + CPU guard.
    #[error(
        "InvalidSsmAMatrix: tensor '{name}' is an SSM A-matrix and MUST stay f32 in compute_region=cpu (got dtype={dtype:?}, region={region:?})"
    )]
    InvalidSsmAMatrix {
        /// Offending tensor name.
        name: String,
        /// Attempted dtype.
        dtype: PmxDtype,
        /// Attempted compute region.
        region: ComputeRegion,
    },
    /// Invalid canonical quantization specification (group size or scale dtype).
    #[error("invalid canonical quant spec for tensor '{name}': {reason}")]
    InvalidQuantSpec {
        /// Offending tensor name.
        name: String,
        /// Explanation of the spec violation.
        reason: String,
    },
    /// Tensor is ineligible for bit-exact `--mlx-passthrough` transplant.
    #[error("tensor '{name}' is ineligible for --mlx-passthrough: {reason}")]
    MlxPassthroughIneligible {
        /// Offending tensor name.
        name: String,
        /// Why the tensor must take the f32 repack path instead.
        reason: String,
    },
    /// Zero-copy page alignment invariant violated for a GPU tensor.
    #[error(
        "GPU tensor '{name}' at absolute offset {abs_offset} is not aligned to {alignment} bytes"
    )]
    MisalignedGpuTensor {
        /// Offending tensor name.
        name: String,
        /// Absolute byte offset in the `.pmx` file.
        abs_offset: u64,
        /// Required GPU page alignment in bytes.
        alignment: usize,
    },
}

/// Target hardware execution region driving alignment and zero-copy eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeRegion {
    /// Accelerator DMA/tile path (ANE 64 B / matrix tile 128 B).
    Accelerator,
    /// GPU shader path — MUST be page-aligned (16 KiB Apple / 64 KiB universal).
    Gpu,
    /// CPU cache-line path (64 B), mandatory for `SSM_A_MATRIX` tensors.
    Cpu,
}

/// Residency prior carried in `.pmx` headers for memory budgeting & `mlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorResidency {
    /// Always resident (embeddings, norms, routers, `lm_head`); eligible for `mlock`.
    Hot,
    /// Resident while owning layer runs (attention & dense MLP projections).
    Warm,
    /// On-demand (MoE inactive experts); clustered at end of each layer block.
    Cold,
}

/// Supported on-disk tensor dtypes in `.pmx` bundles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PmxDtype {
    F32,
    F16,
    Bf16,
    Q2,
    Q3,
    Q4,
    Q5,
    Q6,
    Q8,
    MxFp4,
    NvFp4,
    MxFp8,
    Fp8E4M3,
    PassthroughGguf,
}

impl PmxDtype {
    /// Whether this dtype is quantized (as opposed to unquantized floating point).
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    /// Canonical bit width for affine quantized dtypes (`q2..=q8`), if applicable.
    pub const fn affine_bits(self) -> Option<u8> {
        match self {
            Self::Q2 => Some(2),
            Self::Q3 => Some(3),
            Self::Q4 => Some(4),
            Self::Q5 => Some(5),
            Self::Q6 => Some(6),
            Self::Q8 => Some(8),
            _ => None,
        }
    }

    /// Construct an affine [`PmxDtype`] from a bit width (`2, 3, 4, 5, 6, 8`).
    pub const fn from_affine_bits(bits: u8) -> Option<Self> {
        match bits {
            2 => Some(Self::Q2),
            3 => Some(Self::Q3),
            4 => Some(Self::Q4),
            5 => Some(Self::Q5),
            6 => Some(Self::Q6),
            8 => Some(Self::Q8),
            _ => None,
        }
    }
}

/// Scale storage dtype under the canonical quantization spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleDtype {
    /// Default full-range 2-byte scale matching M-series compute dtype.
    Bf16,
    /// Legacy 2-byte F16 scale (used by MLX F16 checkpoints).
    F16,
    /// 1-byte OCP power-of-2 exponent scale (`2^(e - 127)`).
    E8M0,
    /// 1-byte OCP FP8 E4M3 scale — permitted ONLY on `Q8` and `NvFp4`!
    E4M3,
    /// 4-byte F32 scale (e.g. `Fp8E4M3` block scales).
    F32,
}

/// Canonical per-bit-width quantization policy (`q2/q3=32`, `q4–q6=64`, `q8=128`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalQuantSpec {
    /// Group size for 2-bit quantization (canonical default: `32`).
    pub q2_group_size: usize,
    /// Group size for 3-bit quantization (canonical default: `32`).
    pub q3_group_size: usize,
    /// Group size for 4-bit quantization (canonical default: `64`).
    pub q4_group_size: usize,
    /// Group size for 5-bit quantization (canonical default: `64`).
    pub q5_group_size: usize,
    /// Group size for 6-bit quantization (canonical default: `64`).
    pub q6_group_size: usize,
    /// Group size for 8-bit quantization (canonical default: `128`).
    pub q8_group_size: usize,
    /// Default scale storage dtype (`Bf16`).
    pub default_scale_dtype: ScaleDtype,
}

impl Default for CanonicalQuantSpec {
    fn default() -> Self {
        Self {
            q2_group_size: 32,
            q3_group_size: 32,
            q4_group_size: 64,
            q5_group_size: 64,
            q6_group_size: 64,
            q8_group_size: 128,
            default_scale_dtype: ScaleDtype::Bf16,
        }
    }
}

impl CanonicalQuantSpec {
    /// Permitted affine group sizes under the canonical quantization spec.
    pub const ALLOWED_AFFINE_GROUP_SIZES: [usize; 3] = [32, 64, 128];

    /// Return the canonical default group size for `dtype`.
    pub const fn default_group_size(&self, dtype: PmxDtype) -> Option<usize> {
        match dtype {
            PmxDtype::Q2 => Some(self.q2_group_size),
            PmxDtype::Q3 => Some(self.q3_group_size),
            PmxDtype::Q4 => Some(self.q4_group_size),
            PmxDtype::Q5 => Some(self.q5_group_size),
            PmxDtype::Q6 => Some(self.q6_group_size),
            PmxDtype::Q8 => Some(self.q8_group_size),
            PmxDtype::MxFp4 | PmxDtype::MxFp8 => Some(32),
            PmxDtype::NvFp4 => Some(16),
            PmxDtype::F32
            | PmxDtype::F16
            | PmxDtype::Bf16
            | PmxDtype::Fp8E4M3
            | PmxDtype::PassthroughGguf => None,
        }
    }

    /// Validate `(dtype, group_size, scale_dtype)` against the canonical quant contract.
    pub fn validate_tensor(
        &self,
        name: &str,
        dtype: PmxDtype,
        group_size: Option<usize>,
        scale_dtype: Option<ScaleDtype>,
    ) -> Result<(), RepackCacheError> {
        match dtype {
            PmxDtype::F32 | PmxDtype::F16 | PmxDtype::Bf16 | PmxDtype::PassthroughGguf => Ok(()),
            PmxDtype::Q2 | PmxDtype::Q3 | PmxDtype::Q4 | PmxDtype::Q5 | PmxDtype::Q6 => {
                let gs = group_size.ok_or_else(|| RepackCacheError::InvalidQuantSpec {
                    name: name.to_owned(),
                    reason: format!("{dtype:?} requires group_size in {{32, 64, 128}}"),
                })?;
                if !Self::ALLOWED_AFFINE_GROUP_SIZES.contains(&gs) {
                    return Err(RepackCacheError::InvalidQuantSpec {
                        name: name.to_owned(),
                        reason: format!("unsupported group_size {gs} (allowed: 32, 64, 128)"),
                    });
                }
                if matches!(scale_dtype, Some(ScaleDtype::E4M3)) {
                    return Err(RepackCacheError::InvalidQuantSpec {
                        name: name.to_owned(),
                        reason: format!(
                            "scale_dtype=e4m3 is only permitted on q8/nvfp4, not {dtype:?}"
                        ),
                    });
                }
                Ok(())
            }
            PmxDtype::Q8 => {
                let gs = group_size.ok_or_else(|| RepackCacheError::InvalidQuantSpec {
                    name: name.to_owned(),
                    reason: "Q8 requires group_size in {32, 64, 128}".to_owned(),
                })?;
                if !Self::ALLOWED_AFFINE_GROUP_SIZES.contains(&gs) {
                    return Err(RepackCacheError::InvalidQuantSpec {
                        name: name.to_owned(),
                        reason: format!(
                            "unsupported group_size {gs} for Q8 (allowed: 32, 64, 128)"
                        ),
                    });
                }
                Ok(())
            }
            PmxDtype::MxFp4 | PmxDtype::MxFp8 => {
                if group_size != Some(32) {
                    return Err(RepackCacheError::InvalidQuantSpec {
                        name: name.to_owned(),
                        reason: format!("{dtype:?} requires group_size=32, got {group_size:?}"),
                    });
                }
                Ok(())
            }
            PmxDtype::NvFp4 => {
                if group_size != Some(16) {
                    return Err(RepackCacheError::InvalidQuantSpec {
                        name: name.to_owned(),
                        reason: format!("NvFp4 requires group_size=16, got {group_size:?}"),
                    });
                }
                Ok(())
            }
            PmxDtype::Fp8E4M3 => Ok(()),
        }
    }
}

/// Log2 byte alignments per [`ComputeRegion`] stored in the manifest header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionAlignment {
    /// Log2 alignment for `ComputeRegion::Accelerator` (6 = 64 B, 7 = 128 B).
    pub accelerator_log2: u8,
    /// Log2 alignment for `ComputeRegion::Gpu` (14 = 16 KiB Apple, 16 = 64 KiB universal).
    pub gpu_log2: u8,
    /// Log2 alignment for `ComputeRegion::Cpu` (6 = 64 B cache line).
    pub cpu_log2: u8,
}

impl RegionAlignment {
    /// Apple Silicon-optimized alignment (`16 KiB` GPU pages, `128 B` accelerator, `64 B` CPU).
    pub const fn apple_16k() -> Self {
        Self {
            accelerator_log2: 7,
            gpu_log2: 14,
            cpu_log2: 6,
        }
    }

    /// Universal cross-platform alignment (`64 KiB` GPU pages, `128 B` accelerator, `64 B` CPU).
    pub const fn universal_64k() -> Self {
        Self {
            accelerator_log2: 7,
            gpu_log2: 16,
            cpu_log2: 6,
        }
    }

    /// Concrete byte alignment for `region`.
    pub const fn bytes_for(self, region: ComputeRegion) -> usize {
        let log2 = match region {
            ComputeRegion::Accelerator => self.accelerator_log2,
            ComputeRegion::Gpu => self.gpu_log2,
            ComputeRegion::Cpu => self.cpu_log2,
        };
        1usize << log2
    }

    /// GPU page alignment in bytes (`16_384` or `65_536`).
    pub const fn gpu_bytes(self) -> usize {
        1usize << self.gpu_log2
    }
}

impl Default for RegionAlignment {
    fn default() -> Self {
        Self::universal_64k()
    }
}

/// Detect whether `name` refers to an SSM / Mamba / GDN state-transition
/// `A` / `A_log` decay matrix that MUST stay `F32` on CPU.
pub fn is_ssm_a_matrix_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let leaf = lower.rsplit('.').next().unwrap_or(&lower);
    if matches!(leaf, "a_log" | "ssm_a" | "a_log_weight") {
        return true;
    }
    // Check penultimate segment + leaf for patterns like `mixer.A`, `mamba.A_log`,
    // `linear_attn.A_log`, `ssm.A`, `blk.0.ssm_a`.
    if leaf == "a" || leaf == "a_weight" {
        return lower.contains("ssm")
            || lower.contains("mamba")
            || lower.contains("mixer")
            || lower.contains("linear_attn")
            || lower.contains("gdn")
            || lower.contains("deltanet");
    }
    lower.ends_with(".ssm_a")
        || lower.ends_with(".ssm_a.weight")
        || lower.ends_with(".a_log")
        || lower.ends_with(".a_log.weight")
}

/// Enforce the `SSM_A_MATRIX` f32 + CPU safety invariant.
///
/// Any tensor tagged with [`PmxTensorFlags::SSM_A_MATRIX`] or matching
/// [`is_ssm_a_matrix_name`] MUST have `dtype == PmxDtype::F32` and
/// `region == ComputeRegion::Cpu`.
pub fn validate_ssm_a_matrix_guard(
    name: &str,
    dtype: PmxDtype,
    region: ComputeRegion,
    flags: u32,
) -> Result<(), RepackCacheError> {
    let is_ssm_a = (flags & PmxTensorFlags::SSM_A_MATRIX) != 0 || is_ssm_a_matrix_name(name);
    if is_ssm_a && (dtype != PmxDtype::F32 || region != ComputeRegion::Cpu) {
        return Err(RepackCacheError::InvalidSsmAMatrix {
            name: name.to_owned(),
            dtype,
            region,
        });
    }
    Ok(())
}

/// Eligibility check for `--mlx-passthrough` bit-exact quantized weight transplant.
///
/// Pre-quantized MLX tensors whose rows undergo rotary Q/K permutation or
/// virtual stacking/splitting MUST take the f32 path rather than verbatim code
/// transplant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlxPassthroughEligibility {
    /// Whether the target layout permutes output rows (e.g. interleaved RoPE Q/K).
    pub row_permuted: bool,
    /// Whether this tensor is a virtual stacked/split fusion rather than a 1:1 source tensor.
    pub virtual_stacked_or_split: bool,
}

impl MlxPassthroughEligibility {
    /// Validate that a tensor may be transplanted verbatim under `--mlx-passthrough`.
    pub fn check(self, name: &str) -> Result<(), RepackCacheError> {
        if self.row_permuted {
            return Err(RepackCacheError::MlxPassthroughIneligible {
                name: name.to_owned(),
                reason: "row-permuted tensors (e.g. rotary Q/K) must use the f32 repack path"
                    .to_owned(),
            });
        }
        if self.virtual_stacked_or_split {
            return Err(RepackCacheError::MlxPassthroughIneligible {
                name: name.to_owned(),
                reason: "stacked/split virtual tensors must use the f32 repack path".to_owned(),
            });
        }
        Ok(())
    }
}

/// Convert-time fusion & AWQ scale folding metadata recorded in `.pmx` manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FusionDescriptor {
    /// Attention Q/K/V projections concatenated along output rows.
    Qkv {
        /// Owning transformer layer index.
        layer_idx: usize,
        /// Canonical fused tensor name inside `.pmx`.
        fused_name: String,
        /// Output rows belonging to Q.
        q_dim: usize,
        /// Output rows belonging to K.
        k_dim: usize,
        /// Output rows belonging to V.
        v_dim: usize,
        /// Original source checkpoint tensor names `[q, k, v]`.
        source_names: [String; 3],
    },
    /// SwiGLU/GeGLU Gate+Up projections concatenated along output rows.
    GateUp {
        /// Owning transformer layer index.
        layer_idx: usize,
        /// Canonical fused tensor name inside `.pmx`.
        fused_name: String,
        /// Output rows belonging to gate projection.
        gate_dim: usize,
        /// Output rows belonging to up projection.
        up_dim: usize,
        /// Original source checkpoint tensor names `[gate, up]`.
        source_names: [String; 2],
    },
    /// AWQ per-input-channel activation scales folded into weight columns.
    AwqScaleFold {
        /// Target tensor name whose columns absorbed `awq_scales`.
        tensor_name: String,
        /// Input channel count (`len(awq_scales)`).
        in_channels: usize,
        /// Whether raw audit scales are preserved in `awq_scale_offset`.
        audit_scales_stored: bool,
    },
}

/// Fold AWQ per-input-channel scales into a row-major `[out_dim, in_dim]` f32
/// weight matrix in place: `W[r, c] *= awq_scales[c]`.
pub fn fold_awq_scales_f32(
    weights: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    awq_scales: &[f32],
) -> Result<(), RepackCacheError> {
    let expected = out_dim.checked_mul(in_dim).ok_or_else(|| {
        RepackCacheError::Source("overflow computing AWQ weight element count".to_owned())
    })?;
    if weights.len() != expected || awq_scales.len() != in_dim {
        return Err(RepackCacheError::Source(format!(
            "AWQ scale fold shape mismatch: weights={} (expected {expected}), scales={} (expected {in_dim})",
            weights.len(),
            awq_scales.len()
        )));
    }
    for row in weights.chunks_exact_mut(in_dim) {
        for (w, &s) in row.iter_mut().zip(awq_scales.iter()) {
            *w *= s;
        }
    }
    Ok(())
}

/// Fuse row-major `[q_dim, in_dim]`, `[k_dim, in_dim]`, `[v_dim, in_dim]` weight
/// (and optional parallel scale/bias) byte blocks into a single contiguous QKV
/// projection buffer.
pub fn fuse_qkv_row_bytes(
    q: &[u8],
    k: &[u8],
    v: &[u8],
    row_bytes: usize,
) -> Result<Vec<u8>, RepackCacheError> {
    if row_bytes == 0
        || !q.len().is_multiple_of(row_bytes)
        || !k.len().is_multiple_of(row_bytes)
        || !v.len().is_multiple_of(row_bytes)
    {
        return Err(RepackCacheError::Source(format!(
            "QKV row fusion requires byte lengths divisible by row_bytes={row_bytes} (got {}, {}, {})",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    let mut fused = Vec::with_capacity(q.len() + k.len() + v.len());
    fused.extend_from_slice(q);
    fused.extend_from_slice(k);
    fused.extend_from_slice(v);
    Ok(fused)
}

/// Fuse row-major `[gate_dim, in_dim]` and `[up_dim, in_dim]` weight (and
/// optional scale/bias) byte blocks into a single contiguous Gate+Up buffer.
pub fn fuse_gate_up_row_bytes(
    gate: &[u8],
    up: &[u8],
    row_bytes: usize,
) -> Result<Vec<u8>, RepackCacheError> {
    if row_bytes == 0
        || !gate.len().is_multiple_of(row_bytes)
        || !up.len().is_multiple_of(row_bytes)
    {
        return Err(RepackCacheError::Source(format!(
            "Gate+Up row fusion requires byte lengths divisible by row_bytes={row_bytes} (got {}, {})",
            gate.len(),
            up.len()
        )));
    }
    let mut fused = Vec::with_capacity(gate.len() + up.len());
    fused.extend_from_slice(gate);
    fused.extend_from_slice(up);
    Ok(fused)
}

/// Source checkpoint provenance stored in `.pmx` manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceProvenance {
    /// Open source checkpoint format (`"safetensors"` or `"gguf"`).
    pub format: String,
    /// Content SHA-256 hex digest of the source checkpoint.
    pub sha256: String,
    /// Sorted `(filename, byte_len)` entries of source files.
    pub source_files: Vec<(String, u64)>,
}

/// Content-addressed key determining `~/.cache/pmetal/repacked/<sha>.<chip>.pmx`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepackCacheKey {
    /// SHA-256 hex digest of the source SafeTensors/GGUF checkpoint.
    pub source_sha256: String,
    /// Target Apple Silicon or host chip identifier (e.g. `"apple_m4_max"`).
    pub chip_arch: String,
    /// Quantization profile/spec tag (e.g. `"q4_g64_bf16"`, `"mlx_passthrough"`, `"gguf_pass"`).
    pub quant_spec: String,
    /// Whether `--mlx-passthrough` bit-exact transplant was active.
    pub mlx_passthrough: bool,
    /// Whether QKV fusion was applied.
    pub fuse_qkv: bool,
    /// Whether Gate+Up fusion was applied.
    pub fuse_gate_up: bool,
    /// Whether AWQ scales were folded.
    pub awq_folded: bool,
}

impl RepackCacheKey {
    /// Compute the deterministic content-addressed hex key digest (first 32 hex chars).
    pub fn key_hash_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update(PMX_MAGIC);
        h.update(PMX_VERSION.to_le_bytes());
        h.update(self.source_sha256.as_bytes());
        h.update([0]);
        h.update(self.chip_arch.as_bytes());
        h.update([0]);
        h.update(self.quant_spec.as_bytes());
        h.update([
            u8::from(self.mlx_passthrough),
            u8::from(self.fuse_qkv),
            u8::from(self.fuse_gate_up),
            u8::from(self.awq_folded),
        ]);
        let sum = h.finalize();
        hex_encode(&sum[..16])
    }

    /// Filename `<sha>.<chip>.pmx` for this cache key.
    pub fn filename(&self) -> String {
        let safe_chip: String = self
            .chip_arch
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let chip = if safe_chip.is_empty() {
            "generic"
        } else {
            &safe_chip
        };
        format!("{}.{chip}.pmx", self.key_hash_hex())
    }

    /// Resolve full cache path `<cache_dir>/<sha>.<chip>.pmx`.
    pub fn cache_path_in(&self, cache_dir: &Path) -> PathBuf {
        cache_dir.join(self.filename())
    }
}

/// Resolve the default opt-in repack cache directory:
/// `$PMETAL_REPACK_CACHE_DIR`, else `$XDG_CACHE_HOME/pmetal/repacked`,
/// else `~/.cache/pmetal/repacked`.
pub fn default_repack_cache_dir() -> PathBuf {
    let nonempty = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(d) = nonempty("PMETAL_REPACK_CACHE_DIR") {
        return d;
    }
    if let Some(d) = nonempty("XDG_CACHE_HOME") {
        return d.join("pmetal").join("repacked");
    }
    let home = nonempty("HOME").unwrap_or_else(std::env::temp_dir);
    home.join(".cache").join("pmetal").join("repacked")
}

/// Summary memory budget embedded in `.pmx` headers for residency planning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyBudget {
    /// Sum of all tensor payload + scale/bias/awq bytes.
    pub total_weights_bytes: u64,
    /// Bytes marked `TensorResidency::Hot` (candidates for `mlock`).
    pub hot_weights_bytes: u64,
    /// Bytes marked `TensorResidency::Warm`.
    pub warm_weights_bytes: u64,
    /// Bytes marked `TensorResidency::Cold` (MoE inactive experts).
    pub cold_weights_bytes: u64,
}

/// Per-tensor descriptor in [`PmxManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmxTensorEntry {
    /// Canonical tensor name (e.g. `model.layers.0.self_attn.qkv_proj.weight`).
    pub name: String,
    /// Owning decoder layer index if applicable (drives layer-ordered layout & readahead).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_index: Option<usize>,
    /// On-disk storage dtype.
    pub dtype: PmxDtype,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Execution region determining required alignment & `SSM_A_MATRIX` safety.
    pub compute_region: ComputeRegion,
    /// Residency prior (`hot` / `warm` / `cold`).
    pub residency: TensorResidency,
    /// Additive [`PmxTensorFlags`] bitfield.
    pub flags: u32,
    /// Byte offset of primary weight bytes within `weights_blob`.
    pub offset: u64,
    /// Byte length of primary weight bytes.
    pub length: u64,
    /// Optional byte offset of contiguous group scales within `weights_blob`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_offset: Option<u64>,
    /// Optional byte length of group scales.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_length: Option<u64>,
    /// Scale dtype if quantized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_dtype: Option<ScaleDtype>,
    /// Optional byte offset of asymmetric zero-point biases within `weights_blob`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias_offset: Option<u64>,
    /// Optional byte length of biases.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias_length: Option<u64>,
    /// Optional byte offset of AWQ per-in-channel audit scales within `weights_blob`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub awq_scale_offset: Option<u64>,
    /// Optional byte length of AWQ scales.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub awq_scale_length: Option<u64>,
    /// Quantization group size (if quantized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<usize>,
    /// `true` for symmetric quantization (no bias region), `false` for asymmetric.
    #[serde(default)]
    pub symmetric: bool,
    /// Kernel-native layout identifier (e.g. `"rowmajor"`, `"mlx_affine_passthrough"`, `"gguf_super"`).
    pub layout: String,
    /// Optional SHA-256 hex digest of the primary weight bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Canonical JSON manifest stored at `[128 .. 128 + header_len]` inside `.pmx`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmxManifest {
    /// Manifest schema version (`1`).
    pub schema: u32,
    /// Content-addressed key for this repacked cache file.
    pub cache_key: RepackCacheKey,
    /// Provenance of the open SafeTensors/GGUF checkpoint this cache derives from.
    pub source: SourceProvenance,
    /// Per-compute-region log2 byte alignments.
    pub alignment: RegionAlignment,
    /// Canonical per-bit-width quantization spec used during repack.
    pub quant_policy: CanonicalQuantSpec,
    /// Convert-time fusion & AWQ scale folding audit records.
    #[serde(default)]
    pub fusions: Vec<FusionDescriptor>,
    /// Residency byte budget summary.
    pub residency_budget: ResidencyBudget,
    /// Layer-ordered tensor inventory.
    pub tensors: Vec<PmxTensorEntry>,
}

/// Fixed 128-byte little-endian header at offset 0 of every `.pmx` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PmxFixedHeader {
    pub version: u32,
    pub flags: u32,
    pub header_len: u64,
    pub blob_offset: u64,
    pub blob_len: u64,
    pub blob_alignment: u32,
    pub tensor_count: u32,
    pub file_size: u64,
    pub manifest_sha256: [u8; 32],
    pub blob_sha256: [u8; 32],
}

impl PmxFixedHeader {
    /// Encode into the 128-byte little-endian wire layout.
    pub fn to_bytes(&self) -> [u8; PMX_FIXED_HEADER_LEN] {
        let mut buf = [0u8; PMX_FIXED_HEADER_LEN];
        buf[0..8].copy_from_slice(&PMX_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.header_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.blob_offset.to_le_bytes());
        buf[32..40].copy_from_slice(&self.blob_len.to_le_bytes());
        buf[40..44].copy_from_slice(&self.blob_alignment.to_le_bytes());
        buf[44..48].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[48..56].copy_from_slice(&self.file_size.to_le_bytes());
        // [56..64] reserved zero bytes.
        buf[64..96].copy_from_slice(&self.manifest_sha256);
        buf[96..128].copy_from_slice(&self.blob_sha256);
        buf
    }

    /// Decode and validate a 128-byte `.pmx` header.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, RepackCacheError> {
        if buf.len() < PMX_FIXED_HEADER_LEN {
            return Err(RepackCacheError::Integrity(format!(
                "truncated .pmx header: got {} bytes, need {PMX_FIXED_HEADER_LEN}",
                buf.len()
            )));
        }
        if &buf[0..8] != PMX_MAGIC.as_slice() {
            return Err(RepackCacheError::Integrity(
                "invalid .pmx magic bytes".into(),
            ));
        }
        let version = read_u32_le(buf, 8);
        if version != PMX_VERSION {
            return Err(RepackCacheError::Integrity(format!(
                "unsupported .pmx version {version} (expected {PMX_VERSION})"
            )));
        }
        let flags = read_u32_le(buf, 12);
        let header_len = read_u64_le(buf, 16);
        let blob_offset = read_u64_le(buf, 24);
        let blob_len = read_u64_le(buf, 32);
        let blob_alignment = read_u32_le(buf, 40);
        let tensor_count = read_u32_le(buf, 44);
        let file_size = read_u64_le(buf, 48);

        if header_len == 0 || header_len > MAX_MANIFEST_BYTES {
            return Err(RepackCacheError::Integrity(format!(
                "invalid .pmx header_len {header_len}"
            )));
        }
        if blob_alignment != PMX_ALIGN_16K as u32 && blob_alignment != PMX_ALIGN_64K as u32 {
            return Err(RepackCacheError::Integrity(format!(
                "unsupported .pmx blob_alignment {blob_alignment} (expected 16384 or 65536)"
            )));
        }
        let min_blob = (PMX_FIXED_HEADER_LEN as u64)
            .checked_add(header_len)
            .and_then(|end| checked_align_up(end, u64::from(blob_alignment)))
            .ok_or_else(|| RepackCacheError::Integrity("overflow computing blob_offset".into()))?;
        if blob_offset < min_blob || !blob_offset.is_multiple_of(u64::from(blob_alignment)) {
            return Err(RepackCacheError::Integrity(format!(
                "misaligned .pmx blob_offset {blob_offset} (min={min_blob}, align={blob_alignment})"
            )));
        }
        if blob_offset.checked_add(blob_len) != Some(file_size) {
            return Err(RepackCacheError::Integrity(format!(
                "inconsistent .pmx sizes: blob_offset({blob_offset}) + blob_len({blob_len}) != file_size({file_size})"
            )));
        }
        let mut manifest_sha256 = [0u8; 32];
        let mut blob_sha256 = [0u8; 32];
        manifest_sha256.copy_from_slice(&buf[64..96]);
        blob_sha256.copy_from_slice(&buf[96..128]);
        Ok(Self {
            version,
            flags,
            header_len,
            blob_offset,
            blob_len,
            blob_alignment,
            tensor_count,
            file_size,
            manifest_sha256,
            blob_sha256,
        })
    }
}

/// Input specification for adding one tensor to [`PmxBuilder`].
#[derive(Debug, Clone)]
pub struct PmxTensorInput<'a> {
    pub name: String,
    pub layer_index: Option<usize>,
    pub dtype: PmxDtype,
    pub shape: Vec<usize>,
    pub compute_region: ComputeRegion,
    pub residency: TensorResidency,
    pub flags: u32,
    pub weights: &'a [u8],
    pub scales: Option<&'a [u8]>,
    pub scale_dtype: Option<ScaleDtype>,
    pub biases: Option<&'a [u8]>,
    pub awq_scales: Option<&'a [u8]>,
    pub group_size: Option<usize>,
    pub symmetric: bool,
    pub layout: String,
}

struct StagedTensor {
    entry_template: PmxTensorEntry,
    weights: Vec<u8>,
    scales: Option<Vec<u8>>,
    biases: Option<Vec<u8>>,
    awq_scales: Option<Vec<u8>>,
    order_key: (u8, usize, u8, String),
}

/// Classify a tensor into sequential layer-readahead order:
/// `0 = embeddings`, `1 = decoder layers (with cold experts at tail of each layer)`,
/// `2 = final norm`, `3 = lm_head`, `4 = auxiliary`.
fn layer_sort_key(
    name: &str,
    layer_index: Option<usize>,
    residency: TensorResidency,
    flags: u32,
) -> (u8, usize, u8, String) {
    let lower = name.to_ascii_lowercase();
    if lower.contains("embed_tokens") || lower.contains("tok_embeddings") || lower.contains("wte") {
        return (0, 0, 0, name.to_owned());
    }
    if let Some(layer) = layer_index.or_else(|| infer_layer_index(name)) {
        let is_expert =
            (flags & PmxTensorFlags::EXPERT_WEIGHT) != 0 || residency == TensorResidency::Cold;
        let sub_rank = if is_expert {
            5
        } else if lower.contains("input_layernorm") || lower.contains("attn_norm") {
            0
        } else if lower.contains("qkv")
            || lower.contains("q_proj")
            || lower.contains("k_proj")
            || lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("self_attn")
            || lower.contains("ssm")
            || lower.contains("mamba")
            || lower.contains("linear_attn")
        {
            1
        } else if lower.contains("post_attention") || lower.contains("ffn_norm") {
            2
        } else if lower.contains("gate") || lower.contains("up") {
            3
        } else {
            4
        };
        return (1, layer, sub_rank, name.to_owned());
    }
    if lower.contains("lm_head") || lower.contains("output.weight") {
        return (3, usize::MAX, 0, name.to_owned());
    }
    if lower.contains("norm") {
        return (2, usize::MAX, 0, name.to_owned());
    }
    (4, usize::MAX, 0, name.to_owned())
}

/// Infer a decoder layer index from canonical HuggingFace or GGUF tensor names
/// (e.g. `model.layers.12.self_attn.q_proj.weight` or `blk.12.attn_q.weight`).
pub fn infer_layer_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    for pair in parts.windows(2) {
        if matches!(pair[0], "layers" | "blk" | "h" | "blocks")
            && let Ok(idx) = pair[1].parse::<usize>()
        {
            return Some(idx);
        }
    }
    None
}

/// Builder that enforces canonical quant specs, `SSM_A_MATRIX` f32+CPU safety,
/// layer-ordered sequential placement, page-aligned GPU offsets, and atomic
/// `.pmx` publishing.
pub struct PmxBuilder {
    cache_key: RepackCacheKey,
    source: SourceProvenance,
    alignment: RegionAlignment,
    quant_policy: CanonicalQuantSpec,
    fusions: Vec<FusionDescriptor>,
    header_flags: u32,
    staged: Vec<StagedTensor>,
    seen_names: HashMap<String, usize>,
}

impl PmxBuilder {
    /// Start a new `.pmx` builder with the given cache key, source provenance,
    /// and region alignment (`RegionAlignment::apple_16k()` or `universal_64k()`).
    pub fn new(
        cache_key: RepackCacheKey,
        source: SourceProvenance,
        alignment: RegionAlignment,
    ) -> Self {
        let mut header_flags = if alignment.gpu_bytes() == PMX_ALIGN_64K {
            PmxHeaderFlags::PAGE_ALIGNED_64K
        } else {
            PmxHeaderFlags::PAGE_ALIGNED_16K
        };
        if cache_key.mlx_passthrough {
            header_flags |= PmxHeaderFlags::MLX_PASSTHROUGH;
        }
        if cache_key.fuse_qkv {
            header_flags |= PmxHeaderFlags::QKV_FUSED;
        }
        if cache_key.fuse_gate_up {
            header_flags |= PmxHeaderFlags::GATE_UP_FUSED;
        }
        if cache_key.awq_folded {
            header_flags |= PmxHeaderFlags::AWQ_FOLDED;
        }
        Self {
            cache_key,
            source,
            alignment,
            quant_policy: CanonicalQuantSpec::default(),
            fusions: Vec::new(),
            header_flags,
            staged: Vec::new(),
            seen_names: HashMap::new(),
        }
    }

    /// Override the canonical quantization policy.
    pub fn with_quant_policy(mut self, policy: CanonicalQuantSpec) -> Self {
        self.quant_policy = policy;
        self
    }

    /// Add additional top-level [`PmxHeaderFlags`] bits.
    pub fn add_header_flags(&mut self, flags: u32) {
        self.header_flags |= flags;
    }

    /// Record a convert-time fusion or AWQ scale folding descriptor.
    pub fn add_fusion(&mut self, fusion: FusionDescriptor) {
        match &fusion {
            FusionDescriptor::Qkv { .. } => self.header_flags |= PmxHeaderFlags::QKV_FUSED,
            FusionDescriptor::GateUp { .. } => self.header_flags |= PmxHeaderFlags::GATE_UP_FUSED,
            FusionDescriptor::AwqScaleFold { .. } => {
                self.header_flags |= PmxHeaderFlags::AWQ_FOLDED
            }
        }
        self.fusions.push(fusion);
    }

    /// Stage one tensor after validating `SSM_A_MATRIX` f32+CPU safety and
    /// canonical quant specs.
    pub fn add_tensor(&mut self, input: PmxTensorInput<'_>) -> Result<(), RepackCacheError> {
        if self.seen_names.contains_key(&input.name) {
            return Err(RepackCacheError::Source(format!(
                "duplicate tensor name '{}' in .pmx builder",
                input.name
            )));
        }
        let mut flags = input.flags;
        if is_ssm_a_matrix_name(&input.name) {
            flags |= PmxTensorFlags::SSM_A_MATRIX;
        }
        validate_ssm_a_matrix_guard(&input.name, input.dtype, input.compute_region, flags)?;
        let group_size = input
            .group_size
            .or_else(|| self.quant_policy.default_group_size(input.dtype));
        self.quant_policy.validate_tensor(
            &input.name,
            input.dtype,
            group_size,
            input.scale_dtype,
        )?;

        if input.dtype.is_quantized() {
            self.header_flags |= PmxHeaderFlags::QUANTIZED;
        }
        if input.dtype == PmxDtype::PassthroughGguf {
            self.header_flags |= PmxHeaderFlags::PASSTHROUGH_GGUF;
        }
        if (flags & PmxTensorFlags::EXPERT_WEIGHT) != 0 {
            self.header_flags |= PmxHeaderFlags::HAS_MOE;
        }
        if (flags & PmxTensorFlags::SSM_A_MATRIX) != 0 {
            self.header_flags |= PmxHeaderFlags::HAS_SSM;
        }
        if (flags & PmxTensorFlags::TIED) != 0 {
            self.header_flags |= PmxHeaderFlags::TIED_EMBEDDINGS;
        }
        if (flags & PmxTensorFlags::MLX_PASSTHROUGH) != 0 {
            self.header_flags |= PmxHeaderFlags::MLX_PASSTHROUGH;
        }
        if (flags & PmxTensorFlags::QKV_FUSED) != 0 {
            self.header_flags |= PmxHeaderFlags::QKV_FUSED;
        }
        if (flags & PmxTensorFlags::GATE_UP_FUSED) != 0 {
            self.header_flags |= PmxHeaderFlags::GATE_UP_FUSED;
        }
        if (flags & PmxTensorFlags::AWQ_FOLDED) != 0 {
            self.header_flags |= PmxHeaderFlags::AWQ_FOLDED;
        }

        let layer_index = input.layer_index.or_else(|| infer_layer_index(&input.name));
        let order_key = layer_sort_key(&input.name, layer_index, input.residency, flags);
        let weight_sha = hex_encode(&sha256_bytes(input.weights));
        let idx = self.staged.len();
        self.seen_names.insert(input.name.clone(), idx);
        self.staged.push(StagedTensor {
            entry_template: PmxTensorEntry {
                name: input.name,
                layer_index,
                dtype: input.dtype,
                shape: input.shape,
                compute_region: input.compute_region,
                residency: input.residency,
                flags,
                offset: 0,
                length: input.weights.len() as u64,
                scale_offset: None,
                scale_length: input.scales.map(|s| s.len() as u64),
                scale_dtype: input.scale_dtype,
                bias_offset: None,
                bias_length: input.biases.map(|b| b.len() as u64),
                awq_scale_offset: None,
                awq_scale_length: input.awq_scales.map(|a| a.len() as u64),
                group_size,
                symmetric: input.symmetric,
                layout: input.layout,
                sha256: Some(weight_sha),
            },
            weights: input.weights.to_vec(),
            scales: input.scales.map(<[u8]>::to_vec),
            biases: input.biases.map(<[u8]>::to_vec),
            awq_scales: input.awq_scales.map(<[u8]>::to_vec),
            order_key,
        });
        Ok(())
    }

    /// Transplant a pre-quantized MLX affine tensor `(packed_weights, scales, biases)`
    /// verbatim byte-for-byte under `--mlx-passthrough` mode (zero dequant→requant drift).
    ///
    /// Rejects tensors flagged `row_permuted` or `virtual_stacked_or_split`
    /// (which must keep the f32 path under the canonical quantization spec).
    #[allow(clippy::too_many_arguments)]
    pub fn add_mlx_passthrough_quantized(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        bits: u8,
        group_size: usize,
        scale_dtype: ScaleDtype,
        packed_weights: &[u8],
        scales: &[u8],
        biases: Option<&[u8]>,
        compute_region: ComputeRegion,
        residency: TensorResidency,
        eligibility: MlxPassthroughEligibility,
    ) -> Result<(), RepackCacheError> {
        let name = name.into();
        eligibility.check(&name)?;
        let dtype =
            PmxDtype::from_affine_bits(bits).ok_or_else(|| RepackCacheError::InvalidQuantSpec {
                name: name.clone(),
                reason: format!("unsupported MLX affine bit width {bits}"),
            })?;
        self.add_tensor(PmxTensorInput {
            name,
            layer_index: None,
            dtype,
            shape,
            compute_region,
            residency,
            flags: PmxTensorFlags::MLX_PASSTHROUGH,
            weights: packed_weights,
            scales: Some(scales),
            scale_dtype: Some(scale_dtype),
            biases,
            awq_scales: None,
            group_size: Some(group_size),
            symmetric: biases.is_none(),
            layout: format!("mlx_affine_passthrough_q{bits}"),
        })
    }

    /// Sort tensors into sequential layer order, lay out aligned regions, write
    /// to a private temporary file with `fsync`, and atomically rename to `output_path`.
    pub fn write_atomic(mut self, output_path: &Path) -> Result<PmxFixedHeader, RepackCacheError> {
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }
        self.staged.sort_by(|a, b| a.order_key.cmp(&b.order_key));

        let blob_alignment = self.alignment.gpu_bytes();
        let mut blob = Vec::new();
        let mut entries = Vec::with_capacity(self.staged.len());
        let mut budget = ResidencyBudget::default();

        for mut st in self.staged {
            let align = self.alignment.bytes_for(st.entry_template.compute_region);
            pad_vec_to(&mut blob, align);
            let offset = blob.len() as u64;
            blob.extend_from_slice(&st.weights);
            st.entry_template.offset = offset;
            let mut tensor_total = st.weights.len() as u64;

            // Keep scale, bias, and AWQ audit regions 64-byte aligned and separated
            // from packed weight bytes so GEMM kernels can prefetch them cleanly.
            if let Some(scales) = st.scales {
                pad_vec_to(&mut blob, 64);
                st.entry_template.scale_offset = Some(blob.len() as u64);
                st.entry_template.scale_length = Some(scales.len() as u64);
                blob.extend_from_slice(&scales);
                tensor_total = tensor_total.saturating_add(scales.len() as u64);
            }
            if let Some(biases) = st.biases {
                pad_vec_to(&mut blob, 64);
                st.entry_template.bias_offset = Some(blob.len() as u64);
                st.entry_template.bias_length = Some(biases.len() as u64);
                blob.extend_from_slice(&biases);
                tensor_total = tensor_total.saturating_add(biases.len() as u64);
            }
            if let Some(awq) = st.awq_scales {
                pad_vec_to(&mut blob, 64);
                st.entry_template.awq_scale_offset = Some(blob.len() as u64);
                st.entry_template.awq_scale_length = Some(awq.len() as u64);
                blob.extend_from_slice(&awq);
                tensor_total = tensor_total.saturating_add(awq.len() as u64);
            }

            budget.total_weights_bytes = budget.total_weights_bytes.saturating_add(tensor_total);
            match st.entry_template.residency {
                TensorResidency::Hot => {
                    budget.hot_weights_bytes = budget.hot_weights_bytes.saturating_add(tensor_total)
                }
                TensorResidency::Warm => {
                    budget.warm_weights_bytes =
                        budget.warm_weights_bytes.saturating_add(tensor_total)
                }
                TensorResidency::Cold => {
                    budget.cold_weights_bytes =
                        budget.cold_weights_bytes.saturating_add(tensor_total)
                }
            }
            entries.push(st.entry_template);
        }

        let manifest = PmxManifest {
            schema: PMX_VERSION,
            cache_key: self.cache_key,
            source: self.source,
            alignment: self.alignment,
            quant_policy: self.quant_policy,
            fusions: self.fusions,
            residency_budget: budget,
            tensors: entries,
        };
        let manifest_val = serde_json::to_value(&manifest)?;
        let manifest_bytes = pmetal_cache::save_points::canonical_json_bytes(&manifest_val);
        let header_len = manifest_bytes.len() as u64;
        if header_len == 0 || header_len > MAX_MANIFEST_BYTES {
            return Err(RepackCacheError::Integrity(format!(
                "invalid manifest length {header_len}"
            )));
        }
        let manifest_sha256 = sha256_bytes(&manifest_bytes);
        let blob_sha256 = sha256_bytes(&blob);
        let blob_offset = (PMX_FIXED_HEADER_LEN as u64)
            .checked_add(header_len)
            .and_then(|end| checked_align_up(end, blob_alignment as u64))
            .ok_or_else(|| RepackCacheError::Integrity("overflow computing blob_offset".into()))?;
        let blob_len = blob.len() as u64;
        let file_size = blob_offset
            .checked_add(blob_len)
            .ok_or_else(|| RepackCacheError::Integrity("overflow computing file_size".into()))?;

        let header = PmxFixedHeader {
            version: PMX_VERSION,
            flags: self.header_flags,
            header_len,
            blob_offset,
            blob_len,
            blob_alignment: blob_alignment as u32,
            tensor_count: manifest.tensors.len() as u32,
            file_size,
            manifest_sha256,
            blob_sha256,
        };

        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = output_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("repack.pmx");
        let tmp_path = output_path.with_file_name(format!(".{file_name}.tmp.{pid}.{seq}"));

        let write_result = (|| -> io::Result<()> {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                opts.mode(0o600);
                opts.custom_flags(libc::O_NOFOLLOW);
            }
            let file = opts.open(&tmp_path)?;
            #[cfg(unix)]
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            let mut out = BufWriter::new(file);
            out.write_all(&header.to_bytes())?;
            out.write_all(&manifest_bytes)?;
            let pad_len = (blob_offset - (PMX_FIXED_HEADER_LEN as u64 + header_len)) as usize;
            if pad_len > 0 {
                let zeros = vec![0u8; pad_len.min(PMX_ALIGN_64K)];
                let mut rem = pad_len;
                while rem > 0 {
                    let chunk = rem.min(zeros.len());
                    out.write_all(&zeros[..chunk])?;
                    rem -= chunk;
                }
            }
            out.write_all(&blob)?;
            out.flush()?;
            out.get_ref().sync_all()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(RepackCacheError::Io(err));
        }
        if let Err(err) = fs::rename(&tmp_path, output_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(RepackCacheError::Io(err));
        }
        if let Some(parent) = output_path.parent()
            && let Ok(dir) = File::open(parent)
        {
            let _ = dir.sync_all();
        }
        Ok(header)
    }
}

/// Read-only `MAP_SHARED` file mapping encapsulating the single POSIX `mmap`/`munmap`
/// lifecycle cleanly under crate-wide `unsafe_code = "deny"`.
struct ReadOnlyMmap {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    bytes: Vec<u8>,
}

// SAFETY: `ReadOnlyMmap` represents an immutable `PROT_READ` mapping whose
// lifetime is owned exclusively by this struct until `Drop`.
#[cfg(unix)]
#[allow(unsafe_code)]
unsafe impl Send for ReadOnlyMmap {}

// SAFETY: shared immutable byte slices over a `PROT_READ` mapping are thread-safe.
#[cfg(unix)]
#[allow(unsafe_code)]
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    fn open(file: &File, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap empty .pmx file",
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: `file` is a valid open descriptor with at least `len` bytes;
            // `PROT_READ | MAP_SHARED` maps it read-only and we check `MAP_FAILED`.
            #[allow(unsafe_code)]
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr.cast::<u8>(),
                len,
            })
        }
        #[cfg(not(unix))]
        {
            let mut f = file.try_clone()?;
            f.seek(SeekFrom::Start(0))?;
            let mut bytes = Vec::with_capacity(len);
            f.read_to_end(&mut bytes)?;
            Ok(Self { bytes })
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        #[cfg(unix)]
        {
            // SAFETY: `self.ptr` was successfully mapped for `self.len` readable bytes
            // and stays valid until `Drop` calls `munmap`.
            #[allow(unsafe_code)]
            unsafe {
                std::slice::from_raw_parts(self.ptr, self.len)
            }
        }
        #[cfg(not(unix))]
        {
            &self.bytes
        }
    }
}

#[cfg(unix)]
impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `(self.ptr, self.len)` matches the successful `libc::mmap` call.
            #[allow(unsafe_code)]
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Host OS virtual-memory page size (16 KiB on Apple Silicon, 4 KiB on x86_64).
#[inline]
fn host_page_size() -> usize {
    #[cfg(unix)]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and reads a kernel constant.
        #[allow(unsafe_code)]
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps > 0 { ps as usize } else { 4096 }
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// Zero-copy `MAP_SHARED` reader over a verified `.pmx` fast-boot cache file.
///
/// Field declaration order guarantees every RAII [`PinnedPageRange`] (`hot_locks`)
/// runs `munlock` BEFORE `mapping` runs `munmap` on drop.
pub struct MappedPmx {
    path: PathBuf,
    header: PmxFixedHeader,
    manifest: PmxManifest,
    index: HashMap<String, usize>,
    layer_ranges: BTreeMap<usize, (usize, usize)>,
    hot_locks: Vec<PinnedPageRange>,
    mapping: ReadOnlyMmap,
}

impl fmt::Debug for MappedPmx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedPmx")
            .field("path", &self.path)
            .field("tensors", &self.manifest.tensors.len())
            .field("blob_alignment", &self.header.blob_alignment)
            .field("locked_hot_ranges", &self.hot_locks.len())
            .finish()
    }
}

impl MappedPmx {
    /// Open and map a `.pmx` file read-only (`MAP_SHARED`), verifying header
    /// invariants, manifest SHA-256, per-tensor bounds, GPU page alignment,
    /// canonical quant specs, and the `SSM_A_MATRIX` f32 + CPU safety guard.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RepackCacheError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        let map_len = usize::try_from(file_len).map_err(|_| {
            RepackCacheError::Integrity(format!("file size {file_len} exceeds address space"))
        })?;
        let mapping = ReadOnlyMmap::open(&file, map_len)?;
        let bytes = mapping.as_slice();
        let header = PmxFixedHeader::from_bytes(bytes)?;
        if file_len != header.file_size {
            return Err(RepackCacheError::Integrity(format!(
                "file size mismatch: header expects {}, actual is {file_len}",
                header.file_size
            )));
        }

        let manifest_start = PMX_FIXED_HEADER_LEN;
        let manifest_end = manifest_start + header.header_len as usize;
        let manifest_slice = bytes.get(manifest_start..manifest_end).ok_or_else(|| {
            RepackCacheError::Integrity("manifest slice extends past file end".into())
        })?;
        if sha256_bytes(manifest_slice) != header.manifest_sha256 {
            return Err(RepackCacheError::Integrity(
                "manifest SHA-256 digest mismatch".into(),
            ));
        }
        let manifest: PmxManifest = serde_json::from_slice(manifest_slice)?;
        if manifest.schema != PMX_VERSION {
            return Err(RepackCacheError::Integrity(format!(
                "unsupported manifest schema {}",
                manifest.schema
            )));
        }
        if manifest.tensors.len() != header.tensor_count as usize {
            return Err(RepackCacheError::Integrity(format!(
                "header tensor_count ({}) != manifest tensors ({})",
                header.tensor_count,
                manifest.tensors.len()
            )));
        }
        if manifest.alignment.gpu_bytes() != header.blob_alignment as usize {
            return Err(RepackCacheError::Integrity(format!(
                "manifest GPU alignment ({}) != header blob_alignment ({})",
                manifest.alignment.gpu_bytes(),
                header.blob_alignment
            )));
        }

        let blob_offset = header.blob_offset;
        let blob_len = header.blob_len;
        let gpu_align = manifest.alignment.gpu_bytes();
        let mut index = HashMap::with_capacity(manifest.tensors.len());
        let mut layer_ranges: BTreeMap<usize, (usize, usize)> = BTreeMap::new();

        for (i, entry) in manifest.tensors.iter().enumerate() {
            // Enforce SSM_A_MATRIX f32 + CPU safety guard at load time!
            validate_ssm_a_matrix_guard(
                &entry.name,
                entry.dtype,
                entry.compute_region,
                entry.flags,
            )?;
            manifest.quant_policy.validate_tensor(
                &entry.name,
                entry.dtype,
                entry.group_size,
                entry.scale_dtype,
            )?;

            check_blob_span(&entry.name, entry.offset, entry.length, blob_len)?;
            if entry.compute_region == ComputeRegion::Gpu {
                let abs_off = blob_offset.checked_add(entry.offset).ok_or_else(|| {
                    RepackCacheError::Integrity("tensor absolute offset overflow".into())
                })?;
                if !abs_off.is_multiple_of(gpu_align as u64) {
                    return Err(RepackCacheError::MisalignedGpuTensor {
                        name: entry.name.clone(),
                        abs_offset: abs_off,
                        alignment: gpu_align,
                    });
                }
            }
            if let (Some(o), Some(l)) = (entry.scale_offset, entry.scale_length) {
                check_blob_span(&entry.name, o, l, blob_len)?;
            }
            if let (Some(o), Some(l)) = (entry.bias_offset, entry.bias_length) {
                check_blob_span(&entry.name, o, l, blob_len)?;
            }
            if let (Some(o), Some(l)) = (entry.awq_scale_offset, entry.awq_scale_length) {
                check_blob_span(&entry.name, o, l, blob_len)?;
            }

            if index.insert(entry.name.clone(), i).is_some() {
                return Err(RepackCacheError::Integrity(format!(
                    "duplicate tensor entry '{}' in manifest",
                    entry.name
                )));
            }
            if let Some(layer_idx) = entry.layer_index {
                let abs_start = (blob_offset + entry.offset) as usize;
                let max_end_rel = [
                    entry.offset + entry.length,
                    entry
                        .scale_offset
                        .zip(entry.scale_length)
                        .map_or(0, |(o, l)| o + l),
                    entry
                        .bias_offset
                        .zip(entry.bias_length)
                        .map_or(0, |(o, l)| o + l),
                    entry
                        .awq_scale_offset
                        .zip(entry.awq_scale_length)
                        .map_or(0, |(o, l)| o + l),
                ]
                .into_iter()
                .max()
                .unwrap_or(entry.offset + entry.length);
                let abs_end = (blob_offset + max_end_rel) as usize;
                layer_ranges
                    .entry(layer_idx)
                    .and_modify(|(lo, hi)| {
                        *lo = (*lo).min(abs_start);
                        *hi = (*hi).max(abs_end);
                    })
                    .or_insert((abs_start, abs_end));
            }
        }

        Ok(Self {
            path,
            header,
            manifest,
            index,
            layer_ranges,
            hot_locks: Vec::new(),
            mapping,
        })
    }

    /// Fixed 128-byte header.
    pub fn header(&self) -> &PmxFixedHeader {
        &self.header
    }

    /// Parsed canonical manifest.
    pub fn manifest(&self) -> &PmxManifest {
        &self.manifest
    }

    /// Verify the full weights blob SHA-256 digest against the fixed header.
    pub fn verify_blob_sha256(&self) -> Result<(), RepackCacheError> {
        let start = self.header.blob_offset as usize;
        let end = start + self.header.blob_len as usize;
        let slice = self
            .mapping
            .as_slice()
            .get(start..end)
            .ok_or_else(|| RepackCacheError::Integrity("blob range out of bounds".into()))?;
        if sha256_bytes(slice) != self.header.blob_sha256 {
            return Err(RepackCacheError::Integrity(
                "weights blob SHA-256 digest mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Look up a tensor descriptor by name.
    pub fn tensor_entry(&self, name: &str) -> Option<&PmxTensorEntry> {
        let &idx = self.index.get(name)?;
        self.manifest.tensors.get(idx)
    }

    /// Return a zero-copy byte slice into the `mmap` for `name`'s primary weight data.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensor_entry(name)?;
        self.blob_slice(entry.offset, entry.length)
    }

    /// Return a zero-copy byte slice for `name`'s contiguous quantization scales.
    pub fn tensor_scales_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensor_entry(name)?;
        self.blob_slice(entry.scale_offset?, entry.scale_length?)
    }

    /// Return a zero-copy byte slice for `name`'s contiguous zero-point biases.
    pub fn tensor_biases_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensor_entry(name)?;
        self.blob_slice(entry.bias_offset?, entry.bias_length?)
    }

    /// Return a zero-copy byte slice for `name`'s folded AWQ audit scales.
    pub fn tensor_awq_scales_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensor_entry(name)?;
        self.blob_slice(entry.awq_scale_offset?, entry.awq_scale_length?)
    }

    /// Verify the zero-copy page-alignment invariant for `name`:
    /// - the absolute file offset is aligned to both the bundle's declared GPU
    ///   region alignment (`16 KiB` or `64 KiB`) and the host VM page size, AND
    /// - the mapped virtual pointer is aligned to the host VM page size
    ///   (matching Metal `newBufferWithBytesNoCopy` zero-copy requirements).
    pub fn tensor_is_zero_copy_eligible(&self, name: &str) -> bool {
        let Some(entry) = self.tensor_entry(name) else {
            return false;
        };
        let gpu_align = self.manifest.alignment.gpu_bytes();
        let host_page = host_page_size();
        let abs_off = (self.header.blob_offset + entry.offset) as usize;
        if !abs_off.is_multiple_of(gpu_align) || !abs_off.is_multiple_of(host_page) {
            return false;
        }
        let Some(slice) = self.blob_slice(entry.offset, entry.length) else {
            return false;
        };
        (slice.as_ptr() as usize).is_multiple_of(host_page)
    }

    /// Issue a non-blocking `madvise(MADV_WILLNEED)` readahead hint for all
    /// tensors belonging to `layer_idx`.
    pub fn advise_layer_willneed(&self, layer_idx: usize) -> bool {
        let Some(&(start, end)) = self.layer_ranges.get(&layer_idx) else {
            return false;
        };
        self.mapping
            .as_slice()
            .get(start..end)
            .is_some_and(madvise_willneed_slice)
    }

    /// Issue layer-ordered `madvise(MADV_WILLNEED)` readahead hints across all
    /// indexed decoder layers (`0..num_layers`). Returns count of advised layers.
    pub fn advise_all_layers_ordered(&self) -> usize {
        let mut count = 0usize;
        for &layer_idx in self.layer_ranges.keys() {
            if self.advise_layer_willneed(layer_idx) {
                count += 1;
            }
        }
        count
    }

    /// Prefill→decode UBC page-cache warmup (prevents token-1 eviction stalls):
    /// asynchronously issues `madvise(MADV_WILLNEED)` for all `Hot` tensors
    /// (embeddings, `final_norm`, `lm_head`) plus the first `early_layers`
    /// decoder layers so long-prefill expert scans never evict token-1 decode
    /// weights from OS page cache.
    pub fn advise_prefill_to_decode_warmup(&self, early_layers: usize) -> usize {
        let mut advised = 0usize;
        for entry in &self.manifest.tensors {
            if entry.residency == TensorResidency::Hot
                && let Some(slice) = self.blob_slice(entry.offset, entry.length)
                && madvise_willneed_slice(slice)
            {
                advised += 1;
            }
        }
        for (&layer_idx, &(start, end)) in self.layer_ranges.iter().take(early_layers) {
            let _ = layer_idx;
            if let Some(slice) = self.mapping.as_slice().get(start..end)
                && madvise_willneed_slice(slice)
            {
                advised += 1;
            }
        }
        advised
    }

    /// Pin all `TensorResidency::Hot` tensors in physical RAM via RAII
    /// [`PinnedPageRange`] (`mlock`), gracefully degrading on `RLIMIT_MEMLOCK`.
    ///
    /// Returns the total page-aligned bytes newly pinned.
    pub fn lock_hot_tensors(&mut self) -> usize {
        if !self.hot_locks.is_empty() {
            return self.locked_hot_bytes();
        }
        let mut total = 0usize;
        for entry in &self.manifest.tensors {
            if entry.residency != TensorResidency::Hot || entry.length == 0 {
                continue;
            }
            let Some(slice) = self.blob_slice(entry.offset, entry.length) else {
                continue;
            };
            // SAFETY: `slice` points inside `self.mapping`, and `self.hot_locks`
            // is declared BEFORE `self.mapping` so every `PinnedPageRange` drops
            // and runs `munlock` before `ReadOnlyMmap::drop` runs `munmap`.
            #[allow(unsafe_code)]
            let guard = unsafe { PinnedPageRange::lock_region(slice.as_ptr(), slice.len()) };
            if matches!(guard.status(), LockedStatus::Locked { .. }) {
                total = total.saturating_add(guard.locked_bytes());
                self.hot_locks.push(guard);
            }
        }
        total
    }

    /// Total page-aligned bytes currently held `mlock`-pinned for hot tensors.
    pub fn locked_hot_bytes(&self) -> usize {
        self.hot_locks
            .iter()
            .map(PinnedPageRange::locked_bytes)
            .sum()
    }

    fn blob_slice(&self, offset: u64, length: u64) -> Option<&[u8]> {
        let start = self.header.blob_offset.checked_add(offset)? as usize;
        let end = start.checked_add(length as usize)?;
        self.mapping.as_slice().get(start..end)
    }
}

/// Options controlling transparent checkpoint repacking into `.pmx`.
#[derive(Debug, Clone)]
pub struct RepackOptions {
    /// Target chip architecture identifier (e.g. `"apple_m4_max"`).
    pub chip_arch: String,
    /// Quantization spec identifier included in the content-addressed filename.
    pub quant_spec: String,
    /// Page alignment profile (`apple_16k()` or `universal_64k()`).
    pub alignment: RegionAlignment,
    /// Enable bit-exact `--mlx-passthrough` transplant for MLX quantized triplets.
    pub mlx_passthrough: bool,
    /// Fuse per-layer `q_proj` + `k_proj` + `v_proj` into `qkv_proj` at repack time.
    pub fuse_qkv: bool,
    /// Fuse per-layer `gate_proj` + `up_proj` into `gate_up_proj` at repack time.
    pub fuse_gate_up: bool,
    /// Default MLX quantization group size when not embedded in metadata (`64`).
    pub default_mlx_group_size: usize,
    /// Default MLX affine bit width when transplanting pre-quantized `U32` weights (`4`).
    pub default_mlx_bits: u8,
}

impl Default for RepackOptions {
    fn default() -> Self {
        Self {
            chip_arch: detect_chip_arch(),
            quant_spec: "native".to_owned(),
            alignment: RegionAlignment::apple_16k(),
            mlx_passthrough: false,
            fuse_qkv: false,
            fuse_gate_up: false,
            default_mlx_group_size: 64,
            default_mlx_bits: 4,
        }
    }
}

/// Best-effort target chip identifier for cache file naming.
pub fn detect_chip_arch() -> String {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if let Ok(ctx) = pmetal_metal::context::MetalContext::global() {
            let name = ctx.properties().name.trim();
            if !name.is_empty() {
                return name
                    .to_ascii_lowercase()
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
            }
        }
        "apple_arm64".to_owned()
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        std::env::consts::ARCH.to_owned()
    }
}

/// Compute a fast content-sampled SHA-256 provenance digest for a checkpoint
/// file or directory (5×4 KiB windows per shard + sorted filenames & lengths).
pub fn compute_checkpoint_provenance(path: &Path) -> Result<SourceProvenance, RepackCacheError> {
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let format: String;
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        format = if ext == "gguf" {
            "gguf".to_owned()
        } else {
            "safetensors".to_owned()
        };
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("checkpoint")
            .to_owned();
        files.push((name, path.to_path_buf()));
    } else if path.is_dir() {
        let mut st_files = Vec::new();
        let mut gguf_files = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if !entry.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            match p
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("safetensors") => st_files.push((name.to_owned(), p)),
                Some("gguf") => gguf_files.push((name.to_owned(), p)),
                _ => {}
            }
        }
        if !st_files.is_empty() {
            format = "safetensors".to_owned();
            files = st_files;
        } else if !gguf_files.is_empty() {
            format = "gguf".to_owned();
            files = gguf_files;
        } else {
            return Err(RepackCacheError::Source(format!(
                "no .safetensors or .gguf files found in {}",
                path.display()
            )));
        }
    } else {
        return Err(RepackCacheError::Source(format!(
            "checkpoint path does not exist: {}",
            path.display()
        )));
    }
    files.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    hasher.update(format.as_bytes());
    hasher.update([0]);
    let mut source_files = Vec::with_capacity(files.len());
    let mut buf = vec![0u8; SAMPLE_WINDOW_BYTES];
    for (name, p) in files {
        let file = File::open(&p)?;
        let len = file.metadata()?.len();
        source_files.push((name.clone(), len));
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(len.to_le_bytes());
        for (off, take) in sample_offsets(len) {
            if buf.len() != take {
                buf.resize(take, 0);
            }
            #[cfg(unix)]
            file.read_exact_at(&mut buf[..take], off)?;
            #[cfg(not(unix))]
            {
                let mut f = file.try_clone()?;
                f.seek(SeekFrom::Start(off))?;
                f.read_exact(&mut buf[..take])?;
            }
            hasher.update(off.to_le_bytes());
            hasher.update((take as u64).to_le_bytes());
            hasher.update(&buf[..take]);
        }
    }
    Ok(SourceProvenance {
        format,
        sha256: hex_encode(&hasher.finalize()),
        source_files,
    })
}

/// Transparently repack an open SafeTensors file into an opt-in `.pmx` cache
/// file (reusing an existing valid cached `.pmx` if already present).
pub fn open_or_repack_safetensors(
    safetensors_path: &Path,
    cache_dir: &Path,
    options: &RepackOptions,
) -> Result<(MappedPmx, bool), RepackCacheError> {
    let provenance = compute_checkpoint_provenance(safetensors_path)?;
    let key = RepackCacheKey {
        source_sha256: provenance.sha256.clone(),
        chip_arch: options.chip_arch.clone(),
        quant_spec: options.quant_spec.clone(),
        mlx_passthrough: options.mlx_passthrough,
        fuse_qkv: options.fuse_qkv,
        fuse_gate_up: options.fuse_gate_up,
        awq_folded: false,
    };
    let target_path = key.cache_path_in(cache_dir);
    if target_path.is_file()
        && let Ok(mapped) = MappedPmx::open(&target_path)
        && mapped.manifest().cache_key == key
    {
        return Ok((mapped, true));
    }

    let raw = fs::read(safetensors_path)?;
    let st = safetensors::SafeTensors::deserialize(&raw)
        .map_err(|e| RepackCacheError::Source(format!("safetensors parse failed: {e}")))?;

    let mut builder = PmxBuilder::new(key, provenance, options.alignment);
    let mut tensor_names: Vec<String> = st.names().into_iter().map(str::to_owned).collect();
    tensor_names.sort();
    let name_set: std::collections::HashSet<&str> =
        tensor_names.iter().map(String::as_str).collect();
    let mut consumed: std::collections::HashSet<String> = std::collections::HashSet::new();

    // 1. Optional convert-time QKV & Gate+Up fusion for unquantized float projections.
    if options.fuse_qkv || options.fuse_gate_up {
        let mut layers: Vec<usize> = tensor_names
            .iter()
            .filter_map(|n| infer_layer_index(n))
            .collect();
        layers.sort_unstable();
        layers.dedup();
        for layer_idx in layers {
            if options.fuse_qkv {
                let q_name = format!("model.layers.{layer_idx}.self_attn.q_proj.weight");
                let k_name = format!("model.layers.{layer_idx}.self_attn.k_proj.weight");
                let v_name = format!("model.layers.{layer_idx}.self_attn.v_proj.weight");
                if name_set.contains(q_name.as_str())
                    && name_set.contains(k_name.as_str())
                    && name_set.contains(v_name.as_str())
                    && !name_set.contains(
                        format!("model.layers.{layer_idx}.self_attn.q_proj.scales").as_str(),
                    )
                    && let (Ok(qt), Ok(kt), Ok(vt)) =
                        (st.tensor(&q_name), st.tensor(&k_name), st.tensor(&v_name))
                    && qt.dtype() == kt.dtype()
                    && qt.dtype() == vt.dtype()
                    && qt.shape().len() == 2
                    && kt.shape().len() == 2
                    && vt.shape().len() == 2
                    && qt.shape()[1] == kt.shape()[1]
                    && qt.shape()[1] == vt.shape()[1]
                    && let Some((pmx_dt, elem_bytes)) = safetensors_float_dtype(qt.dtype())
                {
                    let in_dim = qt.shape()[1];
                    let row_bytes = in_dim * elem_bytes;
                    let fused = fuse_qkv_row_bytes(qt.data(), kt.data(), vt.data(), row_bytes)?;
                    let fused_name = format!("model.layers.{layer_idx}.self_attn.qkv_proj.weight");
                    let (q_dim, k_dim, v_dim) = (qt.shape()[0], kt.shape()[0], vt.shape()[0]);
                    builder.add_tensor(PmxTensorInput {
                        name: fused_name.clone(),
                        layer_index: Some(layer_idx),
                        dtype: pmx_dt,
                        shape: vec![q_dim + k_dim + v_dim, in_dim],
                        compute_region: ComputeRegion::Gpu,
                        residency: TensorResidency::Warm,
                        flags: PmxTensorFlags::QKV_FUSED,
                        weights: &fused,
                        scales: None,
                        scale_dtype: None,
                        biases: None,
                        awq_scales: None,
                        group_size: None,
                        symmetric: false,
                        layout: "rowmajor".to_owned(),
                    })?;
                    builder.add_fusion(FusionDescriptor::Qkv {
                        layer_idx,
                        fused_name,
                        q_dim,
                        k_dim,
                        v_dim,
                        source_names: [q_name.clone(), k_name.clone(), v_name.clone()],
                    });
                    consumed.insert(q_name);
                    consumed.insert(k_name);
                    consumed.insert(v_name);
                }
            }
            if options.fuse_gate_up {
                let g_name = format!("model.layers.{layer_idx}.mlp.gate_proj.weight");
                let u_name = format!("model.layers.{layer_idx}.mlp.up_proj.weight");
                if name_set.contains(g_name.as_str())
                    && name_set.contains(u_name.as_str())
                    && !name_set
                        .contains(format!("model.layers.{layer_idx}.mlp.gate_proj.scales").as_str())
                    && let (Ok(gt), Ok(ut)) = (st.tensor(&g_name), st.tensor(&u_name))
                    && gt.dtype() == ut.dtype()
                    && gt.shape().len() == 2
                    && ut.shape().len() == 2
                    && gt.shape()[1] == ut.shape()[1]
                    && let Some((pmx_dt, elem_bytes)) = safetensors_float_dtype(gt.dtype())
                {
                    let in_dim = gt.shape()[1];
                    let row_bytes = in_dim * elem_bytes;
                    let fused = fuse_gate_up_row_bytes(gt.data(), ut.data(), row_bytes)?;
                    let fused_name = format!("model.layers.{layer_idx}.mlp.gate_up_proj.weight");
                    let (gate_dim, up_dim) = (gt.shape()[0], ut.shape()[0]);
                    builder.add_tensor(PmxTensorInput {
                        name: fused_name.clone(),
                        layer_index: Some(layer_idx),
                        dtype: pmx_dt,
                        shape: vec![gate_dim + up_dim, in_dim],
                        compute_region: ComputeRegion::Gpu,
                        residency: TensorResidency::Warm,
                        flags: PmxTensorFlags::GATE_UP_FUSED,
                        weights: &fused,
                        scales: None,
                        scale_dtype: None,
                        biases: None,
                        awq_scales: None,
                        group_size: None,
                        symmetric: false,
                        layout: "rowmajor".to_owned(),
                    })?;
                    builder.add_fusion(FusionDescriptor::GateUp {
                        layer_idx,
                        fused_name,
                        gate_dim,
                        up_dim,
                        source_names: [g_name.clone(), u_name.clone()],
                    });
                    consumed.insert(g_name);
                    consumed.insert(u_name);
                }
            }
        }
    }

    // 2. Remaining tensors: `--mlx-passthrough` for quantized triplets, float/SSM direct.
    for name in &tensor_names {
        if consumed.contains(name) {
            continue;
        }
        if options.mlx_passthrough
            && let Some(prefix) = name.strip_suffix(".weight")
        {
            let scales_name = format!("{prefix}.scales");
            let biases_name = format!("{prefix}.biases");
            if name_set.contains(scales_name.as_str()) {
                let wt = st.tensor(name).map_err(|e| {
                    RepackCacheError::Source(format!("missing tensor '{name}': {e}"))
                })?;
                let sc = st.tensor(&scales_name).map_err(|e| {
                    RepackCacheError::Source(format!("missing tensor '{scales_name}': {e}"))
                })?;
                let bi = if name_set.contains(biases_name.as_str()) {
                    Some(st.tensor(&biases_name).map_err(|e| {
                        RepackCacheError::Source(format!("missing tensor '{biases_name}': {e}"))
                    })?)
                } else {
                    None
                };
                let scale_dtype = match sc.dtype() {
                    safetensors::Dtype::BF16 => ScaleDtype::Bf16,
                    safetensors::Dtype::F16 => ScaleDtype::F16,
                    safetensors::Dtype::F32 => ScaleDtype::F32,
                    _ => ScaleDtype::Bf16,
                };
                let residency = default_residency_for(name);
                builder.add_mlx_passthrough_quantized(
                    name.clone(),
                    wt.shape().to_vec(),
                    options.default_mlx_bits,
                    options.default_mlx_group_size,
                    scale_dtype,
                    wt.data(),
                    sc.data(),
                    bi.as_ref().map(|t| t.data()),
                    ComputeRegion::Gpu,
                    residency,
                    MlxPassthroughEligibility::default(),
                )?;
                consumed.insert(name.clone());
                consumed.insert(scales_name);
                if bi.is_some() {
                    consumed.insert(biases_name);
                }
                continue;
            }
        }
        let view = st
            .tensor(name)
            .map_err(|e| RepackCacheError::Source(format!("tensor '{name}': {e}")))?;
        let pmx_dt = safetensors_dtype_to_pmx(view.dtype()).ok_or_else(|| {
            RepackCacheError::Source(format!(
                "unsupported safetensors dtype {:?} for '{name}'",
                view.dtype()
            ))
        })?;
        let is_ssm = is_ssm_a_matrix_name(name);
        let region = if is_ssm {
            ComputeRegion::Cpu
        } else {
            ComputeRegion::Gpu
        };
        let residency = default_residency_for(name);
        let mut flags = 0u32;
        if is_ssm {
            flags |= PmxTensorFlags::SSM_A_MATRIX;
        }
        if name.contains(".experts.") {
            flags |= PmxTensorFlags::EXPERT_WEIGHT;
        }
        builder.add_tensor(PmxTensorInput {
            name: name.clone(),
            layer_index: None,
            dtype: pmx_dt,
            shape: view.shape().to_vec(),
            compute_region: region,
            residency,
            flags,
            weights: view.data(),
            scales: None,
            scale_dtype: None,
            biases: None,
            awq_scales: None,
            group_size: None,
            symmetric: false,
            layout: "rowmajor".to_owned(),
        })?;
    }

    builder.write_atomic(&target_path)?;
    Ok((MappedPmx::open(&target_path)?, false))
}

/// Transparently repack an open `.gguf` checkpoint into an opt-in page-aligned
/// `.pmx` cache file (`PassthroughGguf` with `layout = "gguf_super"`), enforcing
/// the `SSM_A_MATRIX` f32 + CPU safety guard on recurrent `ssm_a` tensors and
/// reusing an existing valid `.pmx` cache when present.
pub fn open_or_repack_gguf(
    gguf_path: &Path,
    cache_dir: &Path,
    options: &RepackOptions,
) -> Result<(MappedPmx, bool), RepackCacheError> {
    let provenance = compute_checkpoint_provenance(gguf_path)?;
    let key = RepackCacheKey {
        source_sha256: provenance.sha256.clone(),
        chip_arch: options.chip_arch.clone(),
        quant_spec: if options.quant_spec == "native" {
            "gguf_passthrough".to_owned()
        } else {
            options.quant_spec.clone()
        },
        mlx_passthrough: false,
        fuse_qkv: false,
        fuse_gate_up: false,
        awq_folded: false,
    };
    let target_path = key.cache_path_in(cache_dir);
    if target_path.is_file()
        && let Ok(mapped) = MappedPmx::open(&target_path)
        && mapped.manifest().cache_key == key
    {
        return Ok((mapped, true));
    }

    let mut file = File::open(gguf_path)?;
    let content = pmetal_gguf::GgufContent::read(&mut file)
        .map_err(|e| RepackCacheError::Source(format!("GGUF parse failed: {e}")))?;
    let mut names: Vec<String> = content.tensor_infos.keys().cloned().collect();
    names.sort();

    let mut builder = PmxBuilder::new(key, provenance, options.alignment);
    for name in &names {
        let info = content
            .get_tensor_info(name)
            .ok_or_else(|| RepackCacheError::Source(format!("missing GGUF tensor '{name}'")))?;
        let data = content
            .read_tensor_data(&mut file, name)
            .map_err(|e| RepackCacheError::Source(format!("reading GGUF tensor '{name}': {e}")))?;
        let shape: Vec<usize> = info
            .dimensions
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let is_ssm = is_ssm_a_matrix_name(name);
        let pmx_dt = match info.dtype {
            pmetal_gguf::GgmlType::F32 => PmxDtype::F32,
            pmetal_gguf::GgmlType::F16 => PmxDtype::F16,
            pmetal_gguf::GgmlType::Bf16 => PmxDtype::Bf16,
            _ => PmxDtype::PassthroughGguf,
        };
        let region = if is_ssm {
            ComputeRegion::Cpu
        } else {
            ComputeRegion::Gpu
        };
        let layout = if pmx_dt == PmxDtype::PassthroughGguf {
            "gguf_super".to_owned()
        } else {
            "rowmajor".to_owned()
        };
        let mut flags = 0u32;
        if is_ssm {
            flags |= PmxTensorFlags::SSM_A_MATRIX;
        }
        if name.contains("_exps.") {
            flags |= PmxTensorFlags::EXPERT_WEIGHT;
        }
        builder.add_tensor(PmxTensorInput {
            name: name.clone(),
            layer_index: None,
            dtype: pmx_dt,
            shape,
            compute_region: region,
            residency: default_residency_for(name),
            flags,
            weights: &data,
            scales: None,
            scale_dtype: None,
            biases: None,
            awq_scales: None,
            group_size: None,
            symmetric: false,
            layout,
        })?;
    }

    // Ensure `Read` / `Seek` stay used cleanly across Unix and non-Unix builds.
    let _ = file.seek(SeekFrom::Start(0));
    let mut probe = [0u8; 4];
    let _ = file.read(&mut probe);

    builder.write_atomic(&target_path)?;
    Ok((MappedPmx::open(&target_path)?, false))
}

fn default_residency_for(name: &str) -> TensorResidency {
    let lower = name.to_ascii_lowercase();
    if lower.contains("embed_tokens")
        || lower.contains("lm_head")
        || lower.contains("norm")
        || lower.contains("router")
        || lower.contains("gate.weight") && !lower.contains("gate_proj")
    {
        TensorResidency::Hot
    } else if lower.contains(".experts.") {
        TensorResidency::Cold
    } else {
        TensorResidency::Warm
    }
}

fn safetensors_float_dtype(dt: safetensors::Dtype) -> Option<(PmxDtype, usize)> {
    match dt {
        safetensors::Dtype::F32 => Some((PmxDtype::F32, 4)),
        safetensors::Dtype::F16 => Some((PmxDtype::F16, 2)),
        safetensors::Dtype::BF16 => Some((PmxDtype::Bf16, 2)),
        _ => None,
    }
}

fn safetensors_dtype_to_pmx(dt: safetensors::Dtype) -> Option<PmxDtype> {
    match dt {
        safetensors::Dtype::F32 => Some(PmxDtype::F32),
        safetensors::Dtype::F16 => Some(PmxDtype::F16),
        safetensors::Dtype::BF16 => Some(PmxDtype::Bf16),
        safetensors::Dtype::F8_E4M3 => Some(PmxDtype::Fp8E4M3),
        _ => None,
    }
}

fn sample_offsets(len: u64) -> Vec<(u64, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let w = SAMPLE_WINDOW_BYTES as u64;
    if len <= 5 * w {
        return vec![(0, len as usize)];
    }
    let last = len - w;
    let mut offs = vec![0u64, len / 4, len / 2, (len / 4) * 3, last];
    offs.sort_unstable();
    offs.dedup();
    offs.into_iter().map(|o| (o, SAMPLE_WINDOW_BYTES)).collect()
}

fn check_blob_span(
    name: &str,
    offset: u64,
    length: u64,
    blob_len: u64,
) -> Result<(), RepackCacheError> {
    let end = offset.checked_add(length).ok_or_else(|| {
        RepackCacheError::Integrity(format!("tensor '{name}' byte range overflow"))
    })?;
    if end > blob_len {
        return Err(RepackCacheError::Integrity(format!(
            "tensor '{name}' span [{offset}..{end}) exceeds blob_len {blob_len}"
        )));
    }
    Ok(())
}

#[inline]
const fn checked_align_up(n: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    match n.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

fn pad_vec_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(&buf[off..off + 4]);
    u32::from_le_bytes(arr)
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&buf[off..off + 8]);
    u64::from_le_bytes(arr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    fn sample_key() -> RepackCacheKey {
        RepackCacheKey {
            source_sha256: "a".repeat(64),
            chip_arch: "apple_m5_max".to_owned(),
            quant_spec: "q4_g64_bf16".to_owned(),
            mlx_passthrough: false,
            fuse_qkv: true,
            fuse_gate_up: true,
            awq_folded: true,
        }
    }

    fn sample_source() -> SourceProvenance {
        SourceProvenance {
            format: "safetensors".to_owned(),
            sha256: "a".repeat(64),
            source_files: vec![("model.safetensors".to_owned(), 4096)],
        }
    }

    #[test]
    fn canonical_quant_spec_defaults_and_e4m3_restriction() {
        let spec = CanonicalQuantSpec::default();
        assert_eq!(spec.default_group_size(PmxDtype::Q2), Some(32));
        assert_eq!(spec.default_group_size(PmxDtype::Q3), Some(32));
        assert_eq!(spec.default_group_size(PmxDtype::Q4), Some(64));
        assert_eq!(spec.default_group_size(PmxDtype::Q5), Some(64));
        assert_eq!(spec.default_group_size(PmxDtype::Q6), Some(64));
        assert_eq!(spec.default_group_size(PmxDtype::Q8), Some(128));
        assert_eq!(spec.default_group_size(PmxDtype::MxFp4), Some(32));
        assert_eq!(spec.default_group_size(PmxDtype::NvFp4), Some(16));

        // e4m3 scale permitted on Q8, rejected on Q4.
        assert!(
            spec.validate_tensor("w8", PmxDtype::Q8, Some(128), Some(ScaleDtype::E4M3))
                .is_ok()
        );
        assert!(matches!(
            spec.validate_tensor("w4", PmxDtype::Q4, Some(64), Some(ScaleDtype::E4M3)),
            Err(RepackCacheError::InvalidQuantSpec { .. })
        ));
        // Invalid group size rejected.
        assert!(matches!(
            spec.validate_tensor("w4", PmxDtype::Q4, Some(48), Some(ScaleDtype::Bf16)),
            Err(RepackCacheError::InvalidQuantSpec { .. })
        ));
    }

    #[test]
    fn ssm_a_matrix_guard_enforces_f32_and_cpu_at_build_and_load() {
        assert!(is_ssm_a_matrix_name("model.layers.0.linear_attn.A_log"));
        assert!(is_ssm_a_matrix_name("model.layers.2.mamba.A_log"));
        assert!(is_ssm_a_matrix_name("blk.4.ssm_a"));
        assert!(!is_ssm_a_matrix_name(
            "model.layers.0.self_attn.q_proj.weight"
        ));

        // Rejects F16 or quantized SSM A_log.
        let mut b = PmxBuilder::new(sample_key(), sample_source(), RegionAlignment::apple_16k());
        let err_f16 = b
            .add_tensor(PmxTensorInput {
                name: "model.layers.0.linear_attn.A_log".to_owned(),
                layer_index: Some(0),
                dtype: PmxDtype::F16,
                shape: vec![16],
                compute_region: ComputeRegion::Cpu,
                residency: TensorResidency::Hot,
                flags: PmxTensorFlags::SSM_A_MATRIX,
                weights: &[0u8; 32],
                scales: None,
                scale_dtype: None,
                biases: None,
                awq_scales: None,
                group_size: None,
                symmetric: false,
                layout: "rowmajor".to_owned(),
            })
            .unwrap_err();
        assert!(matches!(
            err_f16,
            RepackCacheError::InvalidSsmAMatrix { .. }
        ));

        // Rejects GPU placement even when F32!
        let err_gpu = b
            .add_tensor(PmxTensorInput {
                name: "model.layers.0.linear_attn.A_log".to_owned(),
                layer_index: Some(0),
                dtype: PmxDtype::F32,
                shape: vec![16],
                compute_region: ComputeRegion::Gpu,
                residency: TensorResidency::Hot,
                flags: 0,
                weights: &[0u8; 64],
                scales: None,
                scale_dtype: None,
                biases: None,
                awq_scales: None,
                group_size: None,
                symmetric: false,
                layout: "rowmajor".to_owned(),
            })
            .unwrap_err();
        assert!(matches!(
            err_gpu,
            RepackCacheError::InvalidSsmAMatrix { .. }
        ));

        // Accepts F32 + Cpu cleanly.
        b.add_tensor(PmxTensorInput {
            name: "model.layers.0.linear_attn.A_log".to_owned(),
            layer_index: Some(0),
            dtype: PmxDtype::F32,
            shape: vec![16],
            compute_region: ComputeRegion::Cpu,
            residency: TensorResidency::Hot,
            flags: PmxTensorFlags::SSM_A_MATRIX,
            weights: &[0u8; 64],
            scales: None,
            scale_dtype: None,
            biases: None,
            awq_scales: None,
            group_size: None,
            symmetric: false,
            layout: "rowmajor".to_owned(),
        })
        .expect("f32 + cpu SSM_A_MATRIX passes");
    }

    #[test]
    fn pmx_64k_alignment_zero_copy_mmap_layer_order_awq_fusion_and_tamper_detection() {
        let dir = tempfile::tempdir().unwrap();
        let out_path = sample_key().cache_path_in(dir.path());
        assert!(out_path.to_string_lossy().ends_with(".apple_m5_max.pmx"));

        let mut builder = PmxBuilder::new(
            sample_key(),
            sample_source(),
            RegionAlignment::universal_64k(),
        );

        // Add tensors intentionally out-of-order to verify canonical layer-ordered sorting.
        let lm_head = vec![0x77u8; 1024];
        let embed = vec![0x11u8; 2048];
        let mut w_awq = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let awq_scales = [0.5f32, 2.0, 0.25, 4.0];
        fold_awq_scales_f32(&mut w_awq, 2, 4, &awq_scales).unwrap();
        assert_eq!(w_awq, vec![0.5, 4.0, 0.75, 16.0, 2.5, 12.0, 1.75, 32.0]);
        let w_awq_bytes: Vec<u8> = w_awq.iter().flat_map(|f| f.to_le_bytes()).collect();
        let awq_scale_bytes: Vec<u8> = awq_scales.iter().flat_map(|f| f.to_le_bytes()).collect();

        builder
            .add_tensor(PmxTensorInput {
                name: "lm_head.weight".to_owned(),
                layer_index: None,
                dtype: PmxDtype::Bf16,
                shape: vec![32, 16],
                compute_region: ComputeRegion::Gpu,
                residency: TensorResidency::Hot,
                flags: 0,
                weights: &lm_head,
                scales: None,
                scale_dtype: None,
                biases: None,
                awq_scales: None,
                group_size: None,
                symmetric: false,
                layout: "rowmajor".to_owned(),
            })
            .unwrap();
        builder
            .add_tensor(PmxTensorInput {
                name: "model.layers.1.mlp.experts.0.down_proj.weight".to_owned(),
                layer_index: Some(1),
                dtype: PmxDtype::Q4,
                shape: vec![64, 64],
                compute_region: ComputeRegion::Gpu,
                residency: TensorResidency::Cold,
                flags: PmxTensorFlags::EXPERT_WEIGHT,
                weights: &[0x44u8; 2048],
                scales: Some(&[0x3Cu8; 128]),
                scale_dtype: Some(ScaleDtype::Bf16),
                biases: Some(&[0x00u8; 128]),
                awq_scales: None,
                group_size: None, // should auto-populate canonical q4=64!
                symmetric: false,
                layout: "metal_lane_strided_q4".to_owned(),
            })
            .unwrap();
        builder
            .add_tensor(PmxTensorInput {
                name: "model.layers.0.self_attn.qkv_proj.weight".to_owned(),
                layer_index: Some(0),
                dtype: PmxDtype::F32,
                shape: vec![2, 4],
                compute_region: ComputeRegion::Gpu,
                residency: TensorResidency::Warm,
                flags: PmxTensorFlags::QKV_FUSED | PmxTensorFlags::AWQ_FOLDED,
                weights: &w_awq_bytes,
                scales: None,
                scale_dtype: None,
                biases: None,
                awq_scales: Some(&awq_scale_bytes),
                group_size: None,
                symmetric: false,
                layout: "rowmajor".to_owned(),
            })
            .unwrap();
        builder.add_fusion(FusionDescriptor::AwqScaleFold {
            tensor_name: "model.layers.0.self_attn.qkv_proj.weight".to_owned(),
            in_channels: 4,
            audit_scales_stored: true,
        });
        builder
            .add_tensor(PmxTensorInput {
                name: "model.embed_tokens.weight".to_owned(),
                layer_index: None,
                dtype: PmxDtype::Bf16,
                shape: vec![64, 16],
                compute_region: ComputeRegion::Gpu,
                residency: TensorResidency::Hot,
                flags: 0,
                weights: &embed,
                scales: None,
                scale_dtype: None,
                biases: None,
                awq_scales: None,
                group_size: None,
                symmetric: false,
                layout: "rowmajor".to_owned(),
            })
            .unwrap();

        let header = builder.write_atomic(&out_path).unwrap();
        assert_eq!(header.blob_alignment, PMX_ALIGN_64K as u32);
        assert_eq!(header.blob_offset % PMX_ALIGN_64K as u64, 0);
        assert_ne!(header.flags & PmxHeaderFlags::PAGE_ALIGNED_64K, 0);
        assert_ne!(header.flags & PmxHeaderFlags::HAS_MOE, 0);
        assert_ne!(header.flags & PmxHeaderFlags::AWQ_FOLDED, 0);

        let mut mapped = MappedPmx::open(&out_path).unwrap();
        mapped.verify_blob_sha256().unwrap();

        // Layer ordering: embed_tokens -> layer 0 -> layer 1 -> lm_head.
        let names: Vec<&str> = mapped
            .manifest()
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "model.embed_tokens.weight",
                "model.layers.0.self_attn.qkv_proj.weight",
                "model.layers.1.mlp.experts.0.down_proj.weight",
                "lm_head.weight",
            ]
        );
        assert_eq!(
            mapped
                .tensor_entry("model.layers.1.mlp.experts.0.down_proj.weight")
                .unwrap()
                .group_size,
            Some(64)
        );
        for name in &names {
            assert!(
                mapped.tensor_is_zero_copy_eligible(name),
                "GPU tensor {name} must satisfy 64 KiB zero-copy alignment"
            );
        }
        assert_eq!(
            mapped.tensor_bytes("model.embed_tokens.weight").unwrap(),
            embed.as_slice()
        );
        assert_eq!(
            mapped
                .tensor_awq_scales_bytes("model.layers.0.self_attn.qkv_proj.weight")
                .unwrap(),
            awq_scale_bytes.as_slice()
        );
        assert_eq!(mapped.advise_all_layers_ordered(), 2);
        assert!(mapped.advise_prefill_to_decode_warmup(1) >= 2);
        let _pinned = mapped.lock_hot_tensors();
        drop(mapped);

        // Tamper 1 byte in weights blob -> verify_blob_sha256 rejects!
        let mut raw = fs::read(&out_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&out_path, &raw).unwrap();
        let reopened = MappedPmx::open(&out_path).unwrap();
        assert!(matches!(
            reopened.verify_blob_sha256(),
            Err(RepackCacheError::Integrity(_))
        ));
    }

    #[test]
    fn mlx_passthrough_bit_exact_transplant_and_safetensors_qkv_gate_up_fusion() {
        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("model.safetensors");
        let cache_dir = dir.path().join("repacked");

        // Build a synthetic safetensors checkpoint containing:
        // - float Q/K/V and Gate/Up projections (for convert-time fusion)
        // - an MLX pre-quantized 4-bit triplet (weight u32 + scales bf16 + biases bf16)
        // - an SSM A_log f32 matrix (must land in Cpu + F32)
        let q_bytes = vec![0x01u8; 8 * 16]; // [4, 16] F16 -> 128 B
        let k_bytes = vec![0x02u8; 4 * 16]; // [2, 16] F16 -> 64 B
        let v_bytes = vec![0x03u8; 4 * 16]; // [2, 16] F16 -> 64 B
        let g_bytes = vec![0x04u8; 8 * 16];
        let u_bytes = vec![0x05u8; 8 * 16];
        let mlx_packed: Vec<u8> = (0..256).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let mlx_scales: Vec<u8> = (0..32).map(|i| ((i * 11 + 5) & 0xff) as u8).collect();
        let mlx_biases: Vec<u8> = (0..32).map(|i| ((i * 29 + 3) & 0xff) as u8).collect();
        let a_log: Vec<u8> = [0.5f32, 1.0, 1.5, 2.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        let tensors = vec![
            (
                "model.layers.0.self_attn.q_proj.weight",
                TensorView::new(safetensors::Dtype::F16, vec![4, 16], &q_bytes).unwrap(),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                TensorView::new(safetensors::Dtype::F16, vec![2, 16], &k_bytes).unwrap(),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                TensorView::new(safetensors::Dtype::F16, vec![2, 16], &v_bytes).unwrap(),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                TensorView::new(safetensors::Dtype::F16, vec![4, 16], &g_bytes).unwrap(),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                TensorView::new(safetensors::Dtype::F16, vec![4, 16], &u_bytes).unwrap(),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                TensorView::new(safetensors::Dtype::U32, vec![8, 8], &mlx_packed).unwrap(),
            ),
            (
                "model.layers.0.mlp.down_proj.scales",
                TensorView::new(safetensors::Dtype::BF16, vec![8, 2], &mlx_scales).unwrap(),
            ),
            (
                "model.layers.0.mlp.down_proj.biases",
                TensorView::new(safetensors::Dtype::BF16, vec![8, 2], &mlx_biases).unwrap(),
            ),
            (
                "model.layers.0.linear_attn.A_log",
                TensorView::new(safetensors::Dtype::F32, vec![4], &a_log).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(tensors, None, &st_path).unwrap();

        let opts = RepackOptions {
            chip_arch: "apple_m4_max".to_owned(),
            quant_spec: "mlx_q4_fused".to_owned(),
            alignment: RegionAlignment::apple_16k(),
            mlx_passthrough: true,
            fuse_qkv: true,
            fuse_gate_up: true,
            default_mlx_group_size: 64,
            default_mlx_bits: 4,
        };

        let (mapped, hit1) = open_or_repack_safetensors(&st_path, &cache_dir, &opts).unwrap();
        assert!(!hit1, "first open builds .pmx cache");
        assert_eq!(mapped.header().blob_alignment, PMX_ALIGN_16K as u32);
        assert_ne!(mapped.header().flags & PmxHeaderFlags::MLX_PASSTHROUGH, 0);
        assert_ne!(mapped.header().flags & PmxHeaderFlags::QKV_FUSED, 0);
        assert_ne!(mapped.header().flags & PmxHeaderFlags::GATE_UP_FUSED, 0);

        // Verify QKV fused bytes + Gate+Up fused bytes.
        let qkv = mapped
            .tensor_bytes("model.layers.0.self_attn.qkv_proj.weight")
            .unwrap();
        assert_eq!(qkv.len(), q_bytes.len() + k_bytes.len() + v_bytes.len());
        assert_eq!(&qkv[..q_bytes.len()], q_bytes.as_slice());
        assert_eq!(
            &qkv[q_bytes.len()..q_bytes.len() + k_bytes.len()],
            k_bytes.as_slice()
        );
        assert_eq!(&qkv[q_bytes.len() + k_bytes.len()..], v_bytes.as_slice());

        let gate_up = mapped
            .tensor_bytes("model.layers.0.mlp.gate_up_proj.weight")
            .unwrap();
        assert_eq!(gate_up.len(), g_bytes.len() + u_bytes.len());

        // Verify MLX passthrough is 100% bit-exact byte-for-byte!
        assert_eq!(
            mapped
                .tensor_bytes("model.layers.0.mlp.down_proj.weight")
                .unwrap(),
            mlx_packed.as_slice()
        );
        assert_eq!(
            mapped
                .tensor_scales_bytes("model.layers.0.mlp.down_proj.weight")
                .unwrap(),
            mlx_scales.as_slice()
        );
        assert_eq!(
            mapped
                .tensor_biases_bytes("model.layers.0.mlp.down_proj.weight")
                .unwrap(),
            mlx_biases.as_slice()
        );

        // Verify SSM A_log landed in Cpu + F32 with SSM_A_MATRIX flag.
        let ssm_entry = mapped
            .tensor_entry("model.layers.0.linear_attn.A_log")
            .unwrap();
        assert_eq!(ssm_entry.dtype, PmxDtype::F32);
        assert_eq!(ssm_entry.compute_region, ComputeRegion::Cpu);
        assert_ne!(ssm_entry.flags & PmxTensorFlags::SSM_A_MATRIX, 0);

        // Second open must hit the existing `.pmx` cache immediately.
        let (_mapped2, hit2) = open_or_repack_safetensors(&st_path, &cache_dir, &opts).unwrap();
        assert!(hit2, "second open must hit content-addressed .pmx cache");

        // Verify eligibility rejects row-permuted and virtual stacked/split tensors.
        assert!(matches!(
            MlxPassthroughEligibility {
                row_permuted: true,
                virtual_stacked_or_split: false
            }
            .check("q_proj"),
            Err(RepackCacheError::MlxPassthroughIneligible { .. })
        ));
        assert!(matches!(
            MlxPassthroughEligibility {
                row_permuted: false,
                virtual_stacked_or_split: true
            }
            .check("qkv_proj"),
            Err(RepackCacheError::MlxPassthroughIneligible { .. })
        ));
    }

    #[test]
    fn open_or_repack_gguf_preserves_blocks_and_enforces_ssm_guard() {
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("tiny.gguf");
        let cache_dir = dir.path().join("repacked");

        let weights: Vec<f32> = (0..128).map(|i| (i as f32 * 0.05).sin()).collect();
        let q8_bytes =
            pmetal_gguf::quantize::quantize_tensor(&weights, pmetal_gguf::GgmlType::Q8_0, 64, None)
                .unwrap();
        let ssm_a_bytes: Vec<u8> = [0.25f32, 0.5, 0.75, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        let mut gb = pmetal_gguf::GgufBuilder::with_model("mamba", "tiny-gguf");
        gb.add_raw_tensor(
            "blk.0.ffn_up.weight",
            vec![2, 64],
            pmetal_gguf::GgmlType::Q8_0,
            q8_bytes.clone(),
        );
        gb.add_raw_tensor(
            "blk.0.ssm_a",
            vec![4],
            pmetal_gguf::GgmlType::F32,
            ssm_a_bytes.clone(),
        );
        let raw_gguf = gb.build_to_bytes().unwrap();
        fs::write(&gguf_path, raw_gguf).unwrap();

        let opts = RepackOptions {
            chip_arch: "apple_m5_max".to_owned(),
            alignment: RegionAlignment::apple_16k(),
            ..RepackOptions::default()
        };
        let (mapped, hit1) = open_or_repack_gguf(&gguf_path, &cache_dir, &opts).unwrap();
        assert!(!hit1);
        assert_ne!(mapped.header().flags & PmxHeaderFlags::PASSTHROUGH_GGUF, 0);
        assert_eq!(
            mapped.tensor_bytes("blk.0.ffn_up.weight").unwrap(),
            q8_bytes.as_slice()
        );
        assert!(mapped.tensor_is_zero_copy_eligible("blk.0.ffn_up.weight"));
        let ssm = mapped.tensor_entry("blk.0.ssm_a").unwrap();
        assert_eq!(ssm.dtype, PmxDtype::F32);
        assert_eq!(ssm.compute_region, ComputeRegion::Cpu);
        assert_eq!(
            mapped.tensor_bytes("blk.0.ssm_a").unwrap(),
            ssm_a_bytes.as_slice()
        );

        // Second open hits cache immediately.
        let (_, hit2) = open_or_repack_gguf(&gguf_path, &cache_dir, &opts).unwrap();
        assert!(hit2);
    }
}
