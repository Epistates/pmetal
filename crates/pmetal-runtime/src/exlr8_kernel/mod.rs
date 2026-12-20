//! EXLR8 v2/v4 Trellis Quantization codebook/bit-pack decoder, exact CPU
//! reference, Viterbi trellis encoder, SHA-256 payload digest, and fused
//! Metal dequantization / GEMV kernels.
//!
//! ## Format Overview
//!
//! EXLR8 encodes each weight matrix `[out_features, in_features]` into fixed
//! 16-weight trellis tiles (`EXLR8_TILE_SIZE = 16`) grouped along `in_features`
//! by `group_size` (a positive multiple of 16):
//!
//! - **EXLR8 v2 (`bits = 2`)**: 1 `u32` word per 16-weight tile (LSB-first
//!   2-bit symbols `s_j in 0..4`). A 4-bit shift-register state (`0..16`,
//!   reset to `0` at each tile boundary) indexes a 64-entry codebook via
//!   `idx = ((state & 0xF) << 2) | s_j` with transition `state = idx & 0xF`.
//! - **EXLR8 v4 (`bits = 4`)**: 2 `u32` words per 16-weight tile (LSB-first
//!   4-bit symbols `s_j in 0..16`). A 4-bit shift-register state (`0..16`,
//!   reset to `0` at each tile boundary) indexes a 256-entry codebook via
//!   `idx = ((state & 0xF) << 4) | s_j` with transition `state = s_j`.
//!
//! Each decoded weight is `codebook[idx] * scales[row, col / group_size]`.
//! Resetting state at tile boundaries makes every 16-weight tile independently
//! decodable across Apple Silicon Metal SIMD lanes while preserving intra-tile
//! trellis coding gain.
//!
//! All Metal launches use [`MetalKernel`](crate::MetalKernel)'s process-wide
//! cached handle fast-path (`OnceLock<MetalKernel>`) so repeated dispatches
//! incur zero shader lookup or heap argument allocation overhead.

mod codebook;
mod metal;
#[cfg(test)]
mod tests;

pub use codebook::{
    default_codebook, default_codebook_v2, default_codebook_v4, exlr8_dequant_cpu,
    exlr8_dequant_cpu_f64, exlr8_gemv_cpu, exlr8_gemv_cpu_f64, exlr8_payload_sha256,
    exlr8_quantize_cpu,
};
pub use metal::{exlr8_dequant, exlr8_gemv, exlr8_matmul};

use crate::error::{RuntimeError, RuntimeResult};

/// Number of scalar weights decoded per independent trellis tile.
pub const EXLR8_TILE_SIZE: usize = 16;

/// Number of codebook entries for EXLR8 v2 (`16 states × 4 symbols`).
pub const EXLR8_V2_CODEBOOK_LEN: usize = 64;

/// Number of codebook entries for EXLR8 v4 (`16 states × 16 symbols`).
pub const EXLR8_V4_CODEBOOK_LEN: usize = 256;

/// Batch-row threshold below which [`exlr8_matmul`] dispatches the fused
/// register-dequantizing GEMV kernel rather than materializing dense weights.
pub const EXLR8_FUSED_GEMV_MAX_M: usize = 32;

/// EXLR8 trellis quantization format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Exlr8Version {
    /// 2-bit trellis quantization (16 symbols / `u32` word, 64-entry codebook).
    V2 = 2,
    /// 4-bit trellis quantization (8 symbols / `u32` word, 256-entry codebook).
    V4 = 4,
}

impl Exlr8Version {
    /// Parse a numeric version tag (`2` or `4`).
    pub fn from_u8(version: u8) -> RuntimeResult<Self> {
        match version {
            2 => Ok(Self::V2),
            4 => Ok(Self::V4),
            other => Err(RuntimeError::CxxException(format!(
                "unsupported EXLR8 version {other} (supported versions: 2, 4)"
            ))),
        }
    }

    /// Parse a version string (`"2"`, `"v2"`, `"4"`, `"v4"`).
    pub fn parse_tag(tag: &str) -> RuntimeResult<Self> {
        match tag.trim().to_ascii_lowercase().as_str() {
            "2" | "v2" | "exlr8_v2" | "exlr8-v2" => Ok(Self::V2),
            "4" | "v4" | "exlr8_v4" | "exlr8-v4" => Ok(Self::V4),
            other => Err(RuntimeError::CxxException(format!(
                "unsupported EXLR8 version tag {other:?} (supported: \"2\", \"v2\", \"4\", \"v4\")"
            ))),
        }
    }

    /// Numeric wire version (`2` or `4`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Bits per quantized weight (`2` or `4`).
    pub const fn bits(self) -> usize {
        match self {
            Self::V2 => 2,
            Self::V4 => 4,
        }
    }

    /// Required codebook length (`64` for v2, `256` for v4).
    pub const fn codebook_len(self) -> usize {
        match self {
            Self::V2 => EXLR8_V2_CODEBOOK_LEN,
            Self::V4 => EXLR8_V4_CODEBOOK_LEN,
        }
    }

    /// Number of `u32` words packed per 16-weight trellis tile (`1` for v2, `2` for v4).
    pub const fn words_per_tile(self) -> usize {
        match self {
            Self::V2 => 1,
            Self::V4 => 2,
        }
    }

    /// Number of symbols per transition (`4` for v2, `16` for v4).
    pub const fn symbols_per_state(self) -> usize {
        match self {
            Self::V2 => 4,
            Self::V4 => 16,
        }
    }

    /// Expected `words_per_row` for `in_features` (must be a multiple of [`EXLR8_TILE_SIZE`]).
    pub fn expected_words_per_row(self, in_features: usize) -> RuntimeResult<usize> {
        if in_features == 0 || !in_features.is_multiple_of(EXLR8_TILE_SIZE) {
            return Err(RuntimeError::CxxException(format!(
                "EXLR8 in_features ({in_features}) must be a positive multiple of {EXLR8_TILE_SIZE}"
            )));
        }
        Ok((in_features / EXLR8_TILE_SIZE) * self.words_per_tile())
    }
}
