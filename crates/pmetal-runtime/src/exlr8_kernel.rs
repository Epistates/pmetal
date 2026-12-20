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
//! All Metal launches use [`MetalKernel`]'s process-wide cached handle fast-path
//! (`OnceLock<MetalKernel>`) so repeated dispatches incur zero shader lookup or
//! heap argument allocation overhead.

use crate::compat::Dtype;
use crate::error::{RuntimeError, RuntimeResult};
use crate::{InlineArray, MetalKernel, TemplateArg};
use std::sync::OnceLock;

/// Number of scalar weights decoded per independent trellis tile.
pub const EXLR8_TILE_SIZE: usize = 16;

/// Number of codebook entries for EXLR8 v2 (`16 states × 4 symbols`).
pub const EXLR8_V2_CODEBOOK_LEN: usize = 64;

/// Number of codebook entries for EXLR8 v4 (`16 states × 16 symbols`).
pub const EXLR8_V4_CODEBOOK_LEN: usize = 256;

/// Maximum batch rows dispatched directly through the fused GEMV kernel grid Z.
const MAX_DIRECT_GEMV_BATCH: i32 = 32_768;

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

/// Deterministic canonical EXLR8 v2 64-entry trellis codebook (symmetric,
/// unit-max bounded, zero-mean Gaussian-shaped levels with per-state phase
/// dithering so every transition is distinct).
pub fn default_codebook_v2() -> Vec<f32> {
    let mut table = Vec::with_capacity(EXLR8_V2_CODEBOOK_LEN);
    // 4 base levels spread cleanly across [-1, 1], with deterministic per-state
    // trellis offset so all 64 (state, symbol) entries are distinct & asymmetric.
    const BASE: [f64; 4] = [-0.94, -0.31, 0.31, 0.94];
    for state in 0..16usize {
        let state_offset = ((state as f64) - 7.5) * 0.0075;
        for (sym, &base) in BASE.iter().enumerate() {
            let phase = if ((state ^ sym) & 1) == 0 {
                0.012
            } else {
                -0.009
            };
            let val = (base + state_offset + phase).clamp(-1.0, 1.0);
            table.push(val as f32);
        }
    }
    table
}

/// Deterministic canonical EXLR8 v4 256-entry trellis codebook (symmetric,
/// unit-max bounded, 16-level per state with trellis phase dithering).
pub fn default_codebook_v4() -> Vec<f32> {
    let mut table = Vec::with_capacity(EXLR8_V4_CODEBOOK_LEN);
    // 16 quasi-Gaussian levels spanning [-1, 1].
    const BASE: [f64; 16] = [
        -0.985, -0.820, -0.675, -0.545, -0.425, -0.315, -0.205, -0.095, 0.095, 0.205, 0.315, 0.425,
        0.545, 0.675, 0.820, 0.985,
    ];
    for state in 0..16usize {
        let state_offset = ((state as f64) - 7.5) * 0.0018;
        for (sym, &base) in BASE.iter().enumerate() {
            let dither = (((state * 5 + sym * 3) % 7) as f64 - 3.0) * 0.0012;
            let val = (base + state_offset + dither).clamp(-1.0, 1.0);
            table.push(val as f32);
        }
    }
    table
}

/// Return the canonical default codebook for `version`.
pub fn default_codebook(version: Exlr8Version) -> Vec<f32> {
    match version {
        Exlr8Version::V2 => default_codebook_v2(),
        Exlr8Version::V4 => default_codebook_v4(),
    }
}

/// Compute a deterministic SHA-256 hex digest over EXLR8 layer metadata and
/// raw tensor bytes (used by `pmetal-models::exlr8` for fail-closed integrity
/// verification on load).
#[allow(clippy::too_many_arguments)]
pub fn exlr8_payload_sha256(
    version: Exlr8Version,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    packed_le_bytes: &[u8],
    scales_le_bytes: &[u8],
    codebook_le_bytes: &[u8],
    bias_le_bytes: Option<&[u8]>,
) -> String {
    use sha2::Digest as _;
    let mut hasher = sha2::Sha256::new();
    hasher.update(b"PMETAL-EXLR8-V1\0");
    hasher.update([version.as_u8()]);
    hasher.update((out_features as u64).to_le_bytes());
    hasher.update((in_features as u64).to_le_bytes());
    hasher.update((group_size as u64).to_le_bytes());
    hasher.update((packed_le_bytes.len() as u64).to_le_bytes());
    hasher.update(packed_le_bytes);
    hasher.update((scales_le_bytes.len() as u64).to_le_bytes());
    hasher.update(scales_le_bytes);
    hasher.update((codebook_le_bytes.len() as u64).to_le_bytes());
    hasher.update(codebook_le_bytes);
    match bias_le_bytes {
        Some(bias) => {
            hasher.update([1u8]);
            hasher.update((bias.len() as u64).to_le_bytes());
            hasher.update(bias);
        }
        None => {
            hasher.update([0u8]);
        }
    }
    let digest = hasher.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0F) as usize] as char);
    }
    out
}

// ============================================================================
// Validation helpers
// ============================================================================

fn validate_group_size(group_size: usize, in_features: usize) -> RuntimeResult<()> {
    if group_size == 0 || !group_size.is_multiple_of(EXLR8_TILE_SIZE) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 group_size ({group_size}) must be a positive multiple of {EXLR8_TILE_SIZE}"
        )));
    }
    if in_features > 0 && !in_features.is_multiple_of(group_size) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 in_features ({in_features}) must be a multiple of group_size ({group_size})"
        )));
    }
    Ok(())
}

fn validate_cpu_inputs(
    version: Exlr8Version,
    packed_len: usize,
    scales_len: usize,
    codebook_len: usize,
    rows: usize,
    in_features: usize,
    group_size: usize,
) -> RuntimeResult<(usize, usize)> {
    validate_group_size(group_size, in_features)?;
    if codebook_len != version.codebook_len() {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 v{} codebook length mismatch: expected {}, got {codebook_len}",
            version.as_u8(),
            version.codebook_len()
        )));
    }
    if rows == 0 || in_features == 0 {
        if packed_len != 0 || scales_len != 0 {
            return Err(RuntimeError::CxxException(format!(
                "EXLR8 empty matrix [{rows}, {in_features}] must have empty packed/scales buffers"
            )));
        }
        return Ok((0, 0));
    }
    let words_per_row = version.expected_words_per_row(in_features)?;
    let expected_packed = rows.checked_mul(words_per_row).ok_or_else(|| {
        RuntimeError::CxxException("EXLR8 packed buffer size overflow".to_string())
    })?;
    if packed_len != expected_packed {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 packed length mismatch: expected {expected_packed} words for [{rows}, {in_features}], got {packed_len}"
        )));
    }
    let groups_per_row = in_features / group_size;
    let expected_scales = rows.checked_mul(groups_per_row).ok_or_else(|| {
        RuntimeError::CxxException("EXLR8 scales buffer size overflow".to_string())
    })?;
    if scales_len != expected_scales {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 scales length mismatch: expected {expected_scales} for [{rows}, {groups_per_row}], got {scales_len}"
        )));
    }
    Ok((words_per_row, groups_per_row))
}

// ============================================================================
// Exact CPU Reference & Viterbi Trellis Encoder
// ============================================================================

/// Exact FP64 host reference for EXLR8 v2/v4 trellis dequantization.
pub fn exlr8_dequant_cpu_f64(
    version: Exlr8Version,
    packed: &[u32],
    scales: &[f64],
    codebook: &[f64],
    rows: usize,
    in_features: usize,
    group_size: usize,
) -> RuntimeResult<Vec<f64>> {
    let (words_per_row, groups_per_row) = validate_cpu_inputs(
        version,
        packed.len(),
        scales.len(),
        codebook.len(),
        rows,
        in_features,
        group_size,
    )?;
    if rows == 0 || in_features == 0 {
        return Ok(Vec::new());
    }
    let tiles_per_row = in_features / EXLR8_TILE_SIZE;
    let mut out = vec![0.0f64; rows * in_features];

    for r in 0..rows {
        let packed_row = &packed[r * words_per_row..(r + 1) * words_per_row];
        let scales_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let out_row = &mut out[r * in_features..(r + 1) * in_features];

        for tile in 0..tiles_per_row {
            let base_col = tile * EXLR8_TILE_SIZE;
            let scale = scales_row[base_col / group_size];
            let mut state = 0usize;

            match version {
                Exlr8Version::V2 => {
                    let word = packed_row[tile];
                    for j in 0..EXLR8_TILE_SIZE {
                        let sym = ((word >> (2 * j)) & 0x3) as usize;
                        let idx = ((state & 0xF) << 2) | sym;
                        state = idx & 0xF;
                        out_row[base_col + j] = codebook[idx] * scale;
                    }
                }
                Exlr8Version::V4 => {
                    let w0 = packed_row[tile * 2];
                    let w1 = packed_row[tile * 2 + 1];
                    for j in 0..8usize {
                        let sym = ((w0 >> (4 * j)) & 0xF) as usize;
                        let idx = ((state & 0xF) << 4) | sym;
                        state = sym;
                        out_row[base_col + j] = codebook[idx] * scale;
                    }
                    for j in 0..8usize {
                        let sym = ((w1 >> (4 * j)) & 0xF) as usize;
                        let idx = ((state & 0xF) << 4) | sym;
                        state = sym;
                        out_row[base_col + 8 + j] = codebook[idx] * scale;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Exact FP32 host reference for EXLR8 v2/v4 trellis dequantization.
pub fn exlr8_dequant_cpu(
    version: Exlr8Version,
    packed: &[u32],
    scales: &[f32],
    codebook: &[f32],
    rows: usize,
    in_features: usize,
    group_size: usize,
) -> RuntimeResult<Vec<f32>> {
    let scales_f64: Vec<f64> = scales.iter().map(|&v| f64::from(v)).collect();
    let cb_f64: Vec<f64> = codebook.iter().map(|&v| f64::from(v)).collect();
    let out = exlr8_dequant_cpu_f64(
        version,
        packed,
        &scales_f64,
        &cb_f64,
        rows,
        in_features,
        group_size,
    )?;
    Ok(out.into_iter().map(|v| v as f32).collect())
}

/// Exact FP64 host reference for fused EXLR8 v2/v4 GEMV (`x @ dequant(W)^T`).
///
/// `x` has flattened row-major shape `[m, in_features]` and the output has
/// flattened row-major shape `[m, rows]`.
#[allow(clippy::too_many_arguments)]
pub fn exlr8_gemv_cpu_f64(
    version: Exlr8Version,
    x: &[f64],
    m: usize,
    packed: &[u32],
    scales: &[f64],
    codebook: &[f64],
    rows: usize,
    in_features: usize,
    group_size: usize,
) -> RuntimeResult<Vec<f64>> {
    let expected_x = m
        .checked_mul(in_features)
        .ok_or_else(|| RuntimeError::CxxException("EXLR8 x size overflow".to_string()))?;
    if x.len() != expected_x {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 GEMV input length mismatch: expected {expected_x} for [{m}, {in_features}], got {}",
            x.len()
        )));
    }
    let w = exlr8_dequant_cpu_f64(
        version,
        packed,
        scales,
        codebook,
        rows,
        in_features,
        group_size,
    )?;
    let mut out = vec![0.0f64; m * rows];
    for batch in 0..m {
        let x_row = &x[batch * in_features..(batch + 1) * in_features];
        let out_row = &mut out[batch * rows..(batch + 1) * rows];
        for r in 0..rows {
            let w_row = &w[r * in_features..(r + 1) * in_features];
            let mut acc = 0.0f64;
            for k in 0..in_features {
                acc += w_row[k] * x_row[k];
            }
            out_row[r] = acc;
        }
    }
    Ok(out)
}

/// Exact FP32 host reference for fused EXLR8 v2/v4 GEMV (`x @ dequant(W)^T`).
#[allow(clippy::too_many_arguments)]
pub fn exlr8_gemv_cpu(
    version: Exlr8Version,
    x: &[f32],
    m: usize,
    packed: &[u32],
    scales: &[f32],
    codebook: &[f32],
    rows: usize,
    in_features: usize,
    group_size: usize,
) -> RuntimeResult<Vec<f32>> {
    let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let scales_f64: Vec<f64> = scales.iter().map(|&v| f64::from(v)).collect();
    let cb_f64: Vec<f64> = codebook.iter().map(|&v| f64::from(v)).collect();
    let out = exlr8_gemv_cpu_f64(
        version,
        &x_f64,
        m,
        packed,
        &scales_f64,
        &cb_f64,
        rows,
        in_features,
        group_size,
    )?;
    Ok(out.into_iter().map(|v| v as f32).collect())
}

/// Quantize a dense FP32 weight matrix `[rows, in_features]` into EXLR8 v2/v4
/// `(packed_u32, scales_f32)` using exact per-tile 16-state Viterbi trellis
/// search minimizing squared reconstruction error.
pub fn exlr8_quantize_cpu(
    version: Exlr8Version,
    weights: &[f32],
    rows: usize,
    in_features: usize,
    group_size: usize,
    codebook: &[f32],
) -> RuntimeResult<(Vec<u32>, Vec<f32>)> {
    validate_group_size(group_size, in_features)?;
    if codebook.len() != version.codebook_len() {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 v{} quantize codebook mismatch: expected {}, got {}",
            version.as_u8(),
            version.codebook_len(),
            codebook.len()
        )));
    }
    let expected_w = rows
        .checked_mul(in_features)
        .ok_or_else(|| RuntimeError::CxxException("EXLR8 weight size overflow".to_string()))?;
    if weights.len() != expected_w {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 quantize weight length mismatch: expected {expected_w}, got {}",
            weights.len()
        )));
    }
    if codebook.iter().any(|v| !v.is_finite()) {
        return Err(RuntimeError::CxxException(
            "EXLR8 codebook contains non-finite values".to_string(),
        ));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(RuntimeError::CxxException(
            "EXLR8 weights contain non-finite values".to_string(),
        ));
    }
    if rows == 0 || in_features == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let cb_max = codebook
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-8);
    let words_per_row = version.expected_words_per_row(in_features)?;
    let groups_per_row = in_features / group_size;
    let tiles_per_row = in_features / EXLR8_TILE_SIZE;
    let n_syms = version.symbols_per_state();

    let mut packed = vec![0u32; rows * words_per_row];
    let mut scales = vec![0.0f32; rows * groups_per_row];

    for r in 0..rows {
        let w_row = &weights[r * in_features..(r + 1) * in_features];
        for g in 0..groups_per_row {
            let group_slice = &w_row[g * group_size..(g + 1) * group_size];
            let max_abs = group_slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            scales[r * groups_per_row + g] = if max_abs == 0.0 {
                0.0
            } else {
                max_abs / cb_max
            };
        }

        for tile in 0..tiles_per_row {
            let base_col = tile * EXLR8_TILE_SIZE;
            let scale = scales[r * groups_per_row + (base_col / group_size)];
            if scale == 0.0 {
                continue;
            }
            let inv_scale = 1.0 / scale;

            // Exact 16-state Viterbi DP across the 16-weight tile starting at state 0.
            let mut prev_cost = [f64::INFINITY; 16];
            prev_cost[0] = 0.0;
            let mut back_state = [[0u8; 16]; EXLR8_TILE_SIZE];
            let mut back_sym = [[0u8; 16]; EXLR8_TILE_SIZE];

            for j in 0..EXLR8_TILE_SIZE {
                let target = f64::from(w_row[base_col + j] * inv_scale);
                let mut next_cost = [f64::INFINITY; 16];

                for (s, &cost_s) in prev_cost.iter().enumerate() {
                    if !cost_s.is_finite() {
                        continue;
                    }
                    for sym in 0..n_syms {
                        let (idx, ns) = match version {
                            Exlr8Version::V2 => {
                                let idx = ((s & 0xF) << 2) | sym;
                                (idx, idx & 0xF)
                            }
                            Exlr8Version::V4 => {
                                let idx = ((s & 0xF) << 4) | sym;
                                (idx, sym)
                            }
                        };
                        let diff = target - f64::from(codebook[idx]);
                        let cand = cost_s + diff * diff;
                        if cand < next_cost[ns] {
                            next_cost[ns] = cand;
                            back_state[j][ns] = s as u8;
                            back_sym[j][ns] = sym as u8;
                        }
                    }
                }
                prev_cost = next_cost;
            }

            let mut best_state = 0usize;
            let mut best_cost = f64::INFINITY;
            for (s, &c) in prev_cost.iter().enumerate() {
                if c < best_cost {
                    best_cost = c;
                    best_state = s;
                }
            }

            let mut syms = [0u32; EXLR8_TILE_SIZE];
            let mut cur = best_state;
            for j in (0..EXLR8_TILE_SIZE).rev() {
                syms[j] = u32::from(back_sym[j][cur]);
                cur = usize::from(back_state[j][cur]);
            }

            match version {
                Exlr8Version::V2 => {
                    let mut word = 0u32;
                    for (j, &sym) in syms.iter().enumerate() {
                        word |= (sym & 0x3) << (2 * j);
                    }
                    packed[r * words_per_row + tile] = word;
                }
                Exlr8Version::V4 => {
                    let mut w0 = 0u32;
                    let mut w1 = 0u32;
                    for j in 0..8usize {
                        w0 |= (syms[j] & 0xF) << (4 * j);
                        w1 |= (syms[8 + j] & 0xF) << (4 * j);
                    }
                    packed[r * words_per_row + tile * 2] = w0;
                    packed[r * words_per_row + tile * 2 + 1] = w1;
                }
            }
        }
    }

    Ok((packed, scales))
}

// ============================================================================
// Fused Metal Kernels (Wave 0 cached MetalKernel fast-path)
// ============================================================================

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const V2_DEQUANT_SOURCE: &str = r#"
    uint tile_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint rows = uint(packed_shape[0]);
    uint tiles_per_row = uint(packed_shape[1]);
    if (tile_col >= tiles_per_row || row >= rows) {
        return;
    }

    uint groups_per_row = uint(scales_shape[1]);
    ulong tile_idx = ulong(row) * ulong(tiles_per_row) + ulong(tile_col);
    uint32_t word = packed[tile_idx];
    uint base_col = tile_col * 16u;
    float scale = static_cast<float>(
        scales[ulong(row) * ulong(groups_per_row) + ulong(base_col / uint(GROUP_SIZE))]
    );
    ulong out_base = tile_idx * 16ul;

    uint state = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        uint sym = (word >> (2u * j)) & 0x3u;
        uint idx = ((state & 0xFu) << 2u) | sym;
        state = idx & 0xFu;
        float w = static_cast<float>(codebook[idx]) * scale;
        out[out_base + ulong(j)] = static_cast<T>(w);
    }
"#;

const V4_DEQUANT_SOURCE: &str = r#"
    uint tile_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint rows = uint(packed_shape[0]);
    uint words_per_row = uint(packed_shape[1]);
    uint tiles_per_row = words_per_row >> 1u;
    if (tile_col >= tiles_per_row || row >= rows) {
        return;
    }

    uint groups_per_row = uint(scales_shape[1]);
    ulong word_base = ulong(row) * ulong(words_per_row) + ulong(tile_col) * 2ul;
    uint32_t w0 = packed[word_base];
    uint32_t w1 = packed[word_base + 1ul];
    uint base_col = tile_col * 16u;
    float scale = static_cast<float>(
        scales[ulong(row) * ulong(groups_per_row) + ulong(base_col / uint(GROUP_SIZE))]
    );
    ulong out_base = (ulong(row) * ulong(tiles_per_row) + ulong(tile_col)) * 16ul;

    uint state = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint sym = (w0 >> (4u * j)) & 0xFu;
        uint idx = ((state & 0xFu) << 4u) | sym;
        state = sym;
        float w = static_cast<float>(codebook[idx]) * scale;
        out[out_base + ulong(j)] = static_cast<T>(w);
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint sym = (w1 >> (4u * j)) & 0xFu;
        uint idx = ((state & 0xFu) << 4u) | sym;
        state = sym;
        float w = static_cast<float>(codebook[idx]) * scale;
        out[out_base + 8ul + ulong(j)] = static_cast<T>(w);
    }
"#;

const V2_GEMV_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    uint batch_row = thread_position_in_grid.z;
    uint rows = uint(packed_shape[0]);
    uint tiles_per_row = uint(packed_shape[1]);
    uint m_rows = uint(x_shape[0]);
    if (tid >= 32u || row >= rows || batch_row >= m_rows) {
        return;
    }

    uint inp = tiles_per_row * 16u;
    uint groups_per_row = uint(scales_shape[1]);
    ulong x_base = ulong(batch_row) * ulong(inp);
    ulong p_base = ulong(row) * ulong(tiles_per_row);
    ulong s_base = ulong(row) * ulong(groups_per_row);

    float acc = 0.0f;
    for (uint tile_col = tid; tile_col < tiles_per_row; tile_col += 32u) {
        uint32_t word = packed[p_base + ulong(tile_col)];
        uint base_col = tile_col * 16u;
        float scale = static_cast<float>(scales[s_base + ulong(base_col / uint(GROUP_SIZE))]);
        uint state = 0u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint sym = (word >> (2u * j)) & 0x3u;
            uint idx = ((state & 0xFu) << 2u) | sym;
            state = idx & 0xFu;
            float w_val = static_cast<float>(codebook[idx]) * scale;
            float x_val = static_cast<float>(x[x_base + ulong(base_col + j)]);
            acc = fma(w_val, x_val, acc);
        }
    }

    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) {
        out[ulong(batch_row) * ulong(rows) + ulong(row)] = static_cast<T>(acc);
    }
"#;

const V4_GEMV_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    uint batch_row = thread_position_in_grid.z;
    uint rows = uint(packed_shape[0]);
    uint words_per_row = uint(packed_shape[1]);
    uint tiles_per_row = words_per_row >> 1u;
    uint m_rows = uint(x_shape[0]);
    if (tid >= 32u || row >= rows || batch_row >= m_rows) {
        return;
    }

    uint inp = tiles_per_row * 16u;
    uint groups_per_row = uint(scales_shape[1]);
    ulong x_base = ulong(batch_row) * ulong(inp);
    ulong p_base = ulong(row) * ulong(words_per_row);
    ulong s_base = ulong(row) * ulong(groups_per_row);

    float acc = 0.0f;
    for (uint tile_col = tid; tile_col < tiles_per_row; tile_col += 32u) {
        ulong w_off = p_base + ulong(tile_col) * 2ul;
        uint32_t w0 = packed[w_off];
        uint32_t w1 = packed[w_off + 1ul];
        uint base_col = tile_col * 16u;
        float scale = static_cast<float>(scales[s_base + ulong(base_col / uint(GROUP_SIZE))]);
        uint state = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint sym = (w0 >> (4u * j)) & 0xFu;
            uint idx = ((state & 0xFu) << 4u) | sym;
            state = sym;
            float w_val = static_cast<float>(codebook[idx]) * scale;
            float x_val = static_cast<float>(x[x_base + ulong(base_col + j)]);
            acc = fma(w_val, x_val, acc);
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint sym = (w1 >> (4u * j)) & 0xFu;
            uint idx = ((state & 0xFu) << 4u) | sym;
            state = sym;
            float w_val = static_cast<float>(codebook[idx]) * scale;
            float x_val = static_cast<float>(x[x_base + ulong(base_col + 8u + j)]);
            acc = fma(w_val, x_val, acc);
        }
    }

    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) {
        out[ulong(batch_row) * ulong(rows) + ulong(row)] = static_cast<T>(acc);
    }
"#;

fn v2_dequant_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v2_dequant",
            &["packed", "scales", "codebook"],
            &["out"],
            V2_DEQUANT_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v2_dequant kernel source has no NUL byte")
    })
}

fn v4_dequant_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v4_dequant",
            &["packed", "scales", "codebook"],
            &["out"],
            V4_DEQUANT_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v4_dequant kernel source has no NUL byte")
    })
}

fn v2_gemv_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v2_gemv",
            &["x", "packed", "scales", "codebook"],
            &["out"],
            V2_GEMV_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v2_gemv kernel source has no NUL byte")
    })
}

fn v4_gemv_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v4_gemv",
            &["x", "packed", "scales", "codebook"],
            &["out"],
            V4_GEMV_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v4_gemv kernel source has no NUL byte")
    })
}

fn is_supported_float_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
}

fn validate_device_weights(
    version: Exlr8Version,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<(i32, i32, i32)> {
    if !is_supported_float_dtype(out_dtype) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 output dtype must be Float32/Float16/Bfloat16, got {out_dtype:?}"
        )));
    }
    if packed.is_tracer() || scales.is_tracer() || codebook.is_tracer() {
        return Err(RuntimeError::CxxException(
            "EXLR8 custom Metal kernels do not support traced autograd arrays".to_string(),
        ));
    }
    if group_size <= 0 || !(group_size as usize).is_multiple_of(EXLR8_TILE_SIZE) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 group_size ({group_size}) must be a positive multiple of {EXLR8_TILE_SIZE}"
        )));
    }
    if packed.ndim() != 2 || packed.dtype() != Dtype::Uint32 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 packed weights must be 2D Uint32, got {:?} {:?}",
            packed.shape(),
            packed.dtype()
        )));
    }
    if scales.ndim() != 2 || !is_supported_float_dtype(scales.dtype()) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 scales must be 2D float, got {:?} {:?}",
            scales.shape(),
            scales.dtype()
        )));
    }
    if codebook.ndim() != 1
        || !is_supported_float_dtype(codebook.dtype())
        || codebook.size() != version.codebook_len()
    {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 v{} codebook must be 1D float of length {}, got {:?} {:?}",
            version.as_u8(),
            version.codebook_len(),
            codebook.shape(),
            codebook.dtype()
        )));
    }

    let rows = packed.dim(0);
    let words_per_row = packed.dim(1);
    if rows < 0 || words_per_row < 0 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 negative packed shape {:?}",
            packed.shape()
        )));
    }
    if version == Exlr8Version::V4 && words_per_row % 2 != 0 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 v4 packed width ({words_per_row}) must be an even number of u32 words"
        )));
    }
    let tiles_per_row = match version {
        Exlr8Version::V2 => words_per_row,
        Exlr8Version::V4 => words_per_row / 2,
    };
    let in_features = tiles_per_row
        .checked_mul(EXLR8_TILE_SIZE as i32)
        .ok_or_else(|| {
            RuntimeError::CxxException("EXLR8 in_features dimension overflow".to_string())
        })?;
    if in_features > 0 && in_features % group_size != 0 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 in_features ({in_features}) must be divisible by group_size ({group_size})"
        )));
    }
    let groups_per_row = if in_features == 0 {
        0
    } else {
        in_features / group_size
    };
    if scales.dim(0) != rows || scales.dim(1) != groups_per_row {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 scales shape {:?} does not match expected [{rows}, {groups_per_row}]",
            scales.shape()
        )));
    }

    Ok((rows, tiles_per_row, in_features))
}

/// Fused Metal EXLR8 v2/v4 trellis dequantization into a dense `[rows, in_features]`
/// array in `out_dtype`.
pub fn exlr8_dequant(
    version: Exlr8Version,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let (rows, tiles_per_row, in_features) =
        validate_device_weights(version, packed, scales, codebook, group_size, out_dtype)?;
    let out_shape = [rows, in_features];
    if rows == 0 || in_features == 0 {
        return Ok(InlineArray::zeros(&out_shape, out_dtype.as_i32()));
    }

    let tg_x = tiles_per_row.clamp(1, 32);
    let tg_y = (256 / tg_x).clamp(1, rows);
    let kernel = match version {
        Exlr8Version::V2 => v2_dequant_kernel(),
        Exlr8Version::V4 => v4_dequant_kernel(),
    };
    let mut outputs = kernel.call(
        &[packed, scales, codebook],
        &[(&out_shape[..], out_dtype)],
        [tiles_per_row, rows, 1],
        [tg_x, tg_y, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("EXLR8 dequant kernel returned no output".to_string())
    })
}

/// Fused Metal EXLR8 v2/v4 register-dequantizing GEMV (`x @ dequant(W)^T`).
///
/// Supports arbitrary leading dimensions on `x` (`[..., in_features]` ->
/// `[..., out_features]`) including non-contiguous transposed inputs (MLX
/// materializes row-contiguous inputs on launch) and zero-sized edge shapes.
pub fn exlr8_gemv(
    version: Exlr8Version,
    x: &InlineArray,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    if x.is_tracer() {
        return Err(RuntimeError::CxxException(
            "EXLR8 fused GEMV kernel does not support traced autograd inputs".to_string(),
        ));
    }
    if x.ndim() < 1 || !is_supported_float_dtype(x.dtype()) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 GEMV input x must be >=1D float, got {:?} {:?}",
            x.shape(),
            x.dtype()
        )));
    }
    let (rows, _tiles_per_row, in_features) =
        validate_device_weights(version, packed, scales, codebook, group_size, out_dtype)?;
    let x_last = x.dim(-1);
    if x_last != in_features {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 GEMV input last dim ({x_last}) does not match weight in_features ({in_features})"
        )));
    }

    let lead_shape = &x.shape()[..x.ndim() as usize - 1];
    let mut out_shape = lead_shape.to_vec();
    out_shape.push(rows);

    let m_usize = if in_features == 0 {
        lead_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| {
                RuntimeError::CxxException("EXLR8 GEMV leading shape overflow".to_string())
            })?
    } else {
        x.size() / (in_features as usize)
    };
    if m_usize == 0 || rows == 0 || in_features == 0 {
        return Ok(InlineArray::zeros(&out_shape, out_dtype.as_i32()));
    }

    let m = i32::try_from(m_usize).map_err(|_| {
        RuntimeError::CxxException(format!("EXLR8 GEMV batch rows {m_usize} exceed i32::MAX"))
    })?;
    if m > MAX_DIRECT_GEMV_BATCH {
        let w = exlr8_dequant(version, packed, scales, codebook, group_size, out_dtype)?;
        let x_cast = if x.dtype() == out_dtype {
            x.clone()
        } else {
            x.as_dtype(out_dtype.as_i32())
        };
        return Ok(x_cast.matmul(&w.t()));
    }

    let x_2d = if x.ndim() == 2 {
        x.clone()
    } else {
        x.reshape(&[m, in_features])
    };
    let flat_out_shape = [m, rows];
    let grid_y = ((rows + 3) / 4) * 4;
    let kernel = match version {
        Exlr8Version::V2 => v2_gemv_kernel(),
        Exlr8Version::V4 => v4_gemv_kernel(),
    };
    let mut outputs = kernel.call(
        &[&x_2d, packed, scales, codebook],
        &[(&flat_out_shape[..], out_dtype)],
        [32, grid_y, m],
        [32, 4, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    let flat = outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("EXLR8 GEMV kernel returned no output".to_string())
    })?;
    if x.ndim() == 2 {
        Ok(flat)
    } else {
        Ok(flat.reshape(&out_shape))
    }
}

/// Dispatch EXLR8 linear multiplication (`x @ dequant(W)^T`), selecting the
/// zero-materialization fused GEMV kernel for decode / small batches
/// (`M <= EXLR8_FUSED_GEMV_MAX_M`) and fused dequant + GEMM for large prefill
/// batches.
pub fn exlr8_matmul(
    version: Exlr8Version,
    x: &InlineArray,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    if x.ndim() < 1 {
        return Err(RuntimeError::CxxException(
            "EXLR8 matmul requires x.ndim() >= 1".to_string(),
        ));
    }
    let last = x.dim(-1);
    let m = if last > 0 {
        x.size() / (last as usize)
    } else {
        0
    };
    if m <= EXLR8_FUSED_GEMV_MAX_M {
        exlr8_gemv(version, x, packed, scales, codebook, group_size, out_dtype)
    } else {
        if !is_supported_float_dtype(x.dtype()) {
            return Err(RuntimeError::CxxException(format!(
                "EXLR8 matmul input x must be float, got {:?}",
                x.dtype()
            )));
        }
        let w = exlr8_dequant(version, packed, scales, codebook, group_size, out_dtype)?;
        let in_features = w.dim(1);
        if last != in_features {
            return Err(RuntimeError::CxxException(format!(
                "EXLR8 matmul input last dim ({last}) does not match weight in_features ({in_features})"
            )));
        }
        let x_cast = if x.dtype() == out_dtype {
            x.clone()
        } else {
            x.as_dtype(out_dtype.as_i32())
        };
        Ok(x_cast.matmul(&w.t()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_weights(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let t = (i as f32) * 0.23 + 0.11;
                t.sin() * (0.4 + (i % 11) as f32 * 0.08) + ((i % 5) as f32 - 2.0) * 0.13
            })
            .collect()
    }

    #[test]
    fn v2_and_v4_viterbi_quantize_and_metal_dequant_gemv_match_cpu_f64() {
        for version in [Exlr8Version::V2, Exlr8Version::V4] {
            let rows = 12usize;
            let cols = 64usize;
            let group_size = 32usize;
            let cb = default_codebook(version);
            let weights = synthetic_weights(rows, cols);

            let (packed, scales) =
                exlr8_quantize_cpu(version, &weights, rows, cols, group_size, &cb)
                    .expect("quantize");

            let cb_f64: Vec<f64> = cb.iter().map(|&v| f64::from(v)).collect();
            let scales_f64: Vec<f64> = scales.iter().map(|&v| f64::from(v)).collect();
            let ref_w = exlr8_dequant_cpu_f64(
                version,
                &packed,
                &scales_f64,
                &cb_f64,
                rows,
                cols,
                group_size,
            )
            .expect("cpu dequant");

            // Quantization reconstruction error should stay well-bounded, and v4 < v2.
            let mse: f64 = weights
                .iter()
                .zip(ref_w.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - b;
                    d * d
                })
                .sum::<f64>()
                / (weights.len() as f64);
            let rmse = mse.sqrt();
            let max_rmse = match version {
                Exlr8Version::V2 => 0.25,
                Exlr8Version::V4 => 0.08,
            };
            assert!(
                rmse < max_rmse,
                "v{} Viterbi RMSE too high: {rmse} >= {max_rmse}",
                version.as_u8()
            );

            let words_per_row = version.expected_words_per_row(cols).unwrap() as i32;
            let groups_per_row = (cols / group_size) as i32;
            let p_arr = InlineArray::from_u32_slice(&packed, &[rows as i32, words_per_row]);
            let s_arr = InlineArray::from_f32_slice(&scales, &[rows as i32, groups_per_row]);
            let c_arr = InlineArray::from_f32_slice(&cb, &[cb.len() as i32]);

            let mut gpu_w = exlr8_dequant(
                version,
                &p_arr,
                &s_arr,
                &c_arr,
                group_size as i32,
                Dtype::Float32,
            )
            .expect("metal dequant");
            let gpu_w_vals = gpu_w.to_f32_vec(rows * cols).expect("eval gpu_w");
            for (i, (&got, &want)) in gpu_w_vals.iter().zip(ref_w.iter()).enumerate() {
                assert!(
                    (f64::from(got) - want).abs() < 1e-5,
                    "v{} dequant mismatch at {i}: got={got}, want={want}",
                    version.as_u8()
                );
            }

            let m = 3usize;
            let x_data = synthetic_weights(m, cols);
            let x_f64: Vec<f64> = x_data.iter().map(|&v| f64::from(v)).collect();
            let ref_y = exlr8_gemv_cpu_f64(
                version,
                &x_f64,
                m,
                &packed,
                &scales_f64,
                &cb_f64,
                rows,
                cols,
                group_size,
            )
            .expect("cpu gemv");
            let x_arr = InlineArray::from_f32_slice(&x_data, &[m as i32, cols as i32]);
            let mut gpu_y = exlr8_gemv(
                version,
                &x_arr,
                &p_arr,
                &s_arr,
                &c_arr,
                group_size as i32,
                Dtype::Float32,
            )
            .expect("metal gemv");
            let gpu_y_vals = gpu_y.to_f32_vec(m * rows).expect("eval gpu_y");
            for (i, (&got, &want)) in gpu_y_vals.iter().zip(ref_y.iter()).enumerate() {
                assert!(
                    (f64::from(got) - want).abs() < 1e-4,
                    "v{} gemv mismatch at {i}: got={got}, want={want}",
                    version.as_u8()
                );
            }
        }
    }

    #[test]
    fn exlr8_rejects_invalid_versions_shapes_and_group_sizes() {
        assert!(Exlr8Version::from_u8(1).is_err());
        assert!(Exlr8Version::from_u8(3).is_err());
        assert!(Exlr8Version::from_u8(5).is_err());
        assert!(Exlr8Version::parse_tag("v3").is_err());

        let cb_v2 = default_codebook_v2();
        let packed = InlineArray::from_u32_slice(&[0u32; 4], &[2, 2]);
        let scales = InlineArray::from_f32_slice(&[1.0f32; 2], &[2, 1]);
        let cb_arr = InlineArray::from_f32_slice(&cb_v2, &[64]);

        // Group size not multiple of 16.
        assert!(
            exlr8_dequant(
                Exlr8Version::V2,
                &packed,
                &scales,
                &cb_arr,
                12,
                Dtype::Float32
            )
            .is_err()
        );
        // Wrong codebook length for v4.
        assert!(
            exlr8_dequant(
                Exlr8Version::V4,
                &packed,
                &scales,
                &cb_arr,
                16,
                Dtype::Float32
            )
            .is_err()
        );
        // Odd u32 word count for v4.
        let odd_packed = InlineArray::from_u32_slice(&[0u32; 3], &[1, 3]);
        let cb_v4 = InlineArray::from_f32_slice(&default_codebook_v4(), &[256]);
        let odd_scales = InlineArray::from_f32_slice(&[1.0f32], &[1, 1]);
        assert!(
            exlr8_dequant(
                Exlr8Version::V4,
                &odd_packed,
                &odd_scales,
                &cb_v4,
                16,
                Dtype::Float32
            )
            .is_err()
        );
    }

    #[test]
    fn exlr8_sha256_digest_is_deterministic_and_sensitive() {
        let d1 = exlr8_payload_sha256(Exlr8Version::V2, 4, 32, 32, &[1, 2], &[3, 4], &[5, 6], None);
        let d2 = exlr8_payload_sha256(Exlr8Version::V2, 4, 32, 32, &[1, 2], &[3, 4], &[5, 6], None);
        let d3 = exlr8_payload_sha256(Exlr8Version::V4, 4, 32, 32, &[1, 2], &[3, 4], &[5, 6], None);
        let d4 = exlr8_payload_sha256(Exlr8Version::V2, 4, 32, 32, &[1, 3], &[3, 4], &[5, 6], None);
        assert_eq!(d1.len(), 64);
        assert_eq!(d1, d2);
        assert_ne!(d1, d3);
        assert_ne!(d1, d4);
    }
}
