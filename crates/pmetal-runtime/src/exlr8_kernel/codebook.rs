//! EXLR8 default codebooks, SHA-256 payload digest, CPU reference decoder,
//! and per-tile Viterbi trellis encoder.

use super::{EXLR8_TILE_SIZE, EXLR8_V2_CODEBOOK_LEN, EXLR8_V4_CODEBOOK_LEN, Exlr8Version};
use crate::error::{RuntimeError, RuntimeResult};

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
