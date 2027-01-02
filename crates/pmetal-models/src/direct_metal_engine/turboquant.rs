//! DirectMetal 2.0 TurboQuant 2/3/4-bit rotated KV cache state and host reference helpers.
//!
//! Stores per-head Lloyd-Max Beta codebooks, decision thresholds, and deterministic
//! Rademacher sign vectors for `O(d log d)` randomized signed Walsh-Hadamard
//! rotation (`y = D_left * (H / sqrt(d)) * D_right * x`) packed into a single
//! L1-resident GPU parameter buffer (`tq_table`):
//!
//! ```text
//! tq_table[0..16]                 = codebook[0..2^bits] (zero-padded to 16 floats)
//! tq_table[16..32]                = thresholds[0..2^bits - 1] (zero-padded to 16 floats)
//! tq_table[32..32 + head_dim]     = left_signs[0..head_dim]  (±1.0f)
//! tq_table[32 + head_dim..32+2*d] = right_signs[0..head_dim] (±1.0f)
//! ```
//!
//! Packed KV row layout (`row_bytes = 4 + ceil(head_dim * bits / 32) * 4`):
//! - Bytes `[0..4]`: little-endian `f32` `scale = ||x||_2 * least_squares_gain`
//! - Bytes `[4..]`: `ceil(head_dim * bits / 32)` little-endian `u32` LSB-packed
//!   `bits`-bit Lloyd-Max centroid indices.

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::KvCacheDtype;
use pmetal_runtime::turboquant::{beta_codebook, signed_fwht_forward};

/// Deterministic seed for DirectMetal TurboQuant Rademacher sign vectors.
const TURBOQUANT_DIRECT_SIGN_SEED: u64 = 0x5442_5155_414E_544D;

/// Offset (in `f32` elements) of `codebook[16]` inside `tq_table`.
pub const TQ_TABLE_CODEBOOK_OFFSET: usize = 0;
/// Offset (in `f32` elements) of `thresholds[16]` inside `tq_table`.
pub const TQ_TABLE_THRESHOLDS_OFFSET: usize = 16;
/// Offset (in `f32` elements) of `left_signs[head_dim]` inside `tq_table`.
pub const TQ_TABLE_SIGNS_OFFSET: usize = 32;

/// Generate deterministic `(left_signs, right_signs)` Rademacher `±1.0f32` vectors
/// for a given `head_dim` via SplitMix64 (zero external dependencies, byte-identical
/// across runs and platforms).
pub fn deterministic_rademacher_signs(head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut state = TURBOQUANT_DIRECT_SIGN_SEED ^ ((head_dim as u64) << 32);
    let mut next_sign = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        if (z & 1) == 0 { 1.0f32 } else { -1.0f32 }
    };
    let left = (0..head_dim).map(|_| next_sign()).collect();
    let right = (0..head_dim).map(|_| next_sign()).collect();
    (left, right)
}

/// GPU-resident TurboQuant codebook + signed-FWHT table shared across layers.
pub struct DirectTurboQuantTables {
    /// Bit width (`2`, `3`, or `4`).
    pub bits: u8,
    /// Head dimension (power of two in `16..=256`).
    pub head_dim: usize,
    /// Packed `tq_table` GPU buffer (`32 + 2 * head_dim` floats).
    pub table_buf: MetalBuffer<f32>,
    /// Host copy of Lloyd-Max centroids (`2^bits`).
    pub codebook: Vec<f32>,
    /// Host copy of decision thresholds (`2^bits - 1`).
    pub thresholds: Vec<f32>,
    /// Host copy of left Rademacher signs (`head_dim`).
    pub left_signs: Vec<f32>,
    /// Host copy of right Rademacher signs (`head_dim`).
    pub right_signs: Vec<f32>,
}

impl DirectTurboQuantTables {
    /// Build and upload TurboQuant tables for `kv_dtype` and `head_dim`.
    /// Returns `Ok(None)` when `kv_dtype` is not a TurboQuant format.
    pub fn maybe_new(
        ctx: &MetalContext,
        kv_dtype: KvCacheDtype,
        head_dim: usize,
    ) -> Result<Option<Self>> {
        let Some(bits) = kv_dtype.turboquant_bits() else {
            return Ok(None);
        };
        Self::new(ctx, bits, head_dim).map(Some)
    }

    /// Build and upload TurboQuant tables for `bits in {2, 3, 4}` and power-of-two `head_dim`.
    pub fn new(ctx: &MetalContext, bits: u8, head_dim: usize) -> Result<Self> {
        if !matches!(bits, 2..=4) {
            return Err(MetalError::InvalidConfig(format!(
                "DirectTurboQuantTables supports 2, 3, or 4 bits, got {bits}"
            )));
        }
        if !(16..=256).contains(&head_dim) || !head_dim.is_power_of_two() {
            return Err(MetalError::InvalidConfig(format!(
                "DirectTurboQuantTables requires power-of-two head_dim in 16..=256, got {head_dim}"
            )));
        }
        let codebook = (*beta_codebook(head_dim, bits)).clone();
        let thresholds: Vec<f32> = codebook
            .windows(2)
            .map(|pair| 0.5 * (pair[0] + pair[1]))
            .collect();
        let (left_signs, right_signs) = deterministic_rademacher_signs(head_dim);

        let mut packed = vec![0.0f32; TQ_TABLE_SIGNS_OFFSET + 2 * head_dim];
        packed[TQ_TABLE_CODEBOOK_OFFSET..TQ_TABLE_CODEBOOK_OFFSET + codebook.len()]
            .copy_from_slice(&codebook);
        packed[TQ_TABLE_THRESHOLDS_OFFSET..TQ_TABLE_THRESHOLDS_OFFSET + thresholds.len()]
            .copy_from_slice(&thresholds);
        packed[TQ_TABLE_SIGNS_OFFSET..TQ_TABLE_SIGNS_OFFSET + head_dim]
            .copy_from_slice(&left_signs);
        packed[TQ_TABLE_SIGNS_OFFSET + head_dim..TQ_TABLE_SIGNS_OFFSET + 2 * head_dim]
            .copy_from_slice(&right_signs);

        let table_buf = MetalBuffer::from_slice(ctx, &packed, BufferUsage::GpuReadOnly)?;
        Ok(Self {
            bits,
            head_dim,
            table_buf,
            codebook,
            thresholds,
            left_signs,
            right_signs,
        })
    }

    /// Reference CPU inverse signed-FWHT (`D_right * (H / sqrt(d)) * D_left * y`).
    pub fn inverse_rotate_host(&self, y: &mut [f32]) {
        signed_fwht_forward(y, &self.right_signs, &self.left_signs);
    }

    /// Reference CPU forward signed-FWHT (`D_left * (H / sqrt(d)) * D_right * x`).
    pub fn forward_rotate_host(&self, x: &mut [f32]) {
        signed_fwht_forward(x, &self.left_signs, &self.right_signs);
    }

    /// Reference CPU TurboQuant encode of one `head_dim` row into the exact GPU packed byte layout.
    pub fn encode_row_host(&self, src: &[f32]) -> Vec<u8> {
        debug_assert_eq!(src.len(), self.head_dim);
        let mut rot = src.to_vec();
        self.forward_rotate_host(&mut rot);
        let norm = rot.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let inv_norm = if norm > 1e-12 { 1.0 / norm } else { 0.0 };

        let n_thresh = self.thresholds.len();
        let mut indices = vec![0u32; self.head_dim];
        let mut dot_yc = 0.0f32;
        let mut dot_cc = 0.0f32;
        for (i, &rv) in rot.iter().enumerate() {
            let u = rv * inv_norm;
            let mut idx = 0usize;
            while idx < n_thresh && u > self.thresholds[idx] {
                idx += 1;
            }
            indices[i] = idx as u32;
            let c = self.codebook[idx];
            dot_yc += u * c;
            dot_cc += c * c;
        }
        let gain = if dot_cc > 1e-12 { dot_yc / dot_cc } else { 1.0 };
        let scale = norm * gain;

        let bits = usize::from(self.bits);
        let words = (self.head_dim * bits).div_ceil(32);
        let mut packed_words = vec![0u32; words];
        for (i, &idx) in indices.iter().enumerate() {
            let bit_pos = i * bits;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            packed_words[w_idx] |= idx << shift;
            if shift + bits > 32 {
                packed_words[w_idx + 1] |= idx >> (32 - shift);
            }
        }

        let mut out = Vec::with_capacity(4 + words * 4);
        out.extend_from_slice(&scale.to_le_bytes());
        for w in packed_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Reference CPU TurboQuant decode of one packed row back into the original basis.
    pub fn decode_row_host(&self, packed: &[u8]) -> Vec<f32> {
        let bits = usize::from(self.bits);
        let mask = (1u32 << bits) - 1;
        let scale = f32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]);
        let words: Vec<u32> = packed[4..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut rot = vec![0.0f32; self.head_dim];
        for (i, slot) in rot.iter_mut().enumerate() {
            let bit_pos = i * bits;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            let mut idx = words[w_idx] >> shift;
            if shift + bits > 32 {
                idx |= words[w_idx + 1] << (32 - shift);
            }
            *slot = scale * self.codebook[(idx & mask) as usize];
        }
        self.inverse_rotate_host(&mut rot);
        rot
    }
}
