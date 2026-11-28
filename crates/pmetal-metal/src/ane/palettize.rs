//! Per-channel optimal LUT4 and LUT6 weight palettization for Apple Neural Engine.
//!
//! Apple Neural Engine supports hardware-accelerated lookup-table
//! dequantization (`constexpr_lut_to_dense`) at 4-bit (16 centroids, 4× smaller
//! than FP16) and 6-bit (64 centroids, 2.67× smaller than FP16).
//!
//! Naive tensor-wide LUT4 suffers severe accuracy degradation because outlier
//! channels stretch a single 16-entry codebook across the entire matrix.
//! [`palettize_rows`] leapfrogs uniform palettization by fitting a dedicated
//! Lloyd-Max 1D k-means codebook **per output channel** (with optional
//! per-input-channel importance weights from calibration / `IMatrix`), storing
//! tightly bit-packed indices alongside FP16 centroids ready for ANE BLOBFILE
//! serialization and MIL `constexpr_lut_to_dense`.

use crate::ane::kernel::WeightBlob;

/// Palettization bit-width supported by ANE LUT dequantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutBits {
    /// 4-bit LUT (16 centroids per channel, 4× weight compression vs FP16).
    Lut4,
    /// 6-bit LUT (64 centroids per channel, 2.67× weight compression vs FP16).
    Lut6,
}

impl LutBits {
    /// Number of bits per weight index.
    pub const fn bits(self) -> usize {
        match self {
            Self::Lut4 => 4,
            Self::Lut6 => 6,
        }
    }

    /// Number of codebook entries per channel (`2^bits`).
    pub const fn entries(self) -> usize {
        1usize << self.bits()
    }

    /// MIL unsigned index type string (`uint4` or `uint6`).
    pub const fn mil_index_dtype(self) -> &'static str {
        match self {
            Self::Lut4 => "uint4",
            Self::Lut6 => "uint6",
        }
    }
}

/// Per-channel palettized `[rows, cols]` weight matrix.
#[derive(Debug, Clone)]
pub struct PalettizedWeights {
    /// Bit-width (`Lut4` or `Lut6`).
    pub bits: LutBits,
    /// Output channels (`rows`).
    pub rows: usize,
    /// Input channels (`cols`).
    pub cols: usize,
    /// Per-row codebook centroids in FP16, shape `[rows, entries]`.
    pub lut: Vec<half::f16>,
    /// Unpacked per-weight indices in `0..entries`, shape `[rows, cols]`.
    pub indices: Vec<u8>,
}

impl PalettizedWeights {
    /// Dequantize back to `[rows, cols]` f32 for parity verification and error
    /// measurement.
    pub fn dequantize(&self) -> Vec<f32> {
        let entries = self.bits.entries();
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            let row_lut = &self.lut[r * entries..(r + 1) * entries];
            for &idx in &self.indices[r * self.cols..(r + 1) * self.cols] {
                out.push(row_lut[idx as usize].to_f32());
            }
        }
        out
    }

    /// Tightly pack `indices` at `bits` per index (LSB-first bit stream) so
    /// LUT4 takes `ceil(N / 2)` bytes and LUT6 takes `ceil(3 * N / 4)` bytes.
    pub fn pack_indices(&self) -> Vec<u8> {
        let b = self.bits.bits();
        let total_bits = self.indices.len() * b;
        let mut packed = vec![0u8; total_bits.div_ceil(8)];
        let mut bit_pos = 0usize;
        for &idx in &self.indices {
            let val = u32::from(idx);
            let byte_idx = bit_pos / 8;
            let shift = bit_pos % 8;
            packed[byte_idx] |= ((val << shift) & 0xFF) as u8;
            if shift + b > 8 {
                packed[byte_idx + 1] |= (val >> (8 - shift)) as u8;
            }
            bit_pos += b;
        }
        packed
    }

    /// Unpack a bit-packed index stream produced by [`Self::pack_indices`].
    pub fn unpack_indices(packed: &[u8], bits: LutBits, count: usize) -> Vec<u8> {
        let b = bits.bits();
        let needed = (count * b).div_ceil(8);
        assert!(
            packed.len() >= needed,
            "packed buffer too short: need {needed} bytes for {count} {b}-bit indices, got {}",
            packed.len()
        );
        let mask = (1u32 << b) - 1;
        let mut out = Vec::with_capacity(count);
        let mut bit_pos = 0usize;
        for _ in 0..count {
            let byte_idx = bit_pos / 8;
            let shift = bit_pos % 8;
            let mut val = u32::from(packed[byte_idx]) >> shift;
            if shift + b > 8 {
                val |= u32::from(packed[byte_idx + 1]) << (8 - shift);
            }
            out.push((val & mask) as u8);
            bit_pos += b;
        }
        out
    }

    /// Serialize the FP16 LUT codebook as a 128-byte-header ANE weight blob.
    pub fn lut_blob(&self) -> Vec<u8> {
        let bits: Vec<u16> = self.lut.iter().map(|c| c.to_bits()).collect();
        WeightBlob::from_fp16(&bits)
    }

    /// Serialize the bit-packed LUT indices as a 128-byte-header ANE weight
    /// blob matching `constexpr_lut_to_dense`.
    pub fn indices_blob(&self) -> Vec<u8> {
        let packed = self.pack_indices();
        let dtype = match self.bits {
            LutBits::Lut4 => crate::ane::kernel::BLOB_UINT4,
            LutBits::Lut6 => crate::ane::kernel::BLOB_UINT6,
        };
        WeightBlob::from_raw_typed(&packed, dtype)
    }

    /// Compression ratio achieved relative to FP16 weights (including LUT
    /// codebook storage).
    pub fn compression_ratio_vs_fp16(&self) -> f64 {
        let fp16_bytes = (self.rows * self.cols * 2) as f64;
        let packed_idx_bytes = (self.indices.len() * self.bits.bits()).div_ceil(8);
        let lut_bytes = self.lut.len() * 2;
        fp16_bytes / (packed_idx_bytes + lut_bytes).max(1) as f64
    }
}

/// Fit per-row Lloyd-Max 1D k-means LUT codebooks for `[rows, cols]` weights.
///
/// When `importance` (`&[f32]` of length `cols`) is supplied, centroid updates
/// minimize importance-weighted squared error `sum_c imp[c] * (w[r, c] - lut[idx])^2`.
pub fn palettize_rows(
    weights: &[f32],
    rows: usize,
    cols: usize,
    bits: LutBits,
    importance: Option<&[f32]>,
    max_iters: usize,
) -> PalettizedWeights {
    assert_eq!(weights.len(), rows * cols, "weight slice shape mismatch");
    if let Some(imp) = importance {
        assert_eq!(imp.len(), cols, "importance length must equal cols");
    }

    let k = bits.entries();
    let iters = max_iters.max(1);
    let mut lut = Vec::with_capacity(rows * k);
    let mut indices = vec![0u8; rows * cols];

    if cols == 0 {
        lut.resize(rows * k, half::f16::from_f32(0.0));
        return PalettizedWeights {
            rows,
            cols,
            bits,
            lut,
            indices,
        };
    }

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let dst_idx = &mut indices[r * cols..(r + 1) * cols];

        // Quantile initialization: guarantees every centroid starts on real
        // data mass even in heavy-tailed outlier rows.
        let mut sorted = row.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mut centroids = vec![0.0f32; k];
        for (j, c) in centroids.iter_mut().enumerate() {
            let pos = if k == 1 {
                0
            } else {
                ((j * (cols.saturating_sub(1))) as f64 / (k - 1) as f64).round() as usize
            };
            *c = sorted[pos.min(cols - 1)];
        }

        let mut sums = vec![0.0f64; k];
        let mut w_sums = vec![0.0f64; k];

        for _ in 0..iters {
            sums.fill(0.0);
            w_sums.fill(0.0);
            let mut changed = false;

            for (c_idx, &w) in row.iter().enumerate() {
                // Binary search on sorted centroids for O(log K) nearest neighbor.
                let nearest = nearest_centroid(&centroids, w);
                if dst_idx[c_idx] != nearest as u8 {
                    dst_idx[c_idx] = nearest as u8;
                    changed = true;
                }
                let weight = importance.map_or(1.0f64, |imp| f64::from(imp[c_idx].max(1e-6)));
                sums[nearest] += weight * f64::from(w);
                w_sums[nearest] += weight;
            }

            for j in 0..k {
                if w_sums[j] > 0.0 {
                    centroids[j] = (sums[j] / w_sums[j]) as f32;
                }
            }
            centroids.sort_by(|a, b| a.total_cmp(b));
            if !changed {
                break;
            }
        }

        // Round centroids to exact FP16 values that ANE hardware holds, then do
        // one final assignment pass so every index picks its exact FP16 nearest
        // neighbor.
        let fp16_centroids: Vec<half::f16> =
            centroids.iter().map(|&c| half::f16::from_f32(c)).collect();
        let fp16_f32: Vec<f32> = fp16_centroids.iter().map(|c| c.to_f32()).collect();
        for (c_idx, &w) in row.iter().enumerate() {
            dst_idx[c_idx] = nearest_centroid(&fp16_f32, w) as u8;
        }
        lut.extend_from_slice(&fp16_centroids);
    }

    PalettizedWeights {
        bits,
        rows,
        cols,
        lut,
        indices,
    }
}

fn nearest_centroid(sorted_centroids: &[f32], x: f32) -> usize {
    let idx = sorted_centroids.partition_point(|&c| c < x);
    if idx == 0 {
        0
    } else if idx >= sorted_centroids.len() {
        sorted_centroids.len() - 1
    } else {
        let lo = sorted_centroids[idx - 1];
        let hi = sorted_centroids[idx];
        if (x - lo).abs() <= (hi - x).abs() {
            idx - 1
        } else {
            idx
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut4_and_lut6_pack_roundtrip_and_achieve_target_compression() {
        let rows = 8usize;
        let cols = 2048usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let x = ((i * 37 + 11) % 251) as f32 / 125.0 - 1.0;
                // Add realistic heavy-tail outliers in row 0.
                if i < 16 { x * 6.0 } else { x * 0.4 }
            })
            .collect();

        let p4 = palettize_rows(&weights, rows, cols, LutBits::Lut4, None, 12);
        let p6 = palettize_rows(&weights, rows, cols, LutBits::Lut6, None, 12);

        // Bit packing must be lossless for both LUT4 and LUT6.
        assert_eq!(
            PalettizedWeights::unpack_indices(&p4.pack_indices(), LutBits::Lut4, rows * cols),
            p4.indices
        );
        assert_eq!(
            PalettizedWeights::unpack_indices(&p6.pack_indices(), LutBits::Lut6, rows * cols),
            p6.indices
        );

        // Compression ratios beat INT8 (2x vs FP16).
        assert!(p4.compression_ratio_vs_fp16() > 3.5);
        assert!(p6.compression_ratio_vs_fp16() > 2.1);

        let mse = |recon: &[f32]| -> f64 {
            weights
                .iter()
                .zip(recon)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / weights.len() as f64
        };
        let err4 = mse(&p4.dequantize());
        let err6 = mse(&p6.dequantize());
        assert!(
            err6 < err4,
            "LUT6 MSE ({err6}) should be < LUT4 MSE ({err4})"
        );
        assert!(err4 < 2e-3, "per-channel LUT4 MSE too high: {err4}");
    }

    #[test]
    fn importance_weighted_lut4_reduces_weighted_error_on_salient_channels() {
        let rows = 4usize;
        let cols = 256usize;
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let phase = (r * 19 + c * 7) as f32 * 0.13;
                weights[r * cols + c] = if c < 16 {
                    0.2 * phase.sin()
                } else {
                    4.0 * phase.cos()
                };
            }
        }
        let mut importance = vec![0.01f32; cols];
        for slot in &mut importance[..16] {
            *slot = 500.0;
        }

        let plain = palettize_rows(&weights, rows, cols, LutBits::Lut4, None, 16);
        let weighted = palettize_rows(&weights, rows, cols, LutBits::Lut4, Some(&importance), 16);

        let wmse = |recon: &[f32]| -> f64 {
            let mut sum = 0.0f64;
            for r in 0..rows {
                for c in 0..cols {
                    let d = f64::from(weights[r * cols + c] - recon[r * cols + c]);
                    sum += f64::from(importance[c]) * d * d;
                }
            }
            sum / (rows * cols) as f64
        };
        assert!(
            wmse(&weighted.dequantize()) < wmse(&plain.dequantize()),
            "importance-weighted LUT4 must lower weighted MSE"
        );
    }
}
