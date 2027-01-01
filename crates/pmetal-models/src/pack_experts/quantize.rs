//! Component decoding, format descriptors, pre-quantized copying, and affine quantization writers.

#[allow(unused_imports)]
use super::*;

/// Storage/quantization format descriptor for packed expert records and `.pmex` archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum PackFormat {
    /// MLX affine group-quantized packed `u32` weights with `bf16` scales and biases.
    Affine { bits: PackedBits },
    /// OCP Microscaling FP4 (E2M1 packed 2/byte, group_size=32, UE8M0 scale).
    MxFp4,
    /// NVIDIA FP4 (E2M1 packed 2/byte, group_size=16, E4M3 group scale + f32 global scale).
    NvFp4,
    /// OCP Microscaling FP8 (E4M3 1/byte, group_size=32, UE8M0 scale).
    MxFp8,
    /// Per-row symmetric INT8 with `f32` row scale.
    Int8Row,
    /// Per-row symmetric INT4 (two signed nibbles packed per byte) with `f32` row scale.
    Int4Row,
    /// Lossless 256-stream rANS entropy-coded `int4-row` (`int4-rans256-g0`) with raw `f32` row scale.
    Int4RowRans256,
}

impl PackFormat {
    /// Canonical human-readable format identifier.
    pub fn name(self) -> &'static str {
        match self {
            Self::Affine {
                bits: PackedBits::Two,
            } => "affine-2bit",
            Self::Affine {
                bits: PackedBits::Four,
            } => "affine-4bit",
            Self::Affine {
                bits: PackedBits::Eight,
            } => "affine-8bit",
            Self::Affine {
                bits: PackedBits::Float16,
            } => "affine-f16",
            Self::Affine {
                bits: PackedBits::Float32,
            } => "affine-f32",
            Self::MxFp4 => "mxfp4",
            Self::NvFp4 => "nvfp4",
            Self::MxFp8 => "mxfp8",
            Self::Int8Row => "int8_row",
            Self::Int4Row => "int4_row",
            Self::Int4RowRans256 => "int4-rans256-g0",
        }
    }

    /// Default quantization group size, or `None` for per-row formats.
    pub fn default_group_size(self) -> Option<usize> {
        match self {
            Self::Affine { .. } => Some(64),
            Self::MxFp4 | Self::MxFp8 => Some(32),
            Self::NvFp4 => Some(16),
            Self::Int8Row | Self::Int4Row | Self::Int4RowRans256 => None,
        }
    }

    /// Nominal bit width per quantized weight element.
    pub fn bits_per_elem(self) -> u32 {
        match self {
            Self::Affine { bits } => bits.bit_width(),
            Self::MxFp4 | Self::NvFp4 | Self::Int4Row | Self::Int4RowRans256 => 4,
            Self::MxFp8 | Self::Int8Row => 8,
        }
    }
}

impl std::fmt::Display for PackFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for PackFormat {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "affine-2bit" | "q2" => Ok(Self::Affine {
                bits: PackedBits::Two,
            }),
            "affine-4bit" | "q4" => Ok(Self::Affine {
                bits: PackedBits::Four,
            }),
            "affine-8bit" | "q8" => Ok(Self::Affine {
                bits: PackedBits::Eight,
            }),
            "mxfp4" => Ok(Self::MxFp4),
            "nvfp4" => Ok(Self::NvFp4),
            "mxfp8" => Ok(Self::MxFp8),
            "int8_row" | "int8-row" => Ok(Self::Int8Row),
            "int4_row" | "int4-row" => Ok(Self::Int4Row),
            "int4-rans256-g0" | "int4_row_rans256" | "int4-row-rans256" => Ok(Self::Int4RowRans256),
            other => Err(format!("unknown pack format '{other}'")),
        }
    }
}

/// OCP/NVIDIA FP4 E2M1 lookup table (sign bit at `0x8`, magnitude bits `0..7`).
const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode an IEEE/OCP FP8 E4M3FN byte (`bias = 7`, no infinities, `0x7F`/`0xFF` = NaN).
#[inline]
pub(super) fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (byte >> 3) & 0x0F;
    let mant_bits = byte & 0x07;
    if exp == 0x0F && mant_bits == 0x07 {
        return f32::NAN;
    }
    let mant = f32::from(mant_bits);
    let mag = if exp == 0 {
        (mant / 8.0) * 2f32.powi(-6)
    } else {
        (1.0 + mant / 8.0) * 2f32.powi(i32::from(exp) - 7)
    };
    sign * mag
}

/// Decode an OCP UE8M0 unsigned power-of-two shared exponent scale byte.
#[inline]
pub(super) fn ue8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xFF {
        f32::NAN
    } else {
        2f32.powi(i32::from(byte) - 127)
    }
}

/// Encode `v` to the nearest representable FP4 E2M1 4-bit code.
#[inline]
pub(super) fn f32_to_e2m1(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x8u8 } else { 0u8 };
    let mag = v.abs();
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for (code, &ref_val) in E2M1_LUT[..8].iter().enumerate() {
        let err = (mag - ref_val).abs();
        if err < best_err {
            best_err = err;
            best_code = code as u8;
        }
    }
    sign | best_code
}

/// Encode `v` to the nearest finite FP8 E4M3FN byte.
#[inline]
pub(super) fn f32_to_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = v.abs().min(448.0);
    if mag == 0.0 {
        return sign;
    }
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0..=0x7Eu8 {
        let err = (mag - e4m3_to_f32(code)).abs();
        if err < best_err {
            best_err = err;
            best = code;
        }
    }
    sign | best
}

/// Encode a positive scale `s` to the smallest UE8M0 power-of-two >= `s` (clamped).
#[inline]
pub(super) fn f32_to_ue8m0(s: f32) -> u8 {
    if !s.is_finite() || s <= 0.0 {
        return 127;
    }
    let exp = s.log2().ceil() as i32 + 127;
    exp.clamp(0, 254) as u8
}

/// Encode `[out_dim, in_dim]` f32 weights as OCP MXFP4 (E2M1, group_size=32, UE8M0).
pub(super) fn encode_mxfp4(weights: &[f32], out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<u8>) {
    let packed_cols = in_dim / 2;
    let scale_cols = in_dim.div_ceil(32);
    let mut w_out = vec![0u8; out_dim * packed_cols];
    let mut s_out = vec![127u8; out_dim * scale_cols];
    for r in 0..out_dim {
        for g in 0..scale_cols {
            let c0 = g * 32;
            let c1 = (c0 + 32).min(in_dim);
            let max_abs = weights[r * in_dim + c0..r * in_dim + c1]
                .iter()
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            let sb = f32_to_ue8m0((max_abs / 6.0).max(2f32.powi(-127)));
            let scale = ue8m0_to_f32(sb);
            s_out[r * scale_cols + g] = sb;
            for c in (c0..c1).step_by(2) {
                let lo = f32_to_e2m1(weights[r * in_dim + c] / scale);
                let hi = if c + 1 < c1 {
                    f32_to_e2m1(weights[r * in_dim + c + 1] / scale)
                } else {
                    0
                };
                w_out[r * packed_cols + c / 2] = lo | (hi << 4);
            }
        }
    }
    (w_out, s_out)
}

/// Encode `[out_dim, in_dim]` f32 weights as NVIDIA NVFP4 (E2M1, group_size=16, E4M3 + f32 global).
pub(super) fn encode_nvfp4(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>, f32) {
    let packed_cols = in_dim / 2;
    let scale_cols = in_dim.div_ceil(16);
    let global_max = weights.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let global_scale = if global_max > 0.0 {
        global_max / (6.0 * 448.0)
    } else {
        1.0
    };
    let mut w_out = vec![0u8; out_dim * packed_cols];
    let mut s_out = vec![0u8; out_dim * scale_cols];
    for r in 0..out_dim {
        for g in 0..scale_cols {
            let c0 = g * 16;
            let c1 = (c0 + 16).min(in_dim);
            let max_abs = weights[r * in_dim + c0..r * in_dim + c1]
                .iter()
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            let raw_s = if max_abs > 0.0 {
                max_abs / (6.0 * global_scale)
            } else {
                0.0
            };
            let sb = f32_to_e4m3(raw_s);
            let scale = e4m3_to_f32(sb) * global_scale;
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            s_out[r * scale_cols + g] = sb;
            for c in (c0..c1).step_by(2) {
                let lo = f32_to_e2m1(weights[r * in_dim + c] * inv_scale);
                let hi = if c + 1 < c1 {
                    f32_to_e2m1(weights[r * in_dim + c + 1] * inv_scale)
                } else {
                    0
                };
                w_out[r * packed_cols + c / 2] = lo | (hi << 4);
            }
        }
    }
    (w_out, s_out, global_scale)
}

/// Encode `[out_dim, in_dim]` f32 weights as OCP MXFP8 (E4M3, group_size=32, UE8M0).
pub(super) fn encode_mxfp8(weights: &[f32], out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<u8>) {
    let scale_cols = in_dim.div_ceil(32);
    let mut w_out = vec![0u8; out_dim * in_dim];
    let mut s_out = vec![127u8; out_dim * scale_cols];
    for r in 0..out_dim {
        for g in 0..scale_cols {
            let c0 = g * 32;
            let c1 = (c0 + 32).min(in_dim);
            let max_abs = weights[r * in_dim + c0..r * in_dim + c1]
                .iter()
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            let sb = f32_to_ue8m0((max_abs / 448.0).max(2f32.powi(-127)));
            let scale = ue8m0_to_f32(sb);
            s_out[r * scale_cols + g] = sb;
            for c in c0..c1 {
                w_out[r * in_dim + c] = f32_to_e4m3(weights[r * in_dim + c] / scale);
            }
        }
    }
    (w_out, s_out)
}

/// Encode `[out_dim, in_dim]` f32 weights as per-row symmetric INT8 + `f32` row scale.
pub(super) fn encode_int8_row(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<i8>, Vec<f32>) {
    let mut q_out = vec![0i8; out_dim * in_dim];
    let mut scales = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &weights[r * in_dim..(r + 1) * in_dim];
        let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales[r] = scale;
        let inv = 1.0 / scale;
        for c in 0..in_dim {
            q_out[r * in_dim + c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q_out, scales)
}

/// Decode per-row symmetric INT8 + `f32` row scale back to `f32`.
pub(super) fn decode_int8_row(q: &[i8], scales: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        let s = scales[r];
        for c in 0..in_dim {
            out[r * in_dim + c] = f32::from(q[r * in_dim + c]) * s;
        }
    }
    out
}

/// Encode `[out_dim, in_dim]` f32 weights as per-row symmetric signed INT4 (2/byte) + `f32` row scale.
pub(super) fn encode_int4_row(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<f32>) {
    let packed_cols = in_dim.div_ceil(2);
    let mut q_out = vec![0u8; out_dim * packed_cols];
    let mut scales = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &weights[r * in_dim..(r + 1) * in_dim];
        let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
        scales[r] = scale;
        let inv = 1.0 / scale;
        for c in (0..in_dim).step_by(2) {
            let q0 = ((row[c] * inv).round().clamp(-7.0, 7.0) as i8) & 0x0F;
            let q1 = if c + 1 < in_dim {
                ((row[c + 1] * inv).round().clamp(-7.0, 7.0) as i8) & 0x0F
            } else {
                0
            };
            q_out[r * packed_cols + c / 2] = (q0 as u8) | ((q1 as u8) << 4);
        }
    }
    (q_out, scales)
}

/// Decode per-row symmetric signed INT4 (two's-complement nibbles) + `f32` row scale to `f32`.
pub(super) fn decode_int4_row(q: &[u8], scales: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let packed_cols = in_dim.div_ceil(2);
    let mut out = vec![0.0f32; out_dim * in_dim];
    let sign_ext = |n: u8| -> f32 {
        let v = (n & 0x0F) as i8;
        let signed = if v >= 8 { v - 16 } else { v };
        f32::from(signed)
    };
    for r in 0..out_dim {
        let s = scales[r];
        for c in 0..in_dim {
            let byte = q[r * packed_cols + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            out[r * in_dim + c] = sign_ext(nib) * s;
        }
    }
    out
}

/// Decode OCP MXFP4 (`U8` packed E2M1 + `U8`/`F8_E8M0` UE8M0 scales, gs=32) to `f32`.
pub(super) fn decode_mxfp4_u8_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    key: &str,
) -> Result<(usize, usize, Vec<f32>)> {
    use safetensors::Dtype;
    if weight.dtype != Dtype::U8 {
        bail!(
            "Expected U8 MXFP4 weight for `{key}`, got {:?}",
            weight.dtype
        );
    }
    if !matches!(scales.dtype, Dtype::U8 | Dtype::F8_E8M0) {
        bail!(
            "Expected U8/F8_E8M0 UE8M0 scales for MXFP4 `{key}`, got {:?}",
            scales.dtype
        );
    }
    let out_dim = weight.rows;
    let packed_cols = weight.cols;
    let in_dim = packed_cols * 2;
    let expected_sc = in_dim.div_ceil(32);
    if scales.rows != out_dim || scales.cols != expected_sc {
        bail!(
            "MXFP4 scale shape mismatch for `{key}`: weight [{out_dim}, {packed_cols}] expects scales [{out_dim}, {expected_sc}], got [{}, {}]",
            scales.rows,
            scales.cols
        );
    }
    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let byte = weight.data[r * packed_cols + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let scale = ue8m0_to_f32(scales.data[r * scales.cols + c / 32]);
            out[r * in_dim + c] = E2M1_LUT[usize::from(nib)] * scale;
        }
    }
    Ok((out_dim, in_dim, out))
}

/// Decode NVIDIA NVFP4 (`U8` packed E2M1 + `U8`/`F8_E4M3` scales, gs=16 + optional f32 global) to `f32`.
pub(super) fn decode_nvfp4_u8_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    global_scale: Option<f32>,
    key: &str,
) -> Result<(usize, usize, Vec<f32>)> {
    use safetensors::Dtype;
    if weight.dtype != Dtype::U8 {
        bail!(
            "Expected U8 NVFP4 weight for `{key}`, got {:?}",
            weight.dtype
        );
    }
    if !matches!(scales.dtype, Dtype::U8 | Dtype::F8_E4M3) {
        bail!(
            "Expected U8/F8_E4M3 E4M3 scales for NVFP4 `{key}`, got {:?}",
            scales.dtype
        );
    }
    let out_dim = weight.rows;
    let packed_cols = weight.cols;
    let in_dim = packed_cols * 2;
    let expected_sc = in_dim.div_ceil(16);
    if scales.rows != out_dim || scales.cols != expected_sc {
        bail!(
            "NVFP4 scale shape mismatch for `{key}`: weight [{out_dim}, {packed_cols}] expects scales [{out_dim}, {expected_sc}], got [{}, {}]",
            scales.rows,
            scales.cols
        );
    }
    let gs = global_scale.unwrap_or(1.0);
    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let byte = weight.data[r * packed_cols + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let scale = e4m3_to_f32(scales.data[r * scales.cols + c / 16]) * gs;
            out[r * in_dim + c] = E2M1_LUT[usize::from(nib)] * scale;
        }
    }
    Ok((out_dim, in_dim, out))
}

/// Decode OCP MXFP8 / block-scaled FP8 (`U8`/`F8_E4M3` weights + UE8M0 or float scales) to `f32`.
pub(super) fn decode_mxfp8_u8_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    key: &str,
) -> Result<(usize, usize, Vec<f32>)> {
    use safetensors::Dtype;
    if !matches!(weight.dtype, Dtype::U8 | Dtype::F8_E4M3) {
        bail!(
            "Expected U8/F8_E4M3 FP8 weight for `{key}`, got {:?}",
            weight.dtype
        );
    }
    let out_dim = weight.rows;
    let in_dim = weight.cols;
    let scales_f32: Vec<f32> = match scales.dtype {
        Dtype::U8 | Dtype::F8_E8M0 => scales.data.iter().map(|&b| ue8m0_to_f32(b)).collect(),
        Dtype::F8_E4M3 => scales.data.iter().map(|&b| e4m3_to_f32(b)).collect(),
        Dtype::F32 | Dtype::BF16 | Dtype::F16 => {
            decode_scalar_slice_to_f32(scales.dtype, &scales.data, key)?
        }
        other => bail!("Unsupported FP8 scale dtype {other:?} for `{key}`"),
    };
    if scales_f32.is_empty() || scales.rows == 0 || scales.cols == 0 {
        bail!("Empty scale tensor for FP8 weight `{key}`");
    }
    let mut out = vec![0.0f32; out_dim * in_dim];
    if scales_f32.len() == 1 {
        let s = scales_f32[0];
        for i in 0..out_dim * in_dim {
            out[i] = e4m3_to_f32(weight.data[i]) * s;
        }
    } else if scales.rows == out_dim {
        let group_cols = in_dim.div_ceil(scales.cols);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let sc = (c / group_cols).min(scales.cols - 1);
                out[r * in_dim + c] =
                    e4m3_to_f32(weight.data[r * in_dim + c]) * scales_f32[r * scales.cols + sc];
            }
        }
    } else {
        let block_rows = out_dim.div_ceil(scales.rows);
        let block_cols = in_dim.div_ceil(scales.cols);
        for r in 0..out_dim {
            let sr = (r / block_rows).min(scales.rows - 1);
            for c in 0..in_dim {
                let sc = (c / block_cols).min(scales.cols - 1);
                out[r * in_dim + c] =
                    e4m3_to_f32(weight.data[r * in_dim + c]) * scales_f32[sr * scales.cols + sc];
            }
        }
    }
    Ok((out_dim, in_dim, out))
}

/// Encoded bytes for a single expert matrix across any [`PackFormat`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedExpertMatrix {
    pub format: PackFormat,
    pub out_dim: usize,
    pub in_dim: usize,
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
    pub global_scale: Option<f32>,
}

/// Encode `[out_dim, in_dim]` f32 weights into the wire layout of `format`.
pub fn encode_expert_matrix(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
    format: PackFormat,
    group_size: Option<usize>,
) -> Result<EncodedExpertMatrix> {
    let expected = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| anyhow::anyhow!("expert matrix shape overflow: [{out_dim}, {in_dim}]"))?;
    if weights.len() != expected {
        bail!(
            "expert matrix length mismatch: expected {expected} ({out_dim}x{in_dim}), got {}",
            weights.len()
        );
    }
    match format {
        PackFormat::MxFp4 => {
            if !in_dim.is_multiple_of(2) {
                bail!("MxFp4 requires even in_dim, got {in_dim}");
            }
            let (w, s) = encode_mxfp4(weights, out_dim, in_dim);
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: w,
                scales: s,
                biases: Vec::new(),
                global_scale: None,
            })
        }
        PackFormat::NvFp4 => {
            if !in_dim.is_multiple_of(2) {
                bail!("NvFp4 requires even in_dim, got {in_dim}");
            }
            let (w, s, gs) = encode_nvfp4(weights, out_dim, in_dim);
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: w,
                scales: s,
                biases: Vec::new(),
                global_scale: Some(gs),
            })
        }
        PackFormat::MxFp8 => {
            let (w, s) = encode_mxfp8(weights, out_dim, in_dim);
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: w,
                scales: s,
                biases: Vec::new(),
                global_scale: None,
            })
        }
        PackFormat::Int8Row => {
            let (q, scales) = encode_int8_row(weights, out_dim, in_dim);
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: q.into_iter().map(|v| v as u8).collect(),
                scales: scales.into_iter().flat_map(f32::to_le_bytes).collect(),
                biases: Vec::new(),
                global_scale: None,
            })
        }
        PackFormat::Int4Row => {
            let (q, scales) = encode_int4_row(weights, out_dim, in_dim);
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: q,
                scales: scales.into_iter().flat_map(f32::to_le_bytes).collect(),
                biases: Vec::new(),
                global_scale: None,
            })
        }
        PackFormat::Int4RowRans256 => {
            let (q, scales) = encode_int4_row(weights, out_dim, in_dim);
            let n_symbols = (out_dim as u64)
                .checked_mul(in_dim as u64)
                .ok_or_else(|| anyhow::anyhow!("int4-rans256-g0 symbol count overflow"))?;
            let packed_bytes_per_row = in_dim.div_ceil(2);
            // Flatten into contiguous low-nibble-first symbols (dropping row pad if odd in_dim).
            let mut nibbles = Vec::with_capacity(out_dim * in_dim);
            for r in 0..out_dim {
                let row = &q[r * packed_bytes_per_row..(r + 1) * packed_bytes_per_row];
                for c in 0..in_dim {
                    let byte = row[c / 2];
                    nibbles.push(if c % 2 == 0 { byte & 0x0F } else { byte >> 4 });
                }
            }
            let mut hist = [0u64; crate::pack_experts::RANS_ALPHABET];
            for &s in &nibbles {
                hist[usize::from(s & 0x0F)] += 1;
            }
            let table = crate::pack_experts::RansTable::from_histogram(&hist)
                .map_err(|e| anyhow::anyhow!("failed to build rANS table: {e}"))?;
            let record = crate::pack_experts::encode_nibbles(&nibbles, &table)
                .map_err(|e| anyhow::anyhow!("failed to rANS-encode matrix: {e}"))?;
            debug_assert_eq!(n_symbols, nibbles.len() as u64);
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: record,
                scales: scales.into_iter().flat_map(f32::to_le_bytes).collect(),
                biases: table.to_metadata_json().into_bytes(),
                global_scale: None,
            })
        }
        PackFormat::Affine {
            bits: PackedBits::Float16,
        } => {
            let raw: Vec<u8> = weights
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect();
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: raw,
                scales: Vec::new(),
                biases: Vec::new(),
                global_scale: None,
            })
        }
        PackFormat::Affine {
            bits: PackedBits::Float32,
        } => {
            let raw: Vec<u8> = weights.iter().flat_map(|&v| v.to_le_bytes()).collect();
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: raw,
                scales: Vec::new(),
                biases: Vec::new(),
                global_scale: None,
            })
        }
        PackFormat::Affine { bits } => {
            let gs = group_size.or(format.default_group_size()).unwrap_or(64);
            let pf = bits.pack_factor();
            let bit_width = bits.bit_width();
            if gs == 0 || !in_dim.is_multiple_of(pf) {
                bail!("Affine {bits:?} requires group_size > 0 and in_dim % {pf} == 0");
            }
            let max_q = ((1u32 << bit_width) - 1) as f32;
            let n_groups = in_dim.div_ceil(gs);
            let packed_cols = in_dim / pf;
            let mut packed_w = vec![0u32; out_dim * packed_cols];
            let mut scales_bf16 = vec![0u16; out_dim * n_groups];
            let mut biases_bf16 = vec![0u16; out_dim * n_groups];
            for r in 0..out_dim {
                let row_base = r * in_dim;
                for g in 0..n_groups {
                    let c0 = g * gs;
                    let c1 = (c0 + gs).min(in_dim);
                    let slice = &weights[row_base + c0..row_base + c1];
                    let mut w_min = f32::INFINITY;
                    let mut w_max = f32::NEG_INFINITY;
                    for &v in slice {
                        w_min = w_min.min(v);
                        w_max = w_max.max(v);
                    }
                    if w_min == w_max {
                        w_max = w_min + 1e-6;
                    }
                    let sb = f32_to_bf16((w_max - w_min) / max_q);
                    let bb = f32_to_bf16(w_min);
                    scales_bf16[r * n_groups + g] = sb;
                    biases_bf16[r * n_groups + g] = bb;
                    let scale = f32::from_bits((sb as u32) << 16);
                    let bias = f32::from_bits((bb as u32) << 16);
                    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                    let pcol0 = c0 / pf;
                    let words = slice.len().div_ceil(pf);
                    for u in 0..words {
                        let mut word = 0u32;
                        for lane in 0..pf {
                            let c = c0 + u * pf + lane;
                            if c >= c1 {
                                break;
                            }
                            let q = ((weights[row_base + c] - bias) * inv)
                                .round()
                                .clamp(0.0, max_q) as u32;
                            word |= q << (lane as u32 * bit_width);
                        }
                        packed_w[r * packed_cols + pcol0 + u] = word;
                    }
                }
            }
            Ok(EncodedExpertMatrix {
                format,
                out_dim,
                in_dim,
                weights: u32_slice_to_bytes(&packed_w),
                scales: u16_slice_to_bytes(&scales_bf16),
                biases: u16_slice_to_bytes(&biases_bf16),
                global_scale: None,
            })
        }
    }
}

/// Decode a packed expert matrix of any [`PackFormat`] back to row-major `f32`.
#[allow(clippy::too_many_arguments)]
pub fn decode_expert_matrix(
    format: PackFormat,
    out_dim: usize,
    in_dim: usize,
    weights: &[u8],
    scales: &[u8],
    biases: &[u8],
    global_scale: Option<f32>,
    group_size: Option<usize>,
) -> Result<Vec<f32>> {
    match format {
        PackFormat::MxFp4 => {
            if !in_dim.is_multiple_of(2) {
                bail!("MxFp4 requires even in_dim, got {in_dim}");
            }
            let w_view = MatrixDataView {
                dtype: safetensors::Dtype::U8,
                rows: out_dim,
                cols: in_dim / 2,
                data: weights.to_vec(),
            };
            let s_view = MatrixDataView {
                dtype: safetensors::Dtype::U8,
                rows: out_dim,
                cols: in_dim.div_ceil(32),
                data: scales.to_vec(),
            };
            Ok(decode_mxfp4_u8_to_f32(&w_view, &s_view, "pmex")?.2)
        }
        PackFormat::NvFp4 => {
            if !in_dim.is_multiple_of(2) {
                bail!("NvFp4 requires even in_dim, got {in_dim}");
            }
            let w_view = MatrixDataView {
                dtype: safetensors::Dtype::U8,
                rows: out_dim,
                cols: in_dim / 2,
                data: weights.to_vec(),
            };
            let s_view = MatrixDataView {
                dtype: safetensors::Dtype::U8,
                rows: out_dim,
                cols: in_dim.div_ceil(16),
                data: scales.to_vec(),
            };
            Ok(decode_nvfp4_u8_to_f32(&w_view, &s_view, global_scale, "pmex")?.2)
        }
        PackFormat::MxFp8 => {
            let w_view = MatrixDataView {
                dtype: safetensors::Dtype::U8,
                rows: out_dim,
                cols: in_dim,
                data: weights.to_vec(),
            };
            let s_view = MatrixDataView {
                dtype: safetensors::Dtype::U8,
                rows: out_dim,
                cols: in_dim.div_ceil(32),
                data: scales.to_vec(),
            };
            Ok(decode_mxfp8_u8_to_f32(&w_view, &s_view, "pmex")?.2)
        }
        PackFormat::Int8Row => {
            let expected_w = out_dim * in_dim;
            let expected_s = out_dim * 4;
            if weights.len() != expected_w {
                bail!(
                    "Int8Row weight size mismatch: expected {expected_w}, got {}",
                    weights.len()
                );
            }
            if scales.len() != expected_s {
                bail!(
                    "Int8Row scale size mismatch: expected {expected_s}, got {}",
                    scales.len()
                );
            }
            let q: Vec<i8> = weights.iter().map(|&b| b as i8).collect();
            let s = decode_scalar_slice_to_f32(safetensors::Dtype::F32, scales, "pmex")?;
            Ok(decode_int8_row(&q, &s, out_dim, in_dim))
        }
        PackFormat::Int4Row => {
            let expected_w = out_dim * in_dim.div_ceil(2);
            let expected_s = out_dim * 4;
            if weights.len() != expected_w {
                bail!(
                    "Int4Row weight size mismatch: expected {expected_w}, got {}",
                    weights.len()
                );
            }
            if scales.len() != expected_s {
                bail!(
                    "Int4Row scale size mismatch: expected {expected_s}, got {}",
                    scales.len()
                );
            }
            let s = decode_scalar_slice_to_f32(safetensors::Dtype::F32, scales, "pmex")?;
            Ok(decode_int4_row(weights, &s, out_dim, in_dim))
        }
        PackFormat::Int4RowRans256 => {
            let expected_s = out_dim * 4;
            if scales.len() != expected_s {
                bail!(
                    "Int4RowRans256 scale size mismatch: expected {expected_s}, got {}",
                    scales.len()
                );
            }
            let table_json = std::str::from_utf8(biases)
                .context("Int4RowRans256 requires UTF-8 JSON table metadata in biases")?;
            let table = crate::pack_experts::RansTable::from_metadata_json(table_json)
                .map_err(|e| anyhow::anyhow!("invalid Int4RowRans256 table: {e}"))?;
            let packed_flat = crate::pack_experts::decode_record_checked(weights, &table)
                .map_err(|e| anyhow::anyhow!("failed to decode Int4RowRans256 record: {e}"))?;
            let s = decode_scalar_slice_to_f32(safetensors::Dtype::F32, scales, "pmex")?;
            let mut out = vec![0.0f32; out_dim * in_dim];
            for (r, &scale) in s.iter().enumerate().take(out_dim) {
                for c in 0..in_dim {
                    let idx = r * in_dim + c;
                    let byte = packed_flat[idx / 2];
                    let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let q = if raw >= 8 {
                        i32::from(raw) - 16
                    } else {
                        i32::from(raw)
                    };
                    out[idx] = q as f32 * scale;
                }
            }
            Ok(out)
        }
        PackFormat::Affine {
            bits: PackedBits::Float16,
        } => decode_scalar_slice_to_f32(safetensors::Dtype::F16, weights, "pmex"),
        PackFormat::Affine {
            bits: PackedBits::Float32,
        } => decode_scalar_slice_to_f32(safetensors::Dtype::F32, weights, "pmex"),
        PackFormat::Affine { bits } => {
            let gs = group_size.or(format.default_group_size()).unwrap_or(64);
            let pf = bits.pack_factor();
            if gs == 0 || !in_dim.is_multiple_of(pf) {
                bail!("Affine {bits:?} requires group_size > 0 and in_dim % {pf} == 0");
            }
            let n_groups = in_dim.div_ceil(gs);
            let w_view = MatrixDataView {
                dtype: safetensors::Dtype::U32,
                rows: out_dim,
                cols: in_dim / pf,
                data: weights.to_vec(),
            };
            let s_view = MatrixDataView {
                dtype: safetensors::Dtype::BF16,
                rows: out_dim,
                cols: n_groups,
                data: scales.to_vec(),
            };
            let b_view = (!biases.is_empty()).then(|| MatrixDataView {
                dtype: safetensors::Dtype::BF16,
                rows: out_dim,
                cols: n_groups,
                data: biases.to_vec(),
            });
            Ok(decode_affine_to_f32(
                &w_view,
                &s_view,
                b_view.as_ref(),
                "pmex",
                bits.bit_width(),
                gs,
            )?
            .2)
        }
    }
}

/// Infer the pre-quantized U8/FP8 format from weight/scale geometry and optional hint.
#[allow(clippy::too_many_arguments)]
pub(super) fn infer_u8_pack_format(
    weight_dtype: safetensors::Dtype,
    weight_cols: usize,
    scale_rows: usize,
    scale_cols: usize,
    weight_rows: usize,
    scales_dtype: safetensors::Dtype,
    has_global_scale: bool,
    hint: Option<PackFormat>,
) -> Result<PackFormat> {
    if let Some(
        fmt @ (PackFormat::MxFp4
        | PackFormat::NvFp4
        | PackFormat::MxFp8
        | PackFormat::Int8Row
        | PackFormat::Int4Row
        | PackFormat::Int4RowRans256),
    ) = hint
    {
        return Ok(fmt);
    }
    if weight_dtype == safetensors::Dtype::F8_E4M3 {
        return Ok(PackFormat::MxFp8);
    }
    if scale_rows == weight_rows && scale_cols.saturating_mul(8) == weight_cols {
        return Ok(PackFormat::NvFp4);
    }
    if has_global_scale && scales_dtype == safetensors::Dtype::F8_E4M3 {
        return Ok(PackFormat::NvFp4);
    }
    if scale_rows == weight_rows && scale_cols.saturating_mul(16) == weight_cols {
        return Ok(PackFormat::MxFp4);
    }
    if (scale_rows == 1 && scale_cols == 1)
        || (scale_rows == weight_rows && scale_cols.saturating_mul(32) == weight_cols)
        || (scale_rows < weight_rows && scale_cols < weight_cols)
    {
        return Ok(PackFormat::MxFp8);
    }
    bail!(
        "Cannot infer U8 FP4/FP8 format from weight [{weight_rows}, {weight_cols}] and scales [{scale_rows}, {scale_cols}] ({scales_dtype:?})"
    )
}

/// Decode a pre-quantized U8/F8_E4M3 expert weight matrix using sibling scale tensors.
pub(super) fn decode_u8_expert_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    global_scale: Option<f32>,
    key: &str,
    format_hint: Option<PackFormat>,
) -> Result<(usize, usize, Vec<f32>)> {
    let format = infer_u8_pack_format(
        weight.dtype,
        weight.cols,
        scales.rows,
        scales.cols,
        weight.rows,
        scales.dtype,
        global_scale.is_some(),
        format_hint,
    )?;
    match format {
        PackFormat::MxFp4 => decode_mxfp4_u8_to_f32(weight, scales, key),
        PackFormat::NvFp4 => decode_nvfp4_u8_to_f32(weight, scales, global_scale, key),
        PackFormat::MxFp8 => decode_mxfp8_u8_to_f32(weight, scales, key),
        PackFormat::Int8Row => {
            if scales.dtype != safetensors::Dtype::F32
                || scales.rows != weight.rows
                || scales.cols != 1
            {
                bail!(
                    "Int8Row scale mismatch for `{key}`: expected [{}, 1] F32, got [{}, {}] ({:?})",
                    weight.rows,
                    scales.rows,
                    scales.cols,
                    scales.dtype
                );
            }
            let q: Vec<i8> = weight.data.iter().map(|&b| b as i8).collect();
            let s = decode_scalar_slice_to_f32(scales.dtype, &scales.data, key)?;
            Ok((
                weight.rows,
                weight.cols,
                decode_int8_row(&q, &s, weight.rows, weight.cols),
            ))
        }
        PackFormat::Int4Row => {
            if scales.dtype != safetensors::Dtype::F32
                || scales.rows != weight.rows
                || scales.cols != 1
            {
                bail!(
                    "Int4Row scale mismatch for `{key}`: expected [{}, 1] F32, got [{}, {}] ({:?})",
                    weight.rows,
                    scales.rows,
                    scales.cols,
                    scales.dtype
                );
            }
            let in_dim = weight.cols * 2;
            let s = decode_scalar_slice_to_f32(scales.dtype, &scales.data, key)?;
            Ok((
                weight.rows,
                in_dim,
                decode_int4_row(&weight.data, &s, weight.rows, in_dim),
            ))
        }
        PackFormat::Int4RowRans256 => bail!(
            "int4-rans256-g0 tensor `{key}` requires shard metadata table (`{}`) and must take the rANS decode path ahead of byte-arithmetic inference",
            crate::pack_experts::RANS_TABLE_KEY
        ),
        other => bail!("Unsupported U8 expert format {other} for `{key}`"),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Component write helpers
// ─────────────────────────────────────────────────────────────────────────────

pub(super) fn ensure_shard_reader<'a>(
    sn: &str,
    model_dir: &Path,
    shard_readers: &'a mut HashMap<String, ShardReader>,
) -> Result<&'a mut ShardReader> {
    const MAX_OPEN_SHARDS: usize = 64;
    if !shard_readers.contains_key(sn) {
        if shard_readers.len() >= MAX_OPEN_SHARDS
            && let Some(evict) = shard_readers.keys().next().cloned()
        {
            shard_readers.remove(&evict);
        }
        let sn_path = Path::new(sn);
        if sn_path.is_absolute()
            || sn_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            bail!(
                "Unsafe shard path `{sn}` in safetensors index escapes {}",
                model_dir.display()
            );
        }
        let shard_path = model_dir.join(sn_path);
        let reader = ShardReader::open(&shard_path)?;
        shard_readers.insert(sn.to_string(), reader);
    }
    Ok(shard_readers
        .get_mut(sn)
        .expect("shard just inserted into cache"))
}

/// Copy raw pre-quantized tensor bytes (verbatim for `U32` weights / `BF16` scales & biases,
/// converting `F16` scales/biases to `BF16` as needed).
pub(super) fn copy_prequantized_component(
    file: &mut fs::File,
    shard_reader: &mut ShardReader,
    source: &TensorSource,
    field: ComponentField,
    component: &ExpertComponent,
    file_offset: u64,
) -> Result<()> {
    if let Some(ref slice) = source.slice
        && (slice.transpose || slice.interleave_phase.is_some())
    {
        bail!(
            "Pre-quantized transposed/interleaved expert slices are not supported for `{}`",
            source.key
        );
    }

    match shard_reader.read_matrix_data(source)? {
        Some(view) => {
            let data = if matches!(field, ComponentField::Scales | ComponentField::Biases)
                && view.dtype == safetensors::Dtype::F16
            {
                let bf16: Vec<u16> = view
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32_to_bf16(f16_to_f32(u16::from_le_bytes(*b))))
                    .collect();
                u16_slice_to_bytes(&bf16)
            } else {
                view.data
            };
            if data.len() != component.size {
                bail!(
                    "Size mismatch for `{}`: layout expects {} bytes, tensor has {} bytes",
                    source.key,
                    component.size,
                    data.len()
                );
            }
            file.seek(std::io::SeekFrom::Start(file_offset))?;
            file.write_all(&data)?;
        }
        None => {
            write_zeros(file, file_offset, component.size)?;
        }
    }

    Ok(())
}

pub(super) fn decode_scalar_slice_to_f32(
    dtype: safetensors::Dtype,
    raw: &[u8],
    key: &str,
) -> Result<Vec<f32>> {
    use safetensors::Dtype;
    match dtype {
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        dt => bail!("Unsupported dtype {dt:?} for tensor `{key}`"),
    }
}

pub(super) fn decode_affine_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    biases: Option<&MatrixDataView>,
    key: &str,
    bits: u32,
    group_size: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    if weight.dtype != safetensors::Dtype::U32 {
        bail!(
            "Expected U32 packed weight for `{key}`, got {:?}",
            weight.dtype
        );
    }
    let pf = 32 / bits as usize;
    let out_dim = weight.rows;
    let packed_cols = weight.cols;
    let in_dim = packed_cols * pf;
    let n_groups = in_dim.div_ceil(group_size);
    let mask = (1u32 << bits) - 1;

    let words: Vec<u32> = weight
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let scales_f32 = decode_scalar_slice_to_f32(scales.dtype, &scales.data, key)?;
    let biases_f32 = match biases {
        Some(b) => decode_scalar_slice_to_f32(b.dtype, &b.data, key)?,
        None => vec![0.0f32; out_dim * n_groups],
    };

    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let word = words[r * packed_cols + c / pf];
            let shift = (c % pf) as u32 * bits;
            let q = ((word >> shift) & mask) as f32;
            let g = r * n_groups + c / group_size;
            out[r * in_dim + c] = q * scales_f32[g] + biases_f32[g];
        }
    }
    Ok((out_dim, in_dim, out))
}

pub(super) fn quantize_and_write_source(
    file: &mut fs::File,
    shard_reader: &mut ShardReader,
    source: &TensorSource,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let view = shard_reader
        .read_matrix_data(source)?
        .ok_or_else(|| anyhow::anyhow!("Tensor not found: `{}`", source.key))?;
    quantize_and_write_matrix(
        file,
        &view,
        &source.key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

pub(super) fn quantize_and_write_matrix(
    file: &mut fs::File,
    view: &MatrixDataView,
    weight_key: &str,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    if matches!(
        view.dtype,
        safetensors::Dtype::U8 | safetensors::Dtype::F8_E4M3
    ) {
        bail!(
            "Unscaled U8/FP8 expert tensor `{weight_key}` cannot be repacked without its sibling \
             .scales / .weight_scale_inv / .weight_scale tensor"
        );
    }
    let weights_f32 = decode_scalar_slice_to_f32(view.dtype, &view.data, weight_key)?;
    quantize_and_write_f32(
        file,
        &weights_f32,
        view.rows,
        view.cols,
        weight_key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_and_write_u8_matrix(
    file: &mut fs::File,
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    global_scale: Option<f32>,
    weight_key: &str,
    format_hint: Option<PackFormat>,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let (out_dim, in_dim, weights_f32) =
        decode_u8_expert_to_f32(weight, scales, global_scale, weight_key, format_hint)?;
    quantize_and_write_f32(
        file,
        &weights_f32,
        out_dim,
        in_dim,
        weight_key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_and_write_f32(
    file: &mut fs::File,
    weights_f32: &[f32],
    out_dim: usize,
    in_dim: usize,
    weight_key: &str,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let pf = bits.pack_factor(); // values packed per uint32
    let bit_width = bits.bit_width();
    let max_q = ((1u32 << bit_width) - 1) as f32;

    // Derived dimensions.
    let n_groups_per_row = in_dim.div_ceil(group_size);
    // packed_cols assumes in_dim is divisible by pf (guaranteed by model design).
    let packed_cols = in_dim / pf;
    let weight_u32_count = out_dim * packed_cols;
    let sb_count = out_dim * n_groups_per_row; // scales / biases count

    let mut packed_weight = vec![0u32; weight_u32_count];
    let mut scales_bf16 = vec![0u16; sb_count];
    let mut biases_bf16 = vec![0u16; sb_count];

    let quantize_row = |row: usize, w_out: &mut [u32], s_out: &mut [u16], b_out: &mut [u16]| {
        let row_base = row * in_dim;
        for g in 0..n_groups_per_row {
            let col_start = g * group_size;
            let col_end = (col_start + group_size).min(in_dim);
            let group_slice = &weights_f32[row_base + col_start..row_base + col_end];

            // Compute per-group affine parameters.
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for &w in group_slice {
                if w < w_min {
                    w_min = w;
                }
                if w > w_max {
                    w_max = w;
                }
            }
            if w_min == w_max {
                // Constant group — use a tiny non-zero range to avoid NaN.
                w_max = w_min + 1e-6;
            }
            let scale_f32 = (w_max - w_min) / max_q;
            let bias_f32 = w_min;

            let scale_bf16 = f32_to_bf16(scale_f32);
            let bias_bf16 = f32_to_bf16(bias_f32);
            s_out[g] = scale_bf16;
            b_out[g] = bias_bf16;

            // Quantize using the BF16-rounded scale and bias that MLX will
            // actually decode at runtime, avoiding systematic rounding drift.
            let scale = f32::from_bits((scale_bf16 as u32) << 16);
            let bias = f32::from_bits((bias_bf16 as u32) << 16);
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

            // Pack quantized values into uint32 words.
            let packed_col_start = col_start / pf;
            let u32_count_this_group = group_slice.len().div_ceil(pf);

            for u in 0..u32_count_this_group {
                let mut word: u32 = 0;
                let packed_col = packed_col_start + u;
                for b_bit in 0..pf {
                    let col_idx = col_start + u * pf + b_bit;
                    if col_idx >= col_end {
                        break;
                    }
                    let w = weights_f32[row_base + col_idx];
                    let q = ((w - bias) * inv_scale).round().clamp(0.0, max_q) as u32;
                    word |= q << (b_bit as u32 * bit_width);
                }
                if packed_col < packed_cols {
                    w_out[packed_col] = word;
                }
            }
        }
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(out_dim);
    if threads > 1 && out_dim >= 16 && packed_cols > 0 && n_groups_per_row > 0 {
        let rows_per_chunk = out_dim.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut w_rest = packed_weight.as_mut_slice();
            let mut s_rest = scales_bf16.as_mut_slice();
            let mut b_rest = biases_bf16.as_mut_slice();
            let mut start_row = 0;
            while start_row < out_dim {
                let chunk_rows = rows_per_chunk.min(out_dim - start_row);
                let (w_chunk, w_tail) = w_rest.split_at_mut(chunk_rows * packed_cols);
                let (s_chunk, s_tail) = s_rest.split_at_mut(chunk_rows * n_groups_per_row);
                let (b_chunk, b_tail) = b_rest.split_at_mut(chunk_rows * n_groups_per_row);
                w_rest = w_tail;
                s_rest = s_tail;
                b_rest = b_tail;
                let base_row = start_row;
                scope.spawn(move || {
                    for local in 0..chunk_rows {
                        let w_row = &mut w_chunk[local * packed_cols..(local + 1) * packed_cols];
                        let s_row =
                            &mut s_chunk[local * n_groups_per_row..(local + 1) * n_groups_per_row];
                        let b_row =
                            &mut b_chunk[local * n_groups_per_row..(local + 1) * n_groups_per_row];
                        quantize_row(base_row + local, w_row, s_row, b_row);
                    }
                });
                start_row += chunk_rows;
            }
        });
    } else {
        for row in 0..out_dim {
            let w_row = &mut packed_weight[row * packed_cols..(row + 1) * packed_cols];
            let s_row = &mut scales_bf16[row * n_groups_per_row..(row + 1) * n_groups_per_row];
            let b_row = &mut biases_bf16[row * n_groups_per_row..(row + 1) * n_groups_per_row];
            quantize_row(row, w_row, s_row, b_row);
        }
    }

    // Validate that computed sizes match the layout descriptor.
    let weight_bytes = weight_u32_count * 4;
    if weight_bytes != weight_component.size {
        bail!(
            "Quantized weight byte count {weight_bytes} != layout expects {} \
             for `{weight_key}`",
            weight_component.size
        );
    }
    let scales_bytes = sb_count * 2;

    // Write weight, scales, biases contiguously at their layout offsets.
    file.seek(std::io::SeekFrom::Start(weight_file_offset))?;
    file.write_all(&u32_slice_to_bytes(&packed_weight))?;

    let scales_offset = weight_file_offset + weight_bytes as u64;
    file.seek(std::io::SeekFrom::Start(scales_offset))?;
    file.write_all(&u16_slice_to_bytes(&scales_bf16))?;

    let biases_offset = scales_offset + scales_bytes as u64;
    file.seek(std::io::SeekFrom::Start(biases_offset))?;
    file.write_all(&u16_slice_to_bytes(&biases_bf16))?;

    Ok(())
}
