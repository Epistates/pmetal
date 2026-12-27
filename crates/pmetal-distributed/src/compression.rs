//! Gradient compression for bandwidth optimization.
//!
//! Provides several compression strategies:
//! - TopK: Keep only the k largest gradients
//! - Random sparsification: Randomly sample gradients
//! - Quantization: Reduce precision (FP16, BF16, INT8, 1-bit)
//! - Error feedback: carry what a step failed to transmit into the next one
//!
//! # Error feedback
//!
//! With error feedback on, the compressor keeps a residual `e`. Each step
//! compresses `g + e` and keeps `e' = (g + e) - decompress(compress(g + e))`,
//! whatever the method, so nothing is lost, only delayed: the sum of what has
//! been transmitted plus the residual always equals the sum of the gradients
//! fed in. Sparsifiers and 1-bit quantizers need it to converge at all.
//!
//! Random sparsification is unbiased on its own (kept values are scaled by
//! `1/p`); with error feedback it keeps values as they are, because the
//! residual already restores what was skipped and rescaling too would count it
//! twice.
//!
//! # Reducing compressed gradients
//!
//! Compressed gradients cannot be summed on the wire by a ring all-reduce
//! (sparse indices and quantized scales do not add). [`all_reduce_compressed`]
//! gathers every rank's compressed gradient, decompresses them in rank order
//! and sums, so every rank ends with the same bits. It moves `N - 1`
//! compressed copies per rank against a ring's `2 (N - 1) / N` full copies,
//! which pays off when the compression ratio exceeds about `N / 2`.
//!
//! References:
//! - Deep Gradient Compression (Lin et al., 2018)
//! - 1-Bit SGD (Seide et al., 2014)

use crate::compress_codec::{
    self, SplitMix64, clamp_fraction, fold_error_feedback, update_error_feedback,
};
use crate::{DistributedBackend, ReduceOp};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

/// Compression strategy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CompressionStrategy {
    /// No compression.
    #[default]
    None,
    /// Keep only the top `ratio` (a fraction in `(0, 1]`) of gradients by
    /// magnitude.
    TopK { ratio: f32 },
    /// Random sparsification keeping each gradient with the given
    /// probability, in `(0, 1]`.
    Random { probability: f32 },
    /// Quantize to lower precision.
    Quantize(QuantizationType),
}

/// Quantization type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum QuantizationType {
    /// FP16 (IEEE half precision), saturating at its largest finite value.
    FP16,
    /// BF16 (Brain float).
    BF16,
    /// 8-bit integer with one scale for the whole tensor.
    INT8,
    /// 1-bit sign only (with scale).
    OneBit,
}

/// Compressed gradient representation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CompressedGradient {
    /// Original size.
    pub original_size: usize,
    /// Compression strategy used.
    pub strategy: CompressionStrategy,
    /// Compressed data.
    pub data: CompressedData,
}

/// Compressed data variants.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CompressedData {
    /// Full precision (no compression).
    Full(Vec<f32>),
    /// Sparse representation (indices + values).
    Sparse { indices: Vec<u32>, values: Vec<f32> },
    /// FP16 quantized.
    FP16(Vec<u16>),
    /// BF16 quantized.
    BF16(Vec<u16>),
    /// INT8 quantized with scale.
    INT8 { data: Vec<i8>, scale: f32 },
    /// 1-bit with scale.
    OneBit { signs: Vec<u8>, scale: f32 },
}

impl CompressedGradient {
    /// Get the compression ratio.
    pub fn compression_ratio(&self) -> f32 {
        let original_bytes = self.original_size * 4;
        let compressed_bytes = self.compressed_bytes();
        original_bytes as f32 / compressed_bytes.max(1) as f32
    }

    /// Get compressed size in bytes.
    pub fn compressed_bytes(&self) -> usize {
        match &self.data {
            CompressedData::Full(v) => v.len() * 4,
            CompressedData::Sparse { indices, values } => indices.len() * 4 + values.len() * 4,
            CompressedData::FP16(v) => v.len() * 2,
            CompressedData::BF16(v) => v.len() * 2,
            CompressedData::INT8 { data, .. } => data.len() + 4,
            CompressedData::OneBit { signs, .. } => signs.len() + 4,
        }
    }

    /// Add the decompressed values to `out`, element by element.
    ///
    /// Indices past `out` (a malformed sparse packet) are ignored, as are
    /// elements past `original_size`.
    pub fn add_to(&self, out: &mut [f32]) {
        let n = self.original_size.min(out.len());
        let dst = &mut out[..n];
        match &self.data {
            CompressedData::Full(v) => compress_codec::add_full_to(v, dst),
            CompressedData::Sparse { indices, values } => {
                compress_codec::add_sparse_to(indices, values, dst);
            }
            CompressedData::FP16(v) => compress_codec::add_fp16_to(v, dst),
            CompressedData::BF16(v) => compress_codec::add_bf16_to(v, dst),
            CompressedData::INT8 { data, scale } => compress_codec::add_int8_to(data, *scale, dst),
            CompressedData::OneBit { signs, scale } => {
                compress_codec::add_onebit_to(signs, *scale, dst);
            }
        }
    }

    /// The decompressed gradient.
    pub fn to_dense(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.original_size];
        self.add_to(&mut out);
        out
    }
}

/// Gradient compressor with error feedback.
pub struct GradientCompressor {
    /// Compression strategy.
    strategy: CompressionStrategy,
    /// Error feedback buffer (accumulated residuals).
    error_feedback: Option<Vec<f32>>,
    /// Whether to use error feedback.
    use_error_feedback: bool,
    /// Source of random masks.
    rng: SplitMix64,
}

impl GradientCompressor {
    /// Create a new compressor.
    ///
    /// A `ratio` or `probability` outside `(0, 1]` is clamped into it (a
    /// non-finite one means "keep everything"), so a bad setting can only
    /// cost bandwidth, never drop the whole gradient.
    pub fn new(strategy: CompressionStrategy, use_error_feedback: bool) -> Self {
        Self::with_seed(strategy, use_error_feedback, 0)
    }

    /// [`new`](Self::new) with a seed for the random masks. Give every rank
    /// its own: ranks that draw the same mask send the same coordinates and
    /// the sum of their sparse gradients is far noisier.
    pub fn with_seed(strategy: CompressionStrategy, use_error_feedback: bool, seed: u64) -> Self {
        let strategy = match strategy {
            CompressionStrategy::TopK { ratio } => CompressionStrategy::TopK {
                ratio: clamp_fraction(ratio),
            },
            CompressionStrategy::Random { probability } => CompressionStrategy::Random {
                probability: clamp_fraction(probability),
            },
            other => other,
        };
        Self {
            strategy,
            error_feedback: None,
            use_error_feedback,
            rng: SplitMix64::new(seed),
        }
    }

    /// The strategy in use.
    pub fn strategy(&self) -> &CompressionStrategy {
        &self.strategy
    }

    /// What has been left untransmitted so far, if error feedback is on and a
    /// step has run.
    pub fn residual(&self) -> Option<&[f32]> {
        self.error_feedback.as_deref()
    }

    /// Compress gradients.
    pub fn compress(&mut self, gradients: &[f32]) -> CompressedGradient {
        let original_size = gradients.len();
        let feedback =
            self.use_error_feedback && !matches!(self.strategy, CompressionStrategy::None);

        // Fold in what earlier steps left behind. A residual for a different
        // tensor length belongs to another buffer; mixing it in would add one
        // parameter's leftovers to another's gradient.
        let working = if feedback {
            let (buf, mismatch) = fold_error_feedback(gradients, self.error_feedback.take());
            if let Some((old_len, new_len)) = mismatch {
                warn!(
                    "gradient length changed from {} to {}: discarding the error-feedback residual",
                    old_len, new_len
                );
            }
            buf
        } else {
            std::borrow::Cow::Borrowed(gradients)
        };

        let data = match &self.strategy {
            CompressionStrategy::None => CompressedData::Full(gradients.to_vec()),
            CompressionStrategy::TopK { ratio } => {
                let (indices, values) = compress_codec::compress_topk(&working, *ratio);
                CompressedData::Sparse { indices, values }
            }
            CompressionStrategy::Random { probability } => {
                let (indices, values) = compress_codec::compress_random(
                    &working,
                    *probability,
                    !feedback,
                    &mut self.rng,
                );
                CompressedData::Sparse { indices, values }
            }
            CompressionStrategy::Quantize(qtype) => match qtype {
                QuantizationType::FP16 => {
                    CompressedData::FP16(compress_codec::compress_fp16(&working))
                }
                QuantizationType::BF16 => {
                    CompressedData::BF16(compress_codec::compress_bf16(&working))
                }
                QuantizationType::INT8 => {
                    let (data, scale) = compress_codec::compress_int8(&working);
                    CompressedData::INT8 { data, scale }
                }
                QuantizationType::OneBit => {
                    let (signs, scale) = compress_codec::compress_onebit(&working);
                    CompressedData::OneBit { signs, scale }
                }
            },
        };
        let result = CompressedGradient {
            original_size,
            strategy: self.strategy.clone(),
            data,
        };

        if feedback {
            // What the receiver will reconstruct, subtracted from what we
            // meant to send: the same rule for every method.
            let residual = update_error_feedback(working, |sent| result.add_to(sent));
            self.error_feedback = Some(residual);
        }

        debug!(
            "Compressed {} floats, ratio={:.2}x",
            original_size,
            result.compression_ratio()
        );

        result
    }

    /// Decompress gradients.
    pub fn decompress(&self, compressed: &CompressedGradient) -> Vec<f32> {
        compressed.to_dense()
    }

    /// Reset error feedback.
    pub fn reset_error_feedback(&mut self) {
        self.error_feedback = None;
    }
}

/// Reduce `data` across the ranks of `backend` using `compressor`, in place.
///
/// Every rank compresses its gradient, all ranks exchange the compressed
/// packets, and each decompresses every packet in rank order and sums them
/// (dividing by the world size for [`ReduceOp::Mean`]). The order is the same
/// on every rank, so the result is identical on every rank down to the bit.
/// A rank's own packet goes through the same decompression as the others', so
/// the error feedback its compressor keeps is exactly what the cluster is
/// missing from it.
///
/// With no compression configured, or a single rank, this is a plain
/// all-reduce and the compressor's state is left alone. Returns the bytes this
/// rank sent.
pub async fn all_reduce_compressed(
    backend: &dyn DistributedBackend,
    compressor: &mut GradientCompressor,
    data: &mut [f32],
    op: ReduceOp,
) -> Result<usize> {
    let world_size = backend.world_size();
    if world_size <= 1 || matches!(compressor.strategy, CompressionStrategy::None) {
        backend.all_reduce_f32(data, op).await?;
        return Ok(data.len() * 4);
    }

    let packet = serialize_compressed(&compressor.compress(data));
    let sent = packet.len();
    let packets = backend.all_gather_bytes(&packet).await?;
    if packets.len() != world_size {
        anyhow::bail!(
            "all_gather_bytes returned {} packets for {world_size} ranks",
            packets.len()
        );
    }

    data.fill(0.0);
    for (rank, bytes) in packets.iter().enumerate() {
        let compressed = deserialize_compressed(bytes).ok_or_else(|| {
            crate::error::DistributedError::Protocol(format!(
                "rank {rank} sent a malformed compressed gradient"
            ))
        })?;
        if compressed.original_size != data.len() {
            anyhow::bail!(
                "rank {rank} compressed {} gradients but this rank has {}",
                compressed.original_size,
                data.len()
            );
        }
        compressed.add_to(data);
    }
    if op == ReduceOp::Mean {
        let divisor = world_size as f32;
        data.iter_mut().for_each(|x| *x /= divisor);
    }
    Ok(sent)
}

/// First byte of a serialized gradient.
const WIRE_MAGIC: u8 = 0xC7;
/// Serialization format version.
const WIRE_VERSION: u8 = 1;
/// Magic, version, strategy tag and the element count.
const WIRE_HEADER: usize = 1 + 1 + 1 + 8;

/// Serialize compressed gradient to bytes.
pub fn serialize_compressed(compressed: &CompressedGradient) -> Vec<u8> {
    let mut result = Vec::with_capacity(WIRE_HEADER + compressed.compressed_bytes() + 8);
    result.push(WIRE_MAGIC);
    result.push(WIRE_VERSION);
    let tag_at = result.len();
    result.push(0);
    result.extend_from_slice(&(compressed.original_size as u64).to_le_bytes());

    let tag = match &compressed.data {
        CompressedData::Full(v) => {
            for f in v {
                result.extend_from_slice(&f.to_le_bytes());
            }
            0u8
        }
        CompressedData::Sparse { indices, values } => {
            result.extend_from_slice(&(indices.len() as u64).to_le_bytes());
            for &idx in indices {
                result.extend_from_slice(&idx.to_le_bytes());
            }
            for &val in values {
                result.extend_from_slice(&val.to_le_bytes());
            }
            1
        }
        CompressedData::FP16(v) => {
            for &x in v {
                result.extend_from_slice(&x.to_le_bytes());
            }
            2
        }
        CompressedData::BF16(v) => {
            for &x in v {
                result.extend_from_slice(&x.to_le_bytes());
            }
            3
        }
        CompressedData::INT8 { data, scale } => {
            result.extend_from_slice(&scale.to_le_bytes());
            result.extend(data.iter().map(|&x| x as u8));
            4
        }
        CompressedData::OneBit { signs, scale } => {
            result.extend_from_slice(&scale.to_le_bytes());
            result.extend_from_slice(signs);
            5
        }
    };
    result[tag_at] = tag;
    result
}

/// Deserialize compressed gradient from bytes.
///
/// Returns `None` for anything that is not exactly a well-formed packet; no
/// allocation is sized from an unchecked length field.
pub fn deserialize_compressed(bytes: &[u8]) -> Option<CompressedGradient> {
    if bytes.len() < WIRE_HEADER || bytes[0] != WIRE_MAGIC || bytes[1] != WIRE_VERSION {
        return None;
    }
    let tag = bytes[2];
    let original_size = usize::try_from(u64::from_le_bytes(bytes[3..11].try_into().ok()?)).ok()?;
    let body = &bytes[WIRE_HEADER..];

    let exact = |per_element: usize, extra: usize| {
        original_size
            .checked_mul(per_element)?
            .checked_add(extra)
            .filter(|&expected| expected == body.len())
    };
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let u16s = |b: &[u8]| -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    };

    let data = match tag {
        0 => {
            exact(4, 0)?;
            CompressedData::Full(f32s(body))
        }
        1 => {
            let count =
                usize::try_from(u64::from_le_bytes(body.get(..8)?.try_into().ok()?)).ok()?;
            let table = count.checked_mul(8)?;
            if body.len() != 8usize.checked_add(table)? || count > original_size {
                return None;
            }
            let indices: Vec<u32> = body[8..8 + count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            if indices.iter().any(|&idx| idx as usize >= original_size) {
                return None;
            }
            CompressedData::Sparse {
                indices,
                values: f32s(&body[8 + count * 4..]),
            }
        }
        2 => {
            exact(2, 0)?;
            CompressedData::FP16(u16s(body))
        }
        3 => {
            exact(2, 0)?;
            CompressedData::BF16(u16s(body))
        }
        4 => {
            exact(1, 4)?;
            CompressedData::INT8 {
                scale: f32::from_le_bytes(body[..4].try_into().ok()?),
                data: body[4..].iter().map(|&x| x as i8).collect(),
            }
        }
        5 => {
            let sign_bytes = original_size.div_ceil(8);
            if body.len() != 4usize.checked_add(sign_bytes)? {
                return None;
            }
            CompressedData::OneBit {
                scale: f32::from_le_bytes(body[..4].try_into().ok()?),
                signs: body[4..].to_vec(),
            }
        }
        _ => return None,
    };

    let strategy = match &data {
        CompressedData::Full(_) => CompressionStrategy::None,
        CompressedData::Sparse { indices, .. } => CompressionStrategy::TopK {
            ratio: if original_size == 0 {
                0.0
            } else {
                indices.len() as f32 / original_size as f32
            },
        },
        CompressedData::FP16(_) => CompressionStrategy::Quantize(QuantizationType::FP16),
        CompressedData::BF16(_) => CompressionStrategy::Quantize(QuantizationType::BF16),
        CompressedData::INT8 { .. } => CompressionStrategy::Quantize(QuantizationType::INT8),
        CompressedData::OneBit { .. } => CompressionStrategy::Quantize(QuantizationType::OneBit),
    };

    Some(CompressedGradient {
        original_size,
        strategy,
        data,
    })
}

#[cfg(test)]
#[path = "compression_tests.rs"]
mod tests;
