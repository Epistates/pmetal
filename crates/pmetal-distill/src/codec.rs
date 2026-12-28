//! Pure-std binary shard record codec and per-row affine quantizer for offline
//! logit caches.
//!
//! Contains zero external crate dependencies so it can be benchmarked and tested
//! standalone while serving `offline.rs` directly inside `pmetal-distill`.

use std::fmt;

/// Error returned by the binary logit-cache record codec and validators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError(pub String);

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodecError {}

/// Magic bytes identifying a PMetal sharded binary logit-cache file (`shard_XXXXXX.pmcache`).
pub const SHARD_MAGIC: [u8; 8] = *b"PMLOGIT1";

/// Current binary format version for sharded mmap logit-cache files.
pub const SHARD_FORMAT_VERSION: u32 = 1;

/// Fixed byte length of a shard header.
pub const SHARD_HEADER_LEN: usize = 48;

/// Fixed byte length of a shard index entry.
pub const SHARD_INDEX_ENTRY_LEN: usize = 24;

/// Binary record tag for [`CompressedLogits::Full`].
pub const RECORD_TAG_FULL: u8 = 1;
/// Binary record tag for [`CompressedLogits::TopKSparse`].
pub const RECORD_TAG_TOPK_SPARSE: u8 = 2;
/// Binary record tag for [`CompressedLogits::Int8PerToken`].
pub const RECORD_TAG_INT8_PER_TOKEN: u8 = 3;
/// Binary record tag for [`CompressedLogits::Int4PerToken`].
pub const RECORD_TAG_INT4_PER_TOKEN: u8 = 4;
/// Binary record tag for [`CompressedLogits::Sampled`].
pub const RECORD_TAG_SAMPLED: u8 = 5;
/// Binary record tag for legacy bitcode-encoded variants (`TopK`, `Int8`, `Int4`).
pub const RECORD_TAG_LEGACY_BITCODE: u8 = 6;

const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            j += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        t += 1;
    }
    tables
};

/// Standard IEEE 802.3 CRC-32 checksum (slice-by-8 accelerated) used for
/// shard header, index, and record integrity.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        crc ^= u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(crc & 0xFF) as usize]
            ^ CRC32_TABLES[6][((crc >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((crc >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][((crc >> 24) & 0xFF) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in remainder {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_TABLES[0][idx] ^ (crc >> 8);
    }
    !crc
}

/// Entry in a shard's trailing index table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardIndexEntry {
    pub sequence_id: u64,
    pub offset: u64,
    pub length: u32,
    pub crc32: u32,
}

impl ShardIndexEntry {
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.sequence_id.to_le_bytes());
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.length.to_le_bytes());
        out.extend_from_slice(&self.crc32.to_le_bytes());
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, CodecError> {
        if bytes.len() < SHARD_INDEX_ENTRY_LEN {
            return Err(CodecError("truncated shard index entry".to_string()));
        }
        Ok(Self {
            sequence_id: u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            offset: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            length: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            crc32: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        })
    }
}

/// Compressed logits representation.
///
/// Variants are serialized by position: new ones go at the end, and the old
/// ones stay readable.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CompressedLogits {
    /// Full logits (no compression).
    Full {
        /// Flattened logit values.
        data: Vec<f32>,
        /// Shape of the original tensor.
        shape: Vec<i32>,
    },
    /// Top-k logits with indices, flattened to `[num_tokens, k]`. Read-back
    /// only: the shape of the original tensor was not recorded. New caches
    /// use [`CompressedLogits::TopKSparse`].
    TopK {
        /// Top-k logit values per token.
        values: Vec<f32>,
        /// Indices of top-k logits.
        indices: Vec<i32>,
        /// Number of tokens.
        num_tokens: usize,
        /// K value.
        k: usize,
    },
    /// Legacy quantized-int8 representation kept for read-back compatibility.
    ///
    /// Two on-disk layouts encode through this variant:
    ///   1. *Pre-2026 global-scale*: `scale` is finite, `data.len() == n`,
    ///      decode is `(q[i] as f32) * scale + zero_point`.
    ///   2. *Per-token via NaN sentinel*: `scale.is_nan()` flagged that
    ///      `data` carried `[quant; n] ++ [(scale_t, zp_t); num_tokens]` —
    ///      the very pattern Phase 1.3 (Apr 2026) replaces because a real
    ///      input NaN could be misclassified as the sentinel.
    ///
    /// New caches must use [`CompressedLogits::Int8PerToken`] instead.
    Int8 {
        /// Quantized values (unsigned 8-bit, zero_point-shifted affine encoding).
        data: Vec<u8>,
        /// Scale factor.
        scale: f32,
        /// Zero point.
        zero_point: f32,
        /// Shape.
        shape: Vec<i32>,
    },
    /// Legacy quantized-int4 representation (one scale for the whole tensor),
    /// kept for read-back. New caches use [`CompressedLogits::Int4PerToken`].
    Int4 {
        /// Packed nibbles (2 values per byte).
        data: Vec<u8>,
        /// Scale factor.
        scale: f32,
        /// Zero point.
        zero_point: f32,
        /// Shape.
        shape: Vec<i32>,
    },
    /// Quantized to int8 with explicit per-token (scale, zero_point) metadata.
    ///
    /// Layout: `quant` holds `n = product(shape)` u8 values; `per_token_meta`
    /// holds `2 * num_tokens` f32s laid out as `[scale_0, zp_0, scale_1, zp_1, …]`
    /// where `num_tokens = product(shape[..-1])`. This variant supersedes the
    /// NaN-sentinel scheme inside [`CompressedLogits::Int8`] and is robust
    /// against real NaN values in the input distribution.
    Int8PerToken {
        /// Quantized values, length `product(shape)`.
        quant: Vec<u8>,
        /// Per-token (scale, zero_point) pairs, length `2 * num_tokens`.
        per_token_meta: Vec<f32>,
        /// Shape of the original tensor; the trailing axis is the per-token axis.
        shape: Vec<i32>,
    },
    /// Top-k logits and their token ids, with the original tensor's shape.
    TopKSparse {
        /// The kept logits, `num_tokens * k` of them, each token's from the
        /// largest down.
        values: Vec<f32>,
        /// Their token ids, same layout.
        indices: Vec<i32>,
        /// How many were kept per token.
        k: usize,
        /// Shape of the original tensor, `[.., vocab]`.
        shape: Vec<i32>,
    },
    /// Quantized to 4 bits with a (scale, zero_point) pair per token.
    ///
    /// `packed` holds the `product(shape)` codes two to a byte (low nibble
    /// first, across token boundaries); `per_token_meta` is laid out as in
    /// [`CompressedLogits::Int8PerToken`].
    Int4PerToken {
        /// Packed 4-bit codes.
        packed: Vec<u8>,
        /// Per-token (scale, zero_point) pairs, length `2 * num_tokens`.
        per_token_meta: Vec<f32>,
        /// Shape of the original tensor; the trailing axis is the per-token axis.
        shape: Vec<i32>,
    },
    /// Random-sampling KD: draws from `softmax(logits / temperature)`, as the
    /// distinct tokens drawn per position and their frequencies.
    Sampled {
        /// Frequencies, `num_tokens * slots` of them, most frequent first;
        /// unused slots are 0.
        probs: Vec<f32>,
        /// The tokens' ids, same layout (unused slots hold 0).
        indices: Vec<i32>,
        /// Slots per position (the number of draws bounds it).
        slots: usize,
        /// Shape of the original tensor, `[.., vocab]`.
        shape: Vec<i32>,
        /// The temperature the draws were taken at.
        temperature: f32,
    },
}

/// `(num_tokens, token_size)` of a `[.., vocab]` shape.
pub fn token_layout(shape: &[i32]) -> Result<(usize, usize), CodecError> {
    let Some((&last, leading)) = shape.split_last() else {
        return Err(CodecError(
            "a logit tensor needs at least one axis".to_string(),
        ));
    };
    if last <= 0 || leading.iter().any(|&d| d <= 0) {
        return Err(CodecError(format!(
            "logit tensor shape {shape:?} has an empty axis"
        )));
    }
    let num_tokens = leading
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| CodecError(format!("logit tensor shape {shape:?} overflows usize")))?;
    Ok((num_tokens, last as usize))
}

/// Multiply `a * b` or return a descriptive overflow error.
pub fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, CodecError> {
    a.checked_mul(b)
        .ok_or_else(|| CodecError(format!("{what} size overflow ({a} * {b})")))
}

impl CompressedLogits {
    /// Validate the internal invariants of this compressed representation.
    pub fn validate_record(&self) -> Result<(), CodecError> {
        match self {
            CompressedLogits::Full { data, shape } => {
                let (num_tokens, vocab) = token_layout(shape)?;
                let expected = checked_mul(num_tokens, vocab, "Full")?;
                if data.len() != expected {
                    return Err(CodecError(format!(
                        "Full logits length mismatch: expected {expected} ({num_tokens} * {vocab}), got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
            CompressedLogits::TopK {
                values,
                indices,
                num_tokens,
                k,
            } => {
                if *k == 0 {
                    return Err(CodecError("TopK k must be > 0".to_string()));
                }
                let expected = checked_mul(*num_tokens, *k, "TopK")?;
                if values.len() != expected {
                    return Err(CodecError(format!(
                        "TopK values length mismatch: expected {} (num_tokens={} * k={}), got {}",
                        expected,
                        num_tokens,
                        k,
                        values.len(),
                    )));
                }
                if indices.len() != expected {
                    return Err(CodecError(format!(
                        "TopK indices length mismatch: expected {} (num_tokens={} * k={}), got {}",
                        expected,
                        num_tokens,
                        k,
                        indices.len(),
                    )));
                }
                Ok(())
            }
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            } => {
                let (num_tokens, vocab) = token_layout(shape)?;
                if *k == 0 || *k > vocab {
                    return Err(CodecError(format!(
                        "TopKSparse k={k} out of range 1..={vocab}"
                    )));
                }
                let expected = checked_mul(num_tokens, *k, "TopKSparse")?;
                if values.len() != expected || indices.len() != expected {
                    return Err(CodecError(format!(
                        "TopKSparse payload mismatch: expected {expected} values and indices \
                         (num_tokens={num_tokens} * k={k}), got {} and {}",
                        values.len(),
                        indices.len(),
                    )));
                }
                if indices.iter().any(|&i| i < 0 || i as usize >= vocab) {
                    return Err(CodecError(format!(
                        "TopKSparse indices outside vocabulary 0..{vocab}"
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int8PerToken {
                quant,
                per_token_meta,
                shape,
            } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let expected_quant = checked_mul(num_tokens, token_size, "Int8PerToken")?;
                if quant.len() != expected_quant {
                    return Err(CodecError(format!(
                        "Int8PerToken quant length mismatch: expected {} (num_tokens={} * token_size={}), got {}",
                        expected_quant,
                        num_tokens,
                        token_size,
                        quant.len(),
                    )));
                }
                let expected_meta = checked_mul(num_tokens, 2, "Int8PerToken meta")?;
                if per_token_meta.len() != expected_meta {
                    return Err(CodecError(format!(
                        "Int8PerToken per_token_meta length mismatch: expected {} (2*num_tokens={}), got {}",
                        expected_meta,
                        num_tokens,
                        per_token_meta.len(),
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int8 {
                data, scale, shape, ..
            } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let expected_quant = checked_mul(num_tokens, token_size, "Int8")?;
                if scale.is_nan() {
                    let meta_bytes = checked_mul(num_tokens, 8, "Int8 meta")?;
                    let expected_total = expected_quant
                        .checked_add(meta_bytes)
                        .ok_or_else(|| CodecError("Int8 payload size overflow".to_string()))?;
                    if data.len() != expected_total {
                        return Err(CodecError(format!(
                            "Int8 per-token payload length mismatch: expected {expected_total}, got {}",
                            data.len()
                        )));
                    }
                } else if data.len() != expected_quant {
                    return Err(CodecError(format!(
                        "Int8 payload length mismatch: expected {expected_quant}, got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
            CompressedLogits::Sampled {
                probs,
                indices,
                slots,
                temperature,
                shape,
                ..
            } => {
                let (num_tokens, vocab) = token_layout(shape)?;
                if *slots == 0 {
                    return Err(CodecError("Sampled slots must be > 0".to_string()));
                }
                if !temperature.is_finite() || *temperature <= 0.0 {
                    return Err(CodecError(format!(
                        "Sampled temperature must be finite and > 0, got {temperature}"
                    )));
                }
                let expected = checked_mul(num_tokens, *slots, "Sampled")?;
                if probs.len() != expected || indices.len() != expected {
                    return Err(CodecError(format!(
                        "Sampled payload mismatch: expected {expected} frequencies and ids \
                         (num_tokens={num_tokens} * slots={slots}), got {} and {}",
                        probs.len(),
                        indices.len(),
                    )));
                }
                if probs.iter().any(|&p| !p.is_finite() || p < 0.0) {
                    return Err(CodecError(
                        "Sampled probabilities must be finite and non-negative".to_string(),
                    ));
                }
                if indices.iter().any(|&i| i < 0 || i as usize >= vocab) {
                    return Err(CodecError(format!(
                        "Sampled ids outside the vocabulary of {vocab}"
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int4PerToken {
                packed,
                per_token_meta,
                shape,
            } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let total_elems = checked_mul(num_tokens, token_size, "Int4PerToken")?;
                let expected_packed = total_elems.div_ceil(2);
                if packed.len() != expected_packed {
                    return Err(CodecError(format!(
                        "Int4PerToken packed length mismatch: expected {expected_packed}, got {}",
                        packed.len(),
                    )));
                }
                let expected_meta = checked_mul(num_tokens, 2, "Int4PerToken meta")?;
                if per_token_meta.len() != expected_meta {
                    return Err(CodecError(format!(
                        "Int4PerToken per_token_meta length mismatch: expected {expected_meta}, got {}",
                        per_token_meta.len(),
                    )));
                }
                Ok(())
            }
            CompressedLogits::Int4 { data, shape, .. } => {
                let (num_tokens, token_size) = token_layout(shape)?;
                let total_elems = checked_mul(num_tokens, token_size, "Int4")?;
                let expected = total_elems.div_ceil(2);
                if data.len() != expected {
                    return Err(CodecError(format!(
                        "Int4 payload length mismatch: expected {expected}, got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
        }
    }
}

fn push_shape(out: &mut Vec<u8>, shape: &[i32]) -> Result<(), CodecError> {
    let ndim = u8::try_from(shape.len())
        .map_err(|_| CodecError(format!("logit tensor rank {} exceeds u8::MAX", shape.len())))?;
    out.push(ndim);
    for &dim in shape {
        out.extend_from_slice(&dim.to_le_bytes());
    }
    Ok(())
}

fn push_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_i32_slice_raw(out: &mut Vec<u8>, vals: &[i32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_f32_slice_raw(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Compute the exact encoded byte length for a native record.
fn encoded_record_len(compressed: &CompressedLogits) -> Result<usize, CodecError> {
    let shape_len = |shape: &[i32]| -> Result<usize, CodecError> {
        if shape.len() > usize::from(u8::MAX) {
            return Err(CodecError(format!(
                "logit tensor rank {} exceeds u8::MAX",
                shape.len()
            )));
        }
        let dim_bytes = checked_mul(shape.len(), 4, "shape")?;
        dim_bytes
            .checked_add(1)
            .ok_or_else(|| CodecError("shape length overflow".to_string()))
    };
    let add = |a: usize, b: usize| {
        a.checked_add(b)
            .ok_or_else(|| CodecError("encoded record length overflow".to_string()))
    };
    match compressed {
        CompressedLogits::Full { data, shape } => {
            let len = add(1, shape_len(shape)?)?;
            let len = add(len, 8)?;
            add(len, checked_mul(data.len(), 4, "Full")?)
        }
        CompressedLogits::TopKSparse {
            values,
            indices,
            k,
            shape,
        } => {
            u32::try_from(*k).map_err(|_| CodecError(format!("TopKSparse k={k} exceeds u32")))?;
            let len = add(1, shape_len(shape)?)?;
            let len = add(len, 4 + 8)?;
            let len = add(len, checked_mul(values.len(), 4, "TopKSparse values")?)?;
            add(len, checked_mul(indices.len(), 4, "TopKSparse indices")?)
        }
        CompressedLogits::Int8PerToken {
            quant,
            per_token_meta,
            shape,
        } => {
            let len = add(1, shape_len(shape)?)?;
            let len = add(len, 8)?;
            let len = add(len, quant.len())?;
            let len = add(len, 8)?;
            add(
                len,
                checked_mul(per_token_meta.len(), 4, "Int8PerToken meta")?,
            )
        }
        CompressedLogits::Int4PerToken {
            packed,
            per_token_meta,
            shape,
        } => {
            let len = add(1, shape_len(shape)?)?;
            let len = add(len, 8)?;
            let len = add(len, packed.len())?;
            let len = add(len, 8)?;
            add(
                len,
                checked_mul(per_token_meta.len(), 4, "Int4PerToken meta")?,
            )
        }
        CompressedLogits::Sampled {
            probs,
            indices,
            slots,
            shape,
            ..
        } => {
            u32::try_from(*slots)
                .map_err(|_| CodecError(format!("Sampled slots={slots} exceeds u32")))?;
            let len = add(1, shape_len(shape)?)?;
            let len = add(len, 4 + 4 + 8)?;
            let len = add(len, checked_mul(probs.len(), 4, "Sampled probs")?)?;
            add(len, checked_mul(indices.len(), 4, "Sampled indices")?)
        }
        CompressedLogits::TopK { .. }
        | CompressedLogits::Int8 { .. }
        | CompressedLogits::Int4 { .. } => Err(CodecError(
            "legacy bitcode variant requires external encoder".to_string(),
        )),
    }
}

/// Encode a native (non-legacy) [`CompressedLogits`] variant into a binary shard record.
pub fn encode_binary_record(compressed: &CompressedLogits) -> Result<Vec<u8>, CodecError> {
    compressed.validate_record()?;
    let total_len = encoded_record_len(compressed)?;
    let mut out = Vec::with_capacity(total_len);
    match compressed {
        CompressedLogits::Full { data, shape } => {
            out.push(RECORD_TAG_FULL);
            push_shape(&mut out, shape)?;
            push_f32_slice(&mut out, data);
        }
        CompressedLogits::TopKSparse {
            values,
            indices,
            k,
            shape,
        } => {
            let k_u32 = u32::try_from(*k)
                .map_err(|_| CodecError(format!("TopKSparse k={k} exceeds u32")))?;
            out.push(RECORD_TAG_TOPK_SPARSE);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&k_u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            push_f32_slice_raw(&mut out, values);
            push_i32_slice_raw(&mut out, indices);
        }
        CompressedLogits::Int8PerToken {
            quant,
            per_token_meta,
            shape,
        } => {
            out.push(RECORD_TAG_INT8_PER_TOKEN);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&(quant.len() as u64).to_le_bytes());
            out.extend_from_slice(quant);
            push_f32_slice(&mut out, per_token_meta);
        }
        CompressedLogits::Int4PerToken {
            packed,
            per_token_meta,
            shape,
        } => {
            out.push(RECORD_TAG_INT4_PER_TOKEN);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&(packed.len() as u64).to_le_bytes());
            out.extend_from_slice(packed);
            push_f32_slice(&mut out, per_token_meta);
        }
        CompressedLogits::Sampled {
            probs,
            indices,
            slots,
            shape,
            temperature,
        } => {
            let slots_u32 = u32::try_from(*slots)
                .map_err(|_| CodecError(format!("Sampled slots={slots} exceeds u32")))?;
            out.push(RECORD_TAG_SAMPLED);
            push_shape(&mut out, shape)?;
            out.extend_from_slice(&slots_u32.to_le_bytes());
            out.extend_from_slice(&temperature.to_le_bytes());
            out.extend_from_slice(&(probs.len() as u64).to_le_bytes());
            push_f32_slice_raw(&mut out, probs);
            push_i32_slice_raw(&mut out, indices);
        }
        CompressedLogits::TopK { .. }
        | CompressedLogits::Int8 { .. }
        | CompressedLogits::Int4 { .. } => {
            return Err(CodecError(
                "legacy bitcode variant requires external encoder".to_string(),
            ));
        }
    }
    Ok(out)
}

/// Bounds-checked little-endian cursor over a shard record slice.
pub struct SliceCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| CodecError("shard record offset overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(CodecError(format!(
                "truncated shard record: needed {len} bytes at offset {}, total {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.take(1)?[0])
    }

    pub fn read_u32(&mut self) -> Result<u32, CodecError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_f32(&mut self) -> Result<f32, CodecError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_u64(&mut self) -> Result<u64, CodecError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_usize_len(&mut self, what: &str) -> Result<usize, CodecError> {
        let raw = self.read_u64()?;
        usize::try_from(raw).map_err(|_| CodecError(format!("{what} length {raw} overflows usize")))
    }

    pub fn read_shape(&mut self) -> Result<Vec<i32>, CodecError> {
        let ndim = usize::from(self.read_u8()?);
        let raw = self.take(checked_mul(ndim, 4, "shape")?)?;
        let mut shape = Vec::with_capacity(ndim);
        for chunk in raw.as_chunks::<4>().0 {
            shape.push(i32::from_le_bytes(*chunk));
        }
        Ok(shape)
    }

    pub fn read_f32_vec(&mut self, count: usize, what: &str) -> Result<Vec<f32>, CodecError> {
        let raw = self.take(checked_mul(count, 4, what)?)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    pub fn read_i32_vec(&mut self, count: usize, what: &str) -> Result<Vec<i32>, CodecError> {
        let raw = self.take(checked_mul(count, 4, what)?)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(*chunk));
        }
        Ok(out)
    }
}

/// Decode a native (non-legacy) binary shard record into [`CompressedLogits`].
pub fn decode_binary_record(bytes: &[u8]) -> Result<CompressedLogits, CodecError> {
    let mut cur = SliceCursor::new(bytes);
    let tag = cur.read_u8()?;
    let decoded = match tag {
        RECORD_TAG_FULL => {
            let shape = cur.read_shape()?;
            let count = cur.read_usize_len("Full")?;
            let data = cur.read_f32_vec(count, "Full")?;
            CompressedLogits::Full { data, shape }
        }
        RECORD_TAG_TOPK_SPARSE => {
            let shape = cur.read_shape()?;
            let k = cur.read_u32()? as usize;
            let count = cur.read_usize_len("TopKSparse")?;
            let values = cur.read_f32_vec(count, "TopKSparse values")?;
            let indices = cur.read_i32_vec(count, "TopKSparse indices")?;
            CompressedLogits::TopKSparse {
                values,
                indices,
                k,
                shape,
            }
        }
        RECORD_TAG_INT8_PER_TOKEN => {
            let shape = cur.read_shape()?;
            let quant_len = cur.read_usize_len("Int8PerToken quant")?;
            let quant = cur.take(quant_len)?.to_vec();
            let meta_len = cur.read_usize_len("Int8PerToken meta")?;
            let per_token_meta = cur.read_f32_vec(meta_len, "Int8PerToken meta")?;
            CompressedLogits::Int8PerToken {
                quant,
                per_token_meta,
                shape,
            }
        }
        RECORD_TAG_INT4_PER_TOKEN => {
            let shape = cur.read_shape()?;
            let packed_len = cur.read_usize_len("Int4PerToken packed")?;
            let packed = cur.take(packed_len)?.to_vec();
            let meta_len = cur.read_usize_len("Int4PerToken meta")?;
            let per_token_meta = cur.read_f32_vec(meta_len, "Int4PerToken meta")?;
            CompressedLogits::Int4PerToken {
                packed,
                per_token_meta,
                shape,
            }
        }
        RECORD_TAG_SAMPLED => {
            let shape = cur.read_shape()?;
            let slots = cur.read_u32()? as usize;
            let temperature = cur.read_f32()?;
            let count = cur.read_usize_len("Sampled")?;
            let probs = cur.read_f32_vec(count, "Sampled probs")?;
            let indices = cur.read_i32_vec(count, "Sampled indices")?;
            CompressedLogits::Sampled {
                probs,
                indices,
                slots,
                shape,
                temperature,
            }
        }
        RECORD_TAG_LEGACY_BITCODE => {
            return Err(CodecError(
                "legacy bitcode record requires external decoder".to_string(),
            ));
        }
        other => {
            return Err(CodecError(format!(
                "unknown sharded logit record tag {other}"
            )));
        }
    };
    if cur.pos != bytes.len() {
        return Err(CodecError(format!(
            "trailing {} bytes in sharded logit record",
            bytes.len() - cur.pos
        )));
    }
    decoded.validate_record()?;
    Ok(decoded)
}

/// Per-token affine quantization: `(scale, zero_point)` for one row, emitting
/// quantized codes in `0..=levels`. A constant row gets scale 1 and all-zero
/// codes, so it decodes to itself.
pub fn quantize_row(row: &[f32], levels: f32, mut emit: impl FnMut(u8)) -> (f32, f32) {
    let min = row.iter().copied().fold(f32::INFINITY, f32::min);
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let levels_f64 = f64::from(levels);
    let scale_f64 = if max > min {
        (f64::from(max) - f64::from(min)) / levels_f64
    } else {
        1.0
    };
    let scale = if scale_f64.is_finite() && scale_f64 > 0.0 {
        scale_f64 as f32
    } else {
        1.0
    };
    for &v in row {
        let q = ((f64::from(v) - f64::from(min)) / scale_f64)
            .round()
            .clamp(0.0, levels_f64) as u8;
        emit(q);
    }
    (scale, min)
}
