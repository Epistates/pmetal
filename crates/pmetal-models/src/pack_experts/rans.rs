//! Lossless 256-stream rANS entropy codec (`int4-rans256-g0`).
//!
//! Format specification:
//! - Constants: `L = 2^23`, `scale_bits = 14` (`M = 16384`), `N = 256`
//!   independent round-robin-interleaved rANS streams over 4-bit low-nibble-first
//!   symbols.
//! - Little-endian chunk record: `n_symbols: u64`, `packed_bytes: u64`,
//!   `stream_offsets: [u32; 257]`, derived `round16` zero padding, concatenated
//!   stream payloads, derived `round16` zero padding.
//! - Strict TRUST-VERIFY-REFUSE validator checking overflow-safe packed size
//!   (`n/2 + (n & 1)`), non-decreasing offsets, min 4 bytes/stream, zero padding,
//!   decompression-bomb amplification bound (`n_symbols <= payload_len * 8 * 32768`),
//!   initial state in `[L, 256*L)`, exact stream consumption, and final state `== L`.
//! - Shared shard table [`RansTable`] (in `rans_table.rs`) with sorted-key
//!   JSON metadata serde (`pmetal.int4-rans256-g0.table`), strict base64, and
//!   IEEE CRC-32 check.
//! - Scalar oracle decoder plus 4-way and 8-way unrolled branch-free decoders
//!   using closed-form renormalization (byte-identical to scalar).
//! - Whole-artifact SHA-256 manifest verification (`repack-manifest.json`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[path = "rans_table.rs"]
mod table;
pub use table::RansTable;
pub(crate) use table::ieee_crc32;

/// Canonical format identity string (`__metadata__["pmetal.fmt"]` value).
pub const RANS_FORMAT_NAME: &str = "int4-rans256-g0";
/// Safetensors metadata key mapping weight tensor names to format identity strings.
pub const RANS_METADATA_KEY: &str = "pmetal.fmt";
/// Safetensors metadata key holding the shard-local JSON [`RansTable`].
pub const RANS_TABLE_KEY: &str = "pmetal.int4-rans256-g0.table";
/// Default table generation identifier.
pub const RANS_TABLE_ID: &str = "g0";

/// Lower bound of the 32-bit rANS renormalization interval (`2^23`).
pub const RANS_L: u32 = 1 << 23;
/// Source alphabet size (4-bit nibbles `0..=15`).
pub const RANS_ALPHABET: usize = 16;
/// Number of independent round-robin interleaved streams per record.
pub const RANS_NSTREAMS: usize = 256;
/// Default table precision (`M = 16384`).
pub const RANS_SCALE_BITS: u32 = 14;
/// Default table slot count (`2^14 = 16384`).
pub const RANS_M: usize = 1 << RANS_SCALE_BITS;
/// Maximum admitted `scale_bits` for validation and amplification bounding.
pub const RANS_SCALE_BITS_MAX: u32 = 15;
/// Readable zero-slack bytes appended past payload / sym8 buffers for branch-free loads.
pub const RANS_SLACK: usize = 64;

/// Named TRUST-VERIFY-REFUSE error classes for rANS framing and streams.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RansError {
    #[error("E_TRUNCATED: {0}")]
    Truncated(String),
    #[error("E_EMPTY: {0}")]
    Empty(String),
    #[error("E_COUNT_MISMATCH: {0}")]
    CountMismatch(String),
    #[error("E_OVERSIZE: {0}")]
    Oversize(String),
    #[error("E_OFFSET_FIRST: {0}")]
    OffsetFirst(String),
    #[error("E_OFFSETS_MONOTONIC: {0}")]
    OffsetsMonotonic(String),
    #[error("E_STREAM_SHORT: {0}")]
    StreamShort(String),
    #[error("E_LENGTH_MISMATCH: {0}")]
    LengthMismatch(String),
    #[error("E_PAD_NONZERO: {0}")]
    PadNonZero(String),
    #[error("E_NSTREAMS: {0}")]
    NStreams(String),
    #[error("E_TABLE_SCALE: {0}")]
    TableScale(String),
    #[error("E_TABLE_FREQ_SUM: {0}")]
    TableFreqSum(String),
    #[error("E_TABLE_START: {0}")]
    TableStart(String),
    #[error("E_TABLE_SLOT: {0}")]
    TableSlot(String),
    #[error("E_TABLE_CRC: {0}")]
    TableCrc(String),
    #[error("E_TABLE_MALFORMED: {0}")]
    TableMalformed(String),
    #[error("E_STREAM_STATE_RANGE: {0}")]
    StreamStateRange(String),
    #[error("E_STREAM_UNDERRUN: {0}")]
    StreamUnderrun(String),
    #[error("E_STREAM_LEFTOVER: {0}")]
    StreamLeftover(String),
    #[error("E_STREAM_FINAL_STATE: {0}")]
    StreamFinalState(String),
    #[error("E_SYMBOL_UNCODABLE: {0}")]
    SymbolUncodable(String),
    #[error("E_SCRATCH: {0}")]
    Scratch(String),
    #[error("E_SHARD_DIGEST_MISMATCH: {0}")]
    ShardDigestMismatch(String),
    #[error("E_DIGEST_MISMATCH: {0}")]
    DigestMismatch(String),
    #[error("E_DIGEST_MISSING: {0}")]
    DigestMissing(String),
    #[error("E_MANIFEST_MALFORMED: {0}")]
    ManifestMalformed(String),
}

impl RansError {
    /// Canonical refusal code string.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Truncated(_) => "E_TRUNCATED",
            Self::Empty(_) => "E_EMPTY",
            Self::CountMismatch(_) => "E_COUNT_MISMATCH",
            Self::Oversize(_) => "E_OVERSIZE",
            Self::OffsetFirst(_) => "E_OFFSET_FIRST",
            Self::OffsetsMonotonic(_) => "E_OFFSETS_MONOTONIC",
            Self::StreamShort(_) => "E_STREAM_SHORT",
            Self::LengthMismatch(_) => "E_LENGTH_MISMATCH",
            Self::PadNonZero(_) => "E_PAD_NONZERO",
            Self::NStreams(_) => "E_NSTREAMS",
            Self::TableScale(_) => "E_TABLE_SCALE",
            Self::TableFreqSum(_) => "E_TABLE_FREQ_SUM",
            Self::TableStart(_) => "E_TABLE_START",
            Self::TableSlot(_) => "E_TABLE_SLOT",
            Self::TableCrc(_) => "E_TABLE_CRC",
            Self::TableMalformed(_) => "E_TABLE_MALFORMED",
            Self::StreamStateRange(_) => "E_STREAM_STATE_RANGE",
            Self::StreamUnderrun(_) => "E_STREAM_UNDERRUN",
            Self::StreamLeftover(_) => "E_STREAM_LEFTOVER",
            Self::StreamFinalState(_) => "E_STREAM_FINAL_STATE",
            Self::SymbolUncodable(_) => "E_SYMBOL_UNCODABLE",
            Self::Scratch(_) => "E_SCRATCH",
            Self::ShardDigestMismatch(_) => "E_SHARD_DIGEST_MISMATCH",
            Self::DigestMismatch(_) => "E_DIGEST_MISMATCH",
            Self::DigestMissing(_) => "E_DIGEST_MISSING",
            Self::ManifestMalformed(_) => "E_MANIFEST_MALFORMED",
        }
    }
}

#[inline]
const fn round16(v: u64) -> u64 {
    (v + 15) & !15
}

/// Derived chunk header byte length including trailing `round16` zero padding.
#[inline]
pub const fn record_header_bytes(n_streams: usize) -> usize {
    round16(16 + (n_streams as u64 + 1) * 4) as usize
}

/// Parsed and validated `int4-rans256-g0` chunk record borrowing its payload slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RansRecord<'a> {
    pub n_symbols: u64,
    pub packed_bytes: u64,
    pub stream_offsets: [u32; RANS_NSTREAMS + 1],
    pub payload: &'a [u8],
}

/// Strictly parse and validate a raw `int4-rans256-g0` chunk record without
/// allocating memory proportional to untrusted header fields.
pub fn parse_record(blob: &[u8]) -> Result<RansRecord<'_>, RansError> {
    let head = record_header_bytes(RANS_NSTREAMS);
    if blob.len() < head {
        return Err(RansError::Truncated(format!(
            "{} bytes < {head}-byte header",
            blob.len()
        )));
    }
    let n_symbols = u64::from_le_bytes([
        blob[0], blob[1], blob[2], blob[3], blob[4], blob[5], blob[6], blob[7],
    ]);
    let packed_bytes = u64::from_le_bytes([
        blob[8], blob[9], blob[10], blob[11], blob[12], blob[13], blob[14], blob[15],
    ]);
    if n_symbols == 0 {
        return Err(RansError::Empty("n_symbols == 0".into()));
    }
    // Overflow-safe ceil(n_symbols / 2) so u64::MAX cannot forge packed_bytes == 0.
    let expected_packed = (n_symbols / 2) + (n_symbols & 1);
    if packed_bytes != expected_packed {
        return Err(RansError::CountMismatch(format!(
            "packed_bytes={packed_bytes} != ceil({n_symbols}/2)={expected_packed}"
        )));
    }
    let mut offsets = [0u32; RANS_NSTREAMS + 1];
    for (i, slot) in offsets.iter_mut().enumerate() {
        let base = 16 + i * 4;
        *slot = u32::from_le_bytes([blob[base], blob[base + 1], blob[base + 2], blob[base + 3]]);
    }
    if offsets[0] != 0 {
        return Err(RansError::OffsetFirst(format!(
            "stream_offsets[0]={}",
            offsets[0]
        )));
    }
    for i in 0..RANS_NSTREAMS {
        let prev = offsets[i];
        let cur = offsets[i + 1];
        if cur < prev {
            return Err(RansError::OffsetsMonotonic(format!(
                "offsets[{i}]={prev} > offsets[{}]={cur}",
                i + 1
            )));
        }
        if cur - prev < 4 {
            return Err(RansError::StreamShort(format!(
                "stream {i} length {} < 4 bytes",
                cur - prev
            )));
        }
    }
    let payload_len = u64::from(offsets[RANS_NSTREAMS]);
    if (head as u64).saturating_add(payload_len) > blob.len() as u64 {
        return Err(RansError::Truncated(format!(
            "payload claims {payload_len} bytes past blob end {}",
            blob.len()
        )));
    }
    let derived_total = head as u64 + round16(payload_len);
    if blob.len() as u64 != derived_total {
        return Err(RansError::LengthMismatch(format!(
            "blob len {} != derived {derived_total}",
            blob.len()
        )));
    }
    // Decompression-bomb bound: n_symbols <= payload_len * 8 * 2^15.
    let max_symbols = u128::from(payload_len) * 8u128 * (1u128 << RANS_SCALE_BITS_MAX);
    if u128::from(n_symbols) > max_symbols {
        return Err(RansError::Oversize(format!(
            "n_symbols={n_symbols} exceeds amplification bound {max_symbols} for {payload_len}B payload"
        )));
    }
    let raw_head_end = 16 + (RANS_NSTREAMS + 1) * 4;
    if blob[raw_head_end..head].iter().any(|&b| b != 0) {
        return Err(RansError::PadNonZero("header padding byte non-zero".into()));
    }
    let payload_end = head + payload_len as usize;
    if blob[payload_end..].iter().any(|&b| b != 0) {
        return Err(RansError::PadNonZero(
            "payload trailing padding byte non-zero".into(),
        ));
    }
    Ok(RansRecord {
        n_symbols,
        packed_bytes,
        stream_offsets: offsets,
        payload: &blob[head..payload_end],
    })
}

fn encode_stream(nibbles: &[u8], table: &RansTable) -> Vec<u8> {
    let mut rev = Vec::with_capacity(nibbles.len() + 4);
    let mut x = RANS_L;
    let scale_bits = table.scale_bits;
    for &raw_s in nibbles.iter().rev() {
        let s = usize::from(raw_s & 0x0F);
        let f = table.freq[s];
        let st = table.start[s];
        let x_max = ((RANS_L >> scale_bits) << 8) * f;
        while x >= x_max {
            rev.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = ((x / f) << scale_bits) + (x % f) + st;
    }
    for _ in 0..4 {
        rev.push((x & 0xFF) as u8);
        x >>= 8;
    }
    rev.reverse();
    rev
}

/// Encode `nibbles` (values `0..=15`) into a deterministic `int4-rans256-g0` chunk record.
pub fn encode_nibbles(nibbles: &[u8], table: &RansTable) -> Result<Vec<u8>, RansError> {
    let n = nibbles.len() as u64;
    if n == 0 {
        return Err(RansError::Empty("refusing to encode empty tensor".into()));
    }
    for (j, &s) in nibbles.iter().enumerate() {
        if s > 15 || table.freq[usize::from(s)] == 0 {
            return Err(RansError::SymbolUncodable(format!(
                "nibble[{j}]={s} cannot be encoded by table"
            )));
        }
    }
    let head_len = record_header_bytes(RANS_NSTREAMS);
    let packed_bytes = (n / 2) + (n & 1);
    let mut payload = Vec::new();
    let mut offsets = [0u32; RANS_NSTREAMS + 1];
    let mut sub = Vec::with_capacity(nibbles.len() / RANS_NSTREAMS + 1);
    for (i, slot) in offsets.iter_mut().take(RANS_NSTREAMS).enumerate() {
        sub.clear();
        let mut j = i;
        while j < nibbles.len() {
            sub.push(nibbles[j]);
            j += RANS_NSTREAMS;
        }
        *slot = payload.len() as u32;
        let stream = encode_stream(&sub, table);
        payload.extend_from_slice(&stream);
        if payload.len() > u32::MAX as usize {
            return Err(RansError::Scratch(
                "payload exceeds u32 offset limit".into(),
            ));
        }
    }
    offsets[RANS_NSTREAMS] = payload.len() as u32;

    let total_payload = round16(payload.len() as u64) as usize;
    let mut out = vec![0u8; head_len + total_payload];
    out[0..8].copy_from_slice(&n.to_le_bytes());
    out[8..16].copy_from_slice(&packed_bytes.to_le_bytes());
    for (i, &off) in offsets.iter().enumerate() {
        let base = 16 + i * 4;
        out[base..base + 4].copy_from_slice(&off.to_le_bytes());
    }
    out[head_len..head_len + payload.len()].copy_from_slice(&payload);
    Ok(out)
}

/// Unpack low-nibble-first packed int4 bytes into `n_symbols` nibble values and encode.
pub fn encode_packed(
    packed: &[u8],
    n_symbols: u64,
    table: &RansTable,
) -> Result<Vec<u8>, RansError> {
    let expected = (n_symbols / 2) + (n_symbols & 1);
    if packed.len() as u64 != expected {
        return Err(RansError::CountMismatch(format!(
            "packed len {} != ceil({n_symbols}/2)={expected}",
            packed.len()
        )));
    }
    let mut nibbles = Vec::with_capacity(n_symbols as usize);
    for &byte in packed {
        if nibbles.len() as u64 >= n_symbols {
            break;
        }
        nibbles.push(byte & 0x0F);
        if nibbles.len() as u64 >= n_symbols {
            break;
        }
        nibbles.push(byte >> 4);
    }
    encode_nibbles(&nibbles, table)
}

#[inline]
fn be32_at(slice: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        slice[offset],
        slice[offset + 1],
        slice[offset + 2],
        slice[offset + 3],
    ])
}

/// Strictly decode one rANS stream verifying state range, exact consumption, and final state.
pub fn decode_stream_checked(
    stream: &[u8],
    n_symbols: usize,
    table: &RansTable,
    out_nibbles: &mut [u8],
) -> Result<(), RansError> {
    if stream.len() < 4 {
        return Err(RansError::StreamUnderrun(format!(
            "stream len {} < 4 bytes",
            stream.len()
        )));
    }
    let mut x = be32_at(stream, 0);
    if x < RANS_L {
        return Err(RansError::StreamStateRange(format!(
            "initial state {x:#x} < L ({RANS_L:#x})"
        )));
    }
    let mut pos = 4usize;
    let end = stream.len();
    let mask = (table.m as u32) - 1;
    let sb = table.scale_bits;
    for slot_out in out_nibbles.iter_mut().take(n_symbols) {
        let slot = x & mask;
        let s = usize::from(table.slot_to_symbol[slot as usize]);
        x = table.freq[s] * (x >> sb) + slot - table.start[s];
        while x < RANS_L {
            if pos >= end {
                break;
            }
            x = (x << 8) | u32::from(stream[pos]);
            pos += 1;
        }
        *slot_out = s as u8;
    }
    if pos != end {
        return Err(RansError::StreamLeftover(format!(
            "{} unconsumed byte(s) left in stream",
            end - pos
        )));
    }
    if x != RANS_L {
        return Err(RansError::StreamFinalState(format!(
            "final state {x:#x} != L ({RANS_L:#x})"
        )));
    }
    Ok(())
}

/// Decode and fully verify an `int4-rans256-g0` record using the scalar reference decoder.
pub fn decode_record_checked(blob: &[u8], table: &RansTable) -> Result<Vec<u8>, RansError> {
    let rec = parse_record(blob)?;
    let n = rec.n_symbols as usize;
    let mut nibbles = vec![0u8; n];
    let mut scratch = Vec::new();
    for i in 0..RANS_NSTREAMS {
        let s0 = rec.stream_offsets[i] as usize;
        let s1 = rec.stream_offsets[i + 1] as usize;
        let n_i = if n > i {
            (n - 1 - i) / RANS_NSTREAMS + 1
        } else {
            0
        };
        scratch.resize(n_i, 0);
        decode_stream_checked(&rec.payload[s0..s1], n_i, table, &mut scratch)?;
        for (r, &sym) in scratch.iter().enumerate() {
            nibbles[r * RANS_NSTREAMS + i] = sym;
        }
    }
    let mut packed = vec![0u8; rec.packed_bytes as usize];
    for (k, out_byte) in packed.iter_mut().enumerate() {
        let lo = nibbles[2 * k];
        let hi = if 2 * k + 1 < n { nibbles[2 * k + 1] } else { 0 };
        *out_byte = lo | (hi << 4);
    }
    Ok(packed)
}

#[inline]
fn branchfree_step(
    x: &mut u32,
    cur: &mut usize,
    end: usize,
    payload_padded: &[u8],
    table: &RansTable,
    mask: u32,
) -> u8 {
    let slot = *x & mask;
    let s = usize::from(table.sym8[slot as usize]);
    let mut xx = table.freq[s] * (*x >> table.scale_bits) + slot - table.start[s];
    let kb = u32::from(xx < (1 << 23)) + u32::from(xx < (1 << 15)) + u32::from(xx < (1 << 7));
    let rem = (end - *cur) as u32;
    let kb = kb.min(rem);
    if kb > 0 {
        let be = be32_at(payload_padded, *cur);
        let val = be >> (8 * (4 - kb));
        xx = (xx << (8 * kb)) | val;
        *cur += kb as usize;
    }
    *x = xx;
    s as u8
}

/// Fast 4-way or 8-way unrolled branch-free decoder (byte-identical to scalar).
/// Uses a slack-padded payload copy for safe bounds-checked closed-form refill.
pub fn decode_record_batched(
    blob: &[u8],
    table: &RansTable,
    ways: usize,
) -> Result<Vec<u8>, RansError> {
    let rec = parse_record(blob)?;
    let n = rec.n_symbols as usize;
    if !matches!(ways, 4 | 8) || !n.is_multiple_of(2) {
        return decode_record_checked(blob, table);
    }
    let mut payload_padded = Vec::with_capacity(rec.payload.len() + RANS_SLACK);
    payload_padded.extend_from_slice(rec.payload);
    payload_padded.resize(rec.payload.len() + RANS_SLACK, 0);

    let mut out = vec![0u8; rec.packed_bytes as usize];
    let mask = (table.m as u32) - 1;
    let ostride = RANS_NSTREAMS / 2;
    let groups = RANS_NSTREAMS / ways;

    for g in 0..groups {
        let base_stream = g * ways;
        let mut x = [0u32; 8];
        let mut cur = [0usize; 8];
        let mut end = [0usize; 8];
        for l in 0..ways {
            let s0 = rec.stream_offsets[base_stream + l] as usize;
            let s1 = rec.stream_offsets[base_stream + l + 1] as usize;
            let init = be32_at(&payload_padded, s0);
            if init < RANS_L {
                return Err(RansError::StreamStateRange(format!(
                    "stream {} initial state {init:#x} < L",
                    base_stream + l
                )));
            }
            x[l] = init;
            cur[l] = s0 + 4;
            end[l] = s1;
        }
        let full_rounds = if n < base_stream + ways {
            0
        } else {
            (n - base_stream - ways) / RANS_NSTREAMS + 1
        };
        let mut op = base_stream / 2;
        for _ in 0..full_rounds {
            let mut syms = [0u8; 8];
            for l in 0..ways {
                syms[l] =
                    branchfree_step(&mut x[l], &mut cur[l], end[l], &payload_padded, table, mask);
            }
            for i in 0..(ways / 2) {
                out[op + i] = syms[2 * i] | (syms[2 * i + 1] << 4);
            }
            op += ostride;
        }
        let tail_pos = full_rounds * RANS_NSTREAMS + base_stream;
        if tail_pos < n {
            let rem = (n - tail_pos).min(ways);
            let mut syms = [0u8; 8];
            for l in 0..rem {
                syms[l] =
                    branchfree_step(&mut x[l], &mut cur[l], end[l], &payload_padded, table, mask);
            }
            for i in 0..(rem / 2) {
                out[tail_pos / 2 + i] = syms[2 * i] | (syms[2 * i + 1] << 4);
            }
        }
        for l in 0..ways {
            if cur[l] != end[l] {
                return Err(RansError::StreamLeftover(format!(
                    "stream {} has {} unconsumed byte(s)",
                    base_stream + l,
                    end[l] - cur[l]
                )));
            }
            if x[l] != RANS_L {
                return Err(RansError::StreamFinalState(format!(
                    "stream {} final state {:#x} != L",
                    base_stream + l,
                    x[l]
                )));
            }
        }
    }
    Ok(out)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Per-shard whole-artifact digest entry inside `repack-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardManifestEntry {
    pub sha256: String,
    pub records: BTreeMap<String, String>,
}

/// Whole-artifact verification manifest (`repack-manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepackManifest {
    pub format: String,
    pub shards: BTreeMap<String, ShardManifestEntry>,
}

impl RepackManifest {
    /// Verify one shard's complete file SHA-256 first, then every record's SHA-256.
    pub fn verify_shard(
        &self,
        shard_name: &str,
        shard_bytes: &[u8],
        records: &BTreeMap<String, Vec<u8>>,
    ) -> Result<(), RansError> {
        let entry = self.shards.get(shard_name).ok_or_else(|| {
            RansError::ManifestMalformed(format!("manifest lacks shard '{shard_name}'"))
        })?;
        let actual_shard = sha256_hex(shard_bytes);
        if actual_shard != entry.sha256 {
            return Err(RansError::ShardDigestMismatch(format!(
                "{shard_name}: actual {actual_shard} != manifest {}",
                entry.sha256
            )));
        }
        for (name, rec_bytes) in records {
            let expected = entry.records.get(name).ok_or_else(|| {
                RansError::DigestMissing(format!("{shard_name}:{name} missing from manifest"))
            })?;
            let actual = sha256_hex(rec_bytes);
            if actual != *expected {
                return Err(RansError::DigestMismatch(format!(
                    "{shard_name}:{name}: actual {actual} != manifest {expected}"
                )));
            }
        }
        Ok(())
    }

    /// Parse a manifest JSON document and verify one shard against it.
    pub fn verify_shard_json(
        manifest_json: &str,
        shard_name: &str,
        shard_bytes: &[u8],
        records: &BTreeMap<String, Vec<u8>>,
    ) -> Result<(), RansError> {
        let manifest: Self = serde_json::from_str(manifest_json)
            .map_err(|e| RansError::ManifestMalformed(format!("invalid manifest JSON: {e}")))?;
        manifest.verify_shard(shard_name, shard_bytes, records)
    }
}

#[cfg(test)]
#[path = "rans_tests.rs"]
mod tests;
