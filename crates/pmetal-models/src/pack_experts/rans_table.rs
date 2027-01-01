//! Shared static frequency table, JSON metadata serde, strict base64, and CRC-32
//! for the `int4-rans256-g0` codec.

use serde::{Deserialize, Serialize};

use super::{
    RANS_ALPHABET, RANS_M, RANS_NSTREAMS, RANS_SCALE_BITS, RANS_SCALE_BITS_MAX, RANS_SLACK,
    RANS_TABLE_ID, RansError,
};

/// IEEE 802.3 CRC-32 matching Python `zlib.crc32`.
pub(crate) fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHABET[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHABET[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn base64_decode_strict(s: &str) -> Result<Vec<u8>, RansError> {
    let raw = s.as_bytes();
    if !raw.len().is_multiple_of(4) {
        return Err(RansError::TableMalformed(
            "slot_to_symbol_b64 length not a multiple of 4".into(),
        ));
    }
    let mut out = Vec::with_capacity((raw.len() / 4) * 3);
    let n_chunks = raw.len() / 4;
    for (ci, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
        let is_last = ci + 1 == n_chunks;
        let pad = if chunk[2] == b'=' && chunk[3] == b'=' {
            2
        } else if chunk[3] == b'=' {
            1
        } else {
            0
        };
        if pad > 0 && !is_last {
            return Err(RansError::TableMalformed(
                "unexpected '=' padding before end of base64".into(),
            ));
        }
        let v0 = b64_val(chunk[0])
            .ok_or_else(|| RansError::TableMalformed("invalid base64 character".into()))?;
        let v1 = b64_val(chunk[1])
            .ok_or_else(|| RansError::TableMalformed("invalid base64 character".into()))?;
        let v2 = if pad == 2 {
            0
        } else {
            b64_val(chunk[2])
                .ok_or_else(|| RansError::TableMalformed("invalid base64 character".into()))?
        };
        let v3 = if pad >= 1 {
            0
        } else {
            b64_val(chunk[3])
                .ok_or_else(|| RansError::TableMalformed("invalid base64 character".into()))?
        };
        if (pad == 2 && (v1 & 0x0F) != 0) || (pad == 1 && (v2 & 0x03) != 0) {
            return Err(RansError::TableMalformed(
                "non-canonical trailing base64 bits".into(),
            ));
        }
        out.push((v0 << 2) | (v1 >> 4));
        if pad < 2 {
            out.push((v1 << 4) | (v2 >> 2));
        }
        if pad == 0 {
            out.push((v2 << 6) | v3);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RansTableJson {
    #[serde(rename = "M")]
    m: usize,
    freq: Vec<u32>,
    n_streams: usize,
    scale_bits: u32,
    slot_to_symbol_b64: String,
    start: Vec<u32>,
    table_crc32: String,
    table_id: String,
}

/// Shared static rANS frequency and lookup table for one shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RansTable {
    pub table_id: String,
    pub n_streams: usize,
    pub scale_bits: u32,
    pub m: usize,
    pub freq: [u32; RANS_ALPHABET],
    pub start: [u32; RANS_ALPHABET],
    pub slot_to_symbol: Vec<u16>,
    pub(super) sym8: Vec<u8>,
    pub table_crc32: u32,
}

impl RansTable {
    /// Validate `freq`, `start`, and `slot_to_symbol`, building the padded `sym8` mirror.
    pub fn new(
        table_id: impl Into<String>,
        n_streams: usize,
        scale_bits: u32,
        freq: [u32; RANS_ALPHABET],
        start: [u32; RANS_ALPHABET],
        slot_to_symbol: Vec<u16>,
    ) -> Result<Self, RansError> {
        if n_streams != RANS_NSTREAMS {
            return Err(RansError::NStreams(format!(
                "n_streams={n_streams} (expected {RANS_NSTREAMS})"
            )));
        }
        if !(1..=RANS_SCALE_BITS_MAX).contains(&scale_bits) {
            return Err(RansError::TableScale(format!(
                "scale_bits={scale_bits} out of range 1..={RANS_SCALE_BITS_MAX}"
            )));
        }
        let m = 1usize << scale_bits;
        let mut sum = 0u64;
        for s in 0..RANS_ALPHABET {
            if u64::from(start[s]) != sum {
                return Err(RansError::TableStart(format!(
                    "start[{s}]={} != prefix sum {sum}",
                    start[s]
                )));
            }
            sum += u64::from(freq[s]);
        }
        if sum != m as u64 {
            return Err(RansError::TableFreqSum(format!(
                "freq sums to {sum}, expected {m}"
            )));
        }
        if slot_to_symbol.len() != m {
            return Err(RansError::TableSlot(format!(
                "slot_to_symbol len {} != M={m}",
                slot_to_symbol.len()
            )));
        }
        let mut slot_bytes = Vec::with_capacity(m * 2);
        let mut sym8 = vec![0u8; m + RANS_SLACK];
        for (i, &sym) in slot_to_symbol.iter().enumerate() {
            let s = usize::from(sym);
            if s >= RANS_ALPHABET {
                return Err(RansError::TableSlot(format!(
                    "slot {i} maps to symbol {sym} >= {RANS_ALPHABET}"
                )));
            }
            let lo = start[s] as usize;
            let hi = lo + freq[s] as usize;
            if i < lo || i >= hi {
                return Err(RansError::TableSlot(format!(
                    "slot {i} maps to symbol {sym} outside [{lo}, {hi})"
                )));
            }
            sym8[i] = sym as u8;
            slot_bytes.extend_from_slice(&sym.to_le_bytes());
        }
        let table_crc32 = ieee_crc32(&slot_bytes);
        Ok(Self {
            table_id: table_id.into(),
            n_streams,
            scale_bits,
            m,
            freq,
            start,
            slot_to_symbol,
            sym8,
            table_crc32,
        })
    }

    /// Build a deterministic `int4-rans256-g0` table (`scale_bits = 14`, `M = 16384`)
    /// from raw 16-bin nibble counts using largest-remainder quantization with
    /// minimum frequency `1` for every present symbol and `0` for absent symbols.
    pub fn from_histogram(hist: &[u64; RANS_ALPHABET]) -> Result<Self, RansError> {
        let total: u64 = hist.iter().sum();
        if total == 0 {
            return Err(RansError::Empty("histogram total is zero".into()));
        }
        let m = RANS_M as i64;
        let total_f = total as f64;
        let mut raw = [0.0f64; RANS_ALPHABET];
        let mut freq = [0i64; RANS_ALPHABET];
        let mut present = [false; RANS_ALPHABET];
        for s in 0..RANS_ALPHABET {
            if hist[s] > 0 {
                present[s] = true;
                raw[s] = (hist[s] as f64) / total_f * (RANS_M as f64);
                freq[s] = (raw[s].floor() as i64).max(1);
            }
        }
        let mut deficit = m - freq.iter().sum::<i64>();
        if deficit > 0 {
            let mut order: Vec<usize> = (0..RANS_ALPHABET).filter(|&s| present[s]).collect();
            order.sort_by(|&a, &b| {
                let ra = raw[a] - raw[a].floor();
                let rb = raw[b] - raw[b].floor();
                rb.total_cmp(&ra).then_with(|| a.cmp(&b))
            });
            for idx in order {
                if deficit == 0 {
                    break;
                }
                freq[idx] += 1;
                deficit -= 1;
            }
        } else if deficit < 0 {
            let mut order: Vec<usize> = (0..RANS_ALPHABET).filter(|&s| present[s]).collect();
            order.sort_by(|&a, &b| freq[b].cmp(&freq[a]).then_with(|| a.cmp(&b)));
            let mut cursor = 0usize;
            while deficit < 0 {
                let idx = order[cursor % order.len()];
                if freq[idx] > 1 {
                    freq[idx] -= 1;
                    deficit += 1;
                }
                cursor += 1;
            }
        }
        let mut freq_u32 = [0u32; RANS_ALPHABET];
        let mut start = [0u32; RANS_ALPHABET];
        let mut slot_to_symbol = vec![0u16; RANS_M];
        let mut acc = 0u32;
        for s in 0..RANS_ALPHABET {
            freq_u32[s] = freq[s] as u32;
            start[s] = acc;
            for i in acc..acc + freq_u32[s] {
                slot_to_symbol[i as usize] = s as u16;
            }
            acc += freq_u32[s];
        }
        Self::new(
            RANS_TABLE_ID,
            RANS_NSTREAMS,
            RANS_SCALE_BITS,
            freq_u32,
            start,
            slot_to_symbol,
        )
    }

    /// Accumulate a histogram over low-nibble-first packed bytes (`n_symbols` nibbles).
    pub fn histogram_from_packed(packed: &[u8], n_symbols: u64) -> [u64; RANS_ALPHABET] {
        let mut hist = [0u64; RANS_ALPHABET];
        let mut remaining = n_symbols;
        for &byte in packed {
            if remaining == 0 {
                break;
            }
            hist[usize::from(byte & 0x0F)] += 1;
            remaining -= 1;
            if remaining == 0 {
                break;
            }
            hist[usize::from(byte >> 4)] += 1;
            remaining -= 1;
        }
        hist
    }

    /// Serialize to the sorted-key `pmetal.int4-rans256-g0.table` JSON string.
    pub fn to_metadata_json(&self) -> String {
        let mut slot_bytes = Vec::with_capacity(self.slot_to_symbol.len() * 2);
        for &sym in &self.slot_to_symbol {
            slot_bytes.extend_from_slice(&sym.to_le_bytes());
        }
        let wire = RansTableJson {
            m: self.m,
            freq: self.freq.to_vec(),
            n_streams: self.n_streams,
            scale_bits: self.scale_bits,
            slot_to_symbol_b64: base64_encode(&slot_bytes),
            start: self.start.to_vec(),
            table_crc32: format!("{:08x}", self.table_crc32),
            table_id: self.table_id.clone(),
        };
        serde_json::to_string(&wire).unwrap_or_default()
    }

    /// Parse and strictly validate a `pmetal.int4-rans256-g0.table` JSON metadata blob.
    pub fn from_metadata_json(raw: &str) -> Result<Self, RansError> {
        let wire: RansTableJson = serde_json::from_str(raw)
            .map_err(|e| RansError::TableMalformed(format!("invalid table JSON: {e}")))?;
        if !(1..=RANS_SCALE_BITS_MAX).contains(&wire.scale_bits) {
            return Err(RansError::TableScale(format!(
                "scale_bits={} out of range 1..={RANS_SCALE_BITS_MAX}",
                wire.scale_bits
            )));
        }
        let expected_m = 1usize << wire.scale_bits;
        if wire.m != expected_m {
            return Err(RansError::TableScale(format!(
                "M={} != 1<<scale_bits={expected_m}",
                wire.m
            )));
        }
        if wire.n_streams != RANS_NSTREAMS {
            return Err(RansError::TableMalformed(format!(
                "n_streams={} (expected {RANS_NSTREAMS})",
                wire.n_streams
            )));
        }
        if wire.freq.len() != RANS_ALPHABET || wire.start.len() != RANS_ALPHABET {
            return Err(RansError::TableMalformed(
                "freq and start must each contain 16 integers".into(),
            ));
        }
        let mut freq = [0u32; RANS_ALPHABET];
        let mut start = [0u32; RANS_ALPHABET];
        freq.copy_from_slice(&wire.freq);
        start.copy_from_slice(&wire.start);

        let slot_bytes = base64_decode_strict(&wire.slot_to_symbol_b64)?;
        if slot_bytes.len() != 2 * expected_m {
            return Err(RansError::TableMalformed(format!(
                "slot_to_symbol is {} bytes, expected {}",
                slot_bytes.len(),
                2 * expected_m
            )));
        }
        let crc = ieee_crc32(&slot_bytes);
        let crc_hex = format!("{crc:08x}");
        if crc_hex != wire.table_crc32 {
            return Err(RansError::TableCrc(format!(
                "computed {crc_hex} != stamped {}",
                wire.table_crc32
            )));
        }
        let mut slot_to_symbol = Vec::with_capacity(expected_m);
        for chunk in slot_bytes.as_chunks::<2>().0 {
            slot_to_symbol.push(u16::from_le_bytes(*chunk));
        }
        Self::new(
            wire.table_id,
            wire.n_streams,
            wire.scale_bits,
            freq,
            start,
            slot_to_symbol,
        )
    }
}
