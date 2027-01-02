//! Single-file `.pmkv` binary container format and hardware-accelerated CRC32C.
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! [0..128)            fixed header (`FixedHeader`), CRC32C over [0..124) at [124..128)
//! [128..header_len)   64-byte-aligned JSON metadata (`PmkvMeta`) + zero padding
//! [header_len..)      raw concatenated tensor bytes (or 4 MiB AEAD chunks when encrypted)
//! ```

use std::io;

use serde::{Deserialize, Serialize};

use crate::kv_cache::ExportedLayerMeta;
use crate::prefix_disk::KvConfigFingerprint;

/// Magic bytes identifying a PMKV container file.
pub(crate) const PMKV_MAGIC: &[u8; 8] = b"PMKV0001";
/// Binary container format version.
pub(crate) const PMKV_VERSION: u32 = 1;
/// Fixed header length in bytes.
pub(crate) const FIXED_HEADER_LEN: usize = 128;
/// Alignment of `header_len` in bytes.
pub(crate) const HEADER_ALIGN: usize = 64;
/// Sanity cap on the variable JSON metadata section (64 MiB).
pub(crate) const MAX_HEADER_LEN: usize = 64 << 20;
/// Sanity cap on the raw payload section (4 TiB).
pub(crate) const MAX_PAYLOAD_LEN: u64 = 1 << 42;
/// Sanity cap on number of tensor buffers in a single `.pmkv` file.
pub(crate) const MAX_BUFFERS: usize = 1 << 16;

// Flag bit 0 is reserved for future ephemeral entry marking.
/// Payload is encrypted in 4 MiB ChaCha20-Poly1305 chunks.
pub(crate) const FLAG_ENCRYPTED: u32 = 1 << 1;
/// Payload stores rotated Lloyd-Max TurboQuant (2–4 bit uniform or mixed) KV tensors.
pub(crate) const FLAG_TURBOQUANT: u32 = 1 << 2;

const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 8;
const OFF_FLAGS: usize = 12;
const OFF_FINGERPRINT: usize = 16;
const OFF_HEADER_LEN: usize = 48;
const OFF_PAYLOAD_LEN: usize = 56;
const OFF_N_TOKENS: usize = 64;
const OFF_CREATED_MS: usize = 72;
const OFF_N_BUFS: usize = 80;
const OFF_MAMBA_LAYERS: usize = 84;
const OFF_PAYLOAD_CRC: usize = 88;
const OFF_VAR_CRC: usize = 92;
const OFF_NONCE_PREFIX: usize = 96;
const OFF_RESERVED: usize = 108;
const OFF_HEADER_CRC: usize = 124;

const _: () = {
    assert!(OFF_VERSION == OFF_MAGIC + 8);
    assert!(OFF_FLAGS == OFF_VERSION + 4);
    assert!(OFF_FINGERPRINT == OFF_FLAGS + 4);
    assert!(OFF_HEADER_LEN == OFF_FINGERPRINT + 32);
    assert!(OFF_PAYLOAD_LEN == OFF_HEADER_LEN + 8);
    assert!(OFF_N_TOKENS == OFF_PAYLOAD_LEN + 8);
    assert!(OFF_CREATED_MS == OFF_N_TOKENS + 8);
    assert!(OFF_N_BUFS == OFF_CREATED_MS + 8);
    assert!(OFF_MAMBA_LAYERS == OFF_N_BUFS + 4);
    assert!(OFF_PAYLOAD_CRC == OFF_MAMBA_LAYERS + 4);
    assert!(OFF_VAR_CRC == OFF_PAYLOAD_CRC + 4);
    assert!(OFF_NONCE_PREFIX == OFF_VAR_CRC + 4);
    assert!(OFF_RESERVED == OFF_NONCE_PREFIX + 12);
    assert!(OFF_HEADER_CRC == OFF_RESERVED + 16);
    assert!(OFF_HEADER_CRC + 4 == FIXED_HEADER_LEN);
    assert!(FIXED_HEADER_LEN == 128);
};

/// Decoded 128-byte fixed `.pmkv` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FixedHeader {
    pub(crate) version: u32,
    pub(crate) flags: u32,
    pub(crate) fingerprint: [u8; 32],
    pub(crate) header_len: u64,
    pub(crate) payload_len: u64,
    pub(crate) n_tokens: u64,
    pub(crate) created_ms: u64,
    pub(crate) n_bufs: u32,
    pub(crate) mamba_num_layers: u32,
    pub(crate) payload_crc32c: u32,
    pub(crate) var_crc32c: u32,
    pub(crate) nonce_prefix: [u8; 12],
    pub(crate) reserved: [u8; 16],
    pub(crate) header_crc32c: u32,
}

impl FixedHeader {
    pub(crate) fn is_encrypted(&self) -> bool {
        self.flags & FLAG_ENCRYPTED != 0
    }

    pub(crate) fn is_turboquant(&self) -> bool {
        self.flags & FLAG_TURBOQUANT != 0
    }

    pub(crate) fn encode(&self) -> [u8; FIXED_HEADER_LEN] {
        let mut buf = [0u8; FIXED_HEADER_LEN];
        buf[OFF_MAGIC..OFF_MAGIC + 8].copy_from_slice(PMKV_MAGIC);
        buf[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&self.version.to_le_bytes());
        buf[OFF_FLAGS..OFF_FLAGS + 4].copy_from_slice(&self.flags.to_le_bytes());
        buf[OFF_FINGERPRINT..OFF_FINGERPRINT + 32].copy_from_slice(&self.fingerprint);
        buf[OFF_HEADER_LEN..OFF_HEADER_LEN + 8].copy_from_slice(&self.header_len.to_le_bytes());
        buf[OFF_PAYLOAD_LEN..OFF_PAYLOAD_LEN + 8].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[OFF_N_TOKENS..OFF_N_TOKENS + 8].copy_from_slice(&self.n_tokens.to_le_bytes());
        buf[OFF_CREATED_MS..OFF_CREATED_MS + 8].copy_from_slice(&self.created_ms.to_le_bytes());
        buf[OFF_N_BUFS..OFF_N_BUFS + 4].copy_from_slice(&self.n_bufs.to_le_bytes());
        buf[OFF_MAMBA_LAYERS..OFF_MAMBA_LAYERS + 4]
            .copy_from_slice(&self.mamba_num_layers.to_le_bytes());
        buf[OFF_PAYLOAD_CRC..OFF_PAYLOAD_CRC + 4]
            .copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[OFF_VAR_CRC..OFF_VAR_CRC + 4].copy_from_slice(&self.var_crc32c.to_le_bytes());
        buf[OFF_NONCE_PREFIX..OFF_NONCE_PREFIX + 12].copy_from_slice(&self.nonce_prefix);
        buf[OFF_RESERVED..OFF_RESERVED + 16].copy_from_slice(&self.reserved);
        let crc = crc32c(&buf[..OFF_HEADER_CRC]);
        buf[OFF_HEADER_CRC..OFF_HEADER_CRC + 4].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub(crate) fn decode(buf: &[u8; FIXED_HEADER_LEN]) -> io::Result<Self> {
        if &buf[OFF_MAGIC..OFF_MAGIC + 8] != PMKV_MAGIC {
            return Err(invalid_data("invalid PMKV magic"));
        }
        let header_crc32c = read_u32_le(buf, OFF_HEADER_CRC);
        let actual_crc = crc32c(&buf[..OFF_HEADER_CRC]);
        if header_crc32c != actual_crc {
            return Err(invalid_data("PMKV fixed header CRC32C mismatch"));
        }
        let version = read_u32_le(buf, OFF_VERSION);
        if version != PMKV_VERSION {
            return Err(invalid_data("unsupported PMKV version"));
        }
        let flags = read_u32_le(buf, OFF_FLAGS);
        let header_len = read_u64_le(buf, OFF_HEADER_LEN);
        if header_len < FIXED_HEADER_LEN as u64
            || header_len as usize > MAX_HEADER_LEN
            || header_len % (HEADER_ALIGN as u64) != 0
        {
            return Err(invalid_data("invalid PMKV header_len"));
        }
        let payload_len = read_u64_le(buf, OFF_PAYLOAD_LEN);
        if payload_len > MAX_PAYLOAD_LEN {
            return Err(invalid_data("invalid PMKV payload_len"));
        }
        let n_bufs = read_u32_le(buf, OFF_N_BUFS);
        if n_bufs as usize > MAX_BUFFERS {
            return Err(invalid_data("invalid PMKV buffer count"));
        }
        let mut fingerprint = [0u8; 32];
        fingerprint.copy_from_slice(&buf[OFF_FINGERPRINT..OFF_FINGERPRINT + 32]);
        let mut nonce_prefix = [0u8; 12];
        nonce_prefix.copy_from_slice(&buf[OFF_NONCE_PREFIX..OFF_NONCE_PREFIX + 12]);
        let mut reserved = [0u8; 16];
        reserved.copy_from_slice(&buf[OFF_RESERVED..OFF_RESERVED + 16]);
        Ok(Self {
            version,
            flags,
            fingerprint,
            header_len,
            payload_len,
            n_tokens: read_u64_le(buf, OFF_N_TOKENS),
            created_ms: read_u64_le(buf, OFF_CREATED_MS),
            n_bufs,
            mamba_num_layers: read_u32_le(buf, OFF_MAMBA_LAYERS),
            payload_crc32c: read_u32_le(buf, OFF_PAYLOAD_CRC),
            var_crc32c: read_u32_le(buf, OFF_VAR_CRC),
            nonce_prefix,
            reserved,
            header_crc32c,
        })
    }
}

/// Entry descriptor for a raw tensor slice inside the `.pmkv` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PmkvTensorEntry {
    pub(crate) name: String,
    pub(crate) dtype_raw: i32,
    pub(crate) shape: Vec<usize>,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

/// Variable-header JSON metadata stored in `[128..header_len)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PmkvMeta {
    pub(crate) digest: String,
    pub(crate) kv_config: KvConfigFingerprint,
    pub(crate) tokens: Vec<u32>,
    pub(crate) total_tokens: usize,
    pub(crate) token_count_layer: Option<usize>,
    pub(crate) layer_metas: Vec<ExportedLayerMeta>,
    pub(crate) mamba_num_layers: usize,
    pub(crate) mark_positions: Vec<usize>,
    #[serde(default)]
    pub(crate) mark_slots: Vec<Vec<(usize, bool, bool)>>,
    pub(crate) tensor_entries: Vec<PmkvTensorEntry>,
    pub(crate) last_used: u64,
}

/// Align `n` upward to `HEADER_ALIGN` (64 bytes).
pub(crate) fn align_header_len(unaligned: usize) -> Option<usize> {
    let rem = unaligned % HEADER_ALIGN;
    let padded = if rem == 0 {
        unaligned
    } else {
        unaligned.checked_add(HEADER_ALIGN - rem)?
    };
    (padded <= MAX_HEADER_LEN).then_some(padded)
}

/// Serialize `value` to canonical JSON bytes with recursively sorted object keys.
pub(crate) fn encode_canonical_json_bytes<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    let val = serde_json::to_value(value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(crate::save_points::canonical_json_bytes(&val))
}

/// Serialize metadata into a 64-byte-aligned zero-padded variable header slice.
pub(crate) fn encode_var_header(meta: &PmkvMeta) -> io::Result<(Vec<u8>, u32)> {
    let json = encode_canonical_json_bytes(meta)?;
    let total_header_len = FIXED_HEADER_LEN
        .checked_add(json.len())
        .and_then(align_header_len)
        .ok_or_else(|| invalid_data("PMKV metadata exceeds maximum header length"))?;
    let var_len = total_header_len - FIXED_HEADER_LEN;
    let mut var_buf = vec![0u8; var_len];
    var_buf[..json.len()].copy_from_slice(&json);
    let var_crc = crc32c(&var_buf);
    Ok((var_buf, var_crc))
}

/// Verify `var_crc32c` and parse [`PmkvMeta`] from `[128..header_len)`.
pub(crate) fn decode_var_header(var_buf: &[u8], expected_crc: u32) -> io::Result<PmkvMeta> {
    if crc32c(var_buf) != expected_crc {
        return Err(invalid_data("PMKV variable header CRC32C mismatch"));
    }
    let trimmed_len = var_buf.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    serde_json::from_slice::<PmkvMeta>(&var_buf[..trimmed_len])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

/// Strictly decode supported MLX `dtype_raw` discriminants (no fallback).
pub(crate) fn dtype_from_raw_strict(dtype_raw: i32) -> Option<pmetal_runtime::compat::Dtype> {
    use pmetal_runtime::compat::Dtype;
    match dtype_raw {
        0 => Some(Dtype::Bool),
        1 => Some(Dtype::Uint8),
        2 => Some(Dtype::Uint16),
        3 => Some(Dtype::Uint32),
        4 => Some(Dtype::Uint64),
        5 => Some(Dtype::Int8),
        6 => Some(Dtype::Int16),
        7 => Some(Dtype::Int32),
        8 => Some(Dtype::Int64),
        9 => Some(Dtype::Float16),
        10 => Some(Dtype::Float32),
        11 => Some(Dtype::Bfloat16),
        _ => None,
    }
}

/// Return byte width per element for supported MLX `dtype_raw` discriminants.
pub(crate) fn dtype_raw_byte_width(dtype_raw: i32) -> Option<usize> {
    let dt = dtype_from_raw_strict(dtype_raw)?;
    Some(dt.size_in_bytes())
}

/// Validate tensor descriptor offsets and element-count byte lengths against `plaintext_len`.
pub(crate) fn validate_tensor_entries(
    entries: &[PmkvTensorEntry],
    plaintext_len: u64,
) -> io::Result<()> {
    let mut cursor = 0u64;
    for entry in entries {
        let width = dtype_raw_byte_width(entry.dtype_raw)
            .ok_or_else(|| invalid_data("unsupported PMKV tensor dtype"))?;
        let mut elems = 1u64;
        for &dim in &entry.shape {
            if i32::try_from(dim).is_err() {
                return Err(invalid_data("PMKV tensor dimension exceeds i32::MAX"));
            }
            elems = elems
                .checked_mul(dim as u64)
                .ok_or_else(|| invalid_data("PMKV tensor element count overflow"))?;
        }
        let expected_len = elems
            .checked_mul(width as u64)
            .ok_or_else(|| invalid_data("PMKV tensor byte length overflow"))?;
        if entry.len != expected_len {
            return Err(invalid_data("PMKV tensor length disagrees with shape"));
        }
        if entry.offset != cursor {
            return Err(invalid_data("PMKV tensor offset is not contiguous"));
        }
        let end = entry
            .offset
            .checked_add(entry.len)
            .ok_or_else(|| invalid_data("PMKV tensor range overflow"))?;
        if end > plaintext_len {
            return Err(invalid_data("PMKV tensor extends past payload end"));
        }
        cursor = end;
    }
    if cursor != plaintext_len {
        return Err(invalid_data("PMKV tensor entries do not cover payload"));
    }
    Ok(())
}

/// Return the summed plaintext payload length represented by `entries` with overflow checking.
pub(crate) fn expected_plaintext_len(entries: &[PmkvTensorEntry]) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in entries {
        total = total
            .checked_add(entry.len)
            .ok_or_else(|| invalid_data("PMKV plaintext payload length overflow"))?;
    }
    Ok(total)
}

fn invalid_data(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(&buf[off..off + 4]);
    u32::from_le_bytes(arr)
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&buf[off..off + 8]);
    u64::from_le_bytes(arr)
}

// ---------------------------------------------------------------------------
// CRC32C (Castagnoli) — hardware 3-way interleaved on aarch64, portable SW fallback.
// ---------------------------------------------------------------------------

/// Compute standard CRC32C over `data`.
pub(crate) fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Incremental CRC32C update. `crc32c_update(0, data)` returns the standard CRC32C.
pub(crate) fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: runtime detection confirmed the `crc` architectural feature.
            #[allow(unsafe_code)]
            return unsafe { crc32c_hw(crc, data) };
        }
    }
    crc32c_sw(crc, data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
#[allow(unsafe_code)]
unsafe fn crc32c_hw(crc: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd};
    const BLOCK: usize = 8 * 1024;
    let mut c = !crc;
    let mut rest = data;
    // Three independent CRC lanes hide the 3-cycle instruction latency on large buffers.
    while rest.len() >= 3 * BLOCK {
        let (a, tail) = rest.split_at(BLOCK);
        let (b, tail) = tail.split_at(BLOCK);
        let (d, tail) = tail.split_at(BLOCK);
        let (mut c1, mut c2) = (0u32, 0u32);
        for ((&wa, &wb), &wd) in a
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b.as_chunks::<8>().0.iter())
            .zip(d.as_chunks::<8>().0.iter())
        {
            c = __crc32cd(c, u64::from_le_bytes(wa));
            c1 = __crc32cd(c1, u64::from_le_bytes(wb));
            c2 = __crc32cd(c2, u64::from_le_bytes(wd));
        }
        c = crc32c_shift_8k(c) ^ c1;
        c = crc32c_shift_8k(c) ^ c2;
        rest = tail;
    }
    let (words, tail) = rest.as_chunks::<8>();
    for &w in words {
        c = __crc32cd(c, u64::from_le_bytes(w));
    }
    for &b in tail {
        c = __crc32cb(c, b);
    }
    !c
}

#[cfg(target_arch = "aarch64")]
fn crc32c_shift_8k(crc: u32) -> u32 {
    static OP: std::sync::OnceLock<[u32; 32]> = std::sync::OnceLock::new();
    let op = OP.get_or_init(|| zero_operator(8 * 1024));
    gf2_matrix_times(op, crc)
}

#[cfg(target_arch = "aarch64")]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if vec & 1 != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for (n, slot) in square.iter_mut().enumerate() {
        *slot = gf2_matrix_times(mat, mat[n]);
    }
}

#[cfg(target_arch = "aarch64")]
fn compose_gf2(a: &[u32; 32], b: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    for (n, slot) in out.iter_mut().enumerate() {
        *slot = gf2_matrix_times(a, b[n]);
    }
    out
}

#[cfg(target_arch = "aarch64")]
fn zero_operator(mut len: usize) -> [u32; 32] {
    let mut odd = [0u32; 32];
    odd[0] = 0x82F6_3B78;
    let mut row = 1u32;
    for slot in odd.iter_mut().skip(1) {
        *slot = row;
        row <<= 1;
    }
    let mut even = [0u32; 32];
    gf2_matrix_square(&mut even, &odd); // 2 bits
    gf2_matrix_square(&mut odd, &even); // 4 bits
    let mut result = [0u32; 32];
    for (n, slot) in result.iter_mut().enumerate() {
        *slot = 1u32 << n;
    }
    loop {
        gf2_matrix_square(&mut even, &odd); // next power-of-two byte shift
        if len & 1 != 0 {
            result = compose_gf2(&even, &result);
        }
        len >>= 1;
        if len == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if len & 1 != 0 {
            result = compose_gf2(&odd, &result);
        }
        len >>= 1;
        if len == 0 {
            break;
        }
    }
    result
}

pub(crate) fn crc32c_sw(crc: u32, data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0x82F6_3B78
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        t
    });
    let mut c = !crc;
    for &b in data {
        c = table[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_known_vector_and_hw_sw_parity() {
        // RFC 3720 / iSCSI standard CRC32C check vector.
        assert_eq!(crc32c_sw(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);

        for len in [0usize, 1, 7, 63, 64, 192, 4096, 65539] {
            let data: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(37).wrapping_add(13) & 0xff) as u8)
                .collect();
            let sw = crc32c_sw(0, &data);
            assert_eq!(crc32c(&data), sw, "crc32c parity mismatch at len={len}");
            // Verify incremental split parity too.
            let mid = len / 2;
            let inc = crc32c_update(crc32c_update(0, &data[..mid]), &data[mid..]);
            assert_eq!(inc, sw, "incremental crc32c mismatch at len={len}");
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("crc") {
                // SAFETY: runtime detection confirmed `crc` feature.
                #[allow(unsafe_code)]
                let hw = unsafe { crc32c_hw(0, &data) };
                assert_eq!(hw, sw, "HW vs SW crc32c mismatch at len={len}");
                let seed = 0xA55A_1234u32;
                // SAFETY: runtime detection confirmed `crc` feature.
                #[allow(unsafe_code)]
                let hw_seeded = unsafe { crc32c_hw(seed, &data) };
                assert_eq!(
                    hw_seeded,
                    crc32c_sw(seed, &data),
                    "seeded mismatch len={len}"
                );
            }
        }
    }

    #[test]
    fn fixed_header_roundtrip_and_tamper_detection() {
        let hdr = FixedHeader {
            version: PMKV_VERSION,
            flags: FLAG_ENCRYPTED | FLAG_TURBOQUANT,
            fingerprint: [0x42; 32],
            header_len: 256,
            payload_len: 4096,
            n_tokens: 128,
            created_ms: 1_700_000_000_123,
            n_bufs: 4,
            mamba_num_layers: 2,
            payload_crc32c: 0xDEAD_BEEF,
            var_crc32c: 0xCAFE_BABE,
            nonce_prefix: [7u8; 12],
            reserved: [0u8; 16],
            header_crc32c: 0,
        };
        let encoded = hdr.encode();
        assert_eq!(encoded.len(), 128);
        let decoded = FixedHeader::decode(&encoded).unwrap();
        assert_eq!(decoded.version, hdr.version);
        assert_eq!(decoded.flags, hdr.flags);
        assert_eq!(decoded.fingerprint, hdr.fingerprint);
        assert_eq!(decoded.header_len, hdr.header_len);
        assert_eq!(decoded.payload_len, hdr.payload_len);
        assert_eq!(decoded.n_tokens, hdr.n_tokens);
        assert_eq!(decoded.created_ms, hdr.created_ms);
        assert_eq!(decoded.n_bufs, hdr.n_bufs);
        assert_eq!(decoded.mamba_num_layers, hdr.mamba_num_layers);
        assert_eq!(decoded.payload_crc32c, hdr.payload_crc32c);
        assert_eq!(decoded.var_crc32c, hdr.var_crc32c);
        assert_eq!(decoded.nonce_prefix, hdr.nonce_prefix);
        assert!(decoded.is_encrypted());
        assert!(decoded.is_turboquant());

        let mut tampered = encoded;
        tampered[20] ^= 0x01;
        assert!(FixedHeader::decode(&tampered).is_err());

        let mut bad_magic = encoded;
        bad_magic[0] = b'X';
        assert!(FixedHeader::decode(&bad_magic).is_err());
    }

    #[test]
    fn encode_var_header_sorts_json_keys_canonically() {
        let cfg = crate::kv_cache::KVCacheConfig::new(2, 64, 2, 16);
        let meta = PmkvMeta {
            digest: "abc".into(),
            kv_config: KvConfigFingerprint::from_config_with(&cfg, "ns", None),
            tokens: vec![1, 2, 3],
            total_tokens: 3,
            token_count_layer: Some(0),
            layer_metas: Vec::new(),
            mamba_num_layers: 0,
            mark_positions: Vec::new(),
            mark_slots: Vec::new(),
            tensor_entries: Vec::new(),
            last_used: 7,
        };
        let (buf, crc) = encode_var_header(&meta).unwrap();
        let trimmed = &buf[..buf.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)];
        let text = std::str::from_utf8(trimmed).unwrap();
        let d_pos = text.find("\"digest\"").unwrap();
        let k_pos = text.find("\"kv_config\"").unwrap();
        let l_pos = text.find("\"last_used\"").unwrap();
        let t_pos = text.find("\"tokens\"").unwrap();
        assert!(d_pos < k_pos && k_pos < l_pos && l_pos < t_pos, "{text}");
        assert_eq!(decode_var_header(&buf, crc).unwrap().digest, "abc");
    }
}
