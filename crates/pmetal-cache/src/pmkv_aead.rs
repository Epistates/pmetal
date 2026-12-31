//! Pure-Rust RFC 8439 ChaCha20-Poly1305 AEAD with 4 MiB chunked framing.
//!
//! Zero external dependencies and zero `unsafe` code.

use std::fs::File;
use std::io::{self, Read};

/// Key length in bytes (256-bit).
#[allow(dead_code)]
pub(crate) const KEY_LEN: usize = 32;
/// Nonce length in bytes (96-bit).
pub(crate) const NONCE_LEN: usize = 12;
/// Poly1305 authentication tag length in bytes (128-bit).
pub(crate) const TAG_LEN: usize = 16;
/// Plaintext chunk length for streaming AEAD framing (4 MiB).
pub(crate) const CHUNK_LEN: usize = 4 * 1024 * 1024;

/// AEAD failure error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AeadError {
    /// Authentication tag mismatch or malformed chunk framing.
    AuthFailed,
    /// Chunk index exceeded 32-bit nonce counter space.
    ChunkOverflow,
}

impl std::fmt::Display for AeadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AuthFailed => f.write_str("PMKV AEAD authentication failed"),
            Self::ChunkOverflow => f.write_str("PMKV AEAD chunk index overflow"),
        }
    }
}

/// Generate a cryptographically random 12-byte nonce prefix from `/dev/urandom`.
pub(crate) fn random_nonce_prefix() -> io::Result<[u8; NONCE_LEN]> {
    let mut f = File::open("/dev/urandom")?;
    let mut out = [0u8; NONCE_LEN];
    f.read_exact(&mut out)?;
    Ok(out)
}

/// Compute exact encrypted byte length for `plaintext_len` bytes using 4 MiB chunks.
pub(crate) fn encrypted_len(plaintext_len: u64) -> Option<u64> {
    if plaintext_len == 0 {
        return Some(0);
    }
    let chunk = CHUNK_LEN as u64;
    let n_chunks = plaintext_len.div_ceil(chunk);
    let tag_bytes = n_chunks.checked_mul(TAG_LEN as u64)?;
    plaintext_len.checked_add(tag_bytes)
}

/// Compute exact plaintext byte length from an on-disk `ciphertext_len` byte count.
pub(crate) fn plaintext_len_from_encrypted(ciphertext_len: u64) -> Option<u64> {
    if ciphertext_len == 0 {
        return Some(0);
    }
    let framed_chunk = (CHUNK_LEN + TAG_LEN) as u64;
    let n_chunks = ciphertext_len.div_ceil(framed_chunk);
    let rem = ciphertext_len % framed_chunk;
    // Every chunk (including the last) must contain at least a tag and 1 plaintext byte.
    if rem != 0 && rem <= TAG_LEN as u64 {
        return None;
    }
    let tag_bytes = n_chunks.checked_mul(TAG_LEN as u64)?;
    ciphertext_len.checked_sub(tag_bytes)
}

/// Derive per-chunk 12-byte nonce: `nonce_prefix[0..8] || (nonce_prefix[8..12] ^ chunk_idx_le32)`.
fn derive_chunk_nonce(
    nonce_prefix: &[u8; NONCE_LEN],
    chunk_idx: u64,
) -> Result<[u8; NONCE_LEN], AeadError> {
    let idx = u32::try_from(chunk_idx).map_err(|_| AeadError::ChunkOverflow)?;
    let mut nonce = *nonce_prefix;
    let idx_bytes = idx.to_le_bytes();
    for i in 0..4 {
        nonce[8 + i] ^= idx_bytes[i];
    }
    Ok(nonce)
}

fn build_chunk_aad(header_bytes: &[u8], chunk_idx: u64, total_plaintext_len: u64) -> Vec<u8> {
    let mut aad = Vec::with_capacity(header_bytes.len() + 16);
    aad.extend_from_slice(header_bytes);
    aad.extend_from_slice(&chunk_idx.to_le_bytes());
    aad.extend_from_slice(&total_plaintext_len.to_le_bytes());
    aad
}

/// Encrypt `plaintext` in 4 MiB chunks, binding `header_bytes`, `chunk_idx`, and `total_len` in AAD.
pub(crate) fn encrypt_chunked(
    key: &[u8; KEY_LEN],
    nonce_prefix: &[u8; NONCE_LEN],
    header_bytes: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, AeadError> {
    let total_len = plaintext.len() as u64;
    let out_cap = encrypted_len(total_len).ok_or(AeadError::ChunkOverflow)? as usize;
    let mut out = Vec::with_capacity(out_cap);
    for (idx, chunk) in plaintext.chunks(CHUNK_LEN).enumerate() {
        let chunk_idx = idx as u64;
        let nonce = derive_chunk_nonce(nonce_prefix, chunk_idx)?;
        let aad = build_chunk_aad(header_bytes, chunk_idx, total_len);
        let mut buf = chunk.to_vec();
        let tag = aead_encrypt_in_place(key, &nonce, &aad, &mut buf);
        out.extend_from_slice(&buf);
        out.extend_from_slice(&tag);
    }
    Ok(out)
}

/// Decrypt and authenticate 4 MiB chunked ciphertext produced by [`encrypt_chunked`].
pub(crate) fn decrypt_chunked(
    key: &[u8; KEY_LEN],
    nonce_prefix: &[u8; NONCE_LEN],
    header_bytes: &[u8],
    ciphertext: &[u8],
) -> Result<Vec<u8>, AeadError> {
    let total_len =
        plaintext_len_from_encrypted(ciphertext.len() as u64).ok_or(AeadError::AuthFailed)?;
    let mut out = Vec::with_capacity(total_len as usize);
    let framed_chunk = CHUNK_LEN + TAG_LEN;
    for (idx, frame) in ciphertext.chunks(framed_chunk).enumerate() {
        if frame.len() <= TAG_LEN {
            return Err(AeadError::AuthFailed);
        }
        let split = frame.len() - TAG_LEN;
        let (ct, tag_slice) = frame.split_at(split);
        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(tag_slice);
        let chunk_idx = idx as u64;
        let nonce = derive_chunk_nonce(nonce_prefix, chunk_idx)?;
        let aad = build_chunk_aad(header_bytes, chunk_idx, total_len);
        let mut buf = ct.to_vec();
        aead_decrypt_in_place(key, &nonce, &aad, &mut buf, &tag)?;
        out.extend_from_slice(&buf);
    }
    if out.len() as u64 != total_len {
        return Err(AeadError::AuthFailed);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// RFC 8439 ChaCha20-Poly1305 primitives
// ---------------------------------------------------------------------------

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[off..off + 4]);
    u32::from_le_bytes(b)
}

fn chacha20_block(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> [u8; 64] {
    let initial = [
        0x6170_7865,
        0x3320_646e,
        0x7962_2d32,
        0x6b20_6574,
        read_u32_le(key, 0),
        read_u32_le(key, 4),
        read_u32_le(key, 8),
        read_u32_le(key, 12),
        read_u32_le(key, 16),
        read_u32_le(key, 20),
        read_u32_le(key, 24),
        read_u32_le(key, 28),
        counter,
        read_u32_le(nonce, 0),
        read_u32_le(nonce, 4),
        read_u32_le(nonce, 8),
    ];
    let mut work = initial;
    for _ in 0..10 {
        quarter_round(&mut work, 0, 4, 8, 12);
        quarter_round(&mut work, 1, 5, 9, 13);
        quarter_round(&mut work, 2, 6, 10, 14);
        quarter_round(&mut work, 3, 7, 11, 15);
        quarter_round(&mut work, 0, 5, 10, 15);
        quarter_round(&mut work, 1, 6, 11, 12);
        quarter_round(&mut work, 2, 7, 8, 13);
        quarter_round(&mut work, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = work[i].wrapping_add(initial[i]).to_le_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&word);
    }
    out
}

fn chacha20_xor(
    key: &[u8; KEY_LEN],
    initial_counter: u32,
    nonce: &[u8; NONCE_LEN],
    data: &mut [u8],
) {
    let mut counter = initial_counter;
    for chunk in data.chunks_mut(64) {
        let stream = chacha20_block(key, counter, nonce);
        for (dst, &s) in chunk.iter_mut().zip(stream.iter()) {
            *dst ^= s;
        }
        counter = counter.wrapping_add(1);
    }
}

fn poly1305_key_gen(key: &[u8; KEY_LEN], nonce: &[u8; NONCE_LEN]) -> [u8; 32] {
    let block = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block[..32]);
    otk
}

/// Poly1305 MAC over `2^130 - 5` using radix-`2^44 / 2^44 / 2^42` arithmetic.
struct Poly1305 {
    r0: u64,
    r1: u64,
    r2: u64,
    s1: u64,
    s2: u64,
    h0: u64,
    h1: u64,
    h2: u64,
    pad0: u64,
    pad1: u64,
}

impl Poly1305 {
    fn new(key: &[u8; 32]) -> Self {
        let read_u64 = |off: usize| -> u64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&key[off..off + 8]);
            u64::from_le_bytes(b)
        };
        // Clamp r according to RFC 8439 Section 2.5.1.
        let mut r_bytes = [0u8; 16];
        r_bytes.copy_from_slice(&key[..16]);
        r_bytes[3] &= 15;
        r_bytes[7] &= 15;
        r_bytes[11] &= 15;
        r_bytes[15] &= 15;
        r_bytes[4] &= 252;
        r_bytes[8] &= 252;
        r_bytes[12] &= 252;
        let r = u128::from_le_bytes(r_bytes);
        let r0 = (r & ((1u128 << 44) - 1)) as u64;
        let r1 = ((r >> 44) & ((1u128 << 44) - 1)) as u64;
        let r2 = (r >> 88) as u64;
        Self {
            r0,
            r1,
            r2,
            s1: r1 * 5 * 4,
            s2: r2 * 5 * 4,
            h0: 0,
            h1: 0,
            h2: 0,
            pad0: read_u64(16),
            pad1: read_u64(24),
        }
    }

    fn process_block(&mut self, block: &[u8; 16], is_final: bool) {
        let lo = {
            let mut b = [0u8; 8];
            b.copy_from_slice(&block[..8]);
            u64::from_le_bytes(b)
        };
        let hi = {
            let mut b = [0u8; 8];
            b.copy_from_slice(&block[8..16]);
            u64::from_le_bytes(b)
        };
        let mask44 = (1u64 << 44) - 1;
        let mask42 = (1u64 << 42) - 1;
        let hibit = if is_final { 0u64 } else { 1u64 << 40 };

        let h0 = self.h0.wrapping_add(lo & mask44);
        let h1 = self.h1.wrapping_add(((lo >> 44) | (hi << 20)) & mask44);
        let h2 = self.h2.wrapping_add((hi >> 24) | hibit);

        // Wait: with s1 = r1*20, s2 = r2*20, verify radix!
        // In 44/44/42: 2^130 = 2^88 * 2^42 ≡ 5 * 2^0, so:
        //   r2 * 2^88 * h1 * 2^44 = h1 * r2 * 2^132 ≡ h1 * r2 * 20
        //   r1 * 2^44 * h2 * 2^88 = h2 * r1 * 2^132 ≡ h2 * r1 * 20
        //   r2 * 2^88 * h2 * 2^88 = h2 * r2 * 2^176 ≡ h2 * r2 * 20 * 2^44
        // Everything aligns cleanly on 2^44, 2^44, 2^42!
        let d0 = u128::from(h0) * u128::from(self.r0)
            + u128::from(h1) * u128::from(self.s2)
            + u128::from(h2) * u128::from(self.s1);
        let mut d1 = u128::from(h0) * u128::from(self.r1)
            + u128::from(h1) * u128::from(self.r0)
            + u128::from(h2) * u128::from(self.s2);
        let mut d2 = u128::from(h0) * u128::from(self.r2)
            + u128::from(h1) * u128::from(self.r1)
            + u128::from(h2) * u128::from(self.r0);

        let c0 = d0 >> 44;
        let h0 = (d0 as u64) & mask44;
        d1 += c0;
        let c1 = d1 >> 44;
        let h1 = (d1 as u64) & mask44;
        d2 += c1;
        let c2 = d2 >> 42;
        let mut h2 = (d2 as u64) & mask42;

        let h0 = h0 + (c2 as u64) * 5;
        let c = h0 >> 44;
        self.h0 = h0 & mask44;
        let h1 = h1 + c;
        let c = h1 >> 44;
        self.h1 = h1 & mask44;
        h2 = h2.wrapping_add(c);
        self.h2 = h2;
    }

    fn update_padded(&mut self, data: &[u8]) {
        let (chunks, rem) = data.as_chunks::<16>();
        for c in chunks {
            self.process_block(c, false);
        }
        if !rem.is_empty() {
            let mut blk = [0u8; 16];
            blk[..rem.len()].copy_from_slice(rem);
            self.process_block(&blk, false);
        }
    }

    fn finish(mut self) -> [u8; TAG_LEN] {
        let mask44 = (1u64 << 44) - 1;
        let mask42 = (1u64 << 42) - 1;

        // Full carry propagation.
        let c = self.h1 >> 44;
        self.h1 &= mask44;
        self.h2 += c;
        let c = self.h2 >> 42;
        self.h2 &= mask42;
        self.h0 += c * 5;
        let c = self.h0 >> 44;
        self.h0 &= mask44;
        self.h1 += c;
        let c = self.h1 >> 44;
        self.h1 &= mask44;
        self.h2 += c;
        let c = self.h2 >> 42;
        self.h2 &= mask42;
        self.h0 += c * 5;
        let c = self.h0 >> 44;
        self.h0 &= mask44;
        self.h1 += c;

        // Compute h + 5 - 2^130 = h - p.
        let mut g0 = self.h0 + 5;
        let c = g0 >> 44;
        g0 &= mask44;
        let mut g1 = self.h1 + c;
        let c = g1 >> 44;
        g1 &= mask44;
        let g2 = self.h2.wrapping_add(c).wrapping_sub(1u64 << 42);

        // Select g if h >= p (MSB of g2 is 0), else h.
        let mask = (g2 >> 63).wrapping_sub(1);
        let h0 = (g0 & mask) | (self.h0 & !mask);
        let h1 = (g1 & mask) | (self.h1 & !mask);
        let h2 = (g2 & mask) | (self.h2 & !mask);

        // Pack 130-bit value to little-endian 128-bit and add s (mod 2^128).
        let f0 = (h0) | (h1 << 44);
        let f1 = (h1 >> 20) | (h2 << 24);
        let (sum0, carry) = f0.overflowing_add(self.pad0);
        let sum1 = f1.wrapping_add(self.pad1).wrapping_add(u64::from(carry));
        let mut tag = [0u8; TAG_LEN];
        tag[..8].copy_from_slice(&sum0.to_le_bytes());
        tag[8..16].copy_from_slice(&sum1.to_le_bytes());
        tag
    }
}

fn poly1305_aead_tag(otk: &[u8; 32], aad: &[u8], ciphertext: &[u8]) -> [u8; TAG_LEN] {
    let mut mac = Poly1305::new(otk);
    mac.update_padded(aad);
    mac.update_padded(ciphertext);
    let mut lens = [0u8; 16];
    lens[..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
    lens[8..16].copy_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    mac.process_block(&lens, false);
    mac.finish()
}

fn ct_eq_16(a: &[u8; TAG_LEN], b: &[u8; TAG_LEN]) -> bool {
    let mut diff = 0u8;
    for i in 0..TAG_LEN {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

pub(crate) fn aead_encrypt_in_place(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    buffer: &mut [u8],
) -> [u8; TAG_LEN] {
    let otk = poly1305_key_gen(key, nonce);
    chacha20_xor(key, 1, nonce, buffer);
    poly1305_aead_tag(&otk, aad, buffer)
}

pub(crate) fn aead_decrypt_in_place(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    buffer: &mut [u8],
    tag: &[u8; TAG_LEN],
) -> Result<(), AeadError> {
    let otk = poly1305_key_gen(key, nonce);
    let expected = poly1305_aead_tag(&otk, aad, buffer);
    if !ct_eq_16(&expected, tag) {
        return Err(AeadError::AuthFailed);
    }
    chacha20_xor(key, 1, nonce, buffer);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8439_section_2_8_2_test_vector() {
        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you \
only one tip for the future, sunscreen would be it.";
        let expected_ct: [u8; 114] = [
            0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef,
            0x7e, 0xc2, 0xa4, 0xad, 0xed, 0x51, 0x29, 0x6e, 0x08, 0xfe, 0xa9, 0xe2, 0xb5, 0xa7,
            0x36, 0xee, 0x62, 0xd6, 0x3d, 0xbe, 0xa4, 0x5e, 0x8c, 0xa9, 0x67, 0x12, 0x82, 0xfa,
            0xfb, 0x69, 0xda, 0x92, 0x72, 0x8b, 0x1a, 0x71, 0xde, 0x0a, 0x9e, 0x06, 0x0b, 0x29,
            0x05, 0xd6, 0xa5, 0xb6, 0x7e, 0xcd, 0x3b, 0x36, 0x92, 0xdd, 0xbd, 0x7f, 0x2d, 0x77,
            0x8b, 0x8c, 0x98, 0x03, 0xae, 0xe3, 0x28, 0x09, 0x1b, 0x58, 0xfa, 0xb3, 0x24, 0xe4,
            0xfa, 0xd6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8b, 0x48, 0x31, 0xd7, 0xbc, 0x3f, 0xf4,
            0xde, 0xf0, 0x8e, 0x4b, 0x7a, 0x9d, 0xe5, 0x76, 0xd2, 0x65, 0x86, 0xce, 0xc6, 0x4b,
            0x61, 0x16,
        ];
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];

        let mut buf = plaintext.to_vec();
        let tag = aead_encrypt_in_place(&key, &nonce, &aad, &mut buf);
        assert_eq!(buf.as_slice(), expected_ct.as_slice());
        assert_eq!(tag, expected_tag);

        aead_decrypt_in_place(&key, &nonce, &aad, &mut buf, &tag).unwrap();
        assert_eq!(buf.as_slice(), plaintext.as_slice());

        // Flip 1 bit in tag or AAD or ciphertext must reject without mutating buffer.
        let mut ct = expected_ct.to_vec();
        let mut bad_tag = expected_tag;
        bad_tag[0] ^= 1;
        assert_eq!(
            aead_decrypt_in_place(&key, &nonce, &aad, &mut ct, &bad_tag),
            Err(AeadError::AuthFailed)
        );
        assert_eq!(ct.as_slice(), expected_ct.as_slice());

        let mut bad_aad = aad;
        bad_aad[5] ^= 1;
        assert_eq!(
            aead_decrypt_in_place(&key, &nonce, &bad_aad, &mut ct, &expected_tag),
            Err(AeadError::AuthFailed)
        );
    }

    #[test]
    fn chunked_4mib_roundtrip_and_tamper_rejection() {
        let key = [0x5au8; 32];
        let nonce_prefix = [0x3cu8; 12];
        let header = b"PMKV0001-header-bytes-for-aad";
        // 4 MiB + 12345 bytes forces 2 chunks including a partial tail chunk.
        let len = CHUNK_LEN + 12_345;
        let plain: Vec<u8> = (0..len).map(|i| ((i * 31) ^ (i >> 8)) as u8).collect();
        let ct = encrypt_chunked(&key, &nonce_prefix, header, &plain).unwrap();
        assert_eq!(ct.len() as u64, encrypted_len(len as u64).unwrap());
        assert_eq!(ct.len(), len + 2 * TAG_LEN);

        let dec = decrypt_chunked(&key, &nonce_prefix, header, &ct).unwrap();
        assert_eq!(dec, plain);

        // Tamper chunk 1 ciphertext.
        let mut bad_ct = ct.clone();
        bad_ct[CHUNK_LEN + 50] ^= 0x80;
        assert_eq!(
            decrypt_chunked(&key, &nonce_prefix, header, &bad_ct),
            Err(AeadError::AuthFailed)
        );

        // Tamper header AAD.
        assert_eq!(
            decrypt_chunked(&key, &nonce_prefix, b"PMKV0001-wrong-header", &ct),
            Err(AeadError::AuthFailed)
        );

        // Truncate trailing tag.
        assert_eq!(
            decrypt_chunked(&key, &nonce_prefix, header, &ct[..ct.len() - 1]),
            Err(AeadError::AuthFailed)
        );
    }
}
