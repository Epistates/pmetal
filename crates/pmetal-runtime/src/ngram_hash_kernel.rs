//! Fused Metal kernel for Qwen4 PLE n-gram hashing (`pmetal_qwen4_ngram_hash`).
//!
//! Computes prime-modulus table row indices directly on GPU from a token history
//! tensor `[B, ctx_len + L]` with EOS segment resetting:
//!
//! - Uses `ulong` wrapping multiplication (zero C++ signed-overflow UB).
//! - Uses signed Euclidean remainder `((m % p) + p) % p + off`, matching
//!   Rust's `i64::rem_euclid` bit-for-bit even on negative wrapping hashes.

use crate::MetalKernel;
use crate::compat::{Array, Dtype, Exception};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const NGRAM_HASH_SOURCE: &str = r#"
    uint lh = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;

    int B = history_shape[0];
    int hist_len = history_shape[1];
    int H = head_vocab_sizes_shape[0];

    int ctx_len = iparams[0];
    int ngram_size = iparams[1];
    int heads_per_ngram = iparams[2];
    uint eos_lo = uint(iparams[3]);
    uint eos_hi = uint(iparams[4]);
    long eos = long(ulong(eos_lo) | (ulong(eos_hi) << 32u));

    int L = hist_len - ctx_len;
    if (int(b) >= B || L <= 0 || H <= 0 || heads_per_ngram <= 0) {
        return;
    }
    uint total_lh = uint(L) * uint(H);
    if (lh >= total_lh) {
        return;
    }

    int l = int(lh / uint(H));
    int h = int(lh % uint(H));
    int t = ctx_len + l;
    int order = 2 + (h / heads_per_ngram);
    if (order > ngram_size) {
        order = ngram_size;
    }

    long off = head_offsets[h];
    long p = head_vocab_sizes[h];
    ulong out_idx = (ulong(b) * ulong(L) + ulong(l)) * ulong(H) + ulong(h);
    if (p <= 0 || order <= 0) {
        rows[out_idx] = int(off);
        return;
    }

    int64_t row_base = int64_t(b) * history_strides[0];
    int64_t t_stride = history_strides[1];

    long tok0 = long(history[row_base + int64_t(t) * t_stride]);
    ulong mixed = ulong(tok0) * ulong(multipliers[0]);

    bool hit_eos = false;
    for (int pos = 1; pos < order; ++pos) {
        long tok;
        if (hit_eos || t < pos) {
            tok = eos;
        } else {
            long prev = long(history[row_base + int64_t(t - pos) * t_stride]);
            if (prev == eos) {
                hit_eos = true;
                tok = eos;
            } else {
                tok = prev;
            }
        }
        mixed ^= ulong(tok) * ulong(multipliers[pos]);
    }

    long m = long(mixed);
    long rem = ((m % p) + p) % p;
    rows[out_idx] = int(rem + off);
"#;

fn ngram_hash_metal_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_qwen4_ngram_hash",
            &[
                "history",
                "multipliers",
                "head_vocab_sizes",
                "head_offsets",
                "iparams",
            ],
            &["rows"],
            NGRAM_HASH_SOURCE,
            HEADER,
        )
        .expect("pmetal_qwen4_ngram_hash MetalKernel definition")
        .allow_strided_inputs()
    })
}

/// Construct a 1D `Int64` [`Array`] without truncating values to `i32`.
///
/// (`InlineArray::from_slice::<i64>` truncates through `i32`, so Qwen4 PLE
/// multipliers and prime offsets must go through this bit-exact view.)
pub fn i64_slice_to_array(data: &[i64]) -> Array {
    if data.is_empty() {
        return Array::zeros(&[0], Dtype::Int64.as_i32());
    }
    let mut words = Vec::with_capacity(data.len() * 2);
    for &v in data {
        let u = v as u64;
        words.push((u & 0xFFFF_FFFF) as u32);
        words.push((u >> 32) as u32);
    }
    Array::from_u32_slice(&words, &[(data.len() * 2) as i32]).view(Dtype::Int64.as_i32())
}

/// Compute Qwen4 PLE n-gram hash table row indices on GPU.
///
/// # Inputs
/// - `history`: `[B, ctx_len + L]` `Int32` token history
/// - `multipliers`: `[ngram_size]` `Int64` per-position odd multipliers
/// - `head_vocab_sizes`: `[H]` `Int64` prime table sizes per head
/// - `head_offsets`: `[H]` `Int64` row offsets per head
/// - `ctx_len`: number of prefix context tokens in `history`
/// - `ngram_size`: maximum n-gram order (`>= 2`)
/// - `heads_per_ngram`: number of hash heads per n-gram order (`2..=ngram_size`)
/// - `eos`: 64-bit EOS token id (split into `[eos_lo, eos_hi]` in `iparams`)
///
/// # Returns
/// `rows` tensor of shape `[B, L, H]` with dtype `Int32`.
#[allow(clippy::too_many_arguments)]
pub fn ngram_hash_rows(
    history: &Array,
    multipliers: &Array,
    head_vocab_sizes: &Array,
    head_offsets: &Array,
    ctx_len: i32,
    ngram_size: i32,
    heads_per_ngram: i32,
    eos: i64,
) -> Result<Array, Exception> {
    if history.ndim() != 2 || history.dtype() != Dtype::Int32 {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: history must be 2D Int32 [B, ctx_len+L], got shape={:?} dtype={:?}",
            history.shape(),
            history.dtype()
        )));
    }
    if multipliers.ndim() != 1 || multipliers.dtype() != Dtype::Int64 {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: multipliers must be 1D Int64, got shape={:?} dtype={:?}",
            multipliers.shape(),
            multipliers.dtype()
        )));
    }
    if head_vocab_sizes.ndim() != 1 || head_vocab_sizes.dtype() != Dtype::Int64 {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: head_vocab_sizes must be 1D Int64, got shape={:?} dtype={:?}",
            head_vocab_sizes.shape(),
            head_vocab_sizes.dtype()
        )));
    }
    if head_offsets.ndim() != 1 || head_offsets.dtype() != Dtype::Int64 {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: head_offsets must be 1D Int64, got shape={:?} dtype={:?}",
            head_offsets.shape(),
            head_offsets.dtype()
        )));
    }
    let b = history.dim(0);
    let hist_len = history.dim(1);
    let h = head_vocab_sizes.dim(0);
    if ctx_len < 0 || hist_len < ctx_len {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: invalid ctx_len={ctx_len} for hist_len={hist_len}"
        )));
    }
    let l = hist_len - ctx_len;
    if ngram_size < 2 || multipliers.dim(0) < ngram_size {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: ngram_size={ngram_size} exceeds multipliers len={}",
            multipliers.dim(0)
        )));
    }
    if heads_per_ngram <= 0 || head_offsets.dim(0) != h {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: invalid heads_per_ngram={heads_per_ngram} or offsets len={} != {h}",
            head_offsets.dim(0)
        )));
    }
    let expected_h = (ngram_size - 1) * heads_per_ngram;
    if h != expected_h {
        return Err(Exception::custom(format!(
            "ngram_hash_rows: head count H={h} != (ngram_size - 1) * heads_per_ngram = {expected_h}"
        )));
    }
    if b == 0 || l == 0 || h == 0 {
        return Ok(Array::zeros(&[b, l, h], Dtype::Int32.as_i32()));
    }

    let eos_bits = eos as u64;
    let eos_lo = (eos_bits & 0xFFFF_FFFF) as u32 as i32;
    let eos_hi = (eos_bits >> 32) as u32 as i32;
    let iparams = Array::from_i32_slice(&[ctx_len, ngram_size, heads_per_ngram, eos_lo, eos_hi]);

    let total_lh = l
        .checked_mul(h)
        .ok_or_else(|| Exception::custom(format!("ngram_hash_rows: L*H overflow ({l} * {h})")))?;
    let tg_x = total_lh.clamp(1, 256);
    let out_shape = [b, l, h];

    let mut outputs = ngram_hash_metal_kernel()
        .call(
            &[
                history,
                multipliers,
                head_vocab_sizes,
                head_offsets,
                &iparams,
            ],
            &[(&out_shape[..], Dtype::Int32)],
            [total_lh, b, 1],
            [tg_x, 1, 1],
            &[],
        )
        .map_err(|e| Exception::custom(e.to_string()))?;

    outputs
        .pop()
        .ok_or_else(|| Exception::custom("pmetal_qwen4_ngram_hash returned no output"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn cpu_reference(
        history_batch: &[Vec<i32>],
        multipliers: &[i64],
        head_vocab_sizes: &[i64],
        head_offsets: &[i64],
        ctx_len: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        eos: i64,
    ) -> Vec<i32> {
        let h = head_vocab_sizes.len();
        let mut out = Vec::new();
        for history in history_batch {
            let mut last_eos_before = Vec::with_capacity(history.len());
            let mut last: Option<usize> = None;
            for (i, &tok) in history.iter().enumerate() {
                last_eos_before.push(last);
                if i64::from(tok) == eos {
                    last = Some(i);
                }
            }
            let shifted = |t: usize, shift: usize| -> i64 {
                if shift == 0 {
                    return i64::from(history[t]);
                }
                let seg_start = last_eos_before[t].map_or(0, |e| e + 1);
                if t >= shift && t - seg_start >= shift {
                    i64::from(history[t - shift])
                } else {
                    eos
                }
            };
            for t in ctx_len..history.len() {
                for order in 2..=ngram_size {
                    let mut mixed = shifted(t, 0).wrapping_mul(multipliers[0]);
                    for (pos, &mult) in multipliers.iter().enumerate().take(order).skip(1) {
                        mixed ^= shifted(t, pos).wrapping_mul(mult);
                    }
                    let first_head = (order - 2) * heads_per_ngram;
                    for head in first_head..first_head + heads_per_ngram {
                        let row = mixed.rem_euclid(head_vocab_sizes[head]) + head_offsets[head];
                        out.push(row as i32);
                    }
                }
            }
            debug_assert_eq!(out.len() % h, 0);
        }
        out
    }

    #[test]
    fn ngram_hash_bit_exact_eos_and_negative_wrapping_parity() {
        let ngram_size = 4usize;
        let heads_per_ngram = 3usize;
        let h = (ngram_size - 1) * heads_per_ngram;
        let eos: i64 = 999;

        // Large multipliers engineered to overflow signed i64 and produce negative
        // wrapping hashes (including high-bit sign flips).
        let multipliers = vec![
            0x7FFF_FFFF_FFFF_FF07_i64,
            -0x5A5A_5A5A_5A5A_5A5B_i64,
            0x4123_4567_89AB_CDEF_i64,
            -0x7111_2222_3333_4445_i64,
        ];
        let head_vocab_sizes: Vec<i64> = (0..h).map(|i| 1009 + (i as i64) * 37).collect();
        let mut head_offsets = Vec::with_capacity(h);
        let mut acc = 0i64;
        for &sz in &head_vocab_sizes {
            head_offsets.push(acc);
            acc += sz;
        }

        let ctx_len = 3usize;
        let l = 10usize;
        // Row 0: EOS inside context.
        // Row 1: mid-sequence EOS resets subsequent positions.
        // Row 2: negative token ids + consecutive EOS tokens.
        let batch = vec![
            vec![12, 999, 7, 15, 22, 31, 4, 88, 91, 102, 5, 6, 7],
            vec![3, 4, 5, 6, 999, 10, 11, 12, 999, 999, 13, 14, 15],
            vec![
                -1, -42, 77777, -123456, 999, -9, 100001, 0, 1, 2, -3, 999, 4,
            ],
        ];
        let flat: Vec<i32> = batch.iter().flatten().copied().collect();

        let history_arr =
            Array::from_i32_slice_shaped(&flat, &[batch.len() as i32, (ctx_len + l) as i32]);
        let mult_arr = i64_slice_to_array(&multipliers);
        let sizes_arr = i64_slice_to_array(&head_vocab_sizes);
        let offsets_arr = i64_slice_to_array(&head_offsets);

        let got = ngram_hash_rows(
            &history_arr,
            &mult_arr,
            &sizes_arr,
            &offsets_arr,
            ctx_len as i32,
            ngram_size as i32,
            heads_per_ngram as i32,
            eos,
        )
        .unwrap();
        got.eval();
        crate::check_unobserved_error().expect("no unobserved runtime error");

        assert_eq!(got.shape(), [batch.len() as i32, l as i32, h as i32]);
        assert_eq!(got.dtype(), Dtype::Int32);
        let got_vec = got.as_slice::<i32>().to_vec();
        let want_vec = cpu_reference(
            &batch,
            &multipliers,
            &head_vocab_sizes,
            &head_offsets,
            ctx_len,
            ngram_size,
            heads_per_ngram,
            eos,
        );
        assert_eq!(got_vec, want_vec);
    }

    #[test]
    fn ngram_hash_handles_64bit_eos_and_zero_ctx() {
        // 64-bit EOS outside i32 range: tests eos_lo / eos_hi reconstruction.
        let eos: i64 = (0x1234_5678_i64 << 32) | 0x9ABC_DEF1_u32 as i64;
        let multipliers = vec![
            0x243F_6A88_85A3_08D3_i64,
            0x1319_8A2E_0370_7345_i64,
            0x0543_21AB_CDEF_1235_i64,
        ];
        let head_vocab_sizes = vec![503i64, 509, 521, 523];
        let head_offsets = vec![0i64, 503, 1012, 1533];

        let batch = vec![vec![10, 20, 30, 40, 50], vec![1, 2, 3, 4, 5]];
        let flat: Vec<i32> = batch.iter().flatten().copied().collect();
        let history_arr = Array::from_i32_slice_shaped(&flat, &[2, 5]);
        let mult_arr = i64_slice_to_array(&multipliers);
        let sizes_arr = i64_slice_to_array(&head_vocab_sizes);
        let offsets_arr = i64_slice_to_array(&head_offsets);

        let got = ngram_hash_rows(
            &history_arr,
            &mult_arr,
            &sizes_arr,
            &offsets_arr,
            0,
            3,
            2,
            eos,
        )
        .unwrap();
        got.eval();
        let want = cpu_reference(
            &batch,
            &multipliers,
            &head_vocab_sizes,
            &head_offsets,
            0,
            3,
            2,
            eos,
        );
        assert_eq!(got.as_slice::<i32>(), want.as_slice());
    }
}
