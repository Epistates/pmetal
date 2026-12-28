//! Chunked split LM head with in-graph ANE ArgMax.
//!
//! Modern LLMs ship 128K–262K token vocabularies (Llama 3: 128K, Qwen 3: 152K,
//! Gemma 3/4: 262K). Projecting the final hidden state and transferring 262K
//! FP16 logits (~524 KB/token) across IOSurface every decode step wastes ANE
//! bandwidth and can hit per-op channel limits on the ANE compiler.
//!
//! [`AneSplitLmHeadPlan`] automatically partitions any vocabulary into balanced
//! chunks (`<= max_chunk_vocab` channels, e.g. 16,384), and
//! [`build_split_lm_head_argmax_mil`] generates a 100% pure-FP16 MIL 1.3
//! program that executes:
//! 1. Final RMSNorm (`final_norm`, `rms_norm_eps`) matching `gen_lm_head`
//! 2. `conv(1x1)` projection into `[1, chunk_vocab, 1, width]` (tail padded
//!    with `-65504.0h` to `G * B`, `B = 128`)
//! 3. Factored `G × B` pure-FP16 argmax with exact lowest-index tie-breaking
//!    via reversed `rev_g = [G..1]` and `rev_b = [B..1]` masks
//!
//! Outputs (in alphabetical order for ANE surface binding), each
//! `tensor<fp16, [1, 1, 1, width]>` (2 bytes/elem):
//! - `o_b`: winning column index `0..B` within group `o_g`
//! - `o_g`: winning group index `0..G`
//! - `o_val`: chunk maximum logit value
//!
//! The host reconstructs `local_idx = o_g * B + o_b` and merges chunk winners
//! via [`reduce_chunk_winners`].

use std::ops::Range;

use crate::ane::extend::{WeightFormat, emit_rmsnorm};
use crate::ane::kernel::{KernelOutput, WeightBlob};
use crate::ane::mil::MilProgram;
use crate::ane::runtime::WeightDict;

/// Default maximum output channels per LM-head conv chunk on ANE (safe across
/// M1–M5 and matches 16-way split on 262K Gemma vocabularies).
pub const DEFAULT_MAX_LM_HEAD_CHUNK: usize = 16_384;

/// Inner block width `B` for pure-FP16 factored `G × B` argmax.
///
/// Both `B = 128` and `G = ceil(chunk_vocab / 128)` (up to 2048 -> 262K vocab)
/// are exactly representable as integers in IEEE FP16.
pub const ARGMAX_BLOCK_SIZE: usize = 128;

/// Maximum finite negative FP16 value used to pad tail channels in factored
/// `G × B` argmax so padding can never beat a real logit.
const FP16_NEG_MAX: f32 = -65_504.0;

/// Partitioning plan for a vocabulary across ANE LM-head chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AneSplitLmHeadPlan {
    /// Full model vocabulary size.
    pub vocab_size: usize,
    /// Hidden state dimension (`in_channels`).
    pub dim: usize,
    /// Vocabulary token-id range owned by each chunk.
    pub chunks: Vec<Range<usize>>,
}

impl AneSplitLmHeadPlan {
    /// Partition `vocab_size` into balanced contiguous chunks each of size
    /// `<= max_chunk_vocab`.
    pub fn new(vocab_size: usize, dim: usize, max_chunk_vocab: usize) -> Self {
        let cap = max_chunk_vocab.max(1);
        let num_chunks = vocab_size.div_ceil(cap).max(1);
        let base = vocab_size / num_chunks;
        let rem = vocab_size % num_chunks;
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut start = 0;
        for i in 0..num_chunks {
            let len = base + usize::from(i < rem);
            chunks.push(start..start + len);
            start += len;
        }
        Self {
            vocab_size,
            dim,
            chunks,
        }
    }

    /// Number of LM-head chunks.
    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }
}

/// Winner emitted by a single LM-head chunk on ANE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkWinner {
    /// Winning index relative to the chunk (`0..chunk.len()`).
    pub local_index: u32,
    /// Winning logit value.
    pub value: f32,
}

/// Reconstruct a chunk-local index from factored FP16 `(o_g, o_b)` outputs.
#[inline]
#[must_use]
pub fn decode_factored_argmax(g: f32, b: f32) -> u32 {
    let gi = g.round().max(0.0) as u32;
    let bi = b.round().max(0.0) as u32;
    gi * (ARGMAX_BLOCK_SIZE as u32) + bi
}

/// Reduce per-chunk `(local_index, max_logit)` winners into the exact global
/// `(token_id, max_logit)` across the full vocabulary.
///
/// Ties break toward the lower token id, matching standard `argmax`.
pub fn reduce_chunk_winners(plan: &AneSplitLmHeadPlan, winners: &[ChunkWinner]) -> (u32, f32) {
    assert_eq!(
        plan.chunks.len(),
        winners.len(),
        "chunk winner count must match plan"
    );
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (range, winner) in plan.chunks.iter().zip(winners) {
        let global_id = range.start as u32 + winner.local_index;
        if winner.value > best_val || (winner.value == best_val && global_id < best_id) {
            best_val = winner.value;
            best_id = global_id;
        }
    }
    (best_id, best_val)
}

/// Emit a pure-FP16 factored `G × B` argmax over `logits_name`
/// `[1, chunk_vocab, 1, width]`, returning `(o_b, o_g, o_val)` each of shape
/// `tensor<fp16, [1, 1, 1, width]>` with exact lowest-index tie-breaking.
fn emit_factored_fp16_argmax(
    p: &mut MilProgram,
    weights: &mut WeightDict,
    logits_name: &str,
    chunk_vocab: usize,
    width: usize,
) {
    let b = ARGMAX_BLOCK_SIZE;
    let g = chunk_vocab.div_ceil(b);
    assert!(
        g > 0 && g <= 2048,
        "chunk_vocab={chunk_vocab} produces G={g}, outside exact FP16 integer range 1..=2048"
    );
    let padded_vocab = g * b;
    let pad_len = padded_vocab - chunk_vocab;

    let padded_name = if pad_len == 0 {
        logits_name.to_string()
    } else {
        let pad_path = "@model_path/weights/argmax_pad.bin";
        let pad_bits = vec![half::f16::from_f32(FP16_NEG_MAX).to_bits(); pad_len * width];
        p.emit_weight_const("argmax_pad", &[1, pad_len, 1, width], pad_path);
        weights.add(pad_path, WeightBlob::from_fp16(&pad_bits));
        p.emit_scalar_const("cat_ch", "int32", "1");
        p.emit_scalar_const("cat_il", "bool", "false");
        p.emit_concat(
            "logits_padded",
            &[1, padded_vocab, 1, width],
            "cat_ch",
            "cat_il",
            &[logits_name, "argmax_pad"],
        );
        "logits_padded".to_string()
    };

    // Reshape flat logits into [1, G, B, width].
    p.emit_tensor_const("rs_gb", &[4], "int32", &format!("[1,{g},{b},{width}]"));
    p.emit_reshape("lg", &[1, g, b, width], "rs_gb", &padded_name);

    p.emit_int32_1d("axes_b", &[2]);
    p.emit_bool_scalar("kd_true", true);

    // Group maxima [1, G, 1, width] and overall chunk maximum [1, 1, 1, width].
    p.emit_reduce(
        "reduce_max",
        "g_max",
        &[1, g, 1, width],
        "lg",
        "axes_b",
        "kd_true",
    );
    p.emit_reduce(
        "reduce_max",
        "o_val",
        &[1, 1, 1, width],
        "g_max",
        "ax1",
        "kd_true",
    );

    // Tie-break group index toward the LOWEST group using rev_g = [G, G-1, ..., 1].
    let rev_g_path = "@model_path/weights/argmax_rev_g.bin";
    let rev_g_bits: Vec<u16> = (0..g)
        .map(|i| half::f16::from_f32((g - i) as f32).to_bits())
        .collect();
    p.emit_weight_const("rev_g", &[1, g, 1, 1], rev_g_path);
    weights.add(rev_g_path, WeightBlob::from_fp16(&rev_g_bits));

    p.emit_raw(&format!(
        "        tensor<bool, [1, {g}, 1, {width}]> g_eq = equal(x=g_max,y=o_val)[name=string(\"g_eq\")];"
    ));
    p.emit_cast("g_mask", &[1, g, 1, width], "g_eq", "fp16");
    p.emit_mul("g_score", &[1, g, 1, width], "g_mask", "rev_g");
    p.emit_reduce(
        "reduce_max",
        "max_rev_g",
        &[1, 1, 1, width],
        "g_score",
        "ax1",
        "kd_true",
    );
    p.emit_scalar_const("g_f16", "fp16", &format!("{}", g as f32));
    p.emit_sub("o_g", &[1, 1, 1, width], "g_f16", "max_rev_g");

    // Isolate the winning group's row [1, 1, B, width] via its unique one-hot mask.
    p.emit_raw(&format!(
        "        tensor<bool, [1, {g}, 1, {width}]> win_g_eq = equal(x=g_score,y=max_rev_g)[name=string(\"win_g_eq\")];"
    ));
    p.emit_cast("win_g_mask", &[1, g, 1, width], "win_g_eq", "fp16");
    p.emit_mul("lg_masked", &[1, g, b, width], "win_g_mask", "lg");
    p.emit_reduce_sum(
        "win_g_row",
        &[1, 1, b, width],
        "lg_masked",
        "ax1",
        "kd_true",
    );

    // Tie-break column index inside the winning group toward the LOWEST index using rev_b = [B..1].
    let rev_b_path = "@model_path/weights/argmax_rev_b.bin";
    let rev_b_bits: Vec<u16> = (0..b)
        .map(|i| half::f16::from_f32((b - i) as f32).to_bits())
        .collect();
    p.emit_weight_const("rev_b", &[1, 1, b, 1], rev_b_path);
    weights.add(rev_b_path, WeightBlob::from_fp16(&rev_b_bits));

    p.emit_raw(&format!(
        "        tensor<bool, [1, 1, {b}, {width}]> b_eq = equal(x=win_g_row,y=o_val)[name=string(\"b_eq\")];"
    ));
    p.emit_cast("b_mask", &[1, 1, b, width], "b_eq", "fp16");
    p.emit_mul("b_score", &[1, 1, b, width], "b_mask", "rev_b");
    p.emit_reduce(
        "reduce_max",
        "max_rev_b",
        &[1, 1, 1, width],
        "b_score",
        "axes_b",
        "kd_true",
    );
    p.emit_scalar_const("b_f16", "fp16", &format!("{}", b as f32));
    p.emit_sub("o_b", &[1, 1, 1, width], "b_f16", "max_rev_b");
}

/// Generate a pure-FP16 MIL 1.3 program for one split LM-head chunk that runs:
/// `rmsnorm(x, final_norm, rms_norm_eps)` -> `conv(1x1)` -> factored `G × B`
/// argmax over `chunk_vocab` output channels for `width` token positions.
///
/// Outputs (in alphabetical order for ANE surface binding), each
/// `tensor<fp16, [1, 1, 1, width]>` (2 bytes/elem):
/// - `o_b`: winning column index `0..ARGMAX_BLOCK_SIZE`
/// - `o_g`: winning group index `0..ceil(chunk_vocab / ARGMAX_BLOCK_SIZE)`
/// - `o_val`: chunk maximum logit value
pub fn build_split_lm_head_argmax_mil(
    final_norm: &[f32],
    rms_norm_eps: f32,
    chunk_weights: &[f32],
    chunk_vocab: usize,
    dim: usize,
    width: usize,
    weight_format: WeightFormat,
) -> KernelOutput {
    assert_eq!(final_norm.len(), dim, "final_norm length must match dim");
    assert_eq!(chunk_weights.len(), chunk_vocab * dim);

    let mut p = MilProgram::new(dim, width);
    p.emit_conv_constants();
    p.emit_tensor_const("ax1", &[1], "int32", "[1]");
    p.emit_scalar_const("kd", "bool", "true");
    let mut weights = WeightDict::new();

    // Match `gen_lm_head` (`ane/extend.rs`): apply final RMSNorm before projection.
    let norm_path = "@model_path/weights/final_norm.bin";
    p.emit_weight_const("final_norm", &[1, dim, 1, 1], norm_path);
    weights.add(norm_path, WeightBlob::from_rms_weights(final_norm));
    emit_rmsnorm(
        &mut p,
        "x",
        "xn",
        &[1, dim, 1, width],
        1,
        rms_norm_eps,
        "final_norm",
    );

    match weight_format {
        WeightFormat::Fp16 => {
            let path = "@model_path/weights/lm_head.bin";
            p.emit_weight_const("w_lm", &[chunk_vocab, dim, 1, 1], path);
            weights.add(path, WeightBlob::from_f32(chunk_weights, chunk_vocab, dim));
        }
        WeightFormat::Int8 => {
            let data_path = "@model_path/weights/lm_head_q.bin";
            let scale_path = "@model_path/weights/lm_head_s.bin";
            p.emit_int8_weight_const("w_lm", &[chunk_vocab, dim, 1, 1], data_path, scale_path);
            let (q, s) = WeightBlob::int8_per_row(chunk_weights, chunk_vocab, dim);
            weights.add(data_path, q);
            weights.add(scale_path, s);
        }
        WeightFormat::Lut4 | WeightFormat::Lut6 => {
            let bits = match weight_format {
                WeightFormat::Lut4 => crate::ane::palettize::LutBits::Lut4,
                WeightFormat::Lut6 => crate::ane::palettize::LutBits::Lut6,
                _ => unreachable!(),
            };
            let idx_path = "@model_path/weights/lm_head_idx.bin";
            let lut_path = "@model_path/weights/lm_head_lut.bin";
            let pal = crate::ane::palettize::palettize_rows(
                chunk_weights,
                chunk_vocab,
                dim,
                bits,
                None,
                12,
            );
            p.emit_lut_weight_const(
                "w_lm",
                &[chunk_vocab, dim, 1, 1],
                bits.mil_index_dtype(),
                idx_path,
                &[chunk_vocab, 1, 1, 1, bits.entries(), 1],
                lut_path,
            );
            weights.add(idx_path, pal.indices_blob());
            weights.add(lut_path, pal.lut_blob());
        }
    }

    p.emit_conv("logits", &[1, chunk_vocab, 1, width], "w_lm", "xn");
    emit_factored_fp16_argmax(&mut p, &mut weights, "logits", chunk_vocab, width);

    let mil_text = p.finalize_multi(&["o_b", "o_g", "o_val"]);
    KernelOutput {
        mil_text,
        weights,
        input_bytes: dim * width * 2,
        // o_b (fp16) + o_g (fp16) + o_val (fp16) per position
        output_bytes: width * (2 + 2 + 2),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure CPU mirror of the pure-FP16 factored `G × B` argmax algorithm.
    fn cpu_factored_argmax(logits: &[f32]) -> (u32, u32, f32, u32) {
        let b = ARGMAX_BLOCK_SIZE;
        let g = logits.len().div_ceil(b);
        let mut padded = vec![FP16_NEG_MAX; g * b];
        for (dst, &src) in padded.iter_mut().zip(logits) {
            *dst = half::f16::from_f32(src).to_f32();
        }
        let mut g_max = vec![FP16_NEG_MAX; g];
        for gi in 0..g {
            let mut m = FP16_NEG_MAX;
            for bi in 0..b {
                m = m.max(padded[gi * b + bi]);
            }
            g_max[gi] = m;
        }
        let o_val = g_max.iter().copied().fold(FP16_NEG_MAX, f32::max);
        let max_rev_g = g_max
            .iter()
            .enumerate()
            .map(|(gi, &gm)| if gm == o_val { (g - gi) as f32 } else { 0.0 })
            .fold(0.0f32, f32::max);
        let o_g = (g as f32) - max_rev_g;
        let win_g = o_g as usize;
        let row = &padded[win_g * b..(win_g + 1) * b];
        let max_rev_b = row
            .iter()
            .enumerate()
            .map(|(bi, &v)| if v == o_val { (b - bi) as f32 } else { 0.0 })
            .fold(0.0f32, f32::max);
        let o_b = (b as f32) - max_rev_b;
        let local_idx = decode_factored_argmax(o_g, o_b);
        (o_g as u32, o_b as u32, o_val, local_idx)
    }

    fn cpu_rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let sum_sq: f32 = x.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / x.len() as f32 + eps).sqrt();
        x.iter()
            .zip(weight)
            .map(|(&xv, &wv)| xv * inv_rms * wv)
            .collect()
    }

    #[test]
    fn split_plan_covers_gemma_262k_vocab_in_16_balanced_chunks() {
        let plan = AneSplitLmHeadPlan::new(262_144, 2560, DEFAULT_MAX_LM_HEAD_CHUNK);
        assert_eq!(plan.num_chunks(), 16);
        assert_eq!(plan.chunks.first().unwrap(), &(0..16_384));
        assert_eq!(plan.chunks.last().unwrap(), &(245_760..262_144));
        assert_eq!(
            plan.chunks.iter().map(Range::len).sum::<usize>(),
            plan.vocab_size
        );
    }

    #[test]
    fn reduce_chunk_winners_matches_full_vocab_argmax_including_ties() {
        let plan = AneSplitLmHeadPlan::new(100, 16, 32);
        assert_eq!(plan.num_chunks(), 4);

        let mut full_logits = vec![-10.0f32; 100];
        full_logits[12] = 4.5;
        full_logits[77] = 4.5; // Tie with lower index 12 -> 12 must win.

        let winners: Vec<ChunkWinner> = plan
            .chunks
            .iter()
            .map(|r| {
                let (local, val) = full_logits[r.clone()].iter().enumerate().fold(
                    (0usize, f32::NEG_INFINITY),
                    |(bi, bv), (i, &v)| {
                        if v > bv { (i, v) } else { (bi, bv) }
                    },
                );
                ChunkWinner {
                    local_index: local as u32,
                    value: val,
                }
            })
            .collect();
        let (tok, val) = reduce_chunk_winners(&plan, &winners);
        assert_eq!(tok, 12);
        assert_eq!(val, 4.5);

        // Now raise token 77 strictly above 12.
        full_logits[77] = 5.25;
        let winners2: Vec<ChunkWinner> = plan
            .chunks
            .iter()
            .map(|r| {
                let (local, val) = full_logits[r.clone()].iter().enumerate().fold(
                    (0usize, f32::NEG_INFINITY),
                    |(bi, bv), (i, &v)| {
                        if v > bv { (i, v) } else { (bi, bv) }
                    },
                );
                ChunkWinner {
                    local_index: local as u32,
                    value: val,
                }
            })
            .collect();
        let (tok2, val2) = reduce_chunk_winners(&plan, &winners2);
        assert_eq!(tok2, 77);
        assert_eq!(val2, 5.25);
    }

    #[test]
    fn factored_fp16_argmax_matches_cpu_rmsnorm_matmul_and_tie_breaking() {
        let dim = 16;
        let vocab = 300; // non-multiple of B=128 -> exercises tail padding
        let final_norm: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32) * 0.1).collect();
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) - 7.5) * 0.25).collect();
        let xn = cpu_rmsnorm(&x, &final_norm, 1e-6);

        let mut weights = vec![0.0f32; vocab * dim];
        for r in 0..vocab {
            for c in 0..dim {
                weights[r * dim + c] = (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.05;
            }
        }
        // Force an exact cross-group AND intra-group tie on rows 17, 145, and 270.
        let target_row: Vec<f32> = xn.iter().map(|&v| v * 2.0).collect();
        for &tie_row in &[17usize, 145usize, 270usize] {
            weights[tie_row * dim..(tie_row + 1) * dim].copy_from_slice(&target_row);
        }

        let logits: Vec<f32> = (0..vocab)
            .map(|r| {
                weights[r * dim..(r + 1) * dim]
                    .iter()
                    .zip(&xn)
                    .map(|(&w, &xv)| w * xv)
                    .sum()
            })
            .collect();

        // Standard CPU argmax with lowest-index tie-breaking.
        let (expected_idx, expected_val) =
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    let vf = half::f16::from_f32(v).to_f32();
                    if vf > bv { (i, vf) } else { (bi, bv) }
                });
        assert_eq!(expected_idx, 17, "lowest tied row must win");

        let (og, ob, oval, got_idx) = cpu_factored_argmax(&logits);
        assert_eq!(got_idx as usize, expected_idx);
        assert_eq!((og, ob), (0, 17));
        assert_eq!(oval, expected_val);

        // All-negative logits must also pick the least negative (and lowest index on tie).
        let mut neg_logits = vec![-500.0f32; 257];
        neg_logits[130] = -12.5;
        neg_logits[256] = -12.5;
        let (og_n, ob_n, oval_n, got_n) = cpu_factored_argmax(&neg_logits);
        assert_eq!((og_n, ob_n, got_n), (1, 2, 130));
        assert_eq!(oval_n, -12.5);
    }

    #[test]
    fn split_lm_head_mil_emits_rmsnorm_and_pure_fp16_factored_argmax() {
        let final_norm = vec![1.0f32; 16];
        let weights = vec![0.1f32; 300 * 16];
        let out = build_split_lm_head_argmax_mil(
            &final_norm,
            1e-6,
            &weights,
            300,
            16,
            1,
            WeightFormat::Int8,
        );
        // Must emit final RMSNorm before conv projection, matching gen_lm_head.
        assert!(out.mil_text.contains("final_norm"));
        assert!(out.mil_text.contains("conv("));
        let norm_pos = out.mil_text.find("xn_").unwrap();
        let conv_pos = out.mil_text.find("= conv(").unwrap();
        assert!(norm_pos < conv_pos, "final RMSNorm must precede conv");

        // Must emit pure-FP16 factored G x B argmax with tail padding and rev_g/rev_b tie-breaking.
        assert!(out.mil_text.contains("constexpr_blockwise_shift_scale"));
        assert!(out.mil_text.contains("argmax_pad"));
        assert!(out.mil_text.contains("rev_g"));
        assert!(out.mil_text.contains("rev_b"));
        assert!(out.mil_text.contains("-> (o_b, o_g, o_val);"));
        assert!(!out.mil_text.contains("tensor<int32, [1, 1, 1, 1]> o_idx"));
        assert_eq!(out.output_bytes, 6);

        // Exact multiple of 128 skips tail padding blob.
        let weights_exact = vec![0.1f32; 256 * 16];
        let exact = build_split_lm_head_argmax_mil(
            &final_norm,
            1e-6,
            &weights_exact,
            256,
            16,
            1,
            WeightFormat::Fp16,
        );
        assert!(!exact.mil_text.contains("argmax_pad"));
        assert!(exact.mil_text.contains("-> (o_b, o_g, o_val);"));

        // LUT4/LUT6 emit 6D `[rows, 1, 1, 1, entries, 1]` LUT tensor rank and
        // CoreML MILBlob::BlobDataType codes (UInt4 = 11, UInt6 = 15, NOT
        // BFloat16 = 5 / Int16 = 6).
        let lut4 = build_split_lm_head_argmax_mil(
            &final_norm,
            1e-6,
            &weights_exact,
            256,
            16,
            1,
            WeightFormat::Lut4,
        );
        assert!(lut4.mil_text.contains("[256, 1, 1, 1, 16, 1]"));
        let idx4 = lut4
            .weights
            .entries
            .iter()
            .find(|(k, _)| k.contains("_idx"))
            .unwrap();
        assert_eq!(idx4.1[68], crate::ane::kernel::BLOB_UINT4);
        assert_ne!(idx4.1[68], 5);

        let lut6 = build_split_lm_head_argmax_mil(
            &final_norm,
            1e-6,
            &weights_exact,
            256,
            16,
            1,
            WeightFormat::Lut6,
        );
        assert!(lut6.mil_text.contains("[256, 1, 1, 1, 64, 1]"));
        let idx6 = lut6
            .weights
            .entries
            .iter()
            .find(|(k, _)| k.contains("_idx"))
            .unwrap();
        assert_eq!(idx6.1[68], crate::ane::kernel::BLOB_UINT6);
        assert_ne!(idx6.1[68], 6);
    }
}
