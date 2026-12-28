//! Chunked split LM head with in-graph ANE ArgMax.
//!
//! Modern LLMs ship 128K–262K token vocabularies (Llama 3: 128K, Qwen 3: 152K,
//! Gemma 3/4: 262K). Projecting the final hidden state and transferring 262K
//! FP16 logits (~524 KB/token) across IOSurface every decode step wastes ANE
//! bandwidth and can hit per-op channel limits on the ANE compiler.
//!
//! [`AneSplitLmHeadPlan`] automatically partitions any vocabulary into balanced
//! chunks (`<= max_chunk_vocab` channels, e.g. 16,384–32,768), and
//! [`build_split_lm_head_argmax_mil`] generates a MIL 1.3 program that executes
//! `conv(1x1)` + `reduce_argmax(axis=1)` + `reduce_max(axis=1)` **inside ANE**,
//! returning only one `(local_index, max_logit)` pair per chunk (>1,000× less
//! ANE→host transfer for greedy decode). [`reduce_chunk_winners`] merges the
//! chunk winners into the exact global token id.

use std::ops::Range;

use crate::ane::extend::WeightFormat;
use crate::ane::kernel::{KernelOutput, WeightBlob};
use crate::ane::mil::MilProgram;
use crate::ane::runtime::WeightDict;

/// Default maximum output channels per LM-head conv chunk on ANE (safe across
/// M1–M5 and matches 16-way split on 262K Gemma vocabularies).
pub const DEFAULT_MAX_LM_HEAD_CHUNK: usize = 16_384;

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

/// Generate a MIL 1.3 program for one split LM-head chunk that computes
/// in-graph `reduce_argmax` and `reduce_max` over `chunk_vocab` output channels
/// for `width` token positions.
///
/// Outputs (in alphabetical order for ANE surface binding):
/// - `o_idx`: `tensor<fp16, [1, 1, 1, width]>` — chunk-local argmax indices
///   cast to fp16 (exact for `chunk_vocab <= 2048`) or `int32` via `o_idx_i32`
/// - `o_val`: `tensor<fp16, [1, 1, 1, width]>` — chunk maximum logit value
pub fn build_split_lm_head_argmax_mil(
    chunk_weights: &[f32],
    chunk_vocab: usize,
    dim: usize,
    width: usize,
    weight_format: WeightFormat,
) -> KernelOutput {
    assert_eq!(chunk_weights.len(), chunk_vocab * dim);

    let mut p = MilProgram::new(dim, width);
    p.emit_conv_constants();
    let mut weights = WeightDict::new();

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

    p.emit_conv("logits", &[1, chunk_vocab, 1, width], "w_lm", "x");
    p.emit_int32_scalar("ax_ch", 1);
    p.emit_bool_scalar("kd_true", true);
    p.emit_int32_1d("axes_ch", &[1]);
    p.emit_reduce_argmax_i32("o_idx", &[1, 1, 1, width], "logits", "ax_ch", "kd_true");
    p.emit_reduce(
        "reduce_max",
        "o_val",
        &[1, 1, 1, width],
        "logits",
        "axes_ch",
        "kd_true",
    );

    let mil_text = p.finalize_multi(&["o_idx", "o_val"]);
    KernelOutput {
        mil_text,
        weights,
        input_bytes: dim * width * 2,
        // o_idx (int32) + o_val (fp16) per position
        output_bytes: width * (4 + 2),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn split_lm_head_mil_emits_in_graph_argmax_and_max() {
        let weights = vec![0.1f32; 64 * 16];
        let out = build_split_lm_head_argmax_mil(&weights, 64, 16, 1, WeightFormat::Int8);
        assert!(out.mil_text.contains("constexpr_blockwise_shift_scale"));
        assert!(out.mil_text.contains("reduce_argmax("));
        assert!(out.mil_text.contains("reduce_max("));
        assert!(out.mil_text.contains("-> (o_idx, o_val);"));
        assert_eq!(out.output_bytes, 6);

        // LUT4/LUT6 emit 6D `[rows, 1, 1, 1, entries, 1]` LUT tensor rank and
        // CoreML MILBlob::BlobDataType codes (UInt4 = 11, UInt6 = 15, NOT
        // BFloat16 = 5 / Int16 = 6).
        let lut4 = build_split_lm_head_argmax_mil(&weights, 64, 16, 1, WeightFormat::Lut4);
        assert!(lut4.mil_text.contains("[64, 1, 1, 1, 16, 1]"));
        let idx4 = lut4
            .weights
            .entries
            .iter()
            .find(|(k, _)| k.contains("_idx"))
            .unwrap();
        assert_eq!(idx4.1[68], crate::ane::kernel::BLOB_UINT4);
        assert_ne!(idx4.1[68], 5);

        let lut6 = build_split_lm_head_argmax_mil(&weights, 64, 16, 1, WeightFormat::Lut6);
        assert!(lut6.mil_text.contains("[64, 1, 1, 1, 64, 1]"));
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
