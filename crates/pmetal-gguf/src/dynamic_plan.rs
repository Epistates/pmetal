//! Pure-`std` planning math behind dynamic quantization scheduling.
//!
//! Everything here works on plain slices, strings and numbers so it can be
//! compiled and checked on its own (the `gguf-dynamic-budget` challenge mounts
//! this file directly): logit-space KL divergence and top-1 flips, the
//! importance-weighted reconstruction loss used for KL calibration, importance
//! ranking and percentile thresholds, tensor-name classification, and the
//! bits-per-weight budget that steps tensors down to cheaper types. The
//! `dynamic` module maps its public types onto these at the boundary.

use std::cmp::Ordering;

/// Logit-space KL divergence and top-1 flip rate over a batch of positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitKld {
    /// Mean `D_KL(P_ref || P_quant)` in nats across positions.
    pub mean_kl: f64,
    /// Worst per-position `D_KL(P_ref || P_quant)`.
    pub max_kl: f64,
    /// Fraction of positions whose top-1 argmax changed (`0.0..=1.0`).
    pub top1_flip_rate: f64,
    /// Number of positions evaluated.
    pub num_positions: usize,
}

/// Numerically stable `D_KL(P_ref || P_quant)` and top-1 argmax flip rate from
/// flattened `[num_positions * vocab_size]` logits.
///
/// The argmax is the first index holding the maximum. A position whose
/// logits are all `-inf` (or NaN) is an error.
pub fn logit_kld(
    ref_logits: &[f32],
    quant_logits: &[f32],
    vocab_size: usize,
) -> Result<LogitKld, String> {
    if vocab_size == 0 {
        return Err("vocab_size must be positive".to_string());
    }
    if ref_logits.len() != quant_logits.len() {
        return Err(fmt_len_mismatch(ref_logits.len(), quant_logits.len()));
    }
    if ref_logits.is_empty() || !ref_logits.len().is_multiple_of(vocab_size) {
        return Err(fmt_not_multiple(ref_logits.len(), vocab_size));
    }

    let num_positions = ref_logits.len() / vocab_size;
    let mut sum_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut flips = 0usize;

    for pos in 0..num_positions {
        let start = pos * vocab_size;
        let r_slice = &ref_logits[start..start + vocab_size];
        let q_slice = &quant_logits[start..start + vocab_size];

        let mut r_max = f64::NEG_INFINITY;
        let mut q_max = f64::NEG_INFINITY;
        let mut r_argmax = 0usize;
        let mut q_argmax = 0usize;
        for (idx, (&r_raw, &q_raw)) in r_slice.iter().zip(q_slice.iter()).enumerate() {
            let r = f64::from(r_raw);
            let q = f64::from(q_raw);
            if r > r_max {
                r_max = r;
                r_argmax = idx;
            }
            if q > q_max {
                q_max = q;
                q_argmax = idx;
            }
        }
        if !r_max.is_finite() || !q_max.is_finite() {
            return Err(fmt_non_finite(pos));
        }
        if r_argmax != q_argmax {
            flips += 1;
        }

        let r_sum_exp: f64 = r_slice.iter().map(|&v| (f64::from(v) - r_max).exp()).sum();
        let q_sum_exp: f64 = q_slice.iter().map(|&v| (f64::from(v) - q_max).exp()).sum();
        let r_lse = r_max + r_sum_exp.ln();
        let q_lse = q_max + q_sum_exp.ln();

        let mut kl = 0.0_f64;
        for (&r_raw, &q_raw) in r_slice.iter().zip(q_slice.iter()) {
            let log_p = f64::from(r_raw) - r_lse;
            let log_q = f64::from(q_raw) - q_lse;
            let p = log_p.exp();
            if p > 0.0 {
                kl += p * (log_p - log_q);
            }
        }
        let kl = kl.max(0.0);
        sum_kl += kl;
        if kl > max_kl {
            max_kl = kl;
        }
    }

    Ok(LogitKld {
        mean_kl: sum_kl / (num_positions as f64),
        max_kl,
        top1_flip_rate: (flips as f64) / (num_positions as f64),
        num_positions,
    })
}

fn decimal_buf(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    std::str::from_utf8(&buf[i..]).expect("ASCII digits are valid UTF-8")
}

fn fmt_len_mismatch(a: usize, b: usize) -> String {
    const P1: &str = "logit length mismatch: ref=";
    const P2: &str = " vs quant=";
    let (mut ba, mut bb) = ([0u8; 20], [0u8; 20]);
    let (sa, sb) = (decimal_buf(a, &mut ba), decimal_buf(b, &mut bb));
    let mut out = String::with_capacity(P1.len() + sa.len() + P2.len() + sb.len());
    out.push_str(P1);
    out.push_str(sa);
    out.push_str(P2);
    out.push_str(sb);
    out
}

fn fmt_not_multiple(len: usize, vocab: usize) -> String {
    const P1: &str = "logit buffer length ";
    const P2: &str = " must be a positive multiple of vocab_size ";
    let (mut ba, mut bb) = ([0u8; 20], [0u8; 20]);
    let (sa, sb) = (decimal_buf(len, &mut ba), decimal_buf(vocab, &mut bb));
    let mut out = String::with_capacity(P1.len() + sa.len() + P2.len() + sb.len());
    out.push_str(P1);
    out.push_str(sa);
    out.push_str(P2);
    out.push_str(sb);
    out
}

fn fmt_non_finite(pos: usize) -> String {
    const P1: &str = "non-finite logits at position ";
    let mut ba = [0u8; 20];
    let sa = decimal_buf(pos, &mut ba);
    let mut out = String::with_capacity(P1.len() + sa.len());
    out.push_str(P1);
    out.push_str(sa);
    out
}

/// Per-input-channel importance laid over a tensor of rows of `n_per_row`
/// values: consecutive groups of `rows_per_slice` rows each use their own
/// `n_per_row` weights (the experts of a stacked MoE tensor).
#[derive(Debug, Clone, Copy)]
pub struct Importance<'a> {
    /// `slices * n_per_row` channel weights.
    pub weights: &'a [f32],
    /// Elements per row (the innermost dimension).
    pub n_per_row: usize,
    /// Rows sharing one run of `n_per_row` weights.
    pub rows_per_slice: usize,
}

impl Importance<'_> {
    /// The weight of flattened element `i`.
    #[inline]
    pub fn at(&self, i: usize) -> f32 {
        let slice = i / self.n_per_row / self.rows_per_slice;
        self.weights[slice * self.n_per_row + i % self.n_per_row]
    }
}

/// Quality loss between original and dequantized weights: normalised RMSE
/// plus cosine distance, both optionally weighted per element by
/// `importance`. `0.0` means perfect reconstruction; an all-zero original
/// scores `0.0` for the RMSE term and `1.0` cosine similarity.
pub fn reconstruction_loss(
    original: &[f32],
    dequantized: &[f32],
    importance: Option<&Importance<'_>>,
) -> f64 {
    debug_assert_eq!(original.len(), dequantized.len());
    let n = original.len();
    if n == 0 {
        return 0.0;
    }

    let (mut sq_err, mut sq_orig, mut dot, mut norm_b) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let w = importance.map_or(1.0, |imp| f64::from(imp.at(i)));
        let (a, b) = (f64::from(original[i]), f64::from(dequantized[i]));
        sq_err += w * (a - b) * (a - b);
        sq_orig += w * a * a;
        dot += w * a * b;
        norm_b += w * b * b;
    }

    // 1. Normalised RMSE
    let nrmse = if sq_orig > 0.0 {
        (sq_err / sq_orig).sqrt()
    } else {
        0.0
    };
    // 2. Cosine distance (1 - cosine_similarity)
    let cos_sim = if sq_orig > 0.0 && norm_b > 0.0 {
        dot / (sq_orig.sqrt() * norm_b.sqrt())
    } else {
        1.0
    };
    nrmse + (1.0 - cos_sim)
}

/// Total importance of one tensor: the sequential `f32` sum of its imatrix
/// values (an empty tensor sums to `-0.0`, as `Iterator::sum` does).
pub fn tensor_importance(values: &[f32]) -> f32 {
    values.iter().sum()
}

/// Stable sort by importance, highest first. Incomparable scores (NaN)
/// compare equal.
pub fn sort_by_importance_desc<K>(ranked: &mut [(K, f32)]) {
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
}

/// The high-precision threshold for a ranking sorted by
/// [`sort_by_importance_desc`]:
/// - an empty ranking, a non-finite `percentile` or `percentile <= 0.0`
///   promotes nothing (`f32::INFINITY`);
/// - `percentile >= 1.0` promotes everything (the lowest score);
/// - otherwise the score of the `ceil(n * percentile)`-th tensor (computed in
///   `f32`, at least the first), so the top `ceil(n * percentile)` qualify.
pub fn importance_threshold<K>(ranked_desc: &[(K, f32)], percentile: f32) -> f32 {
    let p = percentile;
    if ranked_desc.is_empty() || !p.is_finite() || p <= 0.0 {
        f32::INFINITY
    } else if p >= 1.0 {
        ranked_desc.last().map(|(_, s)| *s).unwrap_or(0.0)
    } else {
        let cutoff_idx = ((ranked_desc.len() as f32) * p).ceil() as usize;
        let idx = cutoff_idx.clamp(1, ranked_desc.len()) - 1;
        ranked_desc[idx].1
    }
}

/// Whether a tensor must always keep the highest precision: the output head
/// (`output.weight` in GGUF, `lm_head` in Hugging Face; not
/// `blk.N.attn_output.weight`), token embeddings, and the final norm.
pub fn is_critical_layer(name: &str) -> bool {
    // Output head
    if name.contains("lm_head") || name == "output.weight" || name.ends_with(".output.weight") {
        return true;
    }
    // Token embeddings
    if name.contains("token_embd") || name.contains("embed_tokens") || name.contains("wte") {
        return true;
    }
    // Final layer norm
    if name.contains("final_norm")
        || name.contains("ln_f")
        || name == "output_norm.weight"
        || name.ends_with(".output_norm.weight")
    {
        return true;
    }
    false
}

/// Whether a tensor name is an attention projection (norms excluded for the
/// GGUF `attn_` family).
pub fn is_attention_layer(name: &str) -> bool {
    name.contains("q_proj")
        || name.contains("k_proj")
        || name.contains("v_proj")
        || name.contains("o_proj")
        || name.contains("self_attn")
        || name.contains("attention")
        || (name.contains("attn_") && !name.contains("norm"))
}

/// Layer index from a tensor name (`model.layers.5.mlp` -> `Some(5)`,
/// `blk.7.attn_q.weight` -> `Some(7)`). Patterns are tried in the order
/// `layers.`, `layer.`, `blk.`, `h.`, `blocks.`; for each only the first
/// occurrence is considered, and the text up to the next `.` must parse as a
/// `usize`.
pub fn extract_layer_index(name: &str) -> Option<usize> {
    let patterns = ["layers.", "layer.", "blk.", "h.", "blocks."];
    for pattern in patterns {
        if let Some(idx) = name.find(pattern) {
            let rest = &name[idx + pattern.len()..];
            if let Some(end) = rest.find('.') {
                if let Ok(n) = rest[..end].parse::<usize>() {
                    return Some(n);
                }
            }
        }
    }
    None
}

/// Bits stored per element by a block format, block overhead included:
/// `8 * bytes per block / elements per block`.
pub fn bits_per_element(type_size: usize, block_size: usize) -> f64 {
    8.0 * type_size as f64 / block_size as f64
}

/// One tensor's state in a bits-per-weight budget.
#[derive(Debug, Clone)]
pub struct BudgetSlot<'a, T> {
    /// Tensor name (unique); orders ties and identifies critical tensors.
    pub name: &'a str,
    /// Element count, or `None` when the tensor's size is unknown: it then
    /// costs nothing against the budget and is never stepped down.
    pub elements: Option<u64>,
    /// Currently selected type.
    pub choice: T,
    /// Quality-loss score of `choice`.
    pub score: f64,
    /// Every scored `(type, score)` the tensor may move to.
    pub candidates: &'a [(T, f64)],
}

/// Where a budget pass ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetOutcome {
    /// Bits used by the final selection.
    pub total_bits: f64,
    /// `target_bpw * total_elements`; the budget was met iff
    /// `total_bits <= target_bits`.
    pub target_bits: f64,
}

/// Enforce a bits-per-weight budget by repeatedly taking the cheapest
/// downgrade: among every non-critical sized tensor and every candidate
/// cheaper than its current type, the move adding the least quality loss per
/// bit saved (`max(0, score increase) / (elements * bits freed)`). Ties go to
/// the tensor first in name order, then the candidate first in its list. A
/// tensor can step down repeatedly; stops once the budget is met or nothing
/// cheaper remains.
///
/// `slots` (in caller order) are updated in place; `total_elements` is the
/// budget's denominator. Returns `None`, touching nothing, when
/// `total_elements == 0`.
pub fn enforce_bpw_budget<T: Copy>(
    slots: &mut [BudgetSlot<'_, T>],
    total_elements: u64,
    target_bpw: f32,
    bits_of: impl Fn(T) -> f64,
) -> Option<BudgetOutcome> {
    if total_elements == 0 {
        return None;
    }
    let target_bits = f64::from(target_bpw) * total_elements as f64;
    let mut total_bits: f64 = slots
        .iter()
        .map(|slot| slot.elements.unwrap_or(0) as f64 * bits_of(slot.choice))
        .sum();

    while total_bits > target_bits {
        // (loss increase per bit saved, name, slot, new type, new score, bits saved)
        let mut best: Option<(f64, &str, usize, T, f64, f64)> = None;
        for (i, slot) in slots.iter().enumerate() {
            let Some(elements) = slot.elements else {
                continue;
            };
            if is_critical_layer(slot.name) {
                continue;
            }
            let n = elements as f64;
            let current = bits_of(slot.choice);
            for &(candidate, score) in slot.candidates {
                let saved = n * (current - bits_of(candidate));
                if saved <= 0.0 {
                    continue;
                }
                let ratio = (score - slot.score).max(0.0) / saved;
                let better = match best {
                    None => true,
                    Some((r, best_name, ..)) => ratio < r || (ratio == r && slot.name < best_name),
                };
                if better {
                    best = Some((ratio, slot.name, i, candidate, score, saved));
                }
            }
        }
        let Some((_, _, i, candidate, score, saved)) = best else {
            break;
        };
        slots[i].choice = candidate;
        slots[i].score = score;
        total_bits -= saved;
    }

    Some(BudgetOutcome {
        total_bits,
        target_bits,
    })
}
