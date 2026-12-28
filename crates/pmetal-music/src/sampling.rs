//! Stage-aware sampling, windowed repetition penalty, exact top-k/top-p truncation,
//! and sampled speculative rejection sampling for ACE-Music.

use pmetal_runtime::compat::{Array, Dtype, Exception, nn, ops};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::config::StageSampling;

/// Apply windowed repetition penalty in-place on `logits` (`[rows, vocab]`).
///
/// Row `i` sees `history` (last committed token indices in the stage vocabulary)
/// followed by the first `first + i` indices of `draft` (for multi-position draft
/// or verify passes). Matches `sampled_round.py::penalize_rows`.
pub fn penalize_rows(
    logits: &Array,
    history: &[i32],
    draft: Option<&[i32]>,
    penalty: f32,
    window: usize,
    first: usize,
) -> Result<Array, Exception> {
    if window == 0 || (penalty - 1.0).abs() < 1e-7 {
        return Ok(logits.clone());
    }
    let rows = logits.dim(0) as usize;
    let vocab = logits.dim(1);
    let mut seq: Vec<i32> = if history.len() > window {
        history[history.len() - window..].to_vec()
    } else {
        history.to_vec()
    };
    let max_draft = first + rows.saturating_sub(1);
    if let Some(d) = draft {
        let take = max_draft.min(d.len());
        seq.extend_from_slice(&d[..take]);
    }
    if seq.is_empty() {
        return Ok(logits.clone());
    }

    let mut out = logits.as_dtype(Dtype::Float32.as_i32());
    let base_len = history.len().min(window);

    // Build per-row multipliers over the small set of tokens in the window.
    // `rows <= 8` and `window <= 100`, so collecting only unique token counts per row
    // is exact and avoids O(V) work when most rows share the same window.
    let mut row_slices = Vec::with_capacity(rows);
    for r in 0..rows {
        let end = base_len + first + r;
        let start = end.saturating_sub(window);
        let slice_tokens = &seq[start..end.min(seq.len())];
        let mut counts: std::collections::HashMap<i32, u32> = std::collections::HashMap::new();
        for &tok in slice_tokens {
            if tok >= 0 && tok < vocab {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }
        let row_logits = out
            .slice(&[r as i32, 0], &[r as i32 + 1, vocab])
            .reshape(&[1, vocab]);
        if counts.is_empty() {
            row_slices.push(row_logits);
            continue;
        }
        let idxs: Vec<i32> = counts.keys().copied().collect();
        let mults: Vec<f32> = counts.values().map(|&c| penalty.powi(c as i32)).collect();
        let n = idxs.len() as i32;
        let idx_arr = Array::from_i32_slice_shaped(&idxs, &[1, n]);
        let mult_arr = Array::from_f32_slice(&mults, &[1, n]);
        let vals = ops::take_along_axis(&row_logits, &idx_arr, -1);
        let zero = Array::from_f32(0.0);
        let scaled = ops::r#where(
            &vals.less(&zero),
            &vals.multiply(&mult_arr),
            &vals.divide(&mult_arr),
        );
        let updated = ops::put_along_axis(&row_logits, &idx_arr, &scaled, -1);
        row_slices.push(updated);
    }

    if row_slices.len() == 1 {
        Ok(row_slices.into_iter().next().expect("single row"))
    } else {
        let refs: Vec<&Array> = row_slices.iter().collect();
        out = ops::concatenate_axis(&refs, 0);
        Ok(out)
    }
}

/// Exact top-k, renormalize, then top-p truncation over the last axis of `probs` (`[rows, V]`).
///
/// Matches `sampled_round.py::truncate` (ties broken by lowest token index).
pub fn truncate_probs(probs: &Array, top_p: f32, top_k: usize) -> Array {
    let vocab = probs.dim(-1);
    let limited = top_k > 0 && (top_k as i32) < vocab;
    if top_p >= 1.0 && !limited {
        return probs.clone();
    }

    let probs = probs.as_dtype(Dtype::Float32.as_i32());
    let top = if limited {
        probs.topk(top_k as i32, -1)
    } else {
        probs.clone()
    };
    let order = ops::argsort_axis(&ops::negative(&top), -1);
    let ordered = ops::take_along_axis(&top, &order, -1);

    let inside = if top_p < 1.0 {
        let cum = ops::cumsum(&ordered, -1);
        let before = cum.subtract(&ordered);
        let total = ordered.sum_axis(-1, true);
        before.less(&total.multiply(&Array::from_f32(top_p)))
    } else {
        ops::ones(ordered.shape(), Dtype::Bool)
    };

    let f32_id = Dtype::Float32.as_i32();
    let zero = Array::from_f32(0.0);
    let inf = Array::from_f32(f32::INFINITY);
    let taken = inside.as_dtype(f32_id).sum_axis(-1, true);
    let masked_ordered = ops::r#where(&inside, &ordered, &inf);
    let cutoff = masked_ordered.min_axis(-1, true);
    let above_count = ordered.greater(&cutoff).as_dtype(f32_id).sum_axis(-1, true);
    let budget = taken.subtract(&above_count);
    let mass = ops::r#where(&inside, &ordered, &zero)
        .sum_axis(-1, true)
        .maximum(&Array::from_f32(1e-12));

    let tied = probs.equal(&cutoff);
    let rank = ops::cumsum(&tied.as_dtype(f32_id), -1);
    let keep = ops::logical_or(
        &probs.greater(&cutoff),
        &ops::logical_and(&tied, &rank.less_equal(&budget)),
    );
    ops::r#where(&keep, &probs, &zero).divide(&mass)
}

/// Compute truncated probability distributions `[rows, V]` from logits `[rows, V]`.
pub fn logits_to_probs(
    logits: &Array,
    history: &[i32],
    draft: Option<&[i32]>,
    sampling: &StageSampling,
    first: usize,
) -> Result<Array, Exception> {
    let penalized = penalize_rows(
        logits,
        history,
        draft,
        sampling.penalty,
        sampling.window,
        first,
    )?;
    let scaled = penalized
        .as_dtype(Dtype::Float32.as_i32())
        .divide(&Array::from_f32(sampling.temperature.max(1e-6)));
    let probs = nn::softmax(&scaled, -1);
    Ok(truncate_probs(&probs, sampling.top_p, sampling.top_k))
}

/// Seeded categorical sampler matching `qwen.py` / `sampled_round.py` inverse-CDF draw.
pub struct MusicRng {
    rng: StdRng,
}

impl MusicRng {
    /// Create a seeded sampler RNG.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Draw a uniform `[0, 1)` scalar.
    pub fn next_f32(&mut self) -> f32 {
        self.rng.random::<f32>()
    }

    /// Sample one index from a normalized 1-D probability distribution `[V]`,
    /// returning a GPU-resident `[1]` `Int32` array without synchronizing.
    pub fn sample_1d_async(&mut self, probs: &Array) -> Array {
        let u = self.next_f32();
        let max_idx = (probs.dim(-1) - 1).max(0);
        let cdf = ops::cumsum(&probs.as_dtype(Dtype::Float32.as_i32()), -1);
        let idx = cdf
            .less(&Array::from_f32(u))
            .as_dtype(Dtype::Int32.as_i32())
            .sum_axis(-1, false)
            .reshape(&[1]);
        ops::clip(
            &idx,
            Some(&Array::from_i32(0)),
            Some(&Array::from_i32(max_idx)),
        )
    }

    /// Sample one index from a normalized 1-D probability distribution `[V]`.
    pub fn sample_1d(&mut self, probs: &Array) -> Result<i32, Exception> {
        let idx = self.sample_1d_async(probs);
        idx.eval();
        let val = idx.item::<i32>();
        let max_idx = (probs.dim(-1) - 1).max(0);
        Ok(val.clamp(0, max_idx))
    }

    /// Run sampled speculative rejection testing over `k` drafted positions.
    ///
    /// - `p_probs`: target truncated distributions `[k + 1, V]`
    /// - `q_probs`: draft truncated distributions `[k, V]`
    /// - `draft_indices`: drafted indices `[k]` in `0..V`
    ///
    /// Returns `(accepted_count, replacement_or_bonus_index)`.
    pub fn accept_speculative(
        &mut self,
        p_probs: &Array,
        q_probs: &Array,
        draft_indices: &[i32],
    ) -> Result<(usize, i32), Exception> {
        let k = draft_indices.len();
        if k == 0 {
            let p0 = p_probs
                .slice(&[0, 0], &[1, p_probs.dim(1)])
                .reshape(&[p_probs.dim(1)]);
            return Ok((0, self.sample_1d(&p0)?));
        }
        let vocab = p_probs.dim(1);
        let idx_arr = Array::from_i32_slice_shaped(draft_indices, &[k as i32, 1]);
        let p_head = p_probs.slice(&[0, 0], &[k as i32, vocab]);
        let mut p_sel = ops::take_along_axis(&p_head, &idx_arr, -1).reshape(&[k as i32]);
        let mut q_sel = ops::take_along_axis(q_probs, &idx_arr, -1).reshape(&[k as i32]);
        p_sel.eval();
        q_sel.eval();
        let p_vals = p_sel
            .to_f32_vec(k)
            .ok_or_else(|| Exception::custom("failed to read target speculative probabilities"))?;
        let q_vals = q_sel
            .to_f32_vec(k)
            .ok_or_else(|| Exception::custom("failed to read draft speculative probabilities"))?;

        let mut accepted = 0usize;
        for i in 0..k {
            let ratio = (p_vals[i] / q_vals[i].max(1e-9)).min(1.0);
            if self.next_f32() < ratio {
                accepted += 1;
            } else {
                break;
            }
        }

        let p_next = p_probs
            .slice(&[accepted as i32, 0], &[accepted as i32 + 1, vocab])
            .reshape(&[vocab]);
        let next_idx = if accepted < k {
            let q_next = q_probs
                .slice(&[accepted as i32, 0], &[accepted as i32 + 1, vocab])
                .reshape(&[vocab]);
            let residual = p_next.subtract(&q_next).maximum(&Array::from_f32(0.0));
            let sum = residual.sum_axis(-1, true).maximum(&Array::from_f32(1e-9));
            let norm = residual.divide(&sum);
            self.sample_1d(&norm)?
        } else {
            self.sample_1d(&p_next)?
        };
        Ok((accepted, next_idx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_keeps_exact_k_and_renormalizes() {
        // 5 items with a tie at 0.2; top_k=3 must keep indices 0, 1, 2 (lowest tie wins).
        let probs = Array::from_f32_slice(&[0.4, 0.2, 0.2, 0.15, 0.05], &[1, 5]);
        let mut out = truncate_probs(&probs, 1.0, 3);
        out.eval();
        let v = out.to_f32_vec(5).unwrap();
        assert!((v[0] - 0.5).abs() < 1e-5, "{v:?}");
        assert!((v[1] - 0.25).abs() < 1e-5, "{v:?}");
        assert!((v[2] - 0.25).abs() < 1e-5, "{v:?}");
        assert_eq!(v[3], 0.0);
        assert_eq!(v[4], 0.0);
    }

    #[test]
    fn windowed_penalty_scales_positive_and_negative_logits() {
        let logits = Array::from_f32_slice(&[4.0, -2.0, 1.0], &[1, 3]);
        // Token 0 appeared twice, token 1 appeared once, token 2 not in window.
        let mut out = penalize_rows(&logits, &[0, 1, 0], None, 2.0, 3, 0).unwrap();
        out.eval();
        let v = out.to_f32_vec(3).unwrap();
        assert!((v[0] - 1.0).abs() < 1e-5, "{v:?}"); // 4 / 2^2 = 1
        assert!((v[1] - -4.0).abs() < 1e-5, "{v:?}"); // -2 * 2^1 = -4
        assert!((v[2] - 1.0).abs() < 1e-5, "{v:?}");
    }
}
