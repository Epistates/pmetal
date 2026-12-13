//! KL Divergence loss for knowledge distillation.
//!
//! KL(P || Q) = sum(P * log(P / Q))
//!
//! In distillation:
//! - Forward KL: KL(teacher || student) - mode-covering (Hinton et al., 2015)
//! - Reverse KL: KL(student || teacher) - mode-seeking (Gu et al., 2023)
//!
//! Both are taken between the temperature-softened distributions
//! `softmax(logits / T)`, computed in log space. The `T²` factor of Hinton et
//! al. §2 is applied once, by [`Distiller::compute_loss`](crate::Distiller::compute_loss),
//! not here, so the value is the divergence itself.

use super::{
    DistillLoss, SPARSE_TOPK_DEFAULT, aligned_log_probs, kl_from_log_probs, reduce_per_token,
};
use crate::Result;
use pmetal_runtime::compat::{Array, ops};

/// Default token chunk size for memory-bounded KL computation when the
/// flattened logit tensor (`N * vocab`) exceeds [`CHUNK_ELEMENT_THRESHOLD`].
const DEFAULT_CHUNK_TOKENS: i32 = 256;

/// Element count (`N * vocab`) above which KL chunks along the token axis to
/// avoid materialising multi-gigabyte `[B, S, V]` f32 softmax tensors.
const CHUNK_ELEMENT_THRESHOLD: usize = 8 * 1024 * 1024;

/// KL Divergence loss for knowledge distillation.
///
/// Computes either forward KL (teacher || student) or reverse KL (student || teacher).
/// Forward KL encourages the student to cover all modes of the teacher distribution.
/// Reverse KL encourages the student to match the dominant modes.
///
/// For large vocabulary × sequence tensors (`N * V > 8M` elements), automatically
/// chunks along the flattened token axis so peak f32 `log_softmax` memory stays
/// bounded instead of allocating tens of gigabytes.
pub struct KlDivergenceLoss {
    /// Whether to use reverse KL (student || teacher).
    reverse: bool,

    /// Number of top-k teacher tokens to retain when vocab sizes differ.
    ///
    /// Only used when teacher and student have different vocabulary sizes
    /// (cross-architecture distillation).  Defaults to [`SPARSE_TOPK_DEFAULT`].
    sparse_top_k: i32,

    /// Optional explicit token chunk size. When `None`, uses
    /// [`DEFAULT_CHUNK_TOKENS`] whenever `N * V > CHUNK_ELEMENT_THRESHOLD`.
    chunk_tokens: Option<i32>,
}

impl KlDivergenceLoss {
    /// Create a new KL divergence loss (forward by default).
    pub fn new() -> Self {
        Self {
            reverse: false,
            sparse_top_k: SPARSE_TOPK_DEFAULT,
            chunk_tokens: None,
        }
    }

    /// Create a reverse KL divergence loss.
    pub fn reverse() -> Self {
        Self {
            reverse: true,
            sparse_top_k: SPARSE_TOPK_DEFAULT,
            chunk_tokens: None,
        }
    }

    /// Set whether to use reverse KL.
    pub fn with_reverse(mut self, reverse: bool) -> Self {
        self.reverse = reverse;
        self
    }

    /// Set the number of top-k teacher tokens used in cross-vocab distillation.
    ///
    /// When teacher and student vocabularies differ, the loss is computed only
    /// over the top-`k` teacher tokens (by logit magnitude).  Higher values
    /// capture more of the teacher distribution but increase computation.
    /// Must be ≥ 1; defaults to [`SPARSE_TOPK_DEFAULT`] (128).
    pub fn with_sparse_top_k(mut self, k: i32) -> Self {
        self.sparse_top_k = k.max(1);
        self
    }

    /// Force chunked KL evaluation over `chunk_tokens` tokens at a time.
    ///
    /// Keeps peak f32 `log_softmax` memory proportional to `chunk_tokens * vocab`
    /// while remaining mathematically identical to full-tensor KL.
    pub fn with_chunk_tokens(mut self, chunk_tokens: i32) -> Self {
        self.chunk_tokens = Some(chunk_tokens.max(1));
        self
    }

    fn kl_per_token(
        &self,
        teacher_logits: &Array,
        student_logits: &Array,
        temperature: f32,
    ) -> Result<Array> {
        let (teacher_log_probs, student_log_probs) = aligned_log_probs(
            teacher_logits,
            student_logits,
            temperature,
            self.sparse_top_k,
        )?;
        Ok(if self.reverse {
            kl_from_log_probs(&student_log_probs, &teacher_log_probs)
        } else {
            kl_from_log_probs(&teacher_log_probs, &student_log_probs)
        })
    }
}

impl Default for KlDivergenceLoss {
    fn default() -> Self {
        Self::new()
    }
}

impl DistillLoss for KlDivergenceLoss {
    fn weighted_loss(
        &self,
        teacher_logits: &Array,
        student_logits: &Array,
        temperature: f32,
        weights: Option<&Array>,
    ) -> Result<Array> {
        let t_shape = teacher_logits.shape();
        let ndim = t_shape.len();
        let t_vocab = t_shape[ndim - 1];
        let s_vocab = student_logits.dim(-1);
        let n_tokens: i32 = t_shape[..ndim - 1].iter().product();
        let total_elems =
            (n_tokens.max(0) as usize).saturating_mul(t_vocab.max(s_vocab).max(0) as usize);

        let chunk = self.chunk_tokens.or_else(|| {
            (total_elems > CHUNK_ELEMENT_THRESHOLD && n_tokens > DEFAULT_CHUNK_TOKENS)
                .then_some(DEFAULT_CHUNK_TOKENS)
        });

        let Some(chunk_size) = chunk.filter(|&c| c > 0 && n_tokens > c) else {
            let kl_per_token = self.kl_per_token(teacher_logits, student_logits, temperature)?;
            return reduce_per_token(&kl_per_token, weights);
        };

        // Chunk along the flattened token axis [N, V] to bound peak f32
        // log_softmax memory while preserving exact loss and autograd gradients.
        let t_flat = teacher_logits.reshape(&[n_tokens, t_vocab]);
        let s_flat = student_logits.reshape(&[n_tokens, s_vocab]);
        let mut chunks: Vec<Array> = Vec::with_capacity((n_tokens / chunk_size + 1) as usize);
        let mut start = 0i32;
        while start < n_tokens {
            let end = (start + chunk_size).min(n_tokens);
            let t_chunk = t_flat.slice(&[start, 0], &[end, t_vocab]);
            let s_chunk = s_flat.slice(&[start, 0], &[end, s_vocab]);
            chunks.push(self.kl_per_token(&t_chunk, &s_chunk, temperature)?);
            start = end;
        }
        let refs: Vec<&Array> = chunks.iter().collect();
        let kl_flat = ops::concatenate_axis(&refs, 0);
        let kl_per_token = kl_flat.reshape(&t_shape[..ndim - 1]);
        reduce_per_token(&kl_per_token, weights)
    }

    fn name(&self) -> &'static str {
        if self.reverse {
            "reverse_kl_divergence"
        } else {
            "kl_divergence"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial]
    fn test_kl_identical_distributions() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let loss = KlDivergenceLoss::new();
        let result = loss.compute(&logits, &logits, 1.0).unwrap();
        let value: f32 = result.item();

        // KL divergence of identical distributions should be 0
        assert!(
            value.abs() < 1e-4,
            "KL of identical distributions should be ~0, got {}",
            value
        );
    }

    fn kl_f64_ref(t: &[f32], s: &[f32], vocab: usize, temp: f32, reverse: bool) -> f64 {
        let inv_t = 1.0 / temp as f64;
        let softmax = |row: &[f32]| -> Vec<f64> {
            let scaled: Vec<f64> = row.iter().map(|&v| v as f64 * inv_t).collect();
            let max = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scaled.iter().map(|&v| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum).collect()
        };
        let rows = t.len() / vocab;
        let mut total = 0.0;
        for (tr, sr) in t.chunks_exact(vocab).zip(s.chunks_exact(vocab)) {
            let p = softmax(tr);
            let q = softmax(sr);
            let kl: f64 = p
                .iter()
                .zip(&q)
                .map(|(&pi, &qi)| {
                    if reverse {
                        if qi > 0.0 { qi * (qi / pi).ln() } else { 0.0 }
                    } else if pi > 0.0 {
                        pi * (pi / qi).ln()
                    } else {
                        0.0
                    }
                })
                .sum();
            total += kl;
        }
        total / rows as f64
    }

    #[test]
    #[serial]
    fn test_kl_different_distributions() {
        let t_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let s_vals = [4.0_f32, 3.0, 2.0, 1.0];
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, 4]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, 4]);

        let value = KlDivergenceLoss::new()
            .compute(&teacher, &student, 1.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = kl_f64_ref(&t_vals, &s_vals, 4, 1.0, false);
        assert!(
            value > 1.0 && (value - expected).abs() < 1e-4,
            "KL {value} vs host f64 {expected}"
        );
    }

    #[test]
    #[serial]
    fn test_kl_temperature_effect() {
        let t_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let s_vals = [4.0_f32, 3.0, 2.0, 1.0];
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, 4]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, 4]);
        let loss = KlDivergenceLoss::new();

        let v1 = loss.compute(&teacher, &student, 1.0).unwrap().item::<f32>() as f64;
        let v2 = loss.compute(&teacher, &student, 2.0).unwrap().item::<f32>() as f64;
        let v4 = loss.compute(&teacher, &student, 4.0).unwrap().item::<f32>() as f64;
        assert!((v1 - kl_f64_ref(&t_vals, &s_vals, 4, 1.0, false)).abs() < 1e-4);
        assert!((v2 - kl_f64_ref(&t_vals, &s_vals, 4, 2.0, false)).abs() < 1e-4);
        assert!((v4 - kl_f64_ref(&t_vals, &s_vals, 4, 4.0, false)).abs() < 1e-4);
        assert!(v4 < v2 && v2 < v1);
    }

    #[test]
    #[serial]
    fn test_forward_vs_reverse_kl() {
        let t_vals = [1.0_f32, 2.0, 4.0, 4.0];
        let s_vals = [4.0_f32, 3.0, 2.0, 1.0];
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, 4]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, 4]);

        let fwd_val = KlDivergenceLoss::new()
            .compute(&teacher, &student, 1.0)
            .unwrap()
            .item::<f32>() as f64;
        let rev_val = KlDivergenceLoss::reverse()
            .compute(&teacher, &student, 1.0)
            .unwrap()
            .item::<f32>() as f64;

        let fwd_ref = kl_f64_ref(&t_vals, &s_vals, 4, 1.0, false);
        let rev_ref = kl_f64_ref(&t_vals, &s_vals, 4, 1.0, true);
        assert!((fwd_val - fwd_ref).abs() < 1e-4, "{fwd_val} vs {fwd_ref}");
        assert!((rev_val - rev_ref).abs() < 1e-4, "{rev_val} vs {rev_ref}");
        assert!(
            (fwd_val - rev_val).abs() > 0.1,
            "asymmetric inputs must give fwd != rev"
        );
    }

    #[test]
    #[serial]
    fn test_larger_batch() {
        // Realistic vocab width: the row normalizer runs over 1024 entries
        let batch_size = 4;
        let seq_len = 8;
        let vocab_size = 1024;

        let teacher_data: Vec<f32> = (0..(batch_size * seq_len * vocab_size))
            .map(|i| ((i % 100) as f32 - 50.0) / 10.0)
            .collect();
        let student_data: Vec<f32> = (0..(batch_size * seq_len * vocab_size))
            .map(|i| ((i * 7 % 100) as f32 - 50.0) / 10.0)
            .collect();

        let teacher = Array::from_f32_slice(&teacher_data, &[batch_size, seq_len, vocab_size]);
        let student = Array::from_f32_slice(&student_data, &[batch_size, seq_len, vocab_size]);

        let value = KlDivergenceLoss::new()
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = kl_f64_ref(
            &teacher_data,
            &student_data,
            vocab_size as usize,
            2.0,
            false,
        );
        assert!(
            (value - expected).abs() < 1e-3,
            "large batch KL {value} vs host f64 {expected}"
        );
    }

    // -----------------------------------------------------------------
    // Cross-vocab / sparse top-k tests
    // -----------------------------------------------------------------

    /// KL divergence with mismatched vocab matches the top-k projection against host f64.
    #[test]
    #[serial]
    fn test_kl_cross_vocab_teacher_smaller() {
        let mut t_row = vec![-20.0_f32; 8];
        t_row[0] = 3.0;
        t_row[1] = 1.0;
        let mut s_row = vec![-20.0_f32; 12];
        s_row[0] = 1.0;
        s_row[1] = 3.0;

        let teacher = Array::from_f32_slice(&t_row, &[1, 1, 8]);
        let student = Array::from_f32_slice(&s_row, &[1, 1, 12]);
        let value = KlDivergenceLoss::new()
            .with_sparse_top_k(2)
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = kl_f64_ref(&t_row[..2], &s_row[..2], 2, 2.0, false);
        assert!((value - expected).abs() < 1e-4, "{value} vs {expected}");
    }

    /// KL divergence with teacher larger than student vocab matches top-k f64 reference.
    #[test]
    #[serial]
    fn test_kl_cross_vocab_teacher_larger() {
        let mut t_row = vec![-20.0_f32; 12];
        t_row[0] = 3.0;
        t_row[1] = 1.0;
        let mut s_row = vec![-20.0_f32; 8];
        s_row[0] = 1.0;
        s_row[1] = 3.0;

        let teacher = Array::from_f32_slice(&t_row, &[1, 1, 12]);
        let student = Array::from_f32_slice(&s_row, &[1, 1, 8]);
        let value = KlDivergenceLoss::new()
            .with_sparse_top_k(2)
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = kl_f64_ref(&t_row[..2], &s_row[..2], 2, 2.0, false);
        assert!((value - expected).abs() < 1e-4, "{value} vs {expected}");
    }

    /// Cross-vocab KL should return higher loss when distributions differ.
    #[test]
    #[serial]
    fn test_kl_cross_vocab_ordered_distributions() {
        let teacher_same = Array::from_f32_slice(&[4.0_f32, 3.0, 2.0, 1.0, 0.5, 0.1], &[1, 1, 6]);
        let teacher_inv = Array::from_f32_slice(&[0.1_f32, 0.5, 1.0, 2.0, 3.0, 4.0], &[1, 1, 6]);
        let student = Array::from_f32_slice(&[4.0_f32, 3.0, 2.0, 1.0], &[1, 1, 4]);

        let loss = KlDivergenceLoss::new().with_sparse_top_k(4);
        let kl_same = loss
            .compute(&teacher_same, &student, 1.0)
            .unwrap()
            .item::<f32>();
        let kl_inv = loss
            .compute(&teacher_inv, &student, 1.0)
            .unwrap()
            .item::<f32>();

        assert!(
            kl_same.abs() < 1e-5,
            "identical top-4 logits should yield ~0, got {kl_same}"
        );
        assert!(
            kl_inv > 0.4 && kl_inv > kl_same + 0.4,
            "out-of-range teacher modes must produce high KL: {kl_inv} vs {kl_same}"
        );
    }

    /// Full-k matches dense KL; reverse KL cross-vocab matches host f64 on sparse support.
    #[test]
    #[serial]
    fn test_kl_with_sparse_top_k_builder() {
        let n = 64_usize;
        let t_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.15).collect();
        let s_vals: Vec<f32> = (0..n).map(|i| ((n - 1 - i) as f32) * 0.15).collect();
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, n as i32]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, n as i32]);

        let expected = kl_f64_ref(&t_vals, &s_vals, n, 2.0, false);
        let got = KlDivergenceLoss::new()
            .with_sparse_top_k(64)
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        assert!((got - expected).abs() < 1e-4, "{got} vs {expected}");
    }

    /// Reverse KL across mismatched vocabs matches the host f64 formula on the
    /// aligned top-k support (both with matching top-k support and mismatched modes).
    #[test]
    #[serial]
    fn test_reverse_kl_cross_vocab() {
        let t_vals = vec![
            -20.0_f32, 3.0, 1.0, -20.0, -20.0, -20.0, // token 0 (pad -20)
            -20.0, -20.0, 4.0, 2.0, -20.0, -20.0, // token 1
        ];
        let s_vals = vec![
            -20.0_f32, 1.0, 3.0, -20.0, // token 0
            -20.0, -20.0, 2.0, 4.0, // token 1
        ];
        let teacher = Array::from_f32_slice(&t_vals, &[1, 2, 6]);
        let student = Array::from_f32_slice(&s_vals, &[1, 2, 4]);

        let got = KlDivergenceLoss::reverse()
            .with_sparse_top_k(2)
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;

        let t_top = [3.0_f32, 1.0, 4.0, 2.0];
        let s_top = [1.0_f32, 3.0, 2.0, 4.0];
        let expected = kl_f64_ref(&t_top, &s_top, 2, 2.0, true);
        assert!(
            got > 0.1 && (got - expected).abs() < 1e-4,
            "reverse KL cross-vocab {got} vs host f64 {expected}"
        );
    }

    // -----------------------------------------------------------------
    // Weighted reduction tests
    // -----------------------------------------------------------------

    /// Weighted reduction with uniform weights must match the unweighted mean
    /// within floating-point tolerance.
    #[test]
    #[serial]
    fn weighted_uniform_matches_unweighted_mean() {
        let batch = 2_i32;
        let seq = 4_i32;
        let vocab = 64_i32;

        let teacher_data: Vec<f32> = (0..(batch * seq * vocab))
            .map(|i| ((i % 50) as f32 - 25.0) / 5.0)
            .collect();
        let student_data: Vec<f32> = (0..(batch * seq * vocab))
            .map(|i| ((i * 7 % 50) as f32 - 25.0) / 5.0)
            .collect();
        let teacher = Array::from_f32_slice(&teacher_data, &[batch, seq, vocab]);
        let student = Array::from_f32_slice(&student_data, &[batch, seq, vocab]);

        let loss = KlDivergenceLoss::new();
        let unweighted: f32 = loss.compute(&teacher, &student, 2.0).unwrap().item();

        let num_tokens = (batch * seq) as usize;
        let ones = Array::from_f32_slice(&vec![1.0_f32; num_tokens], &[batch, seq]);
        let weighted: f32 = loss
            .compute_weighted(&teacher, &student, 2.0, Some(&ones))
            .unwrap()
            .item();

        assert!(
            (weighted - unweighted).abs() < 1e-4,
            "weighted(uniform)={} should equal unweighted={}",
            weighted,
            unweighted
        );
    }

    /// Weighting with a 0/1 mask must match the mean over the selected
    /// positions only — i.e. padding tokens (weight=0) should not dilute the
    /// loss signal.
    #[test]
    #[serial]
    fn weighted_mask_ignores_zero_positions() {
        // Small deterministic input.
        let teacher = Array::from_f32_slice(
            &[
                1.0, 2.0, 3.0, // token 0
                5.0, 4.0, 3.0, // token 1 (padded)
                0.5, 1.5, 2.5, // token 2
                7.0, 8.0, 9.0, // token 3 (padded)
            ],
            &[1, 4, 3],
        );
        let student = Array::from_f32_slice(
            &[3.0, 2.0, 1.0, 4.0, 3.0, 5.0, 2.0, 2.5, 1.5, 9.0, 7.0, 8.0],
            &[1, 4, 3],
        );

        let loss = KlDivergenceLoss::new();

        // Ground truth: mean over tokens 0 and 2 only. Build a teacher/student
        // containing just those rows and compare to the masked result.
        let teacher_kept = Array::from_f32_slice(&[1.0, 2.0, 3.0, 0.5, 1.5, 2.5], &[1, 2, 3]);
        let student_kept = Array::from_f32_slice(&[3.0, 2.0, 1.0, 2.0, 2.5, 1.5], &[1, 2, 3]);
        let kept_mean: f32 = loss
            .compute(&teacher_kept, &student_kept, 2.0)
            .unwrap()
            .item();

        let mask = Array::from_f32_slice(&[1.0_f32, 0.0, 1.0, 0.0], &[1, 4]);
        let masked: f32 = loss
            .compute_weighted(&teacher, &student, 2.0, Some(&mask))
            .unwrap()
            .item();

        assert!(
            (masked - kept_mean).abs() < 1e-4,
            "masked weighted loss={} should equal mean over unmasked tokens={}",
            masked,
            kept_mean
        );
    }

    /// Mismatched weight shape must produce an error rather than silently
    /// corrupting the loss.
    #[test]
    #[serial]
    fn weighted_size_mismatch_is_error() {
        let teacher = Array::from_f32_slice(&[1.0_f32; 12], &[1, 4, 3]);
        let student = Array::from_f32_slice(&[2.0_f32; 12], &[1, 4, 3]);
        let bad_weights = Array::from_f32_slice(&[1.0_f32, 1.0], &[2]); // expected 4

        let loss = KlDivergenceLoss::new();
        let result = loss.compute_weighted(&teacher, &student, 1.0, Some(&bad_weights));
        assert!(result.is_err(), "expected error on weight-size mismatch");
    }

    #[test]
    #[serial]
    fn chunked_kl_matches_unchunked_exact() {
        let teacher = Array::from_f32_slice(
            &[
                1.0, 2.0, 3.0, 0.5, 5.0, 4.0, 3.0, 2.0, 0.5, 1.5, 2.5, 3.5, 7.0, 8.0, 9.0, 6.0,
                -1.0, 0.0, 1.0, 2.0, 2.0, -1.0, 0.5, 1.5,
            ],
            &[2, 3, 4],
        );
        let student = Array::from_f32_slice(
            &[
                3.0, 2.0, 1.0, 0.2, 4.0, 3.0, 5.0, 1.0, 2.0, 2.5, 1.5, 0.5, 9.0, 7.0, 8.0, 5.0,
                0.5, 0.5, 0.5, 0.5, 1.0, 2.0, 3.0, 4.0,
            ],
            &[2, 3, 4],
        );
        let mask = Array::from_f32_slice(&[1.0_f32, 0.0, 1.0, 1.0, 1.0, 0.0], &[2, 3]);

        for reverse in [false, true] {
            let full = KlDivergenceLoss::new().with_reverse(reverse);
            let chunked = KlDivergenceLoss::new()
                .with_reverse(reverse)
                .with_chunk_tokens(2);
            let a: f32 = full
                .compute_weighted(&teacher, &student, 2.0, Some(&mask))
                .unwrap()
                .item();
            let b: f32 = chunked
                .compute_weighted(&teacher, &student, 2.0, Some(&mask))
                .unwrap()
                .item();
            assert!(
                (a - b).abs() < 1e-5,
                "reverse={reverse}: chunked ({b}) drifted from full ({a})"
            );
        }
    }
}
