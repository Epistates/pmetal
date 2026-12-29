//! Soft Cross-Entropy loss for knowledge distillation.
//!
//! Uses the teacher's temperature-softened distribution as soft targets
//! instead of one-hot labels (Hinton et al., 2015):
//! CE(teacher_soft, student_logits) = -sum(softmax(t / T) * log_softmax(s / T))

use super::{DistillLoss, SPARSE_TOPK_DEFAULT, aligned_log_probs, reduce_per_token};
use crate::Result;
use pmetal_runtime::compat::Array;

/// Soft Cross-Entropy loss for knowledge distillation.
///
/// Computes cross-entropy between teacher's soft targets and student's predictions.
/// It differs from forward KL only by the teacher's entropy, a constant to the
/// student, so the two have the same gradient.
pub struct SoftCrossEntropyLoss {
    /// Number of top-k teacher tokens to retain when vocab sizes differ.
    ///
    /// Only used when teacher and student have different vocabulary sizes
    /// (cross-architecture distillation).  Defaults to [`SPARSE_TOPK_DEFAULT`].
    sparse_top_k: i32,
}

impl SoftCrossEntropyLoss {
    /// Create a new soft cross-entropy loss.
    pub fn new() -> Self {
        Self {
            sparse_top_k: SPARSE_TOPK_DEFAULT,
        }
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
}

impl Default for SoftCrossEntropyLoss {
    fn default() -> Self {
        Self::new()
    }
}

impl DistillLoss for SoftCrossEntropyLoss {
    fn weighted_loss(
        &self,
        teacher_logits: &Array,
        student_logits: &Array,
        temperature: f32,
        weights: Option<&Array>,
    ) -> Result<Array> {
        // Align vocab sizes (sparse top-k over the teacher when they differ).
        let (teacher_log_probs, student_log_probs) = aligned_log_probs(
            teacher_logits,
            student_logits,
            temperature,
            self.sparse_top_k,
        )?;
        let teacher_probs = teacher_log_probs.exp();
        let zero = Array::from_f32(0.0);
        // Guard `0 * (-inf) = NaN` for masked/out-of-range tokens where teacher_probs == 0.
        let safe_student_lp = pmetal_runtime::compat::ops::where_fn(
            &teacher_probs.greater(&zero),
            &student_log_probs,
            &zero,
        );

        let ce_per_token = teacher_probs
            .multiply(&safe_student_lp)
            .sum_axes(&[-1], false)
            .negative();

        reduce_per_token(&ce_per_token, weights)
    }

    fn name(&self) -> &'static str {
        "soft_cross_entropy"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn ce_f64_ref(t: &[f32], s: &[f32], vocab: usize, temp: f32) -> f64 {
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
            let ce: f64 = p.iter().zip(&q).map(|(&pi, &qi)| -pi * qi.ln()).sum();
            total += ce;
        }
        total / rows as f64
    }

    #[test]
    #[serial]
    fn test_soft_ce_identical_distributions() {
        let vals = [1.0_f32, 2.0, 3.0, 4.0];
        let logits = Array::from_f32_slice(&vals, &[1, 1, 4]);
        let value = SoftCrossEntropyLoss::new()
            .compute(&logits, &logits, 1.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = ce_f64_ref(&vals, &vals, 4, 1.0);
        assert!(
            (value - expected).abs() < 1e-5,
            "Soft CE self-entropy {value} vs host f64 {expected}"
        );
    }

    #[test]
    #[serial]
    fn test_soft_ce_different_distributions() {
        let t_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let s_vals = [4.0_f32, 3.0, 2.0, 1.0];
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, 4]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, 4]);

        let loss = SoftCrossEntropyLoss::new();
        let self_val = loss.compute(&teacher, &teacher, 1.0).unwrap().item::<f32>() as f64;
        let cross_val = loss.compute(&teacher, &student, 1.0).unwrap().item::<f32>() as f64;

        let expected_cross = ce_f64_ref(&t_vals, &s_vals, 4, 1.0);
        assert!(
            (cross_val - expected_cross).abs() < 1e-4,
            "CE {cross_val} vs {expected_cross}"
        );
        assert!(cross_val > self_val + 1.0);
    }

    #[test]
    #[serial]
    fn test_soft_ce_temperature_effect() {
        let t_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let s_vals = [4.0_f32, 3.0, 2.0, 1.0];
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, 4]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, 4]);

        let loss = SoftCrossEntropyLoss::new();
        let v1 = loss.compute(&teacher, &student, 1.0).unwrap().item::<f32>() as f64;
        let v4 = loss.compute(&teacher, &student, 4.0).unwrap().item::<f32>() as f64;

        assert!((v1 - ce_f64_ref(&t_vals, &s_vals, 4, 1.0)).abs() < 1e-4);
        assert!((v4 - ce_f64_ref(&t_vals, &s_vals, 4, 4.0)).abs() < 1e-4);
        assert!(v4 < v1);
    }

    #[test]
    #[serial]
    fn test_soft_ce_batch_processing() {
        let t_vals = [1.0_f32, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0];
        let s_vals = [4.0_f32, 3.0, 2.0, 1.0, 5.0, 4.0, 3.0, 2.0];
        let teacher = Array::from_f32_slice(&t_vals, &[2, 1, 4]);
        let student = Array::from_f32_slice(&s_vals, &[2, 1, 4]);

        let result = SoftCrossEntropyLoss::new()
            .compute(&teacher, &student, 1.0)
            .unwrap();
        assert!(result.shape().is_empty());
        let value = result.item::<f32>() as f64;
        let expected = ce_f64_ref(&t_vals, &s_vals, 4, 1.0);
        assert!((value - expected).abs() < 1e-4, "{value} vs {expected}");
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

        let value = SoftCrossEntropyLoss::new()
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = ce_f64_ref(&teacher_data, &student_data, vocab_size as usize, 2.0);
        assert!((value - expected).abs() < 1e-3, "{value} vs {expected}");
    }

    // -----------------------------------------------------------------
    // Cross-vocab / sparse top-k tests
    // -----------------------------------------------------------------

    /// Cross-vocab soft CE matches sparse top-k host f64 whether teacher vocab is
    /// smaller or larger than student vocab, across rank-2 and rank-3 shapes.
    #[test]
    #[serial]
    fn test_soft_ce_cross_vocab_matches_top_k_reference() {
        let t_small = vec![
            3.0_f32, 1.0, -20.0, -20.0, -20.0, -20.0, // token 0
            -20.0, 2.0, 4.0, -20.0, -20.0, -20.0, // token 1
        ];
        let s_large = vec![
            1.0_f32, 3.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, // token 0
            -20.0, 4.0, 2.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, -20.0, // token 1
        ];
        let t = Array::from_f32_slice(&t_small, &[1, 2, 6]);
        let s = Array::from_f32_slice(&s_large, &[1, 2, 10]);

        let loss = SoftCrossEntropyLoss::new().with_sparse_top_k(2);
        let got_a = loss.compute(&t, &s, 2.0).unwrap().item::<f32>() as f64;
        let got_b = loss.compute(&s, &t, 2.0).unwrap().item::<f32>() as f64;
        let t_top = [3.0_f32, 1.0, 4.0, 2.0];
        let s_top = [1.0_f32, 3.0, 2.0, 4.0];
        assert!((got_a - ce_f64_ref(&t_top, &s_top, 2, 2.0)).abs() < 1e-4);
        assert!((got_b - ce_f64_ref(&s_top, &t_top, 2, 2.0)).abs() < 1e-4);
    }

    /// Configurable top-k builder converges to exact full-vocab CE when k == vocab.
    #[test]
    #[serial]
    fn test_soft_ce_with_sparse_top_k_builder() {
        let n = 64_usize;
        let t_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.15).collect();
        let s_vals: Vec<f32> = (0..n).map(|i| ((n - 1 - i) as f32) * 0.15).collect();
        let teacher = Array::from_f32_slice(&t_vals, &[1, 1, n as i32]);
        let student = Array::from_f32_slice(&s_vals, &[1, 1, n as i32]);

        let got = SoftCrossEntropyLoss::new()
            .with_sparse_top_k(64)
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        let expected = ce_f64_ref(&t_vals, &s_vals, n, 2.0);
        assert!((got - expected).abs() < 1e-4, "{got} vs {expected}");
    }
}
