//! Jensen-Shannon Divergence loss for knowledge distillation.
//!
//! JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
//! where M = 0.5 * (P + Q)
//!
//! This is the β = 0.5 member of the generalized JSD of Agarwal et al. (2024,
//! "On-Policy Distillation of Language Models"); [`JsdSkewedLoss`](super::JsdSkewedLoss)
//! covers other β. It is symmetric and bounded in [0, log 2], making it more
//! stable than KL divergence for distillation.

use super::{
    DistillLoss, SPARSE_TOPK_DEFAULT, aligned_log_probs, kl_from_log_probs, log_mixture,
    reduce_per_token,
};
use crate::Result;
use pmetal_runtime::compat::Array;

/// Jensen-Shannon Divergence loss for knowledge distillation.
///
/// A symmetric, bounded alternative to KL divergence.
/// JS(P || Q) = JS(Q || P), unlike KL divergence.
pub struct JensenShannonLoss {
    /// Number of top-k teacher tokens to retain when vocab sizes differ.
    ///
    /// Only used when teacher and student have different vocabulary sizes
    /// (cross-architecture distillation).  Defaults to [`SPARSE_TOPK_DEFAULT`].
    sparse_top_k: i32,
}

impl JensenShannonLoss {
    /// Create a new Jensen-Shannon divergence loss.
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

impl Default for JensenShannonLoss {
    fn default() -> Self {
        Self::new()
    }
}

impl DistillLoss for JensenShannonLoss {
    fn weighted_loss(
        &self,
        teacher_logits: &Array,
        student_logits: &Array,
        temperature: f32,
        weights: Option<&Array>,
    ) -> Result<Array> {
        // Align vocab sizes (sparse top-k over the teacher when they differ),
        // then stay in the log domain for stability.
        let (teacher_log_probs, student_log_probs) = aligned_log_probs(
            teacher_logits,
            student_logits,
            temperature,
            self.sparse_top_k,
        )?;

        // log(M) via log-sum-exp for stability (avoids 0*-inf = NaN for disjoint distributions)
        let log_m = log_mixture(&teacher_log_probs, &student_log_probs, 0.5);
        let js_per_token = kl_from_log_probs(&teacher_log_probs, &log_m)
            .add(&kl_from_log_probs(&student_log_probs, &log_m))
            .multiply(&Array::from_f32(0.5));

        reduce_per_token(&js_per_token, weights)
    }

    fn name(&self) -> &'static str {
        "jensen_shannon"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial]
    fn test_js_identical_distributions() {
        let logits = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let loss = JensenShannonLoss::new();
        let result = loss.compute(&logits, &logits, 1.0).unwrap();
        let value: f32 = result.item();

        // JS of identical distributions should be 0
        assert!(
            value.abs() < 1e-4,
            "JS of identical distributions should be ~0, got {}",
            value
        );
    }

    #[test]
    #[serial]
    fn test_js_symmetry() {
        let p = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let q = Array::from_f32_slice(&[4.0_f32, 3.0, 2.0, 1.0], &[1, 1, 4]);

        let loss = JensenShannonLoss::new();
        let js_pq = loss.compute(&p, &q, 1.0).unwrap();
        let js_qp = loss.compute(&q, &p, 1.0).unwrap();

        let v_pq: f32 = js_pq.item();
        let v_qp: f32 = js_qp.item();

        // JS should be symmetric
        assert!(
            (v_pq - v_qp).abs() < 1e-4,
            "JS should be symmetric: JS(P||Q)={}, JS(Q||P)={}",
            v_pq,
            v_qp
        );
    }

    #[test]
    #[serial]
    fn test_js_bounded() {
        // Even for very different distributions, JS should be bounded by log(2)
        let p = Array::from_f32_slice(&[10.0_f32, 0.0, 0.0, 0.0], &[1, 1, 4]);
        let q = Array::from_f32_slice(&[0.0_f32, 0.0, 0.0, 10.0], &[1, 1, 4]);

        let loss = JensenShannonLoss::new();
        let result = loss.compute(&p, &q, 1.0).unwrap();
        let value: f32 = result.item();

        let ln2 = 2.0_f32.ln();
        assert!(
            value <= ln2 + 1e-4,
            "JS should be bounded by ln(2)={}, got {}",
            ln2,
            value
        );
        assert!(value >= 0.0, "JS should be non-negative, got {}", value);
    }

    #[test]
    #[serial]
    fn test_js_temperature_effect() {
        let teacher = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let student = Array::from_f32_slice(&[4.0_f32, 3.0, 2.0, 1.0], &[1, 1, 4]);

        let loss = JensenShannonLoss::new();

        // Higher temperature should reduce JS (softer distributions)
        let js_t1 = loss.compute(&teacher, &student, 1.0).unwrap();
        let js_t2 = loss.compute(&teacher, &student, 2.0).unwrap();

        let v1: f32 = js_t1.item();
        let v2: f32 = js_t2.item();

        assert!(
            v2 < v1,
            "Higher temp should reduce JS: T=1: {}, T=2: {}",
            v1,
            v2
        );
    }

    fn js_f64_ref(t: &[f32], s: &[f32], vocab: usize, temp: f32) -> f64 {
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
            let js: f64 = p
                .iter()
                .zip(&q)
                .map(|(&pi, &qi)| {
                    let m = 0.5 * (pi + qi);
                    0.5 * (if pi > 0.0 { pi * (pi / m).ln() } else { 0.0 }
                        + if qi > 0.0 { qi * (qi / m).ln() } else { 0.0 })
                })
                .sum();
            total += js;
        }
        total / rows as f64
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

        let loss = JensenShannonLoss::new();
        let value = loss.compute(&teacher, &student, 2.0).unwrap().item::<f32>() as f64;
        let expected = js_f64_ref(&teacher_data, &student_data, vocab_size as usize, 2.0);
        assert!(
            (value - expected).abs() < 1e-4,
            "large batch JS {value} vs host f64 {expected}"
        );
    }

    // -----------------------------------------------------------------
    // Cross-vocab / sparse top-k tests
    // -----------------------------------------------------------------

    /// Cross-vocab JS matches sparse top-k projection and respects ln(2) bound
    /// whether teacher or student has the wider vocabulary.
    #[test]
    #[serial]
    fn test_js_cross_vocab_teacher_smaller() {
        let teacher_vocab = 8_i32;
        let student_vocab = 12_i32;
        let mut t_row = vec![-10.0_f32; 8];
        t_row[0] = 3.0;
        t_row[1] = 1.0;
        let mut s_row = vec![-10.0_f32; 12];
        s_row[0] = 1.0;
        s_row[1] = 3.0;

        let teacher = Array::from_f32_slice(&t_row, &[1, 1, teacher_vocab]);
        let student = Array::from_f32_slice(&s_row, &[1, 1, student_vocab]);

        let loss = JensenShannonLoss::new().with_sparse_top_k(2);
        let value = loss.compute(&teacher, &student, 1.0).unwrap().item::<f32>() as f64;
        let expected = js_f64_ref(&t_row[..2], &s_row[..2], 2, 1.0);
        assert!(
            value > 0.1 && (value - expected).abs() < 1e-4,
            "{value} vs {expected}"
        );
    }

    /// JS divergence with teacher larger than student vocab matches top-k slice.
    #[test]
    #[serial]
    fn test_js_cross_vocab_teacher_larger() {
        let teacher_vocab = 12_i32;
        let student_vocab = 8_i32;
        let mut t_row = vec![-10.0_f32; 12];
        t_row[0] = 3.0;
        t_row[1] = 1.0;
        let mut s_row = vec![-10.0_f32; 8];
        s_row[0] = 1.0;
        s_row[1] = 3.0;

        let teacher = Array::from_f32_slice(&t_row, &[1, 1, teacher_vocab]);
        let student = Array::from_f32_slice(&s_row, &[1, 1, student_vocab]);

        let loss = JensenShannonLoss::new().with_sparse_top_k(2);
        let value = loss.compute(&teacher, &student, 1.0).unwrap().item::<f32>() as f64;
        let expected = js_f64_ref(&t_row[..2], &s_row[..2], 2, 1.0);
        assert!(
            value > 0.1 && (value - expected).abs() < 1e-4,
            "{value} vs {expected}"
        );
    }

    /// 3-D tensor cross-vocab JS — verifies the Ellipsis fix for rank-3 logits.
    #[test]
    #[serial]
    fn test_js_cross_vocab_3d_tensors() {
        let batch = 2_i32;
        let seq = 3_i32;
        let teacher_vocab = 10_i32;
        let student_vocab = 8_i32;

        // Identical top-k logits across both tensors -> JS ~ 0.
        let shared: Vec<f32> = (0..(batch * seq * student_vocab))
            .map(|i| (i % student_vocab) as f32)
            .collect();
        let mut teacher_data = Vec::with_capacity((batch * seq * teacher_vocab) as usize);
        for chunk in shared.chunks_exact(student_vocab as usize) {
            teacher_data.extend_from_slice(chunk);
            teacher_data.extend_from_slice(&[-20.0, -20.0]);
        }
        let teacher = Array::from_f32_slice(&teacher_data, &[batch, seq, teacher_vocab]);
        let student = Array::from_f32_slice(&shared, &[batch, seq, student_vocab]);

        let loss = JensenShannonLoss::new().with_sparse_top_k(8);
        let result = loss.compute(&teacher, &student, 1.0).unwrap();
        let value: f32 = result.item();

        assert!(result.shape().is_empty(), "result should be scalar");
        assert!(
            value.abs() < 1e-5,
            "matching top-k logits should give ~0 JS, got {value}"
        );
    }

    /// Cross-vocab JS is symmetric: JS(teacher, student) == JS(student, teacher)
    /// when both top-k slices share the same support.
    #[test]
    #[serial]
    fn test_js_cross_vocab_symmetry_hint() {
        let a_vals = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, -30.0, -30.0];
        let b_vals = [6.0_f32, 5.0, 4.0, 3.0, 2.0, 1.0, -30.0, -30.0, -30.0, -30.0];
        let a = Array::from_f32_slice(&a_vals, &[1, 1, 8]);
        let b = Array::from_f32_slice(&b_vals, &[1, 1, 10]);

        let loss = JensenShannonLoss::new().with_sparse_top_k(6);
        let js_ab = loss.compute(&a, &b, 1.0).unwrap().item::<f32>() as f64;
        let js_ba = loss.compute(&b, &a, 1.0).unwrap().item::<f32>() as f64;
        let expected = js_f64_ref(&a_vals[..6], &b_vals[..6], 6, 1.0);

        assert!(
            js_ab > 0.2,
            "non-identical distributions must have >0 JS: {js_ab}"
        );
        assert!(
            (js_ab - js_ba).abs() < 1e-5,
            "JS must be symmetric: {js_ab} vs {js_ba}"
        );
        assert!(
            (js_ab - expected).abs() < 1e-4,
            "JS {js_ab} != host f64 {expected}"
        );
    }

    /// Configurable top-k builder converges to exact full-vocab JS as k grows.
    #[test]
    #[serial]
    fn test_js_with_sparse_top_k_builder() {
        let n = 64_usize;
        let t_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.2).collect();
        let s_data: Vec<f32> = (0..n).map(|i| ((n - 1 - i) as f32) * 0.2).collect();
        let teacher = Array::from_f32_slice(&t_data, &[1, 1, n as i32]);
        let student = Array::from_f32_slice(&s_data, &[1, 1, n as i32]);

        let full = js_f64_ref(&t_data, &s_data, n, 2.0);
        // Same vocab + large k must match full-vocab JS closely; mismatched vocab + full k
        // matches full-vocab with padding excluded.
        let js_k64 = JensenShannonLoss::new()
            .with_sparse_top_k(64)
            .compute(&teacher, &student, 2.0)
            .unwrap()
            .item::<f32>() as f64;
        assert!(
            (js_k64 - full).abs() < 1e-4,
            "top_k=vocab should match exact JS: {js_k64} vs {full}"
        );
    }
}
