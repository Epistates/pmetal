//! Logistic ranking loss for knowledge distillation.
//!
//! A softer alternative to hinge ranking loss using softplus:
//!
//! For each pair (i, j) where P_teacher[i] > P_teacher[j]:
//!   loss += softplus(-(logit_student[i] - logit_student[j]))
//!         = log(1 + exp(-(logit_student[i] - logit_student[j])))
//!
//! Provides smoother gradients than hinge for more stable training.

use crate::Result;
use pmetal_runtime::compat::Array;

use super::{DistillLoss, pairwise_ranking_loss};

/// Logistic ranking loss for smooth pairwise token ordering.
///
/// Uses softplus (log(1 + exp(-x))) instead of relu for smoother gradients.
/// Operates on student logits directly (not probabilities) for stability.
pub struct LogisticRankingLoss {
    /// Number of top teacher tokens to consider for pairwise ranking.
    top_k: i32,
    /// Minimum teacher probability difference to form a valid pair.
    eps: f32,
}

impl LogisticRankingLoss {
    /// Create a new logistic ranking loss with default top_k=32.
    pub fn new() -> Self {
        Self {
            top_k: 32,
            eps: 1e-6,
        }
    }

    /// Set the number of top-k teacher tokens for pairwise ranking (clamped to `>= 1`).
    pub fn with_top_k(mut self, k: i32) -> Self {
        self.top_k = k.max(1);
        self
    }
}

impl Default for LogisticRankingLoss {
    fn default() -> Self {
        Self::new()
    }
}

impl DistillLoss for LogisticRankingLoss {
    fn weighted_loss(
        &self,
        teacher_logits: &Array,
        student_logits: &Array,
        temperature: f32,
        weights: Option<&Array>,
    ) -> Result<Array> {
        pairwise_ranking_loss(
            teacher_logits,
            student_logits,
            temperature,
            self.top_k,
            self.eps,
            false,
            weights,
            |_teacher_margin, student_diff| {
                // Softplus(-diff) = log(1 + exp(-diff)) = log_add_exp(0, -diff).
                // Exact subgradient (-0.5) at ties (diff == 0).
                super::log_add_exp(&Array::from_f32(0.0), &student_diff.negative())
            },
        )
    }

    fn name(&self) -> &'static str {
        "logistic_ranking"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_ranking_higher_loss() {
        let teacher = Array::from_f32_slice(&[10.0f32, 0.0, -10.0], &[1, 1, 3]);
        let student_good = Array::from_f32_slice(&[8.0f32, 0.0, -8.0], &[1, 1, 3]);
        let student_bad = Array::from_f32_slice(&[-10.0f32, 0.0, 10.0], &[1, 1, 3]);

        let loss = LogisticRankingLoss::new().with_top_k(3);
        let good = loss.compute(&teacher, &student_good, 1.0).unwrap();
        let bad = loss.compute(&teacher, &student_bad, 1.0).unwrap();
        good.eval();
        bad.eval();

        let good_val: f32 = good.item();
        let bad_val: f32 = bad.item();
        assert!(
            bad_val > good_val,
            "Reversed ranking → higher loss: good={good_val}, bad={bad_val}"
        );
    }
}
