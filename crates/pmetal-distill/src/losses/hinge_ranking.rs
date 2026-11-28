//! Hinge ranking loss for knowledge distillation.
//!
//! Encourages the student to preserve the teacher's relative token ordering
//! via a pairwise margin-based loss:
//!
//! For each pair (i, j) where P_teacher[i] > P_teacher[j]:
//!   loss += max(0, margin - (P_student[i] - P_student[j]))

use crate::Result;
use pmetal_runtime::compat::{Array, ops};

use super::{DistillLoss, pairwise_ranking_loss};

/// Hinge ranking loss for pairwise token ordering.
///
/// For the top-k teacher tokens, creates all K*(K-1)/2 ordered pairs and
/// penalizes the student whenever its probability ranking disagrees with
/// the teacher's.
pub struct HingeRankingLoss {
    /// Number of top teacher tokens to consider for pairwise ranking.
    top_k: i32,
    /// Minimum teacher probability difference to form a valid pair.
    eps: f32,
}

impl HingeRankingLoss {
    /// Create a new hinge ranking loss with default top_k=32.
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

impl Default for HingeRankingLoss {
    fn default() -> Self {
        Self::new()
    }
}

impl DistillLoss for HingeRankingLoss {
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
            true,
            weights,
            |teacher_margin, student_diff| {
                // Hinge: relu(margin - student_diff)
                let violation = teacher_margin.subtract(student_diff);
                ops::maximum(&violation, &Array::from_f32(0.0))
            },
        )
    }

    fn name(&self) -> &'static str {
        "hinge_ranking"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_distributions_zero_loss() {
        let logits =
            Array::from_f32_slice(&[3.0f32, 2.0, 1.0, 0.5, 3.0, 2.0, 1.0, 0.5], &[1, 2, 4]);
        let loss = HingeRankingLoss::new().with_top_k(4);
        let result = loss.compute(&logits, &logits, 1.0).unwrap();
        result.eval();
        let val: f32 = result.item();
        assert!(
            val.abs() < 1e-4,
            "Same distributions → zero hinge, got {val}"
        );
    }

    #[test]
    fn reversed_ranking_positive_loss() {
        let teacher = Array::from_f32_slice(&[10.0f32, 0.0, -10.0], &[1, 1, 3]);
        let student = Array::from_f32_slice(&[-10.0f32, 0.0, 10.0], &[1, 1, 3]);
        let loss = HingeRankingLoss::new().with_top_k(3);
        let result = loss.compute(&teacher, &student, 1.0).unwrap();
        result.eval();
        let val: f32 = result.item();
        assert!(val > 0.1, "Reversed ranking → positive hinge, got {val}");
    }
}
