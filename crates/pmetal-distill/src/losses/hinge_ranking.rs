//! Hinge ranking loss for knowledge distillation.
//!
//! Encourages the student to preserve the teacher's relative token ordering
//! via a pairwise margin-based loss:
//!
//! For each pair (i, j) where P_teacher[i] > P_teacher[j]:
//!   loss += max(0, margin - (P_student[i] - P_student[j]))

use crate::Result;
use pmetal_runtime::compat::{Array, Dtype, ops};

use super::{DistillLoss, reduce_per_token};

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
        let temp = Array::from_f32(temperature);
        let (teacher_aligned, student_aligned, _) =
            super::align_vocab_with_k(teacher_logits, student_logits, self.top_k.max(1))?;

        let vocab = teacher_aligned.dim(-1);
        if vocab <= 1 {
            return Ok(Array::from_f32(0.0));
        }
        // Teacher probabilities (in f32 to avoid bf16 softmax underflow)
        let teacher_scaled = teacher_aligned
            .as_dtype(Dtype::Float32.as_i32())
            .divide(&temp);
        let teacher_probs = super::softmax(&teacher_scaled, -1)?;

        // Student probs (in f32)
        let student_scaled = student_aligned
            .as_dtype(Dtype::Float32.as_i32())
            .divide(&temp);
        let student_probs = super::softmax(&student_scaled, -1)?;

        // Top-k indices via argpartition (O(V) not O(V log V)); skip when k >= vocab.
        let k = self.top_k.max(1).min(vocab);
        let (t_gathered, s_gathered) = if k < vocab {
            let neg_teacher = teacher_probs.negative();
            let partitioned = ops::argpartition_axis(&neg_teacher, k, -1).stop_gradient();
            let part_shape = partitioned.shape().to_vec();
            let part_ndim = part_shape.len();
            let part_n: i32 = part_shape[..part_ndim - 1].iter().product();
            let part_2d = partitioned.reshape(&[part_n, vocab]);
            let top_k_2d = part_2d.slice(&[0, 0], &[part_n, k]);
            let mut top_k_shape: Vec<i32> = part_shape[..part_ndim - 1].to_vec();
            top_k_shape.push(k);
            let top_k_idx = top_k_2d.reshape(&top_k_shape);
            (
                teacher_probs.take_along_axis(&top_k_idx, -1),
                student_probs.take_along_axis(&top_k_idx, -1),
            )
        } else {
            (teacher_probs, student_probs)
        };

        // Flatten to [N, K] where N = batch * seq
        let shape = teacher_aligned.shape();
        let ndim = shape.len();
        let n: i32 = shape[..ndim - 1].iter().product();

        let t_flat = t_gathered.reshape(&[n, k]);
        let s_flat = s_gathered.reshape(&[n, k]);

        // Pairwise: [N, K, 1] - [N, 1, K] → [N, K, K]
        let t_i = t_flat.reshape(&[n, k, 1]);
        let t_j = t_flat.reshape(&[n, 1, k]);
        let s_i = s_flat.reshape(&[n, k, 1]);
        let s_j = s_flat.reshape(&[n, 1, k]);

        let teacher_margin = t_i.subtract(&t_j);
        let student_diff = s_i.subtract(&s_j);

        // Valid pairs: teacher[i] > teacher[j] + eps
        let eps_arr = Array::from_f32(self.eps);
        let valid_mask = teacher_margin
            .greater(&eps_arr)
            .as_dtype(Dtype::Float32.as_i32());

        // Hinge: relu(margin - student_diff)
        let violation = teacher_margin.subtract(&student_diff);
        let zero = Array::from_f32(0.0);
        let hinge = ops::maximum(&violation, &zero);

        // Masked mean over pairs → per-token scalar
        let masked = hinge.multiply(&valid_mask);
        let pair_sum = masked.sum_axes(&[-1, -2], false); // [N]
        let pair_count = valid_mask.sum_axes(&[-1, -2], false);
        let safe_count = ops::maximum(&pair_count, &Array::from_f32(1.0));
        let per_token = pair_sum.divide(&safe_count);

        reduce_per_token(&per_token, weights)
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
