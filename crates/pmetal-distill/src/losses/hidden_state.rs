//! Hidden state alignment losses for knowledge distillation.
//!
//! These losses enable distilling knowledge from intermediate layers,
//! not just the final logits. This can improve student model quality
//! by ensuring internal representations align with the teacher.

use super::reduce_per_token;
use crate::{HiddenStateLossType, Result};
use pmetal_runtime::compat::{Array, Dtype, Param};

/// Hidden state alignment loss.
///
/// Aligns hidden states between teacher and student layers.
/// Supports MSE, cosine similarity, and L1 losses.
pub struct HiddenStateLoss {
    /// Type of loss to use.
    loss_type: HiddenStateLossType,
    /// Optional trainable projection matrix for dimension mismatch.
    projection: Option<Param<Array>>,
}

impl HiddenStateLoss {
    /// Create a new hidden state loss.
    pub fn new(loss_type: HiddenStateLossType) -> Self {
        Self {
            loss_type,
            projection: None,
        }
    }

    /// Create MSE hidden state loss.
    pub fn mse() -> Self {
        Self::new(HiddenStateLossType::Mse)
    }

    /// Create cosine similarity hidden state loss.
    pub fn cosine() -> Self {
        Self::new(HiddenStateLossType::Cosine)
    }

    /// Create L1 hidden state loss.
    pub fn l1() -> Self {
        Self::new(HiddenStateLossType::L1)
    }

    /// Set projection matrix for dimension mismatch.
    ///
    /// If teacher and student have different hidden dimensions,
    /// use a learned projection to align them.
    pub fn with_projection(mut self, projection: Array) -> Self {
        self.projection = Some(Param::new(projection));
        self
    }

    /// Set the projection matrix directly as a trainable [`Param<Array>`].
    pub fn with_projection_param(mut self, projection: Param<Array>) -> Self {
        self.projection = Some(projection);
        self
    }

    /// Borrow the trainable projection parameter, if configured.
    pub fn projection(&self) -> Option<&Param<Array>> {
        self.projection.as_ref()
    }

    /// Mutably borrow the trainable projection parameter, if configured.
    pub fn projection_mut(&mut self) -> Option<&mut Param<Array>> {
        self.projection.as_mut()
    }

    /// Replace or clear the projection matrix.
    pub fn set_projection(&mut self, projection: Option<Array>) {
        self.projection = projection.map(Param::new);
    }

    /// Compute alignment loss between teacher and student hidden states.
    ///
    /// # Arguments
    /// * `teacher_hidden` - Hidden states from teacher [batch, seq, hidden_teacher]
    /// * `student_hidden` - Hidden states from student [batch, seq, hidden_student]
    pub fn compute(&self, teacher_hidden: &Array, student_hidden: &Array) -> Result<Array> {
        self.compute_with_mask(teacher_hidden, student_hidden, None)
    }

    /// [`compute`](Self::compute) averaged over the tokens a mask keeps.
    ///
    /// `mask` holds one weight per token (`[batch, seq]`, 1 = keep, 0 = a
    /// padded or prompt position). The loss is taken per token (the mean over
    /// the hidden axis for MSE and L1, `1 - cosine` for cosine) and reduced as
    /// `sum(loss * w) / sum(w)`, so masked positions contribute neither loss
    /// nor gradient. Without a mask every token counts equally.
    ///
    /// The teacher side is a constant: its gradient is stopped. The reduction
    /// runs in f32 whatever the dtype of the hidden states.
    pub fn compute_with_mask(
        &self,
        teacher_hidden: &Array,
        student_hidden: &Array,
        mask: Option<&Array>,
    ) -> Result<Array> {
        let t_shape = teacher_hidden.shape();
        let s_shape = student_hidden.shape();
        if t_shape.is_empty()
            || t_shape.len() != s_shape.len()
            || t_shape[..t_shape.len() - 1] != s_shape[..s_shape.len() - 1]
        {
            return Err(crate::DistillError::ShapeMismatch {
                teacher: t_shape.to_vec(),
                student: s_shape.to_vec(),
            });
        }
        // Apply projection if dimensions don't match
        let student_aligned = if let Some(proj) = &self.projection {
            let proj = &proj.value;
            if proj.ndim() != 2 {
                return Err(crate::DistillError::InvalidConfig(format!(
                    "hidden-state projection must be 2D [hidden_student, hidden_teacher], got {:?}",
                    proj.shape()
                )));
            }
            let s_last = student_hidden.dim(-1);
            let t_last = teacher_hidden.dim(-1);
            let p_first = proj.dim(-2);
            let p_last = proj.dim(-1);
            if s_last != p_first || p_last != t_last {
                return Err(crate::DistillError::InvalidConfig(format!(
                    "hidden-state projection shape mismatch: student.dim(-1) = {s_last}, \
                     projection.dim(-2) = {p_first}, projection.dim(-1) = {p_last}, \
                     teacher.dim(-1) = {t_last}; projection must be [hidden_student, hidden_teacher]"
                )));
            }
            student_hidden.matmul(proj)
        } else {
            // Without a projection the shapes must already align on the
            // hidden axis; otherwise the loss would fail with a
            // shape-broadcast error.
            let t_last = teacher_hidden.dim(-1);
            let s_last = student_hidden.dim(-1);
            if t_last != s_last {
                return Err(crate::DistillError::InvalidConfig(format!(
                    "hidden-state alignment requires matching last dim or a projection: \
                     teacher.dim(-1) = {}, student.dim(-1) = {}",
                    t_last, s_last
                )));
            }
            student_hidden.clone()
        };

        let f32_ = Dtype::Float32.as_i32();
        let teacher = teacher_hidden.stop_gradient().as_dtype(f32_);
        let student = student_aligned.as_dtype(f32_);

        let per_token = match self.loss_type {
            HiddenStateLossType::Mse => {
                let diff = student.subtract(&teacher);
                diff.multiply(&diff).mean_axes(&[-1], false)
            }
            HiddenStateLossType::Cosine => cosine_distance(&teacher, &student),
            HiddenStateLossType::L1 => student.subtract(&teacher).abs_val().mean_axes(&[-1], false),
        };
        reduce_per_token(&per_token, mask)
    }

    /// Get the name of this loss.
    pub fn name(&self) -> &'static str {
        match self.loss_type {
            HiddenStateLossType::Mse => "hidden_mse",
            HiddenStateLossType::Cosine => "hidden_cosine",
            HiddenStateLossType::L1 => "hidden_l1",
        }
    }
}

/// The weighted mean of `pair_loss` over the mapped `(teacher, student)` layer
/// pairs, times `global_weight`; zero for an empty mapping.
///
/// A pair that names a layer the model did not return is a
/// [`LayerMapping`](crate::DistillError::LayerMapping) error: a mapping that
/// silently trains on fewer layers than configured is a misconfiguration, not
/// a degraded mode.
pub(crate) fn mean_over_layer_pairs(
    mapping: &[(usize, usize)],
    weights: &[f32],
    global_weight: f32,
    teacher_layers: &[Array],
    student_layers: &[Array],
    mut pair_loss: impl FnMut(&Array, &Array) -> Result<Array>,
) -> Result<Array> {
    if mapping.is_empty() {
        return Ok(Array::from_f32(0.0));
    }

    let mut total_loss = Array::from_f32(0.0);
    let mut weight_total = 0.0_f32;
    for ((teacher_idx, student_idx), &w) in mapping.iter().zip(weights) {
        let (Some(teacher), Some(student)) = (
            teacher_layers.get(*teacher_idx),
            student_layers.get(*student_idx),
        ) else {
            return Err(crate::DistillError::LayerMapping(format!(
                "layer pair (teacher {teacher_idx}, student {student_idx}) is out of range: \
                 the teacher returned {} layers and the student {}",
                teacher_layers.len(),
                student_layers.len()
            )));
        };
        let loss = pair_loss(teacher, student)?;
        total_loss = total_loss.add(&loss.multiply(&Array::from_f32(w)));
        weight_total += w;
    }

    if weight_total > 0.0 {
        let avg = total_loss.divide(&Array::from_f32(weight_total));
        Ok(avg.multiply(&Array::from_f32(global_weight)))
    } else {
        Ok(Array::from_f32(0.0))
    }
}

/// `1 - cos(t, s)` along the last axis.
///
/// Each norm is `sqrt(|x|² + ε)` rather than `|x|`: the derivative of a bare
/// square root is infinite at zero, and its product with a zero vector is NaN,
/// so a zero hidden vector (a padded position, a layer that outputs nothing)
/// would poison the whole gradient. With `ε`, a zero vector has cosine 0 and a
/// zero gradient.
fn cosine_distance(teacher: &Array, student: &Array) -> Array {
    const EPS: f32 = 1e-12;
    let eps = Array::from_f32(EPS);
    let dot = teacher.multiply(student).sum_axes(&[-1], false);
    let t_norm = teacher.square().sum_axes(&[-1], false).add(&eps).sqrt();
    let s_norm = student.square().sum_axes(&[-1], false).add(&eps).sqrt();
    Array::from_f32(1.0).subtract(&dot.divide(&t_norm.multiply(&s_norm)))
}

/// Configuration for multi-layer hidden state distillation.
pub struct LayerDistillation {
    /// Mapping from teacher layer to student layer.
    layer_mapping: Vec<(usize, usize)>,
    /// Loss function for each layer pair.
    loss: HiddenStateLoss,
    /// Relative per-layer weights (must be the same length as `layer_mapping`).
    /// These are normalized internally: the final loss is a weighted average over
    /// in-bounds pairs multiplied by `global_weight`.
    weights: Vec<f32>,
    /// Global scalar applied after the weighted average.
    global_weight: f32,
}

impl LayerDistillation {
    /// Create a new layer distillation config with a uniform weight for all pairs.
    ///
    /// The `weight` argument is a global multiplier applied to the mean loss
    /// across all layer pairs (backwards-compatible with the original API).
    pub fn new(layer_mapping: Vec<(usize, usize)>, loss: HiddenStateLoss, weight: f32) -> Self {
        let n = layer_mapping.len();
        Self {
            weights: vec![1.0; n],
            layer_mapping,
            loss,
            global_weight: weight,
        }
    }

    /// Create a layer distillation config with per-layer relative weights.
    ///
    /// Each pair's contribution is `weight[i] * loss[i]` divided by the sum of
    /// the in-bounds weights. The result is further scaled by `global_weight`.
    /// `weights` must have the same length as `layer_mapping`.
    pub fn new_with_weights(
        layer_mapping: Vec<(usize, usize)>,
        loss: HiddenStateLoss,
        weights: Vec<f32>,
        global_weight: f32,
    ) -> Self {
        assert_eq!(
            layer_mapping.len(),
            weights.len(),
            "layer_mapping and weights must have the same length"
        );
        Self {
            layer_mapping,
            loss,
            weights,
            global_weight,
        }
    }

    /// Create a linear layer mapping (evenly distributed).
    ///
    /// Maps student layers to corresponding teacher layers proportionally.
    pub fn linear_mapping(teacher_layers: usize, student_layers: usize) -> Vec<(usize, usize)> {
        (0..student_layers)
            .map(|s| {
                let t = (s * teacher_layers) / student_layers;
                (t, s)
            })
            .collect()
    }

    /// Create a skip layer mapping (every Nth teacher layer).
    pub fn skip_mapping(
        teacher_layers: usize,
        student_layers: usize,
        skip: usize,
    ) -> Vec<(usize, usize)> {
        (0..student_layers)
            .filter_map(|s| {
                let t = s * skip;
                if t < teacher_layers {
                    Some((t, s))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Compute total hidden state loss across all layer pairs.
    ///
    /// Each pair is weighted by its corresponding entry in `self.weights`.
    /// The result is the weighted mean of the pairs' losses times the global
    /// weight.
    ///
    /// A pair that names a layer the model did not return is an error: a
    /// mapping that silently trains on fewer layers than configured is a
    /// misconfiguration, not a degraded mode.
    pub fn compute(&self, teacher_hiddens: &[Array], student_hiddens: &[Array]) -> Result<Array> {
        self.compute_with_mask(teacher_hiddens, student_hiddens, None)
    }

    /// [`compute`](Self::compute) with a per-token mask (`[batch, seq]`, 1 =
    /// keep) applied to every layer pair; see
    /// [`HiddenStateLoss::compute_with_mask`].
    pub fn compute_with_mask(
        &self,
        teacher_hiddens: &[Array],
        student_hiddens: &[Array],
        mask: Option<&Array>,
    ) -> Result<Array> {
        mean_over_layer_pairs(
            &self.layer_mapping,
            &self.weights,
            self.global_weight,
            teacher_hiddens,
            student_hiddens,
            |teacher, student| self.loss.compute_with_mask(teacher, student, mask),
        )
    }

    /// Get the layer mapping.
    pub fn mapping(&self) -> &[(usize, usize)] {
        &self.layer_mapping
    }

    /// Get the per-layer relative weights.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Get the global weight multiplier.
    pub fn global_weight(&self) -> f32 {
        self.global_weight
    }
}

impl super::DistillLoss for HiddenStateLoss {
    fn weighted_loss(
        &self,
        teacher: &Array,
        student: &Array,
        _temperature: f32,
        weights: Option<&Array>,
    ) -> Result<Array> {
        self.compute_with_mask(teacher, student, weights)
    }

    /// Hidden states are not softened by a temperature.
    fn temperature_scale(&self, _temperature: f32) -> f32 {
        1.0
    }

    fn name(&self) -> &'static str {
        HiddenStateLoss::name(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial]
    fn test_mse_hidden_loss() {
        let teacher = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 2, 2]);
        let student = Array::from_f32_slice(&[2.0_f32, 3.0, 4.0, 5.0], &[1, 2, 2]);

        let loss = HiddenStateLoss::mse();
        let result = loss.compute(&teacher, &student).unwrap();
        let value: f32 = result.item();

        // Each element differs by 1, MSE = 1
        assert!(
            (value - 1.0).abs() < 1e-4,
            "MSE should be 1.0, got {}",
            value
        );
    }

    #[test]
    #[serial]
    fn test_cosine_identical_vectors() {
        let hidden = Array::from_f32_slice(&[1.0_f32, 0.0, 0.0, 1.0], &[1, 2, 2]);

        let loss = HiddenStateLoss::cosine();
        let result = loss.compute(&hidden, &hidden).unwrap();
        let value: f32 = result.item();

        // Cosine loss of identical vectors should be 0 (cosine sim = 1)
        assert!(
            value.abs() < 1e-4,
            "Cosine loss of identical vectors should be ~0, got {}",
            value
        );
    }

    #[test]
    #[serial]
    fn test_cosine_orthogonal_vectors() {
        // Orthogonal vectors: [1, 0] and [0, 1]
        let teacher = Array::from_f32_slice(&[1.0_f32, 0.0], &[1, 1, 2]);
        let student = Array::from_f32_slice(&[0.0_f32, 1.0], &[1, 1, 2]);

        let loss = HiddenStateLoss::cosine();
        let result = loss.compute(&teacher, &student).unwrap();
        let value: f32 = result.item();

        // Cosine loss of orthogonal vectors should be 1 (cosine sim = 0)
        assert!(
            (value - 1.0).abs() < 1e-4,
            "Cosine loss of orthogonal vectors should be ~1, got {}",
            value
        );
    }

    #[test]
    #[serial]
    fn test_l1_hidden_loss() {
        let teacher = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 2, 2]);
        let student = Array::from_f32_slice(&[2.0_f32, 3.0, 4.0, 5.0], &[1, 2, 2]);

        let loss = HiddenStateLoss::l1();
        let result = loss.compute(&teacher, &student).unwrap();
        let value: f32 = result.item();

        // Each element differs by 1, L1 = 1
        assert!(
            (value - 1.0).abs() < 1e-4,
            "L1 should be 1.0, got {}",
            value
        );
    }

    #[test]
    fn test_linear_mapping() {
        // 12 teacher layers -> 4 student layers
        let mapping = LayerDistillation::linear_mapping(12, 4);
        assert_eq!(mapping.len(), 4);
        // Should map: (0, 0), (3, 1), (6, 2), (9, 3)
        assert_eq!(mapping[0], (0, 0));
        assert_eq!(mapping[1], (3, 1));
        assert_eq!(mapping[2], (6, 2));
        assert_eq!(mapping[3], (9, 3));
    }

    #[test]
    #[serial]
    fn test_layer_distillation_compute() {
        let teacher_hiddens: Vec<Array> = (0..4)
            .map(|_| Array::from_f32_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 2, 2]))
            .collect();
        let student_hiddens: Vec<Array> = (0..2)
            .map(|_| Array::from_f32_slice(&[2.0_f32, 3.0, 4.0, 5.0], &[1, 2, 2]))
            .collect();

        let mapping = vec![(0, 0), (2, 1)]; // Map teacher 0 -> student 0, teacher 2 -> student 1
        let distill = LayerDistillation::new(mapping, HiddenStateLoss::mse(), 0.5);

        let result = distill.compute(&teacher_hiddens, &student_hiddens).unwrap();
        let value: f32 = result.item();

        // MSE = 1.0 for each pair, weight = 0.5
        assert!(
            (value - 0.5).abs() < 1e-4,
            "Weighted hidden loss should be 0.5, got {}",
            value
        );
    }

    /// Mismatched hidden dimensions without a projection must surface a
    /// descriptive `InvalidConfig` error before the matmul kernel runs.
    #[test]
    #[serial]
    fn unprojected_hidden_dim_mismatch_errors_clearly() {
        let teacher = Array::from_f32_slice(&[1.0_f32; 8], &[1, 2, 4]);
        let student = Array::from_f32_slice(&[1.0_f32; 4], &[1, 2, 2]);

        let loss = HiddenStateLoss::mse();
        let err = loss
            .compute(&teacher, &student)
            .expect_err("must reject mismatched dims with no projection");
        let msg = err.to_string();
        assert!(
            msg.contains("matching last dim or a projection"),
            "got: {msg}"
        );
        assert!(msg.contains("teacher.dim(-1) = 4"), "got: {msg}");
        assert!(msg.contains("student.dim(-1) = 2"), "got: {msg}");
    }

    /// A wrong-shape projection must error with shape numbers in the message
    /// rather than escalating to an opaque MLX matmul error.
    #[test]
    #[serial]
    fn projection_shape_mismatch_errors_clearly() {
        let teacher = Array::from_f32_slice(&[1.0_f32; 8], &[1, 2, 4]);
        let student = Array::from_f32_slice(&[1.0_f32; 4], &[1, 2, 2]);
        // student is dim 2 but projection's leading dim is 3 — a real bug shape.
        let bad_proj = Array::from_f32_slice(&[1.0_f32; 12], &[3, 4]);

        let loss = HiddenStateLoss::mse().with_projection(bad_proj);
        let err = loss
            .compute(&teacher, &student)
            .expect_err("must reject mismatched projection");
        let msg = err.to_string();
        assert!(msg.contains("projection shape mismatch"), "got: {msg}");
        assert!(msg.contains("student.dim(-1) = 2"), "got: {msg}");
        assert!(msg.contains("projection.dim(-2) = 3"), "got: {msg}");
    }

    /// A correctly-shaped projection runs the projected loss pathway, matches
    /// the analytical projected MSE, and propagates gradients to both student
    /// hidden states and the projection matrix.
    #[test]
    #[serial]
    fn correct_projection_runs_loss_pathway() {
        use pmetal_runtime::compat::nn::value_and_grad_explicit;

        let teacher = Array::from_f32_slice(&[1.0_f32; 8], &[1, 2, 4]);
        let student = Array::from_f32_slice(&[0.5_f32; 4], &[1, 2, 2]);
        // [hidden_student=2, hidden_teacher=4]; projects [0.5, 0.5] -> [0.5, 0.5, 0, 0].
        // diff against [1, 1, 1, 1] is [-0.5, -0.5, -1.0, -1.0],
        // mean squared = (0.25 + 0.25 + 1.0 + 1.0) / 4 = 0.625.
        let proj = Array::from_f32_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[2, 4]);

        let (val, grads) = value_and_grad_explicit(
            |inputs: &[Array]| {
                HiddenStateLoss::mse()
                    .with_projection(inputs[1].clone())
                    .compute(&teacher, &inputs[0])
                    .unwrap()
            },
            &[student, proj],
            &[],
        )
        .unwrap();
        val.eval();
        grads[0].eval();
        grads[1].eval();
        let value: f32 = val.item();
        assert!((value - 0.625).abs() < 1e-5, "got {value}");

        let student_grad = grads[0].clone().to_f32_vec(4).unwrap();
        let proj_grad = grads[1].clone().to_f32_vec(8).unwrap();
        assert!(
            student_grad.iter().any(|g| g.abs() > 1e-3)
                && student_grad.iter().all(|g| g.is_finite()),
            "student grad failed: {student_grad:?}"
        );
        assert!(
            proj_grad.iter().any(|g| g.abs() > 1e-3) && proj_grad.iter().all(|g| g.is_finite()),
            "projection grad failed: {proj_grad:?}"
        );
    }

    #[test]
    #[serial]
    fn test_larger_batch() {
        let batch_size = 4;
        let seq_len = 8;
        let hidden_dim = 256;

        let teacher_data: Vec<f32> = (0..(batch_size * seq_len * hidden_dim))
            .map(|i| ((i % 100) as f32 - 50.0) / 100.0)
            .collect();
        let student_data: Vec<f32> = (0..(batch_size * seq_len * hidden_dim))
            .map(|i| ((i * 7 % 100) as f32 - 50.0) / 100.0)
            .collect();

        let teacher = Array::from_f32_slice(&teacher_data, &[batch_size, seq_len, hidden_dim]);
        let student = Array::from_f32_slice(&student_data, &[batch_size, seq_len, hidden_dim]);

        let loss = HiddenStateLoss::mse();
        let value = loss.compute(&teacher, &student).unwrap().item::<f32>() as f64;
        let expected: f64 = teacher_data
            .iter()
            .zip(&student_data)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>()
            / teacher_data.len() as f64;

        assert!(
            (value - expected).abs() < 1e-5,
            "hidden MSE {value} vs host f64 {expected}"
        );
    }
}
