//! Memory-efficient chunked distillation losses.
//!
//! For long sequences and large vocabularies (e.g. 128K–262K tokens), casting
//! the entire `[B, S, V]` teacher and student logit tensors to `f32` and
//! materializing full `log_softmax` / `exp` intermediates at once can consume
//! 15–20 GiB of unified memory.
//!
//! The helpers here slice flattened `[N, V]` token rows into chunks of
//! `chunk_tokens` (default [`DEFAULT_CHUNK_TOKENS`]), compute each chunk's
//! divergence in `f32`, accumulate the weighted numerator and denominator on
//! device, and return the exact same scalar value and gradient as the
//! unchunked loss with `O(chunk_tokens * V)` peak temporary memory.

use pmetal_runtime::compat::{Array, Dtype, ops};

use super::{kl_from_log_probs, log_mixture, tempered_log_probs};
use crate::{DistillError, Result};

/// Default number of token positions evaluated per chunk.
pub const DEFAULT_CHUNK_TOKENS: usize = 256;

fn validate_and_flatten(
    teacher_logits: &Array,
    student_logits: &Array,
    weights: Option<&Array>,
    chunk_tokens: usize,
) -> Result<(Array, Array, Option<Array>, usize, i32)> {
    if teacher_logits.shape() != student_logits.shape() || teacher_logits.ndim() < 2 {
        return Err(DistillError::ShapeMismatch {
            teacher: teacher_logits.shape().to_vec(),
            student: student_logits.shape().to_vec(),
        });
    }
    let vocab = teacher_logits.dim(-1);
    let tokens = teacher_logits.size() / vocab as usize;
    if let Some(w) = weights
        && w.size() != tokens
    {
        return Err(DistillError::Other(format!(
            "weight tensor has {} elements but expected {tokens} (one per token)",
            w.size()
        )));
    }
    let t_flat = teacher_logits
        .stop_gradient()
        .reshape(&[tokens as i32, vocab]);
    let s_flat = student_logits.reshape(&[tokens as i32, vocab]);
    let w_flat = weights.map(|w| {
        w.reshape(&[tokens as i32])
            .as_dtype(Dtype::Float32.as_i32())
    });
    let _ = chunk_tokens;
    Ok((t_flat, s_flat, w_flat, tokens, vocab))
}

fn reduce_chunked(
    teacher_logits: &Array,
    student_logits: &Array,
    weights: Option<&Array>,
    chunk_tokens: usize,
    chunk_fn: impl Fn(&Array, &Array) -> Array,
) -> Result<Array> {
    let (t_flat, s_flat, w_flat, tokens, vocab) =
        validate_and_flatten(teacher_logits, student_logits, weights, chunk_tokens)?;
    if tokens == 0 {
        return Ok(Array::from_f32(0.0));
    }
    let step = chunk_tokens.max(1);
    let mut num = Array::from_f32(0.0);
    let mut den = Array::from_f32(0.0);

    for start in (0..tokens).step_by(step) {
        let end = (start + step).min(tokens) as i32;
        let start_i = start as i32;
        let t_chunk = t_flat.slice(&[start_i, 0], &[end, vocab]);
        let s_chunk = s_flat.slice(&[start_i, 0], &[end, vocab]);
        let per_token = chunk_fn(&t_chunk, &s_chunk);
        match &w_flat {
            Some(w) => {
                let w_chunk = w.slice(&[start_i], &[end]);
                num = num.add(&per_token.multiply(&w_chunk).sum_all());
                den = den.add(&w_chunk.sum_all());
            }
            None => {
                num = num.add(&per_token.sum_all());
            }
        }
    }

    if w_flat.is_some() {
        let safe_den = ops::maximum(&den, &Array::from_f32(1e-8));
        Ok(num.divide(&safe_den))
    } else {
        Ok(num.divide(&Array::from_f32(tokens as f32)))
    }
}

/// Chunked forward (or reverse) KL divergence `KL(P || Q)` (or `KL(Q || P)`).
pub fn chunked_kl_loss(
    teacher_logits: &Array,
    student_logits: &Array,
    temperature: f32,
    reverse: bool,
    weights: Option<&Array>,
    chunk_tokens: usize,
) -> Result<Array> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(DistillError::InvalidTemperature(temperature));
    }
    reduce_chunked(
        teacher_logits,
        student_logits,
        weights,
        chunk_tokens,
        |t, s| {
            let log_t = tempered_log_probs(t, temperature);
            let log_s = tempered_log_probs(s, temperature);
            if reverse {
                kl_from_log_probs(&log_s, &log_t)
            } else {
                kl_from_log_probs(&log_t, &log_s)
            }
        },
    )
}

/// Chunked Jensen-Shannon divergence `JSD(P || Q) = 0.5 * (KL(P || M) + KL(Q || M))`.
pub fn chunked_jsd_loss(
    teacher_logits: &Array,
    student_logits: &Array,
    temperature: f32,
    weights: Option<&Array>,
    chunk_tokens: usize,
) -> Result<Array> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(DistillError::InvalidTemperature(temperature));
    }
    reduce_chunked(
        teacher_logits,
        student_logits,
        weights,
        chunk_tokens,
        |t, s| {
            let log_t = tempered_log_probs(t, temperature);
            let log_s = tempered_log_probs(s, temperature);
            let log_m = log_mixture(&log_t, &log_s, 0.5);
            kl_from_log_probs(&log_t, &log_m)
                .add(&kl_from_log_probs(&log_s, &log_m))
                .multiply(&Array::from_f32(0.5))
        },
    )
}

/// Chunked TAID objective `KL(softmax(((1 - t)·sg(z_S) + t·z_T) / T) || softmax(z_S / T))`.
pub fn chunked_taid_loss(
    teacher_logits: &Array,
    student_logits: &Array,
    interp_t: f64,
    temperature: f32,
    weights: Option<&Array>,
    chunk_tokens: usize,
) -> Result<Array> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(DistillError::InvalidTemperature(temperature));
    }
    let f32_ = Dtype::Float32.as_i32();
    let alpha = interp_t.clamp(0.0, 1.0) as f32;
    let one_minus = 1.0 - alpha;
    reduce_chunked(
        teacher_logits,
        student_logits,
        weights,
        chunk_tokens,
        |t, s| {
            let t_f = t.stop_gradient().as_dtype(f32_);
            let s_detached = s.stop_gradient().as_dtype(f32_);
            let mixed = s_detached
                .multiply(&Array::from_f32(one_minus))
                .add(&t_f.multiply(&Array::from_f32(alpha)));
            let log_p_t = tempered_log_probs(&mixed, temperature);
            let log_q = tempered_log_probs(s, temperature);
            kl_from_log_probs(&log_p_t, &log_q)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::{DistillLoss, JensenShannonLoss, KlDivergenceLoss};
    use crate::{TaidConfig, TaidDistiller};
    use serial_test::serial;

    #[test]
    #[serial]
    fn chunked_kl_jsd_taid_match_dense_references() {
        let (b, s, v) = (2_i32, 5_i32, 16_i32);
        let t_data: Vec<f32> = (0..(b * s * v))
            .map(|i| ((i * 13) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let s_data: Vec<f32> = (0..(b * s * v))
            .map(|i| ((i * 7) % 23) as f32 * 0.12 - 1.2)
            .collect();
        let w_data: Vec<f32> = vec![1.0, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0];
        let teacher = Array::from_f32_slice(&t_data, &[b, s, v]);
        let student = Array::from_f32_slice(&s_data, &[b, s, v]);
        let weights = Array::from_f32_slice(&w_data, &[b, s]);

        let kl_ref: f32 = KlDivergenceLoss::new()
            .compute_weighted(&teacher, &student, 1.7, Some(&weights))
            .unwrap()
            .item();
        let kl_got: f32 = chunked_kl_loss(&teacher, &student, 1.7, false, Some(&weights), 3)
            .unwrap()
            .item();
        assert!((kl_ref - kl_got).abs() < 1e-5, "KL {kl_got} vs {kl_ref}");

        let rkl_ref: f32 = KlDivergenceLoss::reverse()
            .compute_weighted(&teacher, &student, 1.7, Some(&weights))
            .unwrap()
            .item();
        let rkl_got: f32 = chunked_kl_loss(&teacher, &student, 1.7, true, Some(&weights), 4)
            .unwrap()
            .item();
        assert!(
            (rkl_ref - rkl_got).abs() < 1e-5,
            "RKL {rkl_got} vs {rkl_ref}"
        );

        let jsd_ref: f32 = JensenShannonLoss::new()
            .compute_weighted(&teacher, &student, 2.0, Some(&weights))
            .unwrap()
            .item();
        let jsd_got: f32 = chunked_jsd_loss(&teacher, &student, 2.0, Some(&weights), 3)
            .unwrap()
            .item();
        assert!(
            (jsd_ref - jsd_got).abs() < 1e-5,
            "JSD {jsd_got} vs {jsd_ref}"
        );

        let taid = TaidDistiller::new(
            TaidConfig::default()
                .with_t_start(0.35)
                .with_temperature(1.5),
        )
        .unwrap();
        let taid_ref: f32 = taid
            .compute_loss(&teacher, &student, Some(&weights), None)
            .unwrap()
            .distillation
            .item();
        let taid_got: f32 = chunked_taid_loss(&teacher, &student, 0.35, 1.5, Some(&weights), 3)
            .unwrap()
            .item();
        assert!(
            (taid_ref - taid_got).abs() < 1e-5,
            "TAID {taid_got} vs {taid_ref}"
        );
    }
}
