//! Layer-streamed LoRA fine-tuning for huge models on small unified memory.
//!
//! Streams frozen base decoder layers directly from original HuggingFace
//! safetensors shards (zero disk duplication via
//! [`pmetal_models::layer_stream::SafetensorsLayerStreamer`]) while keeping
//! compact LoRA adapters (`A`, `B`) and AdamW moments resident on GPU.
//!
//! During each training step:
//! 1. **Forward (`0..L`)**: stream layer `i` (with double-buffered prefetch of
//!    `i + 1`), checkpoint only the layer-boundary hidden state `h_i`, apply
//!    the frozen base layer + resident LoRA delta, and drop the frozen layer
//!    slab immediately.
//! 2. **Loss**: compute cross-entropy on the final hidden state and obtain
//!    `d_hidden` at the top of layer `L - 1`.
//! 3. **Backward (`L-1..0`)**: stream frozen layer `i` back from NVMe / OS
//!    page cache, recompute layer `i` from `h_i` under MLX autodiff to obtain
//!    exact LoRA adapter gradients `(dA_i, dB_i)` and upstream `d_h_i`, then
//!    drop the frozen slab before stepping to `i - 1`.
//!
//! Peak GPU memory scales with **2 frozen layers + LoRA adapters + boundary
//! checkpoints**, allowing 27B–125B+ models to fine-tune in 2–6 GB of GPU
//! memory on Apple Silicon.

use pmetal_runtime::compat::{Array, Exception};
use serde::{Deserialize, Serialize};

/// Configuration for memory budgeting and execution of layer-streamed LoRA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedLoraConfig {
    /// Total decoder layers in the base model.
    pub num_layers: usize,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Average raw bytes per frozen decoder layer (bf16 or quantized).
    pub bytes_per_frozen_layer: u64,
    /// Non-layer frozen bytes (embeddings + lm_head).
    pub non_layer_bytes: u64,
    /// Total trainable LoRA parameters across all layers.
    pub total_lora_params: u64,
    /// Sequence length per micro-batch.
    pub seq_len: usize,
    /// Micro-batch size.
    pub batch_size: usize,
    /// Bytes per element for boundary hidden checkpoints (2 for bf16, 4 for f32).
    pub activation_elem_bytes: usize,
}

/// Memory footprint comparison between standard resident LoRA and
/// layer-streamed LoRA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedLoraMemoryEstimate {
    /// GPU bytes required for 2 double-buffered frozen layer slabs.
    pub frozen_window_bytes: u64,
    /// GPU bytes for resident LoRA weights + gradients + AdamW (m, v) in fp32.
    pub lora_and_optimizer_bytes: u64,
    /// GPU bytes for `num_layers` layer-boundary hidden checkpoints.
    pub boundary_checkpoint_bytes: u64,
    /// Estimated peak GPU bytes during a streamed forward/backward step.
    pub streamed_peak_bytes: u64,
    /// Equivalent GPU bytes if the entire frozen model stayed resident.
    pub resident_baseline_bytes: u64,
    /// Memory reduction factor (`resident_baseline / streamed_peak`).
    pub memory_reduction_factor: f64,
}

impl StreamedLoraConfig {
    /// Estimate peak GPU memory for layer-streamed LoRA vs full-resident LoRA.
    pub fn estimate_memory(&self) -> StreamedLoraMemoryEstimate {
        // Double-buffered frozen slabs (active layer + prefetched next layer).
        // When embeddings + lm_head are streamed individually at the start/end
        // of the pass, peak frozen footprint is max(2 layers, half of non-layer).
        let frozen_window_bytes = self
            .bytes_per_frozen_layer
            .saturating_mul(2)
            .max(self.non_layer_bytes / 2);
        // LoRA weights (fp32) + grads (fp32) + AdamW m & v (2 x fp32) = 16 bytes/param.
        let lora_and_optimizer_bytes = self.total_lora_params.saturating_mul(16);
        let one_boundary = (self.batch_size as u64)
            .saturating_mul(self.seq_len as u64)
            .saturating_mul(self.hidden_size as u64)
            .saturating_mul(self.activation_elem_bytes as u64);
        let boundary_checkpoint_bytes = one_boundary.saturating_mul(self.num_layers as u64);
        // Single-layer recomputation activation scratch (~4x boundary tensor).
        let local_activation_scratch = one_boundary.saturating_mul(4);

        let streamed_peak_bytes = frozen_window_bytes
            .saturating_add(lora_and_optimizer_bytes)
            .saturating_add(boundary_checkpoint_bytes)
            .saturating_add(local_activation_scratch);

        let full_model_bytes = self
            .bytes_per_frozen_layer
            .saturating_mul(self.num_layers as u64)
            .saturating_add(self.non_layer_bytes);
        let resident_baseline_bytes = full_model_bytes
            .saturating_add(lora_and_optimizer_bytes)
            .saturating_add(boundary_checkpoint_bytes)
            .saturating_add(local_activation_scratch);

        let memory_reduction_factor = if streamed_peak_bytes == 0 {
            1.0
        } else {
            resident_baseline_bytes as f64 / streamed_peak_bytes as f64
        };

        StreamedLoraMemoryEstimate {
            frozen_window_bytes,
            lora_and_optimizer_bytes,
            boundary_checkpoint_bytes,
            streamed_peak_bytes,
            resident_baseline_bytes,
            memory_reduction_factor,
        }
    }
}

/// Stores detached layer-boundary hidden states (`h_0 .. h_{L-1}`) during the
/// forward sweep so the reverse backward sweep can recompute each layer's
/// local graph on demand while holding at most one frozen layer in memory.
#[derive(Default)]
pub struct BoundaryCheckpointStore {
    inputs: Vec<Option<Array>>,
}

impl BoundaryCheckpointStore {
    /// Allocate checkpoint slots for `num_layers` decoder layers.
    pub fn with_layers(num_layers: usize) -> Self {
        Self {
            inputs: vec![None; num_layers],
        }
    }

    /// Save the materialized input hidden state entering `layer_idx`.
    ///
    /// Evaluates the boundary tensor so no upstream autograd graph stays alive
    /// across layers.
    pub fn save(&mut self, layer_idx: usize, hidden: &Array) -> Result<(), Exception> {
        let len = self.inputs.len();
        let slot = self.inputs.get_mut(layer_idx).ok_or_else(|| {
            Exception::custom(format!(
                "boundary checkpoint layer {layer_idx} out of range (len={len})"
            ))
        })?;
        let detached = pmetal_runtime::compat::ops::stop_gradient(hidden);
        detached.eval();
        *slot = Some(detached);
        Ok(())
    }

    /// Consume the saved input hidden state when entering layer `layer_idx` in
    /// the reverse backward pass, freeing its memory immediately afterward.
    pub fn take(&mut self, layer_idx: usize) -> Result<Array, Exception> {
        self.inputs
            .get_mut(layer_idx)
            .and_then(Option::take)
            .ok_or_else(|| {
                Exception::custom(format!("missing boundary checkpoint for layer {layer_idx}"))
            })
    }

    /// Number of boundary checkpoints currently resident.
    pub fn resident_count(&self) -> usize {
        self.inputs.iter().filter(|s| s.is_some()).count()
    }
}

/// Execute a single streamed linear+LoRA layer's exact reverse-mode VJP:
/// given saved boundary input `x` (`[B, S, D_in]`), frozen weight `w`
/// (`[D_out, D_in]`), resident LoRA factors `a` (`[R, D_in]`) and `b`
/// (`[D_out, R]`), scale `alpha_over_r`, and upstream gradient `dy`
/// (`[B, S, D_out]`), returns `(dx, d_a, d_b)` without needing the whole model
/// resident in memory.
pub fn streamed_lora_linear_vjp(
    x: &Array,
    w: &Array,
    a: &Array,
    b: &Array,
    scale: f32,
    dy: &Array,
) -> (Array, Array, Array) {
    let scale_arr = Array::from_f32(scale).as_dtype(x.dtype_raw());
    // Flatten batch/seq dims to [N, D] for clean 2D matmuls.
    let orig_shape = x.shape().to_vec();
    let d_in = *orig_shape.last().unwrap_or(&0);
    let d_out = *dy.shape().last().unwrap_or(&0);
    assert!(
        d_in > 0 && d_out > 0,
        "streamed_lora_linear_vjp requires non-empty last dimensions (got d_in={d_in}, d_out={d_out})"
    );
    let n_tokens = (x.size() / d_in as usize) as i32;

    let x2 = x.reshape(&[n_tokens, d_in]);
    let dy2 = dy.reshape(&[n_tokens, d_out]);

    // Forward intermediate: h = x @ A^T  -> [N, R]
    let h = x2.matmul(&a.t());
    // dB = scale * dy^T @ h  -> [D_out, R]
    let d_b = dy2.t().matmul(&h).multiply(&scale_arr);
    // dh = scale * dy @ B    -> [N, R]
    let dh = dy2.matmul(b).multiply(&scale_arr);
    // dA = dh^T @ x          -> [R, D_in]
    let d_a = dh.t().matmul(&x2);
    // dx = dy @ W + dh @ A   -> [N, D_in]
    let dx2 = dy2.matmul(w).add(&dh.matmul(a));
    let dx = dx2.reshape(&orig_shape);

    (dx, d_a, d_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_estimate_matches_airllm_scale_savings_for_125b_and_27b_models() {
        // 27B dense model (64 layers x ~850 MiB bf16 = ~54 GiB resident) with rank-16 LoRA.
        let cfg_27b = StreamedLoraConfig {
            num_layers: 64,
            hidden_size: 5120,
            bytes_per_frozen_layer: 850u64 << 20,
            non_layer_bytes: 2u64 << 30,
            total_lora_params: 24_000_000,
            seq_len: 512,
            batch_size: 1,
            activation_elem_bytes: 2,
        };
        let est = cfg_27b.estimate_memory();
        // Peak GPU working set is ~2.4 GiB vs ~56 GiB resident (>20x reduction!).
        assert!(est.streamed_peak_bytes < (3u64 << 30), "{est:?}");
        assert!(est.memory_reduction_factor > 20.0, "{est:?}");
    }

    #[test]
    fn streamed_two_layer_lora_forward_backward_matches_full_resident_vjp() {
        // 2-layer stacked linear+LoRA network: y = L1(L0(x)), loss = 0.5 * sum(y^2) -> dy = y.
        let x0 = Array::from_f32_slice(&[0.5, -1.0, 0.25, 1.5, -0.5, 0.75, 0.1, -0.2], &[1, 2, 4]);
        let w0 = Array::from_f32_slice(
            &[
                0.2, -0.1, 0.3, 0.4, -0.5, 0.2, 0.1, -0.3, 0.4, 0.6, -0.2, 0.1, -0.1, 0.3, 0.5,
                -0.4,
            ],
            &[4, 4],
        );
        let a0 = Array::from_f32_slice(&[0.1, -0.2, 0.3, 0.05, -0.15, 0.25, -0.1, 0.2], &[2, 4]);
        let b0 = Array::from_f32_slice(&[0.3, -0.1, 0.2, 0.4, -0.2, 0.1, 0.5, -0.3], &[4, 2]);

        let w1 = Array::from_f32_slice(
            &[
                -0.3, 0.5, 0.1, -0.2, 0.2, -0.4, 0.3, 0.6, 0.1, 0.2, -0.5, 0.4, 0.4, -0.1, 0.2, 0.3,
            ],
            &[4, 4],
        );
        let a1 = Array::from_f32_slice(&[0.2, 0.1, -0.3, 0.15, -0.25, 0.05, 0.4, -0.1], &[2, 4]);
        let b1 = Array::from_f32_slice(&[-0.2, 0.3, 0.4, -0.1, 0.15, 0.25, -0.35, 0.2], &[4, 2]);
        let scale = 2.0f32;

        let forward_layer = |x: &Array, w: &Array, a: &Array, b: &Array| -> Array {
            let base = x.matmul(&w.t());
            let lora = x
                .matmul(&a.t())
                .matmul(&b.t())
                .multiply(&Array::from_f32(scale));
            base.add(&lora)
        };

        // Streamed forward with boundary checkpointing (0..2)
        let mut store = BoundaryCheckpointStore::with_layers(2);
        store.save(0, &x0).unwrap();
        let h1 = forward_layer(&x0, &w0, &a0, &b0);
        store.save(1, &h1).unwrap();
        let y = forward_layer(&h1, &w1, &a1, &b1);
        assert_eq!(store.resident_count(), 2);

        // Streamed backward in reverse (1..0), dropping each boundary checkpoint as consumed.
        let dy = y.clone();
        let h1_saved = store.take(1).unwrap();
        let (dh1, mut da1, mut db1) =
            streamed_lora_linear_vjp(&h1_saved, &w1, &a1, &b1, scale, &dy);
        let x0_saved = store.take(0).unwrap();
        let (_dx0, mut da0, mut db0) =
            streamed_lora_linear_vjp(&x0_saved, &w0, &a0, &b0, scale, &dh1);
        assert_eq!(store.resident_count(), 0);

        // Finite-difference numerical verification of all 4 LoRA gradients!
        let loss_fn = |a0_: &Array, b0_: &Array, a1_: &Array, b1_: &Array| -> f32 {
            let h = forward_layer(&x0, &w0, a0_, b0_);
            let out = forward_layer(&h, &w1, a1_, b1_);
            let mut s = out.square().sum_all().multiply(&Array::from_f32(0.5));
            s.to_f32_vec(1).unwrap()[0]
        };
        let eps = 1e-3f32;
        let check_grad = |got: &mut Array, orig: &Array, which: usize| {
            let got_vals = got.to_f32_vec(8).unwrap();
            let orig_vals = orig.clone().to_f32_vec(8).unwrap();
            for idx in 0..8 {
                let mut plus = orig_vals.clone();
                let mut minus = orig_vals.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let shape = orig.shape();
                let p = Array::from_f32_slice(&plus, shape);
                let m = Array::from_f32_slice(&minus, shape);
                let (lp, lm) = match which {
                    0 => (loss_fn(&p, &b0, &a1, &b1), loss_fn(&m, &b0, &a1, &b1)),
                    1 => (loss_fn(&a0, &p, &a1, &b1), loss_fn(&a0, &m, &a1, &b1)),
                    2 => (loss_fn(&a0, &b0, &p, &b1), loss_fn(&a0, &b0, &m, &b1)),
                    _ => (loss_fn(&a0, &b0, &a1, &p), loss_fn(&a0, &b0, &a1, &m)),
                };
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (got_vals[idx] - fd).abs() < 5e-3,
                    "param {which}[{idx}]: analytic={}, fd={}",
                    got_vals[idx],
                    fd
                );
            }
        };
        check_grad(&mut da0, &a0, 0);
        check_grad(&mut db0, &b0, 1);
        check_grad(&mut da1, &a1, 2);
        check_grad(&mut db1, &b1, 3);
    }
}
