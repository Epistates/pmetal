//! Block Attention Residuals (`BlockAttnRes`) for `moonshotai/Kimi-K3`.
//!
//! Uses the exact checkpoint parameter names:
//! - Per layer: `self_attention_res_norm`, `self_attention_res_proj`,
//!   `mlp_res_norm`, `mlp_res_proj`
//! - Final trunk readout: `output_attn_res_norm`, `output_attn_res_proj`
//!
//! Maintains `completed_blocks: Vec<Array>` and `partial_block: Array`. Before
//! each sublayer, depth-wise RMSNorm + linear score + softmax attends over
//! `[completed_blocks..., partial_block]` (omitting an empty reset partial
//! right after a block commit boundary so softmax is never diluted by zeros).

use pmetal_runtime::compat::{Array, Dtype, Exception, nn, ops};

/// Running residual block state across decoder layers for Block AttnRes.
#[derive(Debug, Clone)]
pub struct BlockAttnResState {
    pub completed_blocks: Vec<Array>,
    pub partial_block: Array,
    pub has_partial: bool,
    pub block_size: usize,
}

impl BlockAttnResState {
    /// Initialize from the input token embeddings `[B, T, H]`.
    pub fn new(initial_hidden: Array, block_size: usize) -> Self {
        Self {
            completed_blocks: Vec::new(),
            partial_block: initial_hidden,
            has_partial: true,
            block_size: block_size.max(1),
        }
    }

    /// Attend depth-wise over `[completed_blocks..., partial_block]` using
    /// `norm` and `proj` (`hidden -> 1`).
    pub fn attend(&self, norm: &nn::RmsNorm, proj: &nn::Linear) -> Result<Array, Exception> {
        let mut sources: Vec<&Array> = self.completed_blocks.iter().collect();
        if self.has_partial || sources.is_empty() {
            sources.push(&self.partial_block);
        }
        if sources.len() == 1 {
            return Ok(sources[0].clone());
        }
        let dtype = self.partial_block.dtype_raw();
        let stacked = ops::stack_axis(
            &sources.into_iter().cloned().collect::<Vec<_>>(),
            0,
        ); // [N, B, T, H]
        let keys = norm.forward(&stacked);
        let logits = proj
            .forward(&keys)
            .cast(Dtype::Float32)
            .squeeze_axes(&[-1]); // [N, B, T]
        let weights = ops::softmax_axis(&logits, 0).reshape(&[
            stacked.dim(0),
            stacked.dim(1),
            stacked.dim(2),
            1,
        ]);
        let mixed = weights
            .multiply(&stacked.cast(Dtype::Float32))
            .sum_axis(0, false);
        Ok(mixed.as_dtype(dtype))
    }

    /// Accumulate a sublayer delta into the active `partial_block`.
    pub fn add_delta(&mut self, delta: &Array) {
        if self.has_partial {
            self.partial_block = self.partial_block.add(delta);
        } else {
            self.partial_block = delta.clone();
            self.has_partial = true;
        }
    }

    /// Commit `partial_block` into `completed_blocks` at every `block_size`
    /// layer boundary.
    pub fn maybe_commit(&mut self, layer_idx: usize) {
        if (layer_idx + 1).is_multiple_of(self.block_size) && self.has_partial {
            self.completed_blocks.push(self.partial_block.clone());
            self.partial_block =
                ops::zeros_dtype(self.partial_block.shape(), self.partial_block.dtype());
            self.has_partial = false;
        }
    }
}
