//! Optional `CompiledFn` step helper for standard SFT / LoRA reductions.
//!
//! Wraps [`pmetal_runtime::CompiledFn`] so hot elementwise gradient-scaling and
//! running-loss update kernels can be compiled once and reused across steps
//! without rebuilding the MLX graph on every micro-batch.

use pmetal_runtime::{CompiledFn, InlineArray};

/// Reusable compiled helper for SFT / LoRA loss normalization and EMA updates.
pub struct CompiledStepOps {
    scale_grad: CompiledFn,
}

impl CompiledStepOps {
    /// Create a new compiled step helper (shapeless across parameter tensor shapes).
    pub fn new() -> Result<Self, pmetal_runtime::compat::Exception> {
        let scale_grad = CompiledFn::new(1, true, |inputs| {
            // inputs[0] = gradient tensor, inputs[1] = scalar scale factor
            vec![inputs[0].multiply(&inputs[1])]
        })?;
        Ok(Self { scale_grad })
    }

    /// Scale a gradient tensor on device using the compiled kernel.
    pub fn scale(
        &mut self,
        grad: &InlineArray,
        factor: &InlineArray,
    ) -> Result<InlineArray, pmetal_runtime::compat::Exception> {
        let mut out = self.scale_grad.call(&[grad, factor])?;
        out.pop().ok_or_else(|| {
            pmetal_runtime::compat::Exception::custom("CompiledStepOps::scale returned no output")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_step_ops_scales_gradients() {
        let mut ops = CompiledStepOps::new().unwrap();
        let g = InlineArray::from_f32_slice(&[2.0, -4.0, 6.0], &[3]);
        let s = InlineArray::from_f32(0.5);
        let mut out = ops.scale(&g, &s).unwrap();
        out.eval().unwrap();
        assert_eq!(out.to_f32_vec(3).unwrap(), vec![1.0, -2.0, 3.0]);
    }
}
