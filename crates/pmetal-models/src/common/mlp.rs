//! Shared gated feed-forward (SwiGLU / GeGLU) MLP building blocks.
//!
//! All dense transformer decoders that use three separate projections
//! (`gate_proj`, `up_proj`, `down_proj`) share identical `ModuleParameters` and
//! `VisitLinears` field paths. Centralising [`SwiGluMlp`] and
//! [`gated_mlp_forward`] eliminates copy-pasted MLP definitions across Llama,
//! Qwen2, Qwen3, Mistral, Cohere, Granite, and Gemma while preserving bit-exact
//! parameter names, checkpoint layouts, and LoRA targeting.

use crate::decoder_layer::MlpModule;
use crate::traits::ModelConfig;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::distributed::Group;
use pmetal_runtime::impl_module_params;
use std::sync::Arc;

/// Construct `(gate_proj, up_proj, down_proj)` linear projections for a gated MLP.
pub fn build_gated_mlp_linears(
    hidden_size: i32,
    intermediate_size: i32,
    bias: bool,
) -> Result<(nn::Linear, nn::Linear, nn::Linear), Exception> {
    let gate_proj = nn::LinearBuilder::new(hidden_size, intermediate_size)
        .bias(bias)
        .build()?;
    let up_proj = nn::LinearBuilder::new(hidden_size, intermediate_size)
        .bias(bias)
        .build()?;
    let down_proj = nn::LinearBuilder::new(intermediate_size, hidden_size)
        .bias(bias)
        .build()?;
    Ok((gate_proj, up_proj, down_proj))
}

/// Forward pass for a gated MLP: `down_proj(act(gate_proj(x)) * up_proj(x))`.
#[inline]
pub fn gated_mlp_forward(
    gate_proj: &mut nn::Linear,
    up_proj: &mut nn::Linear,
    down_proj: &mut nn::Linear,
    x: &Array,
    act: impl FnOnce(&Array) -> Array,
) -> Result<Array, Exception> {
    let gate = Module::forward(gate_proj, x)?;
    let up = Module::forward(up_proj, x)?;
    let activated = act(&gate).multiply(&up);
    Module::forward(down_proj, &activated)
}

/// Standard bias-free (or optional-bias) SwiGLU MLP:
/// `down_proj(silu(gate_proj(x)) * up_proj(x))`.
///
/// Re-exported under architecture-specific aliases (`LlamaMLP`, `Qwen2MLP`,
/// `Qwen3MLP`, `MistralMLP`) so all public names and parameter paths
/// (`*.mlp.{gate_proj,up_proj,down_proj}`) remain identical.
#[derive(Debug, Clone)]
pub struct SwiGluMlp {
    /// Gate projection `[intermediate_size, hidden_size]`.
    pub gate_proj: nn::Linear,
    /// Up projection `[intermediate_size, hidden_size]`.
    pub up_proj: nn::Linear,
    /// Down projection `[hidden_size, intermediate_size]`.
    pub down_proj: nn::Linear,
}
impl_module_params!(SwiGluMlp; gate_proj, up_proj, down_proj);

impl SwiGluMlp {
    /// Construct a bias-free SwiGLU MLP from any [`ModelConfig`].
    pub fn new(config: &impl ModelConfig) -> Result<Self, Exception> {
        Self::new_dims(config.hidden_size(), config.intermediate_size(), false)
    }

    /// Construct a SwiGLU MLP from explicit dimensions and bias flag.
    pub fn new_dims(
        hidden_size: i32,
        intermediate_size: i32,
        bias: bool,
    ) -> Result<Self, Exception> {
        let (gate_proj, up_proj, down_proj) =
            build_gated_mlp_linears(hidden_size, intermediate_size, bias)?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Construct with 1-element placeholder weights to be replaced by a loader.
    pub fn new_for_loading() -> Self {
        let placeholder = || nn::Linear::placeholder();
        Self {
            gate_proj: placeholder(),
            up_proj: placeholder(),
            down_proj: placeholder(),
        }
    }

    /// Forward pass: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        gated_mlp_forward(
            &mut self.gate_proj,
            &mut self.up_proj,
            &mut self.down_proj,
            x,
            nn::silu,
        )
    }

    /// Validate read-only that `gate_proj`, `up_proj`, and `down_proj` can shard cleanly.
    pub fn validate_shard_for_tensor_parallel(
        &self,
        rank: i32,
        world_size: i32,
    ) -> Result<(), Exception> {
        self.gate_proj.validate_shard_column(rank, world_size)?;
        self.up_proj.validate_shard_column(rank, world_size)?;
        self.down_proj.validate_shard_row(rank, world_size)?;
        Ok(())
    }

    /// Shard `gate_proj` and `up_proj` column-wise and `down_proj` row-wise
    /// across tensor-parallel `group` (Megatron-style all-reduce on `down_proj`).
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<(), Exception> {
        self.gate_proj.shard_column(group.clone())?;
        self.up_proj.shard_column(group.clone())?;
        self.down_proj.shard_row(group)?;
        Ok(())
    }
}

impl MlpModule for SwiGluMlp {
    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        SwiGluMlp::forward(self, x)
    }
}

impl Module<Array> for SwiGluMlp {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: Array) -> Result<Self::Output, Self::Error> {
        SwiGluMlp::forward(self, &x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.gate_proj.set_adapter_training(mode);
        self.up_proj.set_adapter_training(mode);
        self.down_proj.set_adapter_training(mode);
    }
}

/// Declarative builder for [`SwiGluMlp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwiGluMlpBuilder {
    hidden_size: i32,
    intermediate_size: i32,
    bias: bool,
}

impl SwiGluMlpBuilder {
    /// Start a bias-free SwiGLU MLP builder with explicit dimensions.
    pub const fn new(hidden_size: i32, intermediate_size: i32) -> Self {
        Self {
            hidden_size,
            intermediate_size,
            bias: false,
        }
    }

    /// Enable or disable additive biases on `gate_proj`, `up_proj`, and `down_proj`.
    #[must_use]
    pub const fn bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    /// Build the [`SwiGluMlp`] module.
    pub fn build(self) -> Result<SwiGluMlp, Exception> {
        SwiGluMlp::new_dims(self.hidden_size, self.intermediate_size, self.bias)
    }
}

/// Construct a bias-free [`SwiGluMlp`] from explicit `(hidden_size, intermediate_size)`.
#[inline]
pub fn build_swiglu_mlp(hidden_size: i32, intermediate_size: i32) -> Result<SwiGluMlp, Exception> {
    SwiGluMlpBuilder::new(hidden_size, intermediate_size).build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};

    #[test]
    #[serial_test::serial]
    fn swiglu_mlp_builder_matches_manual_forward_and_preserves_keys() {
        random::seed(23);
        let mut mlp = SwiGluMlpBuilder::new(16, 32).build().unwrap();
        let keys: Vec<String> = mlp.flatten_params().keys().map(|k| k.to_string()).collect();
        assert_eq!(
            keys,
            vec!["down_proj.weight", "gate_proj.weight", "up_proj.weight"]
        );

        let x = random::uniform_range(-0.5, 0.5, &[2, 3, 16], Dtype::Float32);
        let out = mlp.forward(&x).unwrap();
        let expected_gate = nn::silu(&mlp.gate_proj.forward(&x));
        let expected_up = mlp.up_proj.forward(&x);
        let expected = mlp.down_proj.forward(&expected_gate.multiply(&expected_up));
        out.eval();
        expected.eval();
        assert_eq!(out.shape(), &[2, 3, 16]);
        let diff = out.subtract(&expected).abs().max(None).item_f32();
        assert!(diff < 1e-6, "SwiGluMlp forward mismatch: {diff}");
    }
}
