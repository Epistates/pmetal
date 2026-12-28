//! Shared normalization layer builders (`RmsNorm` and `LayerNorm`).
//!
//! Centralises repeated `nn::RmsNormBuilder::new(dim).eps(eps).build()?`
//! construction across decoder layers, attention Q/K norms, and final trunk
//! norms without altering parameter paths (`weight`) or runtime overhead.

use pmetal_runtime::compat::{Array, Exception, Param, nn};

/// Declarative configuration for constructing an [`nn::RmsNorm`] layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsNormConfig {
    /// Feature dimension normalized along the last axis.
    pub dims: i32,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl RmsNormConfig {
    /// Create a new [`RmsNormConfig`] with explicit dimension and epsilon.
    pub const fn new(dims: i32, eps: f32) -> Self {
        Self { dims, eps }
    }

    /// Build the [`nn::RmsNorm`] layer.
    pub fn build(self) -> Result<nn::RmsNorm, Exception> {
        build_rms_norm(self.dims, self.eps)
    }
}

/// Construct an [`nn::RmsNorm`] layer with feature width `dims` and epsilon `eps`.
#[inline]
pub fn build_rms_norm(dims: i32, eps: f32) -> Result<nn::RmsNorm, Exception> {
    nn::RmsNormBuilder::new(dims).eps(eps).build()
}

/// Construct a pair of [`nn::RmsNorm`] layers (e.g. `(input_layernorm,
/// post_attention_layernorm)` or `(q_norm, k_norm)`).
#[inline]
pub fn build_rms_norm_pair(dims: i32, eps: f32) -> Result<(nn::RmsNorm, nn::RmsNorm), Exception> {
    Ok((build_rms_norm(dims, eps)?, build_rms_norm(dims, eps)?))
}

/// Construct a 1-element placeholder [`nn::RmsNorm`] to be replaced by a weight loader.
#[inline]
pub fn placeholder_rms_norm(eps: f32) -> nn::RmsNorm {
    nn::RmsNorm {
        weight: Param::new(Array::ones_f32(&[1])),
        eps,
    }
}

/// Construct an [`nn::LayerNorm`] layer with explicit `dims`, `eps`, and `bias`.
#[inline]
pub fn build_layer_norm(dims: i32, eps: f32, bias: bool) -> Result<nn::LayerNorm, Exception> {
    nn::LayerNormBuilder::new(dims).eps(eps).bias(bias).build()
}

/// Construct a 1-element placeholder [`nn::LayerNorm`] to be replaced by a weight loader.
#[inline]
pub fn placeholder_layer_norm(eps: f32, bias: bool) -> nn::LayerNorm {
    nn::LayerNorm {
        dimensions: 1,
        weight: Param::new(Some(Array::ones_f32(&[1]))),
        bias: Param::new(bias.then(|| Array::zeros_f32(&[1]))),
        eps,
    }
}

/// Construct a 1x1 placeholder [`nn::Embedding`] to be replaced by a weight loader.
#[inline]
pub fn placeholder_embedding() -> nn::Embedding {
    nn::Embedding {
        weight: Param::new(Array::zeros_f32(&[1, 1])),
        neftune_alpha: None,
        quant: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};

    #[test]
    fn rms_norm_builder_matches_direct_builder_and_preserves_weight_key() {
        let built = RmsNormConfig::new(16, 1e-6).build().unwrap();
        let direct = nn::RmsNormBuilder::new(16).eps(1e-6).build().unwrap();

        assert_eq!(built.eps, direct.eps);
        assert_eq!(built.weight.as_ref().shape(), &[16]);
        let keys: Vec<String> = built
            .flatten_params()
            .keys()
            .map(|k| k.to_string())
            .collect();
        assert_eq!(keys, vec!["weight"]);

        let x = random::uniform_range(-1.0, 1.0, &[2, 4, 16], Dtype::Float32);
        let y_built = built.forward(&x);
        let y_direct = direct.forward(&x);
        y_built.eval();
        y_direct.eval();
        let diff = y_built.subtract(&y_direct).abs().max(None).item_f32();
        assert!(diff < 1e-6, "RmsNorm forward mismatch: {diff}");
    }

    #[test]
    fn rms_norm_pair_and_placeholder_have_expected_shapes() {
        let (a, b) = build_rms_norm_pair(8, 1e-5).unwrap();
        assert_eq!(a.weight.as_ref().shape(), &[8]);
        assert_eq!(b.weight.as_ref().shape(), &[8]);
        assert_eq!(a.eps, 1e-5);
        assert_eq!(b.eps, 1e-5);

        let ph = placeholder_rms_norm(1e-6);
        assert_eq!(ph.weight.as_ref().shape(), &[1]);
        assert_eq!(ph.eps, 1e-6);
    }
}
