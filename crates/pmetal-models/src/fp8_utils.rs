//! Generic FP8 weight quantization utilities for all model architectures.
//!
//! This module provides architecture-agnostic FP8 quantization by traversing
//! a model's flattened parameter map and replacing every eligible linear
//! weight tensor with its `to_fp8` equivalent.
//!
//! # How it works
//!
//! `ModuleParameters::parameters_mut().flatten()` yields a
//! `HashMap<Rc<str>, &mut Array>` whose keys are dot-separated parameter paths
//! (e.g. `"model.layers.0.self_attn.q_proj.weight"`).  Any key whose final
//! component is `"weight"` and whose path is not an embedding or normalization
//! parameter is eligible for FP8 quantization.
//!
//! After quantisation the parameter arrays are stored as `uint8` (E4M3 format)
//! in-place.  Inference code that reads these parameters must call
//! `pmetal_runtime::compat::ops::from_fp8` to dequantise before computation.

use pmetal_runtime::compat::ops::{from_fp8, to_fp8};
use pmetal_runtime::compat::{Array, Dtype, Exception, ModuleParameters, ModuleParametersExt};

fn is_fp8_weight_candidate(key: &str, arr: &Array) -> bool {
    if !(key.ends_with(".weight") || key == "weight") {
        return false;
    }
    if arr.ndim() != 2 {
        return false;
    }

    // A router is read as a float matrix by its own code, not through a
    // `Linear` that would unpack it, and its argmax picks which computation
    // runs. Exclude all architecture router paths (Llama 4, Gemma 4, Granite,
    // Qwen3-Next/Qwen4-Exp shared_expert_gate, etc.).
    if crate::moe_routing::is_router_path(key) {
        return false;
    }

    let lower = key.to_ascii_lowercase();
    let excluded = [
        "embed",
        "embedding",
        "word_embeddings",
        "position_embeddings",
        "token_embedding",
        "lm_head",
        "output_head",
        "rotary",
        "norm",
        "layernorm",
        "layer_norm",
        "rmsnorm",
        "groupnorm",
        "group_norm",
    ];
    !excluded.iter().any(|needle| lower.contains(needle))
}

/// FP8 E4M3 finite representable maximum used for per-tensor scaling.
const FP8_E4M3_MAX: f32 = 448.0;

/// Quantize a weight matrix to FP8 E4M3 using a per-tensor absmax scale so
/// values outside `[-448, 448]` are preserved without saturating to Inf/NaN.
pub fn quantize_to_fp8_scaled(weight: &Array) -> Result<(Array, Array), Exception> {
    let abs_max = weight.abs().reshape(&[-1]).max_axis(0, false);
    let scale = pmetal_runtime::compat::ops::maximum(&abs_max, &Array::from_f32(1e-12))
        .divide(&Array::from_f32(FP8_E4M3_MAX));
    let scaled = weight.divide(&scale);
    let q = to_fp8(&scaled)?;
    Ok((q, scale))
}

/// Materialize an FP8-stored weight to the compute dtype expected by matmul paths.
///
/// MLX stores FP8 E4M3 tensors as `uint8` payload arrays.  Any direct matmul
/// path that bypasses `nn::Linear::forward` must call this before using a
/// quantized weight.
pub fn dequantize_fp8_weight_for_compute(weight: &Array) -> Result<Array, Exception> {
    if weight.dtype() == Dtype::Uint8 {
        from_fp8(weight, Dtype::Bfloat16)
    } else {
        Ok(weight.clone())
    }
}

/// Dequantize an FP8 weight paired with a per-tensor or block `scale` back to BF16.
pub fn dequantize_fp8_weight_scaled(weight: &Array, scale: &Array) -> Result<Array, Exception> {
    if weight.dtype() == Dtype::Uint8 {
        let dense = from_fp8(weight, Dtype::Float32)?;
        Ok(dense.multiply(scale).as_dtype(Dtype::Bfloat16.as_i32()))
    } else {
        Ok(weight.clone())
    }
}

/// Quantize every eligible linear weight parameter of `model` to FP8 (E4M3) in-place.
///
/// The function iterates the fully-flattened parameter map and replaces 2-D
/// non-embedding, non-normalization, non-`lm_head` arrays whose key ends with
/// `".weight"` (or equals `"weight"` for top-level linear modules) with its
/// `to_fp8` representation.
///
/// Callers that can carry and apply per-tensor absmax scales should prefer
/// [`quantize_model_linears_with_scales`] paired with
/// [`dequantize_fp8_weight_scaled`].
///
/// Biases, embedding tables, `lm_head`, and normalisation scale vectors are
/// left untouched.
///
/// # Errors
///
/// Returns the first `Exception` produced by `pmetal_runtime::compat::ops::to_fp8` if any
/// quantisation call fails.
pub fn quantize_model_linears<M: ModuleParameters>(model: &mut M) -> Result<(), Exception> {
    let keys_to_quantize: Vec<std::rc::Rc<str>> = {
        let flat = model.flatten_params();
        flat.iter()
            .filter(|(k, arr)| is_fp8_weight_candidate(k.as_ref(), arr))
            .map(|(k, _)| k.clone())
            .collect()
    };

    if keys_to_quantize.is_empty() {
        return Ok(());
    }

    let quantized: Vec<(std::rc::Rc<str>, pmetal_runtime::compat::Array)> = {
        let flat = model.flatten_params();
        keys_to_quantize
            .iter()
            .filter_map(|k| flat.get(k).map(|arr| (k.clone(), arr.clone())))
            .map(|(k, arr)| to_fp8(&arr).map(|q| (k, q)))
            .collect::<Result<_, _>>()?
    };

    {
        let mut flat_mut = model.flatten_params_mut();
        for (k, q) in quantized {
            let k_str: &str = k.as_ref();
            if let Some(dest) = flat_mut.get_mut(k_str) {
                **dest = q;
            }
        }
    }

    Ok(())
}

/// Quantize every eligible linear weight parameter of `model` to FP8 (E4M3)
/// in-place and return the per-tensor absmax scales keyed by parameter name.
pub fn quantize_model_linears_with_scales<M: ModuleParameters>(
    model: &mut M,
) -> Result<std::collections::HashMap<String, Array>, Exception> {
    let keys_to_quantize: Vec<std::rc::Rc<str>> = {
        let flat = model.flatten_params();
        flat.iter()
            .filter(|(k, arr)| is_fp8_weight_candidate(k.as_ref(), arr))
            .map(|(k, _)| k.clone())
            .collect()
    };

    let mut scales = std::collections::HashMap::with_capacity(keys_to_quantize.len());
    if keys_to_quantize.is_empty() {
        return Ok(scales);
    }

    let quantized: Vec<(std::rc::Rc<str>, Array, Array)> = {
        let flat = model.flatten_params();
        keys_to_quantize
            .iter()
            .filter_map(|k| flat.get(k).map(|arr| (k.clone(), arr.clone())))
            .map(|(k, arr)| {
                let (q, scale) = quantize_to_fp8_scaled(&arr)?;
                Ok::<_, Exception>((k, q, scale))
            })
            .collect::<Result<_, _>>()?
    };

    {
        let mut flat_mut = model.flatten_params_mut();
        for (k, q, scale) in quantized {
            let k_str: &str = k.as_ref();
            if let Some(dest) = flat_mut.get_mut(k_str) {
                **dest = q;
                scales.insert(k_str.to_string(), scale);
            }
        }
    }

    Ok(scales)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::nn;
    use pmetal_runtime::impl_module_params;

    #[derive(Debug)]
    struct TinyModel {
        linear: nn::Linear,
        embed_tokens: nn::Embedding,
        norm: nn::RmsNorm,
        lm_head: nn::Linear,
    }

    impl_module_params!(TinyModel; linear, embed_tokens, norm, lm_head);

    #[test]
    fn quantize_model_linears_skips_embeddings_norms_and_lm_head() {
        let mut model = TinyModel {
            linear: nn::LinearBuilder::new(4, 3).bias(false).build().unwrap(),
            embed_tokens: nn::Embedding::new(8, 4).unwrap(),
            norm: nn::RmsNorm::new(4).unwrap(),
            lm_head: nn::LinearBuilder::new(4, 8).bias(false).build().unwrap(),
        };

        let scales = quantize_model_linears_with_scales(&mut model).unwrap();

        assert_eq!(model.linear.weight.as_ref().dtype(), Dtype::Uint8);
        assert!(scales.contains_key("linear.weight"));
        assert_ne!(model.lm_head.weight.as_ref().dtype(), Dtype::Uint8);
        assert!(!scales.contains_key("lm_head.weight"));
        assert_ne!(model.embed_tokens.weight.as_ref().dtype(), Dtype::Uint8);
        assert_ne!(model.norm.weight.as_ref().dtype(), Dtype::Uint8);
    }

    #[test]
    fn scaled_fp8_roundtrip_preserves_large_magnitude_weights() {
        let raw = Array::from_slice(&[1000.0f32, -1000.0, 250.0, 0.0], &[2, 2]);
        let (q, scale) = quantize_to_fp8_scaled(&raw).unwrap();
        let back = dequantize_fp8_weight_scaled(&q, &scale).unwrap();
        back.eval();
        let vals = back.as_dtype(Dtype::Float32.as_i32());
        vals.eval();
        let s = vals.as_slice::<f32>();
        assert!((s[0] - 1000.0).abs() < 64.0, "got {}", s[0]);
        assert!((s[1] + 1000.0).abs() < 64.0, "got {}", s[1]);
        assert!((s[2] - 250.0).abs() < 32.0, "got {}", s[2]);
    }
}
