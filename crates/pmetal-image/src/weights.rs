//! Shared safetensors, FP8, GGUF, and pre-quantized MLX weight loading/saving helpers.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use pmetal_runtime::compat::layers::LinearQuant;
use pmetal_runtime::compat::nn::Linear;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::try_load_safetensors_shard;
use pmetal_runtime::native_loader::dequantize_fp8_e4m3_scaled_weight;
use pmetal_runtime::native_weight::QuantParams;
use pmetal_runtime::{InlineArray, QuantizedMode};
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};
use crate::gguf::load_gguf_tensors;

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Optional metadata saved in `transformer/config.json` by [`crate::KandinskyImageSrPipeline::save_quantized`]
/// so pre-quantized weights load directly without reading BF16.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedQuantConfig {
    /// Quantization bit width (`4` or `8`).
    pub bits: i32,
    /// Group size (`64` for affine Q8/Q4, `32` for MXFP4, `16` for NVFP4).
    pub group_size: i32,
    /// Packing mode (`"affine"`, `"mxfp4"`, `"nvfp4"`).
    pub mode: String,
    /// Whether `to_query` / `to_key` / `to_value` were fused into `to_qkv`.
    #[serde(default)]
    pub fused_qkv: bool,
}

impl SavedQuantConfig {
    /// Convert into runtime [`QuantParams`].
    pub fn to_quant_params(&self) -> Result<QuantParams> {
        let mode = match self.mode.to_ascii_lowercase().as_str() {
            "affine" => QuantizedMode::Affine,
            "mxfp4" => QuantizedMode::Mxfp4,
            "nvfp4" => QuantizedMode::Nvfp4,
            other => {
                return Err(ImageError::InvalidConfig(format!(
                    "unsupported saved quantization mode '{other}'"
                )));
            }
        };
        Ok(QuantParams {
            bits: self.bits,
            group_size: self.group_size,
            mode,
        })
    }
}

/// Resolve single or sharded `.safetensors` files under a component directory.
pub fn resolve_safetensors_files(component_dir: &Path) -> Result<Vec<PathBuf>> {
    for index_name in [
        "diffusion_pytorch_model.safetensors.index.json",
        "model.safetensors.index.json",
    ] {
        let index_path = component_dir.join(index_name);
        if index_path.is_file() {
            let index: SafetensorsIndex =
                serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
            let unique: BTreeSet<&str> = index.weight_map.values().map(String::as_str).collect();
            if unique.is_empty() {
                return Err(ImageError::WeightLoad(format!(
                    "index {} has an empty weight_map",
                    index_path.display()
                )));
            }
            return Ok(unique
                .into_iter()
                .map(|name| component_dir.join(name))
                .collect());
        }
    }

    for single_name in ["diffusion_pytorch_model.safetensors", "model.safetensors"] {
        let single = component_dir.join(single_name);
        if single.is_file() {
            return Ok(vec![single]);
        }
    }

    let mut found = Vec::new();
    for entry in std::fs::read_dir(component_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            found.push(path);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(ImageError::WeightLoad(format!(
            "no safetensors files found in {}",
            component_dir.display()
        )));
    }
    Ok(found)
}

/// Auto-detect a single `.gguf` file in `component_dir` if no safetensors files are present.
pub fn find_gguf_file(component_dir: &Path) -> Result<Option<PathBuf>> {
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(component_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("gguf") {
            ggufs.push(path);
        }
    }
    ggufs.sort();
    Ok(ggufs.into_iter().next())
}

/// Load every tensor from a Diffusers component directory (safetensors, or GGUF fallback).
pub fn load_component_tensors(
    component_dir: &Path,
    gguf_dtype: Dtype,
) -> Result<HashMap<String, Array>> {
    match resolve_safetensors_files(component_dir) {
        Ok(files) => {
            let mut tensors = HashMap::new();
            for file in files {
                let path_str = file.to_str().ok_or_else(|| {
                    ImageError::WeightLoad(format!("non-UTF-8 path: {}", file.display()))
                })?;
                let entries = try_load_safetensors_shard(path_str)
                    .map_err(|e| ImageError::WeightLoad(format!("{}: {e}", file.display())))?;
                for (name, arr) in entries {
                    let clean_name = name
                        .strip_prefix("model.diffusion_model.")
                        .or_else(|| name.strip_prefix("diffusion_model."))
                        .unwrap_or(&name)
                        .to_string();
                    if tensors.insert(clean_name.clone(), arr).is_some() {
                        return Err(ImageError::WeightLoad(format!(
                            "duplicate tensor '{clean_name}' across shards in {}",
                            component_dir.display()
                        )));
                    }
                }
            }
            Ok(tensors)
        }
        Err(orig_err) => {
            if let Some(gguf_path) = find_gguf_file(component_dir)? {
                load_gguf_tensors(&gguf_path, gguf_dtype)
            } else {
                Err(orig_err)
            }
        }
    }
}

/// Remove a required tensor from the map.
pub fn take_tensor(tensors: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    tensors
        .remove(key)
        .ok_or_else(|| ImageError::WeightLoad(format!("missing tensor '{key}'")))
}

/// Remove an optional tensor from the map.
pub fn take_opt_tensor(tensors: &mut HashMap<String, Array>, key: &str) -> Option<Array> {
    tensors.remove(key)
}

/// Assert exact tensor shape.
pub fn expect_shape(arr: &Array, expected: &[i32], key: &str) -> Result<()> {
    if arr.shape() != expected {
        return Err(ImageError::WeightLoad(format!(
            "tensor '{key}' has shape {:?}, expected {:?}",
            arr.shape(),
            expected
        )));
    }
    Ok(())
}

/// Cast array to target dtype only when it differs.
pub fn cast_if_needed(arr: Array, dtype: Dtype) -> Array {
    if arr.dtype() == dtype {
        arr
    } else {
        arr.as_dtype(dtype.as_i32())
    }
}

/// Take a dense linear weight `[out_features, in_features]`, transparently
/// dequantizing FP8 (`weight_scale_inv` / `scale_weight`) if present.
pub fn take_dense_linear_weight(
    tensors: &mut HashMap<String, Array>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    target_dtype: Dtype,
) -> Result<Array> {
    let w_key = format!("{prefix}.weight");
    let raw = take_tensor(tensors, &w_key)?;
    expect_shape(&raw, &[out_features as i32, in_features as i32], &w_key)?;

    let scale_opt = take_opt_tensor(tensors, &format!("{prefix}.weight_scale_inv"))
        .or_else(|| take_opt_tensor(tensors, &format!("{prefix}.scale_weight")));
    if let Some(scale_inv) = scale_opt {
        let deq = dequantize_fp8_e4m3_scaled_weight(&raw, &scale_inv, target_dtype.as_i32())
            .map_err(|e| ImageError::WeightLoad(format!("FP8 dequant '{w_key}': {e}")))?;
        Ok(deq)
    } else {
        Ok(cast_if_needed(raw, target_dtype))
    }
}

/// Load a dense or pre-quantized [`Linear`] from `tensors`.
pub fn load_linear_maybe_quantized(
    tensors: &mut HashMap<String, Array>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    with_bias: bool,
    dtype: Dtype,
    saved_quant: Option<&SavedQuantConfig>,
) -> Result<Linear> {
    let b_key = format!("{prefix}.bias");
    let bias = if with_bias {
        let b = take_tensor(tensors, &b_key)?;
        expect_shape(&b, &[out_features as i32], &b_key)?;
        Some(cast_if_needed(b, dtype))
    } else if let Some(b) = take_opt_tensor(tensors, &b_key) {
        expect_shape(&b, &[out_features as i32], &b_key)?;
        Some(cast_if_needed(b, dtype))
    } else {
        None
    };

    let scales_key = format!("{prefix}.scales");
    if let (Some(qcfg), Some(scales)) = (saved_quant, take_opt_tensor(tensors, &scales_key)) {
        let params = qcfg.to_quant_params()?;
        let packed_cols = (in_features as i32 * params.bits) / 32;
        let w_key = format!("{prefix}.weight");
        let w = take_tensor(tensors, &w_key)?;
        expect_shape(&w, &[out_features as i32, packed_cols], &w_key)?;

        let biases = take_opt_tensor(tensors, &format!("{prefix}.biases"));
        let tensor_scale = take_opt_tensor(tensors, &format!("{prefix}.tensor_scale"));
        let mut linear = Linear::from_weight(w, bias);
        linear.quant = Some(LinearQuant {
            scales,
            biases,
            params,
            dtype,
            tensor_scale,
            codebook: None,
        });
        if let Some(ref b) = linear.bias.value {
            b.eval();
        }
        linear.weight.value.eval();
        if let Some(q) = &linear.quant {
            q.scales.eval();
            if let Some(qb) = &q.biases {
                qb.eval();
            }
            if let Some(ts) = &q.tensor_scale {
                ts.eval();
            }
        }
        return Ok(linear);
    }

    let weight = take_dense_linear_weight(tensors, prefix, out_features, in_features, dtype)?;
    Ok(Linear::from_weight(weight, bias))
}

/// Convert [`crate::QuantizationMode`] into optional MLX quantization parameters.
pub fn quant_params_for_mode(quant: crate::QuantizationMode) -> Option<QuantParams> {
    match quant {
        crate::QuantizationMode::None => None,
        crate::QuantizationMode::Q8 => Some(QuantParams {
            bits: 8,
            group_size: 64,
            mode: QuantizedMode::Affine,
        }),
        crate::QuantizationMode::Q4 => Some(QuantParams {
            bits: 4,
            group_size: 64,
            mode: QuantizedMode::Affine,
        }),
        crate::QuantizationMode::Mxfp4 => Some(QuantParams {
            bits: 4,
            group_size: 32,
            mode: QuantizedMode::Mxfp4,
        }),
        crate::QuantizationMode::Nvfp4 => Some(QuantParams {
            bits: 4,
            group_size: 16,
            mode: QuantizedMode::Nvfp4,
        }),
    }
}

/// Quantize a [`Linear`] in place when `quant` is non-`None` and evaluate all tensors.
pub fn maybe_quantize_linear(linear: &mut Linear, quant: crate::QuantizationMode) -> Result<()> {
    if let Some(params) = quant_params_for_mode(quant)
        && linear.quant.is_none()
    {
        linear.quantize(params)?;
    }
    linear.weight.value.eval();
    if let Some(ref b) = linear.bias.value {
        b.eval();
    }
    if let Some(ref q) = linear.quant {
        q.scales.eval();
        if let Some(ref b) = q.biases {
            b.eval();
        }
        if let Some(ref ts) = q.tensor_scale {
            ts.eval();
        }
    }
    Ok(())
}

/// Fuse three dense projections (`q`, `k`, `v`) or load a pre-fused `qkv` projection.
pub fn load_fused_qkv_linear(
    tensors: &mut HashMap<String, Array>,
    attn_prefix: &str,
    (q_name, k_name, v_name): (&str, &str, &str),
    dim: usize,
    with_bias: bool,
    dtype: Dtype,
    saved_quant: Option<&SavedQuantConfig>,
) -> Result<Linear> {
    let qkv_prefix = format!("{attn_prefix}.to_qkv");
    if tensors.contains_key(&format!("{qkv_prefix}.weight")) {
        return load_linear_maybe_quantized(
            tensors,
            &qkv_prefix,
            3 * dim,
            dim,
            with_bias,
            dtype,
            saved_quant,
        );
    }

    let q_scales_key = format!("{attn_prefix}.{q_name}.scales");
    if let Some(qcfg) = saved_quant
        && tensors.contains_key(&q_scales_key)
    {
        let params = qcfg.to_quant_params()?;
        let packed_cols = (dim as i32 * params.bits) / 32;
        let mut weights = Vec::with_capacity(3);
        let mut scales = Vec::with_capacity(3);
        let mut q_biases = Vec::with_capacity(3);
        let mut lin_biases = Vec::with_capacity(3);

        for proj in [q_name, k_name, v_name] {
            let p = format!("{attn_prefix}.{proj}");
            let w_k = format!("{p}.weight");
            let w = take_tensor(tensors, &w_k)?;
            expect_shape(&w, &[dim as i32, packed_cols], &w_k)?;
            weights.push(w);

            scales.push(take_tensor(tensors, &format!("{p}.scales"))?);
            if let Some(qb) = take_opt_tensor(tensors, &format!("{p}.biases")) {
                q_biases.push(qb);
            }

            let b_k = format!("{p}.bias");
            if with_bias {
                let b = take_tensor(tensors, &b_k)?;
                expect_shape(&b, &[dim as i32], &b_k)?;
                lin_biases.push(cast_if_needed(b, dtype));
            } else if let Some(b) = take_opt_tensor(tensors, &b_k) {
                expect_shape(&b, &[dim as i32], &b_k)?;
                lin_biases.push(cast_if_needed(b, dtype));
            }
        }

        let fused_w = ops::concatenate_owned_axis(&weights, 0);
        let fused_scales = ops::concatenate_owned_axis(&scales, 0);
        let fused_q_biases = if q_biases.len() == 3 {
            let arr = ops::concatenate_owned_axis(&q_biases, 0);
            arr.eval();
            Some(arr)
        } else {
            None
        };
        let fused_bias = if lin_biases.len() == 3 {
            let arr = ops::concatenate_owned_axis(&lin_biases, 0);
            arr.eval();
            Some(arr)
        } else {
            None
        };
        fused_w.eval();
        fused_scales.eval();

        let mut linear = Linear::from_weight(fused_w, fused_bias);
        linear.quant = Some(LinearQuant {
            scales: fused_scales,
            biases: fused_q_biases,
            params,
            dtype,
            tensor_scale: None,
            codebook: None,
        });
        return Ok(linear);
    }

    let wq =
        take_dense_linear_weight(tensors, &format!("{attn_prefix}.{q_name}"), dim, dim, dtype)?;
    let wk =
        take_dense_linear_weight(tensors, &format!("{attn_prefix}.{k_name}"), dim, dim, dtype)?;
    let wv =
        take_dense_linear_weight(tensors, &format!("{attn_prefix}.{v_name}"), dim, dim, dtype)?;
    let weight = ops::concatenate_owned_axis(&[wq, wk, wv], 0);
    weight.eval();

    let bias = if with_bias {
        let bq_k = format!("{attn_prefix}.{q_name}.bias");
        let bk_k = format!("{attn_prefix}.{k_name}.bias");
        let bv_k = format!("{attn_prefix}.{v_name}.bias");
        let bq = take_tensor(tensors, &bq_k)?;
        let bk = take_tensor(tensors, &bk_k)?;
        let bv = take_tensor(tensors, &bv_k)?;
        expect_shape(&bq, &[dim as i32], &bq_k)?;
        expect_shape(&bk, &[dim as i32], &bk_k)?;
        expect_shape(&bv, &[dim as i32], &bv_k)?;
        let b = ops::concatenate_owned_axis(
            &[
                cast_if_needed(bq, dtype),
                cast_if_needed(bk, dtype),
                cast_if_needed(bv, dtype),
            ],
            0,
        );
        b.eval();
        Some(b)
    } else {
        None
    };

    Ok(Linear::from_weight(weight, bias))
}

/// Resolve a model directory (containing `model_index.json`) and optional GGUF transformer file
/// from either a bundle directory or a `.gguf` file inside/under a bundle directory.
pub fn resolve_bundle_dir_and_gguf(
    path: &Path,
    explicit_gguf: Option<&Path>,
) -> Option<(PathBuf, Option<PathBuf>)> {
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        let parent = path.parent()?;
        if parent.join("model_index.json").is_file() {
            return Some((parent.to_path_buf(), Some(path.to_path_buf())));
        }
        if let Some(grandparent) = parent.parent()
            && grandparent.join("model_index.json").is_file()
        {
            return Some((grandparent.to_path_buf(), Some(path.to_path_buf())));
        }
        return None;
    }

    if path.is_dir() && path.join("model_index.json").is_file() {
        return Some((path.to_path_buf(), explicit_gguf.map(Path::to_path_buf)));
    }
    None
}

/// Push a `Linear`'s packed or dense tensors into `out` for safetensors serialization.
pub(crate) fn export_linear_tensors(out: &mut Vec<(String, Array)>, prefix: &str, linear: &Linear) {
    out.push((format!("{prefix}.weight"), linear.weight.value.clone()));
    if let Some(b) = &linear.bias.value {
        out.push((format!("{prefix}.bias"), b.clone()));
    }
    if let Some(q) = &linear.quant {
        out.push((format!("{prefix}.scales"), q.scales.clone()));
        if let Some(qb) = &q.biases {
            out.push((format!("{prefix}.biases"), qb.clone()));
        }
        if let Some(ts) = &q.tensor_scale {
            out.push((format!("{prefix}.tensor_scale"), ts.clone()));
        }
    }
}

/// Save tensors into a single `diffusion_pytorch_model.safetensors` inside `dir`.
pub(crate) fn save_component_safetensors(dir: &Path, tensors: &[(String, Array)]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join("diffusion_pytorch_model.safetensors");
    let path_str = path
        .to_str()
        .ok_or_else(|| ImageError::WeightLoad(format!("non-UTF-8 path: {}", path.display())))?;
    let refs: Vec<(&str, &InlineArray)> = tensors
        .iter()
        .map(|(k, v)| (k.as_str(), v as &InlineArray))
        .collect();
    InlineArray::save_safetensors(path_str, &refs)
        .map_err(|e| ImageError::WeightLoad(format!("failed to save {}: {e}", path.display())))?;
    Ok(())
}

/// Ensure no unconsumed tensors remain after model construction.
pub fn ensure_all_consumed(tensors: &HashMap<String, Array>, scope: &str) -> Result<()> {
    if tensors.is_empty() {
        return Ok(());
    }
    let mut keys: Vec<&str> = tensors.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let preview = keys.iter().take(8).copied().collect::<Vec<_>>().join(", ");
    Err(ImageError::WeightLoad(format!(
        "{scope}: {} unexpected tensor(s): {preview}{}",
        keys.len(),
        if keys.len() > 8 { ", ..." } else { "" }
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_and_load_sharded_safetensors_strips_diffusion_model_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let shard1 = dir.path().join("shard-00001-of-00002.safetensors");
        let shard2 = dir.path().join("shard-00002-of-00002.safetensors");

        let w1 = Array::from_f32_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let w2 = Array::from_f32_slice(&[0.5f32, -0.5], &[2]);
        InlineArray::save_safetensors(
            shard1.to_str().unwrap(),
            &[("model.diffusion_model.layer.weight", &w1)],
        )
        .unwrap();
        InlineArray::save_safetensors(
            shard2.to_str().unwrap(),
            &[("diffusion_model.layer.bias", &w2)],
        )
        .unwrap();

        let index = serde_json::json!({
            "weight_map": {
                "model.diffusion_model.layer.weight": "shard-00001-of-00002.safetensors",
                "diffusion_model.layer.bias": "shard-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.path()
                .join("diffusion_pytorch_model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();

        let files = resolve_safetensors_files(dir.path()).unwrap();
        assert_eq!(files.len(), 2);

        let loaded = load_component_tensors(dir.path(), Dtype::Float32).unwrap();
        assert!(loaded.contains_key("layer.weight"));
        assert!(loaded.contains_key("layer.bias"));
        assert_eq!(loaded.len(), 2);
    }

    #[test]
    fn load_fused_qkv_linear_combines_separate_projections_and_checks_leftovers() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "attn.to_q.weight".into(),
            Array::from_f32_slice(&[1.0f32, 0.0, 0.0, 1.0], &[2, 2]),
        );
        tensors.insert(
            "attn.to_k.weight".into(),
            Array::from_f32_slice(&[2.0f32, 0.0, 0.0, 2.0], &[2, 2]),
        );
        tensors.insert(
            "attn.to_v.weight".into(),
            Array::from_f32_slice(&[3.0f32, 0.0, 0.0, 3.0], &[2, 2]),
        );
        tensors.insert(
            "attn.to_q.bias".into(),
            Array::from_f32_slice(&[0.1f32, 0.2], &[2]),
        );
        tensors.insert(
            "attn.to_k.bias".into(),
            Array::from_f32_slice(&[0.3f32, 0.4], &[2]),
        );
        tensors.insert(
            "attn.to_v.bias".into(),
            Array::from_f32_slice(&[0.5f32, 0.6], &[2]),
        );

        let linear = load_fused_qkv_linear(
            &mut tensors,
            "attn",
            ("to_q", "to_k", "to_v"),
            2,
            true,
            Dtype::Float32,
            None,
        )
        .unwrap();
        assert_eq!(linear.weight.value.shape(), &[6, 2]);
        assert_eq!(linear.bias.value.as_ref().unwrap().shape(), &[6]);
        ensure_all_consumed(&tensors, "qkv").unwrap();

        tensors.insert("stray.weight".into(), Array::zeros_f32(&[1]));
        let err = ensure_all_consumed(&tensors, "qkv").unwrap_err();
        assert!(err.to_string().contains("unexpected tensor"));
    }
}
