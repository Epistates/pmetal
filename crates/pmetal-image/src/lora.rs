//! Diffusion LoRA adapter loading and weight merging (`Diffusers` & `Kohya` `.safetensors`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::inline_array::try_load_safetensors_shard;

use crate::error::{ImageError, Result};

/// CLI / API specification of a LoRA adapter to merge at model load time.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    /// Path to a `.safetensors` LoRA weight file.
    pub path: PathBuf,
    /// Scalar multiplier applied to the adapter delta (`1.0` by default).
    pub scale: f32,
}

impl LoraSpec {
    /// Parse `"PATH"` or `"PATH:SCALE"` (splitting at the rightmost `:` if the suffix parses as `f32`).
    pub fn parse(raw: &str) -> Result<Self> {
        raw.parse()
    }
}

impl FromStr for LoraSpec {
    type Err = ImageError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ImageError::InvalidInput(
                "LoRA specification must not be empty".to_string(),
            ));
        }
        if let Some((left, right)) = trimmed.rsplit_once(':')
            && !left.is_empty()
            && let Ok(scale) = right.parse::<f32>()
        {
            if !scale.is_finite() {
                return Err(ImageError::InvalidInput(format!(
                    "LoRA scale must be finite, got '{right}'"
                )));
            }
            return Ok(Self {
                path: PathBuf::from(left),
                scale,
            });
        }
        Ok(Self {
            path: PathBuf::from(trimmed),
            scale: 1.0,
        })
    }
}

#[derive(Debug)]
struct LoraPair {
    a: Option<Array>,
    b: Option<Array>,
    alpha: Option<f32>,
}

/// Loaded LoRA delta pairs normalized to Diffusers base layer prefixes (without `.weight`).
#[derive(Debug)]
pub struct DiffusionLora {
    scale: f32,
    pairs: HashMap<String, (Array, Array, f32)>,
}

fn normalize_kohya_key(raw: &str) -> String {
    // Strip common prefixes (`transformer.`, `diffusion_model.`, `lora_unet_`, `lora_transformer_`).
    let s = raw
        .strip_prefix("transformer.")
        .or_else(|| raw.strip_prefix("diffusion_model."))
        .or_else(|| raw.strip_prefix("model.diffusion_model."))
        .unwrap_or(raw);
    if let Some(rest) = s
        .strip_prefix("lora_transformer_")
        .or_else(|| s.strip_prefix("lora_unet_"))
    {
        // Convert underscore-delimited Kohya names (including FLUX double/single
        // blocks and Kandinsky/Diffusers blocks) to dotted Diffusers paths.
        // Map `_txt_attn_` to its distinct Diffusers `add_*` / `to_add_out` names
        // BEFORE `_img_attn_` so text and image attention adapters never collide.
        let mapped = rest
            .replace("visual_transformer_blocks_", "visual_transformer_blocks.")
            .replace("single_transformer_blocks_", "single_transformer_blocks.")
            .replace("transformer_blocks_", "transformer_blocks.")
            .replace("double_blocks_", "transformer_blocks.")
            .replace("single_blocks_", "single_transformer_blocks.")
            .replace("_self_attention_", ".self_attention.")
            .replace("_feed_forward_", ".feed_forward.")
            .replace("_txt_attn_add_q_proj", ".attn.add_q_proj")
            .replace("_txt_attn_add_k_proj", ".attn.add_k_proj")
            .replace("_txt_attn_add_v_proj", ".attn.add_v_proj")
            .replace("_txt_attn_to_add_out", ".attn.to_add_out")
            .replace("_txt_attn_to_out.0", ".attn.to_add_out")
            .replace("_txt_attn_to_out_0", ".attn.to_add_out")
            .replace("_txt_attn_to_q", ".attn.add_q_proj")
            .replace("_txt_attn_to_k", ".attn.add_k_proj")
            .replace("_txt_attn_to_v", ".attn.add_v_proj")
            .replace("_txt_attn_q_proj", ".attn.add_q_proj")
            .replace("_txt_attn_k_proj", ".attn.add_k_proj")
            .replace("_txt_attn_v_proj", ".attn.add_v_proj")
            .replace("_txt_attn_proj", ".attn.to_add_out")
            .replace("_txt_attn_", ".attn.add_")
            .replace("_img_attn_to_out_0", ".attn.to_out.0")
            .replace("_img_attn_proj", ".attn.to_out.0")
            .replace("_img_attn_", ".attn.")
            .replace("_img_mlp_", ".ff.")
            .replace("_txt_mlp_", ".ff_context.")
            .replace("_attn_", ".attn.")
            .replace("_ff_", ".ff.")
            .replace("_linear1", ".linear1")
            .replace("_linear2", ".linear2")
            .replace("_modulation_lin", ".norm.linear");
        return mapped;
    }
    s.to_string()
}

fn read_scalar_alpha(arr: &Array) -> f32 {
    let f = if arr.dtype() == Dtype::Float32 {
        arr.clone()
    } else {
        arr.as_dtype(Dtype::Float32.as_i32())
    };
    f.eval();
    f.as_slice::<f32>().first().copied().unwrap_or(1.0)
}

impl DiffusionLora {
    /// Load a LoRA adapter from `path` with strength `scale`.
    pub fn from_file(path: &Path, scale: f32) -> Result<Self> {
        let path_str = path.to_str().ok_or_else(|| {
            ImageError::WeightLoad(format!("non-UTF-8 LoRA path: {}", path.display()))
        })?;
        let entries = try_load_safetensors_shard(path_str).map_err(|e| {
            ImageError::WeightLoad(format!("failed to read LoRA {}: {e}", path.display()))
        })?;

        let mut raw_pairs: HashMap<String, LoraPair> = HashMap::new();
        for (key, arr) in entries {
            if let Some(stem) = key
                .strip_suffix(".lora_A.weight")
                .or_else(|| key.strip_suffix(".lora_down.weight"))
                .or_else(|| key.strip_suffix(".lora_A.default.weight"))
            {
                let norm = normalize_kohya_key(stem);
                raw_pairs
                    .entry(norm)
                    .or_insert(LoraPair {
                        a: None,
                        b: None,
                        alpha: None,
                    })
                    .a = Some(arr);
            } else if let Some(stem) = key
                .strip_suffix(".lora_B.weight")
                .or_else(|| key.strip_suffix(".lora_up.weight"))
                .or_else(|| key.strip_suffix(".lora_B.default.weight"))
            {
                let norm = normalize_kohya_key(stem);
                raw_pairs
                    .entry(norm)
                    .or_insert(LoraPair {
                        a: None,
                        b: None,
                        alpha: None,
                    })
                    .b = Some(arr);
            } else if let Some(stem) = key.strip_suffix(".alpha") {
                let norm = normalize_kohya_key(stem);
                let alpha_val = read_scalar_alpha(&arr);
                raw_pairs
                    .entry(norm)
                    .or_insert(LoraPair {
                        a: None,
                        b: None,
                        alpha: None,
                    })
                    .alpha = Some(alpha_val);
            }
        }

        let mut pairs = HashMap::new();
        for (prefix, pair) in raw_pairs {
            if let (Some(a), Some(b)) = (pair.a, pair.b) {
                let rank = a.dim(0).max(1) as f32;
                let alpha = pair.alpha.unwrap_or(rank);
                let factor = (alpha / rank) * scale;
                pairs.insert(prefix, (a, b, factor));
            }
        }
        if pairs.is_empty() {
            return Err(ImageError::WeightLoad(format!(
                "no valid LoRA A/B tensor pairs found in {}",
                path.display()
            )));
        }

        Ok(Self { scale, pairs })
    }

    /// Return the configured scalar strength.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Return number of loaded adapter pairs.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether the adapter contains zero pairs.
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Merge LoRA deltas (`W += (B @ A) * (alpha / r) * scale`) into `tensors`
    /// before QKV fusion or weight quantization. Returns number of merged layers.
    pub fn apply_to_tensors(&self, tensors: &mut HashMap<String, Array>) -> Result<usize> {
        let mut applied = 0usize;
        let mut unmatched: Vec<String> = Vec::new();
        for (prefix, (a, b, factor)) in &self.pairs {
            let weight_key = format!("{prefix}.weight");
            let Some(base) = tensors.get_mut(&weight_key) else {
                unmatched.push(weight_key);
                continue;
            };
            let orig_dtype = base.dtype_raw();
            let a_f32 = if a.dtype() == Dtype::Float32 {
                a.clone()
            } else {
                a.as_dtype(Dtype::Float32.as_i32())
            };
            let b_f32 = if b.dtype() == Dtype::Float32 {
                b.clone()
            } else {
                b.as_dtype(Dtype::Float32.as_i32())
            };
            let delta = b_f32.matmul(&a_f32).multiply(&Array::from_f32(*factor));
            if delta.shape() != base.shape() {
                return Err(ImageError::WeightLoad(format!(
                    "LoRA delta shape {:?} does not match base weight '{weight_key}' shape {:?}",
                    delta.shape(),
                    base.shape()
                )));
            }
            let base_f32 = if base.dtype() == Dtype::Float32 {
                base.clone()
            } else {
                base.as_dtype(Dtype::Float32.as_i32())
            };
            let updated = base_f32.add(&delta).as_dtype(orig_dtype);
            updated.eval();
            *base = updated;
            applied += 1;
        }
        if !unmatched.is_empty() && applied > 0 {
            unmatched.sort();
            tracing::warn!(
                applied,
                skipped = unmatched.len(),
                first_skipped = ?unmatched.iter().take(5).collect::<Vec<_>>(),
                "Some diffusion LoRA layers did not match any base model tensor"
            );
        }
        Ok(applied)
    }
}

/// Load and merge multiple LoRA specs in order into a raw weight tensor map.
pub fn apply_lora_specs(tensors: &mut HashMap<String, Array>, specs: &[LoraSpec]) -> Result<usize> {
    let mut total = 0usize;
    for spec in specs {
        let lora = DiffusionLora::from_file(&spec.path, spec.scale)?;
        let merged = lora.apply_to_tensors(tensors)?;
        if merged == 0 {
            return Err(ImageError::WeightLoad(format!(
                "LoRA {} matched zero weight tensors",
                spec.path.display()
            )));
        }
        total += merged;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::InlineArray;

    #[test]
    fn lora_spec_parses_path_and_scale() {
        let s1: LoraSpec = "/tmp/my_lora.safetensors".parse().unwrap();
        assert_eq!(s1.path, PathBuf::from("/tmp/my_lora.safetensors"));
        assert!((s1.scale - 1.0).abs() < 1e-6);

        let s2: LoraSpec = "/tmp/my:dir/lora.safetensors:0.75".parse().unwrap();
        assert_eq!(s2.path, PathBuf::from("/tmp/my:dir/lora.safetensors"));
        assert!((s2.scale - 0.75).abs() < 1e-6);
    }

    #[test]
    fn diffusers_and_kohya_lora_merge_exact_delta() {
        let tmp = tempfile::tempdir().unwrap();
        let lora_path = tmp.path().join("adapter.safetensors");

        // W: [4, 3], rank 2, alpha 4.0 -> factor = (4 / 2) * 0.5 = 1.0
        let a = InlineArray::from_f32_slice(&[1.0, 0.0, 2.0, 0.0, 1.0, -1.0], &[2, 3]);
        let b = InlineArray::from_f32_slice(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0, -1.0, 0.5], &[4, 2]);
        let alpha = InlineArray::from_f32(4.0);
        let prefix = "visual_transformer_blocks.0.self_attention.to_query";
        let entries = [
            (format!("transformer.{prefix}.lora_down.weight"), &a),
            (format!("transformer.{prefix}.lora_up.weight"), &b),
            (format!("transformer.{prefix}.alpha"), &alpha),
        ];
        let refs: Vec<(&str, &InlineArray)> =
            entries.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        InlineArray::save_safetensors(lora_path.to_str().unwrap(), &refs).unwrap();

        let mut base_map = HashMap::new();
        base_map.insert(
            format!("{prefix}.weight"),
            Array::from_f32_slice(&[1.0f32; 12], &[4, 3]),
        );

        let merged = apply_lora_specs(
            &mut base_map,
            &[LoraSpec {
                path: lora_path,
                scale: 0.5,
            }],
        )
        .unwrap();
        assert_eq!(merged, 1);

        let w = base_map.get(&format!("{prefix}.weight")).unwrap();
        w.eval();
        // B @ A = [[1, 0, 2], [0, 2, -2], [1, 1, 1], [-1, 0.5, -2.5]]
        let expected = [
            2.0, 1.0, 3.0, //
            1.0, 3.0, -1.0, //
            2.0, 2.0, 2.0, //
            0.0, 1.5, -1.5,
        ];
        for (&got, &want) in w.as_slice::<f32>().iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-5, "got={got}, want={want}");
        }
    }

    #[test]
    fn kohya_flux_txt_and_img_attn_keys_do_not_collide() {
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_img_attn_to_q"),
            "transformer_blocks.0.attn.to_q"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_txt_attn_to_q"),
            "transformer_blocks.0.attn.add_q_proj"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_txt_attn_to_k"),
            "transformer_blocks.0.attn.add_k_proj"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_txt_attn_to_v"),
            "transformer_blocks.0.attn.add_v_proj"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_txt_attn_to_out_0"),
            "transformer_blocks.0.attn.to_add_out"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_txt_attn_proj"),
            "transformer_blocks.0.attn.to_add_out"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_txt_attn_add_q_proj"),
            "transformer_blocks.0.attn.add_q_proj"
        );
        assert_eq!(
            normalize_kohya_key("lora_unet_double_blocks_0_img_attn_to_out_0"),
            "transformer_blocks.0.attn.to_out.0"
        );

        let tmp = tempfile::tempdir().unwrap();
        let lora_path = tmp.path().join("flux_dual.safetensors");
        let a_img = InlineArray::from_f32_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_img = InlineArray::from_f32_slice(&[2.0, 0.0, 0.0, 2.0], &[2, 2]);
        let a_txt = InlineArray::from_f32_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_txt = InlineArray::from_f32_slice(&[-3.0, 0.0, 0.0, -3.0], &[2, 2]);
        let refs = [
            (
                "lora_unet_double_blocks_0_img_attn_to_q.lora_down.weight",
                &a_img,
            ),
            (
                "lora_unet_double_blocks_0_img_attn_to_q.lora_up.weight",
                &b_img,
            ),
            (
                "lora_unet_double_blocks_0_txt_attn_to_q.lora_down.weight",
                &a_txt,
            ),
            (
                "lora_unet_double_blocks_0_txt_attn_to_q.lora_up.weight",
                &b_txt,
            ),
        ];
        InlineArray::save_safetensors(lora_path.to_str().unwrap(), &refs).unwrap();

        let lora = DiffusionLora::from_file(&lora_path, 1.0).unwrap();
        assert_eq!(lora.len(), 2, "img_attn and txt_attn must not collide");

        let mut base = HashMap::new();
        base.insert(
            "transformer_blocks.0.attn.to_q.weight".to_string(),
            Array::zeros_f32(&[2, 2]),
        );
        base.insert(
            "transformer_blocks.0.attn.add_q_proj.weight".to_string(),
            Array::zeros_f32(&[2, 2]),
        );
        let applied = lora.apply_to_tensors(&mut base).unwrap();
        assert_eq!(applied, 2);

        let img_w = base.get("transformer_blocks.0.attn.to_q.weight").unwrap();
        let txt_w = base
            .get("transformer_blocks.0.attn.add_q_proj.weight")
            .unwrap();
        img_w.eval();
        txt_w.eval();
        assert_eq!(img_w.as_slice::<f32>(), &[2.0, 0.0, 0.0, 2.0]);
        assert_eq!(txt_w.as_slice::<f32>(), &[-3.0, 0.0, 0.0, -3.0]);
    }
}
