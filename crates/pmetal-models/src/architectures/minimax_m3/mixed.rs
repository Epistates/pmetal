//! MiniMax's original mixed checkpoint. MXFP8 uses E8M0 block exponents.
//! NVFP4 experts store two E2M1 values per byte and a *divisor* per matrix.
use super::{MiniMaxM3ForCausalLM, canonicalize_minimax_m3_key};
use crate::loader::{self, LoadError, LoadPolicy, PackedLinear, PackedLinears};
use pmetal_runtime::{
    QuantizedMode,
    compat::{Array, ops},
    dtype,
};
use std::{collections::HashMap, path::Path};

type Tensors = HashMap<String, Array>;

pub(super) fn is_release(dir: &Path) -> Result<bool, LoadError> {
    let path = dir.join("config.json");
    if !path.exists() {
        return Ok(false);
    }
    let raw = crate::dispatcher::config_value(&std::fs::read_to_string(path)?)
        .map_err(|e| LoadError::SafeTensors(e.to_string()))?;
    let Some(q) = pmetal_runtime::native_loader::quantization_block(&raw) else {
        return Ok(false);
    };
    if q["moe_quant_format"] != "nvfp4-pack-quantized" && q["quant_method"] != "mxfp8" {
        return Ok(false);
    }
    if q["quant_method"] != "mxfp8"
        || q["weight_block_size"] != serde_json::json!([1, 32])
        || q["moe_quant_format"] != "nvfp4-pack-quantized"
        || q["group_size"] != 16
        || q["moe_quant_algo"] != "NVFP4"
    {
        return Err(LoadError::SafeTensors(
            "unsupported MiniMax MXFP8/NVFP4 geometry".into(),
        ));
    }
    Ok(true)
}

fn take(raw: &mut Tensors, key: String, ty: i32, shape: &[i32]) -> Result<Array, LoadError> {
    let x = raw
        .remove(&key)
        .ok_or_else(|| LoadError::MissingWeight(key.clone()))?;
    if x.dtype_raw() != ty || x.shape() != shape {
        return Err(LoadError::SafeTensors(format!(
            "{key}: expected dtype {ty} shape {shape:?}, got {:?} {:?}",
            x.dtype(),
            x.shape()
        )));
    }
    Ok(x)
}

fn experts(
    raw: &mut Tensors,
    layer: &str,
    src: &str,
    count: i32,
    rows: i32,
    width: i32,
) -> Result<PackedLinear, LoadError> {
    if width % 16 != 0 || count <= 0 {
        return Err(LoadError::SafeTensors(format!(
            "{layer}: invalid NVFP4 dimensions"
        )));
    }
    let (mut words, mut scales, mut divisors) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..count {
        let base = format!("{layer}.experts.{e}.{src}");
        words.push(
            take(
                raw,
                format!("{base}.weight_packed"),
                dtype::U8,
                &[rows, width / 2],
            )?
            .view(dtype::U32),
        );
        scales.push(take(
            raw,
            format!("{base}.weight_scale"),
            dtype::U8,
            &[rows, width / 16],
        )?);
        divisors.push(take(
            raw,
            format!("{base}.weight_global_scale"),
            dtype::F32,
            &[],
        )?);
        // Activation calibration is unused by weight-only quantized gather.
        raw.remove(&format!("{base}.input_global_scale"));
    }
    let mut factors = ops::stack(&divisors)
        .to_f32_vec(count as usize)
        .ok_or_else(|| LoadError::Mlx(format!("{layer}.{src}: failed to read expert scales")))?;
    for (i, d) in factors.iter_mut().enumerate() {
        if *d <= 0. || !d.is_finite() || !d.recip().is_finite() {
            return Err(LoadError::SafeTensors(format!(
                "{layer}.experts.{i}.{src}.weight_global_scale: invalid divisor {d}"
            )));
        }
        *d = d.recip();
    }
    let weight = ops::stack(&words);
    let scales = ops::stack(&scales);
    // Release individual matrices before stacking the next projection.
    pmetal_runtime::compat::transforms::eval([&weight, &scales])
        .map_err(|e| LoadError::Mlx(e.to_string()))?;
    Ok(PackedLinear::microscaled(
        weight,
        scales,
        Some(Array::from_f32_slice(&factors, &[count])),
        QuantizedMode::Nvfp4,
    ))
}

pub(super) fn load(
    model: &mut MiniMaxM3ForCausalLM,
    dir: &Path,
    policy: &LoadPolicy,
    offload: bool,
) -> Result<(), LoadError> {
    let loaded = if offload {
        super::stream::resident(dir).map_err(|e| LoadError::SafeTensors(format!("{e:#}")))?
    } else {
        loader::load_weights_filtered_raw(dir, |k| {
            ![
                "vision_tower.",
                "multi_modal_projector.",
                "patch_merge_mlp.",
            ]
            .iter()
            .any(|p| k.starts_with(p))
        })?
    };
    let mut raw = Tensors::with_capacity(loaded.len());
    for (key, x) in loaded {
        let name = canonicalize_minimax_m3_key(&key);
        if raw.insert(name.clone(), x).is_some() {
            return Err(LoadError::SafeTensors(format!(
                "duplicate MiniMax parameter {name}"
            )));
        }
    }
    let mut packed = PackedLinears::default();
    let embed = raw
        .get("model.embed_tokens.weight")
        .ok_or_else(|| LoadError::MissingWeight("model.embed_tokens.weight".into()))?;
    packed.set_dtype(embed.dtype());
    let cfg = &model.model.config;
    let (h, m) = (cfg.hidden_size, cfg.get_moe_intermediate_size());
    for i in 0..cfg.num_hidden_layers as usize {
        if offload || !cfg.use_moe_at(i) {
            continue;
        }
        let layer = format!("model.layers.{i}.mlp");
        for (src, dst, rows, width) in [
            ("w1", "gate_proj", m, h),
            ("w2", "down_proj", h, m),
            ("w3", "up_proj", m, h),
        ] {
            let module = format!("{layer}.switch_mlp.{dst}");
            let projection = experts(&mut raw, &layer, src, cfg.num_local_experts, rows, width)?;
            packed.insert(module, projection);
        }
    }
    let bases: Vec<_> = raw
        .keys()
        .filter_map(|k| k.strip_suffix(".weight_scale_inv").map(str::to_owned))
        .collect();
    for base in bases {
        let key = format!("{base}.weight");
        let w = raw
            .remove(&key)
            .ok_or_else(|| LoadError::MissingWeight(key.clone()))?;
        if w.dtype_raw() != dtype::U8
            || w.ndim() != 2
            || w.dim(1) % 32 != 0
            || base.contains(".switch_mlp.")
        {
            return Err(LoadError::SafeTensors(format!(
                "{key}: invalid MXFP8 matrix"
            )));
        }
        let s = take(
            &mut raw,
            format!("{base}.weight_scale_inv"),
            dtype::U8,
            &[w.dim(0), w.dim(1) / 32],
        )?;
        packed.insert(
            base,
            PackedLinear::microscaled(w.view(dtype::U32), s, None, QuantizedMode::Mxfp8),
        );
    }
    // A missing exponent table must never turn raw E4M3 into dense integers.
    for (key, value) in &raw {
        if !matches!(value.dtype_raw(), dtype::F32 | dtype::F16 | dtype::BF16)
            || key.contains(".switch_mlp.")
            || key.contains(".experts.")
        {
            return Err(LoadError::SafeTensors(format!(
                "{key}: unexpected tensor or missing quantization sidecar"
            )));
        }
    }
    loader::assign_prepared_packed(model, dir, raw, packed, policy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrices() -> Tensors {
        let mut raw = Tensors::new();
        for i in 0..2 {
            let prefix = format!("mlp.experts.{i}.w1");
            raw.insert(
                format!("{prefix}.weight_packed"),
                Array::from_u8_slice(&[0x21; 16], &[1, 16]),
            );
            raw.insert(
                format!("{prefix}.weight_scale"),
                Array::from_u8_slice(&[0x38; 2], &[1, 2]),
            );
            raw.insert(
                format!("{prefix}.weight_global_scale"),
                Array::from_f32(if i == 0 { 4. } else { 16. }),
            );
        }
        raw
    }

    #[test]
    fn stacked_experts_keep_independent_reciprocals() {
        let mut raw = matrices();
        let packed = experts(&mut raw, "mlp", "w1", 2, 1, 32)
            .unwrap()
            .into_layer_weight();
        assert!(raw.is_empty());
        let pmetal_runtime::native_weight::LayerWeight::Quantized {
            weight,
            scales,
            tensor_scale: Some(mut scale),
            ..
        } = packed
        else {
            panic!("expected packed experts")
        };
        assert_eq!(weight.shape(), &[2, 1, 4]);
        assert_eq!(scales.shape(), &[2, 1, 2]);
        assert_eq!(scale.to_f32_vec(2).unwrap(), [0.25, 0.0625]);
    }

    #[test]
    fn malformed_expert_sidecars_fail_by_name() {
        let tensor_name = "mlp.experts.1.w1.weight_global_scale";
        for value in [0., -1., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            let mut raw = matrices();
            raw.insert(tensor_name.into(), Array::from_f32(value));
            assert!(
                experts(&mut raw, "mlp", "w1", 2, 1, 32)
                    .unwrap_err()
                    .to_string()
                    .contains(tensor_name)
            );
        }
        let tensor_name = "mlp.experts.1.w1.weight_scale";
        let mut raw = matrices();
        raw.remove(tensor_name);
        assert!(
            experts(&mut raw, "mlp", "w1", 2, 1, 32)
                .unwrap_err()
                .to_string()
                .contains(tensor_name)
        );
        let mut raw = matrices();
        raw.insert(
            tensor_name.into(),
            Array::from_u8_slice(&[0x38; 2], &[2, 1]),
        );
        assert!(
            experts(&mut raw, "mlp", "w1", 2, 1, 32)
                .unwrap_err()
                .to_string()
                .contains(tensor_name)
        );
    }
}
