//! QLoRA: low-rank adapters over a frozen base whose projections are packed.
//!
//! QLoRA (Dettmers et al., 2023, arXiv 2305.14314) is LoRA with the base
//! weights stored in four bits and dequantized to the compute dtype inside
//! the forward pass, the adapters staying in full precision. Here that is two
//! properties of the same [`Linear`](pmetal_runtime::compat::Linear): its weight
//! is packed ([`quantize_base`]) and it carries an adapter
//! ([`crate::AdaptedModel`]). Nothing per-architecture is involved, so every
//! architecture the dispatcher builds can be fine-tuned this way, through the
//! same forward pass it is served with.
//!
//! # Schemes
//!
//! Measured on Qwen3-0.6B (bf16, 24 conversations of up to 512 tokens, mean
//! cross-entropy 2.604 unquantized), every projection but the LM head packed:
//!
//! | scheme | storage | bits/weight | loss |
//! |---|---|---|---|
//! | `nf4` | NF4 codes, bf16 absmax per 64 | 4.25 | 2.648 |
//! | `nf4` + double quant | absmax packed to 8 bits | 4.13 | 2.647 |
//! | `fp4` | NVFP4: E2M1, E4M3 scale per 16, FP32 per tensor | 4.5 | 2.660 |
//! | `int8` | 8-bit affine per 64 | 8.5 | 2.601 |
//!
//! NF4 is the paper's data type: sixteen levels at the quantiles of a normal
//! distribution, which is how pretrained weights are distributed (§3). It
//! beat MLX's own 4-bit affine format here at the same 4.5 bits (2.684), as the
//! paper found against Int4. MLX has no NF4 kernel, so an NF4 layer unpacks to
//! the compute dtype for its matmul, which is what the paper's CUDA kernels do
//! too; `fp4` and `int8` run MLX's fused quantized matmul. Without NVFP4's
//! per-tensor scale the E4M3 block scales of a typical weight are subnormal and
//! the loss is 2.703.

use pmetal_models::DynamicModel;
use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::{Array, Linear, ModuleParameters, VisitLinears};
use pmetal_runtime::native_weight::QuantParams;

use super::LoraError;

/// NF4's sixteen values, from Dettmers et al. (2023), appendix E.
pub use pmetal_runtime::compat::NF4_CODEBOOK;

/// How a QLoRA base weight is stored. See the module docs for the
/// measurements behind each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QLoraScheme {
    /// 4-bit NormalFloat over groups of `group_size`, the QLoRA paper's
    /// data type.
    #[default]
    Nf4,
    /// NVFP4: E2M1 values, an E4M3 scale per 16, an FP32 scale per tensor.
    Fp4,
    /// OCP MXFP4: E2M1 values with an E8M0 scale per 32 weights (4.25 bits/weight, fused MLX kernel).
    Mxfp4,
    /// 8-bit affine over groups of `group_size`.
    Int8,
}

impl std::fmt::Display for QLoraScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Nf4 => "nf4",
            Self::Fp4 => "fp4",
            Self::Mxfp4 => "mxfp4",
            Self::Int8 => "int8",
        })
    }
}

/// How to pack a model's base for QLoRA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QLoraConfig {
    pub scheme: QLoraScheme,
    /// Weights per scale. `nf4` and `int8` take 32, 64 or 128; NVFP4's block
    /// is 16 by definition, so `fp4` ignores it.
    pub group_size: i32,
    /// Pack `nf4`'s absmax values to 8 bits as well, the paper's double
    /// quantization.
    pub double_quant: bool,
}

impl Default for QLoraConfig {
    /// NF4 over groups of 64, the paper's block size.
    fn default() -> Self {
        Self {
            scheme: QLoraScheme::Nf4,
            group_size: 64,
            double_quant: false,
        }
    }
}

impl QLoraConfig {
    /// An error naming what is wrong with the config, or `Ok`.
    pub fn validate(&self) -> Result<(), LoraError> {
        if !matches!(self.scheme, QLoraScheme::Fp4 | QLoraScheme::Mxfp4)
            && ![32, 64, 128].contains(&self.group_size)
        {
            return Err(LoraError::InvalidState(format!(
                "{} takes a group size of 32, 64 or 128, not {}",
                self.scheme, self.group_size
            )));
        }
        if self.double_quant && self.scheme != QLoraScheme::Nf4 {
            return Err(LoraError::InvalidState(format!(
                "double quantization packs nf4's absmax values; {} has none",
                self.scheme
            )));
        }
        Ok(())
    }

    /// The group the layer's input width has to divide into.
    fn group(&self) -> i32 {
        match self.scheme {
            QLoraScheme::Fp4 => 16,
            QLoraScheme::Mxfp4 => 32,
            _ => self.group_size,
        }
    }

    /// What a dense weight becomes once the base is packed this way: pack,
    /// then unpack, in the weight's own dtype. LoftQ fits its adapter to this.
    pub(crate) fn round_trip(&self, dense: &Array) -> Result<Array, LoraError> {
        let mut layer = Linear::from_weight(dense.clone(), None);
        self.pack(&mut layer)?;
        let unpacked = layer.dense_weight();
        unpacked.clone().eval();
        pmetal_runtime::check_unobserved_error().map_err(|e| {
            LoraError::Mlx(pmetal_runtime::compat::Exception::custom(format!(
                "packing a weight to fit LoftQ: {e}"
            )))
        })?;
        Ok(unpacked)
    }

    /// Whether the projection at `path` is one `quantize_base` packs under
    /// this scheme, rather than keeps as loaded.
    pub(crate) fn packs(&self, path: &str, linear: &Linear, output: Option<&str>) -> bool {
        keep_reason(path, linear, output, self.group()).is_none()
    }

    fn pack(&self, linear: &mut Linear) -> Result<(), pmetal_runtime::compat::Exception> {
        match self.scheme {
            QLoraScheme::Nf4 => {
                linear.quantize_codebook(&NF4_CODEBOOK, self.group_size, self.double_quant)
            }
            QLoraScheme::Fp4 => linear.quantize(QuantParams {
                group_size: 16,
                bits: 4,
                mode: QuantizedMode::Nvfp4,
            }),
            QLoraScheme::Mxfp4 => linear.quantize(QuantParams {
                group_size: 32,
                bits: 4,
                mode: QuantizedMode::Mxfp4,
            }),
            QLoraScheme::Int8 => linear.quantize(QuantParams {
                group_size: self.group_size,
                bits: 8,
                mode: QuantizedMode::Affine,
            }),
        }
    }
}

/// What [`quantize_base`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PackedBase {
    /// Projections now packed.
    pub packed: usize,
    /// Projections left as they were, by path, with the reason.
    pub kept: Vec<(String, &'static str)>,
    /// Bytes the packed projections occupied before.
    pub dense_bytes: usize,
    /// Bytes they occupy now, scales included.
    pub packed_bytes: usize,
}

/// Why the projection at `path` keeps its weight as loaded, if it does.
/// `output` is where the model's output layer sits, if it has one of its own.
///
/// The LM head stays in the compute dtype, as the paper's (and the reference
/// implementation's) QLoRA leaves it. It is the layer at `output`, found by
/// identity ([`DynamicModel::output_projection_path`]) as an empty LoRA
/// `target_modules` finds it, whatever it is called. A MoE router stays,
/// because its argmax picks the experts and is the one place four bits of
/// noise change which computation runs, and routed experts stay as every
/// per-architecture QLoRA model this replaced left them; see
/// [`crate::adapted::moe_role`].
fn kept_because(path: &str, output: Option<&str>) -> Option<&'static str> {
    if output == Some(path) {
        return Some("the LM head stays in the compute dtype");
    }
    crate::adapted::moe_role(path)
}

/// Why `quantize_base` leaves `linear` (at `path`) as it is, if it does:
/// already packed, an FP8 weight, one of [`kept_because`]'s, or an input width
/// that doesn't divide into `group`.
fn keep_reason(
    path: &str,
    linear: &Linear,
    output: Option<&str>,
    group: i32,
) -> Option<&'static str> {
    if linear.quant.is_some() {
        return Some("already packed");
    }
    // An FP8 checkpoint's scale can sit outside the layer (Nemotron-H's
    // `weight_scale`), where packing would never see it.
    if linear.weight.value.dtype() == pmetal_runtime::compat::Dtype::Uint8 {
        return Some("FP8 weights stay as loaded");
    }
    if let Some(reason) = kept_because(path, output) {
        return Some(reason);
    }
    if linear.shape().1 % group != 0 {
        return Some("its input width doesn't divide into the scheme's groups");
    }
    None
}

/// Pack every projection of `model` that QLoRA packs, as `config` says.
///
/// Dense `Linear` projections are packed according to `config.scheme` (`nf4`,
/// `fp4`, `mxfp4`, `int8`). Stacked routed MoE expert projections visited by
/// `visit_experts_mut` are packed with MLX's affine gather-quantized layout
/// (4-bit for `nf4`/`fp4`/`mxfp4`, 8-bit for `int8`, group size 64 for `fp4`/
/// `mxfp4`, matching `diffusion_gemma_train::quantize_diffusion_gemma_base`).
///
/// Projections already packed (a checkpoint saved quantized) are left as
/// they are, as are the output layer, MoE routers (`kept_because`) and any
/// projection whose input width doesn't divide into the scheme's groups.
pub fn quantize_base(
    model: &mut DynamicModel,
    config: &QLoraConfig,
) -> Result<PackedBase, LoraError> {
    let output = model.output_projection_path();
    let mut report = pack_projections(model, output.as_deref(), config)?;
    pack_experts(model, config, &mut report)?;
    Ok(report)
}

/// Pack stacked routed MoE expert projections via `visit_experts_mut`.
fn pack_experts(
    model: &mut DynamicModel,
    config: &QLoraConfig,
    report: &mut PackedBase,
) -> Result<(), LoraError> {
    let (bits, group_size) = match config.scheme {
        QLoraScheme::Int8 => (8, config.group_size),
        QLoraScheme::Nf4 => (4, config.group_size),
        QLoraScheme::Fp4 | QLoraScheme::Mxfp4 => (4, 64),
    };
    let mut failure: Option<LoraError> = None;
    model.visit_experts_mut("", 1, &mut |path, _top_k, expert| {
        if failure.is_some() {
            return;
        }
        if expert.quant.is_some() {
            report.kept.push((path.to_string(), "already packed"));
            return;
        }
        if expert.weight.dtype() == pmetal_runtime::compat::Dtype::Uint8 {
            report
                .kept
                .push((path.to_string(), "FP8 weights stay as loaded"));
            return;
        }
        if expert.adapter.as_ref().is_some_and(|a| a.merged) {
            failure = Some(LoraError::InvalidState(format!(
                "quantize_base: unmerge the adapter on `{path}` before packing the expert weight"
            )));
            return;
        }
        let Some((_experts, _out, in_features)) = expert.stack_shape() else {
            report.kept.push((
                path.to_string(),
                "expert projection is not a stacked [experts, out, in] tensor",
            ));
            return;
        };
        if in_features % group_size != 0 {
            report.kept.push((
                path.to_string(),
                "its input width doesn't divide into the scheme's groups",
            ));
            return;
        }
        let dense = expert.weight.nbytes();
        let orig_dtype = expert.weight.dtype();
        let (packed_w, scales, biases) = expert.weight.quantize_weights(group_size, bits);
        let eval_res = pmetal_runtime::compat::eval([&packed_w, &scales, &biases]).and_then(|()| {
            pmetal_runtime::check_unobserved_error().map_err(|e| {
                pmetal_runtime::compat::Exception::custom(format!("packing expert {path}: {e}"))
            })
        });
        match eval_res {
            Ok(()) => {
                report.packed_bytes += packed_w.nbytes() + scales.nbytes() + biases.nbytes();
                report.dense_bytes += dense;
                report.packed += 1;
                expert.weight = packed_w;
                expert.quant = Some(Box::new(pmetal_runtime::compat::LinearQuant {
                    scales,
                    biases: Some(biases),
                    params: QuantParams {
                        group_size,
                        bits,
                        mode: QuantizedMode::Affine,
                    },
                    dtype: orig_dtype,
                    tensor_scale: None,
                    codebook: None,
                }));
            }
            Err(e) => failure = Some(LoraError::Mlx(e)),
        }
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// [`quantize_base`] over any tree of projections, the one at `output`
/// being its output layer.
fn pack_projections(
    model: &mut (impl VisitLinears + ?Sized),
    output: Option<&str>,
    config: &QLoraConfig,
) -> Result<PackedBase, LoraError> {
    config.validate()?;
    let group = config.group();
    let mut report = PackedBase::default();
    let mut failure = None;
    model.visit_linears_mut("", &mut |path, linear| {
        if failure.is_some() {
            return;
        }
        if let Some(reason) = keep_reason(path, linear, output, group) {
            report.kept.push((path.to_string(), reason));
            return;
        }
        let dense = linear.weight.value.nbytes();
        // Evaluated here, one layer at a time: a lazy packed weight holds
        // its dense source, and the whole model's packing would otherwise
        // run, intermediates and all, inside the first training step.
        let packed = config.pack(linear).and_then(|()| {
            pmetal_runtime::compat::eval(linear.parameters().into_values().filter_map(|value| {
                match value {
                    pmetal_runtime::compat::NestedValue::Value(a) => Some(a),
                    pmetal_runtime::compat::NestedValue::Map(_) => None,
                }
            }))?;
            pmetal_runtime::check_unobserved_error().map_err(|e| {
                pmetal_runtime::compat::Exception::custom(format!("packing {path}: {e}"))
            })
        });
        match packed {
            Ok(()) => {
                report.packed += 1;
                report.dense_bytes += dense;
                report.packed_bytes += linear
                    .parameters()
                    .iter()
                    .filter(|(name, _)| !name.starts_with("lora_") && name.as_ref() != "bias")
                    .map(|(_, value)| match value {
                        pmetal_runtime::compat::NestedValue::Value(a) => a.nbytes(),
                        pmetal_runtime::compat::NestedValue::Map(_) => 0,
                    })
                    .sum::<usize>();
            }
            Err(e) => failure = Some(LoraError::Mlx(e)),
        }
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(report),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Array, Dtype, random};

    fn layer(in_features: i32) -> Linear {
        Linear::new(in_features, 256, false).expect("layer")
    }

    /// One projection per scheme: packed, with the bytes the scheme implies.
    #[test]
    fn each_scheme_packs_to_its_width() {
        // Wide enough that the per-layer codebook and tensor scale vanish
        // into the rounding.
        let n = 512 * 256;
        for (scheme, bits_per_weight) in [
            (QLoraScheme::Nf4, 4.25),
            (QLoraScheme::Fp4, 4.5),
            (QLoraScheme::Mxfp4, 4.25),
            (QLoraScheme::Int8, 9.0),
        ] {
            let mut model = vec![layer(512)];
            let config = QLoraConfig {
                scheme,
                ..Default::default()
            };
            let report = pack_projections(&mut model, None, &config).expect("pack");
            pmetal_runtime::check_unobserved_error().expect("no runtime error");
            assert_eq!(report.packed, 1, "{scheme}");
            assert_eq!(report.dense_bytes, n * 4, "{scheme}: f32 dense");
            // The 4-byte NVFP4 tensor scale rounds into the comparison.
            let bits = report.packed_bytes as f64 * 8.0 / n as f64;
            assert!(
                (bits - bits_per_weight).abs() < 0.01,
                "{scheme}: {bits} bits per weight, expected {bits_per_weight}"
            );
            assert!(model[0].quant.is_some(), "{scheme}");
        }
    }

    #[test]
    fn double_quant_packs_the_absmax_too() {
        let mut model = vec![layer(512)];
        let config = QLoraConfig {
            double_quant: true,
            ..Default::default()
        };
        let report = pack_projections(&mut model, None, &config).expect("pack");
        let bits = report.packed_bytes as f64 * 8.0 / (512.0 * 256.0);
        // 4 + (8 + 2·16/64) / 64.
        assert!((bits - 4.133).abs() < 0.01, "{bits} bits per weight");
    }

    /// The paths QLoRA leaves alone, and a width no group divides.
    #[test]
    fn heads_routers_experts_and_odd_widths_stay_as_loaded() {
        let kept = |path| kept_because(path, Some("lm_head"));
        assert!(kept("lm_head").is_some());
        assert!(kept("model.layers.0.mlp.gate").is_some());
        assert!(kept("model.layers.0.mlp.router").is_some());
        assert!(kept("model.layers.0.mlp.experts.3.w1").is_some());
        assert!(
            kept("model.layers.1.block_sparse_moe.router.layer").is_some(),
            "Granite 4's router"
        );
        assert!(
            kept("model.layers.2.router.proj").is_some(),
            "Gemma 4's router"
        );
        assert!(
            kept("decoder.layers.0.router.proj").is_some(),
            "DiffusionGemma's router"
        );
        assert!(kept("model.layers.0.mlp.gate_proj").is_none());
        assert!(kept("model.layers.0.self_attn.q_proj").is_none());

        let mut model = vec![layer(48)];
        let report = pack_projections(&mut model, None, &QLoraConfig::default()).expect("pack");
        assert_eq!(report.packed, 0);
        assert_eq!(report.kept.len(), 1);
        assert!(model[0].quant.is_none());
    }

    /// The output layer stays as loaded because it is the output layer, not
    /// because of its name: a head called `embed_out` stays, and a
    /// projection called `lm_head` that isn't the head is packed.
    #[test]
    fn the_output_layer_stays_whatever_it_is_called() {
        struct Headed {
            lm_head: Linear,
            embed_out: Linear,
        }
        pmetal_runtime::impl_module_params!(Headed; lm_head, embed_out);

        let mut model = Headed {
            lm_head: layer(512),
            embed_out: layer(512),
        };
        let report =
            pack_projections(&mut model, Some("embed_out"), &QLoraConfig::default()).expect("pack");
        assert_eq!(report.packed, 1);
        assert_eq!(
            report.kept,
            [(
                "embed_out".to_string(),
                "the LM head stays in the compute dtype"
            )]
        );
        assert!(model.embed_out.quant.is_none(), "the head was packed");
        assert!(model.lm_head.quant.is_some(), "`lm_head` was kept by name");
        pmetal_runtime::check_unobserved_error().expect("no runtime op failed");
    }

    #[test]
    fn configs_that_cannot_pack_are_refused_by_name() {
        let bad_group = QLoraConfig {
            group_size: 48,
            ..Default::default()
        };
        let err = pack_projections(&mut vec![layer(128)], None, &bad_group).unwrap_err();
        assert!(err.to_string().contains("48"), "{err}");

        let dq_on_int8 = QLoraConfig {
            scheme: QLoraScheme::Int8,
            double_quant: true,
            ..Default::default()
        };
        assert!(dq_on_int8.validate().is_err());
    }

    /// Each scheme reconstructs a normally distributed weight to within its
    /// width: four bits to about a tenth of the weight's norm, eight to under
    /// a hundredth.
    #[test]
    fn each_scheme_reconstructs_a_normal_weight() {
        let weight = random::normal(&[256, 512], Dtype::Float32).multiply(&Array::from_f32(0.02));
        let norm = weight.square().sum(None);
        norm.eval();
        let norm = norm.item_f32().sqrt();
        for (scheme, bound) in [
            (QLoraScheme::Nf4, 0.12),
            (QLoraScheme::Fp4, 0.12),
            (QLoraScheme::Mxfp4, 0.20),
            (QLoraScheme::Int8, 0.01),
        ] {
            let mut model = vec![layer(512)];
            model[0].weight.value = weight.clone();
            let config = QLoraConfig {
                scheme,
                ..Default::default()
            };
            pack_projections(&mut model, None, &config).expect("pack");
            let diff = model[0]
                .dense_weight()
                .as_dtype(Dtype::Float32.as_i32())
                .subtract(&weight)
                .square()
                .sum(None);
            diff.eval();
            pmetal_runtime::check_unobserved_error().expect("no runtime error");
            let relative = diff.item_f32().sqrt() / norm;
            assert!(relative < bound, "{scheme}: relative error {relative}");
        }
    }
}
