//! Direct SafeTensors checkpoint loading for [`DirectMetalDecoder`].
//!
//! Supports dense and MoE checkpoints across `llama`, `qwen2`, `qwen3`,
//! `qwen3_moe`, `mistral`, `mixtral`, `gemma2`, `gemma3`, `gemma3_text`,
//! `phi3`, and `phi4` stored as `model.safetensors` or sharded
//! `model.safetensors.index.json`:
//! - Unquantized `F32`, `F16`, and `BF16` weights (zero-expansion `F16`/`BF16`)
//! - MLX `AffineQuant` (`*.weight` + `*.scales` + `*.biases`, including
//!   quantized `embed_tokens`, tied `lm_head`, and 3D `switch_mlp` experts)
//! - OCP `Mxfp4`, NVIDIA `Nvfp4`, and block-scaled `Fp8E4m3`
//! - Optional QKV/O attention biases (Qwen2/2.5/Phi4), QK-Norm (Qwen3/Gemma3),
//!   Gemma2/3 `(1+w)` sandwich RMSNorm + GeGLU + sliding-window/local-RoPE,
//!   Phi3/4 partial RoPE + fused `qkv_proj`/`gate_up_proj` splitting, and
//!   GPU-indirect MoE (`switch_mlp` 3D stacked or per-expert `experts.{e}.*`).

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{DirectActivationDtype, KvCacheDtype};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde_json::Value;

use super::moe::{DirectDenseMlpWeights, DirectExpertWeight, DirectMlpWeights, DirectMoeWeights};
use super::{DirectLayerWeights, DirectMetalConfig, DirectMetalDecoder, DirectWeight};

struct OwnedTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

struct TensorStore {
    tensors: HashMap<String, OwnedTensor>,
}

impl TensorStore {
    fn load_dir(model_dir: &Path) -> Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let files: Vec<std::path::PathBuf> = if index_path.exists() {
            let raw = fs::read_to_string(&index_path).map_err(|e| {
                MetalError::InvalidConfig(format!("failed to read safetensors index: {e}"))
            })?;
            let json: Value = serde_json::from_str(&raw).map_err(|e| {
                MetalError::InvalidConfig(format!("invalid safetensors index JSON: {e}"))
            })?;
            let map = json
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    MetalError::InvalidConfig("safetensors index missing 'weight_map'".into())
                })?;
            let unique: BTreeSet<String> = map
                .values()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            unique.into_iter().map(|f| model_dir.join(f)).collect()
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.exists() {
                return Err(MetalError::InvalidConfig(format!(
                    "no model.safetensors or model.safetensors.index.json in {}",
                    model_dir.display()
                )));
            }
            vec![single]
        };

        let mut tensors = HashMap::new();
        for path in files {
            let bytes = fs::read(&path).map_err(|e| {
                MetalError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
            })?;
            let st = SafeTensors::deserialize(&bytes).map_err(|e| {
                MetalError::InvalidConfig(format!("failed to parse {}: {e}", path.display()))
            })?;
            for (name, view) in st.tensors() {
                tensors.insert(name, owned_from_view(view));
            }
        }
        Ok(Self { tensors })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn get(&self, name: &str) -> Result<&OwnedTensor> {
        self.tensors.get(name).ok_or_else(|| {
            MetalError::InvalidConfig(format!("missing SafeTensors tensor '{name}'"))
        })
    }
}

fn owned_from_view(view: TensorView<'_>) -> OwnedTensor {
    OwnedTensor {
        dtype: view.dtype(),
        shape: view.shape().to_vec(),
        data: view.data().to_vec(),
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn tensor_to_f32_vec(t: &OwnedTensor, name: &str) -> Result<Vec<f32>> {
    match t.dtype {
        StDtype::F32 => Ok(t
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        StDtype::F16 => Ok(t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()),
        StDtype::BF16 => Ok(t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => Err(MetalError::UnsupportedDtype(format!(
            "cannot convert SafeTensors tensor '{name}' dtype {other:?} to f32"
        ))),
    }
}

#[derive(Clone, Copy)]
struct QuantSpec {
    bits: u8,
    group_size: u32,
    is_mxfp4: bool,
    is_nvfp4: bool,
}

fn parse_quant_spec(config: &Value, module_prefix: &str) -> QuantSpec {
    let block = config
        .get("quantization")
        .or_else(|| config.get("quantization_config"));
    let default_bits = block
        .and_then(|b| b.get("bits"))
        .and_then(Value::as_u64)
        .unwrap_or(4) as u8;
    let default_gs = block
        .and_then(|b| b.get("group_size"))
        .and_then(Value::as_u64)
        .unwrap_or(64) as u32;
    let default_mode = block
        .and_then(|b| b.get("mode"))
        .and_then(Value::as_str)
        .unwrap_or("affine");
    let override_obj = block
        .and_then(|b| b.get(module_prefix))
        .and_then(Value::as_object);
    let bits = override_obj
        .and_then(|o| o.get("bits"))
        .and_then(Value::as_u64)
        .map_or(default_bits, |v| v as u8);
    let group_size = override_obj
        .and_then(|o| o.get("group_size"))
        .and_then(Value::as_u64)
        .map_or(default_gs, |v| v as u32);
    let mode = override_obj
        .and_then(|o| o.get("mode"))
        .and_then(Value::as_str)
        .unwrap_or(default_mode);
    QuantSpec {
        bits,
        group_size,
        is_mxfp4: mode.eq_ignore_ascii_case("mxfp4"),
        is_nvfp4: mode.eq_ignore_ascii_case("nvfp4"),
    }
}

fn load_norm(
    ctx: &MetalContext,
    store: &TensorStore,
    name: &str,
    len: usize,
    add_one: bool,
) -> Result<MetalBuffer<f32>> {
    let t = store.get(name)?;
    if t.shape != [len] {
        return Err(MetalError::InvalidConfig(format!(
            "norm tensor '{name}' shape {:?} != [{len}]",
            t.shape
        )));
    }
    let mut vals = tensor_to_f32_vec(t, name)?;
    if add_one {
        for v in &mut vals {
            *v += 1.0;
        }
    }
    MetalBuffer::from_slice(ctx, &vals, BufferUsage::GpuReadOnly)
}

fn load_opt_bias(
    ctx: &MetalContext,
    store: &TensorStore,
    name: &str,
    len: usize,
) -> Result<Option<MetalBuffer<f32>>> {
    if !store.contains(name) {
        return Ok(None);
    }
    let t = store.get(name)?;
    if t.shape != [len] {
        return Err(MetalError::InvalidConfig(format!(
            "bias tensor '{name}' shape {:?} != [{len}]",
            t.shape
        )));
    }
    let vals = tensor_to_f32_vec(t, name)?;
    Ok(Some(MetalBuffer::from_slice(
        ctx,
        &vals,
        BufferUsage::GpuReadOnly,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn load_weight_from_slice(
    ctx: &MetalContext,
    store: &TensorStore,
    config: &Value,
    module_prefix: &str,
    row_start: usize,
    rows: usize,
    total_rows: usize,
    cols: usize,
) -> Result<DirectWeight> {
    let w_name = format!("{module_prefix}.weight");
    let s_name = format!("{module_prefix}.scales");
    let b_name = format!("{module_prefix}.biases");
    let fp8_scale_name = format!("{module_prefix}.weight_scale_inv");
    let nv_scale2_name = format!("{module_prefix}.weight_scale_2");

    let w_t = store.get(&w_name)?;

    // 1. MLX quantized triple (AffineQuant) or pair (Mxfp4 / Nvfp4)
    if store.contains(&s_name) {
        let s_t = store.get(&s_name)?;
        if store.contains(&b_name) {
            let b_t = store.get(&b_name)?;
            let is_bf16 = match (s_t.dtype, b_t.dtype) {
                (StDtype::F16, StDtype::F16) => false,
                (StDtype::BF16, StDtype::BF16) => true,
                (sd, bd) => {
                    return Err(MetalError::UnsupportedDtype(format!(
                        "AffineQuant '{module_prefix}' expects matching F16 or BF16 scales/biases, got {sd:?}/{bd:?}"
                    )));
                }
            };
            let spec = parse_quant_spec(config, module_prefix);
            let infer_bits = if w_t.dtype == StDtype::U32
                && w_t.shape.len() == 2
                && w_t.shape[0] == total_rows
            {
                let packed_words = w_t.shape[1];
                let b = (packed_words * 32) / cols.max(1);
                if matches!(b, 2 | 3 | 4 | 5 | 6 | 8) && (cols * b).div_ceil(32) == packed_words {
                    b as u8
                } else {
                    spec.bits
                }
            } else {
                spec.bits
            };
            let infer_gs = if s_t.shape.len() == 2 && s_t.shape[0] == total_rows && s_t.shape[1] > 0
            {
                cols.div_ceil(s_t.shape[1]) as u32
            } else {
                spec.group_size
            };
            let w_row_b = (cols * usize::from(infer_bits)).div_ceil(32) * 4;
            let sb_row_b = cols.div_ceil(infer_gs as usize) * 2;
            let w_slice = &w_t.data[row_start * w_row_b..(row_start + rows) * w_row_b];
            let s_slice = &s_t.data[row_start * sb_row_b..(row_start + rows) * sb_row_b];
            let b_slice = &b_t.data[row_start * sb_row_b..(row_start + rows) * sb_row_b];
            return DirectWeight::from_affine_quant_bytes(
                ctx, w_slice, s_slice, b_slice, infer_bits, infer_gs, rows, cols, is_bf16,
            );
        }

        let spec = parse_quant_spec(config, module_prefix);
        if (spec.is_nvfp4 || store.contains(&nv_scale2_name))
            && matches!(w_t.dtype, StDtype::U8)
            && matches!(s_t.dtype, StDtype::U8 | StDtype::F8_E4M3)
        {
            let w_row_b = cols.div_ceil(2);
            let s_row_b = cols.div_ceil(16);
            if w_t.data.len() == total_rows * w_row_b && s_t.data.len() == total_rows * s_row_b {
                let tensor_scale = if store.contains(&nv_scale2_name) {
                    tensor_to_f32_vec(store.get(&nv_scale2_name)?, &nv_scale2_name)?
                        .first()
                        .copied()
                        .unwrap_or(1.0)
                } else {
                    1.0
                };
                return DirectWeight::from_nvfp4_bytes(
                    ctx,
                    &w_t.data[row_start * w_row_b..(row_start + rows) * w_row_b],
                    &s_t.data[row_start * s_row_b..(row_start + rows) * s_row_b],
                    tensor_scale,
                    rows,
                    cols,
                );
            }
        }

        // MXFP4 (`U8` packed nibbles + `U8` UE8M0 scales)
        if (spec.is_mxfp4 || w_t.dtype == StDtype::U8) && s_t.dtype == StDtype::U8 {
            let w_row_b = cols.div_ceil(2);
            let s_row_b = cols.div_ceil(32);
            if w_t.data.len() == total_rows * w_row_b && s_t.data.len() == total_rows * s_row_b {
                return Ok(DirectWeight::Mxfp4 {
                    weights: MetalBuffer::from_slice(
                        ctx,
                        &w_t.data[row_start * w_row_b..(row_start + rows) * w_row_b],
                        BufferUsage::GpuReadOnly,
                    )?,
                    scales_ue8m0: MetalBuffer::from_slice(
                        ctx,
                        &s_t.data[row_start * s_row_b..(row_start + rows) * s_row_b],
                        BufferUsage::GpuReadOnly,
                    )?,
                    rows,
                    cols,
                });
            }
        }
    }

    // 2. FP8 E4M3 (`F8_E4M3` or `U8` weights + `weight_scale_inv` / `scales`)
    let scale_key = if store.contains(&fp8_scale_name) {
        Some(fp8_scale_name.as_str())
    } else if store.contains(&s_name) && w_t.dtype == StDtype::F8_E4M3 {
        Some(s_name.as_str())
    } else {
        None
    };
    if let Some(sk) = scale_key
        && matches!(w_t.dtype, StDtype::F8_E4M3 | StDtype::U8)
        && w_t.data.len() == total_rows * cols
    {
        let s_t = store.get(sk)?;
        let scale_is_ue8m0 = s_t.dtype == StDtype::U8;
        let g_per_row = s_t.shape.last().copied().unwrap_or(1).max(1);
        let bs = cols.div_ceil(g_per_row) as u32;
        let scale_bytes = if scale_is_ue8m0 {
            let full = expand_u8_scales(&s_t.data, &s_t.shape, total_rows, cols, bs as usize);
            let s_row_b = cols.div_ceil(bs.max(1) as usize);
            full[row_start * s_row_b..(row_start + rows) * s_row_b].to_vec()
        } else {
            let f32_scales = tensor_to_f32_vec(s_t, sk)?;
            let full = expand_f32_scales(&f32_scales, &s_t.shape, total_rows, cols, bs as usize);
            let s_row_elems = cols.div_ceil(bs.max(1) as usize);
            full[row_start * s_row_elems..(row_start + rows) * s_row_elems]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        return Ok(DirectWeight::Fp8E4m3 {
            weights: MetalBuffer::from_slice(
                ctx,
                &w_t.data[row_start * cols..(row_start + rows) * cols],
                BufferUsage::GpuReadOnly,
            )?,
            scales: MetalBuffer::from_slice(ctx, &scale_bytes, BufferUsage::GpuReadOnly)?,
            scale_is_ue8m0,
            block_size: bs,
            rows,
            cols,
        });
    }

    // 3. Dense unquantized weights (`F32`, `F16`, `BF16`)
    if w_t.shape != [total_rows, cols] {
        return Err(MetalError::InvalidConfig(format!(
            "tensor '{w_name}' shape {:?} != [{total_rows}, {cols}]",
            w_t.shape
        )));
    }
    match w_t.dtype {
        StDtype::F32 => {
            let vals = tensor_to_f32_vec(w_t, &w_name)?;
            DirectWeight::from_f32_slice(
                ctx,
                &vals[row_start * cols..(row_start + rows) * cols],
                rows,
                cols,
            )
        }
        StDtype::F16 => DirectWeight::from_f16_bytes(
            ctx,
            &w_t.data[row_start * cols * 2..(row_start + rows) * cols * 2],
            rows,
            cols,
        ),
        StDtype::BF16 => DirectWeight::from_bf16_bytes(
            ctx,
            &w_t.data[row_start * cols * 2..(row_start + rows) * cols * 2],
            rows,
            cols,
        ),
        other => Err(MetalError::UnsupportedDtype(format!(
            "unsupported SafeTensors weight dtype {other:?} for '{w_name}'"
        ))),
    }
}

fn load_weight(
    ctx: &MetalContext,
    store: &TensorStore,
    config: &Value,
    module_prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<DirectWeight> {
    load_weight_from_slice(ctx, store, config, module_prefix, 0, rows, rows, cols)
}

/// Load a stacked 3D MoE expert projection `[E, rows, cols]` from either:
/// - MLX 3D stacked format (`{stacked_prefix}.{weight,scales,biases}`), or
/// - Per-expert HF format (`{per_expert_base}.{e}.{proj_leaf}.{weight,scales,biases}`).
#[allow(clippy::too_many_arguments)]
fn load_expert_weight(
    ctx: &MetalContext,
    store: &TensorStore,
    config: &Value,
    stacked_prefix: &str,
    per_expert_base: &str,
    proj_leaf: &str,
    num_experts: usize,
    rows: usize,
    cols: usize,
) -> Result<DirectExpertWeight> {
    let stacked_w = format!("{stacked_prefix}.weight");
    if store.contains(&stacked_w) {
        let w_t = store.get(&stacked_w)?;
        let s_name = format!("{stacked_prefix}.scales");
        let b_name = format!("{stacked_prefix}.biases");
        if store.contains(&s_name) && store.contains(&b_name) {
            let s_t = store.get(&s_name)?;
            let b_t = store.get(&b_name)?;
            let is_bf16 = match (s_t.dtype, b_t.dtype) {
                (StDtype::F16, StDtype::F16) => false,
                (StDtype::BF16, StDtype::BF16) => true,
                (sd, bd) => {
                    return Err(MetalError::UnsupportedDtype(format!(
                        "MoE AffineQuant '{stacked_prefix}' expects matching F16/BF16 scales/biases, got {sd:?}/{bd:?}"
                    )));
                }
            };
            let spec = parse_quant_spec(config, stacked_prefix);
            let infer_bits = if w_t.dtype == StDtype::U32 && w_t.shape.len() == 3 {
                let pw = w_t.shape[2];
                let b = (pw * 32) / cols.max(1);
                if matches!(b, 2 | 3 | 4 | 5 | 6 | 8) && (cols * b).div_ceil(32) == pw {
                    b as u8
                } else {
                    spec.bits
                }
            } else {
                spec.bits
            };
            let infer_gs = if s_t.shape.len() == 3 && s_t.shape[2] > 0 {
                cols.div_ceil(s_t.shape[2]) as u32
            } else {
                spec.group_size
            };
            return DirectExpertWeight::from_affine_quant_bytes(
                ctx,
                &w_t.data,
                &s_t.data,
                &b_t.data,
                infer_bits,
                infer_gs,
                num_experts,
                rows,
                cols,
                is_bf16,
            );
        }
        if store.contains(&s_name) && w_t.dtype == StDtype::U8 {
            let s_t = store.get(&s_name)?;
            if s_t.dtype == StDtype::U8 && s_t.data.len() == num_experts * rows * cols.div_ceil(32)
            {
                return DirectExpertWeight::from_mxfp4_bytes(
                    ctx,
                    &w_t.data,
                    &s_t.data,
                    num_experts,
                    rows,
                    cols,
                );
            }
        }
        match w_t.dtype {
            StDtype::F32 => {
                let vals = tensor_to_f32_vec(w_t, &stacked_w)?;
                return DirectExpertWeight::from_f32_slice(ctx, &vals, num_experts, rows, cols);
            }
            StDtype::F16 => {
                return DirectExpertWeight::from_f16_bytes(ctx, &w_t.data, num_experts, rows, cols);
            }
            StDtype::BF16 => {
                return DirectExpertWeight::from_bf16_bytes(
                    ctx,
                    &w_t.data,
                    num_experts,
                    rows,
                    cols,
                );
            }
            other => {
                return Err(MetalError::UnsupportedDtype(format!(
                    "unsupported stacked MoE dtype {other:?} for '{stacked_w}'"
                )));
            }
        }
    }

    // Per-expert tensors `{per_expert_base}.{e}.{proj_leaf}.*` concatenated into contiguous [E, N, K].
    let p0 = format!("{per_expert_base}.0.{proj_leaf}");
    let w0 = store.get(&format!("{p0}.weight"))?;
    let s0_name = format!("{p0}.scales");
    let b0_name = format!("{p0}.biases");
    let fp8_s0_name = format!("{p0}.weight_scale_inv");

    if store.contains(&s0_name) && store.contains(&b0_name) {
        let s0 = store.get(&s0_name)?;
        let is_bf16 = s0.dtype == StDtype::BF16;
        let spec = parse_quant_spec(config, &p0);
        let bits = if w0.dtype == StDtype::U32 && w0.shape.len() == 2 {
            let b = (w0.shape[1] * 32) / cols.max(1);
            if matches!(b, 2 | 3 | 4 | 5 | 6 | 8) {
                b as u8
            } else {
                spec.bits
            }
        } else {
            spec.bits
        };
        let gs = if s0.shape.len() == 2 && s0.shape[1] > 0 {
            cols.div_ceil(s0.shape[1]) as u32
        } else {
            spec.group_size
        };
        let mut all_w = Vec::with_capacity(w0.data.len() * num_experts);
        let mut all_s = Vec::with_capacity(s0.data.len() * num_experts);
        let mut all_b = Vec::with_capacity(s0.data.len() * num_experts);
        for e in 0..num_experts {
            let pe = format!("{per_expert_base}.{e}.{proj_leaf}");
            all_w.extend_from_slice(&store.get(&format!("{pe}.weight"))?.data);
            all_s.extend_from_slice(&store.get(&format!("{pe}.scales"))?.data);
            all_b.extend_from_slice(&store.get(&format!("{pe}.biases"))?.data);
        }
        return DirectExpertWeight::from_affine_quant_bytes(
            ctx,
            &all_w,
            &all_s,
            &all_b,
            bits,
            gs,
            num_experts,
            rows,
            cols,
            is_bf16,
        );
    }

    if store.contains(&s0_name) && w0.dtype == StDtype::U8 {
        let s0 = store.get(&s0_name)?;
        if s0.dtype == StDtype::U8 && s0.data.len() == rows * cols.div_ceil(32) {
            let mut all_w = Vec::with_capacity(w0.data.len() * num_experts);
            let mut all_s = Vec::with_capacity(s0.data.len() * num_experts);
            for e in 0..num_experts {
                let pe = format!("{per_expert_base}.{e}.{proj_leaf}");
                all_w.extend_from_slice(&store.get(&format!("{pe}.weight"))?.data);
                all_s.extend_from_slice(&store.get(&format!("{pe}.scales"))?.data);
            }
            return DirectExpertWeight::from_mxfp4_bytes(
                ctx,
                &all_w,
                &all_s,
                num_experts,
                rows,
                cols,
            );
        }
    }

    if (store.contains(&fp8_s0_name) || (store.contains(&s0_name) && w0.dtype == StDtype::F8_E4M3))
        && matches!(w0.dtype, StDtype::F8_E4M3 | StDtype::U8)
        && w0.data.len() == rows * cols
    {
        let use_inv = store.contains(&fp8_s0_name);
        let s0 = store.get(if use_inv { &fp8_s0_name } else { &s0_name })?;
        let scale_is_ue8m0 = s0.dtype == StDtype::U8;
        let g_per_row = s0.shape.last().copied().unwrap_or(1).max(1);
        let bs = cols.div_ceil(g_per_row) as u32;
        let mut all_w = Vec::with_capacity(rows * cols * num_experts);
        let mut all_s = Vec::new();
        for e in 0..num_experts {
            let pe = format!("{per_expert_base}.{e}.{proj_leaf}");
            all_w.extend_from_slice(&store.get(&format!("{pe}.weight"))?.data);
            let sk = if use_inv {
                format!("{pe}.weight_scale_inv")
            } else {
                format!("{pe}.scales")
            };
            let st = store.get(&sk)?;
            if scale_is_ue8m0 {
                all_s.extend_from_slice(&expand_u8_scales(
                    &st.data,
                    &st.shape,
                    rows,
                    cols,
                    bs as usize,
                ));
            } else {
                let sf = tensor_to_f32_vec(st, &sk)?;
                for v in expand_f32_scales(&sf, &st.shape, rows, cols, bs as usize) {
                    all_s.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        return DirectExpertWeight::from_fp8_bytes(
            ctx,
            &all_w,
            &all_s,
            scale_is_ue8m0,
            bs,
            num_experts,
            rows,
            cols,
        );
    }

    match w0.dtype {
        StDtype::F32 => {
            let mut all = Vec::with_capacity(num_experts * rows * cols);
            for e in 0..num_experts {
                let wn = format!("{per_expert_base}.{e}.{proj_leaf}.weight");
                all.extend_from_slice(&tensor_to_f32_vec(store.get(&wn)?, &wn)?);
            }
            DirectExpertWeight::from_f32_slice(ctx, &all, num_experts, rows, cols)
        }
        StDtype::F16 => {
            let mut all = Vec::with_capacity(num_experts * rows * cols * 2);
            for e in 0..num_experts {
                let wn = format!("{per_expert_base}.{e}.{proj_leaf}.weight");
                all.extend_from_slice(&store.get(&wn)?.data);
            }
            DirectExpertWeight::from_f16_bytes(ctx, &all, num_experts, rows, cols)
        }
        StDtype::BF16 => {
            let mut all = Vec::with_capacity(num_experts * rows * cols * 2);
            for e in 0..num_experts {
                let wn = format!("{per_expert_base}.{e}.{proj_leaf}.weight");
                all.extend_from_slice(&store.get(&wn)?.data);
            }
            DirectExpertWeight::from_bf16_bytes(ctx, &all, num_experts, rows, cols)
        }
        other => Err(MetalError::UnsupportedDtype(format!(
            "unsupported per-expert MoE dtype {other:?} for '{p0}.weight'"
        ))),
    }
}

fn expand_u8_scales(data: &[u8], shape: &[usize], rows: usize, cols: usize, bs: usize) -> Vec<u8> {
    let g_cols = cols.div_ceil(bs.max(1));
    if shape == [rows, g_cols] {
        return data.to_vec();
    }
    let mut out = vec![127u8; rows * g_cols];
    let s_rows = shape.first().copied().unwrap_or(1).max(1);
    let s_cols = shape.get(1).copied().unwrap_or(1).max(1);
    for r in 0..rows {
        let sr = (r / bs.max(1)).min(s_rows - 1);
        for c in 0..g_cols {
            let sc = c.min(s_cols - 1);
            if let Some(&v) = data.get(sr * s_cols + sc) {
                out[r * g_cols + c] = v;
            }
        }
    }
    out
}

fn expand_f32_scales(
    data: &[f32],
    shape: &[usize],
    rows: usize,
    cols: usize,
    bs: usize,
) -> Vec<f32> {
    let g_cols = cols.div_ceil(bs.max(1));
    if shape == [rows, g_cols] {
        return data.to_vec();
    }
    let mut out = vec![1.0f32; rows * g_cols];
    let s_rows = shape.first().copied().unwrap_or(1).max(1);
    let s_cols = shape.get(1).copied().unwrap_or(1).max(1);
    for r in 0..rows {
        let sr = if s_rows == rows {
            r
        } else {
            (r / bs.max(1)).min(s_rows - 1)
        };
        for c in 0..g_cols {
            let sc = c.min(s_cols - 1);
            if let Some(&v) = data.get(sr * s_cols + sc) {
                out[r * g_cols + c] = v;
            }
        }
    }
    out
}

impl DirectMetalDecoder {
    /// Load a SafeTensors checkpoint directory (`llama`, `qwen2`, `qwen3`,
    /// `qwen3_moe`, `mistral`, `mixtral`, `gemma2`, `gemma3`, `phi3`, `phi4`)
    /// directly into Metal buffers without MLX graph construction or CPU
    /// dequantization of quantized layers.
    pub fn from_safetensors_dir(
        ctx: Arc<MetalContext>,
        model_dir: impl AsRef<Path>,
        max_seq_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg_raw = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| MetalError::InvalidConfig(format!("failed to read config.json: {e}")))?;
        let root_json = crate::dispatcher::config_value(&cfg_raw)
            .map_err(|e| MetalError::InvalidConfig(format!("invalid config.json: {e}")))?;
        // Unwrap nested `text_config` for multimodal Gemma3 checkpoints if present.
        let cfg_json = root_json.get("text_config").unwrap_or(&root_json);

        let model_type = cfg_json
            .get("model_type")
            .or_else(|| root_json.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(
            model_type.as_str(),
            "llama"
                | "qwen2"
                | "qwen3"
                | "qwen3_moe"
                | "mistral"
                | "mixtral"
                | "gemma2"
                | "gemma3"
                | "gemma3_text"
                | "phi3"
                | "phi4"
        ) {
            return Err(MetalError::InvalidConfig(format!(
                "DirectMetalDecoder does not support SafeTensors model_type '{model_type}'"
            )));
        }

        let is_gemma = matches!(model_type.as_str(), "gemma2" | "gemma3" | "gemma3_text");
        let is_gemma3 = matches!(model_type.as_str(), "gemma3" | "gemma3_text");
        let is_gemma2 = model_type == "gemma2";

        let u = |key: &str| -> Result<usize> {
            cfg_json
                .get(key)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| MetalError::InvalidConfig(format!("config.json missing '{key}'")))
        };
        let hidden_size = u("hidden_size")?;
        let num_heads = u("num_attention_heads")?;
        let num_kv_heads = cfg_json
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .map_or(num_heads, |v| v as usize);
        let head_dim = cfg_json
            .get("head_dim")
            .and_then(Value::as_u64)
            .map_or(hidden_size / num_heads, |v| v as usize);
        let partial_rotary = cfg_json
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let rotary_dim = ((head_dim as f64) * partial_rotary).round() as usize;
        let rotary_dim = (rotary_dim / 2 * 2).clamp(2, head_dim);

        let num_experts = cfg_json
            .get("num_experts")
            .or_else(|| cfg_json.get("num_local_experts"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let top_k = cfg_json
            .get("num_experts_per_tok")
            .and_then(Value::as_u64)
            .unwrap_or(if num_experts > 0 { 2 } else { 0 }) as usize;
        let moe_inter = cfg_json
            .get("moe_intermediate_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                cfg_json
                    .get("intermediate_size")
                    .and_then(Value::as_u64)
                    .unwrap_or(hidden_size as u64 * 4) as usize
            });
        let intermediate_size = cfg_json
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(moe_inter);
        let norm_topk_prob = cfg_json
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let decoder_sparse_step = cfg_json
            .get("decoder_sparse_step")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let mlp_only_layers: Vec<usize> = cfg_json
            .get("mlp_only_layers")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();

        let attn_scale_override = cfg_json
            .get("query_pre_attn_scalar")
            .and_then(Value::as_f64)
            .map_or(0.0f32, |q| (q as f32).sqrt().recip());
        let embed_scale = if is_gemma {
            (hidden_size as f32).sqrt()
        } else {
            1.0
        };
        let sliding_window = cfg_json
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let sliding_window_pattern = cfg_json
            .get("sliding_window_pattern")
            .and_then(Value::as_u64)
            .unwrap_or(6)
            .max(1) as usize;
        let rope_base = cfg_json
            .get("rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(if is_gemma3 { 1_000_000.0 } else { 10_000.0 })
            as f32;
        let rope_local_base = cfg_json
            .get("rope_local_base_freq")
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0) as f32;

        let dm_cfg = DirectMetalConfig {
            vocab_size: u("vocab_size")?,
            hidden_size,
            intermediate_size,
            num_hidden_layers: u("num_hidden_layers")?,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rotary_dim,
            rms_norm_eps: cfg_json
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(if is_gemma { 1e-6 } else { 1e-5 }) as f32,
            rope_base,
            rope_scale: 1.0,
            rope_traditional: false,
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 256),
            kv_dtype,
            sliding_window,
            attn_softcap: cfg_json
                .get("attn_logit_softcapping")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
            attn_scale_override,
            embed_scale,
            final_logit_softcap: cfg_json
                .get("final_logit_softcapping")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
            swiglu_limit: 0.0,
            use_gelu_mlp: is_gemma,
            activation_dtype: DirectActivationDtype::F32,
        };
        dm_cfg.validate()?;

        let store = TensorStore::load_dir(dir)?;
        // Multimodal checkpoints prefix language model weights with `language_model.model.*`.
        let model_root = if store.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };
        let lm_head_key = if store.contains("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else {
            "lm_head"
        };

        let embed_tokens = Arc::new(load_weight(
            &ctx,
            &store,
            &root_json,
            &format!("{model_root}.embed_tokens"),
            dm_cfg.vocab_size,
            dm_cfg.hidden_size,
        )?);
        let final_norm = load_norm(
            &ctx,
            &store,
            &format!("{model_root}.norm.weight"),
            dm_cfg.hidden_size,
            is_gemma,
        )?;
        let lm_head = if store.contains(&format!("{lm_head_key}.weight")) {
            Arc::new(load_weight(
                &ctx,
                &store,
                &root_json,
                lm_head_key,
                dm_cfg.vocab_size,
                dm_cfg.hidden_size,
            )?)
        } else {
            Arc::clone(&embed_tokens)
        };

        let q_dim = dm_cfg.num_attention_heads * dm_cfg.head_dim;
        let kv_dim = dm_cfg.num_key_value_heads * dm_cfg.head_dim;
        let mut layers = Vec::with_capacity(dm_cfg.num_hidden_layers);

        for l in 0..dm_cfg.num_hidden_layers {
            let p = format!("{model_root}.layers.{l}");
            let qn_name = format!("{p}.self_attn.q_norm.weight");
            let kn_name = format!("{p}.self_attn.k_norm.weight");
            let q_norm = if store.contains(&qn_name) {
                Some(load_norm(
                    &ctx,
                    &store,
                    &qn_name,
                    dm_cfg.head_dim,
                    is_gemma,
                )?)
            } else {
                None
            };
            let k_norm = if store.contains(&kn_name) {
                Some(load_norm(
                    &ctx,
                    &store,
                    &kn_name,
                    dm_cfg.head_dim,
                    is_gemma,
                )?)
            } else {
                None
            };

            // Support both separate Q/K/V and Phi3/Phi4 fused `qkv_proj`!
            let qkv_prefix = format!("{p}.self_attn.qkv_proj");
            let (q_proj, k_proj, v_proj, q_bias, k_bias, v_bias) = if store
                .contains(&format!("{qkv_prefix}.weight"))
            {
                let tot = q_dim + 2 * kv_dim;
                let qp = load_weight_from_slice(
                    &ctx,
                    &store,
                    &root_json,
                    &qkv_prefix,
                    0,
                    q_dim,
                    tot,
                    dm_cfg.hidden_size,
                )?;
                let kp = load_weight_from_slice(
                    &ctx,
                    &store,
                    &root_json,
                    &qkv_prefix,
                    q_dim,
                    kv_dim,
                    tot,
                    dm_cfg.hidden_size,
                )?;
                let vp = load_weight_from_slice(
                    &ctx,
                    &store,
                    &root_json,
                    &qkv_prefix,
                    q_dim + kv_dim,
                    kv_dim,
                    tot,
                    dm_cfg.hidden_size,
                )?;
                let qkv_b_name = format!("{qkv_prefix}.bias");
                let (qb, kb, vb) = if store.contains(&qkv_b_name) {
                    let b_all = tensor_to_f32_vec(store.get(&qkv_b_name)?, &qkv_b_name)?;
                    if b_all.len() != tot {
                        return Err(MetalError::InvalidConfig(format!(
                            "fused qkv bias len {} != {tot}",
                            b_all.len()
                        )));
                    }
                    (
                        Some(MetalBuffer::from_slice(
                            &ctx,
                            &b_all[0..q_dim],
                            BufferUsage::GpuReadOnly,
                        )?),
                        Some(MetalBuffer::from_slice(
                            &ctx,
                            &b_all[q_dim..q_dim + kv_dim],
                            BufferUsage::GpuReadOnly,
                        )?),
                        Some(MetalBuffer::from_slice(
                            &ctx,
                            &b_all[q_dim + kv_dim..tot],
                            BufferUsage::GpuReadOnly,
                        )?),
                    )
                } else {
                    (None, None, None)
                };
                (qp, kp, vp, qb, kb, vb)
            } else {
                let qp = load_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{p}.self_attn.q_proj"),
                    q_dim,
                    dm_cfg.hidden_size,
                )?;
                let kp = load_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{p}.self_attn.k_proj"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?;
                let vp = load_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{p}.self_attn.v_proj"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?;
                let qb = load_opt_bias(&ctx, &store, &format!("{p}.self_attn.q_proj.bias"), q_dim)?;
                let kb =
                    load_opt_bias(&ctx, &store, &format!("{p}.self_attn.k_proj.bias"), kv_dim)?;
                let vb =
                    load_opt_bias(&ctx, &store, &format!("{p}.self_attn.v_proj.bias"), kv_dim)?;
                (qp, kp, vp, qb, kb, vb)
            };

            let o_proj = load_weight(
                &ctx,
                &store,
                &root_json,
                &format!("{p}.self_attn.o_proj"),
                dm_cfg.hidden_size,
                q_dim,
            )?;
            let o_bias = load_opt_bias(
                &ctx,
                &store,
                &format!("{p}.self_attn.o_proj.bias"),
                dm_cfg.hidden_size,
            )?;

            let input_norm = load_norm(
                &ctx,
                &store,
                &format!("{p}.input_layernorm.weight"),
                dm_cfg.hidden_size,
                is_gemma,
            )?;
            let post_attn_norm = load_norm(
                &ctx,
                &store,
                &format!("{p}.post_attention_layernorm.weight"),
                dm_cfg.hidden_size,
                is_gemma,
            )?;
            let pre_ffn_name = format!("{p}.pre_feedforward_layernorm.weight");
            let post_ffn_name = format!("{p}.post_feedforward_layernorm.weight");
            let pre_feedforward_norm = if store.contains(&pre_ffn_name) {
                Some(load_norm(
                    &ctx,
                    &store,
                    &pre_ffn_name,
                    dm_cfg.hidden_size,
                    is_gemma,
                )?)
            } else {
                None
            };
            let post_feedforward_norm = if store.contains(&post_ffn_name) {
                Some(load_norm(
                    &ctx,
                    &store,
                    &post_ffn_name,
                    dm_cfg.hidden_size,
                    is_gemma,
                )?)
            } else {
                None
            };

            // Determine whether this layer is MoE or Dense.
            let is_moe_layer = num_experts > 0
                && !mlp_only_layers.contains(&l)
                && (l + 1).is_multiple_of(decoder_sparse_step)
                && (store.contains(&format!("{p}.mlp.gate.weight"))
                    || store.contains(&format!("{p}.block_sparse_moe.gate.weight")));

            let mlp = if is_moe_layer {
                let (moe_root, is_mixtral) =
                    if store.contains(&format!("{p}.block_sparse_moe.gate.weight")) {
                        (format!("{p}.block_sparse_moe"), true)
                    } else {
                        (format!("{p}.mlp"), false)
                    };
                let router = load_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{moe_root}.gate"),
                    num_experts,
                    dm_cfg.hidden_size,
                )?;
                let (gate_leaf, up_leaf, down_leaf) = if is_mixtral {
                    ("w1", "w3", "w2")
                } else {
                    ("gate_proj", "up_proj", "down_proj")
                };
                let gate_exps = load_expert_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{moe_root}.switch_mlp.gate_proj"),
                    &format!("{moe_root}.experts"),
                    gate_leaf,
                    num_experts,
                    moe_inter,
                    dm_cfg.hidden_size,
                )?;
                let up_exps = load_expert_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{moe_root}.switch_mlp.up_proj"),
                    &format!("{moe_root}.experts"),
                    up_leaf,
                    num_experts,
                    moe_inter,
                    dm_cfg.hidden_size,
                )?;
                let down_exps = load_expert_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{moe_root}.switch_mlp.down_proj"),
                    &format!("{moe_root}.experts"),
                    down_leaf,
                    num_experts,
                    dm_cfg.hidden_size,
                    moe_inter,
                )?;
                let shared_prefix = format!("{moe_root}.shared_expert");
                let shared_expert = if store.contains(&format!("{shared_prefix}.gate_proj.weight"))
                {
                    let se_inter = cfg_json
                        .get("shared_expert_intermediate_size")
                        .and_then(Value::as_u64)
                        .map_or(moe_inter, |v| v as usize);
                    Some(DirectDenseMlpWeights {
                        gate_proj: load_weight(
                            &ctx,
                            &store,
                            &root_json,
                            &format!("{shared_prefix}.gate_proj"),
                            se_inter,
                            dm_cfg.hidden_size,
                        )?,
                        up_proj: load_weight(
                            &ctx,
                            &store,
                            &root_json,
                            &format!("{shared_prefix}.up_proj"),
                            se_inter,
                            dm_cfg.hidden_size,
                        )?,
                        down_proj: load_weight(
                            &ctx,
                            &store,
                            &root_json,
                            &format!("{shared_prefix}.down_proj"),
                            dm_cfg.hidden_size,
                            se_inter,
                        )?,
                    })
                } else {
                    None
                };
                DirectMlpWeights::Moe(Box::new(DirectMoeWeights {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_expert,
                    num_experts,
                    top_k,
                    moe_intermediate_size: moe_inter,
                    norm_topk_prob,
                }))
            } else {
                // Support both separate gate/up and Phi3/Phi4 fused `gate_up_proj`!
                let gu_prefix = format!("{p}.mlp.gate_up_proj");
                let (gate_proj, up_proj) = if store.contains(&format!("{gu_prefix}.weight")) {
                    let tot = dm_cfg.intermediate_size * 2;
                    let gp = load_weight_from_slice(
                        &ctx,
                        &store,
                        &root_json,
                        &gu_prefix,
                        0,
                        dm_cfg.intermediate_size,
                        tot,
                        dm_cfg.hidden_size,
                    )?;
                    let up = load_weight_from_slice(
                        &ctx,
                        &store,
                        &root_json,
                        &gu_prefix,
                        dm_cfg.intermediate_size,
                        dm_cfg.intermediate_size,
                        tot,
                        dm_cfg.hidden_size,
                    )?;
                    (gp, up)
                } else {
                    (
                        load_weight(
                            &ctx,
                            &store,
                            &root_json,
                            &format!("{p}.mlp.gate_proj"),
                            dm_cfg.intermediate_size,
                            dm_cfg.hidden_size,
                        )?,
                        load_weight(
                            &ctx,
                            &store,
                            &root_json,
                            &format!("{p}.mlp.up_proj"),
                            dm_cfg.intermediate_size,
                            dm_cfg.hidden_size,
                        )?,
                    )
                };
                let down_proj = load_weight(
                    &ctx,
                    &store,
                    &root_json,
                    &format!("{p}.mlp.down_proj"),
                    dm_cfg.hidden_size,
                    dm_cfg.intermediate_size,
                )?;
                DirectMlpWeights::Dense(Box::new(DirectDenseMlpWeights {
                    gate_proj,
                    up_proj,
                    down_proj,
                }))
            };

            // Per-layer sliding window & RoPE base overrides for Gemma2/Gemma3.
            let (sliding_window_override, rope_base_override) = if is_gemma3 {
                let is_global = (l + 1).is_multiple_of(sliding_window_pattern);
                if is_global {
                    (Some(0), Some(rope_base))
                } else {
                    (Some(sliding_window), Some(rope_local_base))
                }
            } else if is_gemma2 {
                let is_sliding = l.is_multiple_of(2);
                (Some(if is_sliding { sliding_window } else { 0 }), None)
            } else {
                (None, None)
            };

            layers.push(DirectLayerWeights {
                input_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                o_bias,
                post_attn_norm,
                pre_feedforward_norm,
                post_feedforward_norm,
                mlp,
                q_norm,
                k_norm,
                sliding_window_override,
                rope_base_override,
            });
        }

        Self::new_with_embed_weight(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }
}
