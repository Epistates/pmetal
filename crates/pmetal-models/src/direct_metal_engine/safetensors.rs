//! Direct SafeTensors checkpoint loading for [`DirectMetalDecoder`].
//!
//! Supports dense `llama`, `qwen2`, `qwen3`, and `mistral` checkpoints stored
//! as a single `model.safetensors` or sharded `model.safetensors.index.json`:
//! - Unquantized `F32`, `F16`, and `BF16` weights (zero-expansion `F16`/`BF16`)
//! - MLX `AffineQuant` (`*.weight` + `*.scales` + `*.biases`, including
//!   quantized `embed_tokens` and tied or separate quantized `lm_head`)
//! - OCP `Mxfp4` (`*.weight` E2M1 nibbles + `*.scales` UE8M0 bytes)
//! - Block-scaled `Fp8E4m3` (`*.weight` + `*.weight_scale_inv` / `*.scales`)

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::KvCacheDtype;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde_json::Value;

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

    fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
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
    }
}

fn load_norm(
    ctx: &MetalContext,
    store: &TensorStore,
    name: &str,
    len: usize,
) -> Result<MetalBuffer<f32>> {
    let t = store.get(name)?;
    if t.shape != [len] {
        return Err(MetalError::InvalidConfig(format!(
            "norm tensor '{name}' shape {:?} != [{len}]",
            t.shape
        )));
    }
    let vals = tensor_to_f32_vec(t, name)?;
    MetalBuffer::from_slice(ctx, &vals, BufferUsage::GpuReadOnly)
}

fn load_weight(
    ctx: &MetalContext,
    store: &TensorStore,
    config: &Value,
    module_prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<DirectWeight> {
    let w_name = format!("{module_prefix}.weight");
    let s_name = format!("{module_prefix}.scales");
    let b_name = format!("{module_prefix}.biases");
    let fp8_scale_name = format!("{module_prefix}.weight_scale_inv");

    let w_t = store.get(&w_name)?;

    // 1. MLX quantized triple (AffineQuant) or pair (Mxfp4)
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
            let infer_bits =
                if w_t.dtype == StDtype::U32 && w_t.shape.len() == 2 && w_t.shape[0] == rows {
                    let packed_words = w_t.shape[1];
                    let b = (packed_words * 32) / cols.max(1);
                    if matches!(b, 2 | 3 | 4 | 5 | 6 | 8) && (cols * b).div_ceil(32) == packed_words
                    {
                        b as u8
                    } else {
                        spec.bits
                    }
                } else {
                    spec.bits
                };
            let infer_gs = if s_t.shape.len() == 2 && s_t.shape[0] == rows && s_t.shape[1] > 0 {
                cols.div_ceil(s_t.shape[1]) as u32
            } else {
                spec.group_size
            };
            return DirectWeight::from_affine_quant_bytes(
                ctx, &w_t.data, &s_t.data, &b_t.data, infer_bits, infer_gs, rows, cols, is_bf16,
            );
        }

        // MXFP4 (`U8` packed nibbles + `U8` UE8M0 scales)
        let spec = parse_quant_spec(config, module_prefix);
        if (spec.is_mxfp4 || w_t.dtype == StDtype::U8) && s_t.dtype == StDtype::U8 {
            let expected_w = rows * cols.div_ceil(2);
            let expected_s = rows * cols.div_ceil(32);
            if w_t.data.len() != expected_w {
                return Err(MetalError::BufferSizeMismatch {
                    expected: expected_w,
                    actual: w_t.data.len(),
                });
            }
            if s_t.data.len() == expected_s {
                return Ok(DirectWeight::Mxfp4 {
                    weights: MetalBuffer::from_slice(ctx, &w_t.data, BufferUsage::GpuReadOnly)?,
                    scales_ue8m0: MetalBuffer::from_slice(
                        ctx,
                        &s_t.data,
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
        && w_t.data.len() == rows * cols
    {
        let s_t = store.get(sk)?;
        let scale_is_ue8m0 = s_t.dtype == StDtype::U8;
        let (scale_bytes, block_size) = if scale_is_ue8m0 {
            let g_per_row = s_t.shape.last().copied().unwrap_or(1).max(1);
            let bs = cols.div_ceil(g_per_row) as u32;
            (
                expand_u8_scales(&s_t.data, &s_t.shape, rows, cols, bs as usize),
                bs,
            )
        } else {
            let f32_scales = tensor_to_f32_vec(s_t, sk)?;
            let g_per_row = s_t.shape.last().copied().unwrap_or(1).max(1);
            let bs = cols.div_ceil(g_per_row) as u32;
            let expanded = expand_f32_scales(&f32_scales, &s_t.shape, rows, cols, bs as usize);
            let bytes = expanded.into_iter().flat_map(f32::to_le_bytes).collect();
            (bytes, bs)
        };
        return Ok(DirectWeight::Fp8E4m3 {
            weights: MetalBuffer::from_slice(ctx, &w_t.data, BufferUsage::GpuReadOnly)?,
            scales: MetalBuffer::from_slice(ctx, &scale_bytes, BufferUsage::GpuReadOnly)?,
            scale_is_ue8m0,
            block_size,
            rows,
            cols,
        });
    }

    // 3. Dense unquantized weights (`F32`, `F16`, `BF16`)
    if w_t.shape != [rows, cols] {
        return Err(MetalError::InvalidConfig(format!(
            "tensor '{w_name}' shape {:?} != [{rows}, {cols}]",
            w_t.shape
        )));
    }
    match w_t.dtype {
        StDtype::F32 => {
            let vals = tensor_to_f32_vec(w_t, &w_name)?;
            DirectWeight::from_f32_slice(ctx, &vals, rows, cols)
        }
        StDtype::F16 => DirectWeight::from_f16_bytes(ctx, &w_t.data, rows, cols),
        StDtype::BF16 => DirectWeight::from_bf16_bytes(ctx, &w_t.data, rows, cols),
        other => Err(MetalError::UnsupportedDtype(format!(
            "unsupported SafeTensors weight dtype {other:?} for '{w_name}'"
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
    /// Load a dense `llama`, `qwen2`, `qwen3`, or `mistral` SafeTensors
    /// checkpoint directory directly into Metal buffers without MLX graph
    /// construction or CPU dequantization of quantized layers.
    pub fn from_safetensors_dir(
        ctx: Arc<MetalContext>,
        model_dir: impl AsRef<Path>,
        max_seq_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg_raw = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| MetalError::InvalidConfig(format!("failed to read config.json: {e}")))?;
        let cfg_json = crate::dispatcher::config_value(&cfg_raw)
            .map_err(|e| MetalError::InvalidConfig(format!("invalid config.json: {e}")))?;

        let model_type = cfg_json
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(model_type.as_str(), "llama" | "qwen2" | "qwen3" | "mistral") {
            return Err(MetalError::InvalidConfig(format!(
                "DirectMetalDecoder does not support SafeTensors model_type '{model_type}'"
            )));
        }
        if cfg_json
            .get("num_local_experts")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0
        {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support MoE SafeTensors checkpoints".into(),
            ));
        }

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
        let dm_cfg = DirectMetalConfig {
            vocab_size: u("vocab_size")?,
            hidden_size,
            intermediate_size: u("intermediate_size")?,
            num_hidden_layers: u("num_hidden_layers")?,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rms_norm_eps: cfg_json
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-5) as f32,
            rope_base: cfg_json
                .get("rope_theta")
                .and_then(Value::as_f64)
                .unwrap_or(10_000.0) as f32,
            rope_scale: 1.0,
            rope_traditional: false,
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 64),
            kv_dtype,
            sliding_window: cfg_json
                .get("sliding_window")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            attn_softcap: cfg_json
                .get("attn_logit_softcapping")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
            swiglu_limit: 0.0,
        };
        dm_cfg.validate()?;

        let store = TensorStore::load_dir(dir)?;
        if store.keys().any(|k| {
            k.ends_with(".q_proj.bias")
                || k.ends_with(".k_proj.bias")
                || k.ends_with(".v_proj.bias")
                || k.ends_with(".o_proj.bias")
        }) {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support SafeTensors attention biases".into(),
            ));
        }

        let embed_tokens = Arc::new(load_weight(
            &ctx,
            &store,
            &cfg_json,
            "model.embed_tokens",
            dm_cfg.vocab_size,
            dm_cfg.hidden_size,
        )?);
        let final_norm = load_norm(&ctx, &store, "model.norm.weight", dm_cfg.hidden_size)?;
        let lm_head = if store.contains("lm_head.weight") {
            Arc::new(load_weight(
                &ctx,
                &store,
                &cfg_json,
                "lm_head",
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
            let p = format!("model.layers.{l}");
            let qn_name = format!("{p}.self_attn.q_norm.weight");
            let kn_name = format!("{p}.self_attn.k_norm.weight");
            let q_norm = if store.contains(&qn_name) {
                Some(load_norm(&ctx, &store, &qn_name, dm_cfg.head_dim)?)
            } else {
                None
            };
            let k_norm = if store.contains(&kn_name) {
                Some(load_norm(&ctx, &store, &kn_name, dm_cfg.head_dim)?)
            } else {
                None
            };
            layers.push(DirectLayerWeights {
                input_norm: load_norm(
                    &ctx,
                    &store,
                    &format!("{p}.input_layernorm.weight"),
                    dm_cfg.hidden_size,
                )?,
                q_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.self_attn.q_proj"),
                    q_dim,
                    dm_cfg.hidden_size,
                )?,
                k_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.self_attn.k_proj"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                v_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.self_attn.v_proj"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                o_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.self_attn.o_proj"),
                    dm_cfg.hidden_size,
                    q_dim,
                )?,
                post_attn_norm: load_norm(
                    &ctx,
                    &store,
                    &format!("{p}.post_attention_layernorm.weight"),
                    dm_cfg.hidden_size,
                )?,
                gate_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.mlp.gate_proj"),
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                up_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.mlp.up_proj"),
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                down_proj: load_weight(
                    &ctx,
                    &store,
                    &cfg_json,
                    &format!("{p}.mlp.down_proj"),
                    dm_cfg.hidden_size,
                    dm_cfg.intermediate_size,
                )?,
                q_norm,
                k_norm,
            });
        }

        Self::new_with_embed_weight(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }
}
