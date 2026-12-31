//! Zero-dequant GGUF checkpoint loading for [`DirectMetalDecoder`].

use std::path::Path;
use std::sync::Arc;

use pmetal_gguf::{GgmlType, GgufModel};
use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::KvCacheDtype;

use super::{DirectLayerWeights, DirectMetalConfig, DirectMetalDecoder, DirectWeight};
use crate::gguf_metal_linear::{GgufMetalLinear, ggml_type_to_metal};
use crate::weight_format::{
    GgufModelConfig, GgufPackedTensor, gguf_shape_to_i32, resolve_gguf_path,
};

impl DirectMetalDecoder {
    /// Load a dense `llama`, `qwen2`, `qwen3`, or `mistral` GGUF checkpoint
    /// directly onto Metal with zero CPU dequantization across all 23 GGML
    /// block formats (and zero-expansion `F16`/`BF16` weights).
    ///
    /// Returns `Err(MetalError::InvalidConfig(_))` for unsupported architectures,
    /// MoE layers, QKV biases, or scaled/partial RoPE so callers can fall back
    /// cleanly to `DynamicModel::load_gguf`.
    pub fn from_gguf_path(
        ctx: Arc<MetalContext>,
        path: impl AsRef<Path>,
        max_seq_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<Self> {
        let gguf_path = resolve_gguf_path(path.as_ref())
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF path: {e}")))?;
        let model = GgufModel::open(&gguf_path)
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF open: {e}")))?;
        let gguf_cfg = GgufModelConfig::from_gguf(model.metadata_content())
            .map_err(|e| MetalError::InvalidConfig(format!("GGUF config: {e}")))?;
        let arch = gguf_cfg.architecture.trim().to_ascii_lowercase();
        if !matches!(arch.as_str(), "llama" | "qwen2" | "qwen3" | "mistral") {
            return Err(MetalError::InvalidConfig(format!(
                "DirectMetalDecoder does not support GGUF architecture '{arch}'"
            )));
        }
        if gguf_cfg.num_experts.unwrap_or(0) > 0 {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support MoE GGUF checkpoints".into(),
            ));
        }
        if gguf_cfg.rope_scaling.is_some() || model.tensor_info("rope_freqs.weight").is_some() {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support scaled or frequency_factors RoPE".into(),
            ));
        }
        if model.tensor_names().any(|n| {
            n.ends_with(".attn_q.bias")
                || n.ends_with(".attn_k.bias")
                || n.ends_with(".attn_v.bias")
                || n.ends_with(".attn_output.bias")
        }) {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support GGUF attention biases".into(),
            ));
        }

        let num_heads = gguf_cfg.num_attention_heads as usize;
        let num_kv_heads = gguf_cfg
            .num_kv_heads
            .unwrap_or(gguf_cfg.num_attention_heads) as usize;
        let head_dim = gguf_cfg
            .head_dim
            .unwrap_or(gguf_cfg.hidden_size / gguf_cfg.num_attention_heads)
            as usize;
        if gguf_cfg
            .rope_dimension_count
            .is_some_and(|rd| rd as usize != head_dim)
        {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder requires full-dimension RoPE".into(),
            ));
        }
        let dm_cfg = DirectMetalConfig {
            vocab_size: gguf_cfg.vocab_size as usize,
            hidden_size: gguf_cfg.hidden_size as usize,
            intermediate_size: gguf_cfg.intermediate_size as usize,
            num_hidden_layers: gguf_cfg.num_hidden_layers as usize,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rms_norm_eps: gguf_cfg.rms_norm_eps,
            rope_base: gguf_cfg.rope_theta,
            rope_scale: 1.0,
            // llama.cpp permutes Q/K rows for interleaved RoPE in `llama` GGUFs.
            rope_traditional: arch == "llama",
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 64),
            kv_dtype,
            sliding_window: gguf_cfg.sliding_window.unwrap_or(0).max(0) as usize,
            attn_softcap: gguf_cfg.attn_logit_softcapping.unwrap_or(0.0),
            swiglu_limit: 0.0,
        };
        dm_cfg.validate()?;

        let load_f32_tensor = |name: &str, expected_shape: &[i32]| -> Result<Vec<f32>> {
            let info = model.tensor_info(name).ok_or_else(|| {
                MetalError::InvalidConfig(format!("missing GGUF tensor '{name}'"))
            })?;
            let shape = gguf_shape_to_i32(&info.dimensions, name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF shape '{name}': {e}")))?;
            if shape != expected_shape {
                return Err(MetalError::InvalidConfig(format!(
                    "GGUF tensor '{name}' shape {shape:?} != expected {expected_shape:?}"
                )));
            }
            let bytes = model
                .tensor_data(name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF data '{name}': {e}")))?;
            pmetal_gguf::dequant::dequantize(bytes, info.dtype, &shape)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF dequant '{name}': {e}")))
        };
        let load_norm = |name: &str, len: usize| -> Result<MetalBuffer<f32>> {
            let vec = load_f32_tensor(name, &[len as i32])?;
            MetalBuffer::from_slice(&ctx, &vec, BufferUsage::GpuReadOnly)
        };
        let load_proj = |name: &str, rows: usize, cols: usize| -> Result<DirectWeight> {
            let info = model.tensor_info(name).ok_or_else(|| {
                MetalError::InvalidConfig(format!("missing GGUF tensor '{name}'"))
            })?;
            let shape = gguf_shape_to_i32(&info.dimensions, name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF shape '{name}': {e}")))?;
            if shape != [rows as i32, cols as i32] {
                return Err(MetalError::InvalidConfig(format!(
                    "GGUF tensor '{name}' shape {shape:?} != expected [{rows}, {cols}]"
                )));
            }
            let bytes = model
                .tensor_data(name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF data '{name}': {e}")))?;
            if ggml_type_to_metal(info.dtype).is_some() {
                let packed = GgufPackedTensor::from_owned(
                    name.to_string(),
                    info.dtype,
                    shape,
                    bytes.to_vec(),
                );
                Ok(DirectWeight::Gguf(GgufMetalLinear::from_packed_tensor(
                    Arc::clone(&ctx),
                    &packed,
                )?))
            } else if info.dtype == GgmlType::F16 {
                DirectWeight::from_f16_bytes(&ctx, bytes, rows, cols)
            } else if info.dtype == GgmlType::Bf16 {
                DirectWeight::from_bf16_bytes(&ctx, bytes, rows, cols)
            } else {
                let floats =
                    pmetal_gguf::dequant::dequantize(bytes, info.dtype, &shape).map_err(|e| {
                        MetalError::InvalidConfig(format!("GGUF dequant '{name}': {e}"))
                    })?;
                DirectWeight::from_f32_slice(&ctx, &floats, rows, cols)
            }
        };

        let embed_info = model.tensor_info("token_embd.weight").ok_or_else(|| {
            MetalError::InvalidConfig("missing GGUF tensor 'token_embd.weight'".into())
        })?;
        let embed_vec = load_f32_tensor(
            "token_embd.weight",
            &[dm_cfg.vocab_size as i32, dm_cfg.hidden_size as i32],
        )?;
        let embed_tokens = MetalBuffer::from_slice(&ctx, &embed_vec, BufferUsage::GpuReadOnly)?;
        let final_norm = load_norm("output_norm.weight", dm_cfg.hidden_size)?;
        let lm_head = if model.tensor_info("output.weight").is_some() {
            load_proj("output.weight", dm_cfg.vocab_size, dm_cfg.hidden_size)?
        } else if matches!(embed_info.dtype, GgmlType::F16 | GgmlType::Bf16)
            || ggml_type_to_metal(embed_info.dtype).is_some()
        {
            load_proj("token_embd.weight", dm_cfg.vocab_size, dm_cfg.hidden_size)?
        } else {
            DirectWeight::from_f32_slice(&ctx, &embed_vec, dm_cfg.vocab_size, dm_cfg.hidden_size)?
        };

        let q_dim = dm_cfg.num_attention_heads * dm_cfg.head_dim;
        let kv_dim = dm_cfg.num_key_value_heads * dm_cfg.head_dim;
        let mut layers = Vec::with_capacity(dm_cfg.num_hidden_layers);
        for l in 0..dm_cfg.num_hidden_layers {
            let qn_name = format!("blk.{l}.attn_q_norm.weight");
            let kn_name = format!("blk.{l}.attn_k_norm.weight");
            let q_norm = if model.tensor_info(&qn_name).is_some() {
                Some(load_norm(&qn_name, dm_cfg.head_dim)?)
            } else {
                None
            };
            let k_norm = if model.tensor_info(&kn_name).is_some() {
                Some(load_norm(&kn_name, dm_cfg.head_dim)?)
            } else {
                None
            };
            layers.push(DirectLayerWeights {
                input_norm: load_norm(&format!("blk.{l}.attn_norm.weight"), dm_cfg.hidden_size)?,
                q_proj: load_proj(&format!("blk.{l}.attn_q.weight"), q_dim, dm_cfg.hidden_size)?,
                k_proj: load_proj(
                    &format!("blk.{l}.attn_k.weight"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                v_proj: load_proj(
                    &format!("blk.{l}.attn_v.weight"),
                    kv_dim,
                    dm_cfg.hidden_size,
                )?,
                o_proj: load_proj(
                    &format!("blk.{l}.attn_output.weight"),
                    dm_cfg.hidden_size,
                    q_dim,
                )?,
                post_attn_norm: load_norm(&format!("blk.{l}.ffn_norm.weight"), dm_cfg.hidden_size)?,
                gate_proj: load_proj(
                    &format!("blk.{l}.ffn_gate.weight"),
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                up_proj: load_proj(
                    &format!("blk.{l}.ffn_up.weight"),
                    dm_cfg.intermediate_size,
                    dm_cfg.hidden_size,
                )?,
                down_proj: load_proj(
                    &format!("blk.{l}.ffn_down.weight"),
                    dm_cfg.hidden_size,
                    dm_cfg.intermediate_size,
                )?,
                q_norm,
                k_norm,
            });
        }
        Self::new(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }
}
