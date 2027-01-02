//! Zero-dequant GGUF checkpoint loading for [`DirectMetalDecoder`].
//!
//! Supports dense and MoE GGUFs (`llama`, `qwen2`, `qwen3`, `qwen3moe`,
//! `mistral`, `gemma2`, `gemma3`, `phi3`) across all 23 GGML block formats
//! plus zero-expansion `F16`/`BF16`, QKV/O biases, QK-Norm, partial RoPE,
//! Gemma2/3 4-norm sandwich layers, and GPU-indirect MoE experts.

use std::path::Path;
use std::sync::Arc;

use pmetal_gguf::{GgmlType, GgufModel};
use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::error::{MetalError, Result};
use pmetal_metal::kernels::direct_llm::{DirectActivationDtype, KvCacheDtype};

use super::moe::{DirectDenseMlpWeights, DirectExpertWeight, DirectMlpWeights, DirectMoeWeights};
use super::{DirectLayerWeights, DirectMetalConfig, DirectMetalDecoder, DirectWeight};
use crate::gguf_metal_linear::{GgufMetalLinear, ggml_type_to_metal};
use crate::weight_format::{
    GgufModelConfig, GgufPackedTensor, gguf_shape_to_i32, resolve_gguf_path,
};

impl DirectMetalDecoder {
    /// Load a `llama`, `qwen2`, `qwen3`, `qwen3moe`, `mistral`, `gemma2`,
    /// `gemma3`, or `phi3` GGUF checkpoint directly onto Metal with zero CPU
    /// dequantization across all 23 GGML block formats (and zero-expansion
    /// `F16`/`BF16` weights).
    ///
    /// Returns `Err(MetalError::InvalidConfig(_))` for unsupported architectures
    /// or scaled/frequency-factor RoPE so callers can fall back cleanly to
    /// `DynamicModel::load_gguf`.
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
        if !matches!(
            arch.as_str(),
            "llama" | "qwen2" | "qwen3" | "qwen3moe" | "mistral" | "gemma2" | "gemma3" | "phi3"
        ) {
            return Err(MetalError::InvalidConfig(format!(
                "DirectMetalDecoder does not support GGUF architecture '{arch}'"
            )));
        }
        if gguf_cfg.rope_scaling.is_some() || model.tensor_info("rope_freqs.weight").is_some() {
            return Err(MetalError::InvalidConfig(
                "DirectMetalDecoder does not support scaled or frequency_factors RoPE".into(),
            ));
        }

        let is_gemma = matches!(arch.as_str(), "gemma2" | "gemma3");
        let num_heads = gguf_cfg.num_attention_heads as usize;
        let num_kv_heads = gguf_cfg
            .num_kv_heads
            .unwrap_or(gguf_cfg.num_attention_heads) as usize;
        let head_dim = gguf_cfg
            .head_dim
            .unwrap_or(gguf_cfg.hidden_size / gguf_cfg.num_attention_heads)
            as usize;
        let rotary_dim = gguf_cfg
            .rope_dimension_count
            .map_or(head_dim, |rd| (rd as usize).min(head_dim));
        let num_experts = gguf_cfg.num_experts.unwrap_or(0).max(0) as usize;
        let top_k = gguf_cfg
            .num_experts_per_tok
            .unwrap_or(if num_experts > 0 { 2 } else { 0 })
            .max(0) as usize;
        let moe_inter = gguf_cfg
            .moe_intermediate_size
            .unwrap_or(gguf_cfg.intermediate_size)
            .max(1) as usize;
        let intermediate_size = if gguf_cfg.intermediate_size > 0 {
            gguf_cfg.intermediate_size as usize
        } else {
            moe_inter
        };
        let norm_topk_prob = gguf_cfg.norm_topk_prob.unwrap_or(true);

        let dm_cfg = DirectMetalConfig {
            vocab_size: gguf_cfg.vocab_size as usize,
            hidden_size: gguf_cfg.hidden_size as usize,
            intermediate_size,
            num_hidden_layers: gguf_cfg.num_hidden_layers as usize,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rotary_dim,
            rms_norm_eps: gguf_cfg.rms_norm_eps,
            rope_base: gguf_cfg.rope_theta,
            rope_scale: 1.0,
            // Standard `llama` GGUF checkpoints store Q/K rows permuted for interleaved RoPE.
            rope_traditional: arch == "llama",
            max_seq_len,
            max_prefill_tokens: max_seq_len.clamp(1, 256),
            kv_dtype,
            sliding_window: gguf_cfg.sliding_window.unwrap_or(0).max(0) as usize,
            attn_softcap: gguf_cfg.attn_logit_softcapping.unwrap_or(0.0),
            attn_scale_override: 0.0,
            embed_scale: if is_gemma {
                (gguf_cfg.hidden_size as f32).sqrt()
            } else {
                1.0
            },
            final_logit_softcap: gguf_cfg.final_logit_softcapping.unwrap_or(0.0),
            swiglu_limit: 0.0,
            use_gelu_mlp: is_gemma,
            activation_dtype: DirectActivationDtype::F32,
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
        let load_opt_bias = |name: &str, len: usize| -> Result<Option<MetalBuffer<f32>>> {
            if model.tensor_info(name).is_none() {
                return Ok(None);
            }
            let vec = load_f32_tensor(name, &[len as i32])?;
            Ok(Some(MetalBuffer::from_slice(
                &ctx,
                &vec,
                BufferUsage::GpuReadOnly,
            )?))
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
        let load_exps = |name: &str,
                         experts: usize,
                         rows: usize,
                         cols: usize|
         -> Result<DirectExpertWeight> {
            let info = model.tensor_info(name).ok_or_else(|| {
                MetalError::InvalidConfig(format!("missing GGUF expert tensor '{name}'"))
            })?;
            let shape = gguf_shape_to_i32(&info.dimensions, name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF shape '{name}': {e}")))?;
            if shape != [experts as i32, rows as i32, cols as i32] {
                return Err(MetalError::InvalidConfig(format!(
                    "GGUF expert tensor '{name}' shape {shape:?} != expected [{experts}, {rows}, {cols}]"
                )));
            }
            let bytes = model
                .tensor_data(name)
                .map_err(|e| MetalError::InvalidConfig(format!("GGUF data '{name}': {e}")))?;
            if let Some(qt) = ggml_type_to_metal(info.dtype) {
                DirectExpertWeight::from_gguf_bytes(&ctx, bytes, qt, experts, rows, cols)
            } else if info.dtype == GgmlType::F16 {
                DirectExpertWeight::from_f16_bytes(&ctx, bytes, experts, rows, cols)
            } else if info.dtype == GgmlType::Bf16 {
                DirectExpertWeight::from_bf16_bytes(&ctx, bytes, experts, rows, cols)
            } else {
                let floats =
                    pmetal_gguf::dequant::dequantize(bytes, info.dtype, &shape).map_err(|e| {
                        MetalError::InvalidConfig(format!("GGUF dequant '{name}': {e}"))
                    })?;
                DirectExpertWeight::from_f32_slice(&ctx, &floats, experts, rows, cols)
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

            let input_norm = load_norm(&format!("blk.{l}.attn_norm.weight"), dm_cfg.hidden_size)?;
            let post_attn_norm_name = format!("blk.{l}.post_attention_norm.weight");
            let ffn_norm_name = format!("blk.{l}.ffn_norm.weight");
            let post_ffn_norm_name = format!("blk.{l}.post_ffw_norm.weight");
            let (post_attn_norm, pre_feedforward_norm, post_feedforward_norm) =
                if model.tensor_info(&post_attn_norm_name).is_some() {
                    (
                        load_norm(&post_attn_norm_name, dm_cfg.hidden_size)?,
                        Some(load_norm(&ffn_norm_name, dm_cfg.hidden_size)?),
                        if model.tensor_info(&post_ffn_norm_name).is_some() {
                            Some(load_norm(&post_ffn_norm_name, dm_cfg.hidden_size)?)
                        } else {
                            None
                        },
                    )
                } else {
                    (load_norm(&ffn_norm_name, dm_cfg.hidden_size)?, None, None)
                };

            let router_name = format!("blk.{l}.ffn_gate_inp.weight");
            let mlp = if num_experts > 0 && model.tensor_info(&router_name).is_some() {
                let router = load_proj(&router_name, num_experts, dm_cfg.hidden_size)?;
                let gate_exps = load_exps(
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    num_experts,
                    moe_inter,
                    dm_cfg.hidden_size,
                )?;
                let up_exps = load_exps(
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    num_experts,
                    moe_inter,
                    dm_cfg.hidden_size,
                )?;
                let down_exps = load_exps(
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    num_experts,
                    dm_cfg.hidden_size,
                    moe_inter,
                )?;
                let sh_gate = format!("blk.{l}.ffn_gate_shexp.weight");
                let shared_expert = if model.tensor_info(&sh_gate).is_some() {
                    let se_inter = gguf_cfg
                        .shared_expert_intermediate_size
                        .map_or(moe_inter, |v| v as usize);
                    Some(DirectDenseMlpWeights {
                        gate_proj: load_proj(&sh_gate, se_inter, dm_cfg.hidden_size)?,
                        up_proj: load_proj(
                            &format!("blk.{l}.ffn_up_shexp.weight"),
                            se_inter,
                            dm_cfg.hidden_size,
                        )?,
                        down_proj: load_proj(
                            &format!("blk.{l}.ffn_down_shexp.weight"),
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
                DirectMlpWeights::Dense(Box::new(DirectDenseMlpWeights {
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
                }))
            };

            let (sliding_window_override, rope_base_override) =
                if let Some(ref pat) = gguf_cfg.sliding_window_pattern {
                    let is_sliding = pat.get(l).copied().unwrap_or(false);
                    let sw = Some(if is_sliding { dm_cfg.sliding_window } else { 0 });
                    let rb = if is_sliding {
                        gguf_cfg.rope_local_base_freq
                    } else {
                        Some(dm_cfg.rope_base)
                    };
                    (sw, rb)
                } else {
                    (None, None)
                };

            layers.push(DirectLayerWeights {
                input_norm,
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
                q_bias: load_opt_bias(&format!("blk.{l}.attn_q.bias"), q_dim)?,
                k_bias: load_opt_bias(&format!("blk.{l}.attn_k.bias"), kv_dim)?,
                v_bias: load_opt_bias(&format!("blk.{l}.attn_v.bias"), kv_dim)?,
                o_bias: load_opt_bias(&format!("blk.{l}.attn_output.bias"), dm_cfg.hidden_size)?,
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
        Self::new(ctx, dm_cfg, embed_tokens, layers, final_norm, lm_head)
    }
}
