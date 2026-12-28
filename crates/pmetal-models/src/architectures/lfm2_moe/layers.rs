use pmetal_cache::kv_cache::{KVCache, MambaCacheEntry};
use pmetal_runtime::compat::{Array, Exception, Module, nn, ops};
use pmetal_runtime::impl_module_params;

use crate::architectures::moe_common::{
    MoeRouterHelper, UnifiedMoeBlock, impl_dense_or_moe_params,
};
use crate::common::{GqaAttention, GqaAttentionConfig, SwiGluMlp, build_rms_norm};
use crate::moe_routing::MoeRoutingOverride;

use super::config::Lfm2MoeConfig;

/// LFM2-MoE gated depthwise causal short convolution (`model.layers.{i}.conv`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeShortConv {
    pub conv: nn::Conv1d,
    pub in_proj: nn::Linear,
    pub out_proj: nn::Linear,
    pub conv_kernel_size: i32,
    pub hidden_size: i32,
}
impl_module_params!(Lfm2MoeShortConv; conv, in_proj, out_proj);

impl Lfm2MoeShortConv {
    pub fn new(config: &Lfm2MoeConfig) -> Result<Self, Exception> {
        let hidden = config.hidden_size;
        let kernel = config.conv_l_cache;
        let conv = nn::Conv1dBuilder::new(hidden, hidden, kernel)
            .bias(config.conv_bias)
            .groups(hidden)
            .padding(0)
            .build()?;
        let in_proj = nn::LinearBuilder::new(hidden, 3 * hidden)
            .bias(config.conv_bias)
            .build()?;
        let out_proj = nn::LinearBuilder::new(hidden, hidden)
            .bias(config.conv_bias)
            .build()?;
        Ok(Self {
            conv,
            in_proj,
            out_proj,
            conv_kernel_size: kernel,
            hidden_size: hidden,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cache_entry: Option<&mut MambaCacheEntry>,
    ) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let hidden = self.hidden_size;
        let bcx = Module::forward(&mut self.in_proj, x)?;
        let b_gate = ops::slice_axis(&bcx, -1, 0, hidden);
        let c_gate = ops::slice_axis(&bcx, -1, hidden, 2 * hidden);
        let x_val = ops::slice_axis(&bcx, -1, 2 * hidden, 3 * hidden);

        let bx = b_gate.multiply(&x_val);
        let padded = match cache_entry {
            Some(entry) => entry.update_conv_state(&bx, self.conv_kernel_size)?,
            None => {
                let pad_len = self.conv_kernel_size - 1;
                if pad_len > 0 {
                    let zeros = ops::zeros(&[batch, pad_len, hidden], bx.dtype());
                    ops::concatenate_axis(&[&zeros, &bx], 1)
                } else {
                    bx
                }
            }
        };
        let conv_out = Module::forward(&mut self.conv, &padded)?;
        let gated = c_gate.multiply(&conv_out);
        Module::forward(&mut self.out_proj, &gated)
    }
}

/// LFM2-MoE attention layer (shared [`GqaAttention`] with QK-norm and optional sliding window).
pub type Lfm2MoeAttention = GqaAttention;

fn build_lfm2_moe_attention(
    config: &Lfm2MoeConfig,
    layer_type: &str,
) -> Result<Lfm2MoeAttention, Exception> {
    let window = if layer_type == "sliding_attention" {
        config.sliding_window
    } else {
        None
    };
    GqaAttentionConfig::new(
        config.hidden_size,
        config.num_attention_heads,
        config.num_kv_heads(),
        config.get_head_dim(),
    )
    .with_qk_norm(config.use_qk_norm, config.norm_eps)
    .with_sliding_window(window, window.is_some())
    .build(config.rotary()?)
}

// ============================================================================
// Router & Sparse MoE Block
// ============================================================================

/// LFM2-MoE router (`feed_forward.gate.weight` + optional `e_score_correction_bias`).
pub type Lfm2MoeRouter = MoeRouterHelper;

/// LFM2-MoE sparse routed block (`feed_forward.gate`, `feed_forward.switch_mlp`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeSparseBlock {
    pub inner: UnifiedMoeBlock,
}
crate::architectures::moe_common::impl_unified_moe_wrapper!(Lfm2MoeSparseBlock);

impl Lfm2MoeSparseBlock {
    pub fn new(config: &Lfm2MoeConfig) -> Result<Self, Exception> {
        let gate = MoeRouterHelper::new(
            config.hidden_size,
            config.num_experts,
            config.use_expert_bias,
            config.use_expert_bias,
        );
        Ok(Self {
            inner: UnifiedMoeBlock::new(
                "lfm2_moe",
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts,
                config.num_experts_per_tok,
                config.norm_topk_prob,
                config.routed_scaling_factor,
                gate,
                None,
            )?,
        })
    }

    pub fn set_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        self.inner.set_routing_override("lfm2_moe", override_cfg)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        self.inner.forward("lfm2_moe", x)
    }
}

/// Per-layer LFM2-MoE feed-forward block (dense SwiGLU prefix or sparse routed MoE).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Lfm2MoeFeedForward {
    Dense(SwiGluMlp),
    MoE(Lfm2MoeSparseBlock),
}
impl_dense_or_moe_params!(Lfm2MoeFeedForward; Dense, MoE);

impl Lfm2MoeFeedForward {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

// ============================================================================
// Decoder Layer, Model & Causal LM
// ============================================================================

/// LFM2-MoE hybrid decoder layer (`conv` or `self_attn` + dense/MoE `feed_forward`).
#[derive(Debug, Clone)]
pub struct Lfm2MoeDecoderLayer {
    pub self_attn: Option<Lfm2MoeAttention>,
    pub conv: Option<Lfm2MoeShortConv>,
    pub feed_forward: Lfm2MoeFeedForward,
    pub operator_norm: nn::RmsNorm,
    pub ffn_norm: nn::RmsNorm,
}
impl_module_params!(
    Lfm2MoeDecoderLayer;
    self_attn,
    conv,
    feed_forward,
    operator_norm,
    ffn_norm
);

impl Lfm2MoeDecoderLayer {
    pub fn new(
        config: &Lfm2MoeConfig,
        layer_idx: usize,
        layer_type: &str,
    ) -> Result<Self, Exception> {
        let (self_attn, conv) = match layer_type {
            "conv" => (None, Some(Lfm2MoeShortConv::new(config)?)),
            "full_attention" | "sliding_attention" => {
                (Some(build_lfm2_moe_attention(config, layer_type)?), None)
            }
            other => {
                return Err(Exception::custom(format!(
                    "lfm2_moe: unknown layer_type {other:?}"
                )));
            }
        };
        let feed_forward = if config.is_moe_layer(layer_idx) {
            Lfm2MoeFeedForward::MoE(Lfm2MoeSparseBlock::new(config)?)
        } else {
            Lfm2MoeFeedForward::Dense(SwiGluMlp::new_dims(
                config.hidden_size,
                config.intermediate_size,
                false,
            )?)
        };
        Ok(Self {
            self_attn,
            conv,
            feed_forward,
            operator_norm: build_rms_norm(config.hidden_size, config.norm_eps)?,
            ffn_norm: build_rms_norm(config.hidden_size, config.norm_eps)?,
        })
    }

    pub fn forward_with_caches(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        kv_cache: Option<(&mut KVCache, usize)>,
        conv_entry: Option<&mut MambaCacheEntry>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let normed = self.operator_norm.forward(x);
        let op_out = if let Some(ref mut attn) = self.self_attn {
            attn.forward_with_cache(&normed, mask, kv_cache, positions)?
        } else if let Some(ref mut conv) = self.conv {
            conv.forward(&normed, conv_entry)?
        } else {
            return Err(Exception::custom(
                "Lfm2MoeDecoderLayer has neither self_attn nor conv",
            ));
        };
        let h = x.add(&op_out);
        let ffn_in = self.ffn_norm.forward(&h);
        let ffn_out = self.feed_forward.forward(&ffn_in)?;
        Ok(h.add(&ffn_out))
    }
}
