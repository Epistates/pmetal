//! Kimi-Linear (`kimi_linear`) and Kimi-K3 (`kimi_k3`, `kimi_k31`) hybrid
//! Kimi Delta Attention (KDA) + Multi-Latent Attention (MLA) + SwitchMlp MoE
//! architecture with optional Block Attention Residuals (`BlockAttnRes`) and
//! lazy MoonViT multimodal tower attachment.

pub mod attn_res;
pub mod config;
pub mod kda;

pub use attn_res::BlockAttnResState;
pub use config::{KimiLinearAttnConfig, KimiLinearConfig};
pub use kda::{KimiDeltaAttention, KimiRmsNormGated};

use std::collections::HashMap;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache, MambaCacheEntry};
use pmetal_runtime::compat::{
    Array, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, VisitLinears, nn, ops,
};
use pmetal_runtime::impl_module_params;
use pmetal_runtime::nn::rope::{RopePositions, rope_embedding};
use pmetal_runtime::nn::{AttentionMaskType, FusedAttentionConfig, fused_sdpa};

use super::deepseek::{DeepSeekAttention, DeepSeekMLP, DeepSeekMoE};
use super::moonvit_vision::{
    MoonViTConfig, MoonViTProjector, MoonViTVisionModel, sanitize_moonvit_key,
};
use super::utils::LoadReport;
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{build_lm_head, project_lm_head};
use crate::impl_causal_lm_model;

/// Combined KV + recurrent/conv cache for hybrid KDA + MLA inference.
#[derive(Debug, Clone)]
pub struct KimiLinearCache {
    /// Compressed-latent MLA KV cache (indexed by decoder layer index).
    pub kv: KVCache,
    /// KDA short-conv + recurrent state cache (indexed by decoder layer index).
    pub mamba: MambaCache,
}

impl KimiLinearCache {
    pub fn reset(&mut self) {
        self.kv.reset();
        self.mamba.reset();
    }
}

/// Full MLA attention wrapper supporting:
/// - `mla_use_nope: true` (NoPE MLA without rotary embeddings, used in Kimi-Linear)
/// - `mla_output_gate: true` (sigmoid output gate `g_proj`, used in Kimi-K3 Gated MLA)
/// - Standard RoPE MLA delegation to [`DeepSeekAttention`] otherwise.
#[derive(Debug, Clone)]
pub struct KimiLinearMlaAttention {
    pub attn: DeepSeekAttention,
    /// Optional sigmoid output gate for Kimi-K3 Gated MLA (`hidden -> n_heads * v_head_dim`).
    pub g_proj: Option<nn::Linear>,
    pub use_nope: bool,
}
impl_module_params!(KimiLinearMlaAttention; attn, g_proj);

impl KimiLinearMlaAttention {
    pub fn new(config: &KimiLinearConfig, layer_id: usize) -> Result<Self, Exception> {
        let ds_cfg = config.to_deepseek_config();
        let attn = DeepSeekAttention::new(&ds_cfg, layer_id)?;
        let g_proj = if config.mla_output_gate {
            Some(
                nn::LinearBuilder::new(
                    config.hidden_size,
                    config.num_attention_heads * config.v_head_dim,
                )
                .bias(false)
                .build()?,
            )
        } else {
            None
        };
        Ok(Self {
            attn,
            g_proj,
            use_nope: config.mla_use_nope,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        if !self.use_nope && self.g_proj.is_none() {
            return self.attn.forward(x, mask, cache, positions);
        }

        if !self.use_nope {
            // Standard RoPE MLA + K3 output gate.
            let shape = x.shape();
            let batch = shape[0];
            let seq_len = shape[1];
            let n_heads = self.attn.n_heads;
            let v_dim = self.attn.config.v_head_dim;
            let gate = self
                .g_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("KimiLinearMlaAttention: missing g_proj"))?
                .forward(x);
            let out_pre = self.run_mla_pre_oproj(x, mask, cache, positions, false)?;
            let gated = out_pre
                .reshape(&[batch, seq_len, n_heads * v_dim])
                .multiply(&nn::sigmoid(&gate));
            return Ok(self.attn.o_proj.forward(&gated));
        }

        // NoPE MLA (with optional K3 output gate).
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let n_heads = self.attn.n_heads;
        let v_dim = self.attn.config.v_head_dim;
        let out_pre = self.run_mla_pre_oproj(x, mask, cache, positions, true)?;
        let flat = out_pre.reshape(&[batch, seq_len, n_heads * v_dim]);
        let gated = if let Some(ref g_proj) = self.g_proj {
            flat.multiply(&nn::sigmoid(&g_proj.forward(x)))
        } else {
            flat
        };
        Ok(self.attn.o_proj.forward(&gated))
    }

    fn run_mla_pre_oproj(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
        nope: bool,
    ) -> Result<Array, Exception> {
        let b = x.dim(0);
        let s = x.dim(1);
        let n_heads = self.attn.n_heads;
        let nope_dim = self.attn.config.qk_nope_head_dim;
        let rope_dim = self.attn.config.qk_rope_head_dim;
        let v_dim = self.attn.config.v_head_dim;
        let lora_rank = self.attn.config.kv_lora_rank;
        let q_head_dim = nope_dim + rope_dim;
        let rope_positions = RopePositions::resolve(
            positions,
            cache
                .as_ref()
                .map_or(0, |(c, slot)| c.rope_offset_for(*slot)),
        );
        let rotary = if !nope && rope_dim > 0 {
            Some(self.attn.config.rotary(true)?)
        } else {
            None
        };

        let q = if let Some(ref q_a) = self.attn.q_a_proj {
            let qa = self
                .attn
                .q_a_layernorm
                .as_ref()
                .ok_or_else(|| Exception::custom("KimiLinear MLA missing q_a_layernorm"))?
                .forward(&q_a.forward(x));
            self.attn
                .q_b_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("KimiLinear MLA missing q_b_proj"))?
                .forward(&qa)
        } else {
            self.attn
                .q_proj
                .as_ref()
                .ok_or_else(|| Exception::custom("KimiLinear MLA missing q_proj"))?
                .forward(x)
        };
        let q = q
            .reshape(&[b, s, n_heads, q_head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let (q_nope, q_pe) = if rope_dim > 0 {
            let parts = ops::split_sections(&q, &[nope_dim], -1);
            let qp = if let Some(ref rot) = rotary {
                rope_embedding(&parts[1], rope_positions, rot)
            } else {
                parts[1].clone()
            };
            (parts[0].clone(), Some(qp))
        } else {
            (q, None)
        };

        let compressed = self.attn.kv_a_proj_with_mqa.forward(x);
        let kv_parts = ops::split_sections(&compressed, &[lora_rank], -1);
        let c_kv = self
            .attn
            .kv_a_layernorm
            .forward(&kv_parts[0])
            .reshape(&[b, 1, s, lora_rank]);
        let k_pe_cache = if rope_dim > 0 {
            let raw = kv_parts[1]
                .reshape(&[b, s, 1, rope_dim])
                .transpose_axes(&[0, 2, 1, 3]);
            if let Some(ref rot) = rotary {
                rope_embedding(&raw, rope_positions, rot)
            } else {
                raw
            }
        } else {
            ops::zeros_dtype(&[b, 1, s, 1], c_kv.dtype())
        };

        let (all_k_pe, all_c_kv) = if let Some((cache_ref, layer_idx)) = cache {
            cache_ref.update_and_fetch(layer_idx, &k_pe_cache, &c_kv)?
        } else {
            (k_pe_cache, c_kv)
        };
        let total_len = all_c_kv.dim(2);

        let kv = self
            .attn
            .kv_b_proj
            .forward(&all_c_kv.squeeze_axes(&[1]))
            .reshape(&[b, total_len, n_heads, nope_dim + v_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let kv_split = ops::split_sections(&kv, &[nope_dim], -1);
        let k_nope = &kv_split[0];
        let values = &kv_split[1];

        let (queries, keys) = if rope_dim > 0 {
            let qp = q_pe.expect("q_pe present when rope_dim > 0");
            let kp_rep = ops::broadcast_to(&all_k_pe, &[b, n_heads, total_len, rope_dim]);
            (
                ops::concatenate_axis(&[&q_nope, &qp], -1),
                ops::concatenate_axis(&[k_nope, &kp_rep], -1),
            )
        } else {
            (q_nope, k_nope.clone())
        };

        let attn_dim = nope_dim + rope_dim;
        let attn_cfg = FusedAttentionConfig::new(n_heads, n_heads, attn_dim)
            .with_scale((attn_dim as f32).sqrt().recip())
            .with_mask_type(if mask.is_some() {
                AttentionMaskType::None
            } else {
                AttentionMaskType::Causal
            });
        fused_sdpa(&queries, &keys, values, &attn_cfg, mask)
            .map(|out| out.transpose_axes(&[0, 2, 1, 3]))
    }
}

/// Per-layer attention variant in Kimi-Linear / Kimi-K3.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per layer; avoids heap indirection on every forward"
)]
pub enum KimiLinearAttentionType {
    Kda(KimiDeltaAttention),
    Mla(KimiLinearMlaAttention),
}

impl VisitLinears for KimiLinearAttentionType {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Kda(k) => k.visit_linears_mut(prefix, f),
            Self::Mla(m) => m.visit_linears_mut(prefix, f),
        }
    }
}

impl ModuleParameters for KimiLinearAttentionType {
    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Kda(k) => k.parameters(),
            Self::Mla(m) => m.parameters(),
        }
    }
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Kda(k) => k.trainable_parameters(),
            Self::Mla(m) => m.trainable_parameters(),
        }
    }
    fn num_parameters(&self) -> usize {
        match self {
            Self::Kda(k) => k.num_parameters(),
            Self::Mla(m) => m.num_parameters(),
        }
    }
    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Kda(k) => k.parameters_mut(),
            Self::Mla(m) => m.parameters_mut(),
        }
    }
    fn freeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Kda(k) => k.freeze_parameters(recurse),
            Self::Mla(m) => m.freeze_parameters(recurse),
        }
    }
    fn unfreeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Kda(k) => k.unfreeze_parameters(recurse),
            Self::Mla(m) => m.unfreeze_parameters(recurse),
        }
    }
    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Kda(k) => k.all_frozen(),
            Self::Mla(m) => m.all_frozen(),
        }
    }
    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Kda(k) => k.any_frozen(),
            Self::Mla(m) => m.any_frozen(),
        }
    }
}

/// Per-layer feed-forward variant (dense SwiGLU or SwitchMlp MoE).
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per layer; avoids heap indirection on every forward"
)]
pub enum KimiLinearMlpType {
    Dense(DeepSeekMLP),
    MoE(DeepSeekMoE),
}

impl KimiLinearMlpType {
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::MoE(moe) => moe.forward(x),
        }
    }
}

impl VisitLinears for KimiLinearMlpType {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Dense(m) => m.visit_linears_mut(prefix, f),
            Self::MoE(m) => m.visit_linears_mut(prefix, f),
        }
    }
    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        match self {
            Self::Dense(m) => m.visit_experts_mut(prefix, top_k, f),
            Self::MoE(m) => m.visit_experts_mut(prefix, top_k, f),
        }
    }
}

impl ModuleParameters for KimiLinearMlpType {
    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.parameters(),
            Self::MoE(m) => m.parameters(),
        }
    }
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Dense(m) => m.trainable_parameters(),
            Self::MoE(m) => m.trainable_parameters(),
        }
    }
    fn num_parameters(&self) -> usize {
        match self {
            Self::Dense(m) => m.num_parameters(),
            Self::MoE(m) => m.num_parameters(),
        }
    }
    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Dense(m) => m.parameters_mut(),
            Self::MoE(m) => m.parameters_mut(),
        }
    }
    fn freeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Dense(m) => m.freeze_parameters(recurse),
            Self::MoE(m) => m.freeze_parameters(recurse),
        }
    }
    fn unfreeze_parameters(&mut self, recurse: bool) {
        match self {
            Self::Dense(m) => m.unfreeze_parameters(recurse),
            Self::MoE(m) => m.unfreeze_parameters(recurse),
        }
    }
    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.all_frozen(),
            Self::MoE(m) => m.all_frozen(),
        }
    }
    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Dense(m) => m.any_frozen(),
            Self::MoE(m) => m.any_frozen(),
        }
    }
}

/// Hybrid Kimi-Linear / Kimi-K3 decoder layer.
///
/// Exact Kimi-K3 Block AttnRes parameter names:
/// `self_attention_res_norm`, `self_attention_res_proj`, `mlp_res_norm`, `mlp_res_proj`.
#[derive(Debug, Clone)]
pub struct KimiLinearDecoderLayer {
    pub layer_idx: usize,
    pub input_layernorm: nn::RmsNorm,
    pub self_attn: KimiLinearAttentionType,
    pub post_attention_layernorm: nn::RmsNorm,
    pub mlp: KimiLinearMlpType,
    pub self_attention_res_norm: Option<nn::RmsNorm>,
    pub self_attention_res_proj: Option<nn::Linear>,
    pub mlp_res_norm: Option<nn::RmsNorm>,
    pub mlp_res_proj: Option<nn::Linear>,
}
impl_module_params!(
    KimiLinearDecoderLayer;
    input_layernorm,
    self_attn,
    post_attention_layernorm,
    mlp,
    self_attention_res_norm,
    self_attention_res_proj,
    mlp_res_norm,
    mlp_res_proj,
);

impl KimiLinearDecoderLayer {
    pub fn new(config: &KimiLinearConfig, layer_idx: usize) -> Result<Self, Exception> {
        let norm = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()
        };
        let self_attn = if config.is_full_attn_layer(layer_idx) {
            KimiLinearAttentionType::Mla(KimiLinearMlaAttention::new(config, layer_idx)?)
        } else {
            KimiLinearAttentionType::Kda(KimiDeltaAttention::new(config)?)
        };
        let ds_cfg = config.to_deepseek_config();
        let mlp = if config.is_moe_layer(layer_idx) {
            KimiLinearMlpType::MoE(DeepSeekMoE::new(&ds_cfg)?)
        } else {
            KimiLinearMlpType::Dense(DeepSeekMLP::new(
                config.hidden_size,
                config.intermediate_size,
            )?)
        };
        let (sa_res_norm, sa_res_proj, mlp_res_norm, mlp_res_proj) = if config.use_attn_res {
            let proj = || {
                nn::LinearBuilder::new(config.hidden_size, 1)
                    .bias(false)
                    .build()
            };
            (Some(norm()?), Some(proj()?), Some(norm()?), Some(proj()?))
        } else {
            (None, None, None, None)
        };
        Ok(Self {
            layer_idx,
            input_layernorm: norm()?,
            self_attn,
            post_attention_layernorm: norm()?,
            mlp,
            self_attention_res_norm: sa_res_norm,
            self_attention_res_proj: sa_res_proj,
            mlp_res_norm,
            mlp_res_proj,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        kv_cache: Option<(&mut KVCache, usize)>,
        mamba_cache: Option<&mut MambaCacheEntry>,
        positions: Option<&Array>,
        mut attn_res: Option<&mut BlockAttnResState>,
    ) -> Result<Array, Exception> {
        let sa_input = if let (Some(state), Some(norm), Some(proj)) = (
            attn_res.as_deref(),
            self.self_attention_res_norm.as_ref(),
            self.self_attention_res_proj.as_ref(),
        ) {
            state.attend(norm, proj)?
        } else {
            x.clone()
        };

        let h = self.input_layernorm.forward(&sa_input);
        let sa_delta = match &mut self.self_attn {
            KimiLinearAttentionType::Kda(kda) => kda.forward(&h, None, mamba_cache)?,
            KimiLinearAttentionType::Mla(mla) => mla.forward(&h, mask, kv_cache, positions)?,
        };

        let after_sa = if let Some(state) = attn_res.as_deref_mut() {
            state.add_delta(&sa_delta);
            if let (Some(norm), Some(proj)) =
                (self.mlp_res_norm.as_ref(), self.mlp_res_proj.as_ref())
            {
                state.attend(norm, proj)?
            } else {
                state.partial_block.clone()
            }
        } else {
            sa_input.add(&sa_delta)
        };

        let m_in = self.post_attention_layernorm.forward(&after_sa);
        let mlp_delta = self.mlp.forward(&m_in)?;

        if let Some(state) = attn_res {
            state.add_delta(&mlp_delta);
            state.maybe_commit(self.layer_idx);
            Ok(state.partial_block.clone())
        } else {
            Ok(after_sa.add(&mlp_delta))
        }
    }
}

/// Kimi-Linear / Kimi-K3 base transformer trunk.
#[derive(Debug, Clone)]
pub struct KimiLinearModel {
    pub config: KimiLinearConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<KimiLinearDecoderLayer>,
    pub output_attn_res_norm: Option<nn::RmsNorm>,
    pub output_attn_res_proj: Option<nn::Linear>,
    pub norm: nn::RmsNorm,
}
impl_module_params!(
    KimiLinearModel;
    embed_tokens,
    layers,
    output_attn_res_norm,
    output_attn_res_proj,
    norm,
);

impl KimiLinearModel {
    pub fn new(config: KimiLinearConfig) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers as usize)
            .map(|i| KimiLinearDecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let (out_res_norm, out_res_proj) = if config.use_attn_res {
            (
                Some(
                    nn::RmsNormBuilder::new(config.hidden_size)
                        .eps(config.rms_norm_eps)
                        .build()?,
                ),
                Some(
                    nn::LinearBuilder::new(config.hidden_size, 1)
                        .bias(false)
                        .build()?,
                ),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            config,
            embed_tokens,
            layers,
            output_attn_res_norm: out_res_norm,
            output_attn_res_proj: out_res_proj,
            norm,
        })
    }

    pub fn forward_embeddings_with_caches(
        &mut self,
        embeddings: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KimiLinearCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        match cache {
            Some(c) => self.forward_embeddings_with_split_caches(
                embeddings,
                mask,
                Some(&mut c.kv),
                Some(&mut c.mamba),
                positions,
            ),
            None => {
                self.forward_embeddings_with_split_caches(embeddings, mask, None, None, positions)
            }
        }
    }

    pub fn forward_embeddings_with_split_caches(
        &mut self,
        embeddings: &Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let mut h = embeddings.clone();
        let mut attn_res = if self.config.use_attn_res {
            Some(BlockAttnResState::new(
                h.clone(),
                self.config.attn_res_block_size,
            ))
        } else {
            None
        };
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let kv_slot = kv_cache.as_deref_mut().map(|c| (c, i));
            let mamba_slot = mamba_cache.as_deref_mut().and_then(|c| c.get_mut(i));
            h = layer.forward(&h, mask, kv_slot, mamba_slot, positions, attn_res.as_mut())?;
        }
        if let (Some(state), Some(norm), Some(proj)) = (
            attn_res.as_ref(),
            self.output_attn_res_norm.as_ref(),
            self.output_attn_res_proj.as_ref(),
        ) {
            h = state.attend(norm, proj)?;
        }
        Ok(self.norm.forward(&h))
    }

    pub fn forward(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KimiLinearCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let emb = self.embed_tokens.forward(input_ids);
        self.forward_embeddings_with_caches(&emb, mask, cache, positions)
    }
}

/// Full Kimi-Linear / Kimi-K3 causal language model with optional lazy MoonViT vision.
#[derive(Debug, Clone)]
pub struct KimiLinearForCausalLM {
    pub model: KimiLinearModel,
    pub lm_head: Option<nn::Linear>,
    pub vision_tower: Option<MoonViTVisionModel>,
    pub mm_projector: Option<MoonViTProjector>,
}
impl_module_params!(KimiLinearForCausalLM; model, lm_head, vision_tower, mm_projector);

/// Key sanitizer for Kimi-Linear / Kimi-K3 checkpoints (drops vision/projector
/// tensors and strips `language_model.` prefix for text weights).
pub fn sanitize_kimi_linear_key(key: &str) -> Option<String> {
    sanitize_moonvit_key(key)
}

impl KimiLinearForCausalLM {
    pub fn new(config: KimiLinearConfig) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = KimiLinearModel::new(config)?;
        Ok(Self {
            model,
            lm_head,
            vision_tower: None,
            mm_projector: None,
        })
    }

    /// Construct a text-only shell for strict loading; attach MoonViT lazily
    /// afterward via [`Self::attach_vision`].
    pub fn new_for_loading(config: KimiLinearConfig) -> Result<Self, Exception> {
        Self::new(config)
    }

    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some() && self.mm_projector.is_some()
    }

    pub fn attach_vision(&mut self, vision_config: MoonViTConfig) -> Result<(), Exception> {
        vision_config.validate()?;
        let tower = MoonViTVisionModel::new(vision_config.clone())?;
        let projector = MoonViTProjector::new(&vision_config, self.model.config.hidden_size)?;
        self.vision_tower = Some(tower);
        self.mm_projector = Some(projector);
        Ok(())
    }

    pub fn load_vision_weights(
        &mut self,
        weights: &HashMap<String, Array>,
    ) -> Result<LoadReport, Exception> {
        let tower = self
            .vision_tower
            .as_mut()
            .ok_or_else(|| Exception::custom("KimiLinear: no MoonViT vision_tower attached"))?;
        let projector = self
            .mm_projector
            .as_mut()
            .ok_or_else(|| Exception::custom("KimiLinear: no MoonViT mm_projector attached"))?;
        let mut report = tower.load_weights(weights)?;
        report += projector.load_weights(weights)?;
        Ok(report)
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KimiLinearCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward(input_ids, mask, cache, positions)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_split_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let emb = self.model.embed_tokens.forward(input_ids);
        let hidden = self.model.forward_embeddings_with_split_caches(
            &emb,
            mask,
            kv_cache,
            mamba_cache,
            positions,
        )?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        images: &[Array],
        image_token_id: i32,
        mask: Option<&Array>,
        cache: Option<&mut KimiLinearCache>,
    ) -> Result<Array, Exception> {
        let tower = self
            .vision_tower
            .as_mut()
            .ok_or_else(|| Exception::custom("KimiLinear: no MoonViT vision_tower attached"))?;
        let projector = self
            .mm_projector
            .as_mut()
            .ok_or_else(|| Exception::custom("KimiLinear: no MoonViT mm_projector attached"))?;
        let (feats, grids) = tower.forward_media(images)?;
        let projected = projector.forward_images(&feats, &grids)?;
        let text_embeds = self.model.embed_tokens.forward(input_ids);
        let merged = super::llama4_vision::merge_image_features(
            &text_embeds,
            input_ids,
            &projected,
            image_token_id,
        )?;
        let hidden = self
            .model
            .forward_embeddings_with_caches(&merged, mask, cache, None)?;
        self.lm_head_forward(&hidden)
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KimiLinearCache {
        let n = self.model.config.num_hidden_layers as usize;
        let rope_dim = self.model.config.cache_rope_dim() as usize;
        let lora_rank = self.model.config.kv_lora_rank as usize;
        let kv_cfg = KVCacheConfig::new(n, max_seq_len, 1, rope_dim).with_value_head_dim(lora_rank);
        KimiLinearCache {
            kv: KVCache::new(kv_cfg),
            mamba: MambaCache::new(n),
        }
    }

    pub fn config(&self) -> &KimiLinearConfig {
        &self.model.config
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let KimiLinearMlpType::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.switch_mlp.top_k);
            }
        }
    }
}

crate::impl_moe_offloadable!(
    KimiLinearForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, KimiLinearMlpType::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        KimiLinearMlpType::MoE(b) => b.switch_mlp.offloaded_experts(),
        KimiLinearMlpType::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.model.config.n_routed_experts.unwrap_or(0) as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    KimiLinearMlpType::MoE(b) => Some((i, &mut b.switch_mlp)),
                    KimiLinearMlpType::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(KimiLinearForCausalLM, KimiLinearConfig);

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
    use serial_test::serial;

    fn tiny_kimi_linear_config() -> KimiLinearConfig {
        KimiLinearConfig {
            model_type: "kimi_linear".to_string(),
            vocab_size: 256,
            hidden_size: 32,
            intermediate_size: 64,
            moe_intermediate_size: 24,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(4),
            linear_attn_config: Some(KimiLinearAttnConfig {
                num_heads: Some(4),
                head_dim: Some(8),
                short_conv_kernel_size: 4,
                full_attn_layers: vec![4], // 1-indexed: layers 0,1,2 KDA, layer 3 MLA
                kda_layers: Vec::new(),
                low_rank_dim: Some(8),
                gate_lower_bound: None,
                use_full_rank_gate: false,
            }),
            kv_lora_rank: 8,
            q_lora_rank: Some(16),
            qk_nope_head_dim: 8,
            qk_rope_head_dim: 8,
            v_head_dim: 8,
            mla_use_nope: true,
            mla_output_gate: false,
            n_routed_experts: Some(4),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            use_attn_res: false,
            attn_res_block_size: 2,
            ..KimiLinearConfig::default()
        }
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        let d = a.subtract(b).abs().max(None);
        d.eval();
        d.item::<f32>()
    }

    #[test]
    #[serial]
    fn test_kimi_linear_hybrid_forward_and_incremental_decode_parity() {
        let cfg = tiny_kimi_linear_config();
        assert!(!cfg.is_full_attn_layer(0));
        assert!(!cfg.is_full_attn_layer(1));
        assert!(!cfg.is_full_attn_layer(2));
        assert!(cfg.is_full_attn_layer(3));
        assert!(!cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(1));

        let mut model = KimiLinearForCausalLM::new(cfg).unwrap();
        let ids = Array::from_slice(&[1i32, 2, 3, 4, 5, 6], &[1, 6]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();
        assert_eq!(full.shape(), &[1, 6, 256]);
        assert!(full.as_slice::<f32>().iter().all(|v| v.is_finite()));

        // Incremental KDA + MLA decode parity: prefill 4 tokens, decode 1 + 1.
        let mut cache = model.create_cache(16);
        let pre = model
            .forward_with_caches(
                &Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]),
                None,
                Some(&mut cache),
                None,
            )
            .unwrap();
        let d1 = model
            .forward_with_caches(
                &Array::from_slice(&[5i32], &[1, 1]),
                None,
                Some(&mut cache),
                None,
            )
            .unwrap();
        let d2 = model
            .forward_with_caches(
                &Array::from_slice(&[6i32], &[1, 1]),
                None,
                Some(&mut cache),
                None,
            )
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &d1, &d2], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "Kimi-Linear KDA+MLA incremental decode drifted from full forward"
        );
    }

    #[test]
    #[serial]
    fn test_kimi_k3_block_attn_res_full_rank_gate_and_gated_mla() {
        let mut cfg = tiny_kimi_linear_config();
        cfg.model_type = "kimi_k3".to_string();
        cfg.use_attn_res = true;
        cfg.attn_res_block_size = 2;
        cfg.mla_output_gate = true;
        cfg.kda_full_rank_gate = true;
        if let Some(ref mut lac) = cfg.linear_attn_config {
            lac.use_full_rank_gate = true;
        }

        let mut model = KimiLinearForCausalLM::new(cfg).unwrap();
        // Verify exact moonshotai/Kimi-K3 weight parameter names exist.
        let names: Vec<String> = model
            .flatten_params()
            .into_keys()
            .map(|k| k.to_string())
            .collect();
        for expected in [
            "self_attention_res_norm",
            "self_attention_res_proj",
            "mlp_res_norm",
            "mlp_res_proj",
            "output_attn_res_norm",
            "output_attn_res_proj",
        ] {
            assert!(
                names.iter().any(|n| n.contains(expected)),
                "missing Kimi-K3 parameter containing {expected:?}"
            );
        }

        let ids = Array::from_slice(&[2i32, 4, 6, 8, 10], &[1, 5]);
        let full = model.forward(&ids, None).unwrap();
        full.eval();
        assert_eq!(full.shape(), &[1, 5, 256]);
        assert!(full.as_slice::<f32>().iter().all(|v| v.is_finite()));

        let mut cache = model.create_cache(16);
        let pre = model
            .forward_with_caches(
                &Array::from_slice(&[2i32, 4, 6], &[1, 3]),
                None,
                Some(&mut cache),
                None,
            )
            .unwrap();
        let d1 = model
            .forward_with_caches(
                &Array::from_slice(&[8i32], &[1, 1]),
                None,
                Some(&mut cache),
                None,
            )
            .unwrap();
        let d2 = model
            .forward_with_caches(
                &Array::from_slice(&[10i32], &[1, 1]),
                None,
                Some(&mut cache),
                None,
            )
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &d1, &d2], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "Kimi-K3 BlockAttnRes + KDA + Gated MLA decode drifted from full forward"
        );
    }

    #[test]
    #[serial]
    fn test_kimi_k3_moonvit_vl_forward_and_decode() {
        let mut cfg = tiny_kimi_linear_config();
        cfg.model_type = "kimi_k31".to_string();
        cfg.use_attn_res = true;
        cfg.attn_res_block_size = 2;
        cfg.mla_output_gate = true;

        let mut model = KimiLinearForCausalLM::new_for_loading(cfg).unwrap();
        let vcfg = MoonViTConfig {
            patch_size: 4,
            init_pos_emb_height: 4,
            init_pos_emb_width: 4,
            init_pos_emb_time: Some(4),
            num_attention_heads: 4,
            num_hidden_layers: 1,
            hidden_size: 16,
            intermediate_size: 32,
            in_channels: 3,
            merge_kernel_size: [2, 2],
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-5,
            text_hidden_size: 32,
        };
        model.attach_vision(vcfg).unwrap();

        let img = random::normal(&[1, 3, 8, 8], Dtype::Float32);
        let img_tok = 77i32;
        let full_ids = Array::from_slice(&[1i32, img_tok, 2, 3, 4], &[1, 5]);
        let pre_ids = Array::from_slice(&[1i32, img_tok, 2, 3], &[1, 4]);
        let dec_ids = Array::from_slice(&[4i32], &[1, 1]);

        let full = model
            .forward_multimodal(&full_ids, std::slice::from_ref(&img), img_tok, None, None)
            .unwrap();
        let mut cache = model.create_cache(16);
        let pre = model
            .forward_multimodal(&pre_ids, &[img], img_tok, None, Some(&mut cache))
            .unwrap();
        let dec = model
            .forward_with_caches(&dec_ids, None, Some(&mut cache), None)
            .unwrap();
        let combined = ops::concatenate_axis(&[&pre, &dec], 1);
        assert!(
            max_diff(&full, &combined) < 1e-4,
            "Kimi-K3.1 MoonViT multimodal prefill + KDA/MLA decode drifted"
        );
    }
}
