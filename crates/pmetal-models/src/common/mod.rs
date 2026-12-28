//! Shared building blocks reused across decoder architectures.
//!
//! `batched_attention` owns the fused `[N_active, 1, H]` GQA attention
//! block that every Tier-1 / Tier-2 fused-decode architecture delegates
//! to. Keeping it in one place avoids ~10 copies of the same q/k/v/rope/
//! sdpa sequence and lets future kernel upgrades land once. `rotary`
//! hands an architecture config's RoPE keys to `pmetal_runtime::rope`, the
//! one implementation of every scaling type.

pub mod attention;
pub mod batched_attention;
pub mod causal_lm;
pub mod decoder;
pub mod local_attention;
pub mod mamba2;
pub mod mlp;
pub mod moe_offload;
pub mod norm;
pub mod rotary;
pub mod switch_mlp;

pub use attention::{
    GqaAttention, GqaAttentionConfig, GqaAttnParams, RopeMode, build_gqa_projections,
    gqa_sdpa_forward, parse_mrope_section, rotate_qk_with_mrope, shard_gqa_projections,
    validate_gqa_projections,
};
pub use batched_attention::{
    BatchedGqaAttnCfg, batched_gqa_attn, batched_parallel_block, batched_perinorm_layer,
    batched_prenorm_layer, forward_batched_prenorm_lm, layers_have_scalar_rope,
};
pub use causal_lm::{build_lm_head, create_kv_cache, project_lm_head};
pub use decoder::{
    PreNormDecoderLayer, apply_deepstack_if_present, resolve_causal_mask, run_decoder_layers,
    run_decoder_layers_with_deepstack,
};
pub use local_attention::{layer_is_sliding, windowed_mask};
pub use mlp::{
    SwiGluMlp, SwiGluMlpBuilder, build_gated_mlp_linears, build_swiglu_mlp, gated_mlp_forward,
};
pub use moe_offload::MoeOffloadable;
pub use norm::{
    RmsNormConfig, build_layer_norm, build_rms_norm, build_rms_norm_pair, placeholder_embedding,
    placeholder_layer_norm, placeholder_rms_norm,
};
pub use rotary::{rotary_embedding, standard_rotary_embedding};

pub(crate) use attention::gqa_sdpa_with_output;
