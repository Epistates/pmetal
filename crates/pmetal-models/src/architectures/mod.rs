//! Model architecture implementations.

pub mod utils;
pub use utils::create_causal_mask;

pub mod bert;
pub mod cohere;
pub mod deepseek;
pub mod deepseek_v4;
pub mod dflash2_draft;
pub mod dflash2_tree;
pub mod dflash_draft;
pub mod diffusion_gemma;
pub mod encoder;
pub mod flint;
pub mod gemma;
pub mod gemma4;
pub mod gemma4_assistant;
pub mod gemma4_vision;
pub mod glimmer_vision;
pub mod glm4_moe;
pub mod gpt_oss;
pub mod granite;
pub mod granite_hybrid;
pub mod inkling2;
pub mod kimi_linear;
pub mod lfm2_moe;
pub mod lfm3;
pub mod llama;
pub mod llama4;
pub mod llama4_vision;
pub mod minicpm5_moe;
pub mod minicpmo_vision;
pub mod minimax_m3;
pub mod mistral;
pub mod mistral4;
pub mod mixtral;
pub mod mllama;
pub mod modernbert;
pub mod moe_common;
pub mod moonvit_vision;
pub mod muse_glimmer;
pub mod nanbeige;
pub mod nemotron_h;
pub mod olmoe;
pub mod phi;
pub mod pixtral_vision;
pub mod qwen2;
pub mod qwen3;
pub mod qwen3_5_vision;
pub mod qwen3_dspark;
pub mod qwen3_moe;
pub mod qwen3_next;
pub mod qwen3_next_mtp;
pub mod qwen4_exp;
pub mod siglip_vision;
pub mod step5;

pub use bert::*;
pub use cohere::*;
pub use deepseek::*;
pub use deepseek_v4::{
    AttentionOutputs, DeepSeekV4Attention, DeepSeekV4Config, DeepSeekV4DecoderLayer,
    DeepSeekV4Engram, DeepSeekV4Ffn, DeepSeekV4ForCausalLM, DeepSeekV4LayerKind,
    DeepSeekV4MTPModule, DeepSeekV4MoE, DeepSeekV4Model, DeepSeekV4Router, DeepSeekV4ScoringFunc,
    EngramCache, EngramHash, EngramLayerState, EngramTable, HcCoeffs, HyperConnection, HyperHead,
    canonicalize_deepseek_v4_key, sinkhorn_knopp, sqrt_softplus,
};
pub use dflash_draft::*;
pub use dflash2_draft::DFlash2DraftModel;
pub use dflash2_tree::{
    ConfidenceHead, DFlash2CompatReport, TreeCandidate, TreeRoundNode, TreeRoundsConfig,
    TreeRoundsPlan, TreeRoundsPlanner, check_dflash2_target_compatibility,
};
pub use diffusion_gemma::*;
pub use encoder::*;
pub use flint::*;
pub use gemma::*;
pub use gemma4::*;
pub use gemma4_assistant::*;
pub use glm4_moe::*;
pub use gpt_oss::*;
pub use granite::*;
pub use inkling2::*;
pub use kimi_linear::{
    BlockAttnResState, KimiDeltaAttention, KimiLinearAttentionType, KimiLinearAttnConfig,
    KimiLinearCache, KimiLinearConfig, KimiLinearDecoderLayer, KimiLinearForCausalLM,
    KimiLinearMlaAttention, KimiLinearMlpType, KimiLinearModel, KimiRmsNormGated,
    sanitize_kimi_linear_key,
};
pub use lfm2_moe::*;
pub use lfm3::*;
pub use llama::*;
pub use llama4::*;
pub use minicpm5_moe::*;
pub use minimax_m3::*;
pub use mistral::*;
pub use mistral4::*;
pub use mixtral::*;
pub use mllama::*;
pub use modernbert::*;
pub use muse_glimmer::*;
pub use nanbeige::*;
pub use nemotron_h::*;
pub use olmoe::*;
pub use phi::*;
pub use qwen2::*;
pub use qwen3::*;
pub use qwen3_dspark::*;
pub use qwen3_moe::*;
pub use qwen3_next::*;
pub use qwen3_next_mtp::*;
pub use qwen4_exp::*;
pub use step5::*;
