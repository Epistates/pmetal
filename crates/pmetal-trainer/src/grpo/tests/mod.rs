// Unit tests for GRPO trainer.

use super::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a GrpoTrainer with a minimal config, overriding fields as needed.
pub(super) fn make_trainer(config: GrpoConfig) -> GrpoTrainer {
    GrpoTrainer::new(config, pmetal_core::TrainingConfig::default()).unwrap()
}

// ---------------------------------------------------------------------------
// 7. num_iterations on a model
// ---------------------------------------------------------------------------

pub(super) fn small_policy() -> pmetal_lora::AdaptedModel {
    use pmetal_models::architectures::llama::LlamaConfig;
    let config = LlamaConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        max_position_embeddings: 128,
        ..Default::default()
    };
    let base =
        pmetal_models::DynamicModel::from_config(&serde_json::to_string(&config).unwrap()).unwrap();
    let lora = pmetal_core::LoraConfig::builder()
        .r(4)
        .alpha(8.0)
        .dropout(0.0)
        .target_modules(vec!["q_proj".into(), "v_proj".into()])
        .build();
    pmetal_lora::AdaptedModel::attach(base, lora).unwrap()
}

mod advantage;
mod objectives;
mod training;
