//! Gradient checkpointing on a real architecture, end to end.
//!
//! `pmetal-runtime` proves the primitive gives the same gradients as a retained
//! backward, on shapes small enough to reason about. This proves the same thing
//! through the whole chain a training run uses: `AdaptedModel` ->
//! `DynamicModel` -> the architecture's own layer loop -> `checkpointed_layer`.
//!
//! The chain has a failure mode the primitive's own tests cannot see. Gradients
//! reach only the arrays handed to `checkpoint` as explicit inputs, so if the
//! layer loop rebuilds its forward from the module's own parameter copies
//! rather than the traced ones, every adapter gradient comes back zero. The
//! loss still matches, the run still completes, and the adapter never moves.

use pmetal_runtime::compat::FlattenedModuleParam;
use std::rc::Rc;

use pmetal_core::LoraConfig;
use pmetal_lora::{AdaptedModel, TrainableModel};
use pmetal_models::dispatcher::DynamicModel;
use pmetal_runtime::compat::{Array, ModuleParametersExt};
use pmetal_runtime::inline_array::value_and_grad;

/// Every architecture whose trunk implements checkpointing.
///
/// The layer loops are not all the same shape: some branch on the cache, some
/// thread it through the index, gemma runs two parallel layer vectors, and
/// llama4 carries position IDs the closure has to own rather than borrow. Each
/// of those is a way to get the wiring subtly wrong, so each is covered.
const CASES: &[(&str, &str)] = &[
    (
        "llama",
        r#"{
            "model_type": "llama",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        "qwen2",
        r#"{
            "model_type": "qwen2",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        "qwen3",
        r#"{
            "model_type": "qwen3",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        "mistral",
        r#"{
            "model_type": "mistral",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        "cohere",
        r#"{
            "model_type": "cohere",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16,
            "max_position_embeddings": 256,
            "layer_norm_eps": 1e-5, "rope_theta": 10000.0,
            "logit_scale": 0.0625
        }"#,
    ),
    (
        "granite",
        r#"{
            "model_type": "granite",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "attention_multiplier": 0.125, "embedding_multiplier": 12.0,
            "residual_multiplier": 0.22, "logits_scaling": 8.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        // Mamba-2 layers and routed experts: gradients have to reach the
        // adapters through the scan and the expert gather.
        "granitemoehybrid",
        r#"{
            "model_type": "granitemoehybrid",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-5,
            "layer_types": ["mamba", "attention", "mamba", "mamba"],
            "position_embedding_type": "nope",
            "num_local_experts": 4, "num_experts_per_tok": 2,
            "shared_intermediate_size": 48,
            "mamba_n_heads": 8, "mamba_d_state": 16, "mamba_chunk_size": 4,
            "attention_multiplier": 0.125, "embedding_multiplier": 12.0,
            "residual_multiplier": 0.22, "logits_scaling": 6.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        // Mamba-2, attention, an MLP and routed experts, with the scan's
        // chunks shorter than the sequence.
        "nemotron_h",
        r#"{
            "model_type": "nemotron_h",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 96,
            "hybrid_override_pattern": "M*-EM",
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "mamba_num_heads": 4, "mamba_head_dim": 16, "ssm_state_size": 16,
            "n_groups": 2, "chunk_size": 8,
            "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 48,
            "n_routed_experts": 4, "num_experts_per_tok": 2,
            "max_position_embeddings": 256, "tie_word_embeddings": false
        }"#,
    ),
    (
        "gemma",
        r#"{
            "model_type": "gemma",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0
        }"#,
    ),
    (
        "phi3",
        r#"{
            "model_type": "phi3",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 4, "max_position_embeddings": 256,
            "original_max_position_embeddings": 128,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "hidden_act": "silu", "tie_word_embeddings": false
        }"#,
    ),
    (
        "qwen3_moe",
        r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16,
            "num_experts": 4, "num_experts_per_tok": 2,
            "decoder_sparse_step": 1, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#,
    ),
    (
        "gpt_oss",
        r#"{
            "model_type": "gpt_oss",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16,
            "num_local_experts": 4, "num_experts_per_tok": 2,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "sliding_window": 8, "tie_word_embeddings": false
        }"#,
    ),
    (
        "llama4",
        r#"{
            "model_type": "llama4_text",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 32,
            "intermediate_size_mlp": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16,
            "num_local_experts": 4, "num_experts_per_tok": 2,
            "interleave_moe_layer_step": 1, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "attention_chunk_size": 8192, "tie_word_embeddings": false
        }"#,
    ),
    (
        "deepseek",
        r#"{
            "model_type": "deepseek_v3",
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 4, "num_experts_per_tok": 1,
            "n_group": 1, "topk_group": 1, "first_k_dense_replace": 8,
            "routed_scaling_factor": 1.0, "topk_method": "greedy",
            "scoring_func": "softmax", "norm_topk_prob": true,
            "attention_bias": false, "moe_layer_freq": 1,
            "kv_lora_rank": 16, "q_lora_rank": null,
            "qk_rope_head_dim": 8, "qk_nope_head_dim": 8, "v_head_dim": 16,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }"#,
    ),
];

const SEQ_LEN: i32 = 32;

fn build(config_json: &str) -> AdaptedModel {
    let config = LoraConfig::builder()
        .r(8)
        .alpha(16.0)
        .target_modules(vec!["q_proj".into(), "v_proj".into()])
        .build();
    let model = DynamicModel::from_config(config_json).expect("architecture should build");
    AdaptedModel::attach(model, config).expect("adapters should attach")
}

/// One training step. Returns the loss and the adapter gradients keyed by
/// parameter path, so two runs can be compared name by name.
fn step(model: &mut AdaptedModel, checkpoint: bool) -> (f32, FlattenedModuleParam) {
    if checkpoint {
        model.enable_gradient_checkpointing(1);
    } else {
        model.disable_gradient_checkpointing();
    }

    let names: Vec<Rc<str>> = model.flatten_trainable_params().into_keys().collect();
    let live = model.flatten_trainable_params();
    let params: Vec<Array> = names.iter().map(|name| live[name].clone()).collect();
    drop(live);

    let tokens: Vec<i32> = (0..SEQ_LEN).map(|i| (i * 7 + 3) % 128).collect();
    let ids = Array::from_slice(&tokens, &[1, SEQ_LEN]);

    let (loss, grads) = value_and_grad(
        |arrays| {
            let restored: FlattenedModuleParam = names
                .iter()
                .cloned()
                .zip(arrays[..names.len()].iter().cloned())
                .collect();
            model.set_lora_parameters(&restored);
            // Sum of logits: a scalar that depends on every adapter, and needs
            // no label tensor.
            TrainableModel::forward(model, &arrays[names.len()], None)
                .unwrap()
                .sum_all()
        },
        &params,
        std::slice::from_ref(&ids),
    );

    (loss.item_f32(), names.into_iter().zip(grads).collect())
}

#[test]
fn checkpointing_does_not_change_training() {
    for (name, config_json) in CASES {
        let mut model = build(config_json);
        assert!(
            model.supports_gradient_checkpointing(),
            "{name} reports no gradient-checkpointing support, so this case proves nothing"
        );

        // Same model, same step, twice. `step` writes the parameters it was
        // handed back into the adapters, so the second run starts where the
        // first did.
        let (retained_loss, retained_grads) = step(&mut model, false);
        let (ckpt_loss, ckpt_grads) = step(&mut model, true);

        assert!(
            (retained_loss - ckpt_loss).abs() / retained_loss.abs().max(1.0) < 1e-4,
            "{name}: checkpointed loss {ckpt_loss} differs from retained {retained_loss}"
        );
        assert_eq!(
            retained_grads.len(),
            ckpt_grads.len(),
            "{name}: checkpointing changed which parameters got gradients"
        );

        for (param, retained) in &retained_grads {
            let checkpointed = &ckpt_grads[param];
            let scale = retained.abs().max(None).item_f32().max(1.0);
            let diff = checkpointed.subtract(retained).abs().max(None).item_f32();
            assert!(
                diff / scale < 1e-4,
                "{name}: gradient for {param} differs by {diff} under checkpointing"
            );
        }

        let moved = ckpt_grads
            .values()
            .any(|grad| grad.abs().max(None).item_f32() > 0.0);
        assert!(
            moved,
            "{name}: every adapter gradient came back zero under checkpointing, so the \
             layer loop is rebuilding its forward from the module's own parameters \
             instead of the ones `checkpoint` is tracing"
        );
    }
}

#[test]
fn the_support_check_and_the_setter_agree() {
    // `supports_gradient_checkpointing` and `set_gradient_checkpointing` carry
    // separate match arms on `DynamicModel`, because callers have to ask before
    // enabling and enabling needs `&mut self`. This holds the two lists
    // against each other, including architectures that support neither.
    let unsupported: Vec<_> = crate::common::cases()
        .into_iter()
        .filter(|c| c.name == "gemma4")
        .map(|c| (c.name, c.config_json))
        .collect();
    assert!(
        !unsupported.is_empty(),
        "expected gemma4 in common::cases()"
    );

    let mut saw_supported = false;
    let mut saw_unsupported = false;
    for (name, config_json) in CASES.iter().copied().chain(unsupported) {
        let mut model = DynamicModel::from_config(config_json).unwrap();
        let supported = model.supports_gradient_checkpointing();
        assert_eq!(
            supported,
            model.set_gradient_checkpointing(true),
            "{name}: the support check and the setter disagree"
        );
        if supported {
            saw_supported = true;
        } else {
            saw_unsupported = true;
        }
    }
    assert!(saw_supported && saw_unsupported);
}

#[test]
fn checkpointing_is_off_until_asked_for() {
    // Inference shares this trunk, and a recompute nobody asked for is pure
    // cost there.
    for (name, config_json) in CASES {
        let model = build(config_json);
        assert!(
            !model.model().is_gradient_checkpointing(),
            "{name} started up with gradient checkpointing already on"
        );
    }
}
