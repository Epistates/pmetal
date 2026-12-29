//! Registry synchronization and local verify cache tests.

use std::path::Path;

use crate::architectures::*;
use pmetal_cache::kv_cache::{CacheMode, KVCache};
use pmetal_core::model_type::ARCHITECTURE_REGISTRY;
use pmetal_runtime::compat::{Array, ModuleParameters};

use super::{DynamicModel, ModelArchitecture};

#[cfg(test)]
pub(crate) fn check_local_verify_cache(mut model: DynamicModel) {
    use crate::dflash_decoder::DFlashTarget;
    model.eval().unwrap();
    assert!(!model.supports_tree_verify());
    let mut full = model.create_cache(128);
    let mut local = model.make_kv_cache_with_mode(128, CacheMode::Standard);
    assert!(full.config().is_full_dense());
    assert_eq!(local.config().sliding_window_for(0), Some(2));
    assert_eq!(local.config().sliding_window_for(1), None);
    assert_eq!(
        local.config().admission_bytes_per_token(),
        2 * local.config().num_kv_heads
            * (local.config().head_dim + local.config().value_head_dim)
            * local.config().dtype.size_in_bytes()
    );
    // A verifier writes the entire block at once. Exercise repeated
    // compactions, rejection of more than one window, and complete rewind.
    for (ids, reject) in [
        (&[1, 2, 3, 4, 5][..], 0),
        (&[6, 7, 8, 9, 10], 4),
        (&[11, 12, 13, 14], 4),
        (&[15, 16, 17], 1),
        (&[18], 0),
    ] {
        let input = Array::from_i32_slice(ids).reshape(&[1, ids.len() as i32]);
        let mut run = |cache: &mut KVCache| {
            let mut logits = model.forward_with_cache(&input, None, Some(cache)).unwrap();
            let values = logits.to_f32_vec(logits.size()).unwrap();
            assert_eq!(cache.rollback(reject), reject);
            values
        };
        let expected = run(&mut full);
        let actual = run(&mut local);
        assert_eq!(expected.len(), actual.len());
        for (a, b) in expected.iter().zip(actual) {
            assert!((a - b).abs() < 1e-4, "{ids:?}: {a} vs {b}");
        }
        assert_eq!(full.total_tokens(), local.total_tokens());
        assert_eq!(local.rope_offset_for(0), full.rope_offset_for(0));
        assert_eq!(local.get(1).unwrap().0.dim(2), full.total_tokens() as i32);
        assert!(local.get(0).unwrap().0.dim(2) <= 2);
    }
}

#[test]
fn model_architecture_spec_methods_match_registry_table() {
    assert_eq!(ModelArchitecture::ALL.len(), ARCHITECTURE_REGISTRY.len());
    for (arch, spec) in ModelArchitecture::ALL.iter().zip(ARCHITECTURE_REGISTRY) {
        assert_eq!(arch.spec(), spec);
        assert_eq!(arch.identifier(), spec.id);
        assert_eq!(arch.to_string(), spec.display_name);
        assert_eq!(arch.keeps_quantized_packed(), spec.keeps_quantized_packed);
        assert_eq!(arch.supports_moe_offload(), spec.supports_moe_offload);
        assert_eq!(arch.supports_vision(), spec.supports_vision);
        assert_eq!(arch.supports_lora(), spec.supports_lora);
        assert_eq!(arch.capabilities(), spec.capabilities);
        assert_eq!(ModelArchitecture::from_spec_id(spec.id), Some(*arch));
    }
    assert_eq!(ModelArchitecture::from_spec_id("NotAnArch"), None);
}

#[test]
#[serial_test::serial]
fn moe_offload_dispatch_matches_registry_across_all_13_moe_architectures() {
    // Construct all 13 MoE-offloadable architectures + representative non-MoE
    // architectures through DynamicModel and confirm trait dispatch agrees
    // with `ModelArchitecture::supports_moe_offload()`.
    let mut moe_models: Vec<DynamicModel> = vec![
        DynamicModel::Llama4(
            Llama4ForCausalLM::new(Llama4TextConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 16,
                intermediate_size_mlp: 32,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                head_dim: 8,
                max_position_embeddings: 128,
                rms_norm_eps: 1e-5,
                rope_theta: 10_000.0,
                tie_word_embeddings: true,
                num_local_experts: 2,
                num_experts_per_tok: 1,
                interleave_moe_layer_step: 1,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Qwen3MoE(
            Qwen3MoE::new(Qwen3MoEConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: Some(16),
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: 8,
                num_experts: 2,
                num_experts_per_tok: 1,
                decoder_sparse_step: 1,
                tie_word_embeddings: true,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Mixtral(
            MixtralForCausalLM::new(MixtralConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                num_local_experts: 2,
                num_experts_per_tok: 1,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Olmoe(
            OlmoeForCausalLM::new(OlmoeConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                head_dim: Some(8),
                num_experts: 2,
                num_experts_per_tok: 1,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Glm4Moe(
            Glm4MoeForCausalLM::new(Glm4MoeConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: Some(16),
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                n_routed_experts: Some(2),
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::DeepSeek(
            DeepSeek::new(DeepSeekConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                n_shared_experts: Some(1),
                n_routed_experts: Some(2),
                num_experts_per_tok: 1,
                moe_layer_freq: 1,
                first_k_dense_replace: 0,
                kv_lora_rank: 8,
                q_lora_rank: Some(16),
                qk_nope_head_dim: 8,
                qk_rope_head_dim: 8,
                v_head_dim: 8,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Granite(
            GraniteForCausalLM::new(GraniteConfig {
                model_type: "granitemoe".into(),
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                head_dim: Some(8),
                num_local_experts: Some(2),
                num_experts_per_tok: Some(1),
                tie_word_embeddings: true,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::NemotronH(
            NemotronHForCausalLM::new(
                serde_json::from_value(serde_json::json!({
                    "model_type": "nemotron_h",
                    "vocab_size": 32,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "tie_word_embeddings": true,
                    "hybrid_override_pattern": "*E",
                    "moe_intermediate_size": 16,
                    "moe_shared_expert_intermediate_size": 16,
                    "n_routed_experts": 2,
                    "n_shared_experts": 1,
                    "num_experts_per_tok": 1,
                    "norm_topk_prob": true,
                    "routed_scaling_factor": 1.5,
                    "rope_theta": 10000.0
                }))
                .unwrap(),
            )
            .unwrap(),
        ),
        DynamicModel::Qwen3Next(
            Qwen3NextForCausalLM::new(Qwen3NextConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                partial_rotary_factor: 0.5,
                num_experts: 2,
                num_experts_per_tok: 1,
                decoder_sparse_step: 1,
                moe_intermediate_size: 16,
                shared_expert_intermediate_size: 16,
                layer_types: Some(vec!["full_attention".to_string()]),
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Gemma4(
            Gemma4ForCausalLM::new(Gemma4Config {
                model_type: "gemma4_text".to_string(),
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                head_dim: 8,
                global_head_dim: Some(8),
                num_global_key_value_heads: Some(2),
                max_position_embeddings: 128,
                rms_norm_eps: 1e-6,
                attention_k_eq_v: true,
                tie_word_embeddings: true,
                sliding_window: 8,
                final_logit_softcapping: Some(30.0),
                layer_types: vec![
                    "sliding_attention".to_string(),
                    "full_attention".to_string(),
                ],
                rope_parameters: None,
                _raw_rope_parameters: None,
                hidden_size_per_layer_input: None,
                vocab_size_per_layer_input: None,
                hidden_activation: Some("gelu_pytorch_tanh".to_string()),
                num_kv_shared_layers: None,
                use_double_wide_mlp: Some(false),
                enable_moe_block: Some(true),
                num_experts: Some(2),
                top_k_experts: Some(1),
                moe_intermediate_size: Some(16),
                use_bidirectional_attention: None,
            })
            .unwrap(),
        ),
        DynamicModel::Qwen4Exp(
            Qwen4ExpForCausalLM::new(Qwen4ExpConfig {
                vocab_size: 32,
                hidden_size: 32,
                num_hidden_layers: 2,
                full_attention_interval: 2,
                layer_types: Some(vec![
                    "linear_attention".to_string(),
                    "indexed_attention".to_string(),
                ]),
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 64,
                linear_conv_kernel_dim: 2,
                linear_key_head_dim: 16,
                linear_value_head_dim: 16,
                linear_num_key_heads: 2,
                linear_num_value_heads: 2,
                num_experts: 2,
                num_experts_per_tok: 1,
                moe_intermediate_size: 32,
                shared_expert_intermediate_size: 32,
                hc_count: 4,
                hc_lowrank: 16,
                ple_layer_ids: Vec::new(),
                indexer_n_heads: Some(2),
                indexer_kv_heads: Some(1),
                indexer_head_dim: Some(32),
                indexer_compress_ratio: Some(2),
                indexer_budget: Some(4),
                partial_rotary_factor: Some(0.25),
                tie_word_embeddings: true,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Inkling2(
            Inkling2ForCausalLM::new(crate::architectures::inkling2::config::Inkling2TextConfig {
                model_type: "inkling2_text".to_string(),
                vocab_size: 32,
                unpadded_vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 8,
                n_routed_experts: 2,
                num_experts_per_tok: 1,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::MiniCpm5MoE(
            MiniCpm5MoeForCausalLM::new(
                json5::from_str(
                    r#"{
                        "model_type": "minicpm5_moe",
                        "vocab_size": 32,
                        "hidden_size": 16,
                        "intermediate_size": 32,
                        "moe_intermediate_size": 16,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 1,
                        "head_dim": 8,
                        "n_routed_experts": 2,
                        "num_experts_per_tok": 1,
                        "first_k_dense_replace": 0
                    }"#,
                )
                .unwrap(),
            )
            .unwrap(),
        ),
        DynamicModel::Lfm2Moe(
            Lfm2MoeForCausalLM::new(Lfm2MoeConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: 16,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                layer_types: Some(vec!["conv".into(), "full_attention".into()]),
                num_experts: 2,
                num_experts_per_tok: 1,
                num_dense_layers: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Flint(
            FlintForCausalLM::new(FlintConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: Some(16),
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                num_experts: 2,
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::MiniMaxM3(
            MiniMaxM3ForCausalLM::new(MiniMaxM3Config {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: Some(16),
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                layer_types: Some(vec!["lightning_attention".into(), "full_attention".into()]),
                num_local_experts: 2,
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Step5(
            Step5ForCausalLM::new(Step5Config {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: Some(16),
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                num_experts: 2,
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::DeepSeekV4(
            DeepSeekV4ForCausalLM::new(DeepSeekV4Config {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                shared_kv_mqa: true,
                use_mla: false,
                qk_nope_head_dim: 4,
                qk_rope_head_dim: 4,
                v_head_dim: 8,
                hc_mult: 2,
                n_routed_experts: Some(2),
                n_shared_experts: Some(1),
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::KimiLinear(
            KimiLinearForCausalLM::new(KimiLinearConfig {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: 16,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                linear_attn_config: Some(KimiLinearAttnConfig {
                    num_heads: Some(2),
                    head_dim: Some(8),
                    short_conv_kernel_size: 4,
                    full_attn_layers: vec![2],
                    low_rank_dim: Some(8),
                    ..Default::default()
                }),
                kv_lora_rank: 8,
                q_lora_rank: Some(8),
                qk_nope_head_dim: 4,
                qk_rope_head_dim: 4,
                v_head_dim: 8,
                n_routed_experts: Some(2),
                n_shared_experts: Some(1),
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
        DynamicModel::Mistral4(
            Mistral4ForCausalLM::new(Mistral4Config {
                vocab_size: 32,
                hidden_size: 16,
                intermediate_size: 32,
                moe_intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: Some(1),
                head_dim: Some(8),
                n_routed_experts: Some(2),
                n_shared_experts: Some(1),
                num_experts_per_tok: 1,
                first_k_dense_replace: 0,
                ..Default::default()
            })
            .unwrap(),
        ),
    ];

    let mut seen_moe = std::collections::HashSet::new();
    for model in &mut moe_models {
        let arch = model.architecture();
        assert!(
            arch.supports_moe_offload(),
            "{arch:?} expected supports_moe_offload=true"
        );
        assert!(
            model.as_moe_offloadable().is_some(),
            "{arch:?} must downcast to &dyn MoeOffloadable"
        );
        assert!(
            model.as_moe_offloadable_mut().is_some(),
            "{arch:?} must downcast to &mut dyn MoeOffloadable"
        );
        assert!(!model.requires_expert_offloading());
        assert!(model.num_parameters() > 0);
        seen_moe.insert(arch.identifier());
    }
    assert_eq!(seen_moe.len(), 20, "must test all 20 MoE architectures");

    let registry_moe: std::collections::HashSet<&str> = ModelArchitecture::ALL
        .iter()
        .filter(|a| a.supports_moe_offload())
        .map(|a| a.identifier())
        .collect();
    assert_eq!(seen_moe, registry_moe);

    // Non-MoE architecture must return None and error citing the registry types.
    let mut llama = DynamicModel::Llama(
        LlamaForCausalLM::new(LlamaConfig {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(1),
            head_dim: Some(8),
            ..Default::default()
        })
        .unwrap(),
    );
    assert!(!llama.architecture().supports_moe_offload());
    assert!(llama.as_moe_offloadable().is_none());
    assert!(!llama.requires_expert_offloading());
    let err = llama
        .enable_expert_offloading(Path::new("/nonexistent/experts"))
        .expect_err("Llama must reject expert offloading");
    let msg = err.to_string();
    for primary in pmetal_core::model_type::moe_offload_primary_types() {
        assert!(
            msg.contains(primary),
            "error message missing registered MoE primary type {primary}: {msg}"
        );
    }
}

#[test]
fn grad_checkpoint_support_and_setter_agree_for_mixtral_olmoe_glm4_moe() {
    for cfg in [
        r#"{"model_type":"mixtral","vocab_size":32,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"num_local_experts":2,"num_experts_per_tok":1}"#,
        r#"{"model_type":"olmoe","vocab_size":32,"hidden_size":16,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"num_experts":2,"num_experts_per_tok":1}"#,
        r#"{"model_type":"glm4_moe","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"n_routed_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":0}"#,
    ] {
        let mut model = DynamicModel::from_config(cfg).unwrap();
        assert!(
            model.supports_gradient_checkpointing(),
            "{:?} should support gradient checkpointing",
            model.architecture()
        );
        assert!(!model.is_gradient_checkpointing());
        assert!(model.set_gradient_checkpointing(true));
        assert!(model.is_gradient_checkpointing());
        assert!(model.set_gradient_checkpointing(false));
        assert!(!model.is_gradient_checkpointing());
    }
}

#[test]
#[serial_test::serial]
fn frontier_four_families_resolve_build_and_forward_via_dynamic_model() {
    let cases = [
        (
            ModelArchitecture::Lfm2Moe,
            r#"{"architectures":["Lfm2MoeForCausalLM"],"model_type":"lfm2_moe","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"layer_types":["conv","full_attention"],"num_experts":2,"num_experts_per_tok":1,"num_dense_layers":1}"#,
        ),
        (
            ModelArchitecture::Flint,
            r#"{"architectures":["FlintForCausalLM"],"model_type":"flint","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"num_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":1}"#,
        ),
        (
            ModelArchitecture::MiniMaxM3,
            r#"{"architectures":["MiniMaxM3ForCausalLM"],"model_type":"minimax_m3","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"layer_types":["lightning_attention","full_attention"],"num_local_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":0}"#,
        ),
        (
            ModelArchitecture::Step5,
            r#"{"architectures":["Step5ForCausalLM"],"model_type":"step5","vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"sliding_window":4,"num_experts":2,"num_experts_per_tok":1,"first_k_dense_replace":1}"#,
        ),
    ];

    let ids = Array::from_slice(&[1_i32, 3, 5, 7], &[1, 4]);
    for (expected_arch, cfg_json) in cases {
        let parsed = expected_arch.parse_config_json(cfg_json).unwrap();
        assert!(parsed.is_object());
        let mut model = DynamicModel::from_config(cfg_json).unwrap();
        assert_eq!(model.architecture(), expected_arch);
        assert_eq!(model.vocab_size(), 32);
        assert_eq!(model.hidden_size(), 16);
        assert!(model.supports_gradient_checkpointing());
        assert!(model.set_gradient_checkpointing(true));
        assert!(model.is_gradient_checkpointing());
        assert!(model.set_gradient_checkpointing(false));

        let logits = model.forward(&ids, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 4, 32]);
    }
}

#[test]
#[serial_test::serial]
fn wave_e3_architectures_and_omni_wrappers_dispatch_end_to_end() {
    let cases = [
        (
            ModelArchitecture::DeepSeekV4,
            r#"{"model_type":"deepseek_v41","text_config":{"vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"use_mla":true,"shared_kv_mqa":false,"kv_lora_rank":8,"q_lora_rank":8,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"v_head_dim":4,"hc_mult":2,"n_routed_experts":2,"n_shared_experts":1,"num_experts_per_tok":1,"scoring_func":"sqrtsoftplus","layer_types":["mla_sparse","mla"]}}"#,
        ),
        (
            ModelArchitecture::KimiLinear,
            r#"{"model_type":"kimi_k3","text_config":{"vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"kv_lora_rank":8,"q_lora_rank":8,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"v_head_dim":8,"mla_output_gate":true,"kda_full_rank_gate":true,"use_attn_res":true,"attn_res_block_size":2,"linear_attn_config":{"num_heads":2,"head_dim":8,"short_conv_kernel_size":4,"full_attn_layers":[2],"use_full_rank_gate":true},"n_routed_experts":2,"n_shared_experts":1,"num_experts_per_tok":1}}"#,
        ),
        (
            ModelArchitecture::Mistral4,
            r#"{"model_type":"mistral4","text_config":{"vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"kv_lora_rank":8,"q_lora_rank":8,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"v_head_dim":4,"n_routed_experts":2,"n_shared_experts":1,"num_experts_per_tok":1}}"#,
        ),
        (
            ModelArchitecture::Qwen3MoE,
            r#"{"model_type":"qwen3_omni_moe","thinker_config":{"text_config":{"vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"num_experts":2,"num_experts_per_tok":1}}}"#,
        ),
    ];

    let ids = Array::from_slice(&[1_i32, 3, 5, 7], &[1, 4]);
    for (expected_arch, cfg_json) in cases {
        let parsed = expected_arch.parse_config_json(cfg_json).unwrap();
        assert!(parsed.is_object(), "{expected_arch:?}");
        let mut model = DynamicModel::from_config(cfg_json).unwrap();
        assert_eq!(model.architecture(), expected_arch);
        assert_eq!(model.vocab_size(), 32);
        assert_eq!(model.hidden_size(), 16);
        assert!(!model.has_vision_encoder());

        let logits = model.forward(&ids, None).unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 4, 32]);

        let mut kv = model.create_cache(16);
        let mut mamba = model.create_mamba_cache();
        let last = model
            .forward_with_hybrid_cache_last(&ids, None, Some(&mut kv), mamba.as_mut())
            .unwrap();
        last.eval();
        assert_eq!(last.shape(), &[1, 1, 32]);
    }

    // Verify load_policy exemptions for memt_deepseek_v4 and Omni thinkers.
    let ds4_policy = ModelArchitecture::DeepSeekV4.load_policy();
    assert!(
        ds4_policy
            .unused_tensors
            .iter()
            .any(|e| e.pattern == "memt.*")
    );
    let omni_policy = ModelArchitecture::Qwen3MoE.load_policy();
    assert!(
        omni_policy
            .unused_tensors
            .iter()
            .any(|e| e.pattern == "thinker.audio_tower.*")
    );
    assert!(
        omni_policy
            .unused_tensors
            .iter()
            .any(|e| e.pattern == "talker.*")
    );

    // Verify minimax_m3_vl wrapper preserves vision_config and multimodal metadata.
    let mm_vl = r#"{"model_type":"minimax_m3_vl","image_token_index":99,"spatial_merge_size":2,"projector_hidden_size":24,"vision_config":{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"out_hidden_size":16,"patch_size":4,"spatial_merge_size":2},"text_config":{"vocab_size":32,"hidden_size":16,"intermediate_size":32,"moe_intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"num_local_experts":2,"num_experts_per_tok":1,"sparse_attention_config":{"use_sparse_attention":true,"sparse_index_dim":8,"sparse_num_index_heads":2,"sparse_block_size":4,"sparse_topk_blocks":1,"sparse_score_type":"softmax","sparse_init_block":1,"sparse_local_block":1,"sparse_attention_freq":[1],"sparse_disable_index_value":[0]}}}"#;
    let parsed_mm = ModelArchitecture::MiniMaxM3
        .parse_config_json(mm_vl)
        .unwrap();
    assert!(parsed_mm.get("vision_config").is_some());
    assert_eq!(parsed_mm["image_token_index"], 99);
    assert_eq!(parsed_mm["spatial_merge_size"], 2);
    assert_eq!(parsed_mm["projector_hidden_size"], 24);
}
