//! End-to-end verification of `pack_experts` (--bits 8) + `DynamicModel`
//! `prefer_expert_offload` + `enable_expert_offloading` across all 8 newly
//! wired MoE architectures (`Qwen3MoE`, `DeepSeek`, `MiniCpm5MoE`, `Gemma4`,
//! `Llama4`, `Granite`, `NemotronH`, `Inkling2`).
//!
//! (Qwen3Next and Qwen4Exp are covered by `qwen3_next_expert_offload.rs` and
//! `qwen4_exp` unit tests.)

use std::collections::BTreeMap;
use std::path::Path;

use pmetal_models::architectures::deepseek::{DeepSeek, DeepSeekConfig};
use pmetal_models::architectures::gemma4::{Gemma4Config, Gemma4ForCausalLM};
use pmetal_models::architectures::granite::{GraniteConfig, GraniteForCausalLM};
use pmetal_models::architectures::inkling2::Inkling2ForCausalLM;
use pmetal_models::architectures::inkling2::config::Inkling2TextConfig;
use pmetal_models::architectures::inkling2::layers::{Inkling2Experts, Inkling2KVConv};
use pmetal_models::architectures::llama4::{Llama4ForCausalLM, Llama4TextConfig};
use pmetal_models::architectures::minicpm5_moe::{MiniCpm5MoeConfig, MiniCpm5MoeForCausalLM};
use pmetal_models::architectures::nemotron_h::{NemotronHConfig, NemotronHForCausalLM};
use pmetal_models::architectures::qwen3_moe::{Qwen3MoE, Qwen3MoEConfig};
use pmetal_models::dispatcher::{DynamicModel, DynamicModelLoadOptions};
use pmetal_models::pack_experts::pack_experts;
use pmetal_runtime::compat::{Array, Dtype, ModuleParametersExt, random};
use serial_test::serial;

const HIDDEN: i32 = 64;
const INTER: i32 = 64;
const VOCAB: i32 = 64;
const EXPERTS: i32 = 4;
const TOP_K: i32 = 2;

fn save_checkpoint(dir: &Path, config_json: serde_json::Value, tensors: &[(String, Array)]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    Array::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &refs).unwrap();
}

fn bf16_params(
    params: BTreeMap<std::rc::Rc<str>, Array>,
    rewrite: impl Fn(&str, Array) -> Option<(String, Array)>,
) -> Vec<(String, Array)> {
    let mut out = Vec::new();
    for (k, v) in params {
        let arr = v.as_dtype(Dtype::Bfloat16.as_i32());
        arr.eval();
        if let Some(pair) = rewrite(&k, arr) {
            out.push(pair);
        }
    }
    out
}

fn max_abs_diff(a: &Array, b: &Array) -> f32 {
    let d = a
        .subtract(b)
        .abs()
        .as_dtype(Dtype::Float32.as_i32())
        .max(None);
    d.eval();
    d.item_f32()
}

fn verify_offload_roundtrip(name: &str, ckpt_dir: &Path, ids: &[i32]) {
    let packed_dir = ckpt_dir.parent().unwrap().join(format!("{name}_packed"));
    pack_experts(ckpt_dir, &packed_dir, Some(8))
        .unwrap_or_else(|e| panic!("{name}: pack_experts failed: {e}"));

    let mut resident =
        DynamicModel::load_with_options(ckpt_dir, DynamicModelLoadOptions::default())
            .unwrap_or_else(|e| panic!("{name}: resident load failed: {e}"));
    assert!(
        !resident.requires_expert_offloading(),
        "{name}: resident model should not require expert offloading"
    );

    let mut offloaded = DynamicModel::load_with_options(
        ckpt_dir,
        DynamicModelLoadOptions {
            prefer_expert_offload: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{name}: offloaded load failed: {e}"));
    assert!(
        offloaded.requires_expert_offloading(),
        "{name}: placeholder model should require expert offloading"
    );
    offloaded
        .enable_expert_offloading(&packed_dir)
        .unwrap_or_else(|e| panic!("{name}: enable_expert_offloading failed: {e}"));
    assert!(
        !offloaded.requires_expert_offloading(),
        "{name}: after enable_expert_offloading, requires_expert_offloading must be false"
    );

    let tokens = Array::from_slice(ids, &[1, ids.len() as i32]);
    let ref_logits = resident.forward(&tokens, None).unwrap();
    let mut auto = DynamicModel::load_auto_resident(ckpt_dir, 1 << 30, 64, 1, Default::default())
        .unwrap_or_else(|e| panic!("{name}: automatic placement failed: {e}"));
    assert!(auto.expert_read_stats().is_none());
    let got = auto.forward(&tokens, None).unwrap();
    assert!(max_abs_diff(&ref_logits, &got) < 1e-4);
    let got_logits = offloaded.forward(&tokens, None).unwrap();
    ref_logits.eval();
    got_logits.eval();

    let diff = max_abs_diff(&ref_logits, &got_logits);
    assert!(
        diff < 0.08,
        "{name}: 8-bit offloaded logits diverged from resident: max_abs_diff = {diff}"
    );
    let stats = offloaded
        .expert_read_stats()
        .unwrap_or_else(|| panic!("{name}: missing expert_read_stats"));
    assert!(
        stats.experts > 0 && stats.bytes > 0,
        "{name}: expected SSD expert reads > 0, got {stats:?}"
    );
    offloaded
        .enable_expert_offloading_with_slab_bytes(ckpt_dir, 1)
        .unwrap_or_else(|e| panic!("{name}: direct attachment failed: {e}"));
    let direct = offloaded.forward(&tokens, None).unwrap();
    let diff = max_abs_diff(&ref_logits, &direct);
    eprintln!("{name}: direct stream max absolute difference {diff}");
    assert!(diff < 1e-4, "{name}: direct stream diverged by {diff}");
    assert!(offloaded.expert_read_stats().unwrap().experts > 0);
}

#[test]
#[serial]
fn qwen3_moe_offload_matches_resident() {
    random::seed(101);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("qwen3_moe");

    let cfg = Qwen3MoEConfig {
        hidden_size: HIDDEN,
        intermediate_size: 128,
        moe_intermediate_size: Some(INTER),
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: 16,
        vocab_size: VOCAB,
        num_experts: EXPERTS,
        num_experts_per_tok: TOP_K,
        decoder_sparse_step: 1,
        tie_word_embeddings: true,
        ..Default::default()
    };
    let model = Qwen3MoE::new(cfg.clone()).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    save_checkpoint(&ckpt, serde_json::to_value(&cfg).unwrap(), &tensors);
    verify_offload_roundtrip("qwen3_moe", &ckpt, &[1, 7, 13, 21]);
}

#[test]
#[serial]
fn automatic_placement_streams_only_when_needed() {
    random::seed(1021);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let cfg = Qwen3MoEConfig {
        hidden_size: HIDDEN,
        intermediate_size: 128,
        moe_intermediate_size: Some(INTER),
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: 16,
        vocab_size: VOCAB,
        num_experts: 32,
        num_experts_per_tok: 2,
        decoder_sparse_step: 1,
        tie_word_embeddings: true,
        ..Default::default()
    };
    let model = Qwen3MoE::new(cfg.clone()).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    save_checkpoint(dir, serde_json::to_value(cfg).unwrap(), &tensors);
    let load = |budget, slots| {
        DynamicModel::load_auto_resident(dir, budget, 64, slots, Default::default())
    };
    let mut full = load(8 << 20, 1).unwrap();
    let mut streamed = load(1 << 20, 1).unwrap();
    assert!(full.expert_read_stats().is_none());
    assert_eq!(streamed.expert_read_stats().unwrap().experts, 0);
    assert!(load(1 << 20, 32).is_err());
    let mut a = full.create_cache(64);
    let mut b = streamed.create_cache(64);
    for ids in [&[1, 7, 13, 21][..], &[9], &[10]] {
        let x = Array::from_i32_slice(ids).reshape(&[1, -1]);
        let expected = full.forward_with_cache(&x, None, Some(&mut a)).unwrap();
        let got = streamed.forward_with_cache(&x, None, Some(&mut b)).unwrap();
        assert!(max_abs_diff(&expected, &got) < 1e-4);
    }
    assert!(streamed.expert_read_stats().unwrap().experts > 0);
}

#[test]
#[serial]
fn deepseek_offload_matches_resident() {
    random::seed(102);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("deepseek");

    let cfg_json = serde_json::json!({
        "model_type": "deepseek_v3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 128,
        "moe_intermediate_size": INTER,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "n_shared_experts": 1,
        "n_routed_experts": EXPERTS,
        "routed_scaling_factor": 1.0,
        "kv_lora_rank": 16,
        "q_lora_rank": null,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "qk_nope_head_dim": 8,
        "norm_topk_prob": true,
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": TOP_K,
        "moe_layer_freq": 1,
        "first_k_dense_replace": 0,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "attention_bias": false,
        "tie_word_embeddings": true,
    });
    let cfg: DeepSeekConfig = serde_json::from_value(cfg_json.clone()).unwrap();
    let model = DeepSeek::new(cfg).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    save_checkpoint(&ckpt, cfg_json, &tensors);
    verify_offload_roundtrip("deepseek", &ckpt, &[2, 9, 15, 22]);
}

#[test]
#[serial]
fn minicpm5_moe_offload_matches_resident() {
    random::seed(103);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("minicpm5_moe");

    let cfg = MiniCpm5MoeConfig {
        model_type: "minicpm5_moe".to_string(),
        vocab_size: VOCAB,
        hidden_size: HIDDEN,
        intermediate_size: 128,
        moe_intermediate_size: INTER,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(16),
        hidden_act: "silu".to_string(),
        max_position_embeddings: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_scaling: None,
        rope_parameters: None,
        attention_bias: false,
        tie_word_embeddings: true,
        n_routed_experts: EXPERTS,
        n_shared_experts: 1,
        num_experts_per_tok: TOP_K,
        first_k_dense_replace: 0,
        mlp_layer_types: None,
        routed_scaling_factor: 1.5,
        n_group: 1,
        topk_group: 1,
        norm_topk_prob: true,
        use_gated_attention: true,
    };
    let model = MiniCpm5MoeForCausalLM::new(cfg.clone()).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    save_checkpoint(&ckpt, serde_json::to_value(&cfg).unwrap(), &tensors);
    verify_offload_roundtrip("minicpm5_moe", &ckpt, &[3, 8, 14, 19]);
}

#[test]
#[serial]
fn gemma4_moe_offload_matches_resident() {
    random::seed(104);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("gemma4");

    let cfg = Gemma4Config {
        model_type: "gemma4_text".to_string(),
        vocab_size: VOCAB,
        hidden_size: HIDDEN,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        global_head_dim: Some(16),
        num_global_key_value_heads: Some(1),
        max_position_embeddings: 128,
        rms_norm_eps: 1e-6,
        attention_k_eq_v: true,
        tie_word_embeddings: true,
        sliding_window: 8,
        final_logit_softcapping: Some(30.0),
        layer_types: vec!["sliding_attention".into(), "full_attention".into()],
        rope_parameters: None,
        _raw_rope_parameters: None,
        hidden_size_per_layer_input: None,
        vocab_size_per_layer_input: None,
        hidden_activation: Some("gelu_pytorch_tanh".to_string()),
        num_kv_shared_layers: None,
        use_double_wide_mlp: Some(false),
        enable_moe_block: Some(true),
        num_experts: Some(EXPERTS),
        top_k_experts: Some(TOP_K),
        moe_intermediate_size: Some(INTER),
        use_bidirectional_attention: None,
    };
    let model = Gemma4ForCausalLM::new(cfg.clone()).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| {
        let key = k.replace(".moe.", ".");
        if key.ends_with(".experts.gate_up_proj") || key.ends_with(".experts.down_proj") {
            let r = random::uniform_range(-0.1, 0.1, v.shape(), Dtype::Float32)
                .as_dtype(Dtype::Bfloat16.as_i32());
            r.eval();
            Some((key, r))
        } else {
            Some((key, v))
        }
    });
    let cfg_json = serde_json::json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4_text",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "global_head_dim": cfg.global_head_dim,
        "num_global_key_value_heads": cfg.num_global_key_value_heads,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "attention_k_eq_v": cfg.attention_k_eq_v,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "sliding_window": cfg.sliding_window,
        "final_logit_softcapping": cfg.final_logit_softcapping,
        "layer_types": cfg.layer_types,
        "hidden_activation": cfg.hidden_activation,
        "use_double_wide_mlp": cfg.use_double_wide_mlp,
        "enable_moe_block": cfg.enable_moe_block,
        "num_experts": cfg.num_experts,
        "top_k_experts": cfg.top_k_experts,
        "moe_intermediate_size": cfg.moe_intermediate_size,
    });
    save_checkpoint(&ckpt, cfg_json, &tensors);
    verify_offload_roundtrip("gemma4", &ckpt, &[4, 11, 18, 25]);
}

#[test]
#[serial]
fn llama4_offload_matches_resident() {
    random::seed(105);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("llama4");

    let cfg = Llama4TextConfig {
        vocab_size: VOCAB,
        hidden_size: HIDDEN,
        intermediate_size: INTER,
        intermediate_size_mlp: 128,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        tie_word_embeddings: true,
        num_local_experts: EXPERTS,
        num_experts_per_tok: TOP_K,
        interleave_moe_layer_step: 1,
        ..Default::default()
    };
    let model = Llama4ForCausalLM::new(cfg.clone()).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    let mut cfg_json = serde_json::to_value(&cfg).unwrap();
    cfg_json["model_type"] = serde_json::json!("llama4_text");
    save_checkpoint(&ckpt, cfg_json, &tensors);
    verify_offload_roundtrip("llama4", &ckpt, &[2, 6, 10, 14]);
}

#[test]
#[serial]
fn granite_moe_offload_matches_resident() {
    random::seed(106);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("granite");

    let cfg = GraniteConfig {
        model_type: "granitemoe".into(),
        vocab_size: VOCAB,
        hidden_size: HIDDEN,
        intermediate_size: INTER,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: Some(16),
        num_local_experts: Some(EXPERTS),
        num_experts_per_tok: Some(TOP_K),
        tie_word_embeddings: true,
        ..Default::default()
    };
    let model = GraniteForCausalLM::new(cfg.clone()).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    save_checkpoint(&ckpt, serde_json::to_value(&cfg).unwrap(), &tensors);
    verify_offload_roundtrip("granite", &ckpt, &[5, 12, 19, 27]);
}

#[test]
#[serial]
fn nemotron_h_moe_offload_matches_resident() {
    random::seed(107);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("nemotron_h");

    let cfg_json = serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "tie_word_embeddings": true,
        "hybrid_override_pattern": "*E",
        "moe_intermediate_size": INTER,
        "moe_shared_expert_intermediate_size": INTER,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": TOP_K,
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.5,
        "rope_theta": 10000.0,
    });
    let cfg: NemotronHConfig = serde_json::from_value(cfg_json.clone()).unwrap();
    let model = NemotronHForCausalLM::new(cfg).unwrap();
    let tensors = bf16_params(model.flatten_params(), |k, v| Some((k.to_string(), v)));
    save_checkpoint(&ckpt, cfg_json, &tensors);
    verify_offload_roundtrip("nemotron_h", &ckpt, &[1, 5, 11, 17]);
}

#[test]
#[serial]
fn inkling2_offload_matches_resident() {
    random::seed(108);
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("inkling2");

    let cfg = Inkling2TextConfig {
        model_type: "inkling2_text".to_string(),
        vocab_size: VOCAB,
        unpadded_vocab_size: VOCAB,
        hidden_size: HIDDEN,
        intermediate_size: INTER,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        n_routed_experts: EXPERTS,
        num_experts_per_tok: TOP_K,
        ..Default::default()
    };
    let mut model = Inkling2ForCausalLM::new(cfg.clone()).unwrap();
    let mut entries: Vec<(String, Array)> = Vec::new();
    let bf = |a: &Array| {
        let b = a.as_dtype(Dtype::Bfloat16.as_i32());
        b.eval();
        b
    };

    entries.push((
        "model.llm.embed.weight".into(),
        bf(model.model.embed_tokens.weight.as_ref()),
    ));
    entries.push((
        "model.llm.embed_norm.weight".into(),
        bf(model.model.embed_norm.weight.as_ref()),
    ));
    entries.push((
        "model.llm.norm.weight".into(),
        bf(model.model.norm.weight.as_ref()),
    ));
    entries.push((
        "model.llm.unembed.weight".into(),
        bf(model.lm_head.weight.as_ref()),
    ));
    entries.push((
        "model.llm.attn_res.output_query".into(),
        bf(&model.model.final_input.query.as_ref().squeeze_axes(&[0])),
    ));

    let layer = &mut model.model.layers[0];
    let lp = "model.llm.layers.0";
    entries.push((
        "model.llm.attn_res.mlp_queries.0".into(),
        bf(&layer.mlp_input.query.as_ref().squeeze_axes(&[0])),
    ));
    if layer.is_sliding {
        entries.push((
            format!("{lp}.attn_norm.weight"),
            bf(layer.q_input_layernorm.weight.as_ref()),
        ));
    } else {
        entries.push((
            format!("{lp}.q_input_norm.weight"),
            bf(layer.q_input_layernorm.weight.as_ref()),
        ));
        entries.push((
            format!("{lp}.k_input_norm.weight"),
            bf(layer.k_input_layernorm.as_ref().unwrap().weight.as_ref()),
        ));
        entries.push((
            format!("{lp}.v_input_norm.weight"),
            bf(layer.v_input_layernorm.as_ref().unwrap().weight.as_ref()),
        ));
    }
    entries.push((
        format!("{lp}.mlp_norm.weight"),
        bf(layer.post_attention_layernorm.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn_sconv.weight"),
        bf(&layer
            .post_attention_convolution
            .weight
            .as_ref()
            .expand_dims(1)),
    ));
    entries.push((
        format!("{lp}.mlp_sconv.weight"),
        bf(&layer.post_mlp_convolution.weight.as_ref().expand_dims(1)),
    ));

    let attn = &layer.self_attn;
    entries.push((
        format!("{lp}.attn.wq_du.weight"),
        bf(attn.q_proj.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.wk_dv.weight"),
        bf(attn.k_proj.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.wv_dv.weight"),
        bf(attn.v_proj.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.wo_ud.weight"),
        bf(attn.o_proj.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.gate_attn.weight"),
        bf(attn.gate_proj.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.attn_sink_proj.weight"),
        bf(attn.sink_proj.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.wr_du.weight"),
        bf(attn.relative_position_bias.linear.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.q_l2_clip.scale"),
        bf(attn.q_scale.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.rel_l2_clip.scale"),
        bf(attn.relative_position_bias.scale.as_ref()),
    ));
    entries.push((
        format!("{lp}.attn.rel_logits_proj.proj"),
        bf(attn.relative_position_bias.proj.as_ref()),
    ));

    for (kv_conv, name) in [(&attn.k_sconv, "k_sconv"), (&attn.v_sconv, "v_sconv")] {
        match kv_conv {
            Inkling2KVConv::Static(sc) => {
                entries.push((
                    format!("{lp}.attn.{name}.weight"),
                    bf(&sc.weight.as_ref().expand_dims(1)),
                ));
            }
            Inkling2KVConv::Dynamic(dc) => {
                entries.push((
                    format!("{lp}.attn.{name}.static_w"),
                    bf(dc.static_weight.as_ref()),
                ));
                entries.push((
                    format!("{lp}.attn.{name}.weight_proj.weight"),
                    bf(dc.weight_proj.weight.as_ref()),
                ));
            }
        }
    }

    entries.push((
        format!("{lp}.mlp.gate.weight"),
        bf(layer.mlp.gate.weight.as_ref()),
    ));
    entries.push((
        format!("{lp}.mlp.gate.bias"),
        bf(layer.mlp.gate.e_score_correction_bias.as_ref()),
    ));

    // Build BF16 interleaved w13_weight `[E, 2*I, H]` and w2_weight `[E, H, I]`.
    let w13 = bf(&random::uniform_range(
        -0.1,
        0.1,
        &[EXPERTS, 2 * INTER, HIDDEN],
        Dtype::Float32,
    ));
    let w2 = bf(&random::uniform_range(
        -0.1,
        0.1,
        &[EXPERTS, HIDDEN, INTER],
        Dtype::Float32,
    ));
    entries.push((format!("{lp}.mlp.experts.w13_weight"), w13));
    entries.push((format!("{lp}.mlp.experts.w2_weight"), w2));
    let _ = Inkling2Experts::placeholder;

    save_checkpoint(&ckpt, serde_json::to_value(&cfg).unwrap(), &entries);
    verify_offload_roundtrip("inkling2", &ckpt, &[1, 6, 12, 20]);
}
