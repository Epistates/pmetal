//! Runtime coverage for adapter configuration modes and trainer hooks.
//!
//! PEFT serialization and static wiring for `use_dora`, `use_rslora`,
//! `dropout`, adapter bypass, quantized cache creation, recurrent detection,
//! and multimodal image conditioning are verified elsewhere; these tests
//! exercise their runtime execution paths through `AdaptedModel` and
//! `TrainableModel`.

use crate::common;

use common::{cases, input_ids};
use pmetal_cache::kv_cache::CacheMode;
use pmetal_cache::test_utils::max_abs_diff;
use pmetal_core::LoraConfig;
use pmetal_lora::{AdaptedModel, TrainableModel};
use pmetal_models::dispatcher::DynamicModel;
use pmetal_runtime::compat::optimizers::AdamW;
use pmetal_runtime::compat::{Array, Dtype, FlattenedModuleParam, Param, random};
use std::rc::Rc;

fn llama_json() -> &'static str {
    cases()
        .into_iter()
        .find(|c| c.name == "llama")
        .expect("llama case")
        .config_json
}

fn qwen3_next_json() -> &'static str {
    cases()
        .into_iter()
        .find(|c| c.name == "qwen3_next")
        .expect("qwen3_next case")
        .config_json
}

fn mllama_json() -> &'static str {
    r#"{
        "model_type": "mllama",
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "cross_attention_layers": [1],
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0
        },
        "vision_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_global_layers": 1,
            "attention_heads": 4,
            "image_size": 28,
            "patch_size": 14,
            "max_num_tiles": 2,
            "intermediate_layers_indices": [1],
            "vision_output_dim": 64
        }
    }"#
}

fn nudge_lora_b(model: &mut AdaptedModel, scale: f32) {
    let nudged: FlattenedModuleParam = model
        .lora_parameters()
        .into_iter()
        .filter(|(k, _)| k.ends_with(".lora_b"))
        .map(|(k, v)| {
            let val = random::uniform_range(-scale, scale, v.shape(), Dtype::Float32);
            (k, val)
        })
        .collect();
    model.set_lora_parameters(&nudged);
}

fn drain() {
    pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
}

#[test]
fn adapter_bypass_toggles_between_adapted_and_base_logits() {
    random::seed(19);
    let mut base = DynamicModel::from_config(llama_json()).expect("build");
    let ids = input_ids(256);
    let base_logits = base.forward(&ids, None).expect("base forward");

    let config = LoraConfig::builder().r(4).alpha(8.0).dropout(0.0).build();
    let mut adapted = AdaptedModel::attach(base, config).expect("attach");
    assert!(TrainableModel::supports_adapter_bypass(&adapted));

    nudge_lora_b(&mut adapted, 0.25);
    let adapted_logits = TrainableModel::forward(&mut adapted, &ids, None).expect("adapted");
    drain();
    assert!(
        max_abs_diff(&base_logits, &adapted_logits) > 1e-3,
        "nudged adapters did not perturb logits"
    );

    TrainableModel::set_adapters_enabled(&mut adapted, false);
    let bypassed = TrainableModel::forward(&mut adapted, &ids, None).expect("bypassed");
    drain();
    assert_eq!(
        max_abs_diff(&base_logits, &bypassed),
        0.0,
        "bypassed model did not match unadapted base logits"
    );

    TrainableModel::set_adapters_enabled(&mut adapted, true);
    let restored = TrainableModel::forward(&mut adapted, &ids, None).expect("restored");
    drain();
    assert_eq!(
        max_abs_diff(&adapted_logits, &restored),
        0.0,
        "re-enabling adapters did not restore adapted logits"
    );
}

#[test]
fn dora_forward_trains_magnitude_and_roundtrips_merge() {
    random::seed(23);
    let mut base = DynamicModel::from_config(llama_json()).expect("build");
    let ids = input_ids(256);
    let base_logits = base.forward(&ids, None).expect("base forward");

    let config = LoraConfig::builder()
        .r(4)
        .alpha(8.0)
        .dropout(0.0)
        .use_dora(true)
        .build();
    let mut adapted = AdaptedModel::attach(base, config).expect("attach");

    let mags_before: Vec<(Rc<str>, Array)> = adapted
        .lora_parameters()
        .into_iter()
        .filter(|(k, _)| k.ends_with(".lora_magnitude"))
        .collect();
    assert!(
        !mags_before.is_empty(),
        "DoRA did not attach lora_magnitude"
    );

    // At init (B == 0 and m == ||W||_col), output equals the base model.
    let init_logits = adapted.forward(&ids, None).expect("init forward");
    drain();
    assert!(
        max_abs_diff(&base_logits, &init_logits) < 1e-5,
        "DoRA init perturbed logits"
    );

    let mut optimizer = AdamW::new(1e-2, 0.0);
    let losses: Vec<f32> = (0..8)
        .map(|_| common::train_step(&mut adapted, &mut optimizer, &ids))
        .collect();
    drain();
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses[7] < losses[0] - 0.05,
        "DoRA loss did not drop: {losses:?}"
    );

    // Magnitude vectors themselves must receive gradients and update.
    let params_after = adapted.lora_parameters();
    let mag_moved = mags_before
        .iter()
        .any(|(k, before)| max_abs_diff(before, &params_after[k]) > 1e-4);
    assert!(
        mag_moved,
        "DoRA magnitude vectors never moved during training"
    );

    // Merge and unmerge must preserve DoRA output.
    let live_logits = adapted.forward(&ids, None).expect("live");
    adapted.merge().expect("merge");
    let merged_logits = adapted.forward(&ids, None).expect("merged");
    assert!(
        max_abs_diff(&live_logits, &merged_logits) < 1e-4,
        "DoRA merged logits diverged"
    );
    adapted.unmerge();
    let unmerged_logits = adapted.forward(&ids, None).expect("unmerged");
    drain();
    assert!(
        max_abs_diff(&live_logits, &unmerged_logits) < 1e-4,
        "DoRA unmerged logits diverged"
    );
}

#[test]
fn rslora_scales_by_alpha_over_sqrt_rank() {
    let ids = input_ids(256);

    let build_lm_head_only = |use_rslora: bool| -> AdaptedModel {
        random::seed(29);
        let base = DynamicModel::from_config(llama_json()).expect("build");
        let cfg = LoraConfig::builder()
            .r(4)
            .alpha(8.0)
            .dropout(0.0)
            .use_rslora(use_rslora)
            .target_modules(vec!["lm_head".to_string()])
            .build();
        AdaptedModel::attach(base, cfg).expect("attach")
    };

    random::seed(29);
    let mut base = DynamicModel::from_config(llama_json()).expect("build");
    let base_logits = base.forward(&ids, None).expect("base");

    let mut std_model = build_lm_head_only(false);
    let mut rs_model = build_lm_head_only(true);

    // Give both adapters identical weights on lm_head. Since lm_head is linear,
    // rsLoRA's delta must equal sqrt(r) * (standard LoRA's delta) = 2.0 * delta.
    let params = std_model.lora_parameters();
    assert!(!params.is_empty());
    let shared: FlattenedModuleParam = params
        .into_iter()
        .map(|(k, v)| {
            (
                k,
                random::uniform_range(-0.2, 0.2, v.shape(), Dtype::Float32),
            )
        })
        .collect();
    std_model.set_lora_parameters(&shared);
    rs_model.set_lora_parameters(&shared);

    let std_delta = std_model
        .forward(&ids, None)
        .unwrap()
        .subtract(&base_logits);
    let rs_delta = rs_model.forward(&ids, None).unwrap().subtract(&base_logits);
    let expected = std_delta.multiply(&Array::from_f32((4.0f32).sqrt()));
    drain();

    assert!(
        max_abs_diff(&std_delta, &Array::zeros_like(&std_delta)) > 1e-3,
        "lm_head adapter produced zero delta"
    );
    assert!(
        max_abs_diff(&rs_delta, &expected) < 1e-4,
        "rsLoRA delta did not scale by sqrt(r)"
    );
}

#[test]
fn lora_dropout_only_perturbs_while_training_is_enabled() {
    random::seed(31);
    let base = DynamicModel::from_config(llama_json()).expect("build");
    let ids = input_ids(256);

    let cfg = LoraConfig::builder().r(4).alpha(8.0).dropout(0.5).build();
    let mut adapted = AdaptedModel::attach(base, cfg).expect("attach");
    nudge_lora_b(&mut adapted, 0.25);

    TrainableModel::set_training(&mut adapted, false);
    let eval_a = adapted.forward(&ids, None).expect("eval a");
    let eval_b = adapted.forward(&ids, None).expect("eval b");
    drain();
    assert_eq!(
        max_abs_diff(&eval_a, &eval_b),
        0.0,
        "eval mode must be deterministic with dropout enabled"
    );

    TrainableModel::set_training(&mut adapted, true);
    let train_a = adapted.forward(&ids, None).expect("train a");
    let train_b = adapted.forward(&ids, None).expect("train b");
    drain();
    assert!(
        max_abs_diff(&train_a, &eval_a) > 1e-4,
        "training dropout had no effect vs eval mode"
    );
    assert!(
        max_abs_diff(&train_a, &train_b) > 1e-4,
        "training dropout did not vary across draws"
    );
}

#[test]
fn create_cache_with_mode_configures_quantized_cache() {
    // Quantized KV cache requires head_dim to be a multiple of group_size (32).
    let json = r#"{
        "model_type": "llama",
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false
    }"#;
    let base = DynamicModel::from_config(json).expect("build");
    let mut adapted = AdaptedModel::attach(base, LoraConfig::default()).expect("attach");
    let mode = CacheMode::Quantized {
        bits: 8,
        group_size: 32,
    };
    let mut cache = TrainableModel::create_cache_with_mode(&adapted, 32, mode)
        .expect("quantized cache created");
    assert_eq!(cache.config().mode, mode);

    let ids = input_ids(256);
    let logits = adapted
        .model_mut()
        .forward_with_cache(&ids, None, Some(&mut cache))
        .expect("forward with quantized cache");
    drain();
    assert_eq!(cache.seq_len(), ids.dim(1) as usize);
    assert_eq!(logits.dim(1), ids.dim(1));
}

#[test]
fn has_recurrent_layers_distinguishes_hybrid_from_dense() {
    let llama = AdaptedModel::attach(
        DynamicModel::from_config(llama_json()).expect("llama"),
        LoraConfig::default(),
    )
    .expect("attach llama");
    let qwen_next = AdaptedModel::attach(
        DynamicModel::from_config(qwen3_next_json()).expect("qwen3_next"),
        LoraConfig::default(),
    )
    .expect("attach qwen3_next");

    assert!(!TrainableModel::has_recurrent_layers(&llama));
    assert!(TrainableModel::has_recurrent_layers(&qwen_next));
}

#[test]
fn forward_with_images_handles_text_only_and_multimodal() {
    random::seed(37);
    let llama_base = DynamicModel::from_config(llama_json()).expect("llama");
    let mut llama = AdaptedModel::attach(llama_base, LoraConfig::default()).expect("attach");
    let ids = Array::from_i32_slice_shaped(&[1, 2, 3, 4], &[1, 4]);
    let fake_cross = random::normal(&[1, 4, 64], Dtype::Float32);

    assert!(!TrainableModel::is_multimodal(&llama));
    let plain = llama.forward(&ids, None).expect("plain");
    let no_img = TrainableModel::forward_with_images(&mut llama, &ids, None, None).expect("none");
    assert_eq!(max_abs_diff(&plain, &no_img), 0.0);
    assert!(
        TrainableModel::forward_with_images(&mut llama, &ids, None, Some(&fake_cross)).is_err(),
        "non-multimodal architecture must reject image features"
    );

    let mut mllama_base = DynamicModel::from_config(mllama_json()).expect("mllama");
    if let Some(mllama) = mllama_base.as_mllama_mut() {
        for layer in &mut mllama.language_model.layers {
            if layer.is_cross_attention() {
                layer.cross_attn_attn_gate = Param::new(Some(Array::from_slice(&[0.5f32], &[1])));
                layer.cross_attn_mlp_gate = Param::new(Some(Array::from_slice(&[0.5f32], &[1])));
            }
        }
    }
    let mut mllama = AdaptedModel::attach(mllama_base, LoraConfig::default()).expect("attach");
    assert!(TrainableModel::is_multimodal(&mllama));
    let txt_only =
        TrainableModel::forward_with_images(&mut mllama, &ids, None, None).expect("text only");
    let with_img = TrainableModel::forward_with_images(&mut mllama, &ids, None, Some(&fake_cross))
        .expect("with cross states");
    drain();
    assert!(
        max_abs_diff(&txt_only, &with_img) > 1e-5,
        "multimodal cross states did not change logits"
    );
}
