use super::*;
use pmetal_runtime::compat::Dtype;

const GOLDEN_TOKENS: [i32; 21] = [
    1, 2, 3, 4, 5, 44, 58, 12, 25, 3, 9, 52, 41, 43, 52, 37, 24, 48, 2, 37, 43,
];
use serial_test::serial;

fn tiny_config() -> DiffusionGemmaTextConfig {
    DiffusionGemmaTextConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        global_head_dim: 16,
        num_global_key_value_heads: Some(1),
        sliding_window: 8,
        sliding_window_pattern: 3,
        num_experts: 4,
        top_k_experts: 2,
        moe_intermediate_size: 16,
        canvas_length: 8,
        ..Default::default()
    }
}

fn tiny_vision_config() -> Gemma4VisionConfig {
    Gemma4VisionConfig {
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 8,
        pooling_kernel_size: 2,
        patch_size: 2,
        position_embedding_size: 32,
        rope_theta: 100.0,
        ..Default::default()
    }
}

#[test]
fn multimodal_mask_is_causal_or_image_block() {
    // Image tokens at positions 2..=5 (block 0); text elsewhere (−1).
    let block_ids = Array::from_slice(&[-1.0f32, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0], &[1, 8]);
    let (full, _sliding) = build_multimodal_masks(&block_ids, 8, Dtype::Float32);
    let mut full = full.reshape(&[8, 8]);
    full.eval();
    let v = full.to_f32_vec(64).unwrap();
    let allowed: Vec<Vec<i32>> = (0..8)
        .map(|i| {
            (0..8)
                .map(|j| if v[i * 8 + j] > -1.0 { 1 } else { 0 })
                .collect()
        })
        .collect();
    // Causal OR same-image-block (rows 2..=5 additionally see the whole
    // 2..=5 span, including "future" image tokens).
    let expected = vec![
        vec![1, 0, 0, 0, 0, 0, 0, 0],
        vec![1, 1, 0, 0, 0, 0, 0, 0],
        vec![1, 1, 1, 1, 1, 1, 0, 0],
        vec![1, 1, 1, 1, 1, 1, 0, 0],
        vec![1, 1, 1, 1, 1, 1, 0, 0],
        vec![1, 1, 1, 1, 1, 1, 0, 0],
        vec![1, 1, 1, 1, 1, 1, 1, 0],
        vec![1, 1, 1, 1, 1, 1, 1, 1],
    ];
    assert_eq!(allowed, expected);
}

#[test]
fn merge_image_features_scatters_in_order() {
    // text embeds [1,4,2]; image mask marks positions 1 and 2.
    let text = Array::from_slice(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0], &[1, 4, 2]);
    let mask = ops::greater(
        &Array::from_slice(&[0.0f32, 1.0, 1.0, 0.0], &[1, 4]),
        &Array::from_f32(0.5),
    );
    let feats = Array::from_slice(&[10.0, 10.0, 20.0, 20.0], &[2, 2]);

    let mut merged = merge_image_features(&text, &mask, &feats);
    assert_eq!(merged.shape(), &[1, 4, 2]);
    merged.eval();
    assert_eq!(
        merged.to_f32_vec(8).unwrap(),
        vec![1.0, 1.0, 10.0, 10.0, 20.0, 20.0, 4.0, 4.0]
    );
}

#[test]
fn forward_multimodal_runs_and_shapes() {
    let cfg = tiny_config();
    let n_layers = cfg.num_hidden_layers as usize;
    let hidden = cfg.hidden_size;
    let mut enc = DiffusionGemmaEncoderModel::new(cfg).unwrap();
    enc.attach_vision(&tiny_vision_config(), 5).unwrap();

    // 4x4 patch grid → pool k=2 → 4 soft tokens → 4 image tokens (id 5).
    let grid = 4;
    let n = grid * grid;
    let patch_dim = 3 * 2 * 2;
    let pixel_values = pmetal_runtime::compat::random::uniform_f32(&[1, n, patch_dim]);
    let mut coords = Vec::with_capacity((n * 2) as usize);
    for y in 0..grid {
        for x in 0..grid {
            coords.push(x);
            coords.push(y);
        }
    }
    let position_ids = Array::from_slice(&coords, &[1, n, 2]);
    let input_ids = Array::from_slice(&[1, 2, 5, 5, 5, 5, 3], &[1, 7]);

    let (mut out, kvs) = enc
        .forward_multimodal(&input_ids, &pixel_values, &position_ids, true)
        .unwrap();
    assert_eq!(out.shape(), &[1, 7, hidden]);
    assert_eq!(kvs.len(), n_layers);
    out.eval();
    let v = out.to_f32_vec((7 * hidden) as usize).unwrap();
    assert!(
        v.iter().all(|x| x.is_finite()),
        "multimodal output non-finite"
    );
}

#[test]
fn layer_types_pattern_forces_last_full() {
    let cfg = tiny_config();
    let types = cfg.resolved_layer_types();
    assert_eq!(types.len(), 3);
    // pattern 3: idx 2 (i+1=3) is full; last forced full.
    assert_eq!(types[0], "sliding_attention");
    assert_eq!(types[1], "sliding_attention");
    assert_eq!(types[2], "full_attention");
    assert!(cfg.is_full_attention(2));
    assert!(!cfg.is_full_attention(0));
}

#[test]
fn geometry_marks_full_layers_k_eq_v() {
    let geometry = tiny_config().geometry();
    assert!(geometry.attention_k_eq_v);
    // Full layer uses global head dim / global KV heads.
    assert_eq!(geometry.layer_head_dim(2), 16);
    assert_eq!(geometry.layer_num_kv_heads(2), 1);
    assert!(geometry.layer_uses_k_eq_v(2));
    // Sliding layer uses the base geometry with a v_proj.
    assert_eq!(geometry.layer_head_dim(0), 8);
    assert_eq!(geometry.layer_num_kv_heads(0), 2);
    assert!(!geometry.layer_uses_k_eq_v(0));
}

#[test]
#[serial]
fn forward_train_shape_and_finite() {
    let cfg = tiny_config();
    let vocab = cfg.vocab_size;
    let canvas = cfg.canvas_length;
    let mut model = DiffusionGemmaForBlockDiffusion::new(cfg).unwrap();

    // Deterministic context [1, 5] and canvas [1, canvas], all ids < vocab.
    let ctx_ids: Vec<i32> = (0..5).map(|i| (i * 3 + 1) % vocab).collect();
    let context = Array::from_slice(&ctx_ids, &[1, 5]);
    let canvas_ids: Vec<i32> = (0..canvas).map(|i| (i * 7 + 2) % vocab).collect();
    let canvas_arr = Array::from_slice(&canvas_ids, &[1, canvas]);

    let mut logits = model.forward_train(&context, &canvas_arr, None).unwrap();
    assert_eq!(logits.shape(), &[1, canvas, vocab]);
    let v = logits.to_f32_vec((canvas * vocab) as usize).unwrap();
    assert!(
        v.iter().all(|x| x.is_finite()),
        "forward_train produced non-finite logits"
    );
}

/// Adapters on the attention projections, in the encoder and the decoder.
fn attach_attention_adapters(model: &mut DiffusionGemmaForBlockDiffusion) -> usize {
    use pmetal_runtime::compat::VisitLinears;
    let mut attached = 0;
    model.visit_linears_mut("", &mut |path, linear| {
        if path.contains(".self_attn.") {
            linear.attach_lora(4, 8.0, false).unwrap();
            attached += 1;
        }
    });
    attached
}

/// A QLoRA DiffusionGemma (4-bit projections and experts, f32 adapters)
/// must run `forward_train` end-to-end and produce finite,
/// correctly-shaped logits. Uses a config whose `hidden`/`moe_intermediate`
/// are multiples of the minimum group size (32).
#[test]
#[serial]
fn quantized_base_forward_train_finite() {
    use pmetal_runtime::compat::VisitLinears;
    use pmetal_runtime::native_weight::QuantParams;
    let cfg = DiffusionGemmaTextConfig {
        moe_intermediate_size: 32,
        ..tiny_config()
    };
    let vocab = cfg.vocab_size;
    let canvas = cfg.canvas_length;
    let mut model = DiffusionGemmaForBlockDiffusion::new(cfg).unwrap();

    attach_attention_adapters(&mut model);
    model.visit_linears_mut("", &mut |path, linear| {
        if path.contains(".self_attn.") {
            linear
                .quantize(QuantParams {
                    group_size: 32,
                    bits: 4,
                    mode: pmetal_runtime::QuantizedMode::Affine,
                })
                .unwrap();
        }
    });
    model.quantize_experts(32, 4).unwrap();
    assert!(
        model.quantize_experts(48, 4).is_err(),
        "48 is not a group size"
    );

    let ctx_ids: Vec<i32> = (0..5).map(|i| (i * 3 + 1) % vocab).collect();
    let context = Array::from_slice(&ctx_ids, &[1, 5]);
    let canvas_ids: Vec<i32> = (0..canvas).map(|i| (i * 7 + 2) % vocab).collect();
    let canvas_arr = Array::from_slice(&canvas_ids, &[1, canvas]);

    let mut logits = model.forward_train(&context, &canvas_arr, None).unwrap();
    assert_eq!(logits.shape(), &[1, canvas, vocab]);
    let v = logits.to_f32_vec((canvas * vocab) as usize).unwrap();
    assert!(
        v.iter().all(|x| x.is_finite()),
        "quantized forward_train produced non-finite logits"
    );
}

#[test]
#[serial]
fn lora_attach_is_noop_until_trained() {
    use pmetal_runtime::compat::ModuleParametersExt;
    let cfg = tiny_config();
    let vocab = cfg.vocab_size;
    let canvas = cfg.canvas_length;
    let mut model = DiffusionGemmaForBlockDiffusion::new(cfg).unwrap();

    let ctx_ids: Vec<i32> = (0..5).map(|i| (i * 3 + 1) % vocab).collect();
    let context = Array::from_slice(&ctx_ids, &[1, 5]);
    let canvas_ids: Vec<i32> = (0..canvas).map(|i| (i * 7 + 2) % vocab).collect();
    let canvas_arr = Array::from_slice(&canvas_ids, &[1, canvas]);

    let mut before = model.forward_train(&context, &canvas_arr, None).unwrap();
    let before_v = before.to_f32_vec((canvas * vocab) as usize).unwrap();

    // q, k and o everywhere, and v on the layers that have one, in both
    // the encoder and the decoder.
    let attached = attach_attention_adapters(&mut model);
    let layers = 2 * model.encoder.layers.len();
    assert!(attached >= 3 * layers, "only {attached} adapters attached");
    let adapter_keys = model
        .flatten_params()
        .keys()
        .filter(|k| k.ends_with(".lora_a") || k.ends_with(".lora_b"))
        .count();
    assert_eq!(adapter_keys, 2 * attached, "adapters in the parameter tree");

    // B is zero-initialised, so the adapters must not change the output yet.
    let mut after = model.forward_train(&context, &canvas_arr, None).unwrap();
    let after_v = after.to_f32_vec((canvas * vocab) as usize).unwrap();
    let max_diff = before_v
        .iter()
        .zip(&after_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "attaching zero-init LoRA changed the output by {max_diff}"
    );
}

#[test]
#[serial]
fn router_shapes() {
    let cfg = tiny_config();
    let mut router = DiffusionGemmaRouter::new(
        cfg.hidden_size,
        cfg.num_experts,
        cfg.top_k_experts,
        cfg.rms_norm_eps,
    )
    .unwrap();
    let x = pmetal_runtime::compat::random::uniform_range(
        -1.0,
        1.0,
        &[6, cfg.hidden_size],
        pmetal_runtime::compat::Dtype::Float32,
    );
    let (idx, w) = router.route(&x).unwrap();
    idx.eval();
    w.eval();
    assert_eq!(idx.shape(), &[6, cfg.top_k_experts]);
    assert_eq!(w.shape(), &[6, cfg.top_k_experts]);
    let weights = w.as_slice::<f32>().to_vec();
    assert!(weights.iter().all(|v| v.is_finite() && *v >= 0.0));
    for row in weights.chunks_exact(cfg.top_k_experts as usize) {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "router weights row sum={sum}");
    }
}

#[test]
#[serial]
fn experts_shapes() {
    let cfg = tiny_config();
    let mut router = DiffusionGemmaRouter::new(
        cfg.hidden_size,
        cfg.num_experts,
        cfg.top_k_experts,
        cfg.rms_norm_eps,
    )
    .unwrap();
    let mut experts =
        DiffusionGemmaExperts::new(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
            .unwrap();
    experts.gate_up_proj = Param::new(pmetal_runtime::compat::random::uniform_range(
        -0.1,
        0.1,
        experts.gate_up_proj.value.shape(),
        pmetal_runtime::compat::Dtype::Float32,
    ));
    experts.down_proj = Param::new(pmetal_runtime::compat::random::uniform_range(
        -0.1,
        0.1,
        experts.down_proj.value.shape(),
        pmetal_runtime::compat::Dtype::Float32,
    ));
    let x = pmetal_runtime::compat::random::uniform_range(
        -1.0,
        1.0,
        &[6, cfg.hidden_size],
        pmetal_runtime::compat::Dtype::Float32,
    );
    let (idx, w) = router.route(&x).unwrap();
    let out = experts.forward(&x, &idx, &w).unwrap();
    out.eval();
    assert_eq!(out.shape(), &[6, cfg.hidden_size]);
    let vals = out.as_slice::<f32>().to_vec();
    assert!(vals.iter().all(|v| v.is_finite()));
    assert!(vals.iter().any(|&v| v != 0.0));
}

#[test]
#[serial]
fn encoder_forward_shape_and_kv() {
    let cfg = tiny_config();
    let kv_layer_0 = cfg.geometry().layer_num_kv_heads(0);
    let mut model = DiffusionGemmaEncoderModel::new(cfg.clone()).unwrap();
    let input_ids = Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]);
    let (hidden, kvs) = model.forward(&input_ids).unwrap();
    hidden.eval();
    assert_eq!(hidden.shape(), &[1, 5, cfg.hidden_size]);
    assert_eq!(kvs.len(), cfg.num_hidden_layers as usize);
    // Layer 0 is sliding: [B, n_kv_heads, seq, head_dim].
    assert_eq!(kvs[0].0.shape(), &[1, kv_layer_0, 5, cfg.head_dim]);
    let vals = hidden.as_slice::<f32>().to_vec();
    assert!(vals.iter().all(|v| v.is_finite()));
    assert!(vals.iter().any(|&v| v != 0.0));
}

#[test]
#[serial]
fn decoder_forward_shape() {
    let cfg = tiny_config();
    // Encoder produces the read-only KV the decoder reads.
    let mut encoder = DiffusionGemmaEncoderModel::new(cfg.clone()).unwrap();
    let prompt = Array::from_slice(&[1i32, 2, 3, 4, 5, 6], &[1, 6]);
    let (_enc_hidden, kvs) = encoder.forward(&prompt).unwrap();

    let mut decoder = DiffusionGemmaDecoderModel::new(cfg.clone()).unwrap();
    let canvas_ids = Array::from_slice(&[7i32, 8, 9, 10], &[1, 4]);
    // Step 0: no self-conditioning signal.
    let out = decoder.forward(&canvas_ids, &kvs, None).unwrap();
    out.eval();
    assert_eq!(out.shape(), &[1, 4, cfg.hidden_size]);

    // Step >0: with self-conditioning logits over the vocab.
    let sc_logits = pmetal_runtime::compat::random::uniform_range(
        -1.0,
        1.0,
        &[1, 4, cfg.vocab_size],
        pmetal_runtime::compat::Dtype::Float32,
    );
    let out2 = decoder
        .forward(&canvas_ids, &kvs, Some(&sc_logits))
        .unwrap();
    out2.eval();
    assert_eq!(out2.shape(), &[1, 4, cfg.hidden_size]);
    let v1 = out.as_slice::<f32>().to_vec();
    let v2 = out2.as_slice::<f32>().to_vec();
    assert!(v1.iter().all(|v| v.is_finite()) && v2.iter().all(|v| v.is_finite()));
    assert!(
        v1.iter().zip(&v2).any(|(a, b)| (a - b).abs() > 1e-6),
        "self-conditioning logits had no effect on decoder output"
    );
}

#[test]
#[serial]
fn entropy_bound_accept_basic() {
    // One near-deterministic position (entropy ≈ 0) and two uniform
    // (entropy ≈ log 8). Sorted ascending the entropies are ≈ [0, 2.08,
    // 2.08]; the acceptance test `cum_entropy_excluding_self <= 0.1` gives
    // excl ≈ [0, 0, 2.08], so the lowest slot and the next (preceded only
    // by the ≈0 slot) accept, and the last (preceded by 2.08) rejects.
    let vocab = 8;
    let mut rows: Vec<f32> = vec![10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0];
    rows.extend_from_slice(&[0.0; 8]); // uniform (entropy ≈ log 8)
    rows.extend_from_slice(&[0.0; 8]); // uniform (entropy ≈ log 8)
    let logits = Array::from_slice(&rows, &[1, 3, vocab]);
    let current = Array::from_slice(&[100i32, 101, 102], &[1, 3]);
    let denoiser = Array::from_slice(&[200i32, 201, 202], &[1, 3]);
    let (accepted, mask) = entropy_bound_accept(&logits, &current, &denoiser, 0.1);

    let mask_v: Vec<f32> = {
        let m = mask.as_type::<f32>();
        m.eval();
        m.as_slice::<f32>().to_vec()
    };
    assert_eq!(mask_v, vec![1.0, 1.0, 0.0]);
    let acc_v: Vec<i32> = {
        let a = accepted.as_type::<i32>();
        a.eval();
        a.as_slice::<i32>().to_vec()
    };
    // Accepted slots take the denoiser token; rejected keeps current.
    assert_eq!(acc_v, vec![200, 201, 102]);
}

#[test]
#[serial]
fn generate_structural_and_deterministic() {
    let cfg = tiny_config();
    let mut model = DiffusionGemmaForBlockDiffusion::new(cfg.clone()).unwrap();
    let prompt = Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]);
    let gen_cfg = DiffusionGemmaGenerationConfig {
        max_new_tokens: cfg.canvas_length,
        max_denoising_steps: 3,
        eos_token_ids: vec![], // no early EOS stop
        ..Default::default()
    };

    let out = model.generate(&prompt, &gen_cfg, 7).unwrap();
    // One canvas block appended (max_new_tokens == canvas_length).
    assert_eq!(out.shape(), &[1, 5 + cfg.canvas_length]);

    // Same seed → identical trajectory.
    let out_a = model.generate(&prompt, &gen_cfg, 42).unwrap();
    let out_b = model.generate(&prompt, &gen_cfg, 42).unwrap();
    let va: Vec<f32> = {
        let a = out_a.as_type::<f32>();
        a.eval();
        a.as_slice::<f32>().to_vec()
    };
    let vb: Vec<f32> = {
        let b = out_b.as_type::<f32>();
        b.eval();
        b.as_slice::<f32>().to_vec()
    };
    assert_eq!(
        va, vb,
        "generation must be deterministic under a fixed seed"
    );
}

/// The tokens a seeded generation produces from a seeded tiny model are a
/// fixed sequence: the denoiser's proposal is the runtime sampler's draw
/// (see `generate`), and this pins that the draws are the ones the
/// hand-written categorical made before it took that path.
#[test]
#[serial]
fn a_seeded_generation_is_a_fixed_token_sequence() {
    use pmetal_runtime::compat::random;

    random::seed(7);
    let cfg = tiny_config();
    let mut model = DiffusionGemmaForBlockDiffusion::new(cfg.clone()).unwrap();
    let prompt = Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]);
    let gen_cfg = DiffusionGemmaGenerationConfig {
        max_new_tokens: 2 * cfg.canvas_length,
        max_denoising_steps: 4,
        eos_token_ids: vec![],
        ..Default::default()
    };
    let out = model
        .generate(&prompt, &gen_cfg, 42)
        .unwrap()
        .as_type::<i32>();
    out.eval();
    let tokens = out.as_slice::<i32>().to_vec();
    assert_eq!(tokens, GOLDEN_TOKENS);
}

/// A seed is a function of itself alone: other draws on the thread
/// between two generations don't change what a seed generates, and a
/// generation neither reseeds nor advances the thread's key.
#[test]
#[serial]
fn a_seeded_generation_is_independent_of_the_thread_key() {
    use pmetal_runtime::compat::{Dtype, random};

    let cfg = tiny_config();
    let mut model = DiffusionGemmaForBlockDiffusion::new(cfg.clone()).unwrap();
    let prompt = Array::from_slice(&[1i32, 2, 3, 4, 5], &[1, 5]);
    let gen_cfg = DiffusionGemmaGenerationConfig {
        max_new_tokens: 2 * cfg.canvas_length,
        max_denoising_steps: 4,
        eos_token_ids: vec![],
        ..Default::default()
    };
    let tokens = |a: Array| {
        let a = a.as_type::<i32>();
        a.eval();
        a.as_slice::<i32>().to_vec()
    };
    let thread_draw = || tokens(random::randint(0, 1 << 30, &[8], Dtype::Int32, None));

    random::seed(1);
    let a = tokens(model.generate(&prompt, &gen_cfg, 42).unwrap());
    let after_a = thread_draw();
    random::seed(99);
    let _ = thread_draw();
    let b = tokens(model.generate(&prompt, &gen_cfg, 42).unwrap());
    assert_eq!(a, b, "the same seed generated different tokens");

    // The thread's key went on from where it was, untouched.
    random::seed(1);
    assert_eq!(thread_draw(), after_a, "generate moved the thread's key");

    let c = tokens(model.generate(&prompt, &gen_cfg, 43).unwrap());
    assert_ne!(a, c, "another seed generated the same tokens");
    pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
}
