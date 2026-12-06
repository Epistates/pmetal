use super::*;
use serial_test::serial;

/// The gated norm is `act(gate) * rms_norm(x)`, the product taken in float32
/// and rounded once: for either activation, in bf16, at decode and prefill
/// lengths.
#[test]
#[serial]
fn the_gated_norm_is_its_formula_in_f32_rounded_once() {
    for activation in [GateActivation::Silu, GateActivation::Sigmoid] {
        for seq in [1, 7, 33] {
            let mut norm = Qwen3NextRMSNormGated::new(64, 1e-6).unwrap();
            norm.gate_activation = activation;
            let x = pmetal_runtime::compat::random::normal(&[1, seq, 64], Dtype::Bfloat16);
            let gate = pmetal_runtime::compat::random::normal(&[1, seq, 64], Dtype::Bfloat16);
            let got = norm.forward(&x, Some(&gate)).unwrap();
            assert_eq!(got.dtype(), Dtype::Bfloat16);

            let f32s = |a: &Array| a.as_dtype(Dtype::Float32.as_i32());
            let normed = f32s(&pmetal_runtime::compat::fast::rms_norm(
                &x,
                norm.weight.as_ref(),
                norm.eps,
            ));
            let act = match activation {
                GateActivation::Silu => nn::silu(&f32s(&gate)),
                GateActivation::Sigmoid => nn::sigmoid(&f32s(&gate)),
            };
            let want = act.multiply(&normed).as_dtype(Dtype::Bfloat16.as_i32());
            let diff = f32s(&got).subtract(&f32s(&want)).abs().max(None).item_f32();
            assert!(
                diff <= 1e-2,
                "{activation:?} at {seq} tokens differs from its formula by {diff}"
            );
        }
    }
    pmetal_runtime::check_unobserved_error().expect("no runtime op failed");
}

fn tiny_config() -> Qwen3NextConfig {
    Qwen3NextConfig {
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 4,
        num_attention_heads: 2,
        num_key_value_heads: Some(1),
        head_dim: Some(16),
        vocab_size: 100,
        linear_num_value_heads: 2,
        linear_num_key_heads: 1,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        num_experts: 0,
        num_experts_per_tok: 0,
        decoder_sparse_step: 1,
        moe_intermediate_size: 16,
        shared_expert_intermediate_size: 32,
        mlp_only_layers: vec![],
        norm_topk_prob: false,
        tie_word_embeddings: true,
        ..Default::default()
    }
}

#[test]
fn test_config_layer_types() {
    let config = tiny_config();
    // With full_attention_interval=4, layers 0,1,2 are linear, layer 3 is full
    assert!(config.is_linear_layer(0), "Layer 0 should be linear");
    assert!(config.is_linear_layer(1), "Layer 1 should be linear");
    assert!(config.is_linear_layer(2), "Layer 2 should be linear");
    assert!(
        !config.is_linear_layer(3),
        "Layer 3 should be full attention"
    );
}

#[test]
fn test_config_deserialization() {
    // Minimal config JSON similar to Qwen3.5-0.8B
    let json = r#"{
        "model_type": "qwen3_next",
        "hidden_size": 1536,
        "intermediate_size": 4096,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 151936,
        "linear_num_value_heads": 8,
        "linear_num_key_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "num_experts": 512,
        "num_experts_per_tok": 8,
        "decoder_sparse_step": 1,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 4096,
        "mlp_only_layers": [0, 1, 2, 3],
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": true
    }"#;

    let config: Qwen3NextConfig = serde_json::from_str(json).unwrap();
    assert_eq!(config.hidden_size, 1536);
    assert_eq!(config.num_experts, 512);
    assert_eq!(config.full_attention_interval, 4);
    assert_eq!(config.partial_rotary_factor, 0.25);
    assert_eq!(config.mlp_only_layers, vec![0, 1, 2, 3]);
    assert!(config.is_linear_layer(0));
    assert!(!config.is_linear_layer(3));
}

#[test]
fn test_model_config_trait() {
    let config = tiny_config();
    assert_eq!(config.model_type(), "qwen3_next");
    assert_eq!(config.vocab_size(), 100);
    assert_eq!(config.hidden_size(), 32);
    assert_eq!(config.num_hidden_layers(), 4);
    assert_eq!(ModelConfig::head_dim(&config), 16);
}

#[test]
#[serial]
fn test_mlp_forward_shape() {
    let mut mlp = Qwen3NextMLP::new(32, 64).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    let output = mlp.forward(&x).unwrap();
    assert_eq!(output.shape(), &[1, 4, 32]);
}

#[test]
#[serial]
fn test_mlp_forward_matches_manual_swiglu() {
    let mut mlp = Qwen3NextMLP::new(32, 64).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);

    let gate = mlp.gate_proj.forward(&x).unwrap();
    let up = mlp.up_proj.forward(&x).unwrap();
    let expected = mlp
        .down_proj
        .forward(&nn::silu(&gate).unwrap().multiply(&up).unwrap())
        .unwrap();
    let actual = mlp.forward(&x).unwrap();
    let max_diff = actual
        .subtract(&expected)
        .unwrap()
        .abs()
        .unwrap()
        .max(None)
        .unwrap()
        .item::<f32>();
    assert!(max_diff < 1e-5, "max diff too high: {max_diff}");
}

#[test]
#[serial]
fn test_gated_rms_norm() {
    let norm = Qwen3NextRMSNormGated::new(32, 1e-6).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);

    // Without gate
    let out1 = norm.forward(&x, None).unwrap();
    assert_eq!(out1.shape(), &[1, 4, 32]);

    // With gate
    let gate =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    let out2 = norm.forward(&x, Some(&gate)).unwrap();
    assert_eq!(out2.shape(), &[1, 4, 32]);
}

#[test]
#[serial]
fn test_attention_output_shape() {
    let config = tiny_config();
    let mut attn = Qwen3NextAttention::new(&config).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    let output = attn.forward(&x, None, None, None).unwrap();
    assert_eq!(output.shape(), &[1, 4, 32]);
}

#[test]
fn test_attention_mask_type_selection() {
    assert_eq!(
        Qwen3NextAttention::mask_type(None),
        AttentionMaskType::Causal
    );
    let custom_mask =
        pmetal_runtime::compat::ops::ones(&[1, 1, 1, 1], pmetal_runtime::compat::Dtype::Bool);
    assert_eq!(
        Qwen3NextAttention::mask_type(Some(&custom_mask)),
        AttentionMaskType::None
    );
}

#[test]
#[serial]
fn test_gdn_output_shape() {
    let config = tiny_config();
    let mut gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    let output = gdn.forward(&x, None, None).unwrap();
    assert_eq!(output.shape(), &[1, 4, 32]);
}

/// ⚠️ An uncached forward is what training differentiates. It used the
/// fused GDN Metal kernel, which has no VJP, so value_and_grad threw
/// "[Primitive::vjp] Not implemented for CustomKernel" and LoRA training
/// on Qwen3.5 reported NaN loss. (The bridge turns the throw into a
/// placeholder array, so check its error channel, not just the shape.)
#[test]
#[serial]
fn test_gdn_uncached_forward_is_differentiable() {
    // The fused kernel only takes key dims that are a multiple of 32, so
    // tiny_config's 16 would never reach it.
    let config = Qwen3NextConfig {
        linear_key_head_dim: 32,
        linear_value_head_dim: 32,
        ..tiny_config()
    };
    let mut gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    pmetal_runtime::clear_last_error();
    let (loss, grads) = pmetal_runtime::compat::nn::value_and_grad_explicit(
        |arrays: &[Array]| gdn.forward(&arrays[0], None, None).unwrap().sum(None),
        std::slice::from_ref(&x),
        &[],
    )
    .unwrap();
    pmetal_runtime::check_unobserved_error().expect("no bridge op failed under value_and_grad");

    assert!(loss.item::<f32>().is_finite());
    // Evaluate before reading: as_slice on a lazy array reads a null pointer.
    grads[0].eval();
    pmetal_runtime::check_unobserved_error().expect("the gradient evaluates");
    let dx = grads[0].as_slice::<f32>();
    assert!(dx.iter().all(|g| g.is_finite()), "finite input gradient");
    assert!(dx.iter().any(|g| *g != 0.0), "non-zero input gradient");
}

#[test]
fn test_sanitize_weights_keeps_legacy_norm_shift_when_needed() {
    let config = tiny_config();
    let mut weights = HashMap::from([
        (
            "model.language_model.layers.0.input_layernorm.weight".to_string(),
            Array::from_slice(&[0.25f32, -0.5, 1.0], &[3]),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight".to_string(),
            Array::zeros_f32(&[4, 1, 4]),
        ),
        ("mtp.fc.weight".to_string(), Array::from_f32(1.0)),
    ]);

    sanitize_weights(&mut weights, &config, Qwen3NextSanitizeOptions::default()).unwrap();

    let shifted = weights
        .get("model.layers.0.input_layernorm.weight")
        .unwrap()
        .cast(pmetal_runtime::compat::Dtype::Float32)
        .unwrap();
    // cast() is lazy; evaluate before reading via as_slice() to avoid a
    // null-dereference inside Buffer::raw_ptr on an unevaluated array.
    shifted.eval();
    let shifted_vec: Vec<f32> = shifted.as_slice().to_vec();
    assert_eq!(shifted_vec, vec![1.25, 0.5, 2.0]);
}

#[test]
#[serial]
fn test_gdn_combined_input_projection_matches_separate_linears() {
    let config = tiny_config();
    let mut gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let x =
        pmetal_runtime::compat::random::normal(&[1, 1, 32], pmetal_runtime::compat::Dtype::Float32);

    let separate = gdn.project(&x, false).unwrap();
    let fused = gdn.project(&x, true).unwrap();
    let max_diff = |a: &Array, b: &Array| {
        assert_eq!(a.shape(), b.shape());
        a.subtract(b).abs().max(None).item::<f32>()
    };
    for (name, fused, separate) in [
        ("qkv", &fused.0, &separate.0),
        ("z", &fused.1, &separate.1),
        ("b", &fused.2, &separate.2),
        ("a", &fused.3, &separate.3),
    ] {
        let diff = max_diff(fused, separate);
        assert!(diff < 1e-5, "fused {name} projection diverged: {diff}");
    }
}

#[test]
fn test_gdn_combined_input_projection_is_gated_by_hidden_size_and_decode_shape() {
    let mut config = tiny_config();
    config.hidden_size = 2048;
    let gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let decode = Array::zeros_f32(&[1, 1, 2048]);
    let prefill = Array::zeros_f32(&[1, 2, 2048]);

    // Only a decode step that has a cache to decode against fuses.
    assert!(gdn.uses_fused_projection(&decode, None, true));
    assert!(!gdn.uses_fused_projection(&decode, None, false));
    assert!(!gdn.uses_fused_projection(&prefill, None, true));

    let mut large_config = config.clone();
    large_config.hidden_size = 4096;
    let large_gdn = Qwen3NextGatedDeltaNet::new(&large_config).unwrap();
    assert!(!large_gdn.uses_fused_projection(&decode, None, true));
}

#[test]
fn test_sparse_moe_shared_forward_matches_separate_paths() {
    let config = tiny_config();
    let mut moe = Qwen3NextSparseMoeBlock::new(&config).unwrap();
    let x = pmetal_runtime::compat::random::normal(
        &[5, config.hidden_size],
        pmetal_runtime::compat::Dtype::Float32,
    );

    let shared_ref = moe.shared_expert.forward(&x).unwrap();
    let gate_ref = moe.shared_expert_gate.forward(&x).unwrap();
    let (shared_y, shared_gate_logit) = moe.forward_shared_expert_and_gate(&x).unwrap();

    shared_ref.eval().unwrap();
    gate_ref.eval().unwrap();
    shared_y.eval().unwrap();
    shared_gate_logit.eval().unwrap();

    let max_shared_diff = shared_y
        .subtract(&shared_ref)
        .unwrap()
        .abs()
        .unwrap()
        .max(None)
        .unwrap()
        .item::<f32>();
    let max_gate_diff = shared_gate_logit
        .subtract(&gate_ref)
        .unwrap()
        .abs()
        .unwrap()
        .max(None)
        .unwrap()
        .item::<f32>();

    assert!(
        max_shared_diff < 1e-5,
        "combined shared expert diverged: {max_shared_diff}"
    );
    assert!(
        max_gate_diff < 1e-5,
        "combined shared gate diverged: {max_gate_diff}"
    );
}

#[test]
fn test_sparse_moe_shared_combined_projection_refreshes_after_weight_replacement() {
    let config = tiny_config();
    let mut moe = Qwen3NextSparseMoeBlock::new(&config).unwrap();
    let x = pmetal_runtime::compat::random::normal(
        &[3, config.hidden_size],
        pmetal_runtime::compat::Dtype::Float32,
    );

    let _ = moe.forward_shared_expert_and_gate(&x).unwrap();
    let initial_signature = moe.shared_combined_in_proj_signature.clone().unwrap();

    let replacement = Array::ones_f32(&[1, config.hidden_size]);
    moe.shared_expert_gate.weight = Param::new(replacement);

    let gate_ref = moe.shared_expert_gate.forward(&x).unwrap();
    let (_, shared_gate_logit) = moe.forward_shared_expert_and_gate(&x).unwrap();

    gate_ref.eval().unwrap();
    shared_gate_logit.eval().unwrap();

    let max_gate_diff = shared_gate_logit
        .subtract(&gate_ref)
        .unwrap()
        .abs()
        .unwrap()
        .max(None)
        .unwrap()
        .item::<f32>();

    assert!(
        max_gate_diff < 1e-5,
        "refreshed shared gate diverged: {max_gate_diff}"
    );
    assert_ne!(
        moe.shared_combined_in_proj_signature.as_ref().unwrap(),
        &initial_signature
    );
}

/// The sparse block returns its own output; the decoder layer adds the
/// residual. With every weight zero nothing should come out. It used to
/// return its input, which the decoder then added to the residual stream a
/// second time.
#[test]
#[serial]
fn test_sparse_moe_block_output_excludes_its_input() {
    use pmetal_runtime::compat::ModuleParametersExt;

    let config = Qwen3NextConfig {
        num_experts: 4,
        num_experts_per_tok: 2,
        norm_topk_prob: true,
        ..tiny_config()
    };
    let mut moe = Qwen3NextSparseMoeBlock::new(&config).unwrap();
    for (_, p) in moe.flatten_params_mut() {
        let shape = p.shape().to_vec();
        *p = Array::zeros_f32(&shape);
    }
    let x = Array::ones_f32(&[1, 3, config.hidden_size]);
    let y = moe.forward(&x).unwrap();
    y.eval();
    let values: Vec<f32> = y.as_slice().to_vec();
    assert!(
        values.iter().all(|&v| v == 0.0),
        "zero-weight MoE block returned its input: {values:?}"
    );
}

/// A prefill sorts its (token, expert) pairs by expert before the gather
/// matmuls and a decode step does not; the two orders compute the same
/// block, values and gradients: tokens run alone (router order) against the
/// whole sequence in one pass (grouped), the expert weights' gradient
/// summed over the tokens against the whole sequence's.
#[test]
#[serial]
fn a_sequence_through_a_sparse_block_is_its_tokens_through_it() {
    let config = Qwen3NextConfig {
        num_experts: 8,
        num_experts_per_tok: 2,
        norm_topk_prob: true,
        ..tiny_config()
    };
    let mut moe = Qwen3NextSparseMoeBlock::new(&config).unwrap();
    let randn = |shape: &[i32]| pmetal_runtime::compat::random::normal(shape, Dtype::Float32);
    *moe.gate.weight = randn(&[8, 32]);
    moe.switch_mlp.gate_proj.weight = randn(&[8, 16, 32]);
    moe.switch_mlp.up_proj.weight = randn(&[8, 16, 32]);
    moe.switch_mlp.down_proj.weight = randn(&[8, 32, 16]);
    *moe.shared_expert.gate_proj.weight = randn(&[32, 32]);
    *moe.shared_expert.up_proj.weight = randn(&[32, 32]);
    *moe.shared_expert.down_proj.weight = randn(&[32, 32]);
    *moe.shared_expert_gate.weight = randn(&[1, 32]);

    // 40 tokens x 2 experts: past the 64-pair threshold only with a
    // second row, so use two sequences' worth.
    let tokens = 40;
    let x = randn(&[2, tokens, 32]);
    let max_diff = |a: &Array, b: &Array| a.subtract(b).abs().max(None).item::<f32>();

    // Values: the whole batch against one token at a time.
    let whole = moe.forward(&x).unwrap();
    let mut rows = Vec::new();
    for b in 0..2 {
        for t in 0..tokens {
            let token = slice_axis(&slice_axis(&x, 0, b, b + 1), 1, t, t + 1);
            rows.push(moe.forward(&token).unwrap().reshape(&[1, 32]));
        }
    }
    let rows_ref: Vec<&Array> = rows.iter().collect();
    let alone = ops::concatenate_axis(&rows_ref, 0).reshape(&[2, tokens, 32]);
    let value_scale = whole.abs().max(None).item::<f32>().max(1.0);
    assert!(
        max_diff(&whole, &alone) / value_scale < 1e-5,
        "values differ by {} (scale {value_scale})",
        max_diff(&whole, &alone)
    );

    // Gradient of sum(output) with respect to the gate expert stack.
    let stack = moe.switch_mlp.gate_proj.weight.as_ref().clone();
    let mut grad_of = |input: &Array| {
        let (_, grads) = pmetal_runtime::compat::nn::value_and_grad_explicit(
            |arrays: &[Array]| {
                moe.switch_mlp.gate_proj.weight = arrays[0].clone();
                moe.forward(&arrays[1]).unwrap().sum(None)
            },
            &[stack.clone(), input.clone()],
            &[],
        )
        .unwrap();
        pmetal_runtime::check_unobserved_error().expect("no op failed under the trace");
        grads
    };
    let whole_grads = grad_of(&x);
    let mut summed: Option<Array> = None;
    let mut dx_rows = Vec::new();
    for b in 0..2 {
        for t in 0..tokens {
            let token = slice_axis(&slice_axis(&x, 0, b, b + 1), 1, t, t + 1);
            let grads = grad_of(&token);
            summed = Some(match summed {
                Some(acc) => acc.add(&grads[0]),
                None => grads[0].clone(),
            });
            dx_rows.push(grads[1].reshape(&[1, 32]));
        }
    }
    let summed = summed.unwrap();
    let dx_refs: Vec<&Array> = dx_rows.iter().collect();
    let dx_alone = ops::concatenate_axis(&dx_refs, 0).reshape(&[2, tokens, 32]);
    assert!(
        whole_grads[0].abs().sum(None).item::<f32>() > 0.0,
        "the stack's gradient is not zero"
    );
    let scale = summed.abs().max(None).item::<f32>().max(1.0);
    assert!(
        max_diff(&whole_grads[0], &summed) / scale < 1e-4,
        "expert gradient differs by {} (scale {scale})",
        max_diff(&whole_grads[0], &summed)
    );
    let dx_scale = dx_alone.abs().max(None).item::<f32>().max(1.0);
    assert!(
        max_diff(&whole_grads[1], &dx_alone) / dx_scale < 1e-4,
        "input gradient differs by {} (scale {dx_scale})",
        max_diff(&whole_grads[1], &dx_alone)
    );
}

/// The routing weights are float32 (the softmax is), but the block
/// computes in the model's dtype: the weights are cast to it before they
/// scale the experts' outputs, as transformers does, so a bf16 model's
/// hidden state stays bf16 through a sparse layer.
#[test]
#[serial]
fn a_bf16_sparse_block_returns_bf16() {
    use pmetal_runtime::compat::ModuleParametersExt;

    let config = Qwen3NextConfig {
        num_experts: 4,
        num_experts_per_tok: 2,
        norm_topk_prob: true,
        ..tiny_config()
    };
    let mut moe = Qwen3NextSparseMoeBlock::new(&config).unwrap();
    for (_, p) in moe.flatten_params_mut() {
        let shape = p.shape().to_vec();
        *p = pmetal_runtime::compat::random::normal(&shape, Dtype::Bfloat16);
    }
    let x = pmetal_runtime::compat::random::normal(&[1, 3, config.hidden_size], Dtype::Bfloat16);
    let y = moe.forward(&x).unwrap();
    y.eval();
    assert_eq!(y.dtype(), Dtype::Bfloat16);
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A decode step through the cache is the last position of the whole
/// sequence run in one pass without one: output, convolution window and
/// recurrent state.
#[test]
#[serial]
fn test_gdn_cached_decode_matches_the_whole_sequence() {
    let config = tiny_config();
    let mut gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let sequence =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    let max_diff = |a: &Array, b: &Array| a.subtract(b).abs().max(None).item::<f32>();

    let mut whole_cache = MambaCacheEntry::default();
    let whole = gdn
        .forward(&sequence, None, Some(&mut whole_cache))
        .unwrap();

    let mut cache = MambaCacheEntry::default();
    gdn.forward(&slice_axis(&sequence, 1, 0, 3), None, Some(&mut cache))
        .unwrap();
    let decoded = gdn
        .forward(&slice_axis(&sequence, 1, 3, 4), None, Some(&mut cache))
        .unwrap();

    let output_diff = max_diff(&decoded, &slice_axis(&whole, 1, 3, 4));
    assert!(
        output_diff < 1e-4,
        "cached decode output diverged from the whole sequence: {output_diff}"
    );
    let conv_diff = max_diff(
        cache.conv_state.as_ref().unwrap(),
        whole_cache.conv_state.as_ref().unwrap(),
    );
    assert!(
        conv_diff < 1e-6,
        "cached decode conv state diverged: {conv_diff}"
    );
    let ssm_diff = max_diff(
        cache.ssm_state.as_ref().unwrap(),
        whole_cache.ssm_state.as_ref().unwrap(),
    );
    assert!(
        ssm_diff < 1e-4,
        "cached decode SSM state diverged: {ssm_diff}"
    );
}

/// A GDN layer with its weights rounded to bf16, as a released checkpoint
/// loads them.
fn bf16_gdn(config: &Qwen3NextConfig) -> Qwen3NextGatedDeltaNet {
    let mut gdn = Qwen3NextGatedDeltaNet::new(config).unwrap();
    let to_bf16 = |w: &Array| w.as_dtype(Dtype::Bfloat16.as_i32());
    for linear in [
        &mut gdn.in_proj_qkv,
        &mut gdn.in_proj_z,
        &mut gdn.in_proj_b,
        &mut gdn.in_proj_a,
        &mut gdn.out_proj,
    ] {
        *linear.weight = to_bf16(linear.weight.as_ref());
    }
    *gdn.conv1d.weight = to_bf16(gdn.conv1d.weight.as_ref());
    *gdn.norm.weight = to_bf16(gdn.norm.weight.as_ref());
    *gdn.a_log = to_bf16(gdn.a_log.as_ref());
    *gdn.dt_bias = to_bf16(gdn.dt_bias.as_ref());
    gdn
}

/// The recurrent state is a running sum of rank-one updates over the whole
/// context: rounding it to the model's bf16 after every token loses a
/// little of every update, and the loss compounds. It is carried in
/// float32 whatever the activations' dtype; the conv state, a window of
/// the activations themselves, keeps theirs.
#[test]
#[serial]
fn the_recurrent_state_is_carried_in_f32_for_a_bf16_layer() {
    let config = tiny_config();
    let mut gdn = bf16_gdn(&config);
    let bf16 = |shape: &[i32]| {
        pmetal_runtime::compat::random::normal(shape, Dtype::Float32)
            .as_dtype(Dtype::Bfloat16.as_i32())
    };
    let mut cache = MambaCacheEntry::default();

    // A cached prefill, then a decode step (the fused projection path).
    gdn.forward(&bf16(&[1, 5, 32]), None, Some(&mut cache))
        .unwrap();
    assert_eq!(
        cache.ssm_state.as_ref().unwrap().dtype(),
        Dtype::Float32,
        "state after a prefill"
    );
    assert_eq!(cache.conv_state.as_ref().unwrap().dtype(), Dtype::Bfloat16);
    gdn.forward(&bf16(&[1, 1, 32]), None, Some(&mut cache))
        .unwrap();
    assert_eq!(
        cache.ssm_state.as_ref().unwrap().dtype(),
        Dtype::Float32,
        "state after a decode step"
    );
    assert_eq!(cache.conv_state.as_ref().unwrap().dtype(), Dtype::Bfloat16);
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// Weights replaced after a decode step (a merge, a reload, an optimizer
/// step) are the ones the next step multiplies by: the decode fast path
/// keeps a concatenated copy of the four input projections.
#[test]
#[serial]
fn a_decode_step_uses_the_weights_in_place_after_they_are_replaced() {
    let config = tiny_config();
    let mut gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let prefill = pmetal_runtime::compat::random::normal(&[1, 3, 32], Dtype::Float32);
    let decode = pmetal_runtime::compat::random::normal(&[1, 1, 32], Dtype::Float32);
    let mut cache = MambaCacheEntry::default();
    gdn.forward(&prefill, None, Some(&mut cache)).unwrap();
    // Populate the fast path's concatenated copy.
    let mut warm = cache.clone();
    gdn.forward(&decode, None, Some(&mut warm)).unwrap();

    for linear in [
        &mut gdn.in_proj_qkv,
        &mut gdn.in_proj_z,
        &mut gdn.in_proj_b,
        &mut gdn.in_proj_a,
    ] {
        let shape = linear.weight.as_ref().shape().to_vec();
        *linear.weight = pmetal_runtime::compat::random::normal(&shape, Dtype::Float32);
    }

    // The same layer, built fresh around the replaced weights.
    let mut fresh = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    *fresh.in_proj_qkv.weight = gdn.in_proj_qkv.weight.as_ref().clone();
    *fresh.in_proj_z.weight = gdn.in_proj_z.weight.as_ref().clone();
    *fresh.in_proj_b.weight = gdn.in_proj_b.weight.as_ref().clone();
    *fresh.in_proj_a.weight = gdn.in_proj_a.weight.as_ref().clone();
    *fresh.out_proj.weight = gdn.out_proj.weight.as_ref().clone();
    *fresh.conv1d.weight = gdn.conv1d.weight.as_ref().clone();
    *fresh.norm.weight = gdn.norm.weight.as_ref().clone();
    *fresh.a_log = gdn.a_log.as_ref().clone();
    *fresh.dt_bias = gdn.dt_bias.as_ref().clone();

    let mut fresh_cache = cache.clone();
    let want = fresh
        .forward(&decode, None, Some(&mut fresh_cache))
        .unwrap();
    let got = gdn.forward(&decode, None, Some(&mut cache)).unwrap();
    let max_diff = want.subtract(&got).abs().max(None).item::<f32>();
    assert!(
        max_diff < 1e-4,
        "a decode step after a weight replacement differs from a layer built on those weights by {max_diff}"
    );
}

/// A prompt prefilled in passes of any size leaves the layer's state, and
/// produces the outputs, of one pass over the whole prompt: the passes cut
/// the convolution window (kernel 4) at every offset.
#[test]
#[serial]
fn passes_of_any_size_leave_the_state_of_one_pass() {
    let config = tiny_config();
    let mut gdn = Qwen3NextGatedDeltaNet::new(&config).unwrap();
    let tokens = 11;
    let x = pmetal_runtime::compat::random::normal(&[1, tokens, 32], Dtype::Float32);
    let max_abs = |a: &Array, b: &Array| {
        let d = a.subtract(b).unwrap().abs().unwrap();
        d.max(None).unwrap().item::<f32>()
    };

    let mut whole_cache = MambaCacheEntry::default();
    let whole = gdn.forward(&x, None, Some(&mut whole_cache)).unwrap();
    for chunk in [1, 2, 3, 4, 5, 7] {
        let mut cache = MambaCacheEntry::default();
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < tokens {
            let end = (start + chunk).min(tokens);
            outputs.push(
                gdn.forward(&slice_axis(&x, 1, start, end), None, Some(&mut cache))
                    .unwrap(),
            );
            start = end;
        }
        let refs: Vec<&Array> = outputs.iter().collect();
        let joined = ops::concatenate_axis(&refs, 1);
        assert!(
            max_abs(&joined, &whole) < 1e-4,
            "chunk {chunk}: outputs differ by {}",
            max_abs(&joined, &whole)
        );
        assert!(
            max_abs(
                cache.conv_state.as_ref().unwrap(),
                whole_cache.conv_state.as_ref().unwrap()
            ) < 1e-6,
            "chunk {chunk}: conv state"
        );
        assert!(
            max_abs(
                cache.ssm_state.as_ref().unwrap(),
                whole_cache.ssm_state.as_ref().unwrap()
            ) < 1e-4,
            "chunk {chunk}: recurrent state"
        );
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

#[test]
#[serial]
fn test_profiled_forward_collects_layer_sections() {
    let config = tiny_config();
    let mut model = Qwen3NextForCausalLM::new(config).unwrap();
    let input_ids = Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);

    let (logits, profile) = model
        .forward_with_cache_profiled(&input_ids, None, None, None, "prefill")
        .unwrap();

    assert_eq!(logits.shape(), &[1, 4, 100]);
    assert_eq!(profile.phase, "prefill");
    assert_eq!(profile.layers.len(), 4);
    assert!(profile.embedding_us > 0);
    assert!(profile.final_norm_us > 0);
    assert!(profile.lm_head_us > 0);
    assert!(profile.total_us >= profile.embedding_us + profile.final_norm_us);

    let linear_layer = &profile.layers[0];
    assert_eq!(linear_layer.layer_kind, "linear_attention");
    assert!(
        linear_layer
            .sections
            .iter()
            .any(|section| section.name == "gdn_recurrence")
    );

    let attn_layer = &profile.layers[3];
    assert_eq!(attn_layer.layer_kind, "full_attention");
    assert!(
        attn_layer
            .sections
            .iter()
            .any(|section| section.name == "attn_sdpa")
    );
}

#[test]
#[serial]
fn test_decoder_layer_shapes() {
    let config = tiny_config();

    // Linear (GDN) layer
    let mut layer0 = Qwen3NextDecoderLayer::new(&config, 0).unwrap();
    assert!(layer0.is_linear);
    let x =
        pmetal_runtime::compat::random::normal(&[1, 4, 32], pmetal_runtime::compat::Dtype::Float32);
    let out0 = layer0.forward(&x, None, None, None, None).unwrap();
    assert_eq!(out0.shape(), &[1, 4, 32]);

    // Full attention layer
    let mut layer3 = Qwen3NextDecoderLayer::new(&config, 3).unwrap();
    assert!(!layer3.is_linear);
    let out3 = layer3.forward(&x, None, None, None, None).unwrap();
    assert_eq!(out3.shape(), &[1, 4, 32]);
}

#[test]
#[serial]
fn test_causal_lm_forward_shape() {
    let config = tiny_config();
    let vocab_size = config.vocab_size;
    let mut model = Qwen3NextForCausalLM::new(config).unwrap();

    let input_ids = Array::from_slice(&[1_i32, 2, 3, 4], &[1, 4]);
    let logits = model.forward(&input_ids, None).unwrap();
    assert_eq!(logits.shape(), &[1, 4, vocab_size]);
}

#[test]
#[serial]
fn test_tie_word_embeddings() {
    let mut config = tiny_config();
    config.tie_word_embeddings = true;
    let model = Qwen3NextForCausalLM::new(config).unwrap();
    assert!(model.lm_head.is_none());

    let mut config = tiny_config();
    config.tie_word_embeddings = false;
    let model = Qwen3NextForCausalLM::new(config).unwrap();
    assert!(model.lm_head.is_some());
}

#[test]
fn test_text_config_nesting_parse() {
    // Simulates the real Qwen 3.5 config.json from HuggingFace which wraps
    // model params inside `text_config` (VLM wrapper format).
    let nested_json = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_next",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_hidden_layers": 28,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "linear_num_value_heads": 8,
            "linear_num_key_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "partial_rotary_factor": 0.25,
            "attention_bias": false,
            "num_experts": 0,
            "num_experts_per_tok": 0,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 0,
            "shared_expert_intermediate_size": 0,
            "norm_topk_prob": false,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "rope_type": "default"
            },
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ]
        }
    }"#;

    let config = Qwen3NextConfig::from_config_json(nested_json).unwrap();

    assert_eq!(config.hidden_size, 1536);
    assert_eq!(config.num_hidden_layers, 28);
    assert_eq!(config.rope_theta, 10_000_000.0);
    assert_eq!(config.partial_rotary_factor, 0.25);
    assert_eq!(config.layer_types.as_ref().unwrap().len(), 28);

    // Verify layer type detection using the explicit array
    assert!(config.is_linear_layer(0));
    assert!(config.is_linear_layer(1));
    assert!(config.is_linear_layer(2));
    assert!(!config.is_linear_layer(3)); // full_attention
    assert!(config.is_linear_layer(4));
    assert!(!config.is_linear_layer(7)); // full_attention
}

#[test]
fn test_qwen35_moe_text_config_without_intermediate_size_parses() {
    let nested_json = r#"{
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 3072,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1024,
            "shared_expert_intermediate_size": 1024,
            "mlp_only_layers": []
        }
    }"#;

    let config = Qwen3NextConfig::from_config_json(nested_json).unwrap();

    assert_eq!(config.intermediate_size, 1024);
    assert!(config.use_moe_at(0));
    assert!(config.use_moe_at(1));
}

#[test]
fn test_sanitize_weights_stacks_fused_qwen35_moe_experts() {
    let mut config = tiny_config();
    config.num_hidden_layers = 1;
    config.num_experts = 2;
    config.num_experts_per_tok = 2;
    config.moe_intermediate_size = 4;
    config.hidden_size = 8;

    let gate_up_data: Vec<f32> = (0..(2 * 8 * 8)).map(|i| i as f32).collect();
    let down_data: Vec<f32> = (0..(2 * 8 * 4)).map(|i| 1000.0 + i as f32).collect();
    let mut weights = HashMap::from([
        (
            "model.language_model.layers.0.mlp.experts.gate_up_proj".to_string(),
            Array::from_slice(&gate_up_data, &[2, 8, 8]),
        ),
        (
            "model.language_model.layers.0.mlp.experts.down_proj".to_string(),
            Array::from_slice(&down_data, &[2, 8, 4]),
        ),
    ]);

    sanitize_weights(&mut weights, &config, Qwen3NextSanitizeOptions::default()).unwrap();

    let gate = weights
        .get("model.layers.0.mlp.switch_mlp.gate_proj.weight")
        .unwrap();
    let up = weights
        .get("model.layers.0.mlp.switch_mlp.up_proj.weight")
        .unwrap();
    let down = weights
        .get("model.layers.0.mlp.switch_mlp.down_proj.weight")
        .unwrap();
    assert_eq!(gate.shape(), &[2, 4, 8]);
    assert_eq!(up.shape(), &[2, 4, 8]);
    assert_eq!(down.shape(), &[2, 8, 4]);
    assert!(!weights.contains_key("model.language_model.layers.0.mlp.experts.gate_up_proj"));
}

#[test]
fn test_sanitize_weights_can_skip_fused_routed_experts() {
    let mut config = tiny_config();
    config.num_hidden_layers = 1;
    config.num_experts = 2;
    config.num_experts_per_tok = 2;
    config.moe_intermediate_size = 4;
    config.hidden_size = 8;

    let mut weights = HashMap::from([
        (
            "model.language_model.layers.0.mlp.experts.gate_up_proj".to_string(),
            Array::zeros_f32(&[2, 8, 8]),
        ),
        (
            "model.language_model.layers.0.mlp.experts.down_proj".to_string(),
            Array::zeros_f32(&[2, 8, 4]),
        ),
    ]);

    sanitize_weights(
        &mut weights,
        &config,
        Qwen3NextSanitizeOptions {
            skip_routed_experts: true,
        },
    )
    .unwrap();

    assert!(weights.is_empty());
}

#[test]
#[serial]
fn test_placeholder_sparse_moe_block_requires_offload_before_forward() {
    let mut config = tiny_config();
    config.num_experts = 2;
    config.num_experts_per_tok = 2;
    config.moe_intermediate_size = 8;
    config.shared_expert_intermediate_size = 16;

    let mut block = Qwen3NextSparseMoeBlock::new_with_routed_expert_mode(
        &config,
        Qwen3NextRoutedExpertMode::Placeholder,
    )
    .unwrap();
    let x = pmetal_runtime::compat::random::normal(
        &[1, 2, config.hidden_size],
        pmetal_runtime::compat::Dtype::Float32,
    );
    let err = block.forward(&x).unwrap_err().to_string();
    assert!(err.contains("enable expert offloading"));
}

#[test]
#[serial]
fn qwen3_next_moe_exposes_experts_for_lora_and_qat_gradients() {
    use pmetal_runtime::compat::{ModuleParametersExt, VisitLinears, builtin_quant_scheme};

    let config = Qwen3NextConfig {
        num_hidden_layers: 1,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 32,
        norm_topk_prob: true,
        ..tiny_config()
    };
    let mut model = Qwen3NextForCausalLM::new(config).unwrap();

    let mut expert_paths = Vec::new();
    let scheme = builtin_quant_scheme("mxfp4", 32).expect("mxfp4 scheme");
    model.visit_experts_mut("", 1, &mut |path, top_k, expert| {
        expert_paths.push((path.to_string(), top_k));
        expert
            .attach_lora(4, 8.0, false)
            .expect("attach expert lora");
        expert.attach_qat(scheme.clone(), true);
        let ad = expert.adapter.as_mut().unwrap();
        let b_shape = ad.b.shape().to_vec();
        ad.b = Array::ones_f32(&b_shape).multiply(&Array::from_f32(0.02));
    });

    assert_eq!(expert_paths.len(), 3);
    assert!(
        expert_paths
            .iter()
            .any(|(p, k)| p.ends_with(".switch_mlp.gate_proj") && *k == 2)
    );

    let trainable: Vec<(String, Array)> = model
        .flatten_trainable_params()
        .into_iter()
        .filter(|(k, _)| k.contains(".switch_mlp.") && k.contains(".lora_"))
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    assert_eq!(
        trainable.len(),
        6,
        "3 expert projections * (lora_a, lora_b)"
    );

    let input_ids = Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]);
    let names: Vec<String> = trainable.iter().map(|(k, _)| k.clone()).collect();
    let init_vals: Vec<Array> = trainable.iter().map(|(_, v)| v.clone()).collect();
    let (loss, grads) = pmetal_runtime::compat::nn::value_and_grad_explicit(
        |arrays: &[Array]| {
            let mut params = model.flatten_params_mut();
            for (name, arr) in names.iter().zip(arrays.iter()) {
                if let Some(slot) = params.get_mut(name.as_str()) {
                    **slot = arr.clone();
                }
            }
            drop(params);
            let logits = model.forward(&arrays[names.len()], None).unwrap();
            logits.square().mean(None)
        },
        &init_vals,
        &[input_ids],
    )
    .unwrap();
    loss.eval();
    assert!(loss.item::<f32>().is_finite());

    let any_nonzero = grads.iter().any(|g| {
        g.eval();
        g.abs().sum(None).item::<f32>() > 1e-6
    });
    assert!(
        any_nonzero,
        "expected non-zero QAT+LoRA gradients in Qwen3Next SwitchMlp"
    );
}
