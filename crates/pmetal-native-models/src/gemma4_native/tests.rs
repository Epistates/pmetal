use super::attention::*;
use super::config::*;
use super::forward::*;
use super::*;
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::native_weight::{EmbeddingWeight, LayerWeight};

/// Gemma 4's global layers rotate with transformers' proportional RoPE
/// (the shared fixture's `proportional` case: head 256, partial 0.25,
/// theta 1e6), its sliding layers with plain RoPE over the whole head;
/// any other rotation is refused by name rather than run as one of those.
#[test]
fn gemma4_layer_rope_is_proportional_or_refused() {
    let global = gemma4_layer_rope(256, Some("proportional"), 1e6, 0.25, None, true).unwrap();
    assert_eq!(global.rotated_dims, 64);
    let periods = global.periods.expect("a partial layer has a table");
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../pmetal-runtime/tests/fixtures/rope_scaling_reference.json"
    ))
    .unwrap();
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "proportional")
        .unwrap();
    for (p, w) in periods.iter().zip(case["inv_freq"].as_array().unwrap()) {
        let w = w.as_f64().unwrap();
        if w == 0.0 {
            assert!(p.is_infinite());
        } else {
            assert!(((1.0 / *p as f64) - w).abs() <= 2e-6 * w, "{p} vs 1/{w}");
        }
    }
    let sliding = gemma4_layer_rope(256, Some("default"), 1e4, 1.0, None, false).unwrap();
    assert_eq!((sliding.rotated_dims, sliding.periods), (256, None));

    for (rope_type, partial, factor, needle) in [
        (Some("yarn"), 1.0, None, "yarn"),
        (Some("default"), 0.25, None, "default"),
        (Some("proportional"), 0.25, Some(8.0), "proportional"),
    ] {
        let err = gemma4_layer_rope(256, rope_type, 1e6, partial, factor, true).unwrap_err();
        assert!(err.to_string().contains(needle), "{err}");
    }
}

/// Gate is the first half of `gate_up_proj`, checked where GELU is far
/// from linear so that swapping the halves changes the answer. The
/// synthetic oracle cannot see this: its weights keep GELU linear.
#[test]
fn fused_experts_split_gate_first() {
    let (experts, hidden, inter) = (2usize, 4usize, 3usize);
    let gate_up: Vec<f32> = (0..experts * 2 * inter * hidden)
        .map(|i| ((i * 7 % 11) as f32 - 5.0) / 2.5)
        .collect();
    let down: Vec<f32> = (0..experts * hidden * inter)
        .map(|i| ((i * 5 % 9) as f32 - 4.0) / 3.0)
        .collect();
    let x: Vec<f32> = vec![0.9, -1.3, 1.7, 0.4];

    let (gate, up, down_w) = experts_from_fused(
        &InlineArray::from_f32_slice(&gate_up, &[experts as i32, 2 * inter as i32, hidden as i32]),
        InlineArray::from_f32_slice(&down, &[experts as i32, hidden as i32, inter as i32]),
        inter as i32,
    );
    // Route the one token to expert 1 alone, at weight 1.
    let inds = InlineArray::from_u32_slice(&[1], &[1, 1]);
    let scores = InlineArray::from_f32_slice(&[1.0], &[1, 1]);
    let mut got = pmetal_runtime::native_moe::switch_glu(
        &InlineArray::from_f32_slice(&x, &[1, hidden as i32]),
        &gate,
        &up,
        &down_w,
        &inds,
        &scores,
        InlineArray::fused_geglu_tanh,
    );
    pmetal_runtime::check_unobserved_error().expect("switch_glu");
    let got = got.to_f32_vec(hidden).expect("read output");

    let gelu = |v: f64| {
        0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh())
    };
    let row = |m: &[f32], r: usize, cols: usize| -> Vec<f64> {
        m[r * cols..(r + 1) * cols]
            .iter()
            .map(|&v| f64::from(v))
            .collect()
    };
    let dot = |a: &[f64], b: &[f32]| a.iter().zip(b).map(|(p, &q)| p * f64::from(q)).sum::<f64>();
    let e = 1usize;
    let activated: Vec<f64> = (0..inter)
        .map(|j| {
            let g = dot(&row(&gate_up, e * 2 * inter + j, hidden), &x);
            let u = dot(&row(&gate_up, e * 2 * inter + inter + j, hidden), &x);
            gelu(g) * u
        })
        .collect();
    for (h, got) in got.iter().enumerate() {
        let want: f64 = row(&down, e * hidden + h, inter)
            .iter()
            .zip(&activated)
            .map(|(d, a)| d * a)
            .sum();
        assert!(
            (f64::from(*got) - want).abs() < 1e-3,
            "output {h}: {got} against {want}; gate and up split the wrong way?"
        );
    }
}

fn toy_config() -> Gemma4Config {
    Gemma4Config {
        vocab_size: 8,
        hidden_size: 4,
        num_hidden_layers: 2,
        intermediate_size: 8,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: 4,
        global_head_dim: None,
        num_global_key_value_heads: None,
        rms_norm_eps: 1e-6,
        attention_k_eq_v: false,
        tie_word_embeddings: true,
        sliding_window: 4,
        final_logit_softcapping: None,
        layer_types: vec![
            "sliding_attention".to_string(),
            "full_attention".to_string(),
        ],
        use_bidirectional_attention: None,
        attention_bias: false,
        rope_parameters: None,
        hidden_size_per_layer_input: Some(2),
        vocab_size_per_layer_input: Some(8),
        hidden_activation: Some("gelu_pytorch_tanh".to_string()),
        num_kv_shared_layers: Some(0),
        use_double_wide_mlp: Some(false),
        enable_moe_block: Some(false),
        num_experts: None,
        top_k_experts: None,
        moe_intermediate_size: None,
    }
}

#[test]
fn parse_config_text_accepts_e4b_like_small_model_fields() {
    let text = r#"{
        "text_config": {
            "vocab_size": 262144,
            "hidden_size": 2560,
            "num_hidden_layers": 42,
            "intermediate_size": 10240,
            "num_attention_heads": 10,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "rms_norm_eps": 1e-6,
            "sliding_window": 512,
            "layer_types": [
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention"
            ],
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "hidden_activation": "gelu_pytorch_tanh",
            "num_kv_shared_layers": 18,
            "use_double_wide_mlp": false,
            "enable_moe_block": false
        }
    }"#;
    let cfg = parse_config_text(text).expect("small-model config parses");
    assert!(cfg.uses_per_layer_inputs());
    assert_eq!(cfg.per_layer_input_dim(), 256);
    assert_eq!(cfg.per_layer_input_vocab_size(), 262144);
    assert_eq!(cfg.num_kv_shared_layers(), 18);
    assert_eq!(cfg.first_kv_shared_layer_idx(), 24);
}

fn minimal_config(extra: &str) -> String {
    format!(
        r#"{{"vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 12,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "hidden_size_per_layer_input": 0{extra}}}"#
    )
}

/// What `Gemma4TextConfig` does with keys a `config.json` leaves out: no
/// final softcap, a window of 512, and layers in its default 5:1 pattern.
#[test]
fn absent_keys_take_transformers_defaults() {
    let cfg = parse_config_text(&minimal_config("")).expect("parses");
    assert_eq!(cfg.final_logit_softcapping, None);
    assert_eq!(cfg.sliding_window, 512);
    assert_eq!(cfg.layer_types.len(), 12);
    let full: Vec<usize> = (0..12).filter(|&i| cfg.is_full_attention(i)).collect();
    assert_eq!(full, [5, 11]);

    let capped =
        parse_config_text(&minimal_config(r#", "final_logit_softcapping": 30.0"#)).expect("parses");
    assert_eq!(capped.final_logit_softcapping, Some(30.0));
}

/// `Gemma4TextConfig.__post_init__` forces the last layer to full
/// attention, whatever `layer_types` says.
#[test]
fn the_last_layer_is_full_attention() {
    let cfg = parse_config_text(
        r#"{"vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "hidden_size_per_layer_input": 0,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"]}"#,
    )
    .expect("parses");
    assert!(cfg.is_full_attention(1));
    assert!(cfg.is_full_attention(2), "the last layer is forced full");
}

/// A config asking for what the engine would silently drop is refused by
/// name rather than run as something else.
#[test]
fn features_the_engine_does_not_run_are_refused() {
    for (extra, needle) in [
        (r#", "use_bidirectional_attention": "all""#, "bidirectional"),
        (r#", "attention_bias": true"#, "attention_bias"),
        (r#", "hidden_activation": "silu""#, "hidden_activation"),
    ] {
        let err = parse_config_text(&minimal_config(extra)).expect_err(extra);
        assert!(err.to_string().contains(needle), "{extra}: {err}");
    }
    // Vision-only bidirectionality leaves a text prompt causal.
    parse_config_text(&minimal_config(
        r#", "use_bidirectional_attention": "vision""#,
    ))
    .expect("vision-only bidirectional attention is a text-causal model");
    parse_config_text(&minimal_config(r#", "attention_bias": false"#)).expect("parses");
}

#[test]
fn kv_shared_source_mapping_matches_upstream_rule() {
    let mut cfg = toy_config();
    cfg.num_hidden_layers = 6;
    cfg.layer_types = vec![
        "sliding_attention".to_string(),
        "full_attention".to_string(),
        "sliding_attention".to_string(),
        "full_attention".to_string(),
        "sliding_attention".to_string(),
        "full_attention".to_string(),
    ];
    cfg.num_kv_shared_layers = Some(2);
    assert_eq!(cfg.first_kv_shared_layer_idx(), 4);
    assert_eq!(cfg.kv_shared_source_layer(3), None);
    assert_eq!(cfg.kv_shared_source_layer(4), Some(2));
    assert_eq!(cfg.kv_shared_source_layer(5), Some(3));
}

/// `mlx-community/gemma-4-e4b-it-4bit`: 42 layers, the last 18 shared, so
/// every shared layer reads the last concrete layer of its own attention
/// type (22 sliding, 23 full). This is `layer_idx_to_cache_idx` in
/// the reference Gemma 3n model, which E4B inherits from.
///
/// ⚠️ Those 18 layers ship no `k_proj`, `v_proj` or `k_norm` at all, which
/// is why demanding them kept the whole E2B/E4B family from loading (#31).
#[test]
fn e4b_shared_layers_read_the_last_concrete_layer_of_their_type() {
    let mut cfg = toy_config();
    cfg.num_hidden_layers = 42;
    cfg.layer_types = (0..42)
        .map(|i| {
            if i % 2 == 0 {
                "sliding_attention".to_string()
            } else {
                "full_attention".to_string()
            }
        })
        .collect();
    cfg.num_kv_shared_layers = Some(18);

    assert_eq!(cfg.first_kv_shared_layer_idx(), 24);
    // The last concrete layer of each type, layers 0..24.
    assert_eq!(cfg.kv_shared_source_layer(24), Some(22), "sliding");
    assert_eq!(cfg.kv_shared_source_layer(25), Some(23), "full");
    assert_eq!(cfg.kv_shared_source_layer(41), Some(23), "last layer, full");
    // Everything below the boundary fills its own cache.
    assert_eq!(cfg.kv_shared_source_layer(23), None);
}

/// A layer either projects its own K/V or reuses a cache, and the type
/// keeps the third combination from existing.
#[test]
fn attention_kv_reports_its_source_layer_only_when_shared() {
    assert_eq!(
        AttentionKv::Shared { source_layer: 22 }.source_layer(),
        Some(22)
    );
    assert_eq!(
        AttentionKv::Projected {
            k_w: LayerWeight::Dense(InlineArray::zeros(&[2, 2], Dtype::Float32.as_i32())),
            k_norm_w: InlineArray::ones(&[2], Dtype::Float32.as_i32()),
            v_w: None,
        }
        .source_layer(),
        None
    );
}

#[test]
fn compute_per_layer_inputs_matches_scaled_embedding_path() {
    let config = toy_config();
    let weights = NativeWeights {
        embed_w: EmbeddingWeight::Dense(InlineArray::zeros(&[8, 4], Dtype::Float32.as_i32())),
        per_layer_inputs: Some(PerLayerInputWeights {
            embed_w: EmbeddingWeight::Dense(InlineArray::from_f32_slice(
                &[
                    0.0, 0.0, 0.0, 0.0, //
                    1.0, 2.0, 3.0, 4.0, //
                    5.0, 6.0, 7.0, 8.0, //
                    0.0, 0.0, 0.0, 0.0, //
                    0.0, 0.0, 0.0, 0.0, //
                    0.0, 0.0, 0.0, 0.0, //
                    0.0, 0.0, 0.0, 0.0, //
                    0.0, 0.0, 0.0, 0.0,
                ],
                &[8, 4],
            )),
            projection_w: LayerWeight::Dense(InlineArray::zeros(&[4, 4], Dtype::Float32.as_i32())),
            projection_norm_w: InlineArray::ones(&[2], Dtype::Float32.as_i32()),
            embed_scale_scalar: InlineArray::scalar_with_dtype(
                2.0f32.sqrt(),
                Dtype::Float32.as_i32(),
            ),
            projection_scale_scalar: InlineArray::scalar_with_dtype(0.5, Dtype::Float32.as_i32()),
            input_scale_scalar: InlineArray::scalar_with_dtype(
                2.0f32.powf(-0.5),
                Dtype::Float32.as_i32(),
            ),
            vocab_size: 8,
            hidden_size: 4,
        }),
        final_norm_w: InlineArray::ones(&[4], Dtype::Float32.as_i32()),
        lm_head_w: None,
        layers: vec![],
        model_dtype: Dtype::Float32.as_i32(),
        config,
        embed_scale_scalar: InlineArray::scalar_with_dtype(2.0, Dtype::Float32.as_i32()),
    };
    let input_ids = InlineArray::from_i32_slice_shaped(&[1, 2], &[1, 2]);
    let inputs_embeds = InlineArray::zeros(&[1, 2, 4], Dtype::Float32.as_i32());
    let mut ple = compute_per_layer_inputs(&weights, &input_ids, &inputs_embeds)
        .expect("per-layer inputs computed");
    let got = ple.to_f32_vec(8).expect("to_f32_vec");
    let want = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    for (actual, expected) in got.iter().zip(want.iter()) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "PLE value mismatch: got {actual} expected {expected}"
        );
    }
}

fn mask_rows(mask: InlineArray, n: usize) -> Vec<f32> {
    let mut mask = mask.as_dtype(Dtype::Float32.as_i32()).reshape(&[-1]);
    mask.to_f32_vec(n).expect("to_f32_vec")
}

/// Queries at 4, 5 and 6 against keys 0 to 6 with a window of 3: each sees
/// itself and the two before it.
#[test]
fn sliding_attention_mask_respects_offset_window() {
    let got = mask_rows(sliding_window_mask(4, 3, 0, 7, 3), 21);
    assert_eq!(
        got,
        vec![
            0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
        ]
    );
    // The same queries against the keys from 2 on: the first two columns
    // gone, the rest unchanged.
    let from_two = mask_rows(sliding_window_mask(4, 3, 2, 5, 3), 15);
    assert_eq!(
        from_two,
        vec![
            1.0, 1.0, 1.0, 0.0, 0.0, //
            0.0, 1.0, 1.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, 1.0, 1.0,
        ]
    );
}

#[test]
fn sliding_prefill_reuses_one_mask_per_pass() {
    let pass = PrefillAttention::new(4);
    let first = pass.sliding_mask(3, 3);
    assert!(std::ptr::eq(first, pass.sliding_mask(3, 3)));
    assert_eq!(first.shape(), &[1, 1, 3, 5]);
    assert_eq!(
        mask_rows(first.clone(), 15),
        mask_rows(sliding_window_mask(4, 3, 2, 5, 3), 15)
    );
}

/// Attention over a pass of `s` tokens after `prev` cached ones, against
/// softmax over the allowed keys worked out on the host: for a full layer,
/// for a sliding layer whose window does and does not reach back to the
/// start of the cache, and with a window longer than the whole sequence.
#[test]
fn prefill_attention_matches_a_host_softmax() {
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 4usize);
    let fill = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + salt * 13) % 31) as f32 - 15.0) / 9.0)
            .collect()
    };
    // (tokens before the pass, tokens in it, window, the position of the
    // first key handed over: a sliding layer's cache starts where its
    // window did)
    for (prev, s, window, key_start) in [
        (0usize, 6usize, None, 0usize),
        (7, 5, None, 0),
        (7, 5, Some(4usize), 0),
        (20, 3, Some(6), 0),
        (2, 4, Some(5), 0),
        (9, 1, Some(4), 0),
        (3, 4, Some(100), 0),
        (20, 3, Some(6), 14),
        (40, 5, Some(8), 33),
        (9, 1, Some(4), 6),
    ] {
        let next = prev + s;
        let (q, k, v) = (
            fill(heads * s * head_dim, 1),
            fill(kv_heads * next * head_dim, 2),
            fill(kv_heads * next * head_dim, 3),
        );
        // The keys from `key_start` on, per kv head.
        let from = |all: &[f32]| -> Vec<f32> {
            (0..kv_heads)
                .flat_map(|kv| {
                    all[(kv * next + key_start) * head_dim..(kv + 1) * next * head_dim]
                        .iter()
                        .copied()
                })
                .collect()
        };
        let len = (next - key_start) as i32;
        let got = prefill_attention(
            &InlineArray::from_f32_slice(&q, &[1, heads as i32, s as i32, head_dim as i32]),
            &InlineArray::from_f32_slice(&from(&k), &[1, kv_heads as i32, len, head_dim as i32]),
            &InlineArray::from_f32_slice(&from(&v), &[1, kv_heads as i32, len, head_dim as i32]),
            &PrefillAttention::new(prev as i32),
            key_start as i32,
            window.map(|w| w as i32),
        );
        pmetal_runtime::check_unobserved_error().expect("prefill attention");
        let mut got = got.reshape(&[-1]);
        let got = got.to_f32_vec(heads * s * head_dim).expect("read back");

        let mut want = vec![0f32; heads * s * head_dim];
        for h in 0..heads {
            let kv = h / (heads / kv_heads);
            for r in 0..s {
                let pos = prev + r;
                let allowed: Vec<usize> = (0..next)
                    .filter(|&j| j <= pos && window.is_none_or(|w| j + w > pos))
                    .collect();
                let scores: Vec<f64> = allowed
                    .iter()
                    .map(|&j| {
                        (0..head_dim)
                            .map(|d| {
                                f64::from(q[(h * s + r) * head_dim + d])
                                    * f64::from(k[(kv * next + j) * head_dim + d])
                            })
                            .sum()
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|x| (x - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..head_dim {
                    want[(h * s + r) * head_dim + d] = allowed
                        .iter()
                        .zip(&weights)
                        .map(|(&j, w)| w / total * f64::from(v[(kv * next + j) * head_dim + d]))
                        .sum::<f64>() as f32;
                }
            }
        }
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-4,
            "prev {prev}, {s} tokens, window {window:?}: off by {worst}"
        );
    }
}

/// `mlx-community/gemma-4-12B-it-bf16` and `-31b-it-bf16` publish the text
/// tower under `language_model.model.*`, which the loader used to leave
/// untouched and then reject with `missing weight model.embed_tokens.weight`
/// (issue #26).
#[test]
fn unified_layout_normalises_onto_the_text_tower() {
    assert_eq!(
        normalize_checkpoint_key("language_model.model.embed_tokens.weight").as_deref(),
        Some("model.embed_tokens.weight")
    );
    assert_eq!(
        normalize_checkpoint_key("language_model.model.layers.7.self_attn.q_proj.weight")
            .as_deref(),
        Some("model.layers.7.self_attn.q_proj.weight")
    );
    assert_eq!(
        normalize_checkpoint_key("language_model.lm_head.weight").as_deref(),
        Some("lm_head.weight")
    );
}

#[test]
fn transformers_and_text_only_layouts_normalise_onto_the_text_tower() {
    assert_eq!(
        normalize_checkpoint_key("model.language_model.embed_tokens.weight").as_deref(),
        Some("model.embed_tokens.weight")
    );
    assert_eq!(
        normalize_checkpoint_key("model.layers.0.layer_scalar").as_deref(),
        Some("model.layers.0.layer_scalar")
    );
    assert_eq!(
        normalize_checkpoint_key("lm_head.weight").as_deref(),
        Some("lm_head.weight")
    );
}

/// The unified export parks its towers *beside* the text backbone rather
/// than under a shared `model.` root, so the skip list has to name those
/// spellings too.
#[test]
fn tower_weights_are_skipped_in_every_layout() {
    for key in [
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
        "model.embed_vision.embedding_projection.weight",
        "vision_embedder.patch_dense.weight",
        "embed_vision.embedding_projection.weight",
        "embed_audio.embedding_projection.weight",
        "language_model.model.audio_tower.something.weight",
        "multi_modal_projector.weight",
    ] {
        assert_eq!(normalize_checkpoint_key(key), None, "should skip {key}");
    }
}

/// The compiled attention block is traced per cache capacity, and a server
/// sees a new capacity per request. Past the number of traces a call site
/// keeps, the oldest is dropped and made again on its next use, which has
/// to give the answer it gave the first time.
#[test]
fn compiled_attention_block_is_unchanged_by_trace_eviction() {
    use pmetal_runtime::compat::random;
    let bf16 = Dtype::Bfloat16.as_i32();
    let (hidden_size, n_heads, n_kv, head_dim) = (64, 2, 1, 32);
    let rand = |shape: &[i32]| random::normal(shape, Dtype::Float32).as_dtype(bf16);
    let dense = |shape: &[i32]| LayerWeight::Dense(rand(shape));
    let (q_w, k_w, v_w) = (
        dense(&[hidden_size, n_heads * head_dim]),
        dense(&[hidden_size, n_kv * head_dim]),
        dense(&[hidden_size, n_kv * head_dim]),
    );
    let o_w = dense(&[n_heads * head_dim, hidden_size]);
    let ones = |n: i32| InlineArray::ones(&[n], bf16);
    let (in_norm, q_norm, k_norm, post_norm) = (
        ones(hidden_size),
        ones(head_dim),
        ones(head_dim),
        ones(hidden_size),
    );
    let x = rand(&[1, 1, hidden_size]);
    let run = |capacity: i32| -> Vec<f32> {
        let keys = rand(&[1, n_kv, capacity, head_dim]);
        let values = rand(&[1, n_kv, capacity, head_dim]);
        let (out, _, _) = InlineArray::compiled_gemma4_attn_block(
            &x,
            &in_norm,
            &q_w,
            &k_w,
            Some(&v_w),
            &o_w,
            &q_norm,
            &k_norm,
            &post_norm,
            None,
            &keys,
            &values,
            capacity / 2,
            0,
            n_heads,
            n_kv,
            head_dim,
            1e-6,
            1e-6,
            1e-6,
            0,
            10000.0,
            head_dim,
        );
        out.as_dtype(Dtype::Float32.as_i32())
            .to_f32_vec(hidden_size as usize)
            .unwrap()
    };
    // The same cache contents on every call at one capacity.
    random::seed(7);
    let first = run(16);
    for capacity in 17..17 + 2 * 64 {
        run(capacity);
    }
    random::seed(7);
    let again = run(16);
    pmetal_runtime::check_unobserved_error().expect("a runtime op threw");
    assert!(first.iter().all(|v| v.is_finite()));
    assert_eq!(first, again, "a re-traced block changed its answer");
}

#[test]
fn ple_offload_and_donor_override_match_bf16_reference() {
    use super::cache::build_cache;
    use super::forward::forward_step;
    use super::load::{Gemma4NativeLoadOptions, load_model_with_options};
    use pmetal_runtime::disk_embedding::PleOffloadMode;

    let dir = tempfile::tempdir().unwrap();
    let bf16_dir = dir.path().join("gemma4_bf16");
    let quant_dir = dir.path().join("gemma4_q4");
    std::fs::create_dir_all(&bf16_dir).unwrap();
    std::fs::create_dir_all(&quant_dir).unwrap();

    let cfg_json = serde_json::json!({
        "model_type": "gemma4_text",
        "vocab_size": 16,
        "vocab_size_per_layer_input": 16,
        "hidden_size": 64,
        "hidden_size_per_layer_input": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "sliding_window": 4,
        "layer_types": ["sliding_attention", "full_attention"]
    });
    std::fs::write(bf16_dir.join("config.json"), cfg_json.to_string()).unwrap();

    let make = |rows: i32, cols: i32, seed: usize| -> InlineArray {
        let vals: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (((i * 31 + seed * 17) % 103) as f32 - 51.0) / 128.0)
            .collect();
        InlineArray::from_f32_slice(&vals, &[rows, cols]).as_dtype(Dtype::Bfloat16.as_i32())
    };
    let ones = |n: i32| InlineArray::ones(&[n], Dtype::Bfloat16.as_i32());

    let mut raw: Vec<(String, InlineArray)> = vec![
        ("model.embed_tokens.weight".into(), make(16, 64, 1)),
        (
            "model.embed_tokens_per_layer.weight".into(),
            make(16, 64, 2),
        ),
        (
            "model.per_layer_model_projection.weight".into(),
            make(64, 64, 3),
        ),
        ("model.per_layer_projection_norm.weight".into(), ones(32)),
        ("model.norm.weight".into(), ones(64)),
    ];
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        let s = l * 10 + 10;
        raw.extend([
            (format!("{p}.input_layernorm.weight"), ones(64)),
            (format!("{p}.post_attention_layernorm.weight"), ones(64)),
            (format!("{p}.pre_feedforward_layernorm.weight"), ones(64)),
            (format!("{p}.post_feedforward_layernorm.weight"), ones(64)),
            (format!("{p}.self_attn.q_norm.weight"), ones(32)),
            (format!("{p}.self_attn.k_norm.weight"), ones(32)),
            (format!("{p}.self_attn.q_proj.weight"), make(64, 64, s + 1)),
            (format!("{p}.self_attn.k_proj.weight"), make(32, 64, s + 2)),
            (format!("{p}.self_attn.v_proj.weight"), make(32, 64, s + 3)),
            (format!("{p}.self_attn.o_proj.weight"), make(64, 64, s + 4)),
            (format!("{p}.mlp.gate_proj.weight"), make(128, 64, s + 5)),
            (format!("{p}.mlp.up_proj.weight"), make(128, 64, s + 6)),
            (format!("{p}.mlp.down_proj.weight"), make(64, 128, s + 7)),
            (
                format!("{p}.per_layer_input_gate.weight"),
                make(32, 64, s + 8),
            ),
            (
                format!("{p}.per_layer_projection.weight"),
                make(64, 32, s + 9),
            ),
            (format!("{p}.post_per_layer_input_norm.weight"), ones(64)),
        ]);
    }
    let refs: Vec<(&str, &InlineArray)> = raw.iter().map(|(k, v)| (k.as_str(), v)).collect();
    InlineArray::save_safetensors(bf16_dir.join("model.safetensors").to_str().unwrap(), &refs)
        .unwrap();

    // Build a second checkpoint whose PLE table is corrupted to zeros + quantized 4-bit
    let mut corrupt = Vec::new();
    for (k, v) in &raw {
        if k == "model.embed_tokens_per_layer.weight" {
            let zeros = InlineArray::zeros(&[16, 64], Dtype::Bfloat16.as_i32());
            let (w, s, b) = zeros.quantize_weights(64, 4);
            corrupt.push((k.clone(), w));
            corrupt.push(("model.embed_tokens_per_layer.scales".into(), s));
            corrupt.push(("model.embed_tokens_per_layer.biases".into(), b));
        } else if k == "model.per_layer_model_projection.weight" {
            corrupt.push((
                k.clone(),
                InlineArray::zeros(&[64, 64], Dtype::Bfloat16.as_i32()),
            ));
        } else {
            corrupt.push((k.clone(), v.clone()));
        }
    }
    let q_refs: Vec<(&str, &InlineArray)> = corrupt.iter().map(|(k, v)| (k.as_str(), v)).collect();
    InlineArray::save_safetensors(
        quant_dir.join("model.safetensors").to_str().unwrap(),
        &q_refs,
    )
    .unwrap();
    let mut q_cfg_json = cfg_json.clone();
    q_cfg_json["quantization"] = serde_json::json!({ "group_size": 64, "bits": 4 });
    std::fs::write(quant_dir.join("config.json"), q_cfg_json.to_string()).unwrap();

    let cfg = super::config::load_config(&bf16_dir).unwrap();
    let res_w = load_model_with_options(
        &bf16_dir,
        &cfg,
        &Gemma4NativeLoadOptions::new().with_ple_offload(PleOffloadMode::Off),
    )
    .unwrap();
    let disk_w = load_model_with_options(
        &bf16_dir,
        &cfg,
        &Gemma4NativeLoadOptions::new().with_ple_offload(PleOffloadMode::On),
    )
    .unwrap();
    assert!(matches!(
        disk_w.per_layer_inputs.as_ref().unwrap().embed_w,
        EmbeddingWeight::Disk(_)
    ));

    let donor_disk_w = load_model_with_options(
        &quant_dir,
        &cfg,
        &Gemma4NativeLoadOptions::new()
            .with_ple_model_dir(&bf16_dir)
            .with_ple_offload(PleOffloadMode::On),
    )
    .unwrap();

    let prompt = InlineArray::from_i32_slice_shaped(&[1, 3, 5, 7], &[1, 4]);
    let run_logits = |w: &NativeWeights| -> Vec<f32> {
        let mut cache = build_cache(w, &cfg);
        let logits = forward_step(w, &prompt, &mut cache);
        let f32_l = logits.as_dtype(Dtype::Float32.as_i32());
        f32_l.eval();
        f32_l.as_slice::<f32>().to_vec()
    };

    let want = run_logits(&res_w);
    let got_disk = run_logits(&disk_w);
    let got_donor = run_logits(&donor_disk_w);
    for ((w, d), r) in want.iter().zip(&got_disk).zip(&got_donor) {
        assert!((w - d).abs() < 1e-4, "disk PLE drift: {w} vs {d}");
        assert!((w - r).abs() < 1e-4, "donor PLE drift: {w} vs {r}");
    }
}
