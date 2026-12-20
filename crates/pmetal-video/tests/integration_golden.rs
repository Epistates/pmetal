//! Golden deterministic unit & integration tests for `pmetal-video`.
//!
//! Covers config parsing/validation, variant detection, precision labels,
//! LTX-Video bundle detection & config math, and flow-matching UniPC/Euler
//! scheduler mathematics with small synthetic tensors (no weight downloads).

use pmetal_image::QuantizationMode;
use pmetal_runtime::compat::Array;
use pmetal_video::{
    LtxTransformerConfig, LtxVaeConfig, UniPCMultistepConfig, UniPCMultistepScheduler,
    WanModelIndex, WanPipelineConfig, WanPrecision, WanRequest, WanScheduler, WanSchedulerKind,
    WanTransformerConfig, WanVaeConfig, WanVariant, detect_wan_variant, is_ltx_video_dir,
};

fn default_vae() -> WanVaeConfig {
    serde_json::from_str("{}").expect("default WanVaeConfig")
}

fn default_dit() -> WanTransformerConfig {
    serde_json::from_str("{}").expect("default WanTransformerConfig")
}

// --- WanVaeConfig ---

#[test]
fn vae_config_defaults_match_wan21_16ch() {
    let cfg = default_vae();
    assert_eq!(cfg.z_dim, 16);
    assert_eq!(cfg.latent_spatial_stride(), 8);
    assert_eq!(cfg.latent_temporal_stride(), 4);
    assert!(cfg.validate().is_ok());
}

#[test]
fn vae_config_effective_decoder_base_dim_fallback_and_override() {
    let mut cfg = default_vae();
    cfg.decoder_base_dim = None;
    assert_eq!(cfg.effective_decoder_base_dim(), cfg.base_dim);
    cfg.decoder_base_dim = Some(256);
    assert_eq!(cfg.effective_decoder_base_dim(), 256);
}

#[test]
fn vae_config_stride_clamps_zero_to_one() {
    let mut cfg = default_vae();
    cfg.scale_factor_spatial = 0;
    cfg.scale_factor_temporal = 0;
    assert_eq!(cfg.latent_spatial_stride(), 1);
    assert_eq!(cfg.latent_temporal_stride(), 1);
}

#[test]
fn vae_config_rejects_empty_dim_mult() {
    let mut cfg = default_vae();
    cfg.dim_mult.clear();
    assert!(cfg.validate().is_err());
}

#[test]
fn vae_config_rejects_mismatched_latents_mean_length() {
    let mut cfg = default_vae();
    cfg.z_dim = 16;
    cfg.latents_mean = vec![0.0; 15];
    assert!(cfg.validate().is_err());
}

#[test]
fn vae_config_rejects_mismatched_latents_std_length() {
    let mut cfg = default_vae();
    cfg.z_dim = 16;
    cfg.latents_std = vec![1.0; 17];
    assert!(cfg.validate().is_err());
}

#[test]
fn vae_config_accepts_matching_latents_stats() {
    let mut cfg = default_vae();
    cfg.z_dim = 16;
    cfg.latents_mean = vec![0.1; 16];
    cfg.latents_std = vec![0.9; 16];
    assert!(cfg.validate().is_ok());
}

// --- WanTransformerConfig ---

#[test]
fn transformer_config_defaults_and_inner_dim() {
    let cfg = default_dit();
    assert_eq!(cfg.num_attention_heads, 24);
    assert_eq!(cfg.attention_head_dim, 128);
    assert_eq!(cfg.effective_head_dim(), 128);
    assert_eq!(cfg.inner_dim(), 3072);
    assert_eq!(cfg.patch_size, [1, 2, 2]);
}

#[test]
fn transformer_config_raw_dim_override_computes_head_dim() {
    let cfg: WanTransformerConfig =
        serde_json::from_str(r#"{"num_heads": 40, "dim": 5120, "in_dim": 36, "out_dim": 16}"#)
            .expect("raw Wan config");
    assert_eq!(cfg.num_attention_heads, 40);
    assert_eq!(cfg.inner_dim(), 5120);
    assert_eq!(cfg.effective_head_dim(), 128);
    assert_eq!(cfg.in_channels, 36);
    assert_eq!(cfg.out_channels, 16);
}

#[test]
fn transformer_config_zero_heads_with_raw_dim_avoids_div_zero() {
    let mut cfg = default_dit();
    cfg.num_attention_heads = 0;
    cfg.dim = Some(1024);
    assert_eq!(cfg.effective_head_dim(), cfg.attention_head_dim);
    assert_eq!(cfg.inner_dim(), 1024);
}

#[test]
fn transformer_config_serde_round_trip() {
    let cfg = default_dit();
    let json = serde_json::to_string(&cfg).expect("serialize");
    let decoded: WanTransformerConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded.inner_dim(), cfg.inner_dim());
    assert_eq!(decoded.num_layers, cfg.num_layers);
    assert_eq!(decoded.ffn_dim, cfg.ffn_dim);
}

// --- WanModelIndex & detect_wan_variant ---

#[test]
fn model_index_has_second_expert_handles_null_and_present() {
    let empty = WanModelIndex::default();
    assert!(!empty.has_second_expert());

    let nulls: WanModelIndex =
        serde_json::from_str(r#"{"transformer_2": [null, null]}"#).expect("null transformer_2");
    assert!(!nulls.has_second_expert());

    let present: WanModelIndex =
        serde_json::from_str(r#"{"transformer_2": ["diffusers", "WanTransformer3DModel"]}"#)
            .expect("present transformer_2");
    assert!(present.has_second_expert());
}

#[test]
fn detect_wan_variant_ti2v_5b_via_expand_timesteps() {
    let idx = WanModelIndex {
        expand_timesteps: true,
        ..Default::default()
    };
    let mut vae = default_vae();
    vae.z_dim = 16;
    assert_eq!(
        detect_wan_variant(&idx, &default_dit(), &vae),
        WanVariant::Ti2v5b
    );
}

#[test]
fn detect_wan_variant_ti2v_5b_via_residual_48ch_vae() {
    let idx = WanModelIndex::default();
    let mut vae = default_vae();
    vae.is_residual = true;
    vae.z_dim = 48;
    assert_eq!(
        detect_wan_variant(&idx, &default_dit(), &vae),
        WanVariant::Ti2v5b
    );
}

#[test]
fn detect_wan_variant_dual_expert_t2v_a14b() {
    let idx = WanModelIndex {
        transformer_2: Some(vec![Some("diffusers".into()), Some("Wan".into())]),
        ..Default::default()
    };
    let mut dit = default_dit();
    dit.in_channels = 16;
    let mut vae = default_vae();
    vae.z_dim = 16;
    assert_eq!(detect_wan_variant(&idx, &dit, &vae), WanVariant::T2vA14b);
}

#[test]
fn detect_wan_variant_dual_expert_i2v_a14b() {
    let idx = WanModelIndex {
        transformer_2: Some(vec![Some("diffusers".into()), Some("Wan".into())]),
        ..Default::default()
    };
    let mut dit = default_dit();
    dit.in_channels = 36;
    let mut vae = default_vae();
    vae.z_dim = 16;
    assert_eq!(detect_wan_variant(&idx, &dit, &vae), WanVariant::I2vA14b);
}

#[test]
fn detect_wan_variant_wan21_t2v_and_i2v() {
    let idx = WanModelIndex::default();
    let mut vae = default_vae();
    vae.z_dim = 16;
    vae.is_residual = false;

    let mut dit = default_dit();
    dit.in_channels = 16;
    assert_eq!(detect_wan_variant(&idx, &dit, &vae), WanVariant::Wan21T2v);

    dit.in_channels = 36;
    assert_eq!(detect_wan_variant(&idx, &dit, &vae), WanVariant::Wan21I2v);
}

#[test]
fn wan_variant_canonical_strings_are_unique() {
    let all = [
        WanVariant::Ti2v5b,
        WanVariant::T2vA14b,
        WanVariant::I2vA14b,
        WanVariant::Wan21T2v,
        WanVariant::Wan21I2v,
        WanVariant::LtxVideo,
    ];
    let names: std::collections::HashSet<&str> = all.iter().map(|v| v.as_str()).collect();
    assert_eq!(names.len(), all.len());
}

// --- WanPrecision ---

#[test]
fn wan_precision_from_label_accepts_all_aliases() {
    for label in ["bf16", "BF16", "bfloat16", "none", "fp16", "f16"] {
        assert_eq!(
            WanPrecision::from_label(label).expect(label),
            WanPrecision::Bf16
        );
    }
    for label in ["q8", "8bit", "int8", " Q8 "] {
        assert_eq!(
            WanPrecision::from_label(label).expect(label),
            WanPrecision::Q8
        );
    }
    for label in ["q4", "4bit", "int4"] {
        assert_eq!(
            WanPrecision::from_label(label).expect(label),
            WanPrecision::Q4
        );
    }
    assert_eq!(
        WanPrecision::from_label("mxfp4").expect("mxfp4"),
        WanPrecision::Mxfp4
    );
    assert_eq!(
        WanPrecision::from_label("nvfp4").expect("nvfp4"),
        WanPrecision::Nvfp4
    );
}

#[test]
fn wan_precision_from_label_rejects_unknown() {
    assert!(WanPrecision::from_label("fp3").is_err());
    assert!(WanPrecision::from_label("").is_err());
}

#[test]
fn wan_precision_maps_to_expected_quant_modes() {
    assert_eq!(WanPrecision::Bf16.to_quant_mode(), QuantizationMode::None);
    assert_eq!(WanPrecision::Q8.to_quant_mode(), QuantizationMode::Q8);
    assert_eq!(WanPrecision::Q4.to_quant_mode(), QuantizationMode::Q4);
    assert_eq!(WanPrecision::Mxfp4.to_quant_mode(), QuantizationMode::Mxfp4);
    assert_eq!(WanPrecision::Nvfp4.to_quant_mode(), QuantizationMode::Nvfp4);
}

// --- WanPipelineConfig & WanRequest ---

#[test]
fn wan_pipeline_config_default_is_staged_q4_auto() {
    let cfg = WanPipelineConfig::default();
    assert_eq!(cfg.precision, WanPrecision::Q4);
    assert!(cfg.staged);
    assert_eq!(cfg.scheduler, WanSchedulerKind::Auto);
    assert!(cfg.flow_shift.is_none());
    assert!(!cfg.vae_tiling);
}

#[test]
fn wan_request_default_has_valid_dimensions_and_4k_plus_1_frames() {
    let req = WanRequest::new("a red fox running through snow");
    assert_eq!(req.prompt, "a red fox running through snow");
    assert_eq!(req.width % 16, 0);
    assert_eq!(req.height % 16, 0);
    assert_eq!((req.num_frames - 1) % 4, 0);
    assert!(req.fps > 0.0);
    assert!(req.num_inference_steps > 0);
}

// --- LTX-Video config & detection ---

#[test]
fn ltx_transformer_config_defaults_and_inner_dim() {
    let cfg: LtxTransformerConfig = serde_json::from_str("{}").expect("default LTX config");
    assert_eq!(cfg.in_channels, 128);
    assert_eq!(cfg.out_channels, 128);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.attention_head_dim, 64);
    assert_eq!(cfg.inner_dim(), 2048);
    assert_eq!(cfg.num_layers, 28);
}

#[test]
fn ltx_vae_config_defaults_match_diffusers() {
    let cfg = LtxVaeConfig::default();
    assert_eq!(cfg.in_channels, 3);
    assert_eq!(cfg.out_channels, 3);
    assert_eq!(cfg.latent_channels, 128);
    assert_eq!(cfg.block_out_channels, vec![128, 256, 512, 512]);
    assert_eq!(cfg.patch_size, 4);
    assert_eq!(cfg.spatio_temporal_scaling, vec![true, true, true, false]);
}

#[test]
fn is_ltx_video_dir_detects_model_index_and_transformer_config() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(!is_ltx_video_dir(dir.path()));

    // Non-LTX model_index.json returns false.
    std::fs::write(
        dir.path().join("model_index.json"),
        r#"{"_class_name": "WanPipeline"}"#,
    )
    .expect("write wan index");
    assert!(!is_ltx_video_dir(dir.path()));

    // LTX model_index.json returns true.
    std::fs::write(
        dir.path().join("model_index.json"),
        r#"{"_class_name": "LTXImageToVideoPipeline"}"#,
    )
    .expect("write ltx index");
    assert!(is_ltx_video_dir(dir.path()));

    // Transformer config fallback when model_index.json is absent.
    let dir2 = tempfile::tempdir().expect("tempdir2");
    std::fs::create_dir_all(dir2.path().join("transformer")).expect("mkdir");
    std::fs::write(
        dir2.path().join("transformer").join("config.json"),
        r#"{"_class_name": "LTXVideoTransformer3DModel"}"#,
    )
    .expect("write tx config");
    assert!(is_ltx_video_dir(dir2.path()));
}

// --- UniPCMultistepScheduler & WanScheduler ---

#[test]
fn unipc_set_timesteps_produces_monotone_decreasing_sigmas_ending_at_zero() {
    let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig::default());
    sched.set_timesteps(10).expect("set_timesteps");
    assert_eq!(sched.timesteps().len(), 10);
    assert_eq!(sched.sigmas().len(), 11);
    for w in sched.sigmas().windows(2) {
        assert!(w[0] > w[1], "sigmas must strictly decrease: {w:?}");
    }
    assert_eq!(*sched.sigmas().last().expect("last sigma"), 0.0);
    let first = *sched.sigmas().first().expect("first sigma");
    assert!((first - 1.0).abs() < 1e-4, "first sigma={first}");
}

#[test]
fn unipc_higher_flow_shift_biases_sigmas_higher() {
    let mut low = UniPCMultistepScheduler::new(UniPCMultistepConfig {
        flow_shift: 1.0,
        ..Default::default()
    });
    let mut high = UniPCMultistepScheduler::new(UniPCMultistepConfig {
        flow_shift: 5.0,
        ..Default::default()
    });
    low.set_timesteps(8).expect("low");
    high.set_timesteps(8).expect("high");
    assert!(high.sigmas()[4] > low.sigmas()[4]);
}

#[test]
fn unipc_rejects_zero_steps() {
    let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig::default());
    assert!(sched.set_timesteps(0).is_err());
}

#[test]
fn unipc_step_with_zero_velocity_leaves_sample_unchanged() {
    let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
        flow_shift: 3.0,
        solver_order: 2,
        ..Default::default()
    });
    sched.set_timesteps(4).expect("set_timesteps");
    let mut sample = Array::from_f32_slice(&[1.0, -2.0, 0.5, 3.0], &[1, 4]);
    let zero_v = Array::from_f32_slice(&[0.0; 4], &[1, 4]);
    for _ in 0..4 {
        sample = sched.step(&zero_v, &sample).expect("unipc step");
    }
    let out = sample.to_f32_vec(4).expect("eval");
    for (&got, &want) in out.iter().zip(&[1.0f32, -2.0, 0.5, 3.0]) {
        assert!((got - want).abs() < 1e-4, "got={got} want={want}");
    }
}

#[test]
fn unipc_step_is_finite_across_bh1_and_bh2_solvers() {
    for solver_type in ["bh1", "bh2"] {
        let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            flow_shift: 3.0,
            solver_type: solver_type.to_string(),
            solver_order: 2,
            ..Default::default()
        });
        sched.set_timesteps(6).expect("set_timesteps");
        let mut sample = Array::from_f32_slice(&[0.5, -0.5, 1.0, -1.0], &[1, 4]);
        let vel = Array::from_f32_slice(&[0.2, -0.1, 0.3, -0.4], &[1, 4]);
        for _ in 0..6 {
            sample = sched.step(&vel, &sample).expect("step");
        }
        let out = sample.to_f32_vec(4).expect("eval");
        assert!(
            out.iter().all(|v| v.is_finite()),
            "solver={solver_type}: {out:?}"
        );
    }
}

#[test]
fn wan_scheduler_from_config_honors_explicit_unipc_and_euler() {
    let mut unipc =
        WanScheduler::from_config(WanSchedulerKind::UniPc, Some(5.0), None).expect("unipc");
    unipc.set_timesteps(5).expect("unipc steps");
    assert_eq!(unipc.timesteps().len(), 5);
    assert_eq!(unipc.sigmas().len(), 6);

    let mut euler =
        WanScheduler::from_config(WanSchedulerKind::Euler, Some(3.0), None).expect("euler");
    euler.set_timesteps(5).expect("euler steps");
    assert_eq!(euler.timesteps().len(), 5);
    assert_eq!(euler.sigmas().len(), 6);

    let mut sample = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let vel = Array::from_f32_slice(&[0.1; 4], &[1, 4]);
    for _ in 0..5 {
        sample = euler.step(&vel, &sample).expect("euler step");
    }
    let out = sample.to_f32_vec(4).expect("eval");
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn wan_scheduler_euler_exact_linear_trajectory() {
    let mut euler =
        WanScheduler::from_config(WanSchedulerKind::Euler, Some(1.0), None).expect("euler");
    euler.set_timesteps(4).expect("steps");
    let mut sample = Array::from_f32_slice(&[1.0, 0.0], &[1, 2]);
    // For rectified flow x_t = (1-t)*x0 + t*eps, constant v = eps - x0 = [1.0, -1.0]
    // moves sample from [1, 0] to [0, 1] at t=0.
    let vel = Array::from_f32_slice(&[1.0, -1.0], &[1, 2]);
    for _ in 0..4 {
        sample = euler.step(&vel, &sample).expect("step");
    }
    let out = sample.to_f32_vec(2).expect("eval");
    assert!((out[0] - 0.0).abs() < 1e-4, "{out:?}");
    assert!((out[1] - 1.0).abs() < 1e-4, "{out:?}");
}

#[test]
fn wan_scheduler_auto_defaults_when_config_missing() {
    let mut auto_sched =
        WanScheduler::from_config(WanSchedulerKind::Auto, None, None).expect("auto");
    auto_sched.set_timesteps(3).expect("steps");
    assert_eq!(auto_sched.timesteps().len(), 3);
}

#[test]
fn wan_scheduler_reads_euler_from_scheduler_config_json() {
    let cfg = serde_json::json!({
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "shift": 3.0
    });
    let mut sched =
        WanScheduler::from_config(WanSchedulerKind::Auto, None, Some(&cfg)).expect("auto euler");
    sched.set_timesteps(4).expect("steps");
    assert_eq!(sched.timesteps().len(), 4);
    assert_eq!(sched.sigmas().len(), 5);
}

#[test]
fn unipc_bh2_vs_bh1_and_constant_velocity_linear_flow() {
    let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
        flow_shift: 1.0,
        solver_type: "bh2".to_string(),
        solver_order: 2,
        ..Default::default()
    });
    sched.set_timesteps(8).expect("steps");
    let mut x = Array::from_f32_slice(&[2.0, -3.0], &[1, 2]);
    let v = Array::from_f32_slice(&[2.0, -3.0], &[1, 2]);
    for _ in 0..8 {
        x = sched.step(&v, &x).expect("step");
    }
    let out = x.to_f32_vec(2).expect("eval");
    assert!(out[0].abs() < 1e-3 && out[1].abs() < 1e-3, "{out:?}");
}

#[test]
fn unipc_step_before_set_timesteps_returns_error() {
    let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig::default());
    let sample = Array::from_f32_slice(&[1.0; 2], &[1, 2]);
    let vel = Array::from_f32_slice(&[0.0; 2], &[1, 2]);
    assert!(sched.step(&vel, &sample).is_err());
}

#[test]
fn unipc_set_timesteps_single_step_succeeds() {
    let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig::default());
    sched.set_timesteps(1).expect("1 step");
    assert_eq!(sched.timesteps().len(), 1);
    assert_eq!(sched.sigmas().len(), 2);
}

#[test]
fn unipc_config_json_parses_diffusers_fields() {
    let raw = r#"{
        "num_train_timesteps": 1000,
        "flow_shift": 5.0,
        "solver_order": 2,
        "solver_type": "bh1",
        "prediction_type": "flow_prediction",
        "use_flow_sigmas": true,
        "disable_corrector": [0]
    }"#;
    let cfg: UniPCMultistepConfig = serde_json::from_str(raw).expect("parse");
    assert_eq!(cfg.flow_shift, 5.0);
    assert_eq!(cfg.solver_type, "bh1");
    assert_eq!(cfg.disable_corrector, vec![0]);
}

#[test]
fn wan_scheduler_rejects_invalid_zero_timesteps() {
    let mut sched =
        WanScheduler::from_config(WanSchedulerKind::Euler, None, None).expect("euler");
    assert!(sched.set_timesteps(0).is_err());
}

#[test]
fn unipc_repeated_runs_are_deterministic() {
    let run = || {
        let mut s = UniPCMultistepScheduler::new(UniPCMultistepConfig::default());
        s.set_timesteps(5).expect("steps");
        let mut x = Array::from_f32_slice(&[0.3, -0.7, 1.2, -0.4], &[1, 4]);
        let v = Array::from_f32_slice(&[0.1, -0.2, 0.05, 0.4], &[1, 4]);
        for _ in 0..5 {
            x = s.step(&v, &x).expect("step");
        }
        x.to_f32_vec(4).expect("eval")
    };
    assert_eq!(run(), run());
}

#[test]
fn wan_model_index_defaults_are_single_expert() {
    let idx: WanModelIndex = serde_json::from_str("{}").expect("empty");
    assert!(!idx.has_second_expert());
    assert!(!idx.expand_timesteps);
    assert!(idx.boundary_ratio.is_none());
}

#[test]
fn wan_vae_config_wan21_16ch_validates() {
    let raw = r#"{
        "base_dim": 96,
        "z_dim": 16,
        "dim_mult": [1, 2, 4, 4],
        "is_residual": false,
        "scale_factor_spatial": 8,
        "scale_factor_temporal": 4,
        "in_channels": 3,
        "out_channels": 3
    }"#;
    let cfg: WanVaeConfig = serde_json::from_str(raw).expect("wan21 vae");
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.z_dim, 16);
    assert_eq!(cfg.effective_decoder_base_dim(), 96);
    assert_eq!(cfg.latent_spatial_stride(), 8);
}

#[test]
fn wan_request_serde_round_trip() {
    let req = WanRequest::new("ocean waves at sunset");
    let json = serde_json::to_string(&req).expect("serialize");
    let back: WanRequest = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.prompt, req.prompt);
    assert_eq!(back.seed, req.seed);
    assert_eq!(back.num_frames, req.num_frames);
}

#[test]
fn ltx_config_serde_round_trip() {
    let tx: LtxTransformerConfig = serde_json::from_str(
        r#"{"in_channels": 64, "out_channels": 64, "num_attention_heads": 16, "attention_head_dim": 64, "num_layers": 12}"#,
    )
    .expect("tx");
    assert_eq!(tx.inner_dim(), 1024);
    let back: LtxTransformerConfig =
        serde_json::from_str(&serde_json::to_string(&tx).expect("ser")).expect("de");
    assert_eq!(back.inner_dim(), 1024);
    assert_eq!(back.num_layers, 12);
}
