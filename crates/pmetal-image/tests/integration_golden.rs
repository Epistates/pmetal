//! Golden deterministic unit & integration tests for `pmetal-image`.
//!
//! Covers FLUX/Kandinsky configs, flow-matching Euler scheduler math, 2x2 latent
//! packing round-trips, tiling geometry, post-processing helpers, T5 prompt
//! cleaning / relative position buckets, and video path classification.

use pmetal_image::postprocess::resolve_target_dimensions;
use pmetal_image::tiling::{boundary_aware_window, pad_to_min_tile_rgb, tile_positions};
use pmetal_image::{
    BitDepth, ColorFix, FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler,
    FluxTransformerConfig, KandinskySrTransformerConfig, QuantizationMode, calculate_dynamic_shift,
    choose_factor_for_target, clean_t5_prompt, compute_t5_relative_position_buckets, is_gif_path,
    is_video_path, pack_latents_2x2, unpack_latents_2x2,
};
use pmetal_runtime::compat::Array;
use std::path::Path;

// --- FlowMatchEulerDiscreteScheduler ---

#[test]
fn dynamic_shift_interpolates_endpoints() {
    let cfg = FlowMatchEulerDiscreteConfig {
        use_dynamic_shifting: true,
        base_shift: 0.5,
        max_shift: 1.15,
        base_image_seq_len: 256,
        max_image_seq_len: 4096,
        ..Default::default()
    };
    let mu_low = calculate_dynamic_shift(256, &cfg);
    let mu_high = calculate_dynamic_shift(4096, &cfg);
    assert!((mu_low - 0.5).abs() < 1e-5, "{mu_low}");
    assert!((mu_high - 1.15).abs() < 1e-5, "{mu_high}");
}

#[test]
fn scheduler_sigmas_decrease_monotonically_to_zero() {
    let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig::default());
    sched.set_timesteps(8, None).expect("set_timesteps");
    assert_eq!(sched.timesteps().len(), 8);
    assert_eq!(sched.sigmas().len(), 9);
    for w in sched.sigmas().windows(2) {
        assert!(w[0] > w[1], "sigmas must strictly decrease: {w:?}");
    }
    assert_eq!(*sched.sigmas().last().expect("last"), 0.0);
}

#[test]
fn scheduler_dynamic_shift_raises_mid_sigma() {
    let cfg = FlowMatchEulerDiscreteConfig {
        use_dynamic_shifting: true,
        ..Default::default()
    };
    let mut low = FlowMatchEulerDiscreteScheduler::new(cfg.clone());
    let mut high = FlowMatchEulerDiscreteScheduler::new(cfg);
    low.set_timesteps(6, Some(0.5)).expect("low");
    high.set_timesteps(6, Some(1.5)).expect("high");
    assert!(high.sigmas()[3] > low.sigmas()[3]);
}

#[test]
fn scheduler_rejects_zero_steps() {
    let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig::default());
    assert!(sched.set_timesteps(0, None).is_err());
}

#[test]
fn scheduler_scale_noise_matches_rectified_flow_formula() {
    let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig::default());
    sched.set_timesteps(4, None).expect("steps");
    let sample = Array::from_f32_slice(&[2.0, -4.0], &[1, 2]);
    let noise = Array::from_f32_slice(&[10.0, 20.0], &[1, 2]);
    let s = sched.sigmas()[1];
    let mut noisy = sched.scale_noise(&sample, 1, &noise).expect("scale_noise");
    let out = noisy.to_f32_vec(2).expect("eval");
    assert!((out[0] - (s * 10.0 + (1.0 - s) * 2.0)).abs() < 1e-4);
    assert!((out[1] - (s * 20.0 + (1.0 - s) * -4.0)).abs() < 1e-4);
}

#[test]
fn scheduler_euler_integration_recovers_exact_clean_sample() {
    let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig {
        shift: 1.0,
        ..Default::default()
    });
    sched.set_timesteps(5, None).expect("steps");
    let mut x = Array::from_f32_slice(&[3.0, -1.0], &[1, 2]);
    let v = Array::from_f32_slice(&[3.0, -1.0], &[1, 2]);
    for i in 0..5 {
        x = sched.step(&v, i, &x).expect("step");
    }
    let out = x.to_f32_vec(2).expect("eval");
    assert!(out[0].abs() < 1e-4 && out[1].abs() < 1e-4, "{out:?}");
}

// --- FLUX 2x2 latent packing & config ---

#[test]
fn pack_and_unpack_latents_2x2_round_trips_exactly() {
    let (b, h, w, c) = (1i32, 4i32, 6i32, 4i32);
    let total = (b * h * w * c) as usize;
    let data: Vec<f32> = (0..total).map(|i| i as f32 * 0.25).collect();
    let latents = Array::from_f32_slice(&data, &[b, h, w, c]);
    let packed = pack_latents_2x2(&latents);
    assert_eq!(packed.shape(), &[b, (h / 2) * (w / 2), c * 4]);
    let mut unpacked = unpack_latents_2x2(&packed, h, w);
    assert_eq!(unpacked.shape(), &[b, h, w, c]);
    assert_eq!(unpacked.to_f32_vec(total).expect("eval"), data);
}

#[test]
fn flux_transformer_config_defaults_and_validation() {
    let cfg = FluxTransformerConfig::default();
    assert_eq!(cfg.inner_dim(), 3072);
    assert_eq!(cfg.resolved_out_channels(), 64);
    assert!(cfg.validate().is_ok());

    let mut bad_sum = cfg.clone();
    bad_sum.axes_dims_rope = [16, 16, 16];
    assert!(bad_sum.validate().is_err());

    let mut bad_odd = cfg;
    bad_odd.axes_dims_rope = [15, 57, 56];
    assert!(bad_odd.validate().is_err());
}

// --- Kandinsky ImageSR config & helpers ---

#[test]
fn kandinsky_sr_config_validation_and_visual_embed_dim() {
    let mut cfg: KandinskySrTransformerConfig =
        serde_json::from_str("{}").expect("default kandinsky cfg");
    assert_eq!(cfg.head_dim(), 128);
    assert_eq!(cfg.num_heads(), 20);
    assert_eq!(cfg.visual_embed_dim(), 16);
    assert!(cfg.validate().is_ok());

    cfg.visual_cond = true;
    assert_eq!(cfg.visual_embed_dim(), 33);

    cfg.attention_type = "flash_bad".to_string();
    assert!(cfg.validate().is_err());
}

#[test]
fn kandinsky_sr_config_rejects_indivisible_model_dim() {
    let mut cfg: KandinskySrTransformerConfig = serde_json::from_str("{}").expect("default");
    cfg.model_dim = 1000;
    assert!(cfg.validate().is_err());
}

#[test]
fn quantization_mode_labels_are_non_empty_and_distinct() {
    let modes = [
        QuantizationMode::None,
        QuantizationMode::Q8,
        QuantizationMode::Q4,
        QuantizationMode::Mxfp4,
        QuantizationMode::Nvfp4,
    ];
    let labels: std::collections::HashSet<&str> = modes.iter().map(|m| m.as_str()).collect();
    assert_eq!(labels.len(), modes.len());
}

#[test]
fn choose_factor_for_target_picks_smallest_covering_factor() {
    let supported = [1, 2, 4];
    assert_eq!(
        choose_factor_for_target(&supported, 500, 500, Some(500), None),
        1
    );
    assert_eq!(
        choose_factor_for_target(&supported, 500, 500, Some(900), None),
        2
    );
    assert_eq!(
        choose_factor_for_target(&supported, 500, 500, Some(1800), None),
        4
    );
    assert_eq!(
        choose_factor_for_target(&supported, 500, 500, None, Some(1000)),
        2
    );
}

// --- Tiling ---

#[test]
fn tile_positions_covers_full_length_including_tail() {
    assert_eq!(tile_positions(512, 1024, 512), vec![0]);
    let pos = tile_positions(2000, 1024, 512);
    assert_eq!(pos[0], 0);
    assert_eq!(*pos.last().expect("last"), 2000 - 1024);
}

#[test]
fn boundary_aware_window_keeps_image_edge_at_unit_weight() {
    let edge = boundary_aware_window(16, 16, true, false, true, false);
    assert_eq!(edge.len(), 16 * 16);
    assert!((edge[0] - 1.0).abs() < 1e-5);
    assert!(edge.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn pad_to_min_tile_rgb_pads_small_image_and_leaves_large_unchanged() {
    let small = vec![0.5f32; 4 * 4 * 3];
    let (buf, ph, pw) = pad_to_min_tile_rgb(&small, 4, 4, 16);
    assert_eq!((ph, pw), (16, 16));
    assert_eq!(buf.len(), 16 * 16 * 3);

    let large = vec![0.25f32; 32 * 32 * 3];
    let (lbuf, lh, lw) = pad_to_min_tile_rgb(&large, 32, 32, 16);
    assert_eq!((lh, lw), (32, 32));
    assert_eq!(lbuf.len(), large.len());
}

// --- Postprocess ---

#[test]
fn bit_depth_round_trip_and_invalid_rejected() {
    assert_eq!(BitDepth::from_u8(8).expect("8").as_u8(), 8);
    assert_eq!(BitDepth::from_u8(16).expect("16").as_u8(), 16);
    assert!(BitDepth::from_u8(12).is_err());
}

#[test]
fn color_fix_labels_are_distinct() {
    let all = [ColorFix::None, ColorFix::Adain, ColorFix::Wavelet];
    let names: std::collections::HashSet<&str> = all.iter().map(|c| c.as_str()).collect();
    assert_eq!(names.len(), all.len());
}

#[test]
fn resolve_target_dimensions_preserves_aspect_ratio() {
    let (w, h) = resolve_target_dimensions(1000, 500, Some(800), None).expect("width only");
    assert_eq!((w, h), (800, 400));
    let (w2, h2) = resolve_target_dimensions(1000, 500, None, None).expect("identity");
    assert_eq!((w2, h2), (1000, 500));
    assert!(resolve_target_dimensions(1000, 500, Some(0), None).is_err());
}

// --- Text encoders ---

#[test]
fn clean_t5_prompt_normalizes_whitespace() {
    assert_eq!(clean_t5_prompt("  a   red\n\tfox  "), "a red fox");
    assert_eq!(clean_t5_prompt(""), "");
}

#[test]
fn t5_relative_position_buckets_shape_and_bounds() {
    let vals = compute_t5_relative_position_buckets(8, 8, 32, 128);
    assert_eq!(vals.len(), 64);
    assert!(vals.iter().all(|&v| (0..32).contains(&v)), "{vals:?}");
    // Diagonal entries share the same relative-distance bucket (0).
    assert_eq!(vals[0], vals[9]);
}

// --- Video path classification ---

#[test]
fn video_and_gif_path_classification() {
    assert!(is_gif_path(Path::new("anim.gif")));
    assert!(is_gif_path(Path::new("ANIM.GIF")));
    assert!(!is_gif_path(Path::new("clip.mp4")));

    assert!(is_video_path(Path::new("clip.mp4")));
    assert!(is_video_path(Path::new("clip.MOV")));
    assert!(is_video_path(Path::new("clip.webm")));
    assert!(!is_video_path(Path::new("photo.png")));
}
