// Unit tests for pack_experts.

use super::*;

#[test]
fn test_bf16_round_trip() {
    #[allow(clippy::approx_constant)]
    for &v in &[0.0f32, 1.0, -1.0, 3.14, -0.001, 65504.0] {
        let bf = f32_to_bf16(v);
        let recovered = f32::from_bits((bf as u32) << 16);
        let rel_err = ((v - recovered).abs() / (v.abs().max(1e-10))) as f64;
        assert!(
            rel_err < 0.01 || v.abs() < 1e-4,
            "bf16 round-trip error too large for {v}: got {recovered} (rel_err={rel_err:.6})"
        );
    }
}

#[test]
fn test_f32_to_bf16_special() {
    assert_eq!(f32_to_bf16(0.0), 0x0000u16);
    assert_eq!(f32_to_bf16(-0.0), 0x8000u16);
    // f32(1.0) = 0x3F800000; bf16(1.0) = 0x3F80.
    assert_eq!(f32_to_bf16(1.0), 0x3F80u16);
}

#[test]
fn test_u32_slice_to_bytes_endian() {
    let src = vec![0xDEAD_BEEFu32];
    let bytes = u32_slice_to_bytes(&src);
    // Little-endian: EF BE AD DE.
    assert_eq!(bytes, [0xEF, 0xBE, 0xAD, 0xDE]);
}

#[test]
fn test_u16_slice_to_bytes_endian() {
    let src = vec![0x1234u16, 0xABCDu16];
    let bytes = u16_slice_to_bytes(&src);
    assert_eq!(bytes, [0x34, 0x12, 0xCD, 0xAB]);
}

#[test]
fn test_f16_to_f32_one() {
    // f16(1.0) = 0x3C00: sign=0, exp=15, mant=0.
    assert_eq!(f16_to_f32(0x3C00), 1.0f32);
}

#[test]
fn test_f16_to_f32_negative() {
    // f16(-1.0) = 0xBC00.
    assert_eq!(f16_to_f32(0xBC00), -1.0f32);
}

#[test]
fn test_f16_to_f32_zero() {
    assert_eq!(f16_to_f32(0x0000), 0.0f32);
    assert!(f16_to_f32(0x8000).is_sign_negative());
}

#[test]
fn test_quantize_4bit_packs_values() {
    // Verify that pack_factor=8 and 4-bit encoding works correctly.
    // Weights [0, 1, 2, 3, 4, 5, 6, 7] with scale=7/15, bias=0.
    // q_i = round(i / (7/15)) = round(i * 15/7).
    let pf = PackedBits::Four.pack_factor();
    assert_eq!(pf, 8);
    // Ensure scale computation gives non-zero word.
    let scale = 7.0f32 / 15.0;
    let max_q = 15.0f32;
    let mut word: u32 = 0;
    for (i, w) in (0..8u32).map(|i| (i, i as f32)) {
        let q = (w / scale).round().clamp(0.0, max_q) as u32;
        word |= q << (i * 4);
    }
    assert_ne!(word, 0, "packed word should not be all zeros");
    // The last value (w=7) should quantize to 15 = 0xF in the top nibble.
    assert_eq!((word >> 28) & 0xF, 15);
}

#[test]
fn test_detect_fused_vlm_qwen35_layout() {
    let layout = ExpertTensorLayout::detect_from_names([
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
    ])
    .unwrap();
    assert_eq!(
        layout,
        ExpertTensorLayout::FusedGateUp {
            layer_prefix: "model.language_model.layers".to_string(),
            gate_up_suffix: ".mlp.experts.gate_up_proj".to_string(),
            down_suffix: ".mlp.experts.down_proj".to_string(),
            transposed: false,
            interleaved: false,
        }
    );
}

#[test]
fn test_pack_experts_8bit_and_cross_bit_stacked_and_all_fused_layouts() {
    use std::collections::HashMap;
    use tempfile::TempDir;

    let tmp = TempDir::new().unwrap();
    let hidden = 16usize;
    let inter = 8usize;
    let gs = 8usize;
    let num_experts = 2usize;

    // Reference matrices for layer 0, experts 0..2.
    let mut split_ref_tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
        HashMap::new();
    for e in 0..num_experts {
        let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
        let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
        let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
        split_ref_tensors.insert(
            format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
            (
                vec![inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&g),
            ),
        );
        split_ref_tensors.insert(
            format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
            (
                vec![inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&u),
            ),
        );
        split_ref_tensors.insert(
            format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
            (
                vec![hidden, inter],
                safetensors::Dtype::BF16,
                bf16_bytes(&d),
            ),
        );
    }
    let split_dir = tmp.path().join("split");
    let split_out8 = tmp.path().join("split_out8");
    fs::create_dir_all(&split_dir).unwrap();
    fs::write(
        split_dir.join("config.json"),
        serde_json::json!({
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "num_experts": num_experts,
            "moe_intermediate_size": inter,
            "quantization_config": { "group_size": gs },
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        split_dir.join("model.safetensors"),
        build_safetensors_bytes(&split_ref_tensors),
    )
    .unwrap();
    verify_dense_stream(&split_dir);

    // Step 5 also publishes projections under "moe" instead of "mlp".
    let step_dir = tmp.path().join("step");
    fs::create_dir_all(&step_dir).unwrap();
    fs::copy(split_dir.join("config.json"), step_dir.join("config.json")).unwrap();
    let step_weights = split_ref_tensors
        .iter()
        .map(|(k, v)| (k.replace(".mlp.", ".moe."), v.clone()))
        .collect();
    fs::write(
        step_dir.join("model.safetensors"),
        build_safetensors_bytes(&step_weights),
    )
    .unwrap();
    verify_dense_stream(&step_dir);
    pack_experts(&split_dir, &split_out8, Some(8)).unwrap();
    let ref_layer = fs::read(split_out8.join("layer_00.bin")).unwrap();
    let ref_layout = ExpertPackLayout::load(&split_out8).unwrap();
    assert_eq!(ref_layout.bits, PackedBits::Eight);

    // 1. Gemma 4 / Granite fused layout -> must produce byte-identical 8-bit layer file.
    for (model_type, prefix, gu_key, d_key, extra) in [
        (
            "gemma4_text",
            "model.layers",
            "model.layers.0.experts.gate_up_proj",
            "model.layers.0.experts.down_proj",
            serde_json::json!({"enable_moe_block": true, "top_k_experts": 1}),
        ),
        (
            "granitemoehybrid",
            "model.layers",
            "model.layers.0.block_sparse_moe.input_linear.weight",
            "model.layers.0.block_sparse_moe.output_linear.weight",
            serde_json::json!({}),
        ),
    ] {
        let _ = prefix;
        let dir = tmp.path().join(model_type);
        let out = tmp.path().join(format!("{model_type}_out"));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = serde_json::json!({
            "model_type": model_type,
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "num_experts": num_experts,
            "moe_intermediate_size": inter,
            "quantization_config": { "group_size": gs },
        });
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        let mut gu = vec![0f32; num_experts * 2 * inter * hidden];
        let mut dn = vec![0f32; num_experts * hidden * inter];
        for e in 0..num_experts {
            let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
            let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
            let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
            let base = e * 2 * inter * hidden;
            gu[base..base + inter * hidden].copy_from_slice(&g);
            gu[base + inter * hidden..base + 2 * inter * hidden].copy_from_slice(&u);
            dn[e * hidden * inter..(e + 1) * hidden * inter].copy_from_slice(&d);
        }
        let mut m = HashMap::new();
        m.insert(
            gu_key.to_string(),
            (
                vec![num_experts, 2 * inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&gu),
            ),
        );
        m.insert(
            d_key.to_string(),
            (
                vec![num_experts, hidden, inter],
                safetensors::Dtype::BF16,
                bf16_bytes(&dn),
            ),
        );
        fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
        verify_dense_stream(&dir);
        pack_experts(&dir, &out, Some(8)).unwrap();
        assert_eq!(
            fs::read(out.join("layer_00.bin")).unwrap(),
            ref_layer,
            "{model_type}"
        );
    }

    // 2. Llama 4 transposed fused layout (`[E, H, 2I]` / `[E, I, H]`) -> byte-identical!
    {
        let dir = tmp.path().join("llama4");
        let out = tmp.path().join("llama4_out");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "llama4_text",
                "num_hidden_layers": 1,
                "hidden_size": hidden,
                "num_local_experts": num_experts,
                "intermediate_size": inter,
                "quantization_config": { "group_size": gs },
            })
            .to_string(),
        )
        .unwrap();
        let mut gu = vec![0f32; num_experts * hidden * (2 * inter)];
        let mut dn = vec![0f32; num_experts * inter * hidden];
        for e in 0..num_experts {
            let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
            let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
            let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
            for h in 0..hidden {
                for i in 0..inter {
                    gu[(e * hidden + h) * (2 * inter) + i] = g[i * hidden + h];
                    gu[(e * hidden + h) * (2 * inter) + inter + i] = u[i * hidden + h];
                }
            }
            for i in 0..inter {
                for h in 0..hidden {
                    dn[(e * inter + i) * hidden + h] = d[h * inter + i];
                }
            }
        }
        let mut m = HashMap::new();
        m.insert(
            "model.layers.0.feed_forward.experts.gate_up_proj".to_string(),
            (
                vec![num_experts, hidden, 2 * inter],
                safetensors::Dtype::BF16,
                bf16_bytes(&gu),
            ),
        );
        m.insert(
            "model.layers.0.feed_forward.experts.down_proj".to_string(),
            (
                vec![num_experts, inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&dn),
            ),
        );
        fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
        verify_dense_stream(&dir);
        pack_experts(&dir, &out, Some(8)).unwrap();
        assert_eq!(
            fs::read(out.join("layer_00.bin")).unwrap(),
            ref_layer,
            "llama4"
        );
    }

    // 3. Inkling 2 interleaved fused layout (`w13_weight` even/odd) -> byte-identical!
    {
        let dir = tmp.path().join("inkling2");
        let out = tmp.path().join("inkling2_out");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "inkling2",
                "num_hidden_layers": 1,
                "hidden_size": hidden,
                "num_experts": num_experts,
                "moe_intermediate_size": inter,
                "quantization_config": { "group_size": gs },
            })
            .to_string(),
        )
        .unwrap();
        let mut w13 = vec![0f32; num_experts * (2 * inter) * hidden];
        let mut w2 = vec![0f32; num_experts * hidden * inter];
        for e in 0..num_experts {
            let g = make_weight_matrix(inter, hidden, 0.2 + e as f32);
            let u = make_weight_matrix(inter, hidden, 1.2 + e as f32);
            let d = make_weight_matrix(hidden, inter, 2.2 + e as f32);
            for i in 0..inter {
                let dst_even = (e * 2 * inter + 2 * i) * hidden;
                let dst_odd = (e * 2 * inter + 2 * i + 1) * hidden;
                w13[dst_even..dst_even + hidden].copy_from_slice(&g[i * hidden..(i + 1) * hidden]);
                w13[dst_odd..dst_odd + hidden].copy_from_slice(&u[i * hidden..(i + 1) * hidden]);
            }
            w2[e * hidden * inter..(e + 1) * hidden * inter].copy_from_slice(&d);
        }
        let mut m = HashMap::new();
        m.insert(
            "model.llm.layers.0.mlp.experts.w13_weight".to_string(),
            (
                vec![num_experts, 2 * inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&w13),
            ),
        );
        m.insert(
            "model.llm.layers.0.mlp.experts.w2_weight".to_string(),
            (
                vec![num_experts, hidden, inter],
                safetensors::Dtype::BF16,
                bf16_bytes(&w2),
            ),
        );
        fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
        verify_dense_stream(&dir);
        pack_experts(&dir, &out, Some(8)).unwrap();
        assert_eq!(
            fs::read(out.join("layer_00.bin")).unwrap(),
            ref_layer,
            "inkling2"
        );
    }

    // 4. Plain Nemotron-H layout (`StackedPlainSwitchMlp`) with latent hidden_dim + cross-bit repacking (4->8).
    {
        let dir = tmp.path().join("nemotron_h_mlx");
        let out = tmp.path().join("nemotron_h_out");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "nemotron_h",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "moe_latent_size": hidden,
                "n_routed_experts": num_experts,
                "moe_intermediate_size": inter,
                "quantization": { "group_size": gs, "bits": 4 },
            })
            .to_string(),
        )
        .unwrap();
        // Create 4-bit stacked fc1 `[E, inter, hidden/8]` and fc2 `[E, hidden, inter/8]`.
        let pf4 = 8usize;
        let fc1_w: Vec<u8> = (0..num_experts * inter * (hidden / pf4) * 4)
            .map(|i| ((i % 251) + 1) as u8)
            .collect();
        let fc2_w: Vec<u8> = (0..num_experts * hidden * (inter / pf4) * 4)
            .map(|i| ((i % 241) + 1) as u8)
            .collect();
        let fc1_s: Vec<u16> = vec![f32_to_bf16(0.01); num_experts * inter * (hidden / gs)];
        let fc1_b: Vec<u16> = vec![f32_to_bf16(-0.08); num_experts * inter * (hidden / gs)];
        let fc2_s: Vec<u16> = vec![f32_to_bf16(0.01); num_experts * hidden * (inter / gs)];
        let fc2_b: Vec<u16> = vec![f32_to_bf16(-0.08); num_experts * hidden * (inter / gs)];
        let mut m = HashMap::new();
        m.insert(
            "model.layers.1.mixer.switch_mlp.fc1.weight".to_string(),
            (
                vec![num_experts, inter, hidden / pf4],
                safetensors::Dtype::U32,
                fc1_w,
            ),
        );
        m.insert(
            "model.layers.1.mixer.switch_mlp.fc1.scales".to_string(),
            (
                vec![num_experts, inter, hidden / gs],
                safetensors::Dtype::BF16,
                u16_slice_to_bytes(&fc1_s),
            ),
        );
        m.insert(
            "model.layers.1.mixer.switch_mlp.fc1.biases".to_string(),
            (
                vec![num_experts, inter, hidden / gs],
                safetensors::Dtype::BF16,
                u16_slice_to_bytes(&fc1_b),
            ),
        );
        m.insert(
            "model.layers.1.mixer.switch_mlp.fc2.weight".to_string(),
            (
                vec![num_experts, hidden, inter / pf4],
                safetensors::Dtype::U32,
                fc2_w,
            ),
        );
        m.insert(
            "model.layers.1.mixer.switch_mlp.fc2.scales".to_string(),
            (
                vec![num_experts, hidden, inter / gs],
                safetensors::Dtype::BF16,
                u16_slice_to_bytes(&fc2_s),
            ),
        );
        m.insert(
            "model.layers.1.mixer.switch_mlp.fc2.biases".to_string(),
            (
                vec![num_experts, hidden, inter / gs],
                safetensors::Dtype::BF16,
                u16_slice_to_bytes(&fc2_b),
            ),
        );
        fs::write(dir.join("model.safetensors"), build_safetensors_bytes(&m)).unwrap();
        pack_experts(&dir, &out, Some(8)).unwrap();
        let layout = ExpertPackLayout::load(&out).unwrap();
        assert_eq!(layout.kind, ExpertPackKind::Plain);
        assert_eq!(layout.bits, PackedBits::Eight);
        assert_eq!(layout.hidden_dim, hidden);
        assert_eq!(layout.moe_layer_indices, vec![1]);
        assert!(out.join("layer_01.bin").exists());
    }
}

/// End-to-end smoke test: build a synthetic pre-quantized safetensors model
/// and verify pack_experts produces correct layer files.
#[test]
fn test_pack_experts_smoke_prequantized() {
    use std::collections::HashMap;
    use tempfile::TempDir;

    let tmp = TempDir::new().unwrap();
    let model_dir = tmp.path().join("model");
    let out_dir = tmp.path().join("packed");
    fs::create_dir_all(&model_dir).unwrap();

    // Dimensions must satisfy: hidden % pf == 0 AND intermediate % pf == 0
    // where pf = pack_factor(4-bit) = 8.
    // Use hidden=16, intermediate=8 (multiples of 8), group_size=8.
    let hidden = 16usize;
    let inter = 8usize;
    let gs = 8usize;

    let config = serde_json::json!({
        "num_hidden_layers": 2,
        "hidden_size": hidden,
        "num_experts": 2,
        "moe_intermediate_size": inter,
        "decoder_sparse_step": 1,
        "quantization_config": { "group_size": gs, "bits": 4 },
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_string(&config).unwrap(),
    )
    .unwrap();

    // Build synthetic tensor buffers matching the ExpertRecord layout.
    use crate::expert_layout::ExpertRecord;
    let record = ExpertRecord::compute(hidden, inter, gs, PackedBits::Four);

    let mut tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> = HashMap::new();

    let projections: &[(&str, usize, usize)] = &[
        ("gate_proj", inter, hidden),
        ("up_proj", inter, hidden),
        ("down_proj", hidden, inter),
    ];

    let pf = PackedBits::Four.pack_factor(); // 8
    // Sanity: verify packing is possible with chosen dimensions.
    assert!(hidden % pf == 0, "hidden must be divisible by pack_factor");
    assert!(
        inter % pf == 0,
        "intermediate must be divisible by pack_factor"
    );

    for l in 0..2usize {
        for e in 0..2usize {
            for &(proj, out, inp) in projections {
                let packed_cols = inp / pf;
                let n_groups = inp.div_ceil(gs);

                // Weight: [out, packed_cols] uint32 — each element is a packed
                // group of 8 4-bit values.
                let w_len = out * packed_cols * 4;
                let mut w_bytes = vec![0u8; w_len];
                // Non-zero pattern so the readback check passes.
                for (i, byte) in w_bytes.iter_mut().enumerate() {
                    *byte = ((l * 100 + e * 10 + i + 1) & 0xFF) as u8;
                }

                // Scales: [out, n_groups] bf16 — bf16(1.0) = 0x3F80.
                let s_len = out * n_groups * 2;
                let s_bytes: Vec<u8> = (0..s_len)
                    .map(|i| if i % 2 == 0 { 0x80 } else { 0x3F })
                    .collect();
                // Biases: same layout, bf16(0.0).
                let b_bytes = vec![0u8; s_len];

                let base = format!("model.layers.{l}.mlp.experts.{e}.{proj}");
                tensors.insert(
                    format!("{base}.weight"),
                    (vec![out, packed_cols], safetensors::Dtype::U32, w_bytes),
                );
                tensors.insert(
                    format!("{base}.scales"),
                    (vec![out, n_groups], safetensors::Dtype::BF16, s_bytes),
                );
                tensors.insert(
                    format!("{base}.biases"),
                    (vec![out, n_groups], safetensors::Dtype::BF16, b_bytes),
                );

                let _ = &record; // suppress unused warning
            }
        }
    }

    let st_bytes = build_safetensors_bytes(&tensors);
    fs::write(model_dir.join("model.safetensors"), &st_bytes).unwrap();

    // Run pack_experts.
    pack_experts(&model_dir, &out_dir, Some(4)).expect("pack_experts failed");

    // Verify layout.json.
    assert!(out_dir.join("layout.json").exists(), "layout.json missing");
    let layout = ExpertPackLayout::load(&out_dir).unwrap();

    // Verify layer files.
    for l in 0..2usize {
        let path = out_dir.join(format!("layer_{l:02}.bin"));
        assert!(path.exists(), "layer_{l:02}.bin missing");
        let size = fs::metadata(&path).unwrap().len();
        assert_eq!(
            size,
            (layout.expert_size * 2) as u64,
            "layer {l} size mismatch"
        );
    }

    // Verify roundtrip: gate_weight bytes of expert 0 layer 0 are non-zero.
    let layer0 = fs::read(out_dir.join("layer_00.bin")).unwrap();
    let sample = &layer0[layout.record.gate_weight.offset..layout.record.gate_weight.offset + 4];
    assert_ne!(
        sample, [0u8; 4],
        "expert 0 gate_weight bytes should be non-zero"
    );
}

#[test]
fn test_pack_experts_fused_qwen35_matches_split_layout() {
    use std::collections::HashMap;
    use tempfile::TempDir;

    let tmp = TempDir::new().unwrap();
    let split_dir = tmp.path().join("split_model");
    let fused_dir = tmp.path().join("fused_model");
    let split_out = tmp.path().join("split_out");
    let fused_out = tmp.path().join("fused_out");
    fs::create_dir_all(&split_dir).unwrap();
    fs::create_dir_all(&fused_dir).unwrap();

    let hidden = 16usize;
    let inter = 8usize;
    let gs = 8usize;
    let num_experts = 2usize;

    let split_config = serde_json::json!({
        "model_type": "qwen3_moe",
        "num_hidden_layers": 1,
        "hidden_size": hidden,
        "num_experts": num_experts,
        "moe_intermediate_size": inter,
        "decoder_sparse_step": 1,
        "quantization_config": { "group_size": gs },
    });
    fs::write(
        split_dir.join("config.json"),
        serde_json::to_string(&split_config).unwrap(),
    )
    .unwrap();

    let fused_config = serde_json::json!({
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "num_experts": num_experts,
            "moe_intermediate_size": inter,
            "decoder_sparse_step": 1,
            "quantization_config": { "group_size": gs },
        }
    });
    fs::write(
        fused_dir.join("config.json"),
        serde_json::to_string(&fused_config).unwrap(),
    )
    .unwrap();

    let mut split_tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
        HashMap::new();
    let mut fused_tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
        HashMap::new();

    let mut fused_gate_up = vec![0f32; num_experts * inter * 2 * hidden];
    let mut fused_down = vec![0f32; num_experts * hidden * inter];

    for expert_idx in 0..num_experts {
        let gate = make_weight_matrix(inter, hidden, 0.1 + expert_idx as f32);
        let up = make_weight_matrix(inter, hidden, 1.1 + expert_idx as f32);
        let down = make_weight_matrix(hidden, inter, 2.1 + expert_idx as f32);

        split_tensors.insert(
            format!("model.layers.0.mlp.experts.{expert_idx}.gate_proj.weight"),
            (
                vec![inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&gate),
            ),
        );
        split_tensors.insert(
            format!("model.layers.0.mlp.experts.{expert_idx}.up_proj.weight"),
            (
                vec![inter, hidden],
                safetensors::Dtype::BF16,
                bf16_bytes(&up),
            ),
        );
        split_tensors.insert(
            format!("model.layers.0.mlp.experts.{expert_idx}.down_proj.weight"),
            (
                vec![hidden, inter],
                safetensors::Dtype::BF16,
                bf16_bytes(&down),
            ),
        );

        let gate_up_base = expert_idx * inter * 2 * hidden;
        let gate_rows = inter * hidden;
        fused_gate_up[gate_up_base..gate_up_base + gate_rows].copy_from_slice(&gate);
        fused_gate_up[gate_up_base + gate_rows..gate_up_base + gate_rows * 2].copy_from_slice(&up);

        let down_base = expert_idx * hidden * inter;
        fused_down[down_base..down_base + hidden * inter].copy_from_slice(&down);
    }

    fused_tensors.insert(
        "model.language_model.layers.0.mlp.experts.gate_up_proj".to_string(),
        (
            vec![num_experts, inter * 2, hidden],
            safetensors::Dtype::BF16,
            bf16_bytes(&fused_gate_up),
        ),
    );
    fused_tensors.insert(
        "model.language_model.layers.0.mlp.experts.down_proj".to_string(),
        (
            vec![num_experts, hidden, inter],
            safetensors::Dtype::BF16,
            bf16_bytes(&fused_down),
        ),
    );

    fs::write(
        split_dir.join("model.safetensors"),
        build_safetensors_bytes(&split_tensors),
    )
    .unwrap();
    fs::write(
        fused_dir.join("model.safetensors"),
        build_safetensors_bytes(&fused_tensors),
    )
    .unwrap();

    pack_experts(&split_dir, &split_out, Some(4)).unwrap();
    pack_experts(&fused_dir, &fused_out, Some(4)).unwrap();

    let split_layout = ExpertPackLayout::load(&split_out).unwrap();
    let fused_layout = ExpertPackLayout::load(&fused_out).unwrap();
    assert_eq!(split_layout.expert_size, fused_layout.expert_size);
    assert_eq!(
        split_layout.record.gate_weight.shape,
        fused_layout.record.gate_weight.shape
    );

    let split_layer = fs::read(split_out.join("layer_00.bin")).unwrap();
    let fused_layer = fs::read(fused_out.join("layer_00.bin")).unwrap();
    assert_eq!(split_layer, fused_layer);
}

fn make_weight_matrix(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            out.push(seed + row as f32 * 0.01 + col as f32 * 0.001);
        }
    }
    out
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| f32_to_bf16(*v).to_le_bytes())
        .collect()
}

/// Build a minimal valid safetensors byte stream.
fn build_safetensors_bytes(
    tensors: &HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)>,
) -> Vec<u8> {
    // safetensors wire format:
    //   [u64 LE] header_len
    //   [header_len bytes] JSON header
    //   [...] concatenated tensor data
    //
    // JSON: { "name": { "dtype": "...", "shape": [...], "data_offsets": [start, end] }, ... }

    let mut data_buf: Vec<u8> = Vec::new();
    let mut header: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    header.insert("__metadata__".to_string(), serde_json::json!({}));

    type TensorEntry = (Vec<usize>, safetensors::Dtype, Vec<u8>);
    let mut sorted: Vec<(&String, &TensorEntry)> = tensors.iter().collect();
    sorted.sort_by_key(|(k, _)| k.as_str());

    for (name, (shape, dtype, data)) in &sorted {
        let start = data_buf.len();
        data_buf.extend_from_slice(data);
        let end = data_buf.len();

        let dtype_str = match dtype {
            safetensors::Dtype::F32 => "F32",
            safetensors::Dtype::BF16 => "BF16",
            safetensors::Dtype::F16 => "F16",
            safetensors::Dtype::U32 => "U32",
            safetensors::Dtype::U8 => "U8",
            _ => "F32",
        };

        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype_str,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_json = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let header_bytes = header_json.as_bytes();

    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&data_buf);
    out
}

#[test]
#[ignore = "needs PMETAL_STREAM_CHECKPOINT pointing to a local MoE checkpoint"]
fn direct_stream_real_checkpoint() {
    use pmetal_runtime::compat::Array;
    let path = std::path::PathBuf::from(std::env::var_os("PMETAL_STREAM_CHECKPOINT").unwrap());
    let ids = Array::from_i32_slice(&[7, 10, 13, 19]).reshape(&[1, 4]);
    let run = |stream: bool| {
        let mut model = crate::DynamicModel::load_with_options(
            &path,
            crate::dispatcher::DynamicModelLoadOptions {
                keep_quantized: true,
                prefer_expert_offload: stream,
                ..Default::default()
            },
        )
        .unwrap();
        if stream {
            model
                .enable_expert_offloading_with_options(
                    &path,
                    crate::expert_offload::ExpertOffloadOptions {
                        slab_bytes: 128 << 20,
                        cache_bytes: 0,
                        pin_memory: false,
                        adaptive_cache: false,
                        prefetch: crate::expert_prefetch::ExpertPrefetchMode::Off,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        let logits = model.forward(&ids, None).unwrap().as_type::<f32>();
        logits.eval();
        if stream {
            let stats = model.expert_read_stats().unwrap();
            assert!(stats.experts > 0);
            eprintln!(
                "{} routed expert reads, {} bytes",
                stats.experts, stats.bytes
            );
        }
        logits
    };
    let streamed = run(true);
    let resident = run(false);
    let err = streamed.subtract(&resident).abs().max(None).item_f32();
    eprintln!("{} logits, max abs error {err}", resident.size());
    assert!(err < 2e-4);
    if let Ok(gib) = std::env::var("PMETAL_STREAM_BUDGET_GIB") {
        let budget = gib.parse::<u64>().unwrap().checked_mul(1 << 30).unwrap();
        let mut model =
            crate::DynamicModel::load_auto_resident(&path, budget, 64, 1, Default::default())
                .unwrap();
        let logits = model.forward(&ids, None).unwrap().as_type::<f32>();
        let err = logits.subtract(&resident).abs().max(None).item_f32();
        let reads = model
            .expert_read_stats()
            .expect("budget must force streaming")
            .experts;
        eprintln!("automatic placement at {gib} GiB, {reads} reads, max abs error {err}");
        assert!(reads > 0);
        assert!(err < 2e-4);
    }
}

fn open_direct(dir: &Path) -> crate::expert_offload::OffloadedExperts {
    crate::expert_offload::OffloadedExperts::open_with_options(
        dir,
        crate::expert_offload::ExpertOffloadOptions {
            prefetch: crate::expert_prefetch::ExpertPrefetchMode::Off,
            slab_bytes: 1,
            cache_bytes: 1 << 20,
            adaptive_cache: false,
            pin_memory: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn verify_dense_stream(dir: &Path) {
    use pmetal_runtime::compat::{Array, nn};
    let source = open_direct(dir);
    let ids = Array::from_slice(&[1i32, 0, 1], &[3, 1]);
    let scores = Array::from_f32_slice(&[1., 1., 1.], &[3, 1]);
    let x = Array::from_f32_slice(
        &(0..48).map(|i| i as f32 / 1000.).collect::<Vec<_>>(),
        &[3, 16],
    );
    let (actual, _) = source.routed(0, &x, &ids, &scores).unwrap();
    for (i, id) in [1, 0, 1].into_iter().enumerate() {
        let proj = |r, c, seed| {
            let entries = make_weight_matrix(r, c, seed + id as f32)
                .into_iter()
                .map(|v| f32::from_bits((f32_to_bf16(v) as u32) << 16))
                .collect::<Vec<_>>();
            Array::from_f32_slice(&entries, &[r as i32, c as i32]).t()
        };
        let row = |a: &Array| a.slice(&[i as i32, 0], &[i as i32 + 1, 16]);
        let hidden = nn::silu(&row(&x).matmul(&proj(8, 16, 0.2)))
            .multiply(&row(&x).matmul(&proj(8, 16, 1.2)));
        let expected = hidden.matmul(&proj(16, 8, 2.2));
        let err = row(&actual).subtract(&expected).abs().max(None).item_f32();
        assert!(err < 1e-4, "{dir:?} row {i} error {err}");
    }
    assert_eq!(source.stats().experts, 2);
    assert_eq!(source.stats().cache_hits, 1);
}

#[test]
#[serial_test::serial]
fn direct_stream_mlx_modes_match_quantized_matmul() {
    use pmetal_runtime::{
        QuantizedMode as Q,
        compat::{Array, nn},
    };
    for (mode, name, bits, group) in [
        (Q::Affine, "affine", 2, 32),
        (Q::Affine, "affine", 4, 32),
        (Q::Affine, "affine", 8, 32),
        (Q::Mxfp4, "mxfp4", 4, 32),
        (Q::Mxfp8, "mxfp8", 8, 32),
        (Q::Nvfp4, "nvfp4", 4, 16),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = serde_json::json!({"text_config":{"hidden_size":32,"moe_intermediate_size":64,"num_experts":2,"num_hidden_layers":2},"quantization":{"bits":bits,"group_size":group,"mode":name}});
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let mut tensors = HashMap::new();
        let mut matrices = Vec::new();
        for (i, (proj, r, c)) in [
            ("gate_proj", 64, 32),
            ("up_proj", 64, 32),
            ("down_proj", 32, 64),
        ]
        .into_iter()
        .enumerate()
        {
            let key = format!("language_model.model.layers.1.mlp.switch_mlp.{proj}");
            let data = (0..2 * r * c)
                .map(|j| ((j + 39 * i as i32) as f32 * 0.37).sin() * 0.1)
                .collect::<Vec<_>>();
            let w = Array::from_f32_slice(&data, &[2, r, c]);
            let (words, scales, bias) = if mode == Q::Affine {
                let (q, s, b) = w.quantize_weights(group, bits);
                (q, s, Some(b))
            } else {
                let (q, s) = w.quantize_weights_mode(group, bits, mode);
                (q, s, None)
            };
            let expert = |a: &Array| a.slice(&[1, 0, 0], &[2, r, a.dim(2)]).reshape(&[r, -1]);
            matrices.push((expert(&words), expert(&scales), bias.as_ref().map(expert)));
            tensors.insert(format!("{key}.weight"), words);
            tensors.insert(format!("{key}.scales"), scales);
            if let Some(b) = bias {
                tensors.insert(format!("{key}.biases"), b);
            }
        }
        let mut map = serde_json::Map::new();
        for (file, weights) in [("a.safetensors", true), ("b.safetensors", false)] {
            let entries = tensors
                .iter()
                .filter(|(k, _)| k.ends_with(".weight") == weights)
                .map(|(k, v)| {
                    map.insert(k.clone(), serde_json::json!(file));
                    (k.as_str(), v)
                })
                .collect::<Vec<_>>();
            Array::save_safetensors(dir.join(file).to_str().unwrap(), &entries).unwrap();
        }
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({"weight_map":map}).to_string(),
        )
        .unwrap();
        let source = open_direct(dir);
        let x = Array::from_f32_slice(&[0.3; 32], &[1, 32]);
        let (out, _) = source
            .routed(
                1,
                &x,
                &Array::from_slice(&[1i32], &[1, 1]),
                &Array::from_f32_slice(&[1.], &[1, 1]),
            )
            .unwrap();
        let project = |x: &Array, i: usize| {
            let (w, s, b) = &matrices[i];
            x.quantized_matmul_mode(w, s, b.as_ref(), true, group, bits, mode)
        };
        let expected = project(&nn::silu(&project(&x, 0)).multiply(&project(&x, 1)), 2);
        let err = out.subtract(&expected).abs().max(None).item_f32();
        assert!(err < 1e-5, "{name} {bits} bits: {err}");
        assert_eq!(source.stats().experts, 1);
        assert_eq!(source.stats().bytes, source.layout().expert_size as u64);

        // A physically present sidecar omitted from the index must not be used.
        let missing = "language_model.model.layers.1.mlp.switch_mlp.down_proj.scales";
        assert!(map.remove(missing).is_some());
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({"weight_map":map}).to_string(),
        )
        .unwrap();
        let err = stream::Direct::open(dir).unwrap_err().to_string();
        assert!(err.contains("missing scales"), "{err}");
    }
}

#[test]
fn detects_minicpmo_llm_fused_gate_up_layout() {
    let names = [
        "llm.model.embed_tokens.weight",
        "llm.model.layers.0.mlp.experts.gate_up_proj",
        "llm.model.layers.0.mlp.experts.down_proj",
        "llm.model.layers.3.mlp.experts.gate_up_proj",
        "llm.model.layers.3.mlp.experts.down_proj",
        "vpm.embeddings.patch_embedding.weight",
        "apm.conv1.weight",
        "tts.emb_code.0.weight",
    ];
    let layout = ExpertTensorLayout::detect_from_names(names).unwrap();
    assert_eq!(layout.layer_prefix(), "llm.model.layers");
    assert_eq!(layout.describe(), "fused-gate-up");
    assert_eq!(layout.detect_moe_layers(names), vec![0, 3]);
}

#[test]
fn test_pack_format_enum_serde_and_display() {
    let all = [
        PackFormat::Affine {
            bits: PackedBits::Two,
        },
        PackFormat::Affine {
            bits: PackedBits::Four,
        },
        PackFormat::Affine {
            bits: PackedBits::Eight,
        },
        PackFormat::MxFp4,
        PackFormat::NvFp4,
        PackFormat::MxFp8,
        PackFormat::Int8Row,
        PackFormat::Int4Row,
        PackFormat::Int4RowRans256,
    ];
    for fmt in all {
        let json = serde_json::to_string(&fmt).unwrap();
        let back: PackFormat = serde_json::from_str(&json).unwrap();
        assert_eq!(back, fmt);
        let parsed: PackFormat = fmt.to_string().parse().unwrap();
        assert_eq!(parsed, fmt);
    }
    assert_eq!(PackFormat::MxFp4.default_group_size(), Some(32));
    assert_eq!(PackFormat::NvFp4.default_group_size(), Some(16));
    assert_eq!(PackFormat::MxFp8.default_group_size(), Some(32));
    assert_eq!(PackFormat::Int8Row.default_group_size(), None);
    assert_eq!(PackFormat::Int4Row.default_group_size(), None);
    assert_eq!(PackFormat::Int4RowRans256.default_group_size(), None);
    assert_eq!(PackFormat::Int8Row.bits_per_elem(), 8);
    assert_eq!(PackFormat::Int4Row.bits_per_elem(), 4);
    assert_eq!(PackFormat::Int4RowRans256.bits_per_elem(), 4);
    assert_eq!(PackFormat::Int4RowRans256.name(), "int4-rans256-g0");
}

#[test]
fn test_pack_format_int4_rans256_matrix_and_archive_roundtrip() {
    let (out_dim, in_dim) = (8usize, 64usize);
    let weights: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i as f32 * 0.17).sin()) * 1.5)
        .collect();
    let e_int4 =
        encode_expert_matrix(&weights, out_dim, in_dim, PackFormat::Int4Row, None).unwrap();
    let e_rans =
        encode_expert_matrix(&weights, out_dim, in_dim, PackFormat::Int4RowRans256, None).unwrap();
    assert_eq!(e_rans.scales, e_int4.scales);
    let d_int4 = decode_expert_matrix(
        PackFormat::Int4Row,
        out_dim,
        in_dim,
        &e_int4.weights,
        &e_int4.scales,
        &e_int4.biases,
        None,
        None,
    )
    .unwrap();
    let d_rans = decode_expert_matrix(
        PackFormat::Int4RowRans256,
        out_dim,
        in_dim,
        &e_rans.weights,
        &e_rans.scales,
        &e_rans.biases,
        None,
        None,
    )
    .unwrap();
    assert_eq!(d_rans, d_int4);

    // Verify `.pmex` archive round-trip via `add_rans_entry` / `read_rans_entry`.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rans.pmex");
    let table_json = std::str::from_utf8(&e_rans.biases).unwrap();
    let mut writer = ExpertArchiveWriter::create(&path, "tiny-rans").unwrap();
    writer
        .add_rans_entry(
            "layer.0.expert.0.down",
            0,
            0,
            &e_rans.weights,
            &e_rans.scales,
            table_json,
        )
        .unwrap();
    writer.finish().unwrap();
    let reader = ExpertArchiveReader::open(&path).unwrap();
    reader.verify().unwrap();
    let (packed, scales) = reader.read_rans_entry("layer.0.expert.0.down").unwrap();
    assert_eq!(packed, e_int4.weights);
    assert_eq!(scales, e_int4.scales);
}

#[test]
fn test_int8_row_and_int4_row_roundtrip() {
    let (rows, cols) = (4usize, 32usize);
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.23).sin()) * 2.0)
        .collect();
    let (q8, s8) = encode_int8_row(&weights, rows, cols);
    let d8 = decode_int8_row(&q8, &s8, rows, cols);
    let max_err8 = weights
        .iter()
        .zip(&d8)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err8 < 0.02, "int8_row max_err={max_err8}");

    let (q4, s4) = encode_int4_row(&weights, rows, cols);
    let d4 = decode_int4_row(&q4, &s4, rows, cols);
    let max_err4 = weights
        .iter()
        .zip(&d4)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err4 < 0.35, "int4_row max_err={max_err4}");
}

#[test]
fn test_pack_experts_repacks_u8_mxfp4_nvfp4_and_mxfp8() {
    use tempfile::TempDir;
    let (hidden, inter, num_experts) = (64usize, 32usize, 2usize);

    let write_cfg = |dir: &Path, quant_json: serde_json::Value| {
        let cfg = serde_json::json!({
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "num_experts": num_experts,
            "moe_intermediate_size": inter,
            "quantization": quant_json,
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    };

    let make_signed_weights = |rows: usize, cols: usize, seed: f32| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 2.0)
            .collect()
    };

    // 1. MXFP4 (E2M1, gs=32, UE8M0 .scales)
    {
        let src = TempDir::new().unwrap();
        let out = TempDir::new().unwrap();
        write_cfg(
            src.path(),
            serde_json::json!({"mode": "mxfp4", "group_size": 32, "bits": 4}),
        );
        let mut tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();
        for e in 0..num_experts {
            for (proj, r, c, seed) in [
                ("gate_proj", inter, hidden, 0.3),
                ("up_proj", inter, hidden, 1.1),
                ("down_proj", hidden, inter, 2.2),
            ] {
                let w = make_signed_weights(r, c, seed + e as f32);
                let (wb, sb) = encode_mxfp4(&w, r, c);
                let base = format!("model.layers.0.mlp.experts.{e}.{proj}");
                tensors.insert(
                    format!("{base}.weight"),
                    (vec![r, c / 2], safetensors::Dtype::U8, wb),
                );
                tensors.insert(
                    format!("{base}.scales"),
                    (vec![r, c / 32], safetensors::Dtype::U8, sb),
                );
            }
        }
        fs::write(
            src.path().join("model.safetensors"),
            build_safetensors_bytes(&tensors),
        )
        .unwrap();
        pack_experts(src.path(), out.path(), Some(4)).expect("MXFP4 U8 repack should succeed");
        let layout = ExpertPackLayout::load(out.path()).unwrap();
        assert_eq!(layout.bits, PackedBits::Four);
        assert_eq!(
            fs::metadata(layout.layer_file_path(out.path(), 0))
                .unwrap()
                .len(),
            (layout.expert_size * num_experts) as u64
        );
    }

    // 2. NVFP4 (E2M1, gs=16, E4M3 .weight_scale + F32 .global_scale)
    {
        let src = TempDir::new().unwrap();
        let out = TempDir::new().unwrap();
        write_cfg(
            src.path(),
            serde_json::json!({"mode": "nvfp4", "group_size": 16, "bits": 4}),
        );
        let mut tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();
        for e in 0..num_experts {
            for (proj, r, c, seed) in [
                ("gate_proj", inter, hidden, 0.5),
                ("up_proj", inter, hidden, 1.5),
                ("down_proj", hidden, inter, 2.5),
            ] {
                let w = make_signed_weights(r, c, seed + e as f32);
                let (wb, sb, gs) = encode_nvfp4(&w, r, c);
                let base = format!("model.layers.0.mlp.experts.{e}.{proj}");
                tensors.insert(
                    format!("{base}.weight"),
                    (vec![r, c / 2], safetensors::Dtype::U8, wb),
                );
                tensors.insert(
                    format!("{base}.weight_scale"),
                    (vec![r, c / 16], safetensors::Dtype::U8, sb),
                );
                tensors.insert(
                    format!("{base}.global_scale"),
                    (vec![1], safetensors::Dtype::F32, gs.to_le_bytes().to_vec()),
                );
            }
        }
        fs::write(
            src.path().join("model.safetensors"),
            build_safetensors_bytes(&tensors),
        )
        .unwrap();
        pack_experts(src.path(), out.path(), Some(4)).expect("NVFP4 U8 repack should succeed");
        let layout = ExpertPackLayout::load(out.path()).unwrap();
        assert_eq!(layout.bits, PackedBits::Four);
    }

    // 3. MXFP8 (E4M3, gs=32, UE8M0 .weight_scale_inv)
    {
        let src = TempDir::new().unwrap();
        let out = TempDir::new().unwrap();
        write_cfg(
            src.path(),
            serde_json::json!({"quant_method": "mxfp8", "group_size": 32}),
        );
        let mut tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();
        for e in 0..num_experts {
            for (proj, r, c, seed) in [
                ("gate_proj", inter, hidden, 0.7),
                ("up_proj", inter, hidden, 1.7),
                ("down_proj", hidden, inter, 2.7),
            ] {
                let w = make_signed_weights(r, c, seed + e as f32);
                let (wb, sb) = encode_mxfp8(&w, r, c);
                let base = format!("model.layers.0.mlp.experts.{e}.{proj}");
                tensors.insert(
                    format!("{base}.weight"),
                    (vec![r, c], safetensors::Dtype::U8, wb),
                );
                tensors.insert(
                    format!("{base}.weight_scale_inv"),
                    (vec![r, c / 32], safetensors::Dtype::U8, sb),
                );
            }
        }
        fs::write(
            src.path().join("model.safetensors"),
            build_safetensors_bytes(&tensors),
        )
        .unwrap();
        pack_experts(src.path(), out.path(), Some(8)).expect("MXFP8 U8 repack should succeed");
        let layout = ExpertPackLayout::load(out.path()).unwrap();
        assert_eq!(layout.bits, PackedBits::Eight);
    }

    // 4. Unscaled U8 must fail with a clear diagnostic mentioning sibling scales.
    {
        let src = TempDir::new().unwrap();
        let out = TempDir::new().unwrap();
        write_cfg(src.path(), serde_json::json!({}));
        let mut tensors: HashMap<String, (Vec<usize>, safetensors::Dtype, Vec<u8>)> =
            HashMap::new();
        for e in 0..num_experts {
            for (proj, r, c) in [
                ("gate_proj", inter, hidden),
                ("up_proj", inter, hidden),
                ("down_proj", hidden, inter),
            ] {
                let base = format!("model.layers.0.mlp.experts.{e}.{proj}");
                tensors.insert(
                    format!("{base}.weight"),
                    (vec![r, c], safetensors::Dtype::U8, vec![1u8; r * c]),
                );
            }
        }
        fs::write(
            src.path().join("model.safetensors"),
            build_safetensors_bytes(&tensors),
        )
        .unwrap();
        let err = pack_experts(src.path(), out.path(), Some(4))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Unscaled U8"),
            "expected clear unscaled U8 error, got: {err}"
        );
    }
}

#[test]
fn test_pmex_archive_roundtrip_alignment_and_tamper_detection() {
    use tempfile::TempDir;
    let dir = TempDir::new().unwrap();
    let archive_path = dir.path().join("experts.pmex");

    let w0: Vec<u8> = (0..300usize).map(|i| (i & 0xff) as u8).collect();
    let s0: Vec<u8> = (0..64usize).map(|i| ((i * 3) & 0xff) as u8).collect();
    let b0: Vec<u8> = (0..32usize).map(|i| ((i * 5) & 0xff) as u8).collect();
    let e1: Vec<u8> = (0..512usize).map(|i| ((i * 11) & 0xff) as u8).collect();

    let mut writer = ExpertArchiveWriter::create(&archive_path, "test-moe").unwrap();
    writer
        .add_block(
            "layer.0.expert.0",
            0,
            0,
            PackFormat::Affine {
                bits: PackedBits::Four,
            },
            &w0,
            &s0,
            &b0,
        )
        .unwrap();
    writer
        .add_entry("layer.1.expert.3", 1, 3, PackFormat::MxFp4, &e1)
        .unwrap();
    let header = writer.finish().unwrap();

    assert_eq!(header.version, PMEX_VERSION);
    assert_eq!(header.entry_alignment, PMEX_ENTRY_ALIGNMENT as u32);
    assert_eq!(header.payload_alignment, PMEX_PAYLOAD_ALIGNMENT as u32);
    assert_eq!(header.payload_offset % (PMEX_PAYLOAD_ALIGNMENT as u64), 0);

    let reader = ExpertArchiveReader::open(&archive_path).unwrap();
    reader.verify().unwrap();
    assert_eq!(reader.manifest().entries.len(), 2);
    for entry in &reader.manifest().entries {
        assert_eq!(entry.offset % (PMEX_ENTRY_ALIGNMENT as u64), 0);
        if entry.scales_size > 0 {
            assert_eq!(entry.scales_offset % (PMEX_ENTRY_ALIGNMENT as u64), 0);
        }
        if entry.biases_size > 0 {
            assert_eq!(entry.biases_offset % (PMEX_ENTRY_ALIGNMENT as u64), 0);
        }
    }

    let got0 = reader.read_expert(0, 0).unwrap();
    let entry0 = reader.entry("layer.0.expert.0").unwrap();
    assert_eq!(&got0[..w0.len()], w0.as_slice());
    let so = entry0.scales_offset as usize;
    assert_eq!(&got0[so..so + s0.len()], s0.as_slice());
    let bo = entry0.biases_offset as usize;
    assert_eq!(&got0[bo..bo + b0.len()], b0.as_slice());

    let got1 = reader.read_entry("layer.1.expert.3").unwrap();
    assert_eq!(got1, e1);

    // Tamper 1 byte in payload -> verify() and read_entry() must reject.
    let mut raw = fs::read(&archive_path).unwrap();
    let p_off = header.payload_offset as usize;
    raw[p_off] ^= 0x01;
    let bad_payload = dir.path().join("bad_payload.pmex");
    fs::write(&bad_payload, &raw).unwrap();
    let bad_reader = ExpertArchiveReader::open(&bad_payload).unwrap();
    assert!(bad_reader.verify().is_err());
    assert!(bad_reader.read_entry("layer.0.expert.0").is_err());

    // Tamper 1 byte in manifest JSON -> open() must reject immediately.
    raw[p_off] ^= 0x01;
    raw[PMEX_FIXED_HEADER_LEN] ^= 0x01;
    let bad_manifest = dir.path().join("bad_manifest.pmex");
    fs::write(&bad_manifest, &raw).unwrap();
    assert!(ExpertArchiveReader::open(&bad_manifest).is_err());
}

#[test]
fn pmex_round_trips_int8_row_and_int4_row_via_public_codec() {
    let dir = tempfile::tempdir().unwrap();
    let archive_path = dir.path().join("int_rows.pmex");
    let out_dim = 4usize;
    let in_dim = 32usize;
    let src: Vec<f32> = (0..(out_dim * in_dim))
        .map(|i| ((i as f32) * 0.13).sin() * 2.5)
        .collect();

    let e8 = encode_expert_matrix(&src, out_dim, in_dim, PackFormat::Int8Row, None).unwrap();
    let e4 = encode_expert_matrix(&src, out_dim, in_dim, PackFormat::Int4Row, None).unwrap();

    let mut writer = ExpertArchiveWriter::create(&archive_path, "int-row-test").unwrap();
    writer
        .add_block(
            "layer.0.expert.0.int8",
            0,
            0,
            e8.format,
            &e8.weights,
            &e8.scales,
            &e8.biases,
        )
        .unwrap();
    writer
        .add_block(
            "layer.0.expert.1.int4",
            0,
            1,
            e4.format,
            &e4.weights,
            &e4.scales,
            &e4.biases,
        )
        .unwrap();
    writer.finish().unwrap();

    let reader = ExpertArchiveReader::open(&archive_path).unwrap();
    reader.verify().unwrap();

    let ent8 = reader.entry("layer.0.expert.0.int8").unwrap();
    let raw8 = reader.read_entry("layer.0.expert.0.int8").unwrap();
    let dec8 = decode_expert_matrix(
        ent8.format,
        out_dim,
        in_dim,
        &raw8[..e8.weights.len()],
        &raw8[ent8.scales_offset as usize..ent8.scales_offset as usize + ent8.scales_size as usize],
        &[],
        None,
        None,
    )
    .unwrap();
    let max_err8 = src
        .iter()
        .zip(&dec8)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(max_err8 < 0.03, "Int8Row max_err={max_err8}");

    let ent4 = reader.entry("layer.0.expert.1.int4").unwrap();
    let raw4 = reader.read_entry("layer.0.expert.1.int4").unwrap();
    let dec4 = decode_expert_matrix(
        ent4.format,
        out_dim,
        in_dim,
        &raw4[..e4.weights.len()],
        &raw4[ent4.scales_offset as usize..ent4.scales_offset as usize + ent4.scales_size as usize],
        &[],
        None,
        None,
    )
    .unwrap();
    let max_err4 = src
        .iter()
        .zip(&dec4)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(max_err4 < 0.25, "Int4Row max_err={max_err4}");

    // Also confirm affine round-trip stays intact through the unified codec.
    let e_aff = encode_expert_matrix(
        &src,
        out_dim,
        in_dim,
        PackFormat::Affine {
            bits: PackedBits::Four,
        },
        Some(16),
    )
    .unwrap();
    let dec_aff = decode_expert_matrix(
        e_aff.format,
        out_dim,
        in_dim,
        &e_aff.weights,
        &e_aff.scales,
        &e_aff.biases,
        None,
        Some(16),
    )
    .unwrap();
    let max_err_aff = src
        .iter()
        .zip(&dec_aff)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(max_err_aff < 0.25, "Affine4 max_err={max_err_aff}");
}
