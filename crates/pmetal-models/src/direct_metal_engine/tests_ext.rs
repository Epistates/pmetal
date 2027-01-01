//! Extended unit & parity tests for SafeTensors quantized loading,
//! `AffineQuant` / `Mxfp4` / `Fp8E4m3` projections, and GPU-assisted sampling.

use std::collections::HashMap;
use std::fs;
use std::sync::Arc;

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::kernels::direct_llm::KvCacheDtype;
use pmetal_runtime::compat::{Array, Dtype};
use safetensors::Dtype as StDtype;
use safetensors::tensor::{TensorView, serialize};
use serde_json::json;

use super::{
    DirectLayerWeights, DirectMetalConfig, DirectMetalDecoder, DirectSampleConfig, DirectWeight,
};

fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0 as u32
}

fn gen_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32);
            ((u * 2.0 - 1.0) + ((i % 9) as f32 - 4.0) * 0.05) * scale
        })
        .collect()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

struct PackedAffine4 {
    w_bytes: Vec<u8>,
    s_bytes: Vec<u8>,
    b_bytes: Vec<u8>,
    w_u32: Vec<u32>,
    s_u16: Vec<u16>,
    b_u16: Vec<u16>,
    dequant_f32: Vec<f32>,
    rows: usize,
    cols: usize,
    group_size: usize,
}

fn make_affine4_f16(rows: usize, cols: usize, group_size: usize, seed: u64) -> PackedAffine4 {
    assert_eq!(cols % 8, 0);
    assert_eq!(cols % group_size, 0);
    let src = gen_vec(rows * cols, seed, 0.12);
    let groups = cols / group_size;
    let words_per_row = cols / 8;
    let mut w_u32 = vec![0u32; rows * words_per_row];
    let mut s_u16 = vec![0u16; rows * groups];
    let mut b_u16 = vec![0u16; rows * groups];
    let mut dequant_f32 = vec![0.0f32; rows * cols];

    for r in 0..rows {
        for g in 0..groups {
            let start = r * cols + g * group_size;
            let slice = &src[start..start + group_size];
            let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let scale = ((max_v - min_v) / 15.0).max(1e-4);
            let sh = f32_to_f16_bits(scale);
            let bh = f32_to_f16_bits(min_v);
            let s_f = f16_bits_to_f32(sh);
            let b_f = f16_bits_to_f32(bh);
            s_u16[r * groups + g] = sh;
            b_u16[r * groups + g] = bh;
            for (j, &val) in slice.iter().enumerate().take(group_size) {
                let col = g * group_size + j;
                let q = ((val - b_f) / s_f).round().clamp(0.0, 15.0) as u32;
                let wi = r * words_per_row + col / 8;
                let shift = (col % 8) * 4;
                w_u32[wi] |= q << shift;
                dequant_f32[r * cols + col] = (q as f32) * s_f + b_f;
            }
        }
    }
    let w_bytes = w_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes = s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes = b_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    PackedAffine4 {
        w_bytes,
        s_bytes,
        b_bytes,
        w_u32,
        s_u16,
        b_u16,
        dequant_f32,
        rows,
        cols,
        group_size,
    }
}

/// Run MLX `quantized_matmul` directly on packed `[N, K/8]` u32 weights + f16 scales/biases.
fn mlx_qmm_ref(x: &[f32], m: usize, p: &PackedAffine4) -> Vec<f32> {
    let x_arr = Array::from_slice(x, &[m as i32, p.cols as i32]);
    let w_arr = Array::from_slice(&p.w_u32, &[p.rows as i32, (p.cols / 8) as i32]);
    let s_f32: Vec<f32> = p.s_u16.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let b_f32: Vec<f32> = p.b_u16.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let groups = p.cols / p.group_size;
    let s_arr = Array::from_slice(&s_f32, &[p.rows as i32, groups as i32])
        .as_dtype(Dtype::Float16.as_i32());
    let b_arr = Array::from_slice(&b_f32, &[p.rows as i32, groups as i32])
        .as_dtype(Dtype::Float16.as_i32());
    let y = x_arr.quantized_matmul(&w_arr, &s_arr, Some(&b_arr), true, p.group_size as i32, 4);
    let mut y_f32 = y.as_dtype(Dtype::Float32.as_i32());
    y_f32.eval();
    y_f32.to_f32_vec(m * p.rows).expect("y_f32 vec")
}

#[test]
fn direct_metal_safetensors_affine4_matches_mlx_quantized_matmul_and_greedy() {
    let ctx = MetalContext::global().expect("MetalContext");
    let vocab = 128usize;
    let hidden = 64usize;
    let inter = 128usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let gs = 32usize;

    let embed = make_affine4_f16(vocab, hidden, gs, 1);
    let q = make_affine4_f16(q_dim, hidden, gs, 2);
    let k = make_affine4_f16(kv_dim, hidden, gs, 3);
    let v = make_affine4_f16(kv_dim, hidden, gs, 4);
    let o = make_affine4_f16(hidden, q_dim, gs, 5);
    let gate = make_affine4_f16(inter, hidden, gs, 6);
    let up = make_affine4_f16(inter, hidden, gs, 7);
    let down = make_affine4_f16(hidden, inter, gs, 8);
    let norm_ones: Vec<u8> = vec![1.0f32; hidden]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    // Cross-check single-layer quantized_matmul parity directly against MLX.
    let x_test = gen_vec(12 * hidden, 99, 0.25);
    let mlx_y = mlx_qmm_ref(&x_test, 12, &q);
    assert_eq!(mlx_y.len(), 12 * q_dim);
    let mut max_ref_err = 0.0f32;
    for m in 0..12 {
        for n in 0..q_dim {
            let mut acc = 0.0f32;
            for k_i in 0..hidden {
                acc += x_test[m * hidden + k_i] * q.dequant_f32[n * hidden + k_i];
            }
            max_ref_err = max_ref_err.max((acc - mlx_y[m * q_dim + n]).abs());
        }
    }
    assert!(
        max_ref_err < 1e-3,
        "MLX quantized_matmul vs dequant ref diff {max_ref_err} >= 1e-3"
    );

    // Write a synthetic 4-bit MLX AffineQuant SafeTensors checkpoint (quantized embed_tokens + tied lm_head).
    let mut tensors: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
    let mut insert_q = |prefix: &str, p: &PackedAffine4| {
        tensors.insert(
            format!("{prefix}.weight"),
            (StDtype::U32, vec![p.rows, p.cols / 8], p.w_bytes.clone()),
        );
        tensors.insert(
            format!("{prefix}.scales"),
            (
                StDtype::F16,
                vec![p.rows, p.cols / p.group_size],
                p.s_bytes.clone(),
            ),
        );
        tensors.insert(
            format!("{prefix}.biases"),
            (
                StDtype::F16,
                vec![p.rows, p.cols / p.group_size],
                p.b_bytes.clone(),
            ),
        );
    };
    insert_q("model.embed_tokens", &embed);
    insert_q("model.layers.0.self_attn.q_proj", &q);
    insert_q("model.layers.0.self_attn.k_proj", &k);
    insert_q("model.layers.0.self_attn.v_proj", &v);
    insert_q("model.layers.0.self_attn.o_proj", &o);
    insert_q("model.layers.0.mlp.gate_proj", &gate);
    insert_q("model.layers.0.mlp.up_proj", &up);
    insert_q("model.layers.0.mlp.down_proj", &down);
    tensors.insert(
        "model.layers.0.input_layernorm.weight".into(),
        (StDtype::F32, vec![hidden], norm_ones.clone()),
    );
    tensors.insert(
        "model.layers.0.post_attention_layernorm.weight".into(),
        (StDtype::F32, vec![hidden], norm_ones.clone()),
    );
    tensors.insert(
        "model.norm.weight".into(),
        (StDtype::F32, vec![hidden], norm_ones.clone()),
    );

    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, (dtype, shape, data))| {
            (
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), data).expect("TensorView"),
            )
        })
        .collect();
    let st_bytes = serialize(views, None).expect("serialize safetensors");

    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("model.safetensors"), st_bytes).expect("write safetensors");
    let cfg_json = json!({
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
        "quantization": {
            "bits": 4,
            "group_size": gs,
            "mode": "affine"
        }
    });
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg_json).expect("json"),
    )
    .expect("write config.json");

    let mut dec_q = DirectMetalDecoder::from_safetensors_dir(
        Arc::clone(&ctx),
        dir.path(),
        64,
        KvCacheDtype::F32,
    )
    .expect("from_safetensors_dir");

    // Reference F32 decoder built from the exact dequantized weights matching MLX quantized_matmul.
    let ref_cfg = DirectMetalConfig {
        vocab_size: vocab,
        hidden_size: hidden,
        intermediate_size: inter,
        num_hidden_layers: 1,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len: 64,
        max_prefill_tokens: 64,
        kv_dtype: KvCacheDtype::F32,
        sliding_window: 0,
        attn_softcap: 0.0,
        swiglu_limit: 0.0,
    };
    let ones = || -> MetalBuffer<f32> {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; hidden], BufferUsage::GpuReadOnly)
            .expect("ones")
    };
    let mut dec_ref = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        ref_cfg,
        MetalBuffer::from_slice(&ctx, &embed.dequant_f32, BufferUsage::GpuReadOnly).expect("emb"),
        vec![DirectLayerWeights {
            input_norm: ones(),
            q_proj: DirectWeight::from_f32_slice(&ctx, &q.dequant_f32, q_dim, hidden).unwrap(),
            k_proj: DirectWeight::from_f32_slice(&ctx, &k.dequant_f32, kv_dim, hidden).unwrap(),
            v_proj: DirectWeight::from_f32_slice(&ctx, &v.dequant_f32, kv_dim, hidden).unwrap(),
            o_proj: DirectWeight::from_f32_slice(&ctx, &o.dequant_f32, hidden, q_dim).unwrap(),
            post_attn_norm: ones(),
            gate_proj: DirectWeight::from_f32_slice(&ctx, &gate.dequant_f32, inter, hidden)
                .unwrap(),
            up_proj: DirectWeight::from_f32_slice(&ctx, &up.dequant_f32, inter, hidden).unwrap(),
            down_proj: DirectWeight::from_f32_slice(&ctx, &down.dequant_f32, hidden, inter)
                .unwrap(),
            q_norm: None,
            k_norm: None,
        }],
        ones(),
        DirectWeight::from_f32_slice(&ctx, &embed.dequant_f32, vocab, hidden).unwrap(),
    )
    .expect("dec_ref");

    // Verify both prefill (M = 12 > 8 -> quant_gemm_f32) and decode (M = 1 -> quant_gemv_f32).
    let prompt = [2u32, 7, 13, 19, 23, 31, 37, 41, 43, 47, 53, 59];
    let lq = dec_q.prefill(&prompt).expect("quant prefill");
    let lr = dec_ref.prefill(&prompt).expect("ref prefill");
    let max_err = lq
        .iter()
        .zip(lr.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-3,
        "4-bit AffineQuant SafeTensors prefill max_err={max_err} exceeded 1e-3"
    );
    let mut tok = argmax(&lr);
    assert_eq!(argmax(&lq), tok, "prefill greedy token mismatch");

    for step in 0..4 {
        let tq = dec_q
            .decode_token_sampled(tok, &DirectSampleConfig::GREEDY)
            .expect("quant greedy_tiles decode");
        let tr = dec_ref
            .decode_greedy_single_cb(tok)
            .expect("ref greedy decode");
        assert_eq!(tq, tr, "step {step} greedy token mismatch");
        tok = tr;
    }

    // Also verify sampled decode modes (GPU sample_tiles and full-logits RNG fallback).
    for sample_cfg in [
        DirectSampleConfig {
            temperature: 0.8,
            top_k: 16,
            top_p: 0.9,
            min_p: 0.05,
            seed: Some(777),
        },
        DirectSampleConfig {
            temperature: 0.8,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            seed: Some(777),
        },
        DirectSampleConfig {
            temperature: 0.8,
            top_k: 100,
            top_p: 0.95,
            min_p: 0.0,
            seed: Some(777),
        },
    ] {
        dec_q.reset();
        let _ = dec_q.prefill(&prompt).expect("prefill 1");
        let run1 = [
            dec_q.decode_token_sampled(tok, &sample_cfg).expect("s1"),
            dec_q.decode_token_sampled(tok, &sample_cfg).expect("s2"),
        ];
        dec_q.reset();
        let _ = dec_q.prefill(&prompt).expect("prefill 2");
        let run2 = [
            dec_q.decode_token_sampled(tok, &sample_cfg).expect("s1r"),
            dec_q.decode_token_sampled(tok, &sample_cfg).expect("s2r"),
        ];
        assert_eq!(
            run1, run2,
            "seeded sampling not repeatable for {sample_cfg:?}"
        );
    }

    // Also verify MXFP4 and FP8 E4M3 forward paths match their F32 dequant references.
    let e2m1_lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let make_mxfp4_pair = |rows: usize, cols: usize, seed: u64| -> (DirectWeight, DirectWeight) {
        let mut w_bytes = vec![0u8; rows * (cols / 2)];
        let mut s_bytes = vec![126u8; rows * (cols / 32)]; // 2^-1 = 0.5
        let mut ref_w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let exp = 124u8 + ((r + b + seed as usize) % 4) as u8;
                s_bytes[r * (cols / 32) + b] = exp;
                let scale = f32::from_bits(u32::from(exp) << 23);
                for j in 0..32 {
                    let nib = ((r * 7 + b * 13 + j * 3 + seed as usize) & 15) as u8;
                    let idx = r * (cols / 2) + (b * 32 + j) / 2;
                    if j % 2 == 0 {
                        w_bytes[idx] |= nib;
                    } else {
                        w_bytes[idx] |= nib << 4;
                    }
                    ref_w[r * cols + b * 32 + j] = e2m1_lut[nib as usize] * scale;
                }
            }
        }
        (
            DirectWeight::Mxfp4 {
                weights: MetalBuffer::from_slice(&ctx, &w_bytes, BufferUsage::GpuReadOnly).unwrap(),
                scales_ue8m0: MetalBuffer::from_slice(&ctx, &s_bytes, BufferUsage::GpuReadOnly)
                    .unwrap(),
                rows,
                cols,
            },
            DirectWeight::from_f32_slice(&ctx, &ref_w, rows, cols).unwrap(),
        )
    };
    let (mx_q, mx_f) = make_mxfp4_pair(hidden, hidden, 5);
    let emb_f =
        MetalBuffer::from_slice(&ctx, &embed.dequant_f32, BufferUsage::GpuReadOnly).unwrap();
    let emb_f2 =
        MetalBuffer::from_slice(&ctx, &embed.dequant_f32, BufferUsage::GpuReadOnly).unwrap();
    let make_fp8_pair = |rows: usize,
                         cols: usize,
                         use_ue8m0: bool|
     -> (DirectWeight, DirectWeight) {
        let mut w_bytes = vec![0u8; rows * cols];
        let bs = 32usize;
        let ng = cols / bs;
        let mut s_bytes = Vec::new();
        let mut ref_w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..ng {
                let scale = if use_ue8m0 {
                    let e = 125u8;
                    s_bytes.push(e);
                    f32::from_bits(u32::from(e) << 23)
                } else {
                    let s = 0.25f32;
                    s_bytes.extend_from_slice(&s.to_le_bytes());
                    s
                };
                for j in 0..bs {
                    // Use exact normal FP8 E4M3 codes (0x38 = 1.0, 0x3C = 1.5, 0xB8 = -1.0).
                    let code: u8 = match (r + g + j) % 3 {
                        0 => 0x38,
                        1 => 0x3C,
                        _ => 0xB8,
                    };
                    let val: f32 = match code {
                        0x38 => 1.0,
                        0x3C => 1.5,
                        _ => -1.0,
                    };
                    w_bytes[r * cols + g * bs + j] = code;
                    ref_w[r * cols + g * bs + j] = val * scale;
                }
            }
        }
        (
            DirectWeight::Fp8E4m3 {
                weights: MetalBuffer::from_slice(&ctx, &w_bytes, BufferUsage::GpuReadOnly).unwrap(),
                scales: MetalBuffer::from_slice(&ctx, &s_bytes, BufferUsage::GpuReadOnly).unwrap(),
                scale_is_ue8m0: use_ue8m0,
                block_size: bs as u32,
                rows,
                cols,
            },
            DirectWeight::from_f32_slice(&ctx, &ref_w, rows, cols).unwrap(),
        )
    };
    let (fp8_q, fp8_f) = make_fp8_pair(hidden, hidden, true);
    let (fp8s_q, fp8s_f) = make_fp8_pair(hidden, hidden, false);
    let mini_cfg = DirectMetalConfig {
        vocab_size: vocab,
        hidden_size: hidden,
        intermediate_size: hidden,
        num_hidden_layers: 1,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len: 32,
        max_prefill_tokens: 32,
        kv_dtype: KvCacheDtype::F32,
        sliding_window: 0,
        attn_softcap: 0.0,
        swiglu_limit: 0.0,
    };
    let mut dm_mixed = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        mini_cfg.clone(),
        emb_f,
        vec![DirectLayerWeights {
            input_norm: ones(),
            q_proj: mx_q,
            k_proj: DirectWeight::from_f32_slice(&ctx, &k.dequant_f32, kv_dim, hidden).unwrap(),
            v_proj: DirectWeight::from_f32_slice(&ctx, &v.dequant_f32, kv_dim, hidden).unwrap(),
            o_proj: fp8_q,
            post_attn_norm: ones(),
            gate_proj: fp8s_q,
            up_proj: DirectWeight::from_f32_slice(
                &ctx,
                &vec![0.01f32; hidden * hidden],
                hidden,
                hidden,
            )
            .unwrap(),
            down_proj: DirectWeight::from_f32_slice(
                &ctx,
                &vec![0.01f32; hidden * hidden],
                hidden,
                hidden,
            )
            .unwrap(),
            q_norm: None,
            k_norm: None,
        }],
        ones(),
        DirectWeight::from_f32_slice(&ctx, &embed.dequant_f32, vocab, hidden).unwrap(),
    )
    .unwrap();
    let mut dm_mixed_ref = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        mini_cfg,
        emb_f2,
        vec![DirectLayerWeights {
            input_norm: ones(),
            q_proj: mx_f,
            k_proj: DirectWeight::from_f32_slice(&ctx, &k.dequant_f32, kv_dim, hidden).unwrap(),
            v_proj: DirectWeight::from_f32_slice(&ctx, &v.dequant_f32, kv_dim, hidden).unwrap(),
            o_proj: fp8_f,
            post_attn_norm: ones(),
            gate_proj: fp8s_f,
            up_proj: DirectWeight::from_f32_slice(
                &ctx,
                &vec![0.01f32; hidden * hidden],
                hidden,
                hidden,
            )
            .unwrap(),
            down_proj: DirectWeight::from_f32_slice(
                &ctx,
                &vec![0.01f32; hidden * hidden],
                hidden,
                hidden,
            )
            .unwrap(),
            q_norm: None,
            k_norm: None,
        }],
        ones(),
        DirectWeight::from_f32_slice(&ctx, &embed.dequant_f32, vocab, hidden).unwrap(),
    )
    .unwrap();
    for len in [1usize, 10] {
        dm_mixed.reset();
        dm_mixed_ref.reset();
        let p: Vec<u32> = (0..len).map(|i| (i * 3 + 1) as u32).collect();
        let ym = dm_mixed.prefill(&p).unwrap();
        let yr = dm_mixed_ref.prefill(&p).unwrap();
        let err = ym
            .iter()
            .zip(yr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err < 1e-4,
            "MXFP4+FP8 mixed M={len} err={err} exceeded 1e-4"
        );
    }
}
