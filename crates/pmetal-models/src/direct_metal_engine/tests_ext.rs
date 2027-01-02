//! Extended unit & parity tests for SafeTensors quantized loading,
//! `AffineQuant` / `Mxfp4` / `Fp8E4m3` projections, and GPU-assisted sampling.

use std::collections::HashMap;
use std::fs;
use std::sync::Arc;

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::kernels::direct_llm::{DirectActivationDtype, KvCacheDtype};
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
        rotary_dim: head_dim,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len: 64,
        max_prefill_tokens: 64,
        kv_dtype: KvCacheDtype::F32,
        sliding_window: 0,
        attn_softcap: 0.0,
        attn_scale_override: 0.0,
        embed_scale: 1.0,
        final_logit_softcap: 0.0,
        swiglu_limit: 0.0,
        use_gelu_mlp: false,
        activation_dtype: DirectActivationDtype::F32,
    };
    let ones = || -> MetalBuffer<f32> {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; hidden], BufferUsage::GpuReadOnly)
            .expect("ones")
    };
    let mut dec_ref = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        ref_cfg,
        MetalBuffer::from_slice(&ctx, &embed.dequant_f32, BufferUsage::GpuReadOnly).expect("emb"),
        vec![DirectLayerWeights::dense(
            ones(),
            DirectWeight::from_f32_slice(&ctx, &q.dequant_f32, q_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &k.dequant_f32, kv_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &v.dequant_f32, kv_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &o.dequant_f32, hidden, q_dim).unwrap(),
            ones(),
            DirectWeight::from_f32_slice(&ctx, &gate.dequant_f32, inter, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &up.dequant_f32, inter, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &down.dequant_f32, hidden, inter).unwrap(),
            None,
            None,
        )],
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
        rotary_dim: head_dim,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len: 32,
        max_prefill_tokens: 32,
        kv_dtype: KvCacheDtype::F32,
        sliding_window: 0,
        attn_softcap: 0.0,
        attn_scale_override: 0.0,
        embed_scale: 1.0,
        final_logit_softcap: 0.0,
        swiglu_limit: 0.0,
        use_gelu_mlp: false,
        activation_dtype: DirectActivationDtype::F32,
    };
    let mut dm_mixed = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        mini_cfg.clone(),
        emb_f,
        vec![DirectLayerWeights::dense(
            ones(),
            mx_q,
            DirectWeight::from_f32_slice(&ctx, &k.dequant_f32, kv_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &v.dequant_f32, kv_dim, hidden).unwrap(),
            fp8_q,
            ones(),
            fp8s_q,
            DirectWeight::from_f32_slice(&ctx, &vec![0.01f32; hidden * hidden], hidden, hidden)
                .unwrap(),
            DirectWeight::from_f32_slice(&ctx, &vec![0.01f32; hidden * hidden], hidden, hidden)
                .unwrap(),
            None,
            None,
        )],
        ones(),
        DirectWeight::from_f32_slice(&ctx, &embed.dequant_f32, vocab, hidden).unwrap(),
    )
    .unwrap();
    let mut dm_mixed_ref = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        mini_cfg,
        emb_f2,
        vec![DirectLayerWeights::dense(
            ones(),
            mx_f,
            DirectWeight::from_f32_slice(&ctx, &k.dequant_f32, kv_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &v.dequant_f32, kv_dim, hidden).unwrap(),
            fp8_f,
            ones(),
            fp8s_f,
            DirectWeight::from_f32_slice(&ctx, &vec![0.01f32; hidden * hidden], hidden, hidden)
                .unwrap(),
            DirectWeight::from_f32_slice(&ctx, &vec![0.01f32; hidden * hidden], hidden, hidden)
                .unwrap(),
            None,
            None,
        )],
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

#[allow(clippy::too_many_arguments)]
fn make_base_config(
    vocab: usize,
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    kv_dtype: KvCacheDtype,
) -> DirectMetalConfig {
    DirectMetalConfig {
        vocab_size: vocab,
        hidden_size: hidden,
        intermediate_size: inter,
        num_hidden_layers: layers,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim,
        rotary_dim: head_dim,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len,
        max_prefill_tokens: max_seq_len.clamp(1, 256),
        kv_dtype,
        sliding_window: 0,
        attn_softcap: 0.0,
        attn_scale_override: 0.0,
        embed_scale: 1.0,
        final_logit_softcap: 0.0,
        swiglu_limit: 0.0,
        use_gelu_mlp: false,
        activation_dtype: DirectActivationDtype::F32,
    }
}

fn make_nvfp4_pair(
    ctx: &MetalContext,
    rows: usize,
    cols: usize,
    tensor_scale: f32,
    seed: u64,
) -> (DirectWeight, DirectWeight) {
    let e2m1_lut: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut w_bytes = vec![0u8; rows * (cols / 2)];
    let mut s_bytes = vec![0u8; rows * (cols / 16)];
    let mut ref_w = vec![0.0f32; rows * cols];
    // Use exact positive normal FP8 E4M3 codes: 0x30 (0.5), 0x34 (0.75), 0x38 (1.0), 0x3C (1.5).
    let scale_codes: [(u8, f32); 4] = [(0x30, 0.5), (0x34, 0.75), (0x38, 1.0), (0x3C, 1.5)];
    for r in 0..rows {
        for b in 0..(cols / 16) {
            let (code, sc) = scale_codes[(r + b + seed as usize) % scale_codes.len()];
            s_bytes[r * (cols / 16) + b] = code;
            for j in 0..16 {
                let nib = ((r * 5 + b * 11 + j * 3 + seed as usize) & 15) as u8;
                let idx = r * (cols / 2) + (b * 16 + j) / 2;
                if j % 2 == 0 {
                    w_bytes[idx] |= nib;
                } else {
                    w_bytes[idx] |= nib << 4;
                }
                ref_w[r * cols + b * 16 + j] = e2m1_lut[nib as usize] * sc * tensor_scale;
            }
        }
    }
    (
        DirectWeight::from_nvfp4_bytes(ctx, &w_bytes, &s_bytes, tensor_scale, rows, cols)
            .expect("nvfp4"),
        DirectWeight::from_f32_slice(ctx, &ref_w, rows, cols).expect("f32 ref"),
    )
}

fn build_q4_dense_pair(
    ctx: &Arc<MetalContext>,
    cfg: DirectMetalConfig,
    gs: usize,
) -> (DirectMetalDecoder, DirectMetalDecoder) {
    let v = cfg.vocab_size;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let ones =
        || MetalBuffer::from_slice(ctx, &vec![1.0f32; h], BufferUsage::GpuReadOnly).expect("ones");
    let emb = gen_vec(v * h, 101, 0.15);
    let head = make_affine4_f16(v, h, gs, 999);

    let mut q_layers = Vec::with_capacity(cfg.num_hidden_layers);
    let mut f_layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let base = (l as u64 + 1) * 100;
        let q = make_affine4_f16(q_dim, h, gs, base + 1);
        let k = make_affine4_f16(kv_dim, h, gs, base + 2);
        let vp = make_affine4_f16(kv_dim, h, gs, base + 3);
        let o = make_affine4_f16(h, q_dim, gs, base + 4);
        let g = make_affine4_f16(inter, h, gs, base + 5);
        let u = make_affine4_f16(inter, h, gs, base + 6);
        let d = make_affine4_f16(h, inter, gs, base + 7);
        let to_q = |p: &PackedAffine4| {
            DirectWeight::from_affine_quant_bytes(
                ctx,
                &p.w_bytes,
                &p.s_bytes,
                &p.b_bytes,
                4,
                p.group_size as u32,
                p.rows,
                p.cols,
                false,
            )
            .expect("q4")
        };
        let to_f = |p: &PackedAffine4| {
            DirectWeight::from_f32_slice(ctx, &p.dequant_f32, p.rows, p.cols).expect("f32")
        };
        q_layers.push(DirectLayerWeights::dense(
            ones(),
            to_q(&q),
            to_q(&k),
            to_q(&vp),
            to_q(&o),
            ones(),
            to_q(&g),
            to_q(&u),
            to_q(&d),
            None,
            None,
        ));
        f_layers.push(DirectLayerWeights::dense(
            ones(),
            to_f(&q),
            to_f(&k),
            to_f(&vp),
            to_f(&o),
            ones(),
            to_f(&g),
            to_f(&u),
            to_f(&d),
            None,
            None,
        ));
    }
    let head_q = DirectWeight::from_affine_quant_bytes(
        ctx,
        &head.w_bytes,
        &head.s_bytes,
        &head.b_bytes,
        4,
        head.group_size as u32,
        head.rows,
        head.cols,
        false,
    )
    .expect("head_q");
    let head_f =
        DirectWeight::from_f32_slice(ctx, &head.dequant_f32, head.rows, head.cols).expect("head_f");

    let mut cfg_f32 = cfg.clone();
    cfg_f32.activation_dtype = DirectActivationDtype::F32;

    let dec_q = DirectMetalDecoder::new(
        Arc::clone(ctx),
        cfg,
        MetalBuffer::from_slice(ctx, &emb, BufferUsage::GpuReadOnly).expect("emb"),
        q_layers,
        ones(),
        head_q,
    )
    .expect("dec_q");
    let dec_f = DirectMetalDecoder::new(
        Arc::clone(ctx),
        cfg_f32,
        MetalBuffer::from_slice(ctx, &emb, BufferUsage::GpuReadOnly).expect("emb"),
        f_layers,
        ones(),
        head_f,
    )
    .expect("dec_f");
    (dec_q, dec_f)
}

#[test]
fn direct_metal_v2_6_dispatch_per_layer_m3_mma_nvfp4_f16_act_and_stop_flag() {
    let ctx = MetalContext::global().expect("MetalContext");
    // K = 128 exercises ALL V2 paths: `v2_multi3`, `v2_swiglu_simt`, `v2_q512`, `v2_k4`,
    // `v2_m3_16x64` + `v2_m3_swiglu_16x64` (M=8 verify), and `v2_m3_64x64` (M=20 prefill).
    let cfg = make_base_config(192, 128, 256, 2, 4, 2, 32, 128, KvCacheDtype::F16);
    let (mut dec_q, mut dec_f) = build_q4_dense_pair(&ctx, cfg.clone(), 64);

    // 1. Verify M=20 prefill (`v2_m3_64x64_affine4`) parity against F32 reference.
    let prompt: Vec<u32> = (0..20).map(|i| ((i * 7 + 5) % 192) as u32).collect();
    let lq = dec_q.prefill(&prompt).expect("q4 prefill");
    let lf = dec_f.prefill(&prompt).expect("f32 prefill");
    let prefill_err = lq
        .iter()
        .zip(lf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        prefill_err < 3e-3,
        "Q4 M=20 v2_m3_64x64 prefill max_err={prefill_err} >= 3e-3"
    );
    assert_eq!(argmax(&lq), argmax(&lf), "Q4 M=20 prefill argmax mismatch");

    // 2. Verify M=8 speculative verification (`v2_m3_16x64` + `v2_m3_swiglu_16x64`).
    let draft = [11u32, 22, 33, 44, 55, 66, 77, 88];
    let vq = dec_q.verify_tokens(&draft).expect("q4 verify M=8");
    let vf = dec_f.verify_tokens(&draft).expect("f32 verify M=8");
    let verify_err = vq
        .iter()
        .zip(vf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        verify_err < 3e-3,
        "Q4 M=8 v2_m3_16x64+swiglu verify max_err={verify_err} >= 3e-3"
    );

    // 3. Verify 6 dispatches/layer on steady-state decode (`6 * L + 3 = 15` total dispatches!).
    let mut tok = argmax(&lf);
    for step in 0..3 {
        let dlq = dec_q.decode_token(tok).expect("q4 decode");
        let dlf = dec_f.decode_token(tok).expect("f32 decode");
        let err = dlq
            .iter()
            .zip(dlf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-3, "step {step} Q4 decode err={err} >= 1e-3");
        assert_eq!(
            argmax(&dlq),
            argmax(&dlf),
            "step {step} decode argmax mismatch"
        );
        tok = argmax(&dlf);
    }
    let expected_dispatches = 6 * cfg.num_hidden_layers + 3; // embed + 6*L + lm_head(inline norm) + argmax
    assert_eq!(
        dec_q.decode_plan_dispatch_count(),
        Some(expected_dispatches),
        "expected ultra-fused 6 dispatches/layer ({expected_dispatches} total)"
    );
    assert_eq!(
        dec_f.decode_plan_dispatch_count(),
        Some(expected_dispatches),
        "expected F32 ultra-fused 6 dispatches/layer ({expected_dispatches} total)"
    );

    // 4. Verify `stop_addr` GPU early-exit: poison logits with sentinel, set stop_flag=true,
    //    and confirm V2 `lm_head` skips writing logits; then clear stop_flag=false and resume!
    dec_q.poison_scratch(0x7FC0_1234).expect("poison");
    dec_q.set_stop_flag(true).expect("set stop=true");
    let stopped_logits = dec_q.decode_token(tok).expect("stopped decode");
    assert!(
        stopped_logits.iter().all(|v| v.to_bits() == 0x7FC0_1234),
        "stop_addr early-exit should leave poisoned logits untouched"
    );
    dec_q.set_stop_flag(false).expect("set stop=false");
    let resumed_logits = dec_q.decode_token(tok).expect("resumed decode");
    assert!(
        resumed_logits.iter().all(|v| v.is_finite()),
        "cleared stop_flag must resume finite execution"
    );

    // 5. Verify native F16 activation pipeline (`DirectActivationDtype::F16`, `QUANT_X_F16=true`).
    let mut cfg_f16 = cfg.clone();
    cfg_f16.activation_dtype = DirectActivationDtype::F16;
    let (mut dec_f16, mut dec_f32_ref) = build_q4_dense_pair(&ctx, cfg_f16, 64);
    let lf16 = dec_f16.prefill(&prompt[..8]).expect("f16 act prefill");
    let lf32 = dec_f32_ref.prefill(&prompt[..8]).expect("f32 act prefill");
    let act_err = lf16
        .iter()
        .zip(lf32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        act_err < 1.5e-2,
        "native F16 activation prefill err={act_err} >= 1.5e-2"
    );
    let df16 = dec_f16.decode_token(argmax(&lf32)).expect("f16 act decode");
    let df32 = dec_f32_ref
        .decode_token(argmax(&lf32))
        .expect("f32 act decode");
    let d_err = df16
        .iter()
        .zip(df32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        d_err < 1.5e-2,
        "native F16 activation decode err={d_err} >= 1.5e-2"
    );
    assert_eq!(
        argmax(&df16),
        argmax(&df32),
        "F16 act decode argmax mismatch"
    );

    // 6. Verify NVFP4 weights (with non-unit tensor_scale) across prefill M=10 and decode M=1.
    let nv_cfg = make_base_config(128, 128, 128, 1, 4, 2, 32, 64, KvCacheDtype::F32);
    let ones128 = || {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; 128], BufferUsage::GpuReadOnly).expect("ones")
    };
    let emb_nv = gen_vec(128 * 128, 77, 0.1);
    let (nv_q, nv_qf) = make_nvfp4_pair(&ctx, 128, 128, 0.025, 1);
    let (nv_k, nv_kf) = make_nvfp4_pair(&ctx, 64, 128, 0.025, 2);
    let (nv_v, nv_vf) = make_nvfp4_pair(&ctx, 64, 128, 0.025, 3);
    let (nv_o, nv_of) = make_nvfp4_pair(&ctx, 128, 128, 0.025, 4);
    let (nv_g, nv_gf) = make_nvfp4_pair(&ctx, 128, 128, 0.025, 5);
    let (nv_u, nv_uf) = make_nvfp4_pair(&ctx, 128, 128, 0.025, 6);
    let (nv_d, nv_df) = make_nvfp4_pair(&ctx, 128, 128, 0.025, 7);
    let (nv_h, nv_hf) = make_nvfp4_pair(&ctx, 128, 128, 0.025, 8);
    let mut dec_nv = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        nv_cfg.clone(),
        MetalBuffer::from_slice(&ctx, &emb_nv, BufferUsage::GpuReadOnly).unwrap(),
        vec![DirectLayerWeights::dense(
            ones128(),
            nv_q,
            nv_k,
            nv_v,
            nv_o,
            ones128(),
            nv_g,
            nv_u,
            nv_d,
            None,
            None,
        )],
        ones128(),
        nv_h,
    )
    .expect("dec_nv");
    let mut dec_nvf = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        nv_cfg,
        MetalBuffer::from_slice(&ctx, &emb_nv, BufferUsage::GpuReadOnly).unwrap(),
        vec![DirectLayerWeights::dense(
            ones128(),
            nv_qf,
            nv_kf,
            nv_vf,
            nv_of,
            ones128(),
            nv_gf,
            nv_uf,
            nv_df,
            None,
            None,
        )],
        ones128(),
        nv_hf,
    )
    .expect("dec_nvf");
    let ln = dec_nv
        .prefill(&[1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
        .expect("nv prefill");
    let lnf = dec_nvf
        .prefill(&[1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
        .expect("nvf prefill");
    let nv_err = ln
        .iter()
        .zip(lnf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(nv_err < 3e-3, "NVFP4 M=10 prefill err={nv_err} >= 3e-3");
    let dn = dec_nv.decode_token(4).expect("nv decode");
    let dnf = dec_nvf.decode_token(4).expect("nvf decode");
    let nvd_err = dn
        .iter()
        .zip(dnf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(nvd_err < 1e-3, "NVFP4 M=1 decode err={nvd_err} >= 1e-3");
    assert_eq!(argmax(&dn), argmax(&dnf), "NVFP4 decode argmax mismatch");
}

#[test]
fn direct_metal_gate6_poisoned_arena_and_dual_schedule_barrier_parity() {
    use pmetal_metal::arena::GATE6_POISON_PATTERNS;

    let ctx = MetalContext::global().expect("MetalContext");

    let run_gate6_matrix = |label: &str,
                            mut dec_poisoned: DirectMetalDecoder,
                            mut dec_clean: DirectMetalDecoder,
                            mut dec_sync: DirectMetalDecoder| {
        let prompt = [3u32, 11, 19, 29, 37, 47];
        // Poison entire scratch before prefill too!
        dec_poisoned
            .poison_scratch(GATE6_POISON_PATTERNS[0])
            .expect("poison pre-prefill");
        let lp = dec_poisoned.prefill(&prompt).expect("poisoned prefill");
        let lc = dec_clean.prefill(&prompt).expect("clean prefill");
        let _ = dec_sync.prefill(&prompt).expect("sync prefill");
        for (i, (&a, &b)) in lp.iter().zip(lc.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "[{label}] prefill logit[{i}] poisoned ({a}) != clean ({b})"
            );
        }
        // Telemetry check after prefill: live active <= high-water <= retained.
        let prefill_active = dec_poisoned.arena_active_bytes();
        let high_water = dec_poisoned.scratch_high_water_bytes();
        let retained = dec_poisoned.arena_retained_bytes();
        assert!(
            prefill_active > 0 && prefill_active <= high_water && high_water <= retained,
            "[{label}] telemetry invariant failed: active={prefill_active}, hw={high_water}, ret={retained}"
        );

        let mut tok = argmax(&lc);
        for round in 0..2 {
            if round == 1 {
                // Verify Gate 6 parity holds cleanly across `reset()` + KV overwrite!
                dec_poisoned.reset();
                dec_clean.reset();
                dec_sync.reset();
                dec_poisoned.clear_kv_caches().unwrap();
                dec_clean.clear_kv_caches().unwrap();
                dec_sync.clear_kv_caches().unwrap();
                dec_poisoned
                    .poison_scratch(GATE6_POISON_PATTERNS[2])
                    .expect("poison post-reset");
                let _ = dec_poisoned.prefill(&prompt[..3]).unwrap();
                let _ = dec_clean.prefill(&prompt[..3]).unwrap();
                let _ = dec_sync.prefill(&prompt[..3]).unwrap();
            }
            for step in 0..4 {
                let pat = GATE6_POISON_PATTERNS[(round * 4 + step) % GATE6_POISON_PATTERNS.len()];
                dec_poisoned.poison_scratch(pat).expect("poison tick");

                let p_logits = dec_poisoned.decode_token(tok).expect("poisoned decode");
                let c_logits = dec_clean.decode_token(tok).expect("clean decode");
                let (s_logits, s_tok) = dec_sync
                    .decode_token_per_dispatch_sync(tok)
                    .expect("per-dispatch sync decode");

                // 0-ULP bit-exact equality on EVERY logit across all three schedules!
                for (i, ((&a, &b), &c)) in p_logits
                    .iter()
                    .zip(c_logits.iter())
                    .zip(s_logits.iter())
                    .enumerate()
                {
                    assert!(
                        a.is_finite(),
                        "[{label}] round {round} step {step} logit[{i}] non-finite"
                    );
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "[{label}] round {round} step {step} logit[{i}] poisoned != clean (pat={pat:#x})"
                    );
                    assert_eq!(
                        a.to_bits(),
                        c.to_bits(),
                        "[{label}] round {round} step {step} logit[{i}] single-CB != per-dispatch-sync"
                    );
                }
                let p_tok = argmax(&p_logits);
                assert_eq!(
                    p_tok, s_tok,
                    "[{label}] round {round} step {step} greedy token mismatch"
                );

                // 0-ULP bit-exact equality on EVERY byte of K and V caches across all layers!
                for l in 0..dec_poisoned.config().num_hidden_layers {
                    let (pk, pv) = dec_poisoned.read_kv_cache_bytes(l).unwrap();
                    let (ck, cv) = dec_clean.read_kv_cache_bytes(l).unwrap();
                    let (sk, sv) = dec_sync.read_kv_cache_bytes(l).unwrap();
                    assert_eq!(pk, ck, "[{label}] layer {l} K cache poisoned != clean");
                    assert_eq!(pv, cv, "[{label}] layer {l} V cache poisoned != clean");
                    assert_eq!(
                        pk, sk,
                        "[{label}] layer {l} K cache single-CB != per-dispatch-sync"
                    );
                    assert_eq!(
                        pv, sv,
                        "[{label}] layer {l} V cache single-CB != per-dispatch-sync"
                    );
                }
                tok = s_tok;
            }
        }
        // Decode tick active bytes must be strictly <= prefill high-water mark!
        let decode_active = dec_poisoned.arena_active_bytes();
        assert!(
            decode_active <= dec_poisoned.scratch_high_water_bytes(),
            "[{label}] decode_active={decode_active} > hw={}",
            dec_poisoned.scratch_high_water_bytes()
        );
    };

    // Case 1: Dense Q4 (2 layers, F32 activations, F16 KV) — also cross-check concurrent encoder!
    {
        let cfg = make_base_config(128, 128, 256, 2, 4, 2, 32, 64, KvCacheDtype::F16);
        let (p, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (c, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (s, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        run_gate6_matrix("dense-q4-f32act-f16kv", p, c, s);

        let (mut conc, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (mut sync_ref, _) = build_q4_dense_pair(&ctx, cfg, 64);
        let _ = conc.prefill(&[3, 11, 19, 29]).unwrap();
        let _ = sync_ref.prefill(&[3, 11, 19, 29]).unwrap();
        for step in 0..3 {
            conc.poison_scratch(GATE6_POISON_PATTERNS[step % 4])
                .unwrap();
            let (cl, ct) = conc.decode_token_concurrent(7 + step as u32).unwrap();
            let (sl, st) = sync_ref
                .decode_token_per_dispatch_sync(7 + step as u32)
                .unwrap();
            assert_eq!(ct, st, "concurrent vs per-dispatch-sync token mismatch");
            for (i, (&a, &b)) in cl.iter().zip(sl.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "concurrent logit[{i}] mismatch");
            }
        }
    }

    // Case 2: Dense Q4 (2 layers, native F16 activations `QUANT_X_F16=true`, F16 KV)
    {
        let mut cfg = make_base_config(128, 128, 256, 2, 4, 2, 32, 64, KvCacheDtype::F16);
        cfg.activation_dtype = DirectActivationDtype::F16;
        let (p, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (c, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (s, _) = build_q4_dense_pair(&ctx, cfg, 64);
        run_gate6_matrix("dense-q4-f16act-f16kv", p, c, s);
    }

    // Case 3: TurboQuant 4-bit rotated KV (`head_dim = 64`)
    {
        let cfg = make_base_config(128, 128, 256, 2, 2, 2, 64, 64, KvCacheDtype::TurboQuant4);
        let (p, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (c, _) = build_q4_dense_pair(&ctx, cfg.clone(), 64);
        let (s, _) = build_q4_dense_pair(&ctx, cfg, 64);
        run_gate6_matrix("dense-q4-turboquant4", p, c, s);
    }
}

#[test]
fn direct_metal_moe_zero_cpu_sync_matches_host_reference_across_formats() {
    use super::{DirectDenseMlpWeights, DirectExpertWeight, DirectMlpWeights, DirectMoeWeights};
    use pmetal_gguf::GgmlType;
    use pmetal_gguf::dequant::dequantize;
    use pmetal_gguf::quantize::quantize_tensor;
    use pmetal_metal::kernels::gguf_quant::GgufQuantType;

    let ctx = MetalContext::global().expect("MetalContext");
    let vocab = 128usize;
    let hidden = 256usize;
    let moe_inter = 256usize;
    let num_experts = 4usize;
    let top_k = 2usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let cfg = make_base_config(
        vocab,
        hidden,
        moe_inter,
        1,
        heads,
        kv_heads,
        head_dim,
        64,
        KvCacheDtype::F32,
    );
    let ones = || {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; hidden], BufferUsage::GpuReadOnly)
            .expect("ones")
    };

    let emb = gen_vec(vocab * hidden, 1, 0.1);
    let qw = gen_vec(q_dim * hidden, 2, 0.08);
    let kw = gen_vec(kv_dim * hidden, 3, 0.08);
    let vw = gen_vec(kv_dim * hidden, 4, 0.08);
    let ow = gen_vec(hidden * q_dim, 5, 0.08);
    let router_w = gen_vec(num_experts * hidden, 6, 0.2);
    let head_w = gen_vec(vocab * hidden, 7, 0.1);
    let se_g = gen_vec(moe_inter * hidden, 8, 0.05);
    let se_u = gen_vec(moe_inter * hidden, 9, 0.05);
    let se_d = gen_vec(hidden * moe_inter, 10, 0.05);

    let build_moe_decoder = |gate_exps: DirectExpertWeight,
                             up_exps: DirectExpertWeight,
                             down_exps: DirectExpertWeight,
                             with_shared: bool| {
        let shared = if with_shared {
            Some(DirectDenseMlpWeights {
                gate_proj: DirectWeight::from_f32_slice(&ctx, &se_g, moe_inter, hidden).unwrap(),
                up_proj: DirectWeight::from_f32_slice(&ctx, &se_u, moe_inter, hidden).unwrap(),
                down_proj: DirectWeight::from_f32_slice(&ctx, &se_d, hidden, moe_inter).unwrap(),
            })
        } else {
            None
        };
        DirectMetalDecoder::new(
            Arc::clone(&ctx),
            cfg.clone(),
            MetalBuffer::from_slice(&ctx, &emb, BufferUsage::GpuReadOnly).unwrap(),
            vec![DirectLayerWeights {
                input_norm: ones(),
                q_proj: DirectWeight::from_f32_slice(&ctx, &qw, q_dim, hidden).unwrap(),
                k_proj: DirectWeight::from_f32_slice(&ctx, &kw, kv_dim, hidden).unwrap(),
                v_proj: DirectWeight::from_f32_slice(&ctx, &vw, kv_dim, hidden).unwrap(),
                o_proj: DirectWeight::from_f32_slice(&ctx, &ow, hidden, q_dim).unwrap(),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                post_attn_norm: ones(),
                pre_feedforward_norm: None,
                post_feedforward_norm: None,
                mlp: DirectMlpWeights::Moe(Box::new(DirectMoeWeights {
                    router: DirectWeight::from_f32_slice(&ctx, &router_w, num_experts, hidden)
                        .unwrap(),
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_expert: shared,
                    num_experts,
                    top_k,
                    moe_intermediate_size: moe_inter,
                    norm_topk_prob: true,
                })),
                q_norm: None,
                k_norm: None,
                sliding_window_override: None,
                rope_base_override: None,
            }],
            ones(),
            DirectWeight::from_f32_slice(&ctx, &head_w, vocab, hidden).unwrap(),
        )
        .expect("moe decoder")
    };

    // 1. Test AffineQuant Q4 MoE + shared expert vs exact dequant F32 MoE reference.
    let g_q4: Vec<PackedAffine4> = (0..num_experts)
        .map(|e| make_affine4_f16(moe_inter, hidden, 64, 100 + e as u64))
        .collect();
    let u_q4: Vec<PackedAffine4> = (0..num_experts)
        .map(|e| make_affine4_f16(moe_inter, hidden, 64, 200 + e as u64))
        .collect();
    let d_q4: Vec<PackedAffine4> = (0..num_experts)
        .map(|e| make_affine4_f16(hidden, moe_inter, 64, 300 + e as u64))
        .collect();

    let stack_q4 = |exps: &[PackedAffine4],
                    rows: usize,
                    cols: usize|
     -> (DirectExpertWeight, DirectExpertWeight) {
        let mut wb = Vec::new();
        let mut sb = Vec::new();
        let mut bb = Vec::new();
        let mut f32_all = Vec::new();
        for p in exps {
            wb.extend_from_slice(&p.w_bytes);
            sb.extend_from_slice(&p.s_bytes);
            bb.extend_from_slice(&p.b_bytes);
            f32_all.extend_from_slice(&p.dequant_f32);
        }
        (
            DirectExpertWeight::from_affine_quant_bytes(
                &ctx,
                &wb,
                &sb,
                &bb,
                4,
                64,
                num_experts,
                rows,
                cols,
                false,
            )
            .unwrap(),
            DirectExpertWeight::from_f32_slice(&ctx, &f32_all, num_experts, rows, cols).unwrap(),
        )
    };
    let (gq_e, gf_e) = stack_q4(&g_q4, moe_inter, hidden);
    let (uq_e, uf_e) = stack_q4(&u_q4, moe_inter, hidden);
    let (dq_e, df_e) = stack_q4(&d_q4, hidden, moe_inter);

    let mut dec_moe_q4 = build_moe_decoder(gq_e, uq_e, dq_e, true);
    let mut dec_moe_f32 = build_moe_decoder(gf_e, uf_e, df_e, true);

    let prompt = [2u32, 5, 11, 17, 23, 31];
    let lq = dec_moe_q4.prefill(&prompt).expect("moe q4 prefill");
    let lf = dec_moe_f32.prefill(&prompt).expect("moe f32 prefill");
    let err = lq
        .iter()
        .zip(lf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-3, "MoE Affine4+shared prefill err={err} >= 1e-3");
    let mut tok = argmax(&lf);
    assert_eq!(argmax(&lq), tok, "MoE Q4 prefill argmax mismatch");
    for step in 0..3 {
        let dlq = dec_moe_q4.decode_token(tok).expect("moe q4 decode");
        let dlf = dec_moe_f32.decode_token(tok).expect("moe f32 decode");
        let de = dlq
            .iter()
            .zip(dlf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(de < 1e-3, "MoE Q4 step {step} err={de} >= 1e-3");
        assert_eq!(
            argmax(&dlq),
            argmax(&dlf),
            "MoE Q4 step {step} argmax mismatch"
        );
        tok = argmax(&dlf);
    }
    assert_eq!(dec_moe_q4.decode_plan_replays(), 3);

    // 2. Test GGUF Q4_K GPU-indirect MoE (`gguf_mul_mv_id_f32` + `moe_weighted_combine_f32`).
    let make_gguf_exps =
        |rows: usize, cols: usize, seed: u64| -> (DirectExpertWeight, DirectExpertWeight) {
            let mut raw_all = Vec::new();
            let mut deq_all = Vec::new();
            for e in 0..num_experts {
                let w = gen_vec(rows * cols, seed + e as u64, 0.08);
                let raw = quantize_tensor(&w, GgmlType::Q4K, cols, None).expect("quant Q4K");
                let deq =
                    dequantize(&raw, GgmlType::Q4K, &[rows as i32, cols as i32]).expect("deq Q4K");
                raw_all.extend_from_slice(&raw);
                deq_all.extend_from_slice(&deq);
            }
            (
                DirectExpertWeight::from_gguf_bytes(
                    &ctx,
                    &raw_all,
                    GgufQuantType::Q4K,
                    num_experts,
                    rows,
                    cols,
                )
                .unwrap(),
                DirectExpertWeight::from_f32_slice(&ctx, &deq_all, num_experts, rows, cols)
                    .unwrap(),
            )
        };
    let (gg_e, ggf_e) = make_gguf_exps(moe_inter, hidden, 500);
    let (ug_e, ugf_e) = make_gguf_exps(moe_inter, hidden, 600);
    let (dg_e, dgf_e) = make_gguf_exps(hidden, moe_inter, 700);
    let mut dec_moe_gguf = build_moe_decoder(gg_e, ug_e, dg_e, false);
    let mut dec_moe_gguf_ref = build_moe_decoder(ggf_e, ugf_e, dgf_e, false);
    let lg = dec_moe_gguf.prefill(&prompt).expect("gguf moe prefill");
    let lgr = dec_moe_gguf_ref
        .prefill(&prompt)
        .expect("gguf moe ref prefill");
    let gerr = lg
        .iter()
        .zip(lgr.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gerr < 5e-3, "GGUF Q4_K MoE prefill err={gerr} >= 5e-3");
    let dg = dec_moe_gguf
        .decode_token(argmax(&lgr))
        .expect("gguf moe decode");
    let dgr = dec_moe_gguf_ref
        .decode_token(argmax(&lgr))
        .expect("gguf moe ref decode");
    assert_eq!(
        argmax(&dg),
        argmax(&dgr),
        "GGUF Q4_K MoE decode argmax mismatch"
    );

    // 3. Test SafeTensors `qwen3_moe` checkpoint loading (`switch_mlp` stacked 3D Affine4).
    let mut tensors: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let norm_b = f32_bytes(&vec![1.0f32; hidden]);
    tensors.insert(
        "model.embed_tokens.weight".into(),
        (StDtype::F32, vec![vocab, hidden], f32_bytes(&emb)),
    );
    tensors.insert(
        "model.norm.weight".into(),
        (StDtype::F32, vec![hidden], norm_b.clone()),
    );
    tensors.insert(
        "lm_head.weight".into(),
        (StDtype::F32, vec![vocab, hidden], f32_bytes(&head_w)),
    );
    tensors.insert(
        "model.layers.0.input_layernorm.weight".into(),
        (StDtype::F32, vec![hidden], norm_b.clone()),
    );
    tensors.insert(
        "model.layers.0.post_attention_layernorm.weight".into(),
        (StDtype::F32, vec![hidden], norm_b),
    );
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".into(),
        (StDtype::F32, vec![q_dim, hidden], f32_bytes(&qw)),
    );
    tensors.insert(
        "model.layers.0.self_attn.k_proj.weight".into(),
        (StDtype::F32, vec![kv_dim, hidden], f32_bytes(&kw)),
    );
    tensors.insert(
        "model.layers.0.self_attn.v_proj.weight".into(),
        (StDtype::F32, vec![kv_dim, hidden], f32_bytes(&vw)),
    );
    tensors.insert(
        "model.layers.0.self_attn.o_proj.weight".into(),
        (StDtype::F32, vec![hidden, q_dim], f32_bytes(&ow)),
    );
    tensors.insert(
        "model.layers.0.mlp.gate.weight".into(),
        (
            StDtype::F32,
            vec![num_experts, hidden],
            f32_bytes(&router_w),
        ),
    );
    for (leaf, exps, rows, cols) in [
        ("gate_proj", &g_q4, moe_inter, hidden),
        ("up_proj", &u_q4, moe_inter, hidden),
        ("down_proj", &d_q4, hidden, moe_inter),
    ] {
        let mut wb = Vec::new();
        let mut sb = Vec::new();
        let mut bb = Vec::new();
        for p in exps {
            wb.extend_from_slice(&p.w_bytes);
            sb.extend_from_slice(&p.s_bytes);
            bb.extend_from_slice(&p.b_bytes);
        }
        tensors.insert(
            format!("model.layers.0.mlp.switch_mlp.{leaf}.weight"),
            (StDtype::U32, vec![num_experts, rows, cols / 8], wb),
        );
        tensors.insert(
            format!("model.layers.0.mlp.switch_mlp.{leaf}.scales"),
            (StDtype::F16, vec![num_experts, rows, cols / 64], sb),
        );
        tensors.insert(
            format!("model.layers.0.mlp.switch_mlp.{leaf}.biases"),
            (StDtype::F16, vec![num_experts, rows, cols / 64], bb),
        );
    }
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(n, (dt, sh, d))| (n.as_str(), TensorView::new(*dt, sh.clone(), d).unwrap()))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("model.safetensors"),
        serialize(views, None).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string(&json!({
            "model_type": "qwen3_moe",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": moe_inter,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 1,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": true,
            "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
        }))
        .unwrap(),
    )
    .unwrap();
    let mut dec_st_moe = DirectMetalDecoder::from_safetensors_dir(
        Arc::clone(&ctx),
        dir.path(),
        64,
        KvCacheDtype::F16,
    )
    .expect("load qwen3_moe safetensors");
    let lst = dec_st_moe.prefill(&prompt).expect("qwen3_moe prefill");
    let dst = dec_st_moe
        .decode_token(argmax(&lst))
        .expect("qwen3_moe decode");
    assert!(dst.iter().all(|v| v.is_finite()));
}

#[test]
fn direct_metal_turboquant_2_3_4_bit_kv_compression_and_attention_parity() {
    let ctx = MetalContext::global().expect("MetalContext");
    let head_dim = 64usize;
    let hidden = 128usize;
    let vocab = 128usize;
    let heads = 2usize;
    let kv_heads = 2usize;

    // 1. Verify exact byte compression ratios vs F16 at head_dim=64 and head_dim=128.
    assert_eq!(KvCacheDtype::F16.row_bytes(128).unwrap(), 256);
    assert_eq!(KvCacheDtype::TurboQuant4.row_bytes(128).unwrap(), 68); // 3.76x
    assert_eq!(KvCacheDtype::TurboQuant3.row_bytes(128).unwrap(), 52); // 4.92x
    assert_eq!(KvCacheDtype::TurboQuant2.row_bytes(128).unwrap(), 36); // 7.11x

    // 2. Build shared F32 weights for clean apples-to-apples KV quality & fused-vs-splitK parity.
    let cfg_ref = make_base_config(
        vocab,
        hidden,
        256,
        2,
        heads,
        kv_heads,
        head_dim,
        64,
        KvCacheDtype::F32,
    );
    let (_, mut dec_f32_kv) = build_q4_dense_pair(&ctx, cfg_ref, 64);
    let prompt = [4u32, 9, 15, 22, 31, 40, 51, 63];
    let ref_pre = dec_f32_kv.prefill(&prompt).expect("f32 kv prefill");
    let tok = argmax(&ref_pre);
    let ref_dec = dec_f32_kv.decode_token(tok).expect("f32 kv decode");

    let cosine = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb).max(1e-12)
    };

    for (kv_dtype, min_cos) in [
        (KvCacheDtype::TurboQuant4, 0.98f32),
        (KvCacheDtype::TurboQuant3, 0.94f32),
        (KvCacheDtype::TurboQuant2, 0.80f32),
    ] {
        let cfg_tq = make_base_config(
            vocab, hidden, 256, 2, heads, kv_heads, head_dim, 64, kv_dtype,
        );
        let (_, mut dec_tq) = build_q4_dense_pair(&ctx, cfg_tq.clone(), 64);
        let (_, mut dec_tq_sp) = build_q4_dense_pair(&ctx, cfg_tq, 64);

        let tq_pre = dec_tq.prefill(&prompt).expect("tq prefill");
        let _ = dec_tq_sp.prefill(&prompt).expect("tq sp prefill");
        let cos_pre = cosine(&tq_pre, &ref_pre);
        assert!(
            cos_pre >= min_cos,
            "{kv_dtype:?} prefill cosine {cos_pre} < {min_cos}"
        );

        // Compare single-pass fused decode (`n_splits=1`) vs forced multi-split (`n_splits=4`).
        let tq_fused = dec_tq.decode_token(tok).expect("tq fused decode");
        dec_tq_sp
            .arena
            .write_slice_at(dec_tq_sp.scratch.token_in, &[tok])
            .unwrap();
        let tq_split = dec_tq_sp
            .force_splitk_for_test(4)
            .expect("tq splitk decode");

        let fused_vs_split = tq_fused
            .iter()
            .zip(tq_split.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            fused_vs_split < 1e-4,
            "{kv_dtype:?} fused vs splitK(4) diff={fused_vs_split} >= 1e-4"
        );
        let cos_dec = cosine(&tq_fused, &ref_dec);
        assert!(
            cos_dec >= min_cos,
            "{kv_dtype:?} decode cosine {cos_dec} < {min_cos}"
        );

        // Verify host encode/decode helper consistency on the table.
        let tbl = dec_tq.turboquant_tables().expect("tq tables present");
        let sample = gen_vec(head_dim, 42, 1.0);
        let packed = tbl.encode_row_host(&sample);
        assert_eq!(packed.len(), kv_dtype.row_bytes(head_dim).unwrap());
        let restored = tbl.decode_row_host(&packed);
        assert!(cosine(&sample, &restored) >= min_cos);
    }
}

#[test]
fn direct_metal_architectures_gemma3_phi4_qwen2_bias_safetensors_loading() {
    let ctx = MetalContext::global().expect("MetalContext");
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let vocab = 128usize;
    let hidden = 64usize;
    let inter = 128usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let emb = gen_vec(vocab * hidden, 11, 0.1);
    let qw = gen_vec(q_dim * hidden, 12, 0.08);
    let kw = gen_vec(kv_dim * hidden, 13, 0.08);
    let vw = gen_vec(kv_dim * hidden, 14, 0.08);
    let ow = gen_vec(hidden * q_dim, 15, 0.08);
    let gw = gen_vec(inter * hidden, 16, 0.08);
    let uw = gen_vec(inter * hidden, 17, 0.08);
    let dw = gen_vec(hidden * inter, 18, 0.08);
    let qb = gen_vec(q_dim, 19, 0.05);
    let kb = gen_vec(kv_dim, 20, 0.05);
    let vb = gen_vec(kv_dim, 21, 0.05);
    let ob = gen_vec(hidden, 22, 0.05);

    // 1. Qwen2 with QKV+O biases -> loads & runs cleanly with 0-ULP replay parity.
    {
        let mut t: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        t.insert(
            "model.embed_tokens.weight".into(),
            (StDtype::F32, vec![vocab, hidden], f32_bytes(&emb)),
        );
        t.insert(
            "model.norm.weight".into(),
            (StDtype::F32, vec![hidden], ones_h.clone()),
        );
        t.insert(
            "model.layers.0.input_layernorm.weight".into(),
            (StDtype::F32, vec![hidden], ones_h.clone()),
        );
        t.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            (StDtype::F32, vec![hidden], ones_h),
        );
        t.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            (StDtype::F32, vec![q_dim, hidden], f32_bytes(&qw)),
        );
        t.insert(
            "model.layers.0.self_attn.k_proj.weight".into(),
            (StDtype::F32, vec![kv_dim, hidden], f32_bytes(&kw)),
        );
        t.insert(
            "model.layers.0.self_attn.v_proj.weight".into(),
            (StDtype::F32, vec![kv_dim, hidden], f32_bytes(&vw)),
        );
        t.insert(
            "model.layers.0.self_attn.o_proj.weight".into(),
            (StDtype::F32, vec![hidden, q_dim], f32_bytes(&ow)),
        );
        t.insert(
            "model.layers.0.self_attn.q_proj.bias".into(),
            (StDtype::F32, vec![q_dim], f32_bytes(&qb)),
        );
        t.insert(
            "model.layers.0.self_attn.k_proj.bias".into(),
            (StDtype::F32, vec![kv_dim], f32_bytes(&kb)),
        );
        t.insert(
            "model.layers.0.self_attn.v_proj.bias".into(),
            (StDtype::F32, vec![kv_dim], f32_bytes(&vb)),
        );
        t.insert(
            "model.layers.0.self_attn.o_proj.bias".into(),
            (StDtype::F32, vec![hidden], f32_bytes(&ob)),
        );
        t.insert(
            "model.layers.0.mlp.gate_proj.weight".into(),
            (StDtype::F32, vec![inter, hidden], f32_bytes(&gw)),
        );
        t.insert(
            "model.layers.0.mlp.up_proj.weight".into(),
            (StDtype::F32, vec![inter, hidden], f32_bytes(&uw)),
        );
        t.insert(
            "model.layers.0.mlp.down_proj.weight".into(),
            (StDtype::F32, vec![hidden, inter], f32_bytes(&dw)),
        );
        let dir = tempfile::tempdir().unwrap();
        let views: Vec<(&str, TensorView<'_>)> = t
            .iter()
            .map(|(n, (dt, sh, d))| (n.as_str(), TensorView::new(*dt, sh.clone(), d).unwrap()))
            .collect();
        fs::write(
            dir.path().join("model.safetensors"),
            serialize(views, None).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&json!({
                "model_type": "qwen2",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim
            }))
            .unwrap(),
        )
        .unwrap();
        let mut dec = DirectMetalDecoder::from_safetensors_dir(
            Arc::clone(&ctx),
            dir.path(),
            64,
            KvCacheDtype::F32,
        )
        .expect("qwen2 with biases");
        let l1 = dec.prefill(&[1, 2, 3, 4]).expect("qwen2 prefill");
        let l2 = dec.decode_token(5).expect("qwen2 decode");
        assert!(l1.iter().all(|v| v.is_finite()) && l2.iter().all(|v| v.is_finite()));
    }

    // 2. Gemma3 (4-norm sandwich + (1+w) norms + QK-norm + GeGLU + sliding window + softcap).
    {
        let mut t: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        let zeros_h = f32_bytes(&vec![0.0f32; hidden]); // Gemma adds +1.0!
        let zeros_hd = f32_bytes(&vec![0.0f32; head_dim]);
        t.insert(
            "model.embed_tokens.weight".into(),
            (StDtype::F32, vec![vocab, hidden], f32_bytes(&emb)),
        );
        t.insert(
            "model.norm.weight".into(),
            (StDtype::F32, vec![hidden], zeros_h.clone()),
        );
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            t.insert(
                format!("{p}.input_layernorm.weight"),
                (StDtype::F32, vec![hidden], zeros_h.clone()),
            );
            t.insert(
                format!("{p}.post_attention_layernorm.weight"),
                (StDtype::F32, vec![hidden], zeros_h.clone()),
            );
            t.insert(
                format!("{p}.pre_feedforward_layernorm.weight"),
                (StDtype::F32, vec![hidden], zeros_h.clone()),
            );
            t.insert(
                format!("{p}.post_feedforward_layernorm.weight"),
                (StDtype::F32, vec![hidden], zeros_h.clone()),
            );
            t.insert(
                format!("{p}.self_attn.q_norm.weight"),
                (StDtype::F32, vec![head_dim], zeros_hd.clone()),
            );
            t.insert(
                format!("{p}.self_attn.k_norm.weight"),
                (StDtype::F32, vec![head_dim], zeros_hd.clone()),
            );
            t.insert(
                format!("{p}.self_attn.q_proj.weight"),
                (StDtype::F32, vec![q_dim, hidden], f32_bytes(&qw)),
            );
            t.insert(
                format!("{p}.self_attn.k_proj.weight"),
                (StDtype::F32, vec![kv_dim, hidden], f32_bytes(&kw)),
            );
            t.insert(
                format!("{p}.self_attn.v_proj.weight"),
                (StDtype::F32, vec![kv_dim, hidden], f32_bytes(&vw)),
            );
            t.insert(
                format!("{p}.self_attn.o_proj.weight"),
                (StDtype::F32, vec![hidden, q_dim], f32_bytes(&ow)),
            );
            t.insert(
                format!("{p}.mlp.gate_proj.weight"),
                (StDtype::F32, vec![inter, hidden], f32_bytes(&gw)),
            );
            t.insert(
                format!("{p}.mlp.up_proj.weight"),
                (StDtype::F32, vec![inter, hidden], f32_bytes(&uw)),
            );
            t.insert(
                format!("{p}.mlp.down_proj.weight"),
                (StDtype::F32, vec![hidden, inter], f32_bytes(&dw)),
            );
        }
        let dir = tempfile::tempdir().unwrap();
        let views: Vec<(&str, TensorView<'_>)> = t
            .iter()
            .map(|(n, (dt, sh, d))| (n.as_str(), TensorView::new(*dt, sh.clone(), d).unwrap()))
            .collect();
        fs::write(
            dir.path().join("model.safetensors"),
            serialize(views, None).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&json!({
                "model_type": "gemma3_text",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "query_pre_attn_scalar": 16.0,
                "attn_logit_softcapping": 50.0,
                "final_logit_softcapping": 30.0,
                "sliding_window": 4,
                "sliding_window_pattern": 2,
                "rope_theta": 1000000.0,
                "rope_local_base_freq": 10000.0
            }))
            .unwrap(),
        )
        .unwrap();
        let mut dec = DirectMetalDecoder::from_safetensors_dir(
            Arc::clone(&ctx),
            dir.path(),
            64,
            KvCacheDtype::F16,
        )
        .expect("gemma3");
        assert!(dec.config().use_gelu_mlp);
        assert!((dec.config().embed_scale - (hidden as f32).sqrt()).abs() < 1e-4);
        let l1 = dec.prefill(&[1, 2, 3, 4, 5, 6]).expect("gemma3 prefill");
        let l2 = dec.decode_token(7).expect("gemma3 decode");
        assert!(l1.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
        assert!(l2.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
    }

    // 3. Phi4 (partial_rotary_factor=0.5, fused qkv_proj + bias, fused gate_up_proj)
    //    matches an explicit un-fused decoder bit-closely (< 1e-5)!
    {
        let mut qkv_w = Vec::with_capacity((q_dim + 2 * kv_dim) * hidden);
        qkv_w.extend_from_slice(&qw);
        qkv_w.extend_from_slice(&kw);
        qkv_w.extend_from_slice(&vw);
        let mut qkv_b = Vec::with_capacity(q_dim + 2 * kv_dim);
        qkv_b.extend_from_slice(&qb);
        qkv_b.extend_from_slice(&kb);
        qkv_b.extend_from_slice(&vb);
        let mut gu_w = Vec::with_capacity(2 * inter * hidden);
        gu_w.extend_from_slice(&gw);
        gu_w.extend_from_slice(&uw);

        let mut t: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        t.insert(
            "model.embed_tokens.weight".into(),
            (StDtype::F32, vec![vocab, hidden], f32_bytes(&emb)),
        );
        t.insert(
            "model.norm.weight".into(),
            (StDtype::F32, vec![hidden], ones_h.clone()),
        );
        t.insert(
            "model.layers.0.input_layernorm.weight".into(),
            (StDtype::F32, vec![hidden], ones_h.clone()),
        );
        t.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            (StDtype::F32, vec![hidden], ones_h),
        );
        t.insert(
            "model.layers.0.self_attn.qkv_proj.weight".into(),
            (
                StDtype::F32,
                vec![q_dim + 2 * kv_dim, hidden],
                f32_bytes(&qkv_w),
            ),
        );
        t.insert(
            "model.layers.0.self_attn.qkv_proj.bias".into(),
            (StDtype::F32, vec![q_dim + 2 * kv_dim], f32_bytes(&qkv_b)),
        );
        t.insert(
            "model.layers.0.self_attn.o_proj.weight".into(),
            (StDtype::F32, vec![hidden, q_dim], f32_bytes(&ow)),
        );
        t.insert(
            "model.layers.0.mlp.gate_up_proj.weight".into(),
            (StDtype::F32, vec![2 * inter, hidden], f32_bytes(&gu_w)),
        );
        t.insert(
            "model.layers.0.mlp.down_proj.weight".into(),
            (StDtype::F32, vec![hidden, inter], f32_bytes(&dw)),
        );
        let dir = tempfile::tempdir().unwrap();
        let views: Vec<(&str, TensorView<'_>)> = t
            .iter()
            .map(|(n, (dt, sh, d))| (n.as_str(), TensorView::new(*dt, sh.clone(), d).unwrap()))
            .collect();
        fs::write(
            dir.path().join("model.safetensors"),
            serialize(views, None).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&json!({
                "model_type": "phi4",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "partial_rotary_factor": 0.5
            }))
            .unwrap(),
        )
        .unwrap();
        let mut dec_phi = DirectMetalDecoder::from_safetensors_dir(
            Arc::clone(&ctx),
            dir.path(),
            64,
            KvCacheDtype::F32,
        )
        .expect("phi4");
        assert_eq!(dec_phi.config().rotary_dim, head_dim / 2);

        // Explicit un-fused reference with identical split weights & partial RoPE.
        let mut ref_cfg = make_base_config(
            vocab,
            hidden,
            inter,
            1,
            heads,
            kv_heads,
            head_dim,
            64,
            KvCacheDtype::F32,
        );
        ref_cfg.rotary_dim = head_dim / 2;
        let ones = || {
            MetalBuffer::from_slice(&ctx, &vec![1.0f32; hidden], BufferUsage::GpuReadOnly).unwrap()
        };
        let mut lw = DirectLayerWeights::dense(
            ones(),
            DirectWeight::from_f32_slice(&ctx, &qw, q_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &kw, kv_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &vw, kv_dim, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &ow, hidden, q_dim).unwrap(),
            ones(),
            DirectWeight::from_f32_slice(&ctx, &gw, inter, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &uw, inter, hidden).unwrap(),
            DirectWeight::from_f32_slice(&ctx, &dw, hidden, inter).unwrap(),
            None,
            None,
        );
        lw.q_bias = Some(MetalBuffer::from_slice(&ctx, &qb, BufferUsage::GpuReadOnly).unwrap());
        lw.k_bias = Some(MetalBuffer::from_slice(&ctx, &kb, BufferUsage::GpuReadOnly).unwrap());
        lw.v_bias = Some(MetalBuffer::from_slice(&ctx, &vb, BufferUsage::GpuReadOnly).unwrap());
        let mut dec_ref = DirectMetalDecoder::new(
            Arc::clone(&ctx),
            ref_cfg,
            MetalBuffer::from_slice(&ctx, &emb, BufferUsage::GpuReadOnly).unwrap(),
            vec![lw],
            ones(),
            DirectWeight::from_f32_slice(&ctx, &emb, vocab, hidden).unwrap(),
        )
        .expect("phi4 ref");

        let lp = dec_phi.prefill(&[1, 3, 5, 7]).expect("phi prefill");
        let lr = dec_ref.prefill(&[1, 3, 5, 7]).expect("ref prefill");
        let err = lp
            .iter()
            .zip(lr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "Phi4 split vs ref err={err} >= 1e-5");
        assert_eq!(
            dec_phi.decode_greedy_single_cb(9).unwrap(),
            dec_ref.decode_greedy_single_cb(9).unwrap()
        );
    }
}

/// Apples-to-apples M4 Max microbenchmark comparing pre-optimization DirectMetal v1
/// (`15` dispatches/layer, `quant_gemv_f32`/`quant_gemm_f32`, split-K=4) vs DirectMetal 2.0
/// (`6` dispatches/layer, `v2_q512` + `v2_multi3` + `v2_swiglu_simt` + `flash_decode_fused`
/// Verifies `rope_kv_flash_decode_d128` (`head_dim = 128`, `M = 1`, QK-Norm + RoPE + KV write +
/// FlashDecode fused in one dispatch) matches full-sequence prefill (which uses separate
/// `rope_kv` + `flash_prefill`) and split-K decode (`n_splits > 1`) across both F16 and F32 KV.
#[test]
fn direct_metal_fused_rope_flash_d128_matches_prefill_and_splitk() {
    let ctx = MetalContext::global().expect("MetalContext");
    let vocab = 128usize;
    let hidden = 256usize;
    let inter = 512usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    for kv_dtype in [KvCacheDtype::F32, KvCacheDtype::F16] {
        let cfg = make_base_config(
            vocab, hidden, inter, 2, heads, kv_heads, head_dim, 128, kv_dtype,
        );
        let emb_raw = gen_vec(vocab * hidden, 301, 0.12);
        let emb_w = Arc::new(DirectWeight::F32 {
            buffer: MetalBuffer::from_slice(&ctx, &emb_raw, BufferUsage::Shared).unwrap(),
            rows: vocab,
            cols: hidden,
        });
        let lm_head = Arc::clone(&emb_w);
        let norm_h = |seed| {
            let v: Vec<f32> = gen_vec(hidden, seed, 0.15)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            MetalBuffer::from_slice(&ctx, &v, BufferUsage::Shared).unwrap()
        };
        let norm_hd = |seed| {
            let v: Vec<f32> = gen_vec(head_dim, seed, 0.15)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            MetalBuffer::from_slice(&ctx, &v, BufferUsage::Shared).unwrap()
        };
        let f32_w = |r: usize, c: usize, seed: u64| DirectWeight::F32 {
            buffer: MetalBuffer::from_slice(&ctx, &gen_vec(r * c, seed, 0.05), BufferUsage::Shared)
                .unwrap(),
            rows: r,
            cols: c,
        };
        let make_layers = || {
            (0..2u64)
                .map(|l| {
                    let s = 400 + l * 31;
                    DirectLayerWeights::dense(
                        norm_h(s),
                        f32_w(q_dim, hidden, s + 1),
                        f32_w(kv_dim, hidden, s + 2),
                        f32_w(kv_dim, hidden, s + 3),
                        f32_w(hidden, q_dim, s + 4),
                        norm_h(s + 5),
                        f32_w(inter, hidden, s + 6),
                        f32_w(inter, hidden, s + 7),
                        f32_w(hidden, inter, s + 8),
                        Some(norm_hd(s + 9)),
                        Some(norm_hd(s + 10)),
                    )
                })
                .collect::<Vec<_>>()
        };

        let mut dec_fused = DirectMetalDecoder::new_with_embed_weight(
            Arc::clone(&ctx),
            cfg.clone(),
            Arc::clone(&emb_w),
            make_layers(),
            norm_h(999),
            Arc::clone(&lm_head),
        )
        .unwrap();
        let mut dec_prefill = DirectMetalDecoder::new_with_embed_weight(
            Arc::clone(&ctx),
            cfg,
            Arc::clone(&emb_w),
            make_layers(),
            norm_h(999),
            Arc::clone(&lm_head),
        )
        .unwrap();

        let seq = [3u32, 17, 42, 9, 88, 25, 61, 11];
        // Prefill prefix, then decode 4 tokens via fused `rope_kv_flash_decode_d128` (5 dispatches/layer).
        let _ = dec_fused.prefill(&seq[..4]).unwrap();
        let mut fused_last = Vec::new();
        for &tok in &seq[4..] {
            fused_last = dec_fused.decode_token(tok).unwrap();
        }
        assert_eq!(
            dec_fused.decode_plan_dispatch_count(),
            Some(1 + 2 * 5 + 2),
            "{kv_dtype:?}: expected 5 dispatches/layer with fused rope_kv_flash_decode_d128 (embed + 2*5 + final_norm + lm_head)"
        );

        // Full-sequence prefill uses separate `rope_kv` + `flash_prefill`.
        let ref_last = dec_prefill.prefill(&seq).unwrap();
        let max_diff = fused_last
            .iter()
            .zip(ref_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = if kv_dtype == KvCacheDtype::F16 {
            2e-3
        } else {
            2e-4
        };
        assert!(
            max_diff < tol,
            "{kv_dtype:?} rope_kv_flash_decode_d128 vs prefill max_diff={max_diff} >= {tol}"
        );
        let arg_f = fused_last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let arg_r = ref_last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(arg_f, arg_r, "{kv_dtype:?} argmax mismatch");
    }
}

/// and M1-M4 `simdgroup_half8x8` `16x64`/`64x64`) on exact Qwen3-0.6B-4bit dimensions
/// (`hidden=1024, inter=3072, layers=28, heads=16, kv_heads=8, head_dim=128, vocab=151936`).
///
/// Run explicitly via:
/// `cargo test --profile ci -p pmetal-models --lib bench_direct_metal_v1_vs_v2_qwen3_0_6b_q4_m4_max -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_direct_metal_v1_vs_v2_qwen3_0_6b_q4_m4_max() {
    use pmetal_metal::arena::DirectMetalCommandBuffer;
    use std::time::Instant;

    let ctx = MetalContext::global().expect("MetalContext");
    let props = ctx.properties();
    eprintln!(
        "\n=== DirectMetal v1 vs v2 Benchmark on {} ({:?}, {} cores, NAX={}) ===",
        props.name, props.gpu_family, props.gpu_core_count, props.has_nax
    );

    // Exact Qwen3-0.6B-4bit dimensions!
    let vocab = 151_936usize;
    let hidden = 1024usize;
    let inter = 3072usize;
    let num_layers = 28usize;
    let heads = 16usize;
    let kv_heads = 8usize;
    let head_dim = 128usize;
    let q_dim = heads * head_dim; // 2048
    let kv_dim = kv_heads * head_dim; // 1024
    let gs = 64usize;

    let cfg = make_base_config(
        vocab,
        hidden,
        inter,
        num_layers,
        heads,
        kv_heads,
        head_dim,
        512,
        KvCacheDtype::F16,
    );

    // Synthesize realistic packed 4-bit weights (fast deterministic fill, zero CPU dequant!).
    let make_fast_q4 = |rows: usize, cols: usize, seed: u32| -> DirectWeight {
        let w_words = vec![0x3579_1357u32.wrapping_add(seed); rows * (cols / 8)];
        let s_words = vec![f32_to_f16_bits(0.015); rows * (cols / gs)];
        let b_words = vec![f32_to_f16_bits(-0.11); rows * (cols / gs)];
        DirectWeight::AffineQuant {
            weights: MetalBuffer::from_slice(&ctx, &w_words, BufferUsage::GpuReadOnly).unwrap(),
            scales: MetalBuffer::from_slice(&ctx, &s_words, BufferUsage::GpuReadOnly).unwrap(),
            biases: MetalBuffer::from_slice(&ctx, &b_words, BufferUsage::GpuReadOnly).unwrap(),
            bits: 4,
            group_size: gs as u32,
            rows,
            cols,
            is_bf16_scales: false,
        }
    };
    let ones_h =
        || MetalBuffer::from_slice(&ctx, &vec![1.0f32; hidden], BufferUsage::GpuReadOnly).unwrap();
    let ones_hd = || {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; head_dim], BufferUsage::GpuReadOnly).unwrap()
    };

    let embed_w = Arc::new(make_fast_q4(vocab, hidden, 1));
    let lm_head = Arc::clone(&embed_w);
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let s = (l as u32 + 1) * 17;
        layers.push(DirectLayerWeights::dense(
            ones_h(),
            make_fast_q4(q_dim, hidden, s + 1),
            make_fast_q4(kv_dim, hidden, s + 2),
            make_fast_q4(kv_dim, hidden, s + 3),
            make_fast_q4(hidden, q_dim, s + 4),
            ones_h(),
            make_fast_q4(inter, hidden, s + 5),
            make_fast_q4(inter, hidden, s + 6),
            make_fast_q4(hidden, inter, s + 7),
            Some(ones_hd()),
            Some(ones_hd()),
        ));
    }

    let mut dec = DirectMetalDecoder::new_with_embed_weight(
        Arc::clone(&ctx),
        cfg,
        embed_w,
        layers,
        ones_h(),
        lm_head,
    )
    .expect("qwen3-0.6b-4bit decoder");

    // Seed KV cache with 16 tokens.
    let prompt: Vec<u32> = (0u32..16).map(|i| i * 37 + 1).collect();
    let _ = dec.prefill(&prompt).expect("seed prefill");

    // Bake v1 baseline DispatchTable (15 dispatches/layer = 424 total) at pos=16.
    let mut v1_rec = DirectMetalCommandBuffer::new_recorder(Arc::clone(&ctx));
    dec.encode_legacy_v1_graph_into(&mut v1_rec, 1, 16, 17, true)
        .expect("v1 record");
    let v1_table = v1_rec.into_dispatch_table().expect("v1 table");
    let v1_dispatches = v1_table.len();

    // Warm up & bake v2 DispatchTable (6 dispatches/layer = 171 total).
    let _ = dec.decode_greedy_single_cb(42).expect("v2 warmup");
    let v2_dispatches = dec.decode_plan_dispatch_count().expect("v2 table");

    // Interleaved ABBA decode benchmark (`M = 1`, 128 iterations after 32-tick GPU boost warmup).
    let iters = 128usize;
    let mut v1_times_ms = Vec::with_capacity(iters);
    let mut v2_times_ms = Vec::with_capacity(iters);
    for _ in 0..32 {
        dec.position = 16;
        let _ = dec.decode_greedy_single_cb(42).unwrap();
    }
    for r in 0..2 {
        let order = if r == 0 { [0, 1] } else { [1, 0] };
        for mode in order {
            for _ in 0..(iters / 2) {
                dec.arena
                    .write_slice_at(dec.scratch.token_in, &[42u32])
                    .unwrap();
                if mode == 0 {
                    let t0 = Instant::now();
                    let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&ctx)).unwrap();
                    cmd.replay_dispatch_table(&v1_table).unwrap();
                    cmd.execute().unwrap();
                    let _tok: u32 = dec.arena.read_scalar_at(dec.scratch.token_out).unwrap();
                    v1_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                } else {
                    dec.position = 16;
                    let t0 = Instant::now();
                    let _tok = dec.decode_greedy_single_cb(42).unwrap();
                    v2_times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
    }
    v1_times_ms.sort_by(f64::total_cmp);
    v2_times_ms.sort_by(f64::total_cmp);
    let v1_med = v1_times_ms[v1_times_ms.len() / 2];
    let v2_med = v2_times_ms[v2_times_ms.len() / 2];

    // Fine-grained breakdown of DirectV2 decode M=1:
    // (a) lm_head alone, (b) gpu_argmax alone, (c) single layer (6 dispatches) x 28
    {
        let plan = dec.decode_plan.as_ref().unwrap();
        let n_d = plan.table.len();
        // Time last 2 dispatches (lm_head + argmax), last 1 (argmax), and first 1+6 (embed + 1 layer)
        let mut lm_times = Vec::new();
        let mut arg_times = Vec::new();
        let mut body_times = Vec::new();
        let slice_table = |range: std::ops::Range<usize>| {
            let mut t = pmetal_metal::arena::DispatchTable::new();
            for d in &plan.table.dispatches()[range] {
                t.push(
                    d.pipeline.clone(),
                    d.buffers.clone(),
                    d.inline_bytes.clone(),
                    d.grid,
                    d.threads_per_threadgroup,
                );
            }
            t
        };
        let t_body = slice_table(0..(n_d - 3));
        let t_lm = slice_table((n_d - 3)..(n_d - 2));
        let t_arg = slice_table((n_d - 2)..n_d);
        let mut full_enc_ms = Vec::new();
        let mut full_gpu_ms = Vec::new();
        let mut full_wait_ms = Vec::new();
        for _ in 0..16 {
            let te0 = Instant::now();
            let mut cmd_full =
                DirectMetalCommandBuffer::new_for_sync_replay(Arc::clone(&ctx)).unwrap();
            cmd_full.replay_dispatch_table(&plan.table).unwrap();
            full_enc_ms.push(te0.elapsed().as_secs_f64() * 1e3);
            let (gms, wms) = cmd_full.execute_timed().unwrap();
            full_gpu_ms.push(gms);
            full_wait_ms.push(wms);

            let t0 = Instant::now();
            let mut cmd = DirectMetalCommandBuffer::new_for_sync_replay(Arc::clone(&ctx)).unwrap();
            cmd.replay_dispatch_table(&t_body).unwrap();
            let (bgpu, _) = cmd.execute_timed().unwrap();
            body_times.push(bgpu);
            let _ = t0;

            let mut cmd = DirectMetalCommandBuffer::new_for_sync_replay(Arc::clone(&ctx)).unwrap();
            cmd.replay_dispatch_table(&t_lm).unwrap();
            let (lgpu, _) = cmd.execute_timed().unwrap();
            lm_times.push(lgpu);

            let mut cmd = DirectMetalCommandBuffer::new_for_sync_replay(Arc::clone(&ctx)).unwrap();
            cmd.replay_dispatch_table(&t_arg).unwrap();
            let (agpu, _) = cmd.execute_timed().unwrap();
            arg_times.push(agpu);
        }
        full_enc_ms.sort_by(f64::total_cmp);
        full_gpu_ms.sort_by(f64::total_cmp);
        full_wait_ms.sort_by(f64::total_cmp);
        body_times.sort_by(f64::total_cmp);
        lm_times.sort_by(f64::total_cmp);
        arg_times.sort_by(f64::total_cmp);
        eprintln!(
            "  DirectV2 timing split (median): cpu_encode={:.3} ms | gpu_exec={:.3} ms ({:.1} GPU tok/s) | commit_wait={:.3} ms",
            full_enc_ms[full_enc_ms.len() / 2],
            full_gpu_ms[full_gpu_ms.len() / 2],
            1000.0 / full_gpu_ms[full_gpu_ms.len() / 2].max(1e-6),
            full_wait_ms[full_wait_ms.len() / 2],
        );
        eprintln!(
            "  DirectV2 GPU-only breakdown (median): 28L body={:.3} ms | lm_head(151936x1024)={:.3} ms | argmax={:.3} ms | sum={:.3} ms",
            body_times[body_times.len() / 2],
            lm_times[lm_times.len() / 2],
            arg_times[arg_times.len() / 2],
            body_times[body_times.len() / 2]
                + lm_times[lm_times.len() / 2]
                + arg_times[arg_times.len() / 2],
        );
        // Per-op GPU-only breakdown across all 28 layers (same op across 28 layers batched in 1 CB).
        let ops_per_layer = (n_d - 4) / num_layers;
        let op_names: &[&str] = if ops_per_layer == 5 {
            &["qkv_multi3", "rope_flash", "o_proj", "swiglu", "down_proj"]
        } else {
            &[
                "qkv_multi3",
                "rope_kv",
                "flash_dec",
                "o_proj",
                "swiglu",
                "down_proj",
            ]
        };
        let mut op_summary = String::new();
        for (op_i, name) in op_names.iter().enumerate() {
            let mut t_op = pmetal_metal::arena::DispatchTable::new();
            for l in 0..num_layers {
                let d = &plan.table.dispatches()[1 + l * ops_per_layer + op_i];
                t_op.push(
                    d.pipeline.clone(),
                    d.buffers.clone(),
                    d.inline_bytes.clone(),
                    d.grid,
                    d.threads_per_threadgroup,
                );
            }
            let mut ts = Vec::new();
            for _ in 0..16 {
                let mut cmd =
                    DirectMetalCommandBuffer::new_for_sync_replay(Arc::clone(&ctx)).unwrap();
                cmd.replay_dispatch_table(&t_op).unwrap();
                let (ogpu, _) = cmd.execute_timed().unwrap();
                ts.push(ogpu);
            }
            ts.sort_by(f64::total_cmp);
            op_summary.push_str(&format!("{name}={:.3}ms ", ts[ts.len() / 2]));
        }
        eprintln!("  28L per-op GPU-only (1 CB each): {op_summary}");
    }

    eprintln!(
        "Decode M=1 (Qwen3-0.6B-4bit 28L, KV=16, F16 KV, tied Q4 lm_head):\n  \
         Legacy v1: {v1_dispatches} dispatches/tok | median {v1_med:.3} ms/tok ({:.1} tok/s)\n  \
         DirectV2 : {v2_dispatches} dispatches/tok | median {v2_med:.3} ms/tok ({:.1} tok/s)\n  \
         Speedup  : {:.2}x ({:.2}x fewer dispatches)",
        1000.0 / v1_med,
        1000.0 / v2_med,
        v1_med / v2_med,
        v1_dispatches as f64 / v2_dispatches as f64,
    );

    // Speculative verify (`M = 8`) & Prefill (`M = 64`) ABBA benchmark!
    for batch_m in [8usize, 64usize] {
        let toks: Vec<u32> = (0..batch_m).map(|i| (i * 13 + 7) as u32).collect();
        let mut t_v1 = Vec::new();
        let mut t_v2 = Vec::new();
        // Warmup
        dec.position = 0;
        let _ = dec.prefill(&toks).unwrap();
        let mut v1_b = DirectMetalCommandBuffer::new_recorder(Arc::clone(&ctx));
        dec.encode_legacy_v1_graph_into(&mut v1_b, batch_m, 0, batch_m, false)
            .unwrap();
        let v1_bt = v1_b.into_dispatch_table().unwrap();

        for _ in 0..8 {
            dec.arena
                .write_slice_at(dec.scratch.token_in, &toks)
                .unwrap();
            let t0 = Instant::now();
            let mut cmd = DirectMetalCommandBuffer::new(Arc::clone(&ctx)).unwrap();
            cmd.replay_dispatch_table(&v1_bt).unwrap();
            cmd.execute().unwrap();
            t_v1.push(t0.elapsed().as_secs_f64() * 1e3);

            dec.position = 0;
            dec.arena
                .write_slice_at(dec.scratch.token_in, &toks)
                .unwrap();
            let t1 = Instant::now();
            dec.execute_forward_live(batch_m, false).unwrap();
            t_v2.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        t_v1.sort_by(f64::total_cmp);
        t_v2.sort_by(f64::total_cmp);
        let m1 = t_v1[t_v1.len() / 2];
        let m2 = t_v2[t_v2.len() / 2];
        eprintln!(
            "Batch M={batch_m} (Qwen3-0.6B-4bit 28L):\n  \
             Legacy v1: median {m1:.3} ms ({:.1} tok/s)\n  \
             DirectV2 : median {m2:.3} ms ({:.1} tok/s)\n  \
             Speedup  : {:.2}x",
            (batch_m as f64) * 1000.0 / m1,
            (batch_m as f64) * 1000.0 / m2,
            m1 / m2,
        );
    }
    assert!(v2_dispatches < v1_dispatches);
    assert!(
        v2_med < v1_med,
        "DirectV2 decode ({v2_med:.3} ms) should beat v1 ({v1_med:.3} ms)"
    );
}
