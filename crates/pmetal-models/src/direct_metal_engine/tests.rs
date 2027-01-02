//! Unit and parity tests for [`DirectMetalDecoder`].

use std::sync::Arc;

use pmetal_metal::buffer::{BufferUsage, MetalBuffer};
use pmetal_metal::context::MetalContext;
use pmetal_metal::kernels::direct_llm::{DirectActivationDtype, KvCacheDtype};

use super::{DirectLayerWeights, DirectMetalConfig, DirectMetalDecoder, DirectWeight};
use crate::architectures::llama::{LlamaConfig, LlamaForCausalLM};
use crate::gguf_metal_linear::GgufMetalLinear;
use pmetal_runtime::compat::{Array, Dtype};

fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
            if val > bv { (i, val) } else { (bi, bv) }
        })
        .0 as u32
}

#[test]
fn direct_metal_decoder_matches_mlx_llama_logits_and_greedy_tokens() {
    let ctx = MetalContext::global().expect("MetalContext");
    let cfg = LlamaConfig {
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(16),
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        tie_word_embeddings: true,
        ..Default::default()
    };
    let mut mlx_model = LlamaForCausalLM::new(cfg.clone()).expect("LlamaForCausalLM::new");
    let mut direct = DirectMetalDecoder::from_llama_for_causal_lm(
        Arc::clone(&ctx),
        &mlx_model,
        64,
        KvCacheDtype::F32,
    )
    .expect("DirectMetalDecoder::from_llama_for_causal_lm");

    // 1. Prefill parity across 6 prompt tokens
    let prompt = [3u32, 17, 42, 7, 99, 12];
    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let mut mlx_cache = mlx_model.create_cache(64);
    let inp = Array::from_slice(&prompt_i32, &[1, prompt.len() as i32]);
    let mlx_logits = mlx_model
        .forward_with_cache(&inp, None, Some(&mut mlx_cache))
        .expect("mlx prefill");
    mlx_logits.eval();
    let mut mlx_f32 = mlx_logits.as_dtype(Dtype::Float32.as_i32());
    mlx_f32.eval();
    let v = cfg.vocab_size as usize;
    let all_mlx = mlx_f32.to_f32_vec(prompt.len() * v).expect("mlx vec");
    let mlx_last = &all_mlx[(prompt.len() - 1) * v..prompt.len() * v];

    let dm_last = direct.prefill(&prompt).expect("direct prefill");
    let max_err_prefill = dm_last
        .iter()
        .zip(mlx_last.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err_prefill < 5e-3,
        "prefill max logit diff {max_err_prefill} exceeded 5e-3"
    );
    let mut next_tok = argmax(mlx_last);
    assert_eq!(argmax(&dm_last), next_tok, "prefill greedy token mismatch");

    // 2. Multi-step decode parity (4 greedy steps) via pre-baked DispatchTable replay
    for step in 0..4 {
        let step_in = Array::from_slice(&[next_tok as i32], &[1, 1]);
        let step_logits = mlx_model
            .forward_with_cache(&step_in, None, Some(&mut mlx_cache))
            .expect("mlx decode");
        step_logits.eval();
        let mut step_f32 = step_logits.as_dtype(Dtype::Float32.as_i32());
        step_f32.eval();
        let mlx_row = step_f32.to_f32_vec(v).expect("mlx step vec");
        let mlx_tok = argmax(&mlx_row);

        let dm_tok = direct
            .decode_greedy_single_cb(next_tok)
            .expect("direct greedy decode");
        assert_eq!(dm_tok, mlx_tok, "step {step} greedy token mismatch");
        next_tok = mlx_tok;
    }
    let (cap, peak, resets) = direct.arena_stats();
    assert!(cap > 0 && peak <= cap);
    assert_eq!(resets, 5);
    assert_eq!(direct.decode_plan_replays(), 4);
}

#[test]
fn direct_metal_dispatch_table_replay_matches_live_decode_bit_for_bit() {
    let ctx = MetalContext::global().expect("MetalContext");
    let cfg = LlamaConfig {
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(16),
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        tie_word_embeddings: true,
        ..Default::default()
    };
    let mlx_model = LlamaForCausalLM::new(cfg).expect("LlamaForCausalLM::new");
    let mut replayed = DirectMetalDecoder::from_llama_for_causal_lm(
        Arc::clone(&ctx),
        &mlx_model,
        64,
        KvCacheDtype::F32,
    )
    .expect("replayed");
    let mut live = DirectMetalDecoder::from_llama_for_causal_lm(
        Arc::clone(&ctx),
        &mlx_model,
        64,
        KvCacheDtype::F32,
    )
    .expect("live");

    let prompt = [5u32, 11, 23, 41];
    let _ = replayed.prefill(&prompt).expect("replayed prefill");
    let _ = live.prefill(&prompt).expect("live prefill");

    let mut tok = 19u32;
    for step in 0..5 {
        let r_logits = replayed.decode_token(tok).expect("replayed decode");
        let l_logits = live.decode_token_live(tok).expect("live decode");
        let max_diff = r_logits
            .iter()
            .zip(l_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff, 0.0,
            "step {step} replayed vs live decode max_diff={max_diff}"
        );
        tok = argmax(&l_logits);
    }
    assert!(replayed.decode_plan_replays() >= 5);
    assert_eq!(live.decode_plan_replays(), 0);
}

#[test]
fn direct_metal_decoder_runs_gguf_q4k_weights_single_cb() {
    use crate::weight_format::GgufPackedTensor;
    use pmetal_gguf::GgmlType;
    use pmetal_gguf::dequant::dequantize;
    use pmetal_gguf::quantize::quantize_tensor;

    let ctx = MetalContext::global().expect("MetalContext");
    let cfg = DirectMetalConfig {
        vocab_size: 256,
        hidden_size: 256,
        intermediate_size: 256,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len: 32,
        max_prefill_tokens: 16,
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
    let make_vec = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * 0.08 + ((i % 13) as f32 - 6.0) * 0.003
            })
            .collect()
    };
    let make_pair =
        |name: &str, rows: usize, cols: usize, seed: u64| -> (DirectWeight, DirectWeight) {
            let w = make_vec(rows * cols, seed);
            let raw = quantize_tensor(&w, GgmlType::Q4K, cols, None).expect("quantize Q4K");
            let w_deq =
                dequantize(&raw, GgmlType::Q4K, &[rows as i32, cols as i32]).expect("dequant Q4K");
            let packed = GgufPackedTensor::from_owned(
                name.to_string(),
                GgmlType::Q4K,
                vec![rows as i32, cols as i32],
                raw,
            );
            let gguf_w = DirectWeight::Gguf(
                GgufMetalLinear::from_packed_tensor(Arc::clone(&ctx), &packed)
                    .expect("GgufMetalLinear"),
            );
            let f32_w = DirectWeight::from_f32_slice(&ctx, &w_deq, rows, cols).expect("f32 weight");
            (gguf_w, f32_w)
        };
    let ones = |n: usize| -> MetalBuffer<f32> {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; n], BufferUsage::GpuReadOnly).expect("norm")
    };

    let embed_data = make_vec(cfg.vocab_size * cfg.hidden_size, 1);
    let embed_g =
        MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).expect("embed_g");
    let embed_f =
        MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).expect("embed_f");

    let (qg, qf) = make_pair("q", 256, 256, 10);
    let (kg, kf) = make_pair("k", 128, 256, 20);
    let (vg, vf) = make_pair("v", 128, 256, 30);
    let (og, of) = make_pair("o", 256, 256, 40);
    let (gg, gf) = make_pair("gate", 256, 256, 50);
    let (ug, uf) = make_pair("up", 256, 256, 60);
    let (dg, df) = make_pair("down", 256, 256, 70);
    let (hg, hf) = make_pair("lm_head", 256, 256, 80);

    let mut dec_gguf = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        cfg.clone(),
        embed_g,
        vec![DirectLayerWeights::dense(
            ones(256),
            qg,
            kg,
            vg,
            og,
            ones(256),
            gg,
            ug,
            dg,
            None,
            None,
        )],
        ones(256),
        hg,
    )
    .expect("dec_gguf");
    let mut dec_f32 = DirectMetalDecoder::new(
        Arc::clone(&ctx),
        cfg.clone(),
        embed_f,
        vec![DirectLayerWeights::dense(
            ones(256),
            qf,
            kf,
            vf,
            of,
            ones(256),
            gf,
            uf,
            df,
            None,
            None,
        )],
        ones(256),
        hf,
    )
    .expect("dec_f32");

    let prompt = [1u32, 5, 9, 13, 17, 21, 25, 29, 33, 37];
    let lg = dec_gguf.prefill(&prompt).expect("gguf prefill");
    let lf = dec_f32.prefill(&prompt).expect("f32 prefill");
    let max_err = lg
        .iter()
        .zip(lf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-2,
        "GGUF Q4K vs F32 dequant prefill max_err={max_err} exceeded 1e-2"
    );
    let mut tok = argmax(&lf);
    assert_eq!(argmax(&lg), tok, "prefill argmax mismatch");
    for step in 0..3 {
        let tg = dec_gguf.decode_greedy_single_cb(tok).expect("gguf decode");
        let tf = dec_f32.decode_greedy_single_cb(tok).expect("f32 decode");
        assert_eq!(tg, tf, "step {step} GGUF decode token mismatch");
        tok = tf;
    }
    let (cap, peak, resets) = dec_gguf.arena_stats();
    assert!(cap > 0 && peak <= cap);
    assert_eq!(resets, 4);
    assert_eq!(dec_gguf.decode_plan_replays(), 3);
}

#[test]
fn direct_metal_decoder_from_gguf_q4k_matches_dynamic_model_llama_and_qwen3() {
    use crate::dispatcher::{DynamicModel, DynamicModelLoadOptions};
    use pmetal_gguf::quantize::quantize_tensor;
    use pmetal_gguf::{GgmlType, GgufBuilder};

    let ctx = MetalContext::global().expect("MetalContext");
    let vocab = 256usize;
    let hidden = 256usize;
    let inter = 256usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_dim = kv_heads * head_dim;

    let make_vec = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * 0.08 + ((i % 11) as f32 - 5.0) * 0.004
            })
            .collect()
    };

    let dir = tempfile::tempdir().expect("tempdir");
    for arch in ["llama", "qwen3"] {
        let mut b = GgufBuilder::new();
        b.add_string("general.architecture", arch);
        b.add_string("general.name", format!("tiny-{arch}"));
        b.add_u32(format!("{arch}.embedding_length"), hidden as u32);
        b.add_u32(format!("{arch}.block_count"), 1);
        b.add_u32(format!("{arch}.attention.head_count"), heads as u32);
        b.add_u32(format!("{arch}.attention.head_count_kv"), kv_heads as u32);
        b.add_u32(format!("{arch}.feed_forward_length"), inter as u32);
        b.add_u32(format!("{arch}.context_length"), 64);
        b.add_u32(format!("{arch}.vocab_size"), vocab as u32);
        b.add_u32(format!("{arch}.attention.key_length"), head_dim as u32);
        b.add_f32(format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
        b.add_f32(format!("{arch}.rope.freq_base"), 10_000.0);

        b.add_f32_tensor(
            "token_embd.weight",
            vec![vocab as u64, hidden as u64],
            make_vec(vocab * hidden, 1),
        );
        b.add_f32_tensor("output_norm.weight", vec![hidden as u64], vec![1.0; hidden]);
        b.add_f32_tensor(
            "blk.0.attn_norm.weight",
            vec![hidden as u64],
            vec![1.0; hidden],
        );
        b.add_f32_tensor(
            "blk.0.ffn_norm.weight",
            vec![hidden as u64],
            vec![1.0; hidden],
        );
        if arch == "qwen3" {
            b.add_f32_tensor(
                "blk.0.attn_q_norm.weight",
                vec![head_dim as u64],
                vec![1.0; head_dim],
            );
            b.add_f32_tensor(
                "blk.0.attn_k_norm.weight",
                vec![head_dim as u64],
                vec![1.0; head_dim],
            );
        }
        let add_q4k = |b: &mut GgufBuilder, name: &str, rows: usize, cols: usize, seed: u64| {
            let raw = quantize_tensor(&make_vec(rows * cols, seed), GgmlType::Q4K, cols, None)
                .expect("quantize Q4K");
            b.add_raw_tensor(name, vec![rows as u64, cols as u64], GgmlType::Q4K, raw);
        };
        add_q4k(&mut b, "blk.0.attn_q.weight", hidden, hidden, 11);
        add_q4k(&mut b, "blk.0.attn_k.weight", kv_dim, hidden, 22);
        add_q4k(&mut b, "blk.0.attn_v.weight", kv_dim, hidden, 33);
        add_q4k(&mut b, "blk.0.attn_output.weight", hidden, hidden, 44);
        add_q4k(&mut b, "blk.0.ffn_gate.weight", inter, hidden, 55);
        add_q4k(&mut b, "blk.0.ffn_up.weight", inter, hidden, 66);
        add_q4k(&mut b, "blk.0.ffn_down.weight", hidden, inter, 77);

        let path = dir.path().join(format!("{arch}.gguf"));
        b.write_file(&path).expect("write gguf");

        let mut dm =
            DirectMetalDecoder::from_gguf_path(Arc::clone(&ctx), &path, 64, KvCacheDtype::F32)
                .expect("from_gguf_path");
        let mut dyn_model = DynamicModel::load_gguf(&path, DynamicModelLoadOptions::default())
            .expect("DynamicModel::load_gguf");

        let prompt = [2u32, 9, 14, 27, 45, 81];
        let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let inp = Array::from_slice(&prompt_i32, &[1, prompt.len() as i32]);
        let mut kv = dyn_model.create_cache(64);
        let ref_logits = dyn_model
            .forward_with_cache(&inp, None, Some(&mut kv))
            .expect("dyn prefill");
        ref_logits.eval();
        let mut ref_f32 = ref_logits.as_dtype(Dtype::Float32.as_i32());
        ref_f32.eval();
        let all_ref = ref_f32.to_f32_vec(prompt.len() * vocab).expect("ref vec");
        let ref_last = &all_ref[(prompt.len() - 1) * vocab..prompt.len() * vocab];

        let dm_last = dm.prefill(&prompt).expect("dm prefill");
        let max_err = dm_last
            .iter()
            .zip(ref_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 3e-2,
            "{arch} Q4K GGUF prefill max_err={max_err} exceeded 3e-2"
        );
        let mut tok = argmax(ref_last);
        assert_eq!(argmax(&dm_last), tok, "{arch} prefill argmax mismatch");
        for step in 0..3 {
            let step_in = Array::from_slice(&[tok as i32], &[1, 1]);
            let step_logits = dyn_model
                .forward_with_cache(&step_in, None, Some(&mut kv))
                .expect("dyn step");
            step_logits.eval();
            let mut step_f32 = step_logits.as_dtype(Dtype::Float32.as_i32());
            step_f32.eval();
            let ref_tok = argmax(&step_f32.to_f32_vec(vocab).expect("step vec"));
            let dm_tok = dm.decode_greedy_single_cb(tok).expect("dm decode");
            assert_eq!(dm_tok, ref_tok, "{arch} step {step} token mismatch");
            tok = ref_tok;
        }
    }
}

#[test]
fn direct_metal_decoder_f16_and_bf16_match_f32_across_gemv_and_gemm() {
    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };
    let f32_to_f16 = |v: f32| -> u16 {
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
    };
    let f16_to_f32 = |h: u16| -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            f32::from_bits(sign)
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    };

    let ctx = MetalContext::global().expect("MetalContext");
    let cfg = DirectMetalConfig {
        vocab_size: 97,
        hidden_size: 64,
        intermediate_size: 96,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rotary_dim: 16,
        rms_norm_eps: 1e-5,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        rope_traditional: false,
        max_seq_len: 64,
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
    let make_vec = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * 0.12 + ((i % 7) as f32 - 3.0) * 0.008
            })
            .collect()
    };
    let ones = |n: usize| -> MetalBuffer<f32> {
        MetalBuffer::from_slice(&ctx, &vec![1.0f32; n], BufferUsage::GpuReadOnly).expect("norm")
    };

    let embed_data = make_vec(cfg.vocab_size * cfg.hidden_size, 1);
    for is_bf16 in [false, true] {
        let make_pair = |rows: usize, cols: usize, seed: u64| -> (DirectWeight, DirectWeight) {
            let raw = make_vec(rows * cols, seed);
            if is_bf16 {
                let words: Vec<u16> = raw.iter().map(|&v| f32_to_bf16(v)).collect();
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let ref_f32: Vec<f32> = words.iter().map(|&w| bf16_to_f32(w)).collect();
                (
                    DirectWeight::from_bf16_bytes(&ctx, &bytes, rows, cols).expect("bf16"),
                    DirectWeight::from_f32_slice(&ctx, &ref_f32, rows, cols).expect("f32"),
                )
            } else {
                let words: Vec<u16> = raw.iter().map(|&v| f32_to_f16(v)).collect();
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let ref_f32: Vec<f32> = words.iter().map(|&w| f16_to_f32(w)).collect();
                (
                    DirectWeight::from_f16_bytes(&ctx, &bytes, rows, cols).expect("f16"),
                    DirectWeight::from_f32_slice(&ctx, &ref_f32, rows, cols).expect("f32"),
                )
            }
        };
        let (q16, q32) = make_pair(64, 64, 10);
        let (k16, k32) = make_pair(32, 64, 20);
        let (v16, v32) = make_pair(32, 64, 30);
        let (o16, o32) = make_pair(64, 64, 40);
        let (g16, g32) = make_pair(96, 64, 50);
        let (u16w, u32w) = make_pair(96, 64, 60);
        let (d16, d32) = make_pair(64, 96, 70);
        let (h16, h32) = make_pair(97, 64, 80);

        let mut dec16 = DirectMetalDecoder::new(
            Arc::clone(&ctx),
            cfg.clone(),
            MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).unwrap(),
            vec![DirectLayerWeights::dense(
                ones(64),
                q16,
                k16,
                v16,
                o16,
                ones(64),
                g16,
                u16w,
                d16,
                None,
                None,
            )],
            ones(64),
            h16,
        )
        .unwrap();
        let mut dec32 = DirectMetalDecoder::new(
            Arc::clone(&ctx),
            cfg.clone(),
            MetalBuffer::from_slice(&ctx, &embed_data, BufferUsage::GpuReadOnly).unwrap(),
            vec![DirectLayerWeights::dense(
                ones(64),
                q32,
                k32,
                v32,
                o32,
                ones(64),
                g32,
                u32w,
                d32,
                None,
                None,
            )],
            ones(64),
            h32,
        )
        .unwrap();

        let label = if is_bf16 { "BF16" } else { "F16" };
        for prompt_len in [1usize, 12, 19] {
            dec16.reset();
            dec32.reset();
            let prompt: Vec<u32> = (0..prompt_len).map(|i| ((i * 7 + 3) % 97) as u32).collect();
            let l16 = dec16.prefill(&prompt).unwrap();
            let l32 = dec32.prefill(&prompt).unwrap();
            let max_err = l16
                .iter()
                .zip(l32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "{label} M={prompt_len} max_err={max_err} exceeded 1e-4"
            );
            let mut tok = argmax(&l32);
            assert_eq!(argmax(&l16), tok, "{label} M={prompt_len} prefill argmax");
            if prompt_len == 19 {
                for step in 0..3 {
                    let t16 = dec16.decode_greedy_single_cb(tok).unwrap();
                    let t32 = dec32.decode_greedy_single_cb(tok).unwrap();
                    assert_eq!(t16, t32, "{label} step {step} decode mismatch");
                    tok = t32;
                }
            }
        }
    }
}
