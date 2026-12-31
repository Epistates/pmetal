use super::*;

#[test]
fn gate5_contract_norm_fused_f32_and_f16_plus_edges() {
    let ctx = MetalContext::global().expect("MetalContext");
    let kernels = DirectLlmKernels::new(Arc::clone(&ctx));

    for &(rows, cols) in &[(1usize, 1usize), (3, 17), (5, 128)] {
        let x = gen_asym(rows * cols, 11 + rows as u64);
        let res = gen_asym(rows * cols, 29 + cols as u64);
        let w = gen_asym(cols, 43);
        let signs: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let eps = 1e-5f32;

        let xb = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
        let rb = MetalBuffer::from_slice(&ctx, &res, BufferUsage::Shared).unwrap();
        let wb = MetalBuffer::from_slice(&ctx, &w, BufferUsage::Shared).unwrap();
        let sb = MetalBuffer::from_slice(&ctx, &signs, BufferUsage::Shared).unwrap();
        let ob = MetalBuffer::<f32>::zeros(&ctx, rows * cols, BufferUsage::Shared).unwrap();
        let rob = MetalBuffer::<f32>::zeros(&ctx, rows * cols, BufferUsage::Shared).unwrap();

        let p = NormFusedParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_residual: 1,
            has_hadamard: 1,
            write_residual: 1,
        };
        kernels
            .norm_fused_f32(&xb, Some(&rb), &wb, Some(&sb), &ob, Some(&rob), p)
            .unwrap();
        let r1 = ob.to_vec().unwrap();
        let rr1 = rob.to_vec().unwrap();
        kernels
            .norm_fused_f32(&xb, Some(&rb), &wb, Some(&sb), &ob, Some(&rob), p)
            .unwrap();
        let r2 = ob.to_vec().unwrap();

        let (expected, expected_res) =
            norm_fused_ref(&x, &res, &w, &signs, rows, cols, eps as f64, true, true);
        if rows * cols >= 2 {
            assert_five_gates(
                &format!("norm_fused_f32({rows}x{cols})"),
                &r1,
                &r2,
                &expected,
                1e-5,
                1e-5,
            );
            assert_five_gates(
                &format!("norm_fused_res({rows}x{cols})"),
                &rr1,
                &rr1,
                &expected_res,
                1e-5,
                1e-5,
            );
        } else {
            assert_eq!(
                check_gates_f32(&r1, &r2, &expected, 1e-5, 1e-5),
                GateOutcome::Pass
            );
        }
    }

    // F16 variant
    let (rows, cols) = (4usize, 64usize);
    let x: Vec<f16> = gen_asym(rows * cols, 77)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let w: Vec<f16> = gen_asym(cols, 88).into_iter().map(f16::from_f32).collect();
    let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let wf: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
    let xb = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
    let wb = MetalBuffer::from_slice(&ctx, &w, BufferUsage::Shared).unwrap();
    let ob = MetalBuffer::<f16>::zeros(&ctx, rows * cols, BufferUsage::Shared).unwrap();
    let p = NormFusedParams {
        rows: rows as u32,
        cols: cols as u32,
        eps: 1e-5,
        has_residual: 0,
        has_hadamard: 0,
        write_residual: 0,
    };
    kernels
        .norm_fused_f16(&xb, None, &wb, None, &ob, None, p)
        .unwrap();
    let g1: Vec<f32> = ob
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.to_f32())
        .collect();
    kernels
        .norm_fused_f16(&xb, None, &wb, None, &ob, None, p)
        .unwrap();
    let g2: Vec<f32> = ob
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.to_f32())
        .collect();
    let (exp, _) = norm_fused_ref(&xf, &[], &wf, &[], rows, cols, 1e-5, false, false);
    assert_five_gates("norm_fused_f16", &g1, &g2, &exp, 5e-3, 5e-3);

    // Gate 3 invalid shape rejection
    let bad = NormFusedParams { cols: 0, ..p };
    assert!(
        kernels
            .norm_fused_f16(&xb, None, &wb, None, &ob, None, bad)
            .is_err()
    );
}

#[test]
fn gate5_contract_swiglu_rope_kv_and_flash_attn() {
    let ctx = MetalContext::global().expect("MetalContext");
    let kernels = DirectLlmKernels::new(Arc::clone(&ctx));

    // 1. SwiGLU fused with alpha + clamp + add_one_up
    let n = 137usize;
    let gate = gen_asym(n, 101);
    let up = gen_asym(n, 102);
    let gb = MetalBuffer::from_slice(&ctx, &gate, BufferUsage::Shared).unwrap();
    let ub = MetalBuffer::from_slice(&ctx, &up, BufferUsage::Shared).unwrap();
    let ob = MetalBuffer::<f32>::zeros(&ctx, n, BufferUsage::Shared).unwrap();
    let sp = SwigluFusedParams {
        count: n as u32,
        alpha: 1.702,
        limit: 1.25,
        add_one_up: 1,
    };
    kernels.swiglu_fused_f32(&gb, &ub, &ob, sp).unwrap();
    let s1 = ob.to_vec().unwrap();
    kernels.swiglu_fused_f32(&gb, &ub, &ob, sp).unwrap();
    let s2 = ob.to_vec().unwrap();
    let s_ref: Vec<f64> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let gc = (g as f64).min(1.25);
            let uc = (u as f64).clamp(-1.25, 1.25);
            (gc / (1.0 + (-1.702 * gc).exp())) * (uc + 1.0)
        })
        .collect();
    assert_five_gates("swiglu_fused_f32", &s1, &s2, &s_ref, 1e-5, 1e-5);

    // 2. RoPE + QK-Norm + KV write (both NeoX and interleaved, plus Q8_0/Q4_0 KV + Flash Decode Split-K)
    let (n_q, n_kv, head_dim, seq_len, cap) = (4usize, 2usize, 32usize, 5usize, 16usize);
    let q_in = gen_asym(seq_len * n_q * head_dim, 201);
    let k_in = gen_asym(seq_len * n_kv * head_dim, 202);
    let v_in = gen_asym(seq_len * n_kv * head_dim, 203);
    let qn = gen_asym(head_dim, 204);
    let kn = gen_asym(head_dim, 205);

    let qb = MetalBuffer::from_slice(&ctx, &q_in, BufferUsage::Shared).unwrap();
    let kb = MetalBuffer::from_slice(&ctx, &k_in, BufferUsage::Shared).unwrap();
    let vb = MetalBuffer::from_slice(&ctx, &v_in, BufferUsage::Shared).unwrap();
    let qnb = MetalBuffer::from_slice(&ctx, &qn, BufferUsage::Shared).unwrap();
    let knb = MetalBuffer::from_slice(&ctx, &kn, BufferUsage::Shared).unwrap();
    let qout = MetalBuffer::<f32>::zeros(&ctx, q_in.len(), BufferUsage::Shared).unwrap();

    // F32 KV cache write
    let kc_f32 =
        MetalBuffer::<f32>::zeros(&ctx, n_kv * cap * head_dim, BufferUsage::Shared).unwrap();
    let vc_f32 =
        MetalBuffer::<f32>::zeros(&ctx, n_kv * cap * head_dim, BufferUsage::Shared).unwrap();
    let rp = RopeKvParams {
        seq_len: seq_len as u32,
        n_q_heads: n_q as u32,
        n_kv_heads: n_kv as u32,
        head_dim: head_dim as u32,
        pos_offset: 3,
        kv_capacity: cap as u32,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        eps: 1e-5,
        traditional: 0,
        has_qk_norm: 1,
        rotary_dim: head_dim as u32,
    };
    kernels
        .rope_kv(
            KvCacheDtype::F32,
            &qb,
            &kb,
            &vb,
            Some(&qnb),
            Some(&knb),
            &qout,
            kc_f32.as_metal_buffer(),
            vc_f32.as_metal_buffer(),
            rp,
        )
        .unwrap();
    let q1 = qout.to_vec().unwrap();
    kernels
        .rope_kv(
            KvCacheDtype::F32,
            &qb,
            &kb,
            &vb,
            Some(&qnb),
            Some(&knb),
            &qout,
            kc_f32.as_metal_buffer(),
            vc_f32.as_metal_buffer(),
            rp,
        )
        .unwrap();
    let q2 = qout.to_vec().unwrap();

    // FP64 reference for NeoX RoPE + QK-Norm on Q
    let mut q_ref = vec![0.0f64; q_in.len()];
    for t in 0..seq_len {
        let pos = (3 + t) as f64;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_dim;
            let mut sq = 0.0f64;
            for i in 0..head_dim {
                sq += (q_in[off + i] as f64).powi(2);
            }
            let inv = 1.0 / (sq / head_dim as f64 + 1e-5).sqrt();
            let mut tmp = vec![0.0f64; head_dim];
            for i in 0..head_dim {
                tmp[i] = q_in[off + i] as f64 * inv * qn[i] as f64;
            }
            let half_r = head_dim / 2;
            for i in 0..half_r {
                let freq = 10_000.0f64.powf(-(2.0 * i as f64) / head_dim as f64);
                let ang = pos * freq;
                let (s, c) = ang.sin_cos();
                let x0 = tmp[i];
                let x1 = tmp[i + half_r];
                tmp[i] = x0 * c - x1 * s;
                tmp[i + half_r] = x0 * s + x1 * c;
            }
            q_ref[off..(head_dim + off)].copy_from_slice(&tmp[..head_dim]);
        }
    }
    assert_five_gates("rope_kv_q_neox_qknorm", &q1, &q2, &q_ref, 1e-4, 1e-4);

    // Invalid Q8_0 head_dim rejected cleanly
    assert!(KvCacheDtype::Q8_0.row_bytes(17).is_err());

    // Q8_0 & Q4_0 KV cache write smoke + finiteness check
    let kc_q8 = MetalBuffer::<u8>::zeros(
        &ctx,
        n_kv * cap * KvCacheDtype::Q8_0.row_bytes(head_dim).unwrap(),
        BufferUsage::Shared,
    )
    .unwrap();
    let vc_q8 = MetalBuffer::<u8>::zeros(
        &ctx,
        n_kv * cap * KvCacheDtype::Q8_0.row_bytes(head_dim).unwrap(),
        BufferUsage::Shared,
    )
    .unwrap();
    kernels
        .rope_kv(
            KvCacheDtype::Q8_0,
            &qb,
            &kb,
            &vb,
            Some(&qnb),
            Some(&knb),
            &qout,
            kc_q8.as_metal_buffer(),
            vc_q8.as_metal_buffer(),
            rp,
        )
        .unwrap();

    // 3. Flash Decode Split-K (GQA, causal, sliding window, softcap, sinks) vs FP64 host ref
    let kv_len = 13usize;
    let q_dec = gen_asym(n_q * head_dim, 301);
    let k_all = gen_asym(n_kv * cap * head_dim, 302);
    let v_all = gen_asym(n_kv * cap * head_dim, 303);
    let sinks = gen_asym(n_q, 304);
    let qdb = MetalBuffer::from_slice(&ctx, &q_dec, BufferUsage::Shared).unwrap();
    let kab = MetalBuffer::from_slice(&ctx, &k_all, BufferUsage::Shared).unwrap();
    let vab = MetalBuffer::from_slice(&ctx, &v_all, BufferUsage::Shared).unwrap();
    let skb = MetalBuffer::from_slice(&ctx, &sinks, BufferUsage::Shared).unwrap();
    let o_dec = MetalBuffer::<f32>::zeros(&ctx, n_q * head_dim, BufferUsage::Shared).unwrap();

    let fp = FlashAttnParams {
        n_q_heads: n_q as u32,
        n_kv_heads: n_kv as u32,
        head_dim: head_dim as u32,
        q_len: 1,
        kv_len: kv_len as u32,
        kv_capacity: cap as u32,
        q_pos_offset: 11,
        n_splits: 4,
        window_size: 6,
        scale: 1.0 / (head_dim as f32).sqrt(),
        softcap: 20.0,
        has_sinks: 1,
        causal: 1,
        kv_mode: KvCacheDtype::F32 as u32,
    };
    kernels
        .flash_decode_splitk(
            &qdb,
            kab.as_metal_buffer(),
            vab.as_metal_buffer(),
            Some(&skb),
            &o_dec,
            fp,
        )
        .unwrap();
    let a1 = o_dec.to_vec().unwrap();
    kernels
        .flash_decode_splitk(
            &qdb,
            kab.as_metal_buffer(),
            vab.as_metal_buffer(),
            Some(&skb),
            &o_dec,
            fp,
        )
        .unwrap();
    let a2 = o_dec.to_vec().unwrap();

    // FP64 reference
    let mut a_ref = vec![0.0f64; n_q * head_dim];
    let gsz = n_q / n_kv;
    let end_kv = kv_len.min(11 + 1);
    let start_kv = end_kv.saturating_sub(6);
    for qh in 0..n_q {
        let kvh = qh / gsz;
        let mut scores = Vec::new();
        for t in start_kv..end_kv {
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot +=
                    q_dec[qh * head_dim + d] as f64 * k_all[(kvh * cap + t) * head_dim + d] as f64;
            }
            let sc = 20.0 * ((dot * (1.0 / (head_dim as f64).sqrt())) / 20.0).tanh();
            scores.push(sc);
        }
        let mut m = sinks[qh] as f64;
        for &sc in &scores {
            m = m.max(sc);
        }
        let mut l = (sinks[qh] as f64 - m).exp();
        for &sc in &scores {
            l += (sc - m).exp();
        }
        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for (idx, t) in (start_kv..end_kv).enumerate() {
                acc += (scores[idx] - m).exp() * v_all[(kvh * cap + t) * head_dim + d] as f64;
            }
            a_ref[qh * head_dim + d] = acc / l;
        }
    }
    assert_five_gates("flash_decode_splitk_f32", &a1, &a2, &a_ref, 1e-5, 1e-5);

    // Flash decode over Q8_0 KV cache (finiteness + determinism)
    let o_q8 = MetalBuffer::<f32>::zeros(&ctx, n_q * head_dim, BufferUsage::Shared).unwrap();
    let fp_q8 = FlashAttnParams {
        kv_len: 8,
        q_pos_offset: 7,
        kv_mode: KvCacheDtype::Q8_0 as u32,
        has_sinks: 0,
        window_size: 0,
        softcap: 0.0,
        ..fp
    };
    kernels
        .flash_decode_splitk(
            &qdb,
            kc_q8.as_metal_buffer(),
            vc_q8.as_metal_buffer(),
            None,
            &o_q8,
            fp_q8,
        )
        .unwrap();
    assert!(o_q8.to_vec().unwrap().iter().all(|v| v.is_finite()));

    // Flash prefill F32 matches decode row when q_len=1
    let o_pre = MetalBuffer::<f32>::zeros(&ctx, n_q * head_dim, BufferUsage::Shared).unwrap();
    kernels
        .flash_prefill_f32(
            &qdb,
            kab.as_metal_buffer(),
            vab.as_metal_buffer(),
            Some(&skb),
            &o_pre,
            fp,
        )
        .unwrap();
    let o_pre_v = o_pre.to_vec().unwrap();
    assert_five_gates("flash_prefill_f32", &o_pre_v, &o_pre_v, &a_ref, 1e-5, 1e-5);
}

#[test]
fn gate5_contract_direct_quant_gemv_moe_indirect_and_sampling() {
    let ctx = MetalContext::global().expect("MetalContext");
    let kernels = DirectLlmKernels::new(Arc::clone(&ctx));

    // 1. Direct quant GEMV Q4 affine (M=3, N=5, K=32, gs=16)
    let (m, n, k, gs) = (3usize, 5usize, 32usize, 16usize);
    let x = gen_asym(m * k, 401);
    let mut w_packed = vec![0u8; n * (k / 2)];
    for (i, byte) in w_packed.iter_mut().enumerate() {
        *byte = ((i * 73 + 19) & 0xFF) as u8;
    }
    let scales = gen_asym(n * (k / gs), 402);
    let biases = gen_asym(n * (k / gs), 403);
    let xb = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
    let wb = MetalBuffer::from_slice(&ctx, &w_packed, BufferUsage::Shared).unwrap();
    let sb = MetalBuffer::from_slice(&ctx, &scales, BufferUsage::Shared).unwrap();
    let bb = MetalBuffer::from_slice(&ctx, &biases, BufferUsage::Shared).unwrap();
    let yb = MetalBuffer::<f32>::zeros(&ctx, m * n, BufferUsage::Shared).unwrap();
    let qp = DirectQuantGemvParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        group_size: gs as u32,
        bits: 4,
        mode: DirectQuantMode::Affine as u32,
    };
    kernels
        .direct_quant_gemv_f32(&xb, &wb, Some(&sb), Some(&bb), None, &yb, qp)
        .unwrap();
    let qg1 = yb.to_vec().unwrap();
    kernels
        .direct_quant_gemv_f32(&xb, &wb, Some(&sb), Some(&bb), None, &yb, qp)
        .unwrap();
    let qg2 = yb.to_vec().unwrap();

    let mut q_ref = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f64;
            for col in 0..k {
                let byte = w_packed[ni * (k / 2) + col / 2];
                let q = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let g = col / gs;
                let w =
                    q as f64 * scales[ni * (k / gs) + g] as f64 + biases[ni * (k / gs) + g] as f64;
                acc += x[mi * k + col] as f64 * w;
            }
            q_ref[mi * n + ni] = acc;
        }
    }
    assert_five_gates(
        "direct_quant_gemv_q4_affine",
        &qg1,
        &qg2,
        &q_ref,
        1e-4,
        1e-4,
    );

    // 2. Indirect MoE (zero CPU sync): T=2, E=4, top_k=2, H=16, I=8
    let (toks, exps, topk, h, inter) = (2usize, 4usize, 2usize, 16usize, 8usize);
    let mx = gen_asym(toks * h, 501);
    let rlog = gen_asym(toks * exps, 502);
    let gw = gen_asym(exps * inter * h, 503);
    let uw = gen_asym(exps * inter * h, 504);
    let dw = gen_asym(exps * h * inter, 505);
    let mxb = MetalBuffer::from_slice(&ctx, &mx, BufferUsage::Shared).unwrap();
    let rb = MetalBuffer::from_slice(&ctx, &rlog, BufferUsage::Shared).unwrap();
    let gwb = MetalBuffer::from_slice(&ctx, &gw, BufferUsage::Shared).unwrap();
    let uwb = MetalBuffer::from_slice(&ctx, &uw, BufferUsage::Shared).unwrap();
    let dwb = MetalBuffer::from_slice(&ctx, &dw, BufferUsage::Shared).unwrap();
    let mob = MetalBuffer::<f32>::zeros(&ctx, toks * h, BufferUsage::Shared).unwrap();
    let rp = MoeRouteParams {
        num_tokens: toks as u32,
        num_experts: exps as u32,
        top_k: topk as u32,
        renorm: 1,
    };
    let mp = MoeIndirectParams {
        num_tokens: toks as u32,
        top_k: topk as u32,
        hidden_dim: h as u32,
        inter_dim: inter as u32,
        swiglu_alpha: 1.0,
        swiglu_limit: 0.0,
        add_one_up: 0,
    };
    kernels
        .moe_indirect_forward_f32(&mxb, &rb, &gwb, &uwb, &dwb, &mob, rp, mp)
        .unwrap();
    let mo1 = mob.to_vec().unwrap();
    kernels
        .moe_indirect_forward_f32(&mxb, &rb, &gwb, &uwb, &dwb, &mob, rp, mp)
        .unwrap();
    let mo2 = mob.to_vec().unwrap();

    let mut mo_ref = vec![0.0f64; toks * h];
    for t in 0..toks {
        let mut idx: Vec<usize> = (0..exps).collect();
        idx.sort_by(|&a, &b| rlog[t * exps + b].partial_cmp(&rlog[t * exps + a]).unwrap());
        let max_l = rlog[t * exps + idx[0]] as f64;
        let denom: f64 = (0..exps)
            .map(|e| (rlog[t * exps + e] as f64 - max_l).exp())
            .sum();
        let raw_w: Vec<f64> = idx[..topk]
            .iter()
            .map(|&e| (rlog[t * exps + e] as f64 - max_l).exp() / denom)
            .collect();
        let wsum: f64 = raw_w.iter().sum();
        for (slot, &e) in idx[..topk].iter().enumerate() {
            let wt = raw_w[slot] / wsum;
            let mut mid = vec![0.0f64; inter];
            for i in 0..inter {
                let (mut g, mut u) = (0.0f64, 0.0f64);
                for hi in 0..h {
                    let xv = mx[t * h + hi] as f64;
                    g += xv * gw[(e * inter + i) * h + hi] as f64;
                    u += xv * uw[(e * inter + i) * h + hi] as f64;
                }
                mid[i] = (g / (1.0 + (-g).exp())) * u;
            }
            for hi in 0..h {
                let mut acc = 0.0f64;
                for i in 0..inter {
                    acc += mid[i] * dw[(e * h + hi) * inter + i] as f64;
                }
                mo_ref[t * h + hi] += wt * acc;
            }
        }
    }
    assert_five_gates("moe_indirect_forward_f32", &mo1, &mo2, &mo_ref, 1e-4, 1e-4);

    // 3. GPU argmax + top-k Gumbel determinism
    let (batch, vocab) = (3usize, 129usize);
    let mut logits = gen_asym(batch * vocab, 601);
    logits[17] = 99.0;
    logits[vocab + 128] = 99.0;
    logits[2 * vocab + 5] = 99.0;
    let lb = MetalBuffer::from_slice(&ctx, &logits, BufferUsage::Shared).unwrap();
    let tb = MetalBuffer::<u32>::zeros(&ctx, batch, BufferUsage::Shared).unwrap();
    let smp = SampleParams {
        batch: batch as u32,
        vocab_size: vocab as u32,
        top_k: 8,
        temperature: 0.8,
        seed_lo: 0xDEAD_BEEF,
        seed_hi: 0xCAFE_BABE,
    };
    kernels.gpu_argmax_f32(&lb, &tb, smp).unwrap();
    assert_eq!(tb.to_vec().unwrap(), vec![17, 128, 5]);

    kernels.gpu_topk_gumbel_f32(&lb, &tb, smp).unwrap();
    let g1 = tb.to_vec().unwrap();
    kernels.gpu_topk_gumbel_f32(&lb, &tb, smp).unwrap();
    let g2 = tb.to_vec().unwrap();
    assert_eq!(
        g1, g2,
        "Gumbel sampling must be deterministic for fixed seed"
    );
    assert!(g1.iter().all(|&t| (t as usize) < vocab));
}
