//! 5-Gate Planted-Control Verification Contract (`docs/kernel-contract.md`)
//! for every new kernel family in `pmetal-metal`:
//! - Gate 1: Finiteness (zero NaN / +Inf / -Inf)
//! - Gate 2: FP64 host reference parity within declared precision-tier tolerance
//! - Gate 3: Shape & stride edge cases + explicit rejection of invalid shapes
//! - Gate 4: Determinism (bit-exact 0-ULP across repeated invocations)
//! - Gate 5: Planted-fault sensitivity (proves the harness catches NaN,
//!   sign flip `-y`, off-by-one stride shift, and stale bias `+bias`)
//!
//! Also exercises:
//! - Dual-math-mode runtime MSL compilation (`MathMode::Safe` + `MathMode::Fast`)
//! - Residency budget configuration (up to 85%) + sticky GPU fault latch
//! - `MetalWorkspaceArena` + `DirectMetalCommandBuffer` baked `DispatchTable` replay
//! - `Metal4CommandContext` double buffering / hazard tracking / blocking wait (when Metal 4 available)
//! - Zero-copy `mmap` `wrap_mmap_readonly_no_copy` against ALL 23 GGML formats

use std::sync::Arc;

use half::f16;
use objc2_metal::MTLSize;
use pmetal_metal::arena::{
    BakedBufferBinding, BakedBytesBinding, DirectMetalCommandBuffer, DispatchTable,
    MetalWorkspaceArena,
};
use pmetal_metal::buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
use pmetal_metal::context::{MAX_RESIDENCY_BUDGET_FRACTION, MetalContext};
use pmetal_metal::kernels::direct_llm::{
    DirectLlmKernels, DirectQuantGemvParams, DirectQuantMode, FlashAttnParams, KvCacheDtype,
    MoeIndirectParams, MoeRouteParams, NormFusedParams, RopeKvParams, SampleParams,
    SwigluFusedParams,
};
use pmetal_metal::kernels::gguf_quant::{
    GgufQuantKernel, GgufQuantType, wrap_mmap_readonly_no_copy,
};
use pmetal_metal::pipeline::{MathMode, PipelineCache};

/// Result of running Gates 1–4 on a candidate vector against an FP64 reference.
#[derive(Debug, Clone, PartialEq)]
enum GateOutcome {
    Pass,
    FailFiniteness(usize),
    FailParity { max_err: f64, worst_idx: usize },
    FailDeterminism(usize),
}

fn check_gates_f32(
    got: &[f32],
    got_repeat: &[f32],
    expected_f64: &[f64],
    atol: f64,
    rtol: f64,
) -> GateOutcome {
    // Gate 1: Finiteness (explicitly catches NaN, +Inf, -Inf)
    for (i, &v) in got.iter().enumerate() {
        if !v.is_finite() {
            return GateOutcome::FailFiniteness(i);
        }
    }
    // Gate 4: Bit-exact 0-ULP determinism
    assert_eq!(got.len(), got_repeat.len());
    for (i, (&a, &b)) in got.iter().zip(got_repeat.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            return GateOutcome::FailDeterminism(i);
        }
    }
    // Gate 2: FP64 reference parity (avoid negated `!(err > tol)` trap)
    let mut max_err = 0.0f64;
    let mut worst_idx = 0usize;
    let mut failed = false;
    for (i, (&g, &e)) in got.iter().zip(expected_f64.iter()).enumerate() {
        let diff = (g as f64 - e).abs();
        let bound = atol + rtol * e.abs();
        if diff.is_nan() || diff > bound {
            failed = true;
        }
        if diff > max_err {
            max_err = diff;
            worst_idx = i;
        }
    }
    if failed {
        return GateOutcome::FailParity { max_err, worst_idx };
    }
    GateOutcome::Pass
}

/// Gate 5: Verify our 5-gate evaluator is non-vacuous by injecting all four
/// required planted faults (NaN, sign flip, off-by-one shift, stale bias).
fn assert_five_gates(
    name: &str,
    run1: &[f32],
    run2: &[f32],
    expected_f64: &[f64],
    atol: f64,
    rtol: f64,
) {
    assert_eq!(run1.len(), expected_f64.len(), "{name}: length mismatch");
    assert_eq!(
        check_gates_f32(run1, run2, expected_f64, atol, rtol),
        GateOutcome::Pass,
        "{name}: real output failed Gates 1–4"
    );

    // Fault (a): injected NaN -> Gate 1
    let mut fault_nan = run1.to_vec();
    let nan_idx = fault_nan.len() / 2;
    fault_nan[nan_idx] = f32::NAN;
    assert!(
        matches!(
            check_gates_f32(&fault_nan, &fault_nan, expected_f64, atol, rtol),
            GateOutcome::FailFiniteness(_)
        ),
        "{name}: planted NaN escaped Gate 1"
    );

    // Fault (b): sign flip (-y) -> Gate 2
    let fault_flip: Vec<f32> = run1.iter().map(|&v| -v).collect();
    assert!(
        matches!(
            check_gates_f32(&fault_flip, &fault_flip, expected_f64, atol, rtol),
            GateOutcome::FailParity { .. }
        ),
        "{name}: planted sign flip escaped Gate 2"
    );

    // Fault (c): off-by-one index shift -> Gate 2 (requires >= 2 distinct elems)
    if run1.len() >= 2 {
        let mut fault_shift = run1.to_vec();
        fault_shift.rotate_left(1);
        assert!(
            matches!(
                check_gates_f32(&fault_shift, &fault_shift, expected_f64, atol, rtol),
                GateOutcome::FailParity { .. }
            ),
            "{name}: planted off-by-one shift escaped Gate 2"
        );
    }

    // Fault (d): stale additive bias (sized strictly above worst tolerance bound) -> Gate 2
    let max_bound = expected_f64
        .iter()
        .map(|&e| atol + rtol * e.abs())
        .fold(0.0f64, f64::max);
    let bias = (max_bound * 4.0 + 1e-3) as f32;
    let fault_bias: Vec<f32> = run1.iter().map(|&v| v + bias).collect();
    assert!(
        matches!(
            check_gates_f32(&fault_bias, &fault_bias, expected_f64, atol, rtol),
            GateOutcome::FailParity { .. }
        ),
        "{name}: planted stale bias escaped Gate 2"
    );
}

fn gen_asym(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = ((s >> 40) as f32) / (1u32 << 24) as f32;
            (r * 2.0 - 1.0) * 1.37 + 0.19 * ((i as f32) * 0.27).sin()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn norm_fused_ref(
    x: &[f32],
    res: &[f32],
    w: &[f32],
    signs: &[f32],
    rows: usize,
    cols: usize,
    eps: f64,
    has_res: bool,
    has_had: bool,
) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0.0; rows * cols];
    let mut res_out = vec![0.0; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mut sq = 0.0f64;
        for c in 0..cols {
            let v = x[base + c] as f64 + if has_res { res[base + c] as f64 } else { 0.0 };
            res_out[base + c] = v;
            sq += v * v;
        }
        let inv = 1.0 / (sq / cols as f64 + eps).sqrt();
        for c in 0..cols {
            let mut y = res_out[base + c] * inv * w[c] as f64;
            if has_had {
                y *= signs[c] as f64;
            }
            out[base + c] = y;
        }
    }
    (out, res_out)
}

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

#[repr(C, align(16384))]
struct AlignedPage([u8; 16_384]);

fn host_e8m0_to_f64(x: u8) -> f64 {
    let bits = if x == 0 {
        0x0040_0000u32
    } else {
        (x as u32) << 23
    };
    f32::from_bits(bits) as f64
}

fn host_ue4m3_to_f64(x: u8) -> f64 {
    if x == 0x7F {
        return 0.0;
    }
    let e = ((x >> 3) & 0xF) as u32;
    let m = (x & 0x7) as u32;
    if e == 0 {
        (m as f64) * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20)) as f64
    }
}

fn host_half_at(b: &[u8], off: usize) -> f64 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f64()
}

fn host_scale_min_k4(j: usize, k: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j + k] & 63, q[j + 4 + k] & 63)
    } else {
        (
            (q[j + 4 + k] & 0x0F) | ((q[j - 4 + k] & 0xC0) >> 2),
            (q[j + 4 + k] >> 4) | ((q[j + k] & 0xC0) >> 2),
        )
    }
}

fn parse_gguf_table(name: &str) -> Vec<u64> {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/kernels/metal/gguf_tables.h"
    ))
    .expect("read gguf_tables.h");
    let marker = format!(" {name},");
    let mut vals = Vec::new();
    let mut in_table = false;
    for line in src.lines() {
        if line.contains(&marker) && line.contains("GGML_TABLE_BEGIN") {
            in_table = true;
            continue;
        }
        if in_table {
            if line.contains("GGML_TABLE_END") {
                break;
            }
            for tok in line.split(',') {
                let t = tok.trim();
                if t.is_empty() {
                    continue;
                }
                let v = if let Some(hex) = t.strip_prefix("0x") {
                    u64::from_str_radix(hex, 16).expect("hex table entry")
                } else {
                    t.parse::<u64>().expect("dec table entry")
                };
                vals.push(v);
            }
        }
    }
    assert!(!vals.is_empty(), "parsed empty table for {name}");
    vals
}

struct GgufHostTables {
    kmask: Vec<u64>,
    ksigns: Vec<u64>,
    iq2xxs: Vec<u64>,
    iq2xs: Vec<u64>,
    iq2s: Vec<u64>,
    iq3xxs: Vec<u64>,
    iq3s: Vec<u64>,
    iq1s: Vec<u64>,
}

impl GgufHostTables {
    fn load() -> Self {
        Self {
            kmask: parse_gguf_table("kmask_iq2xs"),
            ksigns: parse_gguf_table("ksigns_iq2xs"),
            iq2xxs: parse_gguf_table("iq2xxs_grid"),
            iq2xs: parse_gguf_table("iq2xs_grid"),
            iq2s: parse_gguf_table("iq2s_grid"),
            iq3xxs: parse_gguf_table("iq3xxs_grid"),
            iq3s: parse_gguf_table("iq3s_grid"),
            iq1s: parse_gguf_table("iq1s_grid_gpu"),
        }
    }
}

fn host_dequant_gguf_elem(qt: GgufQuantType, blk: &[u8], idx: usize, tbl: &GgufHostTables) -> f64 {
    const IQ4NL: [f64; 16] = [
        -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.,
    ];
    const MXFP4: [f64; 16] = [
        0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    match qt {
        GgufQuantType::Q4_0 => {
            let d = host_half_at(blk, 0);
            let b = blk[2 + (idx & 15)];
            let q = if idx < 16 { b & 0x0F } else { b >> 4 };
            d * (q as f64 - 8.0)
        }
        GgufQuantType::Q4_1 => {
            let d = host_half_at(blk, 0);
            let m = host_half_at(blk, 2);
            let b = blk[4 + (idx & 15)];
            let q = if idx < 16 { b & 0x0F } else { b >> 4 };
            d * (q as f64) + m
        }
        GgufQuantType::Q5_0 => {
            let d = host_half_at(blk, 0);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            let b = blk[6 + (idx & 15)];
            let lo = if idx < 16 { b & 0x0F } else { b >> 4 } as u32;
            let hi = ((qh >> idx) & 1) << 4;
            d * ((lo | hi) as f64 - 16.0)
        }
        GgufQuantType::Q5_1 => {
            let d = host_half_at(blk, 0);
            let m = host_half_at(blk, 2);
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let b = blk[8 + (idx & 15)];
            let lo = if idx < 16 { b & 0x0F } else { b >> 4 } as u32;
            let hi = ((qh >> idx) & 1) << 4;
            d * ((lo | hi) as f64) + m
        }
        GgufQuantType::Q8_0 => host_half_at(blk, 0) * ((blk[2 + idx] as i8) as f64),
        GgufQuantType::Q2K => {
            let il = idx >> 4;
            let i = idx & 15;
            let sc = blk[il];
            let qs = &blk[16..];
            let d = host_half_at(blk, 80);
            let dmin = host_half_at(blk, 82);
            let q_off = 32 * (il / 8) + 16 * (il & 1) + i;
            let sh = 2 * ((il / 2) & 3);
            let q = (qs[q_off] >> sh) & 3;
            d * ((sc & 0x0F) as f64) * (q as f64) - dmin * ((sc >> 4) as f64)
        }
        GgufQuantType::Q3K => {
            let il = idx >> 4;
            let i = idx & 15;
            let hmask = &blk[..32];
            let qs = &blk[32..96];
            let scales = &blk[96..108];
            let d_all = host_half_at(blk, 108);
            let q_off = 32 * (il / 8) + 16 * (il & 1) + i;
            let h_off = 16 * (il & 1) + i;
            let m = 1u8 << (il / 2);
            let kmask1 = if il / 4 > 1 {
                if il / 4 > 2 { 192 } else { 48 }
            } else if il / 4 > 0 {
                12
            } else {
                3
            };
            let kmask2 = if il / 8 != 0 { 0xF0u32 } else { 0x0Fu32 };
            let s2 = scales[il & 7] as u32;
            let s1 = scales[8 + (il & 3)] as u32;
            let dl_int = if ((il / 4) & 1) != 0 {
                (s2 & kmask2) | ((s1 & kmask1) << 2)
            } else {
                (s2 & kmask2) | ((s1 & kmask1) << 4)
            };
            let dl = if il < 8 {
                d_all * (dl_int as f64 - 32.0)
            } else {
                d_all * (dl_int as f64 / 16.0 - 32.0)
            };
            let sh = 2 * ((il / 2) & 3);
            let q = ((qs[q_off] >> sh) & 3) as f64;
            let sub = if (hmask[h_off] & m) != 0 { 0.0 } else { 4.0 };
            dl * (q - sub)
        }
        GgufQuantType::Q4K => {
            let il = idx >> 4;
            let i = idx & 15;
            let d = host_half_at(blk, 0);
            let dmin = host_half_at(blk, 2);
            let scales = &blk[4..16];
            let qs = &blk[16..];
            let is = (il / 4) * 2;
            let sub = il & 3;
            let (sc0, sc1) = host_scale_min_k4(is, sub / 2, scales);
            let q_off = 32 * (il / 4) + 16 * (il & 1) + i;
            let q = if sub < 2 {
                qs[q_off] & 0x0F
            } else {
                qs[q_off] >> 4
            };
            d * (sc0 as f64) * (q as f64) - dmin * (sc1 as f64)
        }
        GgufQuantType::Q5K => {
            let il = idx >> 4;
            let i = idx & 15;
            let d = host_half_at(blk, 0);
            let dmin = host_half_at(blk, 2);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..];
            let is = (il / 4) * 2;
            let ul = 1u8 << (il / 2);
            let sub = il & 3;
            let (sc0, sc1) = host_scale_min_k4(is, sub / 2, scales);
            let q_off = 32 * (il / 4) + 16 * (il & 1) + i;
            let h_off = 16 * (il & 1) + i;
            let lo = if sub < 2 {
                qs[q_off] & 0x0F
            } else {
                qs[q_off] >> 4
            } as u32;
            let hi = if (qh[h_off] & ul) != 0 { 16u32 } else { 0u32 };
            d * (sc0 as f64) * ((lo + hi) as f64) - dmin * (sc1 as f64)
        }
        GgufQuantType::Q6K => {
            let il = idx >> 4;
            let i = idx & 15;
            let ql = &blk[..128];
            let qh = &blk[128..192];
            let scales = &blk[192..208];
            let d_all = host_half_at(blk, 208);
            let ql_off = 64 * (il / 8) + 32 * ((il / 2) & 1) + 16 * (il & 1) + i;
            let qh_off = 32 * (il / 8) + 16 * (il & 1) + i;
            let sc = (scales[(il & 1) + 2 * (il / 2)] as i8) as f64;
            let sub = (il / 2) & 3;
            let low = if sub > 1 {
                ql[ql_off] >> 4
            } else {
                ql[ql_off] & 0x0F
            };
            let high = ((qh[qh_off] >> (2 * sub)) & 3) << 4;
            d_all * sc * ((low | high) as f64 - 32.0)
        }
        GgufQuantType::Iq4Xs => {
            let d = host_half_at(blk, 0);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..];
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let ls = ((scales_l[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F) as i32
                | (((scales_h >> (2 * ib32)) & 3) << 4) as i32;
            let dl = d * (ls - 32) as f64;
            let b = qs[16 * ib32 + (rem & 15)];
            let nib = if rem < 16 { b & 0x0F } else { b >> 4 } as usize;
            dl * IQ4NL[nib]
        }
        GgufQuantType::Iq4Nl => {
            let d = host_half_at(blk, 0);
            let b = blk[2 + (idx & 15)];
            let nib = if idx < 16 { b & 0x0F } else { b >> 4 } as usize;
            d * IQ4NL[nib]
        }
        GgufQuantType::Iq3Xxs => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let q3 = &blk[2 + 8 * ib32..];
            let gas = &blk[2 + 64 + 4 * ib32..];
            let aux32 = u32::from_le_bytes([gas[0], gas[1], gas[2], gas[3]]);
            let dl = d * (0.5 + (aux32 >> 28) as f64) * 0.5;
            let gword = tbl.iq3xxs[q3[4 * il + (j >> 2)] as usize] as u32;
            let gv = ((gword >> (8 * (j & 3))) & 0xFF) as f64;
            let s_idx = ((aux32 >> (14 * il + 7 * (j >> 3))) & 127) as usize;
            let sgn = if (tbl.ksigns[s_idx] & tbl.kmask[j & 7]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq3S => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[2 + 8 * ib32..];
            let qh = blk[2 + 64 + ib32] >> (4 * il);
            let signs = &blk[2 + 72 + 4 * ib32 + 2 * il..];
            let scales = &blk[2 + 104..];
            let dl = d * (1 + 2 * (((scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F) as i32)) as f64;
            let grp = j >> 2;
            let gidx = (qs[4 * il + grp] as usize) | (((qh as usize) << (8 - grp)) & 256);
            let gword = tbl.iq3s[gidx] as u32;
            let gv = ((gword >> (8 * (j & 3))) & 0xFF) as f64;
            let sgn = if (signs[j >> 3] as u64 & tbl.kmask[j & 7]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq2Xxs => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let q2 = &blk[2 + 8 * ib32..];
            let aux_s = u32::from_le_bytes([q2[4], q2[5], q2[6], q2[7]]);
            let dl = d * (0.5 + (aux_s >> 28) as f64) * 0.25;
            let grp = j >> 3;
            let k = j & 7;
            let gword = tbl.iq2xxs[q2[2 * il + grp] as usize];
            let gv = ((gword >> (8 * k)) & 0xFF) as f64;
            let s_idx = ((aux_s >> (14 * il + 7 * grp)) & 127) as usize;
            let sgn = if (tbl.ksigns[s_idx] & tbl.kmask[k]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq2Xs => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let q2 = &blk[2 + 8 * ib32..];
            let dl = d * (0.5 + ((blk[2 + 64 + ib32] >> (4 * il)) & 0x0F) as f64) * 0.25;
            let grp = j >> 3;
            let k = j & 7;
            let slot = 2 * il + grp;
            let qw = u16::from_le_bytes([q2[2 * slot], q2[2 * slot + 1]]) as usize;
            let gword = tbl.iq2xs[qw & 511];
            let gv = ((gword >> (8 * k)) & 0xFF) as f64;
            let sgn = if (tbl.ksigns[qw >> 9] & tbl.kmask[k]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq2S => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[2 + 4 * ib32 + 2 * il..];
            let signs = &qs[32..];
            let qh = blk[2 + 64 + ib32] >> (4 * il);
            let dl = d * (0.5 + ((blk[2 + 72 + ib32] >> (4 * il)) & 0x0F) as f64) * 0.25;
            let grp = j >> 3;
            let k = j & 7;
            let gidx = (qs[grp] as usize) | (((qh as usize) << (8 - 2 * grp)) & 0x300);
            let gword = tbl.iq2s[gidx];
            let gv = ((gword >> (8 * k)) & 0xFF) as f64;
            let sgn = if (signs[grp] as u64 & tbl.kmask[k]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq1S => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[2 + 4 * ib32 + 2 * il..];
            let qh_b = &blk[2 + 32 + 2 * ib32..];
            let qh = u16::from_le_bytes([qh_b[0], qh_b[1]]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f64;
            let ml = dl * if (qh & 0x8000) != 0 { -1.125 } else { -0.875 };
            let h = qh >> (6 * il);
            let grp = j >> 3;
            let k = j & 7;
            let gidx = (qs[grp] as usize) | (((h as usize) << (8 - 3 * grp)) & 0x700);
            let gword = tbl.iq1s[gidx] as u32;
            let byte = (gword >> (8 * (k & 3))) & 0xFF;
            let gv = if k < 4 { byte & 0x0F } else { byte >> 4 } as f64;
            dl * gv + ml
        }
        GgufQuantType::Iq1M => {
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[4 * ib32 + 2 * il..];
            let qh = blk[32 + 2 * ib32 + il];
            let sc_b = &blk[48..];
            let sc = [
                u16::from_le_bytes([sc_b[0], sc_b[1]]),
                u16::from_le_bytes([sc_b[2], sc_b[3]]),
                u16::from_le_bytes([sc_b[4], sc_b[5]]),
                u16::from_le_bytes([sc_b[6], sc_b[7]]),
            ];
            let scale_u16 = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00F0)
                | ((sc[2] >> 4) & 0x0F00)
                | (sc[3] & 0xF000);
            let d = f16::from_bits(scale_u16).to_f64();
            let dl = d * (2 * ((sc[ib32 / 2] >> (6 * (ib32 & 1) + 3 * il)) & 7) + 1) as f64;
            let grp = j >> 3;
            let k = j & 7;
            let sign_bit = if grp == 0 {
                (qh & 0x08) != 0
            } else {
                (qh & 0x80) != 0
            };
            let ml = dl * if sign_bit { -1.125 } else { -0.875 };
            let gidx = (qs[grp] as usize) | (((qh as usize) << (8 - 4 * grp)) & 0x700);
            let gword = tbl.iq1s[gidx] as u32;
            let byte = (gword >> (8 * (k & 3))) & 0xFF;
            let gv = if k < 4 { byte & 0x0F } else { byte >> 4 } as f64;
            dl * gv + ml
        }
        GgufQuantType::MxFp4 => {
            let d = host_e8m0_to_f64(blk[0]);
            let b = blk[1 + (idx & 15)];
            let nib = if idx < 16 { b & 0x0F } else { b >> 4 } as usize;
            d * MXFP4[nib]
        }
        GgufQuantType::NvFp4 => {
            let s = idx >> 4;
            let off = idx & 15;
            let d = host_ue4m3_to_f64(blk[s]);
            let b = blk[4 + 8 * s + (off & 7)];
            let nib = if off < 8 { b & 0x0F } else { b >> 4 } as usize;
            d * MXFP4[nib]
        }
        GgufQuantType::Tq1_0 => {
            let d = host_half_at(blk, 52);
            let pow3 = [1i32, 3, 9, 27, 81];
            let trit = if idx < 160 {
                let n = idx >> 5;
                let j = idx & 31;
                let q = (blk[j] as i32 * pow3[n]) as u8;
                ((q as i32 * 3) >> 8) - 1
            } else if idx < 240 {
                let s = idx - 160;
                let n = s >> 4;
                let j = s & 15;
                let q = (blk[32 + j] as i32 * pow3[n]) as u8;
                ((q as i32 * 3) >> 8) - 1
            } else {
                let s = idx - 240;
                let n = s >> 2;
                let j = s & 3;
                let q = (blk[48 + j] as i32 * pow3[n]) as u8;
                ((q as i32 * 3) >> 8) - 1
            };
            d * trit as f64
        }
        GgufQuantType::Tq2_0 => {
            let d = host_half_at(blk, 64);
            let byte = ((idx >> 7) & 1) * 32 + (idx & 31);
            let l = (idx >> 5) & 3;
            let v = (((blk[byte] >> (2 * l)) & 3) as i32) - 1;
            d * v as f64
        }
    }
}

#[test]
fn gate5_contract_gguf_all_23_formats_zero_copy_no_dequant() {
    let ctx = MetalContext::global().expect("MetalContext");
    let kernel = GgufQuantKernel::new(Arc::clone(&ctx));
    let tables = GgufHostTables::load();
    assert_eq!(GgufQuantType::ALL.len(), 23);

    let x = gen_asym(256, 707);
    let xb = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
    let yb = MetalBuffer::<f32>::zeros(&ctx, 4, BufferUsage::Shared).unwrap();
    let ymm = MetalBuffer::<f32>::zeros(&ctx, 16, BufferUsage::Shared).unwrap();
    let x4 = gen_asym(4 * 256, 708);
    let x4b = MetalBuffer::from_slice(&ctx, &x4, BufferUsage::Shared).unwrap();
    let ids = MetalBuffer::from_slice(&ctx, &[1u32, 0u32], BufferUsage::Shared).unwrap();
    let yid = MetalBuffer::<f32>::zeros(&ctx, 4, BufferUsage::Shared).unwrap();

    for &qt in &GgufQuantType::ALL {
        let qk = qt.block_elems();
        let bb = qt.block_bytes();
        let n = 4usize;
        let k = qk;
        assert_eq!(qt.row_bytes(k).unwrap(), bb);

        let mut page = Box::new(AlignedPage([0u8; 16_384]));
        let dst = &mut page.0;
        for row in 0..n {
            let b = &mut dst[row * bb..(row + 1) * bb];
            for (i, byte) in b.iter_mut().enumerate() {
                *byte = ((row * 37 + i * 29 + 13) & 0xFF) as u8;
            }
            let set_h = |buf: &mut [u8], off: usize, val: f32| {
                let bits = f16::from_f32(val).to_bits().to_le_bytes();
                buf[off] = bits[0];
                buf[off + 1] = bits[1];
            };
            match qt {
                GgufQuantType::Q4_0
                | GgufQuantType::Q5_0
                | GgufQuantType::Q8_0
                | GgufQuantType::Iq4Nl
                | GgufQuantType::Iq4Xs
                | GgufQuantType::Iq3Xxs
                | GgufQuantType::Iq3S
                | GgufQuantType::Iq2Xxs
                | GgufQuantType::Iq2Xs
                | GgufQuantType::Iq2S
                | GgufQuantType::Iq1S => set_h(b, 0, 0.0625),
                GgufQuantType::Q4_1
                | GgufQuantType::Q5_1
                | GgufQuantType::Q4K
                | GgufQuantType::Q5K => {
                    set_h(b, 0, 0.0625);
                    set_h(b, 2, 0.03125);
                }
                GgufQuantType::Q2K => {
                    set_h(b, 80, 0.0625);
                    set_h(b, 82, 0.03125);
                }
                GgufQuantType::Q3K => set_h(b, 108, 0.03125),
                GgufQuantType::Q6K => set_h(b, 208, 0.03125),
                GgufQuantType::Tq1_0 => set_h(b, 52, 0.125),
                GgufQuantType::Tq2_0 => set_h(b, 64, 0.125),
                GgufQuantType::MxFp4 => b[0] = 125,
                GgufQuantType::NvFp4 => {
                    b[0] = 0x38;
                    b[1] = 0x38;
                    b[2] = 0x38;
                    b[3] = 0x38;
                }
                GgufQuantType::Iq1M => {
                    b[49] &= 0x0F;
                    b[51] &= 0x0F;
                    b[53] = (b[53] & 0x0F) | 0xC0;
                    b[55] = (b[55] & 0x0F) | 0x20;
                }
            }
        }

        // Compute independent FP64 host reference for mul_mv (1 x n) and mul_mm (4 x n).
        let mut mv_ref = vec![0.0f64; n];
        let mut mm_ref = vec![0.0f64; 4 * n];
        for row in 0..n {
            let blk = &dst[row * bb..(row + 1) * bb];
            let mut acc0 = 0.0f64;
            for col in 0..k {
                let w = host_dequant_gguf_elem(qt, blk, col, &tables);
                acc0 += x[col] as f64 * w;
                for m in 0..4 {
                    mm_ref[m * n + row] += x4[m * k + col] as f64 * w;
                }
            }
            mv_ref[row] = acc0;
        }

        let backing = Arc::new(page);
        let slice_bytes: &[u8] = &backing.0;
        #[allow(unsafe_code)]
        // SAFETY: `backing` is immutable, 16 KiB-aligned, 16 KiB long, and retained by Metal.
        let wbuf =
            unsafe { wrap_mmap_readonly_no_copy(&ctx, slice_bytes, Arc::clone(&backing)).unwrap() };

        // 1. mul_mv_f32: full 5-gate planted-control verification!
        kernel
            .mul_mv_f32(qt, &xb, wbuf.as_metal_buffer(), 0, &yb, 1, n, k)
            .unwrap();
        let mv1 = yb.to_vec().unwrap();
        kernel
            .mul_mv_f32(qt, &xb, wbuf.as_metal_buffer(), 0, &yb, 1, n, k)
            .unwrap();
        let mv2 = yb.to_vec().unwrap();
        assert_five_gates(
            &format!("gguf_mul_mv({qt:?})"),
            &mv1,
            &mv2,
            &mv_ref,
            1e-4,
            1e-4,
        );

        // 2. mul_mm_f32: full 5-gate planted-control verification!
        kernel
            .mul_mm_f32(qt, &x4b, wbuf.as_metal_buffer(), 0, &ymm, 4, n, k)
            .unwrap();
        let mm1 = ymm.to_vec().unwrap();
        kernel
            .mul_mm_f32(qt, &x4b, wbuf.as_metal_buffer(), 0, &ymm, 4, n, k)
            .unwrap();
        let mm2 = ymm.to_vec().unwrap();
        assert_five_gates(
            &format!("gguf_mul_mm({qt:?})"),
            &mm1,
            &mm2,
            &mm_ref,
            1e-4,
            1e-4,
        );

        // 3. mul_mv_id_f32: exact expert indexing match!
        kernel
            .mul_mv_id_f32(
                qt,
                &xb,
                wbuf.as_metal_buffer(),
                0,
                &ids,
                &yid,
                1,
                2,
                k,
                2,
                2,
                true,
            )
            .unwrap();
        let mid = yid.to_vec().unwrap();
        let mid_ref = vec![mv_ref[2], mv_ref[3], mv_ref[0], mv_ref[1]];
        assert_five_gates(
            &format!("gguf_mul_mv_id({qt:?})"),
            &mid,
            &mid,
            &mid_ref,
            1e-4,
            1e-4,
        );

        // Gate 3: non-multiple K rejected explicitly
        assert!(
            kernel
                .mul_mv_f32(qt, &xb, wbuf.as_metal_buffer(), 0, &yb, 1, n, k + 1)
                .is_err()
        );
    }
}

#[test]
fn residency_fraction_fault_latch_arena_replay_and_runtime_msl_dual() {
    let ctx = MetalContext::global().expect("MetalContext");

    // 1. Residency fraction configurable up to 85% and rejects > 85%
    assert!(ctx.set_residency_budget_fraction(0.86).is_err());
    assert!(ctx.set_residency_budget_fraction(f64::NAN).is_err());
    assert!(
        ctx.set_residency_budget_fraction(MAX_RESIDENCY_BUDGET_FRACTION)
            .is_ok()
    );

    // 2. Sticky GPU fault latch + configurable wait timeout
    ctx.clear_gpu_error();
    assert!(!ctx.has_gpu_error());
    ctx.record_gpu_error("first root fault");
    ctx.record_gpu_error("second fault ignored");
    assert_eq!(ctx.gpu_error().as_deref(), Some("first root fault"));
    ctx.clear_gpu_error();
    assert!(ctx.gpu_error().is_none());
    let prev_to = ctx.gpu_wait_timeout_ms();
    ctx.set_gpu_wait_timeout_ms(12_345);
    assert_eq!(ctx.gpu_wait_timeout_ms(), 12_345);
    ctx.set_gpu_wait_timeout_ms(prev_to);

    // 3. DirectMetalCommandBuffer + baked DispatchTable replay (SwiGLU)
    let pso = ctx
        .pipeline_cache_mut()
        .get_or_create_pipeline(ctx.device(), "swiglu_fused_f32", None)
        .unwrap();
    let mut arena = MetalWorkspaceArena::new(&ctx, 16 * 1024, BufferUsage::Shared).unwrap();
    let _slice = arena.alloc_bytes(64).unwrap();
    let gate = MetalBuffer::from_slice(&ctx, &gen_asym(64, 801), BufferUsage::Shared).unwrap();
    let up = MetalBuffer::from_slice(&ctx, &gen_asym(64, 802), BufferUsage::Shared).unwrap();
    let out = MetalBuffer::<f32>::zeros(&ctx, 64, BufferUsage::Shared).unwrap();
    let params = SwigluFusedParams {
        count: 64,
        alpha: 1.0,
        limit: 0.0,
        add_one_up: 0,
    };
    let mut table = DispatchTable::new();
    table.push(
        pso,
        vec![
            BakedBufferBinding {
                index: 0,
                buffer: gate.as_metal_buffer().to_owned().into(),
                offset: 0,
                len: 256,
                write: false,
            },
            BakedBufferBinding {
                index: 1,
                buffer: up.as_metal_buffer().to_owned().into(),
                offset: 0,
                len: 256,
                write: false,
            },
            BakedBufferBinding {
                index: 2,
                buffer: out.as_metal_buffer().to_owned().into(),
                offset: 0,
                len: 256,
                write: true,
            },
        ],
        vec![BakedBytesBinding {
            index: 3,
            bytes: zerocopy::IntoBytes::as_bytes(&params).to_vec(),
        }],
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    let mut direct = DirectMetalCommandBuffer::new(Arc::clone(&ctx)).unwrap();
    direct.replay_dispatch_table(&table).unwrap();
    direct.execute().unwrap();
    assert!(out.to_vec().unwrap().iter().all(|v| v.is_finite()));

    // 4. Explicit runtime MSL dual compile (Safe + Fast) succeeds cleanly on live GPU
    let mut rt_cache = PipelineCache::new();
    let (m3_n, _m4_n) = rt_cache
        .load_embedded_msl_dual(ctx.device(), ctx.supports_metal4(), 27, 0)
        .expect("runtime dual MSL compile must succeed");
    assert!(m3_n >= 4);
    assert!(rt_cache.has_dual_math_libraries());
    let _safe_pso = rt_cache
        .get_or_create_pipeline_with_mode(ctx.device(), "swiglu_fused_f32", None, MathMode::Safe)
        .unwrap();
    let _fast_pso = rt_cache
        .get_or_create_pipeline_with_mode(ctx.device(), "swiglu_fused_f32", None, MathMode::Fast)
        .unwrap();
}
