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

mod arena_residency;
mod gguf_quant;
mod norm_attn;
