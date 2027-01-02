//! Importance-weighted quantizers for the IQ1–IQ3 codebook formats
//! (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).
//!
//! Every encoder targets the exact bit layout and arithmetic order decoded by
//! [`crate::iq_dequant`], using the checksum-pinned codebooks in
//! [`crate::iq_grids`].
//!
//! ## Fast exact grid search
//!
//! Every codebook splits cleanly into two halves whose per-coordinate weighted
//! squared errors can be pre-summed into tiny L1-resident tables:
//!
//! - **IQ2** (`{8, 25, 43}^8`): split into two 4-tuples (`3^4 = 81` floats each).
//! - **IQ1** (`{-1, 0, 1}^8`): split into two 4-tuples (`3^4 = 81` floats each).
//! - **IQ3** (8 magnitudes in 4-tuples): split into two pairs (`8^2 = 64` floats each).
//!
//! Evaluating every entry in the codebook then reduces to a single addition and
//! compare (`lo_cost[lo] + hi_cost[hi]`), yielding the **globally optimal**
//! grid point under arbitrary importance weights `w[k]` with no approximation.
//!
//! ## Scale optimization
//!
//! All seven formats share the same odd-integer sub-block scale model:
//!
//! `dl_j = d_eff * (2 * sc_j + 1)`, with `sc_j in 0..=sc_max`.
//!
//! Each block runs:
//! 1. Per-sub-block geometric scale search (anchored at both RMS and max) with
//!    weighted least-squares refinement `dl* = sum(w x q) / sum(w q^2)`.
//! 2. Joint super-block `f16` scale search weighted by the exact Hessian
//!    coefficient `sum(w q^2)`.
//! 3. Final re-encoding under the exact decoded `f16` scale with a `{-1, 0, +1}`
//!    coordinate refinement on each sub-block scale `sc_j`.

#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

use half::f16;

use crate::iq_dequant::{IQ1S_DELTA, f16_to_f32};
use crate::iq_grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use crate::quantize::GROUP_MAX_EPS;

/// Super-block size for all IQ1–IQ3 formats.
const QK_K: usize = 256;

/// Magnitude alphabet shared by `IQ2_XXS`, `IQ2_XS`, and `IQ2_S`.
const IQ2_VALS: [f32; 3] = [8.0, 25.0, 43.0];
const IQ2_VALS_SQ: [f32; 3] = [64.0, 625.0, 1849.0];

/// Magnitude alphabet of `IQ3_XXS`.
const IQ3XXS_VALS: [f32; 8] = [4.0, 12.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0];
const IQ3XXS_VALS_SQ: [f32; 8] = [16.0, 144.0, 400.0, 784.0, 1296.0, 1936.0, 2704.0, 3844.0];

/// Magnitude alphabet of `IQ3_S`.
const IQ3S_VALS: [f32; 8] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0];
const IQ3S_VALS_SQ: [f32; 8] = [1.0, 9.0, 25.0, 49.0, 81.0, 121.0, 169.0, 225.0];

/// Maximum finite `f16` value, used to clamp scales against overflow.
const F16_MAX: f32 = 65504.0;

// =============================================================================
// Precomputed split-tuple lookup tables
// =============================================================================

struct GridTable8 {
    /// `(lo_code, hi_code)` in `0..81`, encoding the two 4-element halves in base 3.
    halves: Vec<[u8; 2]>,
    /// Unpacked element values for WLS scale refinement and exact error evaluation.
    vals: Vec<[f32; 8]>,
}

struct GridTable4 {
    /// `(lo_code, hi_code)` in `0..64`, encoding the two 2-element halves in base 8.
    halves: Vec<[u8; 2]>,
    /// Unpacked element values for WLS scale refinement and exact error evaluation.
    vals: Vec<[f32; 4]>,
    /// 8-level magnitude alphabet and squared alphabet.
    alphabet: [f32; 8],
    alphabet_sq: [f32; 8],
    /// Typical RMS and max magnitude of the grid alphabet.
    grid_rms: f32,
    grid_max: f32,
    /// Whether signs are restricted to even-parity `KSIGNS_IQ2XS` patterns.
    even_parity: bool,
}

fn iq2_level(b: u8) -> u8 {
    match b {
        8 => 0,
        25 => 1,
        43 => 2,
        _ => 0,
    }
}

fn iq1_level(b: i8) -> u8 {
    match b {
        -1 => 0,
        0 => 1,
        1 => 2,
        _ => 1,
    }
}

fn iq3xxs_level(b: u8) -> u8 {
    match b {
        4 => 0,
        12 => 1,
        20 => 2,
        28 => 3,
        36 => 4,
        44 => 5,
        52 => 6,
        62 => 7,
        _ => 0,
    }
}

fn iq3s_level(b: u8) -> u8 {
    ((b.saturating_sub(1)) >> 1).min(7)
}

fn build_table_iq2(grid: &[u64]) -> GridTable8 {
    let mut halves = Vec::with_capacity(grid.len());
    let mut vals = Vec::with_capacity(grid.len());
    for &entry in grid {
        let bytes = entry.to_le_bytes();
        let mut lo = 0u8;
        let mut hi = 0u8;
        let mut v = [0.0f32; 8];
        let mut pow = 1u8;
        for k in 0..4 {
            let l0 = iq2_level(bytes[k]);
            let l1 = iq2_level(bytes[k + 4]);
            lo += l0 * pow;
            hi += l1 * pow;
            v[k] = f32::from(bytes[k]);
            v[k + 4] = f32::from(bytes[k + 4]);
            pow *= 3;
        }
        halves.push([lo, hi]);
        vals.push(v);
    }
    GridTable8 { halves, vals }
}

fn build_table_iq1(grid: &[u64]) -> GridTable8 {
    let mut halves = Vec::with_capacity(grid.len());
    let mut vals = Vec::with_capacity(grid.len());
    for &entry in grid {
        let bytes = entry.to_le_bytes();
        let mut lo = 0u8;
        let mut hi = 0u8;
        let mut v = [0.0f32; 8];
        let mut pow = 1u8;
        for k in 0..4 {
            let b0 = bytes[k] as i8;
            let b1 = bytes[k + 4] as i8;
            lo += iq1_level(b0) * pow;
            hi += iq1_level(b1) * pow;
            v[k] = f32::from(b0);
            v[k + 4] = f32::from(b1);
            pow *= 3;
        }
        halves.push([lo, hi]);
        vals.push(v);
    }
    GridTable8 { halves, vals }
}

fn build_table_iq3(
    grid: &[u32],
    level_fn: fn(u8) -> u8,
    alphabet: [f32; 8],
    alphabet_sq: [f32; 8],
    grid_rms: f32,
    grid_max: f32,
    even_parity: bool,
) -> GridTable4 {
    let mut halves = Vec::with_capacity(grid.len());
    let mut vals = Vec::with_capacity(grid.len());
    for &entry in grid {
        let bytes = entry.to_le_bytes();
        let lo = level_fn(bytes[0]) + 8 * level_fn(bytes[1]);
        let hi = level_fn(bytes[2]) + 8 * level_fn(bytes[3]);
        halves.push([lo, hi]);
        vals.push([
            f32::from(bytes[0]),
            f32::from(bytes[1]),
            f32::from(bytes[2]),
            f32::from(bytes[3]),
        ]);
    }
    GridTable4 {
        halves,
        vals,
        alphabet,
        alphabet_sq,
        grid_rms,
        grid_max,
        even_parity,
    }
}

fn iq2xxs_table() -> &'static GridTable8 {
    static T: OnceLock<GridTable8> = OnceLock::new();
    T.get_or_init(|| build_table_iq2(&IQ2XXS_GRID))
}

fn iq2xs_table() -> &'static GridTable8 {
    static T: OnceLock<GridTable8> = OnceLock::new();
    T.get_or_init(|| build_table_iq2(&IQ2XS_GRID))
}

fn iq2s_table() -> &'static GridTable8 {
    static T: OnceLock<GridTable8> = OnceLock::new();
    T.get_or_init(|| build_table_iq2(&IQ2S_GRID))
}

fn iq3xxs_table() -> &'static GridTable4 {
    static T: OnceLock<GridTable4> = OnceLock::new();
    T.get_or_init(|| {
        build_table_iq3(
            &IQ3XXS_GRID,
            iq3xxs_level,
            IQ3XXS_VALS,
            IQ3XXS_VALS_SQ,
            IQ3XXS_GRID_RMS,
            IQ3XXS_GRID_MAX,
            true,
        )
    })
}

fn iq3s_table() -> &'static GridTable4 {
    static T: OnceLock<GridTable4> = OnceLock::new();
    T.get_or_init(|| {
        build_table_iq3(
            &IQ3S_GRID,
            iq3s_level,
            IQ3S_VALS,
            IQ3S_VALS_SQ,
            IQ3S_GRID_RMS,
            IQ3S_GRID_MAX,
            false,
        )
    })
}

fn iq1s_table() -> &'static GridTable8 {
    static T: OnceLock<GridTable8> = OnceLock::new();
    T.get_or_init(|| build_table_iq1(&IQ1S_GRID))
}

// =============================================================================
// Split-tuple search helpers
// =============================================================================

#[inline]
fn build_base3_half(c: &[[f32; 3]; 4], out: &mut [f32; 81]) {
    let mut p01 = [0.0f32; 9];
    let mut p23 = [0.0f32; 9];
    for b in 0..3 {
        let cb1 = c[1][b];
        let cb3 = c[3][b];
        let base = 3 * b;
        for a in 0..3 {
            p01[base + a] = c[0][a] + cb1;
            p23[base + a] = c[2][a] + cb3;
        }
    }
    for hi in 0..9 {
        let hv = p23[hi];
        let base = 9 * hi;
        for lo in 0..9 {
            out[base + lo] = p01[lo] + hv;
        }
    }
}

#[inline]
fn scan_table8(table: &GridTable8, lo_cost: &[f32; 81], hi_cost: &[f32; 81]) -> usize {
    // 4-accumulator unrolled argmin breaks the loop-carried dependency chain
    // while preserving exact first-minimum tie-breaking (`cost < best` in index order).
    let (mut b0, mut i0) = (f32::INFINITY, 0usize);
    let (mut b1, mut i1) = (f32::INFINITY, 0usize);
    let (mut b2, mut i2) = (f32::INFINITY, 0usize);
    let (mut b3, mut i3) = (f32::INFINITY, 0usize);

    let (chunks, tail) = table.halves.as_chunks::<4>();
    for (c, quad) in chunks.iter().enumerate() {
        let base = c * 4;
        let c0 = lo_cost[usize::from(quad[0][0])] + hi_cost[usize::from(quad[0][1])];
        let c1 = lo_cost[usize::from(quad[1][0])] + hi_cost[usize::from(quad[1][1])];
        let c2 = lo_cost[usize::from(quad[2][0])] + hi_cost[usize::from(quad[2][1])];
        let c3 = lo_cost[usize::from(quad[3][0])] + hi_cost[usize::from(quad[3][1])];
        if c0 < b0 {
            b0 = c0;
            i0 = base;
        }
        if c1 < b1 {
            b1 = c1;
            i1 = base + 1;
        }
        if c2 < b2 {
            b2 = c2;
            i2 = base + 2;
        }
        if c3 < b3 {
            b3 = c3;
            i3 = base + 3;
        }
    }

    let mut best_cost = b0;
    let mut best_idx = i0;
    for (c, idx) in [(b1, i1), (b2, i2), (b3, i3)] {
        if c < best_cost || (c == best_cost && idx < best_idx) {
            best_cost = c;
            best_idx = idx;
        }
    }

    let tail_base = chunks.len() * 4;
    for (k, &[lo, hi]) in tail.iter().enumerate() {
        let cost = lo_cost[usize::from(lo)] + hi_cost[usize::from(hi)];
        if cost < best_cost {
            best_cost = cost;
            best_idx = tail_base + k;
        }
    }
    best_idx
}

#[inline]
fn build_base8_half(c: &[[f32; 8]; 2], out: &mut [f32; 64]) {
    for b in 0..8 {
        let cb = c[1][b];
        let base = 8 * b;
        for a in 0..8 {
            out[base + a] = c[0][a] + cb;
        }
    }
}

#[inline]
fn scan_table4(table: &GridTable4, lo_cost: &[f32; 64], hi_cost: &[f32; 64]) -> usize {
    let (mut b0, mut i0) = (f32::INFINITY, 0usize);
    let (mut b1, mut i1) = (f32::INFINITY, 0usize);
    let (mut b2, mut i2) = (f32::INFINITY, 0usize);
    let (mut b3, mut i3) = (f32::INFINITY, 0usize);

    let (chunks, tail) = table.halves.as_chunks::<4>();
    for (c, quad) in chunks.iter().enumerate() {
        let base = c * 4;
        let c0 = lo_cost[usize::from(quad[0][0])] + hi_cost[usize::from(quad[0][1])];
        let c1 = lo_cost[usize::from(quad[1][0])] + hi_cost[usize::from(quad[1][1])];
        let c2 = lo_cost[usize::from(quad[2][0])] + hi_cost[usize::from(quad[2][1])];
        let c3 = lo_cost[usize::from(quad[3][0])] + hi_cost[usize::from(quad[3][1])];
        if c0 < b0 {
            b0 = c0;
            i0 = base;
        }
        if c1 < b1 {
            b1 = c1;
            i1 = base + 1;
        }
        if c2 < b2 {
            b2 = c2;
            i2 = base + 2;
        }
        if c3 < b3 {
            b3 = c3;
            i3 = base + 3;
        }
    }

    let mut best_cost = b0;
    let mut best_idx = i0;
    for (c, idx) in [(b1, i1), (b2, i2), (b3, i3)] {
        if c < best_cost || (c == best_cost && idx < best_idx) {
            best_cost = c;
            best_idx = idx;
        }
    }

    let tail_base = chunks.len() * 4;
    for (k, &[lo, hi]) in tail.iter().enumerate() {
        let cost = lo_cost[usize::from(lo)] + hi_cost[usize::from(hi)];
        if cost < best_cost {
            best_cost = cost;
            best_idx = tail_base + k;
        }
    }
    best_idx
}

/// Sanitize a 256-element block and its optional importance weights.
///
/// Non-finite inputs are mapped to zero with zero weight so they cannot poison
/// block scales or adjacent blocks. Returns `false` if the block is effectively
/// all zero (in which case the caller writes an all-zero block).
fn prepare_block(
    xb: &[f32; QK_K],
    qw: Option<&[f32]>,
    x: &mut [f32; QK_K],
    w: &mut [f32; QK_K],
) -> bool {
    let mut amax = 0.0f32;
    let mut w_sum = 0.0f32;
    let mut wx2_sum = 0.0f32;
    for i in 0..QK_K {
        let v = xb[i];
        if v.is_finite() {
            x[i] = v;
            let wi = qw.map_or(1.0, |q| q[i]);
            let wi = if wi.is_finite() && wi > 0.0 { wi } else { 0.0 };
            w[i] = wi;
            let av = v.abs();
            if av > amax {
                amax = av;
            }
            w_sum += wi;
            wx2_sum += wi * v * v;
        } else {
            x[i] = 0.0;
            w[i] = 0.0;
        }
    }
    if amax < GROUP_MAX_EPS {
        return false;
    }
    // If all importance weights were zero on a non-zero block, fall back to
    // uniform weighting so we still emit a faithful representation.
    if w_sum == 0.0 || wx2_sum == 0.0 {
        for i in 0..QK_K {
            if xb[i].is_finite() {
                w[i] = 1.0;
            }
        }
    }
    true
}

/// Prepare non-negative target magnitudes and sign mask for an 8-element group.
/// When `even_parity` is true and the natural sign mask has odd popcount, the
/// element with smallest `w[k] * |x[k]|` is flipped (negated in `ax`) so the
/// grid search prefers assigning it the smallest magnitude.
#[inline]
fn prepare_signed_8(x: &[f32; 8], w: &[f32; 8], even_parity: bool) -> [f32; 8] {
    let mut ax = [0.0f32; 8];
    let mut signs = 0u8;
    for k in 0..8 {
        if x[k] < 0.0 {
            signs |= 1 << k;
            ax[k] = -x[k];
        } else {
            ax[k] = x[k];
        }
    }
    if even_parity && signs.count_ones() & 1 == 1 {
        let mut best_k = 0;
        let mut best_pen = w[0] * ax[0];
        for k in 1..8 {
            let pen = w[k] * ax[k];
            if pen < best_pen {
                best_pen = pen;
                best_k = k;
            }
        }
        ax[best_k] = -ax[best_k];
    }
    ax
}

/// Compute the optimal 8-bit sign mask for fixed magnitudes `g`.
/// When `even_parity` is true, bit 7 equals the parity of bits `0..7` so that
/// `KSIGNS_IQ2XS[(mask & 0x7f) as usize] == mask`.
#[inline]
fn optimal_signs_8(x: &[f32; 8], w: &[f32; 8], g: &[f32; 8], even_parity: bool) -> u8 {
    let mut signs = 0u8;
    for k in 0..8 {
        if x[k] < 0.0 {
            signs |= 1 << k;
        }
    }
    if even_parity && signs.count_ones() & 1 == 1 {
        let mut best_k = 0;
        let mut best_pen = w[0] * g[0] * x[0].abs();
        for k in 1..8 {
            let pen = w[k] * g[k] * x[k].abs();
            if pen < best_pen {
                best_pen = pen;
                best_k = k;
            }
        }
        signs ^= 1 << best_k;
    }
    signs
}

/// Find the globally optimal IQ2 grid index for one 8-element group at scale `dl`.
#[inline]
fn find_best_iq2(
    table: &GridTable8,
    x: &[f32; 8],
    w: &[f32; 8],
    dl: f32,
    even_parity: bool,
) -> (usize, u8) {
    let ax = prepare_signed_8(x, w, even_parity);
    let id = 1.0 / dl;
    let mut c_lo = [[0.0f32; 3]; 4];
    let mut c_hi = [[0.0f32; 3]; 4];
    for k in 0..4 {
        let y0 = ax[k] * id;
        let y1 = ax[k + 4] * id;
        let w0 = w[k];
        let w1 = w[k + 4];
        for l in 0..3 {
            let v = IQ2_VALS[l];
            let vsq = IQ2_VALS_SQ[l];
            c_lo[k][l] = w0 * (vsq - 2.0 * v * y0);
            c_hi[k][l] = w1 * (vsq - 2.0 * v * y1);
        }
    }
    let mut lo_cost = [0.0f32; 81];
    let mut hi_cost = [0.0f32; 81];
    build_base3_half(&c_lo, &mut lo_cost);
    build_base3_half(&c_hi, &mut hi_cost);
    let idx = scan_table8(table, &lo_cost, &hi_cost);
    let signs = optimal_signs_8(x, w, &table.vals[idx], even_parity);
    (idx, signs)
}

/// Find the globally optimal IQ3 grid index for one 4-element half given its
/// prepared signed target magnitudes `ax`.
#[inline]
fn find_best_iq3_half(table: &GridTable4, ax: &[f32; 4], w: &[f32; 4], id: f32) -> usize {
    let mut c_lo = [[0.0f32; 8]; 2];
    let mut c_hi = [[0.0f32; 8]; 2];
    for k in 0..2 {
        let y0 = ax[k] * id;
        let y1 = ax[k + 2] * id;
        let w0 = w[k];
        let w1 = w[k + 2];
        for l in 0..8 {
            let v = table.alphabet[l];
            let vsq = table.alphabet_sq[l];
            c_lo[k][l] = w0 * (vsq - 2.0 * v * y0);
            c_hi[k][l] = w1 * (vsq - 2.0 * v * y1);
        }
    }
    let mut lo_cost = [0.0f32; 64];
    let mut hi_cost = [0.0f32; 64];
    build_base8_half(&c_lo, &mut lo_cost);
    build_base8_half(&c_hi, &mut hi_cost);
    scan_table4(table, &lo_cost, &hi_cost)
}

/// Find the globally optimal IQ3 grid index pair and 8-bit sign mask for one
/// 8-element group at scale `dl`.
#[inline]
fn find_best_iq3_pair(
    table: &GridTable4,
    x: &[f32; 8],
    w: &[f32; 8],
    dl: f32,
) -> (usize, usize, u8) {
    let ax = prepare_signed_8(x, w, table.even_parity);
    let id = 1.0 / dl;
    let ax0: [f32; 4] = [ax[0], ax[1], ax[2], ax[3]];
    let ax1: [f32; 4] = [ax[4], ax[5], ax[6], ax[7]];
    let w0: [f32; 4] = [w[0], w[1], w[2], w[3]];
    let w1: [f32; 4] = [w[4], w[5], w[6], w[7]];
    let idx0 = find_best_iq3_half(table, &ax0, &w0, id);
    let idx1 = find_best_iq3_half(table, &ax1, &w1, id);
    let v0 = &table.vals[idx0];
    let v1 = &table.vals[idx1];
    let g = [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]];
    let signs = optimal_signs_8(x, w, &g, table.even_parity);
    (idx0, idx1, signs)
}

/// Find the globally optimal IQ1 grid index for one 8-element group at scale
/// `dl` and offset `delta` (`+0.125` or `-0.125`).
#[inline]
fn find_best_iq1(table: &GridTable8, x: &[f32; 8], w: &[f32; 8], dl: f32, delta: f32) -> usize {
    let id = 1.0 / dl;
    let mut c_lo = [[0.0f32; 3]; 4];
    let mut c_hi = [[0.0f32; 3]; 4];
    for k in 0..4 {
        let y0 = x[k] * id - delta;
        let y1 = x[k + 4] * id - delta;
        let w0 = w[k];
        let w1 = w[k + 4];
        c_lo[k] = [w0 * (1.0 + 2.0 * y0), 0.0, w0 * (1.0 - 2.0 * y0)];
        c_hi[k] = [w1 * (1.0 + 2.0 * y1), 0.0, w1 * (1.0 - 2.0 * y1)];
    }
    let mut lo_cost = [0.0f32; 81];
    let mut hi_cost = [0.0f32; 81];
    build_base3_half(&c_lo, &mut lo_cost);
    build_base3_half(&c_hi, &mut hi_cost);
    scan_table8(table, &lo_cost, &hi_cost)
}

// =============================================================================
// Shared candidate-scale generation & super-block scale quantization
// =============================================================================

/// Compute candidate continuous scales anchored at both the weighted RMS and
/// maximum absolute magnitude of a sub-block.
fn candidate_scales(
    x: &[f32],
    w: &[f32],
    grid_rms: f32,
    grid_max: f32,
    rms_mults: &[f32],
    max_mults: &[f32],
    out: &mut [f32; 12],
) -> usize {
    let mut amax = 0.0f32;
    let mut w_sum = 0.0f32;
    let mut wx2 = 0.0f32;
    for i in 0..x.len() {
        let wi = w[i];
        if wi > 0.0 {
            let av = x[i].abs();
            if av > amax {
                amax = av;
            }
            w_sum += wi;
            wx2 += wi * x[i] * x[i];
        }
    }
    if amax < GROUP_MAX_EPS || w_sum == 0.0 || wx2 == 0.0 {
        return 0;
    }
    let rms = (wx2 / w_sum).sqrt();
    let base_rms = rms / grid_rms;
    let base_max = amax / grid_max;
    let mut n = 0usize;
    for &m in rms_mults {
        let c = base_rms * m;
        if c > 0.0 && c.is_finite() && n < out.len() {
            out[n] = c;
            n += 1;
        }
    }
    for &m in max_mults {
        let c = base_max * m;
        if c > 0.0 && c.is_finite() && n < out.len() {
            // Skip near-duplicates to avoid redundant grid scans.
            if out[..n].iter().all(|&prev| (c - prev).abs() > 0.05 * prev) {
                out[n] = c;
                n += 1;
            }
        }
    }
    n
}

/// Convert a positive `d_raw` into a clamped, finite `f16` and its exact decoded
/// `f32` value divided by `d_factor`.
#[inline]
fn quantize_super_d(d_eff: f32, d_factor: f32) -> (f16, f32) {
    let raw = d_eff * d_factor;
    if !raw.is_finite() || raw <= 0.0 {
        return (f16::ZERO, 0.0);
    }
    let clamped = raw.min(F16_MAX);
    let h = f16::from_f32(clamped);
    let decoded = f16_to_f32(h.to_bits()) / d_factor;
    (h, decoded)
}

/// Jointly fit the shared `f16` super-block scale `d` and integer sub-block
/// scales `sc_j in 0..=sc_max` minimizing `sum_j sub_w[j] * (d_eff*(2*sc_j+1) - ideal_dl[j])^2`.
fn fit_super_scale<const NB: usize>(
    ideal_dl: &[f32; NB],
    sub_w: &[f32; NB],
    sc_max: i32,
    d_factor: f32,
) -> (f16, f32, [u8; NB]) {
    let mut max_dl = 0.0f32;
    let mut min_dl = f32::INFINITY;
    for j in 0..NB {
        if sub_w[j] > 0.0 && ideal_dl[j] > 0.0 && ideal_dl[j].is_finite() {
            if ideal_dl[j] > max_dl {
                max_dl = ideal_dl[j];
            }
            if ideal_dl[j] < min_dl {
                min_dl = ideal_dl[j];
            }
        }
    }
    if max_dl <= 0.0 || !max_dl.is_finite() {
        return (f16::ZERO, 0.0, [0u8; NB]);
    }
    let m_max = (2 * sc_max + 1) as f32;
    let d_base = max_dl / m_max;
    // Also allow the upper end to be anchored near min_dl when one outlier
    // sub-block is much larger than the rest.
    let d_lo = (d_base * 0.60).max(min_dl / m_max);
    let d_hi = (d_base * 1.50).max(d_lo);

    let mut best_loss = f32::INFINITY;
    let mut best_h = f16::ZERO;
    let mut best_deff = 0.0f32;
    let mut best_sc = [0u8; NB];

    const STEPS: usize = 16;
    for step in 0..=STEPS {
        let t = step as f32 / STEPS as f32;
        let d_try = d_lo + t * (d_hi - d_lo);
        let (h, deff) = quantize_super_d(d_try, d_factor);
        if deff == 0.0 {
            continue;
        }
        let mut sc = [0u8; NB];
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for j in 0..NB {
            if sub_w[j] <= 0.0 || ideal_dl[j] <= 0.0 {
                continue;
            }
            let s = ((ideal_dl[j] / deff - 1.0) * 0.5)
                .round()
                .clamp(0.0, sc_max as f32) as i32;
            sc[j] = s as u8;
            let mult = (2 * s + 1) as f32;
            num += sub_w[j] * mult * ideal_dl[j];
            den += sub_w[j] * mult * mult;
        }
        // Refine `d_eff` by WLS for this discrete `sc` assignment.
        let (h_ref, deff_ref) = if den > 0.0 {
            quantize_super_d(num / den, d_factor)
        } else {
            (h, deff)
        };
        let (h_cand, deff_cand) = if deff_ref > 0.0 {
            (h_ref, deff_ref)
        } else {
            (h, deff)
        };
        let mut loss = 0.0f32;
        for j in 0..NB {
            if sub_w[j] <= 0.0 || ideal_dl[j] <= 0.0 {
                continue;
            }
            let dl_q = deff_cand * (2 * i32::from(sc[j]) + 1) as f32;
            let diff = dl_q - ideal_dl[j];
            loss += sub_w[j] * diff * diff;
        }
        if loss < best_loss {
            best_loss = loss;
            best_h = h_cand;
            best_deff = deff_cand;
            best_sc = sc;
        }
    }

    (best_h, best_deff, best_sc)
}

/// Evaluate weighted least-squares error and optimal scale for signed IQ2/IQ3
/// assignments across a sub-block.
#[inline]
fn wls_signed(sum_wxq: f32, sum_wq2: f32, sum_wx2: f32) -> (f32, f32) {
    if sum_wq2 <= 0.0 || sum_wxq <= 0.0 {
        return (0.0, sum_wx2);
    }
    let dl = sum_wxq / sum_wq2;
    let err = (sum_wx2 - dl * sum_wxq).max(0.0);
    (dl, err)
}

// =============================================================================
// IQ2 family (IQ2_XXS, IQ2_XS, IQ2_S)
// =============================================================================

const IQ2_RMS_MULTS: [f32; 5] = [0.65, 0.82, 1.0, 1.22, 1.50];
const IQ2_MAX_MULTS: [f32; 4] = [0.75, 0.90, 1.05, 1.25];
const IQ2_GRID_RMS: f32 = 16.5;
const IQ2_GRID_MAX: f32 = 43.0;

#[inline]
fn encode_iq2_subblock<const NG: usize>(
    table: &GridTable8,
    x: &[f32],
    w: &[f32],
    dl: f32,
    even_parity: bool,
    gidx: &mut [usize; NG],
    signs: &mut [u8; NG],
) -> (f32, f32, f32) {
    let mut sum_wxq = 0.0f32;
    let mut sum_wq2 = 0.0f32;
    let mut err = 0.0f32;
    for l in 0..NG {
        let xg: [f32; 8] = x[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
        let wg: [f32; 8] = w[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
        let (idx, mask) = find_best_iq2(table, &xg, &wg, dl, even_parity);
        gidx[l] = idx;
        signs[l] = mask;
        let v = &table.vals[idx];
        for k in 0..8 {
            let s = if (mask >> k) & 1 != 0 { -1.0 } else { 1.0 };
            let q = s * v[k];
            let wk = wg[k];
            let xk = xg[k];
            sum_wxq += wk * xk * q;
            sum_wq2 += wk * q * q;
            let diff = dl * q - xk;
            err += wk * diff * diff;
        }
    }
    (sum_wxq, sum_wq2, err)
}

fn fit_iq2_subblock<const NG: usize>(
    table: &GridTable8,
    x: &[f32],
    w: &[f32],
    even_parity: bool,
) -> (f32, f32) {
    let mut cands = [0.0f32; 12];
    let nc = candidate_scales(
        x,
        w,
        IQ2_GRID_RMS,
        IQ2_GRID_MAX,
        &IQ2_RMS_MULTS,
        &IQ2_MAX_MULTS,
        &mut cands,
    );
    if nc == 0 {
        return (0.0, 0.0);
    }
    let sum_wx2: f32 = x.iter().zip(w).map(|(&xi, &wi)| wi * xi * xi).sum();
    let mut best_dl = 0.0f32;
    let mut best_sw = 0.0f32;
    let mut best_err = f32::INFINITY;
    let mut gidx = [0usize; NG];
    let mut signs = [0u8; NG];
    for i in 0..nc {
        let (wxq, wq2, _) =
            encode_iq2_subblock::<NG>(table, x, w, cands[i], even_parity, &mut gidx, &mut signs);
        let (dl_opt, err) = wls_signed(wxq, wq2, sum_wx2);
        if err < best_err && dl_opt > 0.0 {
            best_err = err;
            best_dl = dl_opt;
            best_sw = wq2;
        }
    }
    (best_dl, best_sw)
}

fn refine_iq2_subblock<const NG: usize>(
    table: &GridTable8,
    x: &[f32],
    w: &[f32],
    deff: f32,
    sc0: u8,
    even_parity: bool,
) -> (u8, [usize; NG], [u8; NG]) {
    let mut best_sc = sc0;
    let mut best_err = f32::INFINITY;
    let mut best_gidx = [0usize; NG];
    let mut best_signs = [0u8; NG];
    for delta in [-1i32, 0, 1] {
        let s = (i32::from(sc0) + delta).clamp(0, 15) as u8;
        if delta != 0 && s == sc0 {
            continue;
        }
        let dl = deff * (2 * i32::from(s) + 1) as f32;
        let mut gidx = [0usize; NG];
        let mut signs = [0u8; NG];
        let (_, _, err) =
            encode_iq2_subblock::<NG>(table, x, w, dl, even_parity, &mut gidx, &mut signs);
        if err < best_err {
            best_err = err;
            best_sc = s;
            best_gidx = gidx;
            best_signs = signs;
        }
    }
    (best_sc, best_gidx, best_signs)
}

/// Quantize `x` to `IQ2_XXS` (66 bytes per 256-element block).
pub(crate) fn quantize_iq2_xxs(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq2xxs_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<66>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 8];
        let mut sub_w = [0.0f32; 8];
        for ib in 0..8 {
            let (dl, sw) = fit_iq2_subblock::<4>(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
                true,
            );
            ideal_dl[ib] = dl;
            sub_w[ib] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 15, 8.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        ob[0..2].copy_from_slice(&d_h.to_le_bytes());
        for ib in 0..8 {
            let (best_sc, gidx, signs) = refine_iq2_subblock::<4>(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
                deff,
                sc[ib],
                true,
            );
            let dst = &mut ob[2 + 8 * ib..2 + 8 * ib + 8];
            let mut aux32 = u32::from(best_sc) << 28;
            for l in 0..4 {
                dst[l] = gidx[l] as u8;
                aux32 |= u32::from(signs[l] & 0x7f) << (7 * l);
            }
            dst[4..8].copy_from_slice(&aux32.to_le_bytes());
        }
    }
}

/// Quantize `x` to `IQ2_XS` (74 bytes per 256-element block).
pub(crate) fn quantize_iq2_xs(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq2xs_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<74>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 16];
        let mut sub_w = [0.0f32; 16];
        for sb in 0..16 {
            let (dl, sw) = fit_iq2_subblock::<2>(
                table,
                &xc[16 * sb..16 * sb + 16],
                &wc[16 * sb..16 * sb + 16],
                true,
            );
            ideal_dl[sb] = dl;
            sub_w[sb] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 15, 8.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        ob[0..2].copy_from_slice(&d_h.to_le_bytes());
        for ib in 0..8 {
            let (sc0, g0, s0) = refine_iq2_subblock::<2>(
                table,
                &xc[32 * ib..32 * ib + 16],
                &wc[32 * ib..32 * ib + 16],
                deff,
                sc[2 * ib],
                true,
            );
            let (sc1, g1, s1) = refine_iq2_subblock::<2>(
                table,
                &xc[32 * ib + 16..32 * ib + 32],
                &wc[32 * ib + 16..32 * ib + 32],
                deff,
                sc[2 * ib + 1],
                true,
            );
            let gidx = [g0[0], g0[1], g1[0], g1[1]];
            let signs = [s0[0], s0[1], s1[0], s1[1]];
            let base = 2 + 8 * ib;
            for l in 0..4 {
                let q = (gidx[l] as u16 & 511) | ((u16::from(signs[l] & 0x7f)) << 9);
                ob[base + 2 * l..base + 2 * l + 2].copy_from_slice(&q.to_le_bytes());
            }
            ob[66 + ib] = (sc0 & 0x0f) | ((sc1 & 0x0f) << 4);
        }
    }
}

/// Quantize `x` to `IQ2_S` (82 bytes per 256-element block).
pub(crate) fn quantize_iq2_s(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq2s_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<82>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 16];
        let mut sub_w = [0.0f32; 16];
        for sb in 0..16 {
            let (dl, sw) = fit_iq2_subblock::<2>(
                table,
                &xc[16 * sb..16 * sb + 16],
                &wc[16 * sb..16 * sb + 16],
                false,
            );
            ideal_dl[sb] = dl;
            sub_w[sb] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 15, 8.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        ob[0..2].copy_from_slice(&d_h.to_le_bytes());
        for ib in 0..8 {
            let (sc0, g0, s0) = refine_iq2_subblock::<2>(
                table,
                &xc[32 * ib..32 * ib + 16],
                &wc[32 * ib..32 * ib + 16],
                deff,
                sc[2 * ib],
                false,
            );
            let (sc1, g1, s1) = refine_iq2_subblock::<2>(
                table,
                &xc[32 * ib + 16..32 * ib + 32],
                &wc[32 * ib + 16..32 * ib + 32],
                deff,
                sc[2 * ib + 1],
                false,
            );
            let gidx = [g0[0], g0[1], g1[0], g1[1]];
            let signs = [s0[0], s0[1], s1[0], s1[1]];
            let base = 4 * ib;
            let mut h = 0u8;
            for l in 0..4 {
                ob[2 + base + l] = (gidx[l] & 0xff) as u8;
                ob[34 + base + l] = signs[l];
                h |= (((gidx[l] >> 8) & 3) as u8) << (2 * l);
            }
            ob[66 + ib] = h;
            ob[74 + ib] = (sc0 & 0x0f) | ((sc1 & 0x0f) << 4);
        }
    }
}

// =============================================================================
// IQ3 family (IQ3_XXS, IQ3_S)
// =============================================================================

const IQ3_RMS_MULTS: [f32; 5] = [0.65, 0.82, 1.0, 1.22, 1.50];
const IQ3_MAX_MULTS: [f32; 4] = [0.75, 0.90, 1.05, 1.25];
const IQ3XXS_GRID_RMS: f32 = 22.0;
const IQ3XXS_GRID_MAX: f32 = 62.0;
const IQ3S_GRID_RMS: f32 = 5.5;
const IQ3S_GRID_MAX: f32 = 15.0;

#[inline]
fn encode_iq3_subblock(
    table: &GridTable4,
    x: &[f32],
    w: &[f32],
    dl: f32,
    gidx: &mut [usize; 8],
    signs: &mut [u8; 4],
) -> (f32, f32, f32) {
    let mut sum_wxq = 0.0f32;
    let mut sum_wq2 = 0.0f32;
    let mut err = 0.0f32;
    for l in 0..4 {
        let xg: [f32; 8] = x[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
        let wg: [f32; 8] = w[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
        let (i0, i1, mask) = find_best_iq3_pair(table, &xg, &wg, dl);
        gidx[2 * l] = i0;
        gidx[2 * l + 1] = i1;
        signs[l] = mask;
        let v0 = &table.vals[i0];
        let v1 = &table.vals[i1];
        for k in 0..8 {
            let mag = if k < 4 { v0[k] } else { v1[k - 4] };
            let s = if (mask >> k) & 1 != 0 { -1.0 } else { 1.0 };
            let q = s * mag;
            let wk = wg[k];
            let xk = xg[k];
            sum_wxq += wk * xk * q;
            sum_wq2 += wk * q * q;
            let diff = dl * q - xk;
            err += wk * diff * diff;
        }
    }
    (sum_wxq, sum_wq2, err)
}

fn fit_iq3_subblock(table: &GridTable4, x: &[f32], w: &[f32]) -> (f32, f32) {
    let mut cands = [0.0f32; 12];
    let nc = candidate_scales(
        x,
        w,
        table.grid_rms,
        table.grid_max,
        &IQ3_RMS_MULTS,
        &IQ3_MAX_MULTS,
        &mut cands,
    );
    if nc == 0 {
        return (0.0, 0.0);
    }
    let sum_wx2: f32 = x.iter().zip(w).map(|(&xi, &wi)| wi * xi * xi).sum();
    let mut best_dl = 0.0f32;
    let mut best_sw = 0.0f32;
    let mut best_err = f32::INFINITY;
    let mut gidx = [0usize; 8];
    let mut signs = [0u8; 4];
    for i in 0..nc {
        let (wxq, wq2, _) = encode_iq3_subblock(table, x, w, cands[i], &mut gidx, &mut signs);
        let (dl_opt, err) = wls_signed(wxq, wq2, sum_wx2);
        if err < best_err && dl_opt > 0.0 {
            best_err = err;
            best_dl = dl_opt;
            best_sw = wq2;
        }
    }
    (best_dl, best_sw)
}

fn refine_iq3_subblock(
    table: &GridTable4,
    x: &[f32],
    w: &[f32],
    deff: f32,
    sc0: u8,
) -> (u8, [usize; 8], [u8; 4]) {
    let mut best_sc = sc0;
    let mut best_err = f32::INFINITY;
    let mut best_gidx = [0usize; 8];
    let mut best_signs = [0u8; 4];
    for delta in [-1i32, 0, 1] {
        let s = (i32::from(sc0) + delta).clamp(0, 15) as u8;
        if delta != 0 && s == sc0 {
            continue;
        }
        let dl = deff * (2 * i32::from(s) + 1) as f32;
        let mut gidx = [0usize; 8];
        let mut signs = [0u8; 4];
        let (_, _, err) = encode_iq3_subblock(table, x, w, dl, &mut gidx, &mut signs);
        if err < best_err {
            best_err = err;
            best_sc = s;
            best_gidx = gidx;
            best_signs = signs;
        }
    }
    (best_sc, best_gidx, best_signs)
}

/// Quantize `x` to `IQ3_XXS` (98 bytes per 256-element block).
pub(crate) fn quantize_iq3_xxs(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq3xxs_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<98>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 8];
        let mut sub_w = [0.0f32; 8];
        for ib in 0..8 {
            let (dl, sw) = fit_iq3_subblock(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
            );
            ideal_dl[ib] = dl;
            sub_w[ib] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 15, 4.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        ob[0..2].copy_from_slice(&d_h.to_le_bytes());
        for ib in 0..8 {
            let (best_sc, gidx, signs) = refine_iq3_subblock(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
                deff,
                sc[ib],
            );
            for m in 0..8 {
                ob[2 + 8 * ib + m] = gidx[m] as u8;
            }
            let mut aux32 = u32::from(best_sc) << 28;
            for l in 0..4 {
                aux32 |= u32::from(signs[l] & 0x7f) << (7 * l);
            }
            ob[66 + 4 * ib..66 + 4 * ib + 4].copy_from_slice(&aux32.to_le_bytes());
        }
    }
}

/// Quantize `x` to `IQ3_S` (110 bytes per 256-element block).
pub(crate) fn quantize_iq3_s(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq3s_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<110>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 8];
        let mut sub_w = [0.0f32; 8];
        for ib in 0..8 {
            let (dl, sw) = fit_iq3_subblock(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
            );
            ideal_dl[ib] = dl;
            sub_w[ib] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 15, 1.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        ob[0..2].copy_from_slice(&d_h.to_le_bytes());
        ob[106..110].fill(0);
        for ib in 0..8 {
            let (best_sc, gidx, signs) = refine_iq3_subblock(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
                deff,
                sc[ib],
            );
            let mut h = 0u8;
            for m in 0..8 {
                ob[2 + 8 * ib + m] = (gidx[m] & 0xff) as u8;
                h |= (((gidx[m] >> 8) & 1) as u8) << m;
            }
            ob[66 + ib] = h;
            ob[74 + 4 * ib..74 + 4 * ib + 4].copy_from_slice(&signs);
            ob[106 + ib / 2] |= (best_sc & 0x0f) << (4 * (ib % 2));
        }
    }
}

// =============================================================================
// IQ1 family (IQ1_S, IQ1_M)
// =============================================================================

const IQ1_RMS_MULTS: [f32; 4] = [0.75, 1.0, 1.30, 1.65];
const IQ1_MAX_MULTS: [f32; 3] = [0.75, 0.95, 1.20];
const IQ1_GRID_RMS: f32 = 0.65;
const IQ1_GRID_MAX: f32 = 1.125;

#[inline]
fn encode_iq1_group(
    table: &GridTable8,
    xg: &[f32; 8],
    wg: &[f32; 8],
    dl: f32,
    delta: f32,
) -> (usize, f32, f32, f32) {
    let idx = find_best_iq1(table, xg, wg, dl, delta);
    let v = &table.vals[idx];
    let mut sum_wxq = 0.0f32;
    let mut sum_wq2 = 0.0f32;
    let mut err = 0.0f32;
    for k in 0..8 {
        let q = v[k] + delta;
        let wk = wg[k];
        let xk = xg[k];
        sum_wxq += wk * xk * q;
        sum_wq2 += wk * q * q;
        let diff = dl * q - xk;
        err += wk * diff * diff;
    }
    (idx, sum_wxq, sum_wq2, err)
}

/// Fit an `IQ1_S` 32-element sub-block (one shared delta bit).
fn fit_iq1s_subblock(table: &GridTable8, x: &[f32], w: &[f32]) -> (f32, f32, u8) {
    let mut cands = [0.0f32; 12];
    let nc = candidate_scales(
        x,
        w,
        IQ1_GRID_RMS,
        IQ1_GRID_MAX,
        &IQ1_RMS_MULTS,
        &IQ1_MAX_MULTS,
        &mut cands,
    );
    if nc == 0 {
        return (0.0, 0.0, 0);
    }
    let sum_wx2: f32 = x.iter().zip(w).map(|(&xi, &wi)| wi * xi * xi).sum();
    let mut best_dl = 0.0f32;
    let mut best_sw = 0.0f32;
    let mut best_dbit = 0u8;
    let mut best_err = f32::INFINITY;
    for i in 0..nc {
        let dl_try = cands[i];
        for dbit in [0u8, 1u8] {
            let delta = if dbit == 1 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let mut sum_wxq = 0.0f32;
            let mut sum_wq2 = 0.0f32;
            for l in 0..4 {
                let xg: [f32; 8] = x[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
                let wg: [f32; 8] = w[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
                let (_, wxq, wq2, _) = encode_iq1_group(table, &xg, &wg, dl_try, delta);
                sum_wxq += wxq;
                sum_wq2 += wq2;
            }
            let (dl_opt, err) = wls_signed(sum_wxq, sum_wq2, sum_wx2);
            if err < best_err && dl_opt > 0.0 {
                best_err = err;
                best_dl = dl_opt;
                best_sw = sum_wq2;
                best_dbit = dbit;
            }
        }
    }
    (best_dl, best_sw, best_dbit)
}

fn refine_iq1s_subblock(
    table: &GridTable8,
    x: &[f32],
    w: &[f32],
    deff: f32,
    sc0: u8,
) -> (u8, u8, [usize; 4]) {
    let mut best_sc = sc0;
    let mut best_dbit = 0u8;
    let mut best_gidx = [0usize; 4];
    let mut best_err = f32::INFINITY;
    for sc_delta in [-1i32, 0, 1] {
        let s = (i32::from(sc0) + sc_delta).clamp(0, 7) as u8;
        if sc_delta != 0 && s == sc0 {
            continue;
        }
        let dl = deff * (2 * i32::from(s) + 1) as f32;
        for dbit in [0u8, 1u8] {
            let delta = if dbit == 1 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let mut gidx = [0usize; 4];
            let mut err = 0.0f32;
            for l in 0..4 {
                let xg: [f32; 8] = x[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
                let wg: [f32; 8] = w[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
                let (idx, _, _, e) = encode_iq1_group(table, &xg, &wg, dl, delta);
                gidx[l] = idx;
                err += e;
            }
            if err < best_err {
                best_err = err;
                best_sc = s;
                best_dbit = dbit;
                best_gidx = gidx;
            }
        }
    }
    (best_sc, best_dbit, best_gidx)
}

/// Quantize `x` to `IQ1_S` (50 bytes per 256-element block).
pub(crate) fn quantize_iq1_s(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq1s_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<50>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 8];
        let mut sub_w = [0.0f32; 8];
        for ib in 0..8 {
            let (dl, sw, _) = fit_iq1s_subblock(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
            );
            ideal_dl[ib] = dl;
            sub_w[ib] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 7, 1.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        ob[0..2].copy_from_slice(&d_h.to_le_bytes());
        for ib in 0..8 {
            let (best_sc, best_dbit, gidx) = refine_iq1s_subblock(
                table,
                &xc[32 * ib..32 * ib + 32],
                &wc[32 * ib..32 * ib + 32],
                deff,
                sc[ib],
            );
            let mut h = (u16::from(best_sc) << 12) | (u16::from(best_dbit) << 15);
            for l in 0..4 {
                ob[2 + 4 * ib + l] = (gidx[l] & 0xff) as u8;
                h |= ((gidx[l] >> 8) as u16 & 7) << (3 * l);
            }
            ob[34 + 2 * ib..34 + 2 * ib + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
}

/// Fit an `IQ1_M` 16-element sub-block (one delta bit per 8-element group).
fn fit_iq1m_subblock(table: &GridTable8, x: &[f32], w: &[f32]) -> (f32, f32) {
    let mut cands = [0.0f32; 12];
    let nc = candidate_scales(
        x,
        w,
        IQ1_GRID_RMS,
        IQ1_GRID_MAX,
        &IQ1_RMS_MULTS,
        &IQ1_MAX_MULTS,
        &mut cands,
    );
    if nc == 0 {
        return (0.0, 0.0);
    }
    let sum_wx2: f32 = x.iter().zip(w).map(|(&xi, &wi)| wi * xi * xi).sum();
    let mut best_dl = 0.0f32;
    let mut best_sw = 0.0f32;
    let mut best_err = f32::INFINITY;
    for i in 0..nc {
        let dl_try = cands[i];
        let mut sum_wxq = 0.0f32;
        let mut sum_wq2 = 0.0f32;
        for l in 0..2 {
            let xg: [f32; 8] = x[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
            let wg: [f32; 8] = w[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
            let (_, wxq0, wq20, e0) = encode_iq1_group(table, &xg, &wg, dl_try, IQ1S_DELTA);
            let (_, wxq1, wq21, e1) = encode_iq1_group(table, &xg, &wg, dl_try, -IQ1S_DELTA);
            if e1 < e0 {
                sum_wxq += wxq1;
                sum_wq2 += wq21;
            } else {
                sum_wxq += wxq0;
                sum_wq2 += wq20;
            }
        }
        let (dl_opt, err) = wls_signed(sum_wxq, sum_wq2, sum_wx2);
        if err < best_err && dl_opt > 0.0 {
            best_err = err;
            best_dl = dl_opt;
            best_sw = sum_wq2;
        }
    }
    (best_dl, best_sw)
}

fn refine_iq1m_subblock(
    table: &GridTable8,
    x: &[f32],
    w: &[f32],
    deff: f32,
    sc0: u8,
) -> (u8, [usize; 2], [u8; 2]) {
    let mut best_sc = sc0;
    let mut best_gidx = [0usize; 2];
    let mut best_dbit = [0u8; 2];
    let mut best_err = f32::INFINITY;
    for sc_delta in [-1i32, 0, 1] {
        let s = (i32::from(sc0) + sc_delta).clamp(0, 7) as u8;
        if sc_delta != 0 && s == sc0 {
            continue;
        }
        let dl = deff * (2 * i32::from(s) + 1) as f32;
        let mut gidx = [0usize; 2];
        let mut dbit = [0u8; 2];
        let mut err = 0.0f32;
        for l in 0..2 {
            let xg: [f32; 8] = x[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
            let wg: [f32; 8] = w[8 * l..8 * l + 8].try_into().unwrap_or([0.0; 8]);
            let (i0, _, _, e0) = encode_iq1_group(table, &xg, &wg, dl, IQ1S_DELTA);
            let (i1, _, _, e1) = encode_iq1_group(table, &xg, &wg, dl, -IQ1S_DELTA);
            if e1 < e0 {
                gidx[l] = i1;
                dbit[l] = 1;
                err += e1;
            } else {
                gidx[l] = i0;
                dbit[l] = 0;
                err += e0;
            }
        }
        if err < best_err {
            best_err = err;
            best_sc = s;
            best_gidx = gidx;
            best_dbit = dbit;
        }
    }
    (best_sc, best_gidx, best_dbit)
}

/// Quantize `x` to `IQ1_M` (56 bytes per 256-element block).
pub(crate) fn quantize_iq1_m(x: &[f32], qw: Option<&[f32]>, _sigma2: f32, out: &mut [u8]) {
    let table = iq1s_table();
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<56>().0.iter_mut());
    for (b, (xb, ob)) in blocks.enumerate() {
        let qwb = qw.map(|w| &w[QK_K * b..QK_K * (b + 1)]);
        let mut xc = [0.0f32; QK_K];
        let mut wc = [0.0f32; QK_K];
        if !prepare_block(xb, qwb, &mut xc, &mut wc) {
            ob.fill(0);
            continue;
        }
        let mut ideal_dl = [0.0f32; 16];
        let mut sub_w = [0.0f32; 16];
        for sb in 0..16 {
            let (dl, sw) = fit_iq1m_subblock(
                table,
                &xc[16 * sb..16 * sb + 16],
                &wc[16 * sb..16 * sb + 16],
            );
            ideal_dl[sb] = dl;
            sub_w[sb] = sw;
        }
        let (d_h, deff, sc) = fit_super_scale(&ideal_dl, &sub_w, 7, 1.0);
        if deff == 0.0 {
            ob.fill(0);
            continue;
        }
        let mut sc_words = [0u16; 4];
        for ib in 0..8 {
            let (sc0, g0, d0) = refine_iq1m_subblock(
                table,
                &xc[32 * ib..32 * ib + 16],
                &wc[32 * ib..32 * ib + 16],
                deff,
                sc[2 * ib],
            );
            let (sc1, g1, d1) = refine_iq1m_subblock(
                table,
                &xc[32 * ib + 16..32 * ib + 32],
                &wc[32 * ib + 16..32 * ib + 32],
                deff,
                sc[2 * ib + 1],
            );
            let gidx = [g0[0], g0[1], g1[0], g1[1]];
            let dbit = [d0[0], d0[1], d1[0], d1[1]];
            for l in 0..4 {
                ob[4 * ib + l] = (gidx[l] & 0xff) as u8;
            }
            ob[32 + 2 * ib] = ((gidx[0] >> 8) as u8 & 7)
                | (dbit[0] << 3)
                | (((gidx[1] >> 8) as u8 & 7) << 4)
                | (dbit[1] << 7);
            ob[32 + 2 * ib + 1] = ((gidx[2] >> 8) as u8 & 7)
                | (dbit[2] << 3)
                | (((gidx[3] >> 8) as u8 & 7) << 4)
                | (dbit[3] << 7);
            let shift = 6 * (ib % 2);
            sc_words[ib / 2] |= u16::from(sc0 & 7) << shift;
            sc_words[ib / 2] |= u16::from(sc1 & 7) << (shift + 3);
        }
        // Spread the 16 bits of `d_h` across the top nibbles of `sc_words[0..4]`.
        let d_bits = d_h.to_bits();
        sc_words[0] |= (d_bits & 0x000f) << 12;
        sc_words[1] |= (d_bits & 0x00f0) << 8;
        sc_words[2] |= (d_bits & 0x0f00) << 4;
        sc_words[3] |= d_bits & 0xf000;
        for i in 0..4 {
            ob[48 + 2 * i..48 + 2 * i + 2].copy_from_slice(&sc_words[i].to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::dequantize;
    use crate::iq_dequant::KSIGNS_IQ2XS;
    use crate::quantize::{can_quantize, quantize_tensor, uses_importance};
    use crate::types::GgmlType;

    const ALL_IQ1_3: [GgmlType; 7] = [
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
    ];

    fn heavy_tailed(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut uniform = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let mut gauss = move || {
            let (u, v) = (uniform(), uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            let mut group_scale = 0.0;
            for c in 0..cols {
                if c % 16 == 0 {
                    group_scale = (0.7 * gauss()).exp();
                }
                let mut x = 0.02 * group_scale * gauss();
                if gauss().abs() > 2.8 {
                    x *= 6.0;
                }
                out.push(x as f32);
            }
        }
        out
    }

    fn metrics(orig: &[f32], deq: &[f32]) -> (f64, f64, f64) {
        let mut sq_err = 0.0f64;
        let mut sq_orig = 0.0f64;
        let mut sq_deq = 0.0f64;
        let mut dot = 0.0f64;
        for (&a, &b) in orig.iter().zip(deq) {
            let (a, b) = (f64::from(a), f64::from(b));
            sq_err += (a - b) * (a - b);
            sq_orig += a * a;
            sq_deq += b * b;
            dot += a * b;
        }
        let rel_rmse = (sq_err / sq_orig).sqrt();
        let cos = dot / (sq_orig.sqrt() * sq_deq.sqrt());
        let snr_db = 10.0 * (sq_orig / sq_err.max(1e-30)).log10();
        (rel_rmse, cos, snr_db)
    }

    fn weighted_rmse(orig: &[f32], deq: &[f32], w: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for ((&a, &b), &wi) in orig.iter().zip(deq).zip(w) {
            let diff = f64::from(a - b);
            let wf = f64::from(wi);
            num += wf * diff * diff;
            den += wf;
        }
        (num / den).sqrt()
    }

    #[test]
    fn block_sizes_and_registration_match_spec() {
        let expected = [
            (GgmlType::Iq1S, 50usize),
            (GgmlType::Iq1M, 56),
            (GgmlType::Iq2Xxs, 66),
            (GgmlType::Iq2Xs, 74),
            (GgmlType::Iq2S, 82),
            (GgmlType::Iq3Xxs, 98),
            (GgmlType::Iq3S, 110),
        ];
        let row = heavy_tailed(2, 512, 0x9E37_79B9_7F4A_7C15);
        for (dtype, bytes_per_block) in expected {
            assert_eq!(dtype.block_size(), QK_K);
            assert_eq!(dtype.type_size(), bytes_per_block);
            assert!(can_quantize(dtype), "{dtype:?} should be quantizable");
            assert!(
                uses_importance(dtype),
                "{dtype:?} should advertise importance support"
            );
            let packed = quantize_tensor(&row, dtype, 512, None).unwrap();
            assert_eq!(packed.len(), 4 * bytes_per_block, "{dtype:?}");
            assert_eq!(packed.len(), dtype.tensor_size(row.len()));
        }
    }

    #[test]
    fn round_trip_quality_improves_monotonically_with_bitrate() {
        let (rows, cols) = (32, 1024);
        let data = heavy_tailed(rows, cols, 0x2545_F491_4F6C_DD1D);
        let mut prev_rmse = f64::INFINITY;
        let mut prev_cos = -1.0f64;
        for dtype in ALL_IQ1_3 {
            let packed = quantize_tensor(&data, dtype, cols, None).unwrap();
            assert_eq!(packed.len(), dtype.tensor_size(data.len()));
            let back = dequantize(&packed, dtype, &[rows as i32, cols as i32]).unwrap();
            assert_eq!(back.len(), data.len());
            assert!(back.iter().all(|v| v.is_finite()), "{dtype:?} non-finite");
            let (rel_rmse, cos, snr_db) = metrics(&data, &back);
            eprintln!("{dtype:?}: rel_rmse={rel_rmse:.5} cos={cos:.5} snr={snr_db:.2} dB");
            assert!(
                rel_rmse < prev_rmse,
                "{dtype:?} rel_rmse {rel_rmse:.5} did not improve over previous {prev_rmse:.5}"
            );
            assert!(
                cos > prev_cos,
                "{dtype:?} cos {cos:.5} did not improve over previous {prev_cos:.5}"
            );
            prev_rmse = rel_rmse;
            prev_cos = cos;
        }
        // IQ1_S should already have strong directional fidelity (>0.75 cosine)
        // and IQ3_S should be well above 0.98 cosine on heavy-tailed weights.
        let p_iq1s = quantize_tensor(&data, GgmlType::Iq1S, cols, None).unwrap();
        let b_iq1s = dequantize(&p_iq1s, GgmlType::Iq1S, &[rows as i32, cols as i32]).unwrap();
        assert!(metrics(&data, &b_iq1s).1 > 0.75);
        assert!(prev_cos > 0.98);
    }

    #[test]
    fn imatrix_strictly_reduces_weighted_rmse_for_every_format() {
        let (rows, cols) = (16, 1024);
        let data = heavy_tailed(rows, cols, 0xCAFE_BABE_DEAD_BEEF);
        let importance: Vec<f32> = (0..cols)
            .map(|c| if c % 4 == 0 { 100.0 } else { 1.0 })
            .collect();
        let full_w: Vec<f32> = std::iter::repeat_n(&importance, rows)
            .flat_map(|r| r.iter().copied())
            .collect();

        for dtype in ALL_IQ1_3 {
            let plain = quantize_tensor(&data, dtype, cols, None).unwrap();
            let imp = quantize_tensor(&data, dtype, cols, Some(&importance)).unwrap();
            let d_plain = dequantize(&plain, dtype, &[rows as i32, cols as i32]).unwrap();
            let d_imp = dequantize(&imp, dtype, &[rows as i32, cols as i32]).unwrap();
            let e_plain = weighted_rmse(&data, &d_plain, &full_w);
            let e_imp = weighted_rmse(&data, &d_imp, &full_w);
            eprintln!(
                "{dtype:?}: wRMSE plain={e_plain:.6} imatrix={e_imp:.6} ratio={:.3}",
                e_imp / e_plain
            );
            assert!(
                e_imp < e_plain,
                "{dtype:?}: imatrix wRMSE {e_imp:.6} was not strictly below plain {e_plain:.6}"
            );
        }
    }

    #[test]
    fn edge_cases_zero_constant_boundaries_and_outliers() {
        let mut boundary = vec![0.0f32; 512];
        for idx in [0usize, 7, 8, 15, 16, 31, 32, 63, 127, 128, 255, 256, 511] {
            boundary[idx] = if idx % 2 == 0 { 2.5 } else { -2.5 };
        }
        let mut outlier = heavy_tailed(2, 256, 0x1234_5678_9ABC_DEF0);
        outlier[0] = 1e6;
        outlier[17] = -1e6;
        outlier[256] = 1e20;
        outlier[511] = f32::MAX;

        let cases: [(&str, Vec<f32>); 6] = [
            ("zeros", vec![0.0f32; 512]),
            ("pos_const", vec![1.5f32; 512]),
            ("neg_const", vec![-1.5f32; 512]),
            ("tiny_const", vec![1e-4f32; 512]),
            ("boundaries", boundary),
            ("outliers", outlier),
        ];

        for dtype in ALL_IQ1_3 {
            for (name, data) in &cases {
                let packed = quantize_tensor(data, dtype, 256, None).unwrap();
                let back = dequantize(&packed, dtype, &[2, 256]).unwrap();
                assert!(
                    back.iter().all(|v| v.is_finite()),
                    "{dtype:?} case {name}: produced non-finite output"
                );
                if *name == "zeros" {
                    assert!(
                        back.iter().all(|&v| v == 0.0),
                        "{dtype:?} case zeros: expected exact zeros"
                    );
                }
                if matches!(*name, "pos_const" | "neg_const") {
                    let (_, cos, _) = metrics(data, &back);
                    assert!(
                        cos > 0.99,
                        "{dtype:?} case {name}: poor constant cosine {cos:.5}"
                    );
                }
            }
        }
    }

    #[test]
    fn sign_parity_and_determinism() {
        let data = heavy_tailed(4, 256, 0x0F1E_2D3C_4B5A_6978);
        for dtype in [GgmlType::Iq2Xxs, GgmlType::Iq2Xs, GgmlType::Iq3Xxs] {
            let a = quantize_tensor(&data, dtype, 256, None).unwrap();
            let b = quantize_tensor(&data, dtype, 256, None).unwrap();
            assert_eq!(a, b, "{dtype:?} not deterministic");
            // Verify every embedded 7-bit ksign index maps to an even-parity mask.
            let bsz = dtype.type_size();
            for blk in a.chunks_exact(bsz) {
                match dtype {
                    GgmlType::Iq2Xxs => {
                        for ib in 0..8 {
                            let aux = u32::from_le_bytes(
                                blk[2 + 8 * ib + 4..2 + 8 * ib + 8].try_into().unwrap(),
                            );
                            for l in 0..4 {
                                let k = ((aux >> (7 * l)) & 127) as usize;
                                assert_eq!(KSIGNS_IQ2XS[k].count_ones() % 2, 0);
                            }
                        }
                    }
                    GgmlType::Iq2Xs => {
                        for j in 0..32 {
                            let q = u16::from_le_bytes(
                                blk[2 + 2 * j..2 + 2 * j + 2].try_into().unwrap(),
                            );
                            let k = (q >> 9) as usize;
                            assert_eq!(KSIGNS_IQ2XS[k].count_ones() % 2, 0);
                        }
                    }
                    GgmlType::Iq3Xxs => {
                        for ib in 0..8 {
                            let aux = u32::from_le_bytes(
                                blk[66 + 4 * ib..66 + 4 * ib + 4].try_into().unwrap(),
                            );
                            for l in 0..4 {
                                let k = ((aux >> (7 * l)) & 127) as usize;
                                assert_eq!(KSIGNS_IQ2XS[k].count_ones() % 2, 0);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}
