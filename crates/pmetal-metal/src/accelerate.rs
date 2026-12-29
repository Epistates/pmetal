#![allow(unsafe_code)]

//! Accelerate.framework wrappers for CPU-side vector operations.
//!
//! Provides vDSP-accelerated routines used across both the standard training
//! path (gradient norm, clipping) and the ANE hybrid path (RMSNorm, softmax,
//! cross-entropy, Adam optimizer, embedding, matrix multiply).
//!
//! All channel-first operations use `[D, S]` layout where D = channels (dim)
//! and S = spatial (sequence length). Each channel is a contiguous vector of
//! length S, enabling stride-1 vDSP calls.

#[cfg(target_os = "macos")]
pub(crate) mod ffi {
    unsafe extern "C" {
        // === Existing bindings ===

        /// Sum of element-squared: result = sum(data[i]^2)
        pub fn vDSP_svesq(a: *const f32, ia: isize, c: *mut f32, n: usize);

        /// Vector-scalar multiply: C[i] = A[i] * B
        pub fn vDSP_vsmul(
            a: *const f32,
            ia: isize,
            b: *const f32,
            c: *mut f32,
            ic: isize,
            n: usize,
        );

        // === New vDSP bindings ===

        /// Vector add: C[i] = A[i] + B[i]
        pub fn vDSP_vadd(
            a: *const f32,
            ia: isize,
            b: *const f32,
            ib: isize,
            c: *mut f32,
            ic: isize,
            n: usize,
        );

        /// Vector element-wise divide: C[i] = A[i] / B[i]
        /// NOTE: `vDSP_vdiv(B, IB, A, IA, C, IC, N)` computes `C = A / B`!
        pub fn vDSP_vdiv(
            b: *const f32,
            ib: isize,
            a: *const f32,
            ia: isize,
            c: *mut f32,
            ic: isize,
            n: usize,
        );

        /// Vector element-wise multiply: C[i] = A[i] * B[i]
        pub fn vDSP_vmul(
            a: *const f32,
            ia: isize,
            b: *const f32,
            ib: isize,
            c: *mut f32,
            ic: isize,
            n: usize,
        );

        /// Vector subtract: C[i] = B[i] - A[i]  (NOTE: vDSP_vsub subtracts A from B!)
        pub fn vDSP_vsub(
            a: *const f32,
            ia: isize,
            b: *const f32,
            ib: isize,
            c: *mut f32,
            ic: isize,
            n: usize,
        );

        /// Vector + scalar add: C[i] = A[i] + B
        pub fn vDSP_vsadd(
            a: *const f32,
            ia: isize,
            b: *const f32,
            c: *mut f32,
            ic: isize,
            n: usize,
        );

        /// Vector * scalar + scalar add: C[i] = A[i] * B + D
        pub fn vDSP_vsmsa(
            a: *const f32,
            ia: isize,
            b: *const f32,
            c: *const f32,
            d: *mut f32,
            id: isize,
            n: usize,
        );

        /// Vector scalar multiply-add: C[i] = A[i] * B + C[i]
        pub fn vDSP_vsma(
            a: *const f32,
            ia: isize,
            b: *const f32,
            c: *const f32,
            ic: isize,
            d: *mut f32,
            id: isize,
            n: usize,
        );

        /// Sum of elements: result = sum(data[i])
        pub fn vDSP_sve(a: *const f32, ia: isize, c: *mut f32, n: usize);

        /// Maximum value: result = max(data[i])
        pub fn vDSP_maxv(a: *const f32, ia: isize, c: *mut f32, n: usize);

        /// Matrix transpose: dst = src^T
        /// vDSP_mtrans(A, IA, C, IC, M, N) transposes M×N → N×M
        pub fn vDSP_mtrans(a: *const f32, ia: isize, c: *mut f32, ic: isize, m: usize, n: usize);

        /// Vectorized exp: dst[i] = exp(src[i])
        pub fn vvexpf(dst: *mut f32, src: *const f32, n: *const i32);

        /// Vectorized reciprocal sqrt: dst[i] = 1/sqrt(src[i])
        pub fn vvrsqrtf(dst: *mut f32, src: *const f32, n: *const i32);

        /// BLAS single-precision general matrix multiply
        pub fn cblas_sgemm(
            order: i32,   // CblasRowMajor=101
            trans_a: i32, // CblasNoTrans=111, CblasTrans=112
            trans_b: i32,
            m: i32, // rows of op(A) and C
            n: i32, // cols of op(B) and C
            k: i32, // cols of op(A) / rows of op(B)
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
}

/// Stop before a raw vDSP or BLAS call reads or writes past a slice.
///
/// Every function here is safe to call but ends in an FFI call that trusts the
/// shape it is given, so the slices are checked against it in every build, not
/// only where debug assertions are on.
#[track_caller]
fn require_len(function: &str, got: usize, need: usize) {
    assert!(
        got >= need,
        "{function}: a slice has {got} elements but the shape needs {need}"
    );
}

// CBLAS constants
const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

// ============================================================================
// Existing operations
// ============================================================================

/// Compute the sum of squares of a float slice using vDSP.
pub fn sum_of_squares(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    #[cfg(target_os = "macos")]
    {
        let mut result: f32 = 0.0;
        unsafe {
            ffi::vDSP_svesq(data.as_ptr(), 1, &mut result, data.len());
        }
        result
    }

    #[cfg(not(target_os = "macos"))]
    {
        data.iter().map(|x| x * x).sum()
    }
}

/// Scale a float slice in-place using vDSP.
pub fn scale_inplace(data: &mut [f32], scale: f32) {
    if data.is_empty() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        unsafe {
            ffi::vDSP_vsmul(data.as_ptr(), 1, &scale, data.as_mut_ptr(), 1, data.len());
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        for x in data.iter_mut() {
            *x *= scale;
        }
    }
}

// ============================================================================
// New vDSP operations for ANE hybrid training
// ============================================================================

/// Vector add: `out[i] = a[i] + b[i]`.
pub fn vadd(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    assert_eq!(n, b.len(), "vadd: slice length does not match the shape");
    assert_eq!(n, out.len(), "vadd: slice length does not match the shape");
    if n == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    unsafe {
        ffi::vDSP_vadd(a.as_ptr(), 1, b.as_ptr(), 1, out.as_mut_ptr(), 1, n);
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..n {
            out[i] = a[i] + b[i];
        }
    }
}

/// Vector element-wise multiply: `out[i] = a[i] * b[i]`.
pub fn vmul(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    assert_eq!(n, b.len(), "vmul: slice length does not match the shape");
    assert_eq!(n, out.len(), "vmul: slice length does not match the shape");
    if n == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    unsafe {
        ffi::vDSP_vmul(a.as_ptr(), 1, b.as_ptr(), 1, out.as_mut_ptr(), 1, n);
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..n {
            out[i] = a[i] * b[i];
        }
    }
}

/// General matrix multiply: `C = alpha * op(A) * op(B) + beta * C`.
///
/// Wraps `cblas_sgemm` with row-major layout.
/// - `m`: rows of op(A) and C
/// - `n`: cols of op(B) and C
/// - `k`: cols of op(A) = rows of op(B)
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
) {
    // op(A) is m x k and op(B) is k x n, stored as given whether or not they
    // are transposed, so each needs m*k and k*n elements either way.
    let element_count = |rows: usize, cols: usize| {
        rows.checked_mul(cols)
            .expect("gemm: matrix dimensions overflow")
    };
    let mn = element_count(m, n);
    require_len("gemm", a.len(), element_count(m, k));
    require_len("gemm", b.len(), element_count(k, n));
    require_len("gemm", c.len(), mn);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if beta == 0.0 {
            c[..mn].fill(0.0);
        } else if beta != 1.0 {
            scale_inplace(&mut c[..mn], beta);
        }
        return;
    }
    // BLAS takes 32-bit dimensions.
    for dimension in [m, n, k] {
        assert!(
            i32::try_from(dimension).is_ok(),
            "gemm: dimension {dimension} exceeds the 32-bit range BLAS accepts"
        );
    }

    #[cfg(target_os = "macos")]
    {
        let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };
        let ldc = n as i32;
        unsafe {
            ffi::cblas_sgemm(
                CBLAS_ROW_MAJOR,
                ta,
                tb,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                beta,
                c.as_mut_ptr(),
                ldc,
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        // Naive fallback
        if beta == 0.0 {
            c.fill(0.0);
        } else if beta != 1.0 {
            for val in c.iter_mut() {
                *val *= beta;
            }
        }
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    let a_val = if trans_a { a[p * m + i] } else { a[i * k + p] };
                    let b_val = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    sum += a_val * b_val;
                }
                c[i * n + j] += alpha * sum;
            }
        }
    }
}

/// Matrix transpose: `dst` = `src`^T.
///
/// `src` is `rows × cols` row-major, `dst` is `cols × rows` row-major.
pub fn matrix_transpose(dst: &mut [f32], src: &[f32], rows: usize, cols: usize) {
    let n = rows
        .checked_mul(cols)
        .expect("matrix_transpose: dimensions overflow");
    require_len("matrix_transpose", src.len(), n);
    require_len("matrix_transpose", dst.len(), n);
    if n == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    unsafe {
        // vDSP_mtrans(A, IA, C, IC, M, N) transposes M cols × N rows
        // For a rows×cols matrix: M=cols, N=rows
        ffi::vDSP_mtrans(src.as_ptr(), 1, dst.as_mut_ptr(), 1, cols, rows);
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..rows {
            for j in 0..cols {
                dst[j * rows + i] = src[i * cols + j];
            }
        }
    }
}

/// RMSNorm on channel-first `[D, S]` layout.
///
/// For each sequence position, computes:
/// `out[d*S+t] = w[d] * x[d*S+t] / sqrt(mean(x[:,t]^2) + eps)`
///
/// This matches the ANE reference `rmsnorm()` implementation using vDSP.
pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], dim: usize, seq: usize, eps: f32) {
    let elems = dim.checked_mul(seq).expect("rmsnorm: dimensions overflow");
    require_len("rmsnorm", x.len(), elems);
    require_len("rmsnorm", out.len(), elems);
    require_len("rmsnorm", w.len(), dim);
    if elems == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let n = i32::try_from(seq).expect("rmsnorm: seq exceeds i32::MAX for vvrsqrtf");
        thread_local! {
            static RMS_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        RMS_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let (tmp, ss) = &mut *scratch;
            tmp.resize(seq, 0.0);
            ss.clear();
            ss.resize(seq, 0.0);

            // Accumulate x^2 across channels
            for i in 0..dim {
                let row = &x[i * seq..(i + 1) * seq];
                unsafe {
                    ffi::vDSP_vmul(row.as_ptr(), 1, row.as_ptr(), 1, tmp.as_mut_ptr(), 1, seq);
                    ffi::vDSP_vadd(tmp.as_ptr(), 1, ss.as_ptr(), 1, ss.as_mut_ptr(), 1, seq);
                }
            }

            // ss = ss / dim + eps
            let inv_d = 1.0f32 / dim as f32;
            unsafe {
                ffi::vDSP_vsmsa(ss.as_ptr(), 1, &inv_d, &eps, ss.as_mut_ptr(), 1, seq);
                // ss = 1/sqrt(ss)
                ffi::vvrsqrtf(ss.as_mut_ptr(), ss.as_ptr(), &n);
            }

            // out[d,:] = x[d,:] * ss * w[d]
            for i in 0..dim {
                let row_x = &x[i * seq..(i + 1) * seq];
                let row_out = &mut out[i * seq..(i + 1) * seq];
                unsafe {
                    ffi::vDSP_vmul(
                        row_x.as_ptr(),
                        1,
                        ss.as_ptr(),
                        1,
                        row_out.as_mut_ptr(),
                        1,
                        seq,
                    );
                    ffi::vDSP_vsmul(row_out.as_ptr(), 1, &w[i], row_out.as_mut_ptr(), 1, seq);
                }
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        for t in 0..seq {
            let mut ss = 0.0f32;
            for d in 0..dim {
                let v = x[d * seq + t];
                ss += v * v;
            }
            ss = 1.0 / (ss / dim as f32 + eps).sqrt();
            for d in 0..dim {
                out[d * seq + t] = w[d] * x[d * seq + t] * ss;
            }
        }
    }
}

/// RMSNorm backward on channel-first `[D, S]` layout.
///
/// Computes `dx` (gradient w.r.t. input) and accumulates into `dw` (gradient w.r.t. weights).
/// Matches the ANE reference `rmsnorm_bwd()` implementation.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_backward(
    dx: &mut [f32],
    dw: &mut [f32],
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dim: usize,
    seq: usize,
    eps: f32,
) {
    let elems = dim
        .checked_mul(seq)
        .expect("rmsnorm_backward: dimensions overflow");
    require_len("rmsnorm_backward", x.len(), elems);
    require_len("rmsnorm_backward", dy.len(), elems);
    require_len("rmsnorm_backward", dx.len(), elems);
    require_len("rmsnorm_backward", w.len(), dim);
    require_len("rmsnorm_backward", dw.len(), dim);
    if elems == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let n = i32::try_from(seq).expect("rmsnorm_backward: seq exceeds i32::MAX for vvrsqrtf");
        struct RmsBwdScratch {
            tmp: Vec<f32>,
            ss: Vec<f32>,
            rrms: Vec<f32>,
            dot: Vec<f32>,
        }
        thread_local! {
            static RMS_BWD_SCRATCH: std::cell::RefCell<RmsBwdScratch> =
                const {
                    std::cell::RefCell::new(RmsBwdScratch {
                        tmp: Vec::new(),
                        ss: Vec::new(),
                        rrms: Vec::new(),
                        dot: Vec::new(),
                    })
                };
        }
        RMS_BWD_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let RmsBwdScratch { tmp, ss, rrms, dot } = &mut *scratch;
            tmp.resize(seq, 0.0);
            ss.clear();
            ss.resize(seq, 0.0);
            rrms.resize(seq, 0.0);
            dot.clear();
            dot.resize(seq, 0.0);

            // Compute variance: ss = sum(x^2) / dim + eps
            for i in 0..dim {
                let row = &x[i * seq..(i + 1) * seq];
                unsafe {
                    ffi::vDSP_vmul(row.as_ptr(), 1, row.as_ptr(), 1, tmp.as_mut_ptr(), 1, seq);
                    ffi::vDSP_vadd(tmp.as_ptr(), 1, ss.as_ptr(), 1, ss.as_mut_ptr(), 1, seq);
                }
            }
            let inv_d = 1.0f32 / dim as f32;
            unsafe {
                ffi::vDSP_vsmsa(ss.as_ptr(), 1, &inv_d, &eps, ss.as_mut_ptr(), 1, seq);
                // rrms = 1/sqrt(variance)
                ffi::vvrsqrtf(rrms.as_mut_ptr(), ss.as_ptr(), &n);
            }

            // dot = sum_d(dy[d,:] * x[d,:] * w[d])
            for i in 0..dim {
                unsafe {
                    ffi::vDSP_vmul(
                        dy[i * seq..].as_ptr(),
                        1,
                        x[i * seq..].as_ptr(),
                        1,
                        tmp.as_mut_ptr(),
                        1,
                        seq,
                    );
                    ffi::vDSP_vsma(
                        tmp.as_ptr(),
                        1,
                        &w[i],
                        dot.as_ptr(),
                        1,
                        dot.as_mut_ptr(),
                        1,
                        seq,
                    );
                }
            }

            // ss = rrms^2 / dim (for the correction term)
            unsafe {
                ffi::vDSP_vmul(rrms.as_ptr(), 1, rrms.as_ptr(), 1, ss.as_mut_ptr(), 1, seq);
                ffi::vDSP_vsmul(ss.as_ptr(), 1, &inv_d, ss.as_mut_ptr(), 1, seq);
                // dot = dot * ss (correction factor)
                ffi::vDSP_vmul(dot.as_ptr(), 1, ss.as_ptr(), 1, dot.as_mut_ptr(), 1, seq);
            }

            // dx[d,:] = w[d] * (dy[d,:] - x[d,:] * dot) * rrms
            // dw[d] += sum_t(dy[d,t] * x[d,t] * rrms[t])
            for i in 0..dim {
                unsafe {
                    // tmp = x[d,:] * dot
                    ffi::vDSP_vmul(
                        x[i * seq..].as_ptr(),
                        1,
                        dot.as_ptr(),
                        1,
                        tmp.as_mut_ptr(),
                        1,
                        seq,
                    );
                    // tmp = dy[d,:] - tmp  (note: vDSP_vsub does B - A)
                    ffi::vDSP_vsub(
                        tmp.as_ptr(),
                        1,
                        dy[i * seq..].as_ptr(),
                        1,
                        tmp.as_mut_ptr(),
                        1,
                        seq,
                    );
                    // tmp = tmp * rrms
                    ffi::vDSP_vmul(tmp.as_ptr(), 1, rrms.as_ptr(), 1, tmp.as_mut_ptr(), 1, seq);
                    // dx[d,:] = tmp * w[d]
                    ffi::vDSP_vsmul(tmp.as_ptr(), 1, &w[i], dx[i * seq..].as_mut_ptr(), 1, seq);

                    // dw accumulation: tmp = dy[d,:] * x[d,:] * rrms
                    ffi::vDSP_vmul(
                        dy[i * seq..].as_ptr(),
                        1,
                        x[i * seq..].as_ptr(),
                        1,
                        tmp.as_mut_ptr(),
                        1,
                        seq,
                    );
                    ffi::vDSP_vmul(tmp.as_ptr(), 1, rrms.as_ptr(), 1, tmp.as_mut_ptr(), 1, seq);
                    let mut s: f32 = 0.0;
                    ffi::vDSP_sve(tmp.as_ptr(), 1, &mut s, seq);
                    dw[i] += s;
                }
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        for t in 0..seq {
            let mut ss = 0.0f32;
            for d in 0..dim {
                let v = x[d * seq + t];
                ss += v * v;
            }
            let variance = ss / dim as f32 + eps;
            let rrms = 1.0 / variance.sqrt();
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += dy[d * seq + t] * x[d * seq + t] * w[d];
            }
            let correction = dot * rrms * rrms / dim as f32;
            for d in 0..dim {
                dx[d * seq + t] = w[d] * (dy[d * seq + t] - x[d * seq + t] * correction) * rrms;
                dw[d] += dy[d * seq + t] * x[d * seq + t] * rrms;
            }
        }
    }
}

/// A target [`cross_entropy_loss`] skips: no loss, no gradient, and not
/// counted in the mean. Padding and prompt tokens masked with `-100` in a
/// dataset's labels map to it.
pub const IGNORE_INDEX: u32 = u32::MAX;

/// The number of positions in `targets` that count, and the gradient scale
/// `1 / count` for their mean.
pub(crate) fn counted_targets(targets: &[u32]) -> (usize, f32) {
    let n = targets.iter().filter(|&&t| t != IGNORE_INDEX).count();
    (n, if n == 0 { 0.0 } else { 1.0 / n as f32 })
}

/// Cross-entropy loss with gradient computation.
///
/// Operates on channel-first `[V, S]` layout (vocab × sequence).
/// Returns the mean loss over the positions whose target isn't
/// [`IGNORE_INDEX`] and writes `dlogits = (softmax(logits) - one_hot(targets)) / n`
/// there, zero elsewhere.
///
/// Matches the ANE reference `cross_entropy_loss()` using vDSP softmax.
pub fn cross_entropy_loss(
    dlogits: &mut [f32],
    logits: &[f32],
    targets: &[u32],
    vocab: usize,
    seq: usize,
) -> f32 {
    let elems = vocab
        .checked_mul(seq)
        .expect("cross_entropy_loss: dimensions overflow");
    require_len("cross_entropy_loss", logits.len(), elems);
    require_len("cross_entropy_loss", dlogits.len(), elems);
    require_len("cross_entropy_loss", targets.len(), seq);
    assert!(
        targets
            .iter()
            .all(|&t| t == IGNORE_INDEX || (t as usize) < vocab),
        "cross_entropy_loss: a target is outside the vocabulary of {vocab}"
    );
    if elems == 0 {
        return 0.0;
    }

    let (n, inv_n) = counted_targets(targets);
    let mut total_loss = 0.0f32;

    #[cfg(target_os = "macos")]
    {
        let len = i32::try_from(vocab).expect("cross_entropy_loss: vocab exceeds i32::MAX");
        thread_local! {
            static CE_SCRATCH: std::cell::RefCell<Vec<f32>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        CE_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.resize(elems, 0.0);
            // Transpose [V,S] → [S,V] for contiguous per-position softmax
            unsafe {
                ffi::vDSP_mtrans(logits.as_ptr(), 1, buf.as_mut_ptr(), 1, seq, vocab);
            }

            for t in 0..seq {
                let row = &mut buf[t * vocab..(t + 1) * vocab];
                if targets[t] == IGNORE_INDEX {
                    row.fill(0.0);
                    continue;
                }

                let tgt = targets[t] as usize;
                // The target's logit under the row's max, and the log of the
                // softmax's denominator: the loss is their difference, exact
                // however improbable the target (`-ln(p + eps)` caps at -ln eps).
                let shifted_target: f32;
                let log_sum: f32;
                unsafe {
                    // max for numerical stability
                    let mut maxv: f32 = 0.0;
                    ffi::vDSP_maxv(row.as_ptr(), 1, &mut maxv, vocab);

                    // subtract max
                    let neg_max = -maxv;
                    ffi::vDSP_vsadd(row.as_ptr(), 1, &neg_max, row.as_mut_ptr(), 1, vocab);
                    shifted_target = row[tgt];

                    // exp
                    ffi::vvexpf(row.as_mut_ptr(), row.as_ptr(), &len);

                    // sum and normalize
                    let mut sum: f32 = 0.0;
                    ffi::vDSP_sve(row.as_ptr(), 1, &mut sum, vocab);
                    log_sum = sum.ln();
                    let inv_sum = 1.0 / sum;
                    ffi::vDSP_vsmul(row.as_ptr(), 1, &inv_sum, row.as_mut_ptr(), 1, vocab);
                }

                // loss
                total_loss += log_sum - shifted_target;

                // gradient: softmax - one_hot, over the counted positions
                row[tgt] -= 1.0;
                unsafe {
                    ffi::vDSP_vsmul(row.as_ptr(), 1, &inv_n, row.as_mut_ptr(), 1, vocab);
                }
            }

            // Transpose back [S,V] → [V,S]
            unsafe {
                ffi::vDSP_mtrans(buf.as_ptr(), 1, dlogits.as_mut_ptr(), 1, vocab, seq);
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        for t in 0..seq {
            if targets[t] == IGNORE_INDEX {
                for v in 0..vocab {
                    dlogits[v * seq + t] = 0.0;
                }
                continue;
            }

            // Find max for stability
            let mut maxv = f32::NEG_INFINITY;
            for v in 0..vocab {
                maxv = maxv.max(logits[v * seq + t]);
            }

            // Compute softmax
            let mut sum = 0.0f32;
            for v in 0..vocab {
                let e = (logits[v * seq + t] - maxv).exp();
                dlogits[v * seq + t] = e;
                sum += e;
            }
            for v in 0..vocab {
                dlogits[v * seq + t] /= sum;
            }

            // Loss: log of the denominator less the target's shifted logit.
            let tgt = targets[t] as usize;
            total_loss += sum.ln() - (logits[tgt * seq + t] - maxv);

            // Gradient
            dlogits[tgt * seq + t] -= 1.0;
            for v in 0..vocab {
                dlogits[v * seq + t] *= inv_n;
            }
        }
    }

    if n == 0 { 0.0 } else { total_loss / n as f32 }
}

/// Softmax in-place on channel-first `[D, S]` layout.
///
/// Computes softmax along the channel dimension for each sequence position.
pub fn softmax_inplace(data: &mut [f32], dim: usize, seq: usize) {
    let elems = dim
        .checked_mul(seq)
        .expect("softmax_inplace: dimensions overflow");
    require_len("softmax_inplace", data.len(), elems);
    if elems == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let dim_i32 = i32::try_from(dim).expect("softmax_inplace: dim exceeds i32::MAX");
        let softmax_row = |row: &mut [f32]| unsafe {
            let mut maxv: f32 = 0.0;
            ffi::vDSP_maxv(row.as_ptr(), 1, &mut maxv, dim);
            let neg_max = -maxv;
            ffi::vDSP_vsadd(row.as_ptr(), 1, &neg_max, row.as_mut_ptr(), 1, dim);
            ffi::vvexpf(row.as_mut_ptr(), row.as_ptr(), &dim_i32);
            let mut sum: f32 = 0.0;
            ffi::vDSP_sve(row.as_ptr(), 1, &mut sum, dim);
            let inv_sum = 1.0 / sum;
            ffi::vDSP_vsmul(row.as_ptr(), 1, &inv_sum, row.as_mut_ptr(), 1, dim);
        };
        if seq == 1 {
            softmax_row(&mut data[..dim]);
            return;
        }
        thread_local! {
            static SM_SCRATCH: std::cell::RefCell<Vec<f32>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        SM_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.resize(elems, 0.0);
            unsafe {
                ffi::vDSP_mtrans(data.as_ptr(), 1, buf.as_mut_ptr(), 1, seq, dim);
            }
            for t in 0..seq {
                softmax_row(&mut buf[t * dim..(t + 1) * dim]);
            }
            unsafe {
                ffi::vDSP_mtrans(buf.as_ptr(), 1, data.as_mut_ptr(), 1, dim, seq);
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        for t in 0..seq {
            let mut maxv = f32::NEG_INFINITY;
            for d in 0..dim {
                maxv = maxv.max(data[d * seq + t]);
            }
            let mut sum = 0.0f32;
            for d in 0..dim {
                let e = (data[d * seq + t] - maxv).exp();
                data[d * seq + t] = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum;
            for d in 0..dim {
                data[d * seq + t] *= inv_sum;
            }
        }
    }
}

/// SiLU activation in-place: `x[i] = x[i] * sigmoid(x[i])`.
///
/// Uses vDSP for vectorized exp and divide on macOS with thread-local scratch.
pub fn silu_inplace(data: &mut [f32]) {
    let n = data.len();
    if n == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        // sigmoid(x) = 1 / (1 + exp(-x))
        // silu(x) = x / (1 + exp(-x))
        let ni = i32::try_from(n).expect("silu_inplace: len exceeds i32::MAX for vvexpf");
        thread_local! {
            static SILU_SCRATCH: std::cell::RefCell<Vec<f32>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        SILU_SCRATCH.with(|cell| {
            let mut neg = cell.borrow_mut();
            neg.resize(n, 0.0);
            let minus_one = -1.0f32;
            let one = 1.0f32;
            unsafe {
                ffi::vDSP_vsmul(data.as_ptr(), 1, &minus_one, neg.as_mut_ptr(), 1, n);
                ffi::vvexpf(neg.as_mut_ptr(), neg.as_ptr(), &ni);
                ffi::vDSP_vsadd(neg.as_ptr(), 1, &one, neg.as_mut_ptr(), 1, n);
                // vDSP_vdiv(B, IB, A, IA, C, IC, N) => C = A / B = x / (1 + exp(-x))
                ffi::vDSP_vdiv(neg.as_ptr(), 1, data.as_ptr(), 1, data.as_mut_ptr(), 1, n);
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        for x in data.iter_mut() {
            let sig = 1.0 / (1.0 + (-*x).exp());
            *x *= sig;
        }
    }
}

/// Embedding lookup: token_ids → x `[dim, seq]` (channel-first).
///
/// `embed` is `[vocab, dim]` row-major. Transposes from row-major embedding
/// to channel-first output layout.
pub fn embed_lookup(x: &mut [f32], embed: &[f32], tokens: &[u32], dim: usize, seq: usize) {
    let elems = dim
        .checked_mul(seq)
        .expect("embed_lookup: dimensions overflow");
    require_len("embed_lookup", x.len(), elems);
    require_len("embed_lookup", tokens.len(), seq);
    if elems == 0 {
        return;
    }

    for t in 0..seq {
        let tok = tokens[t] as usize;
        let row_start = tok
            .checked_mul(dim)
            .expect("embed_lookup: token offset overflow");
        let row_end = row_start
            .checked_add(dim)
            .expect("embed_lookup: token end offset overflow");
        let row = &embed[row_start..row_end];
        for d in 0..dim {
            x[d * seq + t] = row[d];
        }
    }
}

/// Embedding backward: accumulate gradients into `d_embed`.
///
/// `dx` is channel-first `[dim, seq]`, `d_embed` is `[vocab, dim]` row-major.
pub fn embed_backward(d_embed: &mut [f32], dx: &[f32], tokens: &[u32], dim: usize, seq: usize) {
    let elems = dim
        .checked_mul(seq)
        .expect("embed_backward: dimensions overflow");
    require_len("embed_backward", dx.len(), elems);
    require_len("embed_backward", tokens.len(), seq);
    if elems == 0 {
        return;
    }

    for t in 0..seq {
        let tok = tokens[t] as usize;
        let row_start = tok
            .checked_mul(dim)
            .expect("embed_backward: token offset overflow");
        let row_end = row_start
            .checked_add(dim)
            .expect("embed_backward: token end offset overflow");
        let row = &mut d_embed[row_start..row_end];
        for d in 0..dim {
            row[d] += dx[d * seq + t];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_of_squares() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let result = sum_of_squares(&data);
        assert!((result - 30.0).abs() < 1e-6, "Expected 30.0, got {result}");
    }

    #[test]
    fn test_sum_of_squares_empty() {
        let data: Vec<f32> = vec![];
        assert_eq!(sum_of_squares(&data), 0.0);
    }

    #[test]
    fn test_scale_inplace() {
        let mut data = vec![1.0f32, 2.0, 3.0, 4.0];
        scale_inplace(&mut data, 0.5);
        assert!((data[0] - 0.5).abs() < 1e-6);
        assert!((data[1] - 1.0).abs() < 1e-6);
        assert!((data[2] - 1.5).abs() < 1e-6);
        assert!((data[3] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_scale_inplace_empty() {
        let mut data: Vec<f32> = vec![];
        scale_inplace(&mut data, 2.0);
        assert!(data.is_empty());
    }

    #[test]
    fn test_sum_of_squares_large() {
        let data: Vec<f32> = (1..=1000).map(|x| x as f32).collect();
        let expected: f32 = data.iter().map(|x| x * x).sum();
        let result = sum_of_squares(&data);
        assert!(
            (result - expected).abs() / expected < 1e-5,
            "Expected {expected}, got {result}"
        );
    }

    #[test]
    fn test_sum_of_squares_negative_values() {
        let data = vec![-1.0f32, -2.0, -3.0, -4.0];
        let result = sum_of_squares(&data);
        assert!((result - 30.0).abs() < 1e-6, "Expected 30.0, got {result}");
    }

    #[test]
    fn test_sum_of_squares_single_element() {
        let data = vec![7.0f32];
        let result = sum_of_squares(&data);
        assert!((result - 49.0).abs() < 1e-6, "Expected 49.0, got {result}");
    }

    #[test]
    fn test_sum_of_squares_very_large() {
        let n = 1_048_576;
        let data: Vec<f32> = vec![1.0; n];
        let result = sum_of_squares(&data);
        assert!(
            (result - n as f32).abs() / (n as f32) < 1e-5,
            "Expected {n}, got {result}"
        );
    }

    #[test]
    fn test_scale_inplace_negative_values() {
        let mut data = vec![-1.0f32, -2.0, -3.0, -4.0];
        scale_inplace(&mut data, -2.0);
        assert!((data[0] - 2.0).abs() < 1e-6);
        assert!((data[1] - 4.0).abs() < 1e-6);
        assert!((data[2] - 6.0).abs() < 1e-6);
        assert!((data[3] - 8.0).abs() < 1e-6);
    }

    #[test]
    fn test_scale_inplace_single_element() {
        let mut data = vec![5.0f32];
        scale_inplace(&mut data, 3.0);
        assert!(
            (data[0] - 15.0).abs() < 1e-6,
            "Expected 15.0, got {}",
            data[0]
        );
    }

    #[test]
    fn test_scale_inplace_very_large() {
        let n = 1_048_576;
        let mut data: Vec<f32> = vec![2.0; n];
        scale_inplace(&mut data, 0.5);
        for (i, val) in data.iter().enumerate().take(10) {
            assert!(
                (*val - 1.0).abs() < 1e-6,
                "Mismatch at index {i}: expected 1.0, got {val}"
            );
        }
        assert!((data[n - 1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_vadd() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![10.0f32, 20.0, 30.0, 40.0];
        let mut out = vec![0.0f32; 4];
        vadd(&a, &b, &mut out);
        assert!((out[0] - 11.0).abs() < 1e-6);
        assert!((out[3] - 44.0).abs() < 1e-6);
    }

    #[test]
    fn test_vmul() {
        let a = vec![2.0f32, 3.0, 4.0, 5.0];
        let b = vec![10.0f32, 20.0, 30.0, 40.0];
        let mut out = vec![0.0f32; 4];
        vmul(&a, &b, &mut out);
        assert!((out[0] - 20.0).abs() < 1e-6);
        assert!((out[3] - 200.0).abs() < 1e-6);
    }

    #[test]
    fn test_gemm_basic() {
        // 2x3 @ 3x2 = 2x2
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = vec![0.0f32; 4];
        gemm(&a, &b, &mut c, 2, 2, 3, 1.0, 0.0, false, false);
        assert!((c[0] - 58.0).abs() < 1e-4); // 1*7+2*9+3*11
        assert!((c[1] - 64.0).abs() < 1e-4); // 1*8+2*10+3*12
        assert!((c[2] - 139.0).abs() < 1e-4); // 4*7+5*9+6*11
        assert!((c[3] - 154.0).abs() < 1e-4); // 4*8+5*10+6*12
    }

    #[test]
    fn test_matrix_transpose() {
        // 2x3 → 3x2
        let src = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut dst = vec![0.0f32; 6];
        matrix_transpose(&mut dst, &src, 2, 3);
        assert_eq!(dst, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_rmsnorm_basic() {
        let dim = 4;
        let seq = 2;
        // Channel-first: x[d*seq + t]
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // 4 channels, 2 positions
        let w = vec![1.0, 1.0, 1.0, 1.0]; // identity weights
        let mut out = vec![0.0f32; dim * seq];
        rmsnorm(&mut out, &x, &w, dim, seq, 1e-5);

        // Verify: for position 0: values are 1,3,5,7
        // rms = sqrt((1+9+25+49)/4 + 1e-5) = sqrt(21.00001) ≈ 4.58258
        // out = val / rms
        let rms0 = ((1.0 + 9.0 + 25.0 + 49.0) / 4.0 + 1e-5f32).sqrt();
        assert!((out[0] - 1.0 / rms0).abs() < 1e-4);
        assert!((out[2] - 3.0 / rms0).abs() < 1e-4);
    }

    /// A token the model gives next to no probability costs its full negative
    /// log-likelihood: `ln(p + 1e-10)` capped every loss at 23 (the loss of a
    /// target 50 nats below the top logit read 23.03), so a run diverging on
    /// confident mistakes looked bounded.
    #[test]
    fn a_confident_mistake_costs_its_full_nll() {
        // [V = 2, S = 2] channel-first: position 0's target sits 50 below the
        // top logit, position 1's 100 below.
        let logits = vec![0.0f32, 0.0, 50.0, 100.0];
        let targets = vec![0u32, 0];
        let mut dlogits = vec![0.0f32; 4];
        let loss = cross_entropy_loss(&mut dlogits, &logits, &targets, 2, 2);
        // ln(1 + e^50) = 50 and ln(1 + e^100) = 100, in f64: mean 75.
        let want = (50.0f64 + (-50.0f64).exp().ln_1p() + 100.0) / 2.0;
        assert!((loss as f64 - want).abs() < 1e-3, "loss {loss} vs {want}");
        // The gradient is softmax - one-hot over the counted positions.
        assert!((dlogits[0] - (-0.5)).abs() < 1e-4);
        assert!((dlogits[2] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_cross_entropy_basic() {
        let vocab = 4;
        let seq = 1;
        // One position, 4 vocab items
        let logits = vec![1.0, 2.0, 3.0, 4.0]; // [V, S=1] channel-first
        let targets = vec![2u32]; // target is vocab index 2
        let mut dlogits = vec![0.0f32; vocab * seq];

        let loss = cross_entropy_loss(&mut dlogits, &logits, &targets, vocab, seq);

        // Softmax of [1,2,3,4]: sm = exp(x-4)/sum
        let max_v = 4.0f32;
        let exps: Vec<f32> = logits.iter().map(|x| (x - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let sm: Vec<f32> = exps.iter().map(|e| e / sum).collect();
        let expected_loss = -sm[2].ln();

        assert!(
            (loss - expected_loss).abs() < 1e-5,
            "loss: {loss} vs {expected_loss}"
        );
        for (v, &grad) in dlogits.iter().enumerate() {
            let one_hot = if v == 2 { 1.0 } else { 0.0 };
            let expected_grad = sm[v] - one_hot;
            assert!(
                (grad - expected_grad).abs() < 1e-5,
                "dlogits[{v}]: {grad} vs {expected_grad}"
            );
        }
    }

    #[test]
    fn test_silu_inplace() {
        let mut data = vec![0.0f32, 1.0, -1.0, 2.0, -2.0];
        silu_inplace(&mut data);

        // silu(0) = 0 * 0.5 = 0
        assert!((data[0] - 0.0).abs() < 1e-5);
        // silu(1) = 1 * sigmoid(1) ≈ 0.7311
        assert!((data[1] - 0.7311).abs() < 1e-3);
        // silu(-1) = -1 * sigmoid(-1) ≈ -0.2689
        assert!((data[2] - (-0.2689)).abs() < 1e-3);
    }

    #[test]
    fn test_embed_lookup_roundtrip() {
        let _vocab = 3;
        let dim = 2;
        let seq = 3;
        // embed: [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        let embed = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let tokens = vec![2u32, 0, 1];
        let mut x = vec![0.0f32; dim * seq];

        embed_lookup(&mut x, &embed, &tokens, dim, seq);

        // Token 2 at position 0: x[0*3+0]=0.5, x[1*3+0]=0.6
        assert!((x[0] - 0.5).abs() < 1e-6);
        assert!((x[3] - 0.6).abs() < 1e-6);
        // Token 0 at position 1: x[0*3+1]=0.1, x[1*3+1]=0.2
        assert!((x[1] - 0.1).abs() < 1e-6);
        assert!((x[4] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn test_embed_backward() {
        let dim = 2;
        let seq = 2;
        let vocab = 3;
        let dx = vec![1.0, 2.0, 3.0, 4.0]; // [dim=2, seq=2] channel-first
        let tokens = vec![1u32, 1]; // both positions point to token 1
        let mut d_embed = vec![0.0f32; vocab * dim];

        embed_backward(&mut d_embed, &dx, &tokens, dim, seq);

        // Token 1: d_embed[1*2+0] += dx[0*2+0] + dx[0*2+1] = 1+2 = 3
        //          d_embed[1*2+1] += dx[1*2+0] + dx[1*2+1] = 3+4 = 7
        assert!((d_embed[2] - 3.0).abs() < 1e-6);
        assert!((d_embed[3] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn ignored_targets_add_no_loss_or_gradient() {
        // [V=3, S=3] channel-first; position 1 is ignored.
        let (vocab, seq) = (3, 3);
        let logits = [0.2f32, 1.5, -0.3, 0.9, -1.0, 0.4, -0.5, 0.1, 2.0];
        let targets = [2u32, IGNORE_INDEX, 0];

        // The same two counted positions on their own.
        let column = |t: usize| -> Vec<f32> { (0..vocab).map(|v| logits[v * seq + t]).collect() };
        let kept: Vec<f32> = (0..vocab)
            .flat_map(|v| [column(0)[v], column(2)[v]])
            .collect();
        let mut kept_grad = vec![0.0f32; vocab * 2];
        let want = cross_entropy_loss(&mut kept_grad, &kept, &[2, 0], vocab, 2);

        let mut grad = vec![1.0f32; vocab * seq];
        let got = cross_entropy_loss(&mut grad, &logits, &targets, vocab, seq);
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        for v in 0..vocab {
            assert_eq!(grad[v * seq + 1], 0.0);
            assert!((grad[v * seq] - kept_grad[v * 2]).abs() < 1e-6);
            assert!((grad[v * seq + 2] - kept_grad[v * 2 + 1]).abs() < 1e-6);
        }

        // Nothing counted: no loss, no gradient.
        let mut none = vec![1.0f32; vocab * seq];
        let all_ignored = [IGNORE_INDEX; 3];
        assert_eq!(
            cross_entropy_loss(&mut none, &logits, &all_ignored, vocab, seq),
            0.0
        );
        assert!(none.iter().all(|g| *g == 0.0));
    }

    // These wrappers are safe functions over raw vDSP and BLAS calls, so a
    // slice that is shorter than the shape says must stop them in every build,
    // not only where debug assertions are on.

    #[test]
    #[should_panic(expected = "gemm")]
    fn gemm_rejects_a_short_left_operand() {
        let (a, b) = (vec![0.0f32; 5], vec![0.0f32; 12]);
        let mut c = vec![0.0f32; 8];
        gemm(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0, false, false);
    }

    #[test]
    #[should_panic(expected = "gemm")]
    fn gemm_rejects_a_short_right_operand() {
        let (a, b) = (vec![0.0f32; 6], vec![0.0f32; 11]);
        let mut c = vec![0.0f32; 8];
        gemm(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0, false, false);
    }

    #[test]
    #[should_panic(expected = "gemm")]
    fn gemm_rejects_a_short_output() {
        let (a, b) = (vec![0.0f32; 6], vec![0.0f32; 12]);
        let mut c = vec![0.0f32; 7];
        gemm(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0, false, false);
    }

    #[test]
    fn gemm_accepts_exactly_sized_operands_in_every_transpose_mode() {
        // a is 2x3, b is 3x4 (or their transposes stored as given).
        let a: Vec<f32> = (0..6).map(|x| x as f32).collect();
        let b: Vec<f32> = (0..12).map(|x| x as f32).collect();
        for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut c = vec![0.0f32; 8];
            gemm(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0, ta, tb);
            for i in 0..2 {
                for j in 0..4 {
                    let expected: f32 = (0..3)
                        .map(|p| {
                            let av = if ta { a[p * 2 + i] } else { a[i * 3 + p] };
                            let bv = if tb { b[j * 3 + p] } else { b[p * 4 + j] };
                            av * bv
                        })
                        .sum();
                    assert!(
                        (c[i * 4 + j] - expected).abs() < 1e-4,
                        "ta={ta} tb={tb} ({i},{j}): got={} expected={expected}",
                        c[i * 4 + j]
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "vadd")]
    fn vadd_rejects_mismatched_lengths() {
        let mut out = vec![0.0f32; 2];
        vadd(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], &mut out);
    }

    #[test]
    #[should_panic(expected = "vmul")]
    fn vmul_rejects_mismatched_lengths() {
        let mut out = vec![0.0f32; 3];
        vmul(&[1.0, 2.0, 3.0], &[1.0, 2.0], &mut out);
    }

    #[test]
    #[should_panic(expected = "matrix_transpose")]
    fn matrix_transpose_rejects_a_short_destination() {
        let src = vec![0.0f32; 6];
        let mut dst = vec![0.0f32; 5];
        matrix_transpose(&mut dst, &src, 2, 3);
    }

    #[test]
    #[should_panic(expected = "rmsnorm")]
    fn rmsnorm_rejects_a_short_weight() {
        let x = vec![1.0f32; 8];
        let mut out = vec![0.0f32; 8];
        rmsnorm(&mut out, &x, &[1.0; 3], 4, 2, 1e-6);
    }

    #[test]
    #[should_panic(expected = "rmsnorm_backward")]
    fn rmsnorm_backward_rejects_a_short_gradient() {
        let x = vec![1.0f32; 8];
        let (mut dx, mut dw) = (vec![0.0f32; 8], vec![0.0f32; 4]);
        rmsnorm_backward(&mut dx, &mut dw, &[1.0; 7], &x, &[1.0; 4], 4, 2, 1e-6);
    }

    #[test]
    #[should_panic(expected = "cross_entropy_loss")]
    fn cross_entropy_rejects_a_short_logit_buffer() {
        let mut grad = vec![0.0f32; 6];
        cross_entropy_loss(&mut grad, &[0.0; 5], &[0, 1], 3, 2);
    }

    #[test]
    #[should_panic(expected = "cross_entropy_loss")]
    fn cross_entropy_rejects_a_target_outside_the_vocabulary() {
        let mut grad = vec![0.0f32; 6];
        cross_entropy_loss(&mut grad, &[0.0; 6], &[0, 3], 3, 2);
    }

    #[test]
    fn gemm_short_circuits_zero_dimensions() {
        let mut c = vec![2.0f32, -4.0, 6.0, 8.0];
        // k == 0, beta == 0 -> zeroes C
        gemm(&[], &[], &mut c, 2, 2, 0, 1.0, 0.0, false, false);
        assert_eq!(c, vec![0.0; 4]);
        // k == 0, beta == 0.5 -> scales C
        let mut c2 = vec![2.0f32, -4.0, 6.0, 8.0];
        gemm(&[], &[], &mut c2, 2, 2, 0, 3.0, 0.5, false, false);
        assert_eq!(c2, vec![1.0, -2.0, 3.0, 4.0]);
        // m == 0 or n == 0 -> no-op (after shape bounds validation)
        let unused = vec![0.0f32; 16];
        gemm(&[], &unused, &mut [], 0, 4, 4, 1.0, 0.0, false, false);
        gemm(&unused, &[], &mut [], 4, 0, 4, 1.0, 0.0, false, false);
    }

    #[test]
    fn silu_and_softmax_inplace_match_reference() {
        let mut x = vec![-3.0f32, -1.0, 0.0, 1.0, 3.0, 5.0];
        let expected: Vec<f32> = x.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        silu_inplace(&mut x);
        for (a, b) in x.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "silu mismatch: {a} vs {b}");
        }

        let dim = 4;
        let seq = 3;
        let mut data = vec![
            1.0f32, 2.0, -1.0, // ch 0
            3.0, 0.0, 0.0, // ch 1
            -2.0, 1.0, 2.0, // ch 2
            0.5, -0.5, 1.5, // ch 3
        ];
        softmax_inplace(&mut data, dim, seq);
        for t in 0..seq {
            let sum: f32 = (0..dim).map(|d| data[d * seq + t]).sum();
            assert!((sum - 1.0).abs() < 1e-5, "softmax sum at t={t}: {sum}");
        }
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn rmsnorm_rejects_overflowing_dimensions() {
        rmsnorm(&mut [], &[], &[], usize::MAX / 2 + 1, 2, 1e-6);
    }
}
