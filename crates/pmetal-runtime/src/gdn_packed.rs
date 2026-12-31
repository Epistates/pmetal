//! Scalar-gate GDN prompt recurrence. Four lanes own a 128-wide state row.
//! Preserve the original four-term partial products and tree order: eight
//! partials per lane, then two XOR exchanges within the row.

use crate::error::{RuntimeError, RuntimeResult};
use crate::{InlineArray, MetalKernel, TemplateArg, compat::Dtype};
use std::sync::OnceLock;

const SOURCE: &str = r#"
    const uint lane = thread_position_in_grid.x;
    const uint row_in_sg = lane / 4;
    const uint lane_in_row = lane & 3u;
    const uint row = thread_position_in_grid.y * 8 + row_in_sg;
    const uint col = lane_in_row * 32;
    const uint head = thread_position_in_grid.z;
    const uint steps = q_shape[1];
    const uint batch = head / VH;
    const uint vhead = head % VH;
    const uint khead = vhead / (VH / KH);
    const ulong base = (ulong(head) * 128 + row) * 128 + col;
    const ulong k_stride = ulong(KH) * 128;
    const ulong v_stride = ulong(VH) * 128;
    const ulong g_stride = ulong(VH);
    const ulong qk_offset = (ulong(batch) * steps * KH + khead) * 128 + col;
    const ulong g_offset = ulong(batch) * steps * VH + vhead;
    const ulong v_offset = g_offset * 128 + row;

    auto q_ = q + qk_offset;
    auto k_ = k + qk_offset;
    auto v_ = v + v_offset;
    auto y_ = y + v_offset;
    auto g_ = decay + g_offset;
    auto beta_ = beta + g_offset;

    float mem[32];
    for (uint i = 0; i < 32; ++i) mem[i] = state[base + i];

    for (uint step = 0; step < steps; ++step) {
        const float gt = float(*g_);
        float part[8];
        for (uint j = 0; j < 8; ++j) {
            float sum = 0.0f;
            for (uint c = 0; c < 4; ++c) {
                uint i = j * 4 + c;
                mem[i] *= gt;
                sum += mem[i] * float(k_[i]);
            }
            part[j] = sum;
        }
        float pred =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);

        const float update = (float(*v_) - pred) * float(*beta_);
        for (uint j = 0; j < 8; ++j) {
            float sum = 0.0f;
            for (uint c = 0; c < 4; ++c) {
                uint i = j * 4 + c;
                mem[i] += float(k_[i]) * update;
                sum += mem[i] * float(q_[i]);
            }
            part[j] = sum;
        }
        float result =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        result += simd_shuffle_xor(result, 1);
        result += simd_shuffle_xor(result, 2);
        if (lane_in_row == 0) *y_ = OutT(result);

        q_ += k_stride;
        k_ += k_stride;
        v_ += v_stride;
        y_ += v_stride;
        g_ += g_stride;
        beta_ += g_stride;
    }
    for (uint i = 0; i < 32; ++i) next_state[base + i] = mem[i];
"#;

pub fn prefill(
    q: &InlineArray,
    k: &InlineArray,
    v: &InlineArray,
    g: &InlineArray,
    beta: &InlineArray,
    state: &InlineArray,
) -> RuntimeResult<(InlineArray, InlineArray)> {
    let ([b, t, hk, 128], [_, _, hv, 128]) = (q.shape(), v.shape()) else {
        return Err(RuntimeError::CxxException(
            "packed GDN requires 128-wide heads".into(),
        ));
    };
    let (b, t, hk, hv) = (*b, *t, *hk, *hv);
    if b <= 0
        || t <= 0
        || hk <= 0
        || hv <= 0
        || hv % hk != 0
        || b.checked_mul(hv).is_none()
        || k.shape() != q.shape()
        || v.shape() != [b, t, hv, 128]
        || g.shape() != [b, t, hv]
        || beta.shape() != g.shape()
        || state.shape() != [b, hv, 128, 128]
        || state.dtype() != Dtype::Float32
        || g.dtype() != Dtype::Float32
    {
        return Err(RuntimeError::CxxException(
            "invalid packed GDN geometry or state precision".into(),
        ));
    }
    if q.is_tracer()
        || k.is_tracer()
        || v.is_tracer()
        || g.is_tracer()
        || beta.is_tracer()
        || state.is_tracer()
    {
        return Err(RuntimeError::CxxException(
            "packed GDN Metal kernel does not support autograd tracers".into(),
        ));
    }
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_gdn_four_lane",
            &["q", "k", "v", "decay", "beta", "state"],
            &["y", "next_state"],
            SOURCE,
            "",
        )
        .expect("static GDN shader contains no NUL")
    });
    let out = kernel.call(
        &[q, k, v, g, beta, state],
        &[(v.shape(), q.dtype()), (state.shape(), state.dtype())],
        [32, 16, b * hv],
        [32, 2, 1],
        &[
            ("KH", TemplateArg::Int(hk)),
            ("VH", TemplateArg::Int(hv)),
            ("OutT", TemplateArg::Dtype(q.dtype())),
        ],
    )?;
    let [y, s] = out
        .try_into()
        .map_err(|_| RuntimeError::CxxException("expected two packed GDN outputs".into()))?;
    Ok((y, s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::random;

    fn max_abs_diff(a: &InlineArray, b: &InlineArray) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32)
            .subtract(&b.as_dtype(Dtype::Float32))
            .abs()
            .max(None);
        diff.eval();
        diff.item_f32()
    }

    #[test]
    fn packed_gdn_matches_standard_kernel_across_dtypes_and_shapes() {
        for &(b, t, hk, hv) in &[(1, 1, 2, 4), (1, 64, 2, 4), (2, 128, 2, 4)] {
            for &(dtype, tol) in &[
                (Dtype::Float32, 1e-5f32),
                (Dtype::Float16, 2e-2f32),
                (Dtype::Bfloat16, 4e-2f32),
            ] {
                random::seed(700 + (b * 1000 + t * 10 + hk) as u64);
                let q = random::normal(&[b, t, hk, 128], dtype);
                let k = random::normal(&[b, t, hk, 128], dtype)
                    .multiply(&InlineArray::from_f32(1.0 / (128.0f32).sqrt()))
                    .as_dtype(dtype);
                let v = random::normal(&[b, t, hv, 128], dtype);
                let g = random::uniform_range(0.5f32, 0.99f32, &[b, t, hv], Dtype::Float32);
                let beta = random::uniform_range(0.05f32, 0.9f32, &[b, t, hv], dtype);
                let state = random::normal(&[b, hv, 128, 128], Dtype::Float32);

                let (y_packed, s_packed) =
                    prefill(&q, &k, &v, &g, &beta, &state).expect("packed GDN prefill");
                let (y_std, s_std) = InlineArray::gdn_metal_step(&q, &k, &v, &g, &beta, &state, t);

                let y_diff = max_abs_diff(&y_packed, &y_std);
                let s_diff = max_abs_diff(&s_packed, &s_std);
                assert!(
                    y_diff <= tol && s_diff <= tol,
                    "b={b} t={t} dtype={dtype:?}: y_diff={y_diff} s_diff={s_diff} (tol={tol})"
                );
            }
        }
    }
}
