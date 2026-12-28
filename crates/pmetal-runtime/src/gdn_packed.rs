//! Scalar-gate GDN prompt recurrence. Four lanes own a 128-wide state row.
//! Preserve the original four-term partial products and tree order: eight
//! partials per lane, then two XOR exchanges within the row.

use crate::error::{RuntimeError, RuntimeResult};
use crate::{InlineArray, MetalKernel, TemplateArg, compat::Dtype};
use std::sync::OnceLock;

const SOURCE: &str = r#"
    const uint lane = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y * 8 + lane / 4;
    const uint col = (lane % 4) * 32;
    const uint head = thread_position_in_grid.z;
    const uint steps = q_shape[1];
    const uint batch = head / VH;
    const uint vhead = head % VH;
    const uint khead = vhead / (VH / KH);
    const ulong base = (ulong(head) * 128 + row) * 128 + col;
    float mem[32];
    for (uint i = 0; i < 32; ++i) mem[i] = state[base+i];

    for (uint step = 0; step < steps; ++step) {
        const ulong pos = ulong(batch) * steps + step;
        const ulong key = (pos * KH + khead) * 128 + col;
        const ulong gate = pos * VH + vhead;
        const ulong value = gate * 128 + row;
        float part[8];
        for (uint j = 0; j < 8; ++j) {
            float sum = 0;
            for (uint c = 0; c < 4; ++c) {
                uint i = j*4+c;
                mem[i] *= decay[gate];
                sum += mem[i] * float(k[key+i]);
            }
            part[j] = sum;
        }
        for (uint stride = 1; stride < 8; stride *= 2)
            for (uint j = 0; j < 8; j += stride*2) part[j] += part[j+stride];
        float pred = part[0];
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);
        float update = (float(v[value]) - pred) * float(beta[gate]);
        for (uint j = 0; j < 8; ++j) {
            float sum = 0;
            for (uint c = 0; c < 4; ++c) {
                uint i = j*4+c;
                mem[i] += float(k[key+i]) * update;
                sum += mem[i] * float(q[key+i]);
            }
            part[j] = sum;
        }
        for (uint stride = 1; stride < 8; stride *= 2)
            for (uint j = 0; j < 8; j += stride*2) part[j] += part[j+stride];
        float result = part[0];
        result += simd_shuffle_xor(result, 1);
        result += simd_shuffle_xor(result, 2);
        if (col == 0) y[value] = OutT(result);
    }
    for (uint i = 0; i < 32; ++i) next_state[base+i] = mem[i];
"#;

pub(crate) fn prefill(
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
