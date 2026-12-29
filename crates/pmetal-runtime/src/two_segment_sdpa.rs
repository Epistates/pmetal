//! Two-segment (shared-prefix + private-tail) scaled dot-product attention kernels.
//!
//! Eliminates copy-on-write duplication of long shared KV prefixes in multi-turn
//! chat and multi-user serving on Apple Silicon unified memory:
//! - Segment 1 (`prefix`): read-only `[Bp, Hkv, S_prefix, D]` (`Bp == 1` when
//!   shared across all `B` concurrent requests, or `Bp == B`). Never written.
//! - Segment 2 (`tail`): tiny per-request mutable `[B, Hkv, S_tail, D]`.
//!
//! The Metal kernels attend directly over both segments via online fp32 softmax
//! without ever concatenating them into a single buffer:
//! - General kernel for suffix prefill (`Q > 1`) and short prefixes.
//! - Multi-tail batched decode kernel (`B_TILE` up to 8 on M1/M2, up to 12 on
//!   M3/M4/M5) that loads each shared prefix K/V vector **once** and updates
//!   up to 12 users simultaneously in registers.
//! - Two-pass FlashDecoding Split-K (both single-stream and multi-tail batched)
//!   when `S_prefix >= 1024`, tuned per Apple Silicon GPU generation (M1–M5).

use crate::compat::Dtype;
use crate::error::{RuntimeError, RuntimeResult};
use crate::{InlineArray, MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

/// Parse the Apple GPU generation number from a Metal architecture string
/// (`"applegpu_g13g"` → `13`, `"applegpu_g16s"` → `16`, `"applegpu_g17s"` → `17`).
///
/// Mirrors `pmetal_metal::chip::architecture_gen` (which `pmetal-runtime` cannot
/// import directly because `pmetal-metal` dev-depends on `pmetal-runtime`) so
/// both crates resolve the exact same generation number across the workspace
/// (verified by `pmetal-metal/tests/device_agreement.rs`). Returns `0` when
/// `architecture` is not an `applegpu_g<digits>` identifier.
pub fn parse_architecture_gen(architecture: &str) -> u32 {
    let Some(rest) = architecture.strip_prefix("applegpu_g") else {
        return 0;
    };
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().unwrap_or(0)
}

/// Match an Apple Silicon marketing name token (`"m1"`..`"m5"`) on a digit
/// boundary so `"M10"` is never misclassified as M1.
fn parse_marketing_gen(name: &str) -> AppleGpuGen {
    let bytes = name.as_bytes();
    for (idx, window) in bytes.windows(2).enumerate() {
        let prev_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let next_ok = idx + 2 >= bytes.len() || !bytes[idx + 2].is_ascii_digit();
        if prev_ok && next_ok && window[0].eq_ignore_ascii_case(&b'm') {
            match window[1] {
                b'5' => return AppleGpuGen::M5,
                b'4' => return AppleGpuGen::M4,
                b'3' => return AppleGpuGen::M3,
                b'2' => return AppleGpuGen::M2,
                b'1' => return AppleGpuGen::M1,
                _ => {}
            }
        }
    }
    AppleGpuGen::Unknown
}

/// Apple Silicon GPU microarchitecture tuning for two-segment attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppleGpuGen {
    M1,
    M2,
    M3,
    M4,
    M5,
    Unknown,
}

impl AppleGpuGen {
    /// Map a numeric Metal architecture generation (`13` = M1, `14` = M2,
    /// `15` = M3, `16` = M4, `17+` = M5 or newer) to [`AppleGpuGen`].
    #[inline]
    pub const fn from_architecture_gen(arch_gen: u32) -> Self {
        match arch_gen {
            13 => Self::M1,
            14 => Self::M2,
            15 => Self::M3,
            16 => Self::M4,
            17.. => Self::M5,
            _ => Self::Unknown,
        }
    }

    /// Resolve [`AppleGpuGen`] from a Metal `architecture` string (canonical
    /// `applegpu_g<N>` prefix) and marketing `name` fallback.
    pub fn from_arch_and_name(arch: &str, name: &str) -> Self {
        let parsed = Self::from_architecture_gen(parse_architecture_gen(arch));
        if parsed != Self::Unknown {
            return parsed;
        }
        parse_marketing_gen(name)
    }
}

/// Hardware-tuned dispatch parameters for [`two_segment_sdpa`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppleGpuTuning {
    pub generation: AppleGpuGen,
    /// Maximum private tails coalesced per threadgroup when `Bp == 1`.
    pub max_batch_tile: i32,
    /// Maximum Split-K partitions for long shared prefixes.
    pub max_splits: i32,
}

impl AppleGpuTuning {
    /// Detect the active Apple Silicon GPU generation, falling back safely if
    /// no Metal device is attached (e.g. CPU-only test environments).
    pub fn detect() -> Self {
        static TUNING: OnceLock<AppleGpuTuning> = OnceLock::new();
        *TUNING.get_or_init(|| match crate::inline_array::device_info() {
            Ok(info) => Self::from_arch_and_name(&info.architecture, &info.device_name),
            Err(_) => Self::for_generation(AppleGpuGen::Unknown),
        })
    }

    /// Hardware dispatch tuning table for a resolved [`AppleGpuGen`].
    pub const fn for_generation(generation: AppleGpuGen) -> Self {
        match generation {
            AppleGpuGen::M5 => Self {
                generation,
                max_batch_tile: 12,
                max_splits: 64,
            },
            AppleGpuGen::M4 => Self {
                generation,
                max_batch_tile: 12,
                max_splits: 64,
            },
            AppleGpuGen::M3 => Self {
                generation,
                max_batch_tile: 12,
                max_splits: 48,
            },
            AppleGpuGen::M2 => Self {
                generation,
                max_batch_tile: 8,
                max_splits: 48,
            },
            AppleGpuGen::M1 | AppleGpuGen::Unknown => Self {
                generation,
                max_batch_tile: 8,
                max_splits: 32,
            },
        }
    }

    pub fn from_arch_and_name(arch: &str, name: &str) -> Self {
        Self::for_generation(AppleGpuGen::from_arch_and_name(arch, name))
    }
}

const GENERAL_SOURCE: &str = r#"
    constexpr int K_ELEMS = (D + 31) / 32;
    constexpr int V_ELEMS = (Dv + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint q_idx = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;

    uint B = uint(q_shape[0]);
    uint Hq = uint(q_shape[1]);
    uint Q = uint(q_shape[2]);
    uint Bp = uint(k_prefix_shape[0]);
    uint Hkv = uint(k_prefix_shape[1]);
    int S_prefix = k_prefix_shape[2];
    int S_tail = k_tail_shape[2];
    if (b >= B || hq >= Hq || q_idx >= Q) {
        return;
    }

    int IsCausal = iparams[0];
    int Window = iparams[1];
    int HasSoftcap = iparams[2];
    float attn_scale = fparams[0];
    float cap = fparams[1];

    uint hkv = hq / (Hq / Hkv);
    uint bp = (Bp == 1u) ? 0u : b;

    int t_len = max(0, min(S_tail, tail_lengths[b]));
    int total_len = S_prefix + t_len;
    int q_pos = query_offsets[b] + int(q_idx);
    int upper_lim = (IsCausal != 0) ? min(total_len, q_pos + 1) : total_len;
    int lower_lim = (Window > 0) ? max(0, q_pos - Window + 1) : 0;

    int p_start = clamp(lower_lim, 0, S_prefix);
    int p_end = clamp(upper_lim, 0, S_prefix);
    int lt_start = clamp(lower_lim - S_prefix, 0, t_len);
    int lt_end = clamp(upper_lim - S_prefix, 0, t_len);

    int64_t q_row_base = int64_t(b) * q_strides[0]
        + int64_t(hq) * q_strides[1]
        + int64_t(q_idx) * q_strides[2];
    int64_t q_d_stride = q_strides[3];

    float q_reg[K_ELEMS];
    float acc_reg[V_ELEMS];
    for (int e = 0; e < K_ELEMS; ++e) {
        int d = int(lane) + e * 32;
        q_reg[e] = (d < D) ? static_cast<float>(q[q_row_base + int64_t(d) * q_d_stride]) : 0.0f;
    }
    for (int e = 0; e < V_ELEMS; ++e) {
        acc_reg[e] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    if (p_start < p_end) {
        int64_t kp_base = int64_t(bp) * k_prefix_strides[0] + int64_t(hkv) * k_prefix_strides[1];
        int64_t kp_t_stride = k_prefix_strides[2];
        int64_t kp_d_stride = k_prefix_strides[3];
        int64_t vp_base = int64_t(bp) * v_prefix_strides[0] + int64_t(hkv) * v_prefix_strides[1];
        int64_t vp_t_stride = v_prefix_strides[2];
        int64_t vp_d_stride = v_prefix_strides[3];

        for (int t = p_start; t < p_end; ++t) {
            int64_t kr = kp_base + int64_t(t) * kp_t_stride;
            int64_t vr = vp_base + int64_t(t) * vp_t_stride;
            float dot = 0.0f;
            for (int e = 0; e < K_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < D) {
                    dot += q_reg[e] * static_cast<float>(k_prefix[kr + int64_t(d) * kp_d_stride]);
                }
            }
            float score = simd_sum(dot) * attn_scale;
            if (HasSoftcap != 0) {
                score = cap * tanh(score / cap);
            }
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = exp(score - m_new);
            l = l * alpha + p;
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                float vv = (d < Dv) ? static_cast<float>(v_prefix[vr + int64_t(d) * vp_d_stride]) : 0.0f;
                acc_reg[e] = acc_reg[e] * alpha + p * vv;
            }
            m = m_new;
        }
    }

    if (lt_start < lt_end && S_tail > 0) {
        int64_t kt_base = int64_t(b) * k_tail_strides[0] + int64_t(hkv) * k_tail_strides[1];
        int64_t kt_t_stride = k_tail_strides[2];
        int64_t kt_d_stride = k_tail_strides[3];
        int64_t vt_base = int64_t(b) * v_tail_strides[0] + int64_t(hkv) * v_tail_strides[1];
        int64_t vt_t_stride = v_tail_strides[2];
        int64_t vt_d_stride = v_tail_strides[3];

        for (int t = lt_start; t < lt_end; ++t) {
            int64_t kr = kt_base + int64_t(t) * kt_t_stride;
            int64_t vr = vt_base + int64_t(t) * vt_t_stride;
            float dot = 0.0f;
            for (int e = 0; e < K_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < D) {
                    dot += q_reg[e] * static_cast<float>(k_tail[kr + int64_t(d) * kt_d_stride]);
                }
            }
            float score = simd_sum(dot) * attn_scale;
            if (HasSoftcap != 0) {
                score = cap * tanh(score / cap);
            }
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = exp(score - m_new);
            l = l * alpha + p;
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                float vv = (d < Dv) ? static_cast<float>(v_tail[vr + int64_t(d) * vt_d_stride]) : 0.0f;
                acc_reg[e] = acc_reg[e] * alpha + p * vv;
            }
            m = m_new;
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    ulong out_row_base = ((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Q) + ulong(q_idx)) * ulong(Dv);
    for (int e = 0; e < V_ELEMS; ++e) {
        int d = int(lane) + e * 32;
        if (d < Dv) {
            out[out_row_base + ulong(d)] = static_cast<T>(acc_reg[e] * inv_l);
        }
    }
"#;

const BATCHED_DECODE_SOURCE: &str = r#"
    constexpr int K_ELEMS = (D + 31) / 32;
    constexpr int V_ELEMS = (Dv + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint hq = threadgroup_position_in_grid.y;
    uint tile_idx = threadgroup_position_in_grid.z;

    uint B = uint(q_shape[0]);
    uint Hq = uint(q_shape[1]);
    uint Hkv = uint(k_prefix_shape[1]);
    int S_prefix = k_prefix_shape[2];
    int S_tail = k_tail_shape[2];

    int B_TILE = iparams[4];
    uint b0 = tile_idx * uint(B_TILE);
    if (b0 >= B || hq >= Hq) {
        return;
    }
    int active_b = int(min(uint(B_TILE), B - b0));

    int IsCausal = iparams[0];
    int Window = iparams[1];
    int HasSoftcap = iparams[2];
    float attn_scale = fparams[0];
    float cap = fparams[1];
    uint hkv = hq / (Hq / Hkv);

    float q_reg[B_CAP][K_ELEMS];
    float acc_reg[B_CAP][V_ELEMS];
    float m_arr[B_CAP];
    float l_arr[B_CAP];
    threadgroup int t_len[B_CAP];
    threadgroup int p_start[B_CAP];
    threadgroup int p_end[B_CAP];
    threadgroup int lt_start[B_CAP];
    threadgroup int lt_end[B_CAP];
    threadgroup int union_p_start_tg;
    threadgroup int union_p_end_tg;

    if (lane == 0u) {
        int ups = S_prefix;
        int upe = 0;
        for (int bi = 0; bi < active_b; ++bi) {
            uint b = b0 + uint(bi);
            int tl = max(0, min(S_tail, tail_lengths[b]));
            t_len[bi] = tl;
            int total_len = S_prefix + tl;
            int q_pos = query_offsets[b];
            int upper_lim = (IsCausal != 0) ? min(total_len, q_pos + 1) : total_len;
            int lower_lim = (Window > 0) ? max(0, q_pos - Window + 1) : 0;
            int ps = clamp(lower_lim, 0, S_prefix);
            int pe = clamp(upper_lim, 0, S_prefix);
            p_start[bi] = ps;
            p_end[bi] = pe;
            lt_start[bi] = clamp(lower_lim - S_prefix, 0, tl);
            lt_end[bi] = clamp(upper_lim - S_prefix, 0, tl);
            if (ps < pe) {
                ups = min(ups, ps);
                upe = max(upe, pe);
            }
        }
        union_p_start_tg = ups;
        union_p_end_tg = upe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int union_p_start = union_p_start_tg;
    int union_p_end = union_p_end_tg;

    for (int bi = 0; bi < active_b; ++bi) {
        uint b = b0 + uint(bi);
        int64_t q_row_base = int64_t(b) * q_strides[0] + int64_t(hq) * q_strides[1];
        int64_t q_d_stride = q_strides[3];
        for (int e = 0; e < K_ELEMS; ++e) {
            int d = int(lane) + e * 32;
            q_reg[bi][e] = (d < D) ? static_cast<float>(q[q_row_base + int64_t(d) * q_d_stride]) : 0.0f;
        }
        for (int e = 0; e < V_ELEMS; ++e) {
            acc_reg[bi][e] = 0.0f;
        }
        m_arr[bi] = -INFINITY;
        l_arr[bi] = 0.0f;
    }

    // Read shared prefix ONCE for all active_b users in this tile.
    if (union_p_start < union_p_end) {
        int64_t kp_base = int64_t(hkv) * k_prefix_strides[1];
        int64_t kp_t_stride = k_prefix_strides[2];
        int64_t kp_d_stride = k_prefix_strides[3];
        int64_t vp_base = int64_t(hkv) * v_prefix_strides[1];
        int64_t vp_t_stride = v_prefix_strides[2];
        int64_t vp_d_stride = v_prefix_strides[3];

        float k_reg[K_ELEMS];
        float v_reg[V_ELEMS];
        for (int t = union_p_start; t < union_p_end; ++t) {
            int64_t kr = kp_base + int64_t(t) * kp_t_stride;
            int64_t vr = vp_base + int64_t(t) * vp_t_stride;
            for (int e = 0; e < K_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                k_reg[e] = (d < D) ? static_cast<float>(k_prefix[kr + int64_t(d) * kp_d_stride]) : 0.0f;
            }
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                v_reg[e] = (d < Dv) ? static_cast<float>(v_prefix[vr + int64_t(d) * vp_d_stride]) : 0.0f;
            }
            for (int bi = 0; bi < active_b; ++bi) {
                if (t >= p_start[bi] && t < p_end[bi]) {
                    float dot = 0.0f;
                    for (int e = 0; e < K_ELEMS; ++e) {
                        dot += q_reg[bi][e] * k_reg[e];
                    }
                    float score = simd_sum(dot) * attn_scale;
                    if (HasSoftcap != 0) {
                        score = cap * tanh(score / cap);
                    }
                    float m_new = max(m_arr[bi], score);
                    float alpha = (m_arr[bi] == -INFINITY) ? 0.0f : exp(m_arr[bi] - m_new);
                    float p = exp(score - m_new);
                    l_arr[bi] = l_arr[bi] * alpha + p;
                    for (int e = 0; e < V_ELEMS; ++e) {
                        acc_reg[bi][e] = acc_reg[bi][e] * alpha + p * v_reg[e];
                    }
                    m_arr[bi] = m_new;
                }
            }
        }
    }

    // Fold in each request's private tail.
    if (S_tail > 0) {
        int64_t kt_h_base = int64_t(hkv) * k_tail_strides[1];
        int64_t kt_t_stride = k_tail_strides[2];
        int64_t kt_d_stride = k_tail_strides[3];
        int64_t vt_h_base = int64_t(hkv) * v_tail_strides[1];
        int64_t vt_t_stride = v_tail_strides[2];
        int64_t vt_d_stride = v_tail_strides[3];

        for (int bi = 0; bi < active_b; ++bi) {
            uint b = b0 + uint(bi);
            int64_t kt_base = int64_t(b) * k_tail_strides[0] + kt_h_base;
            int64_t vt_base = int64_t(b) * v_tail_strides[0] + vt_h_base;
            for (int t = lt_start[bi]; t < lt_end[bi]; ++t) {
                int64_t kr = kt_base + int64_t(t) * kt_t_stride;
                int64_t vr = vt_base + int64_t(t) * vt_t_stride;
                float dot = 0.0f;
                for (int e = 0; e < K_ELEMS; ++e) {
                    int d = int(lane) + e * 32;
                    if (d < D) {
                        dot += q_reg[bi][e] * static_cast<float>(k_tail[kr + int64_t(d) * kt_d_stride]);
                    }
                }
                float score = simd_sum(dot) * attn_scale;
                if (HasSoftcap != 0) {
                    score = cap * tanh(score / cap);
                }
                float m_new = max(m_arr[bi], score);
                float alpha = (m_arr[bi] == -INFINITY) ? 0.0f : exp(m_arr[bi] - m_new);
                float p = exp(score - m_new);
                l_arr[bi] = l_arr[bi] * alpha + p;
                for (int e = 0; e < V_ELEMS; ++e) {
                    int d = int(lane) + e * 32;
                    float vv = (d < Dv) ? static_cast<float>(v_tail[vr + int64_t(d) * vt_d_stride]) : 0.0f;
                    acc_reg[bi][e] = acc_reg[bi][e] * alpha + p * vv;
                }
                m_arr[bi] = m_new;
            }
        }
    }

    for (int bi = 0; bi < active_b; ++bi) {
        uint b = b0 + uint(bi);
        float inv_l = (l_arr[bi] > 0.0f) ? (1.0f / l_arr[bi]) : 0.0f;
        ulong out_row_base = (ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Dv);
        for (int e = 0; e < V_ELEMS; ++e) {
            int d = int(lane) + e * 32;
            if (d < Dv) {
                out[out_row_base + ulong(d)] = static_cast<T>(acc_reg[bi][e] * inv_l);
            }
        }
    }
"#;

const SPLITK_GENERAL_SOURCE: &str = r#"
    constexpr int K_ELEMS = (D + 31) / 32;
    constexpr int V_ELEMS = (Dv + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint split_idx = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint bz = threadgroup_position_in_grid.z;

    uint B = uint(q_shape[0]);
    uint Hq = uint(q_shape[1]);
    uint Q = uint(q_shape[2]);
    uint Bp = uint(k_prefix_shape[0]);
    uint Hkv = uint(k_prefix_shape[1]);
    int S_prefix = k_prefix_shape[2];
    int S_tail = k_tail_shape[2];

    int Splits = iparams[3];
    uint b = bz / Q;
    uint q_idx = bz % Q;
    if (b >= B || hq >= Hq || int(split_idx) >= Splits) {
        return;
    }

    int IsCausal = iparams[0];
    int Window = iparams[1];
    int HasSoftcap = iparams[2];
    float attn_scale = fparams[0];
    float cap = fparams[1];
    uint hkv = hq / (Hq / Hkv);
    uint bp = (Bp == 1u) ? 0u : b;

    int t_len = max(0, min(S_tail, tail_lengths[b]));
    int total_len = S_prefix + t_len;
    int q_pos = query_offsets[b] + int(q_idx);
    int upper_lim = (IsCausal != 0) ? min(total_len, q_pos + 1) : total_len;
    int lower_lim = (Window > 0) ? max(0, q_pos - Window + 1) : 0;

    int chunk = max(1, (S_prefix + Splits - 1) / Splits);
    int c_start = int(split_idx) * chunk;
    int c_end = min(S_prefix, c_start + chunk);
    int p_start = max(clamp(lower_lim, 0, S_prefix), c_start);
    int p_end = min(clamp(upper_lim, 0, S_prefix), c_end);

    int lt_start = (int(split_idx) == Splits - 1) ? clamp(lower_lim - S_prefix, 0, t_len) : 0;
    int lt_end = (int(split_idx) == Splits - 1) ? clamp(upper_lim - S_prefix, 0, t_len) : 0;

    int64_t q_row_base = int64_t(b) * q_strides[0]
        + int64_t(hq) * q_strides[1]
        + int64_t(q_idx) * q_strides[2];
    int64_t q_d_stride = q_strides[3];

    float q_reg[K_ELEMS];
    float acc_reg[V_ELEMS];
    for (int e = 0; e < K_ELEMS; ++e) {
        int d = int(lane) + e * 32;
        q_reg[e] = (d < D) ? static_cast<float>(q[q_row_base + int64_t(d) * q_d_stride]) : 0.0f;
    }
    for (int e = 0; e < V_ELEMS; ++e) {
        acc_reg[e] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    if (p_start < p_end) {
        int64_t kp_base = int64_t(bp) * k_prefix_strides[0] + int64_t(hkv) * k_prefix_strides[1];
        int64_t kp_t_stride = k_prefix_strides[2];
        int64_t kp_d_stride = k_prefix_strides[3];
        int64_t vp_base = int64_t(bp) * v_prefix_strides[0] + int64_t(hkv) * v_prefix_strides[1];
        int64_t vp_t_stride = v_prefix_strides[2];
        int64_t vp_d_stride = v_prefix_strides[3];

        for (int t = p_start; t < p_end; ++t) {
            int64_t kr = kp_base + int64_t(t) * kp_t_stride;
            int64_t vr = vp_base + int64_t(t) * vp_t_stride;
            float dot = 0.0f;
            for (int e = 0; e < K_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < D) {
                    dot += q_reg[e] * static_cast<float>(k_prefix[kr + int64_t(d) * kp_d_stride]);
                }
            }
            float score = simd_sum(dot) * attn_scale;
            if (HasSoftcap != 0) {
                score = cap * tanh(score / cap);
            }
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = exp(score - m_new);
            l = l * alpha + p;
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                float vv = (d < Dv) ? static_cast<float>(v_prefix[vr + int64_t(d) * vp_d_stride]) : 0.0f;
                acc_reg[e] = acc_reg[e] * alpha + p * vv;
            }
            m = m_new;
        }
    }

    if (lt_start < lt_end && S_tail > 0) {
        int64_t kt_base = int64_t(b) * k_tail_strides[0] + int64_t(hkv) * k_tail_strides[1];
        int64_t kt_t_stride = k_tail_strides[2];
        int64_t kt_d_stride = k_tail_strides[3];
        int64_t vt_base = int64_t(b) * v_tail_strides[0] + int64_t(hkv) * v_tail_strides[1];
        int64_t vt_t_stride = v_tail_strides[2];
        int64_t vt_d_stride = v_tail_strides[3];

        for (int t = lt_start; t < lt_end; ++t) {
            int64_t kr = kt_base + int64_t(t) * kt_t_stride;
            int64_t vr = vt_base + int64_t(t) * vt_t_stride;
            float dot = 0.0f;
            for (int e = 0; e < K_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < D) {
                    dot += q_reg[e] * static_cast<float>(k_tail[kr + int64_t(d) * kt_d_stride]);
                }
            }
            float score = simd_sum(dot) * attn_scale;
            if (HasSoftcap != 0) {
                score = cap * tanh(score / cap);
            }
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = exp(score - m_new);
            l = l * alpha + p;
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                float vv = (d < Dv) ? static_cast<float>(v_tail[vr + int64_t(d) * vt_d_stride]) : 0.0f;
                acc_reg[e] = acc_reg[e] * alpha + p * vv;
            }
            m = m_new;
        }
    }

    ulong ml_idx = (((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Q) + ulong(q_idx)) * ulong(Splits)) + ulong(split_idx);
    if (lane == 0u) {
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
    }
    ulong po_base = ml_idx * ulong(Dv);
    for (int e = 0; e < V_ELEMS; ++e) {
        int d = int(lane) + e * 32;
        if (d < Dv) {
            partial_out[po_base + ulong(d)] = acc_reg[e];
        }
    }
"#;

const BATCHED_SPLITK_SOURCE: &str = r#"
    constexpr int K_ELEMS = (D + 31) / 32;
    constexpr int V_ELEMS = (Dv + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint split_idx = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint tile_idx = threadgroup_position_in_grid.z;

    uint B = uint(q_shape[0]);
    uint Hq = uint(q_shape[1]);
    uint Hkv = uint(k_prefix_shape[1]);
    int S_prefix = k_prefix_shape[2];
    int S_tail = k_tail_shape[2];

    int Splits = iparams[3];
    int B_TILE = iparams[4];
    uint b0 = tile_idx * uint(B_TILE);
    if (b0 >= B || hq >= Hq || int(split_idx) >= Splits) {
        return;
    }
    int active_b = int(min(uint(B_TILE), B - b0));

    int IsCausal = iparams[0];
    int Window = iparams[1];
    int HasSoftcap = iparams[2];
    float attn_scale = fparams[0];
    float cap = fparams[1];
    uint hkv = hq / (Hq / Hkv);

    int chunk = max(1, (S_prefix + Splits - 1) / Splits);
    int c_start = int(split_idx) * chunk;
    int c_end = min(S_prefix, c_start + chunk);

    float q_reg[B_CAP][K_ELEMS];
    float acc_reg[B_CAP][V_ELEMS];
    float m_arr[B_CAP];
    float l_arr[B_CAP];
    threadgroup int t_len[B_CAP];
    threadgroup int p_start[B_CAP];
    threadgroup int p_end[B_CAP];
    threadgroup int lt_start[B_CAP];
    threadgroup int lt_end[B_CAP];
    threadgroup int union_p_start_tg;
    threadgroup int union_p_end_tg;

    if (lane == 0u) {
        int ups = c_end;
        int upe = c_start;
        for (int bi = 0; bi < active_b; ++bi) {
            uint b = b0 + uint(bi);
            int tl = max(0, min(S_tail, tail_lengths[b]));
            t_len[bi] = tl;
            int total_len = S_prefix + tl;
            int q_pos = query_offsets[b];
            int upper_lim = (IsCausal != 0) ? min(total_len, q_pos + 1) : total_len;
            int lower_lim = (Window > 0) ? max(0, q_pos - Window + 1) : 0;
            int ps = max(clamp(lower_lim, 0, S_prefix), c_start);
            int pe = min(clamp(upper_lim, 0, S_prefix), c_end);
            p_start[bi] = ps;
            p_end[bi] = pe;
            lt_start[bi] = (int(split_idx) == Splits - 1) ? clamp(lower_lim - S_prefix, 0, tl) : 0;
            lt_end[bi] = (int(split_idx) == Splits - 1) ? clamp(upper_lim - S_prefix, 0, tl) : 0;
            if (ps < pe) {
                ups = min(ups, ps);
                upe = max(upe, pe);
            }
        }
        union_p_start_tg = ups;
        union_p_end_tg = upe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int union_p_start = union_p_start_tg;
    int union_p_end = union_p_end_tg;

    for (int bi = 0; bi < active_b; ++bi) {
        uint b = b0 + uint(bi);
        int64_t q_row_base = int64_t(b) * q_strides[0] + int64_t(hq) * q_strides[1];
        int64_t q_d_stride = q_strides[3];
        for (int e = 0; e < K_ELEMS; ++e) {
            int d = int(lane) + e * 32;
            q_reg[bi][e] = (d < D) ? static_cast<float>(q[q_row_base + int64_t(d) * q_d_stride]) : 0.0f;
        }
        for (int e = 0; e < V_ELEMS; ++e) {
            acc_reg[bi][e] = 0.0f;
        }
        m_arr[bi] = -INFINITY;
        l_arr[bi] = 0.0f;
    }

    if (union_p_start < union_p_end) {
        int64_t kp_base = int64_t(hkv) * k_prefix_strides[1];
        int64_t kp_t_stride = k_prefix_strides[2];
        int64_t kp_d_stride = k_prefix_strides[3];
        int64_t vp_base = int64_t(hkv) * v_prefix_strides[1];
        int64_t vp_t_stride = v_prefix_strides[2];
        int64_t vp_d_stride = v_prefix_strides[3];

        float k_reg[K_ELEMS];
        float v_reg[V_ELEMS];
        for (int t = union_p_start; t < union_p_end; ++t) {
            int64_t kr = kp_base + int64_t(t) * kp_t_stride;
            int64_t vr = vp_base + int64_t(t) * vp_t_stride;
            for (int e = 0; e < K_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                k_reg[e] = (d < D) ? static_cast<float>(k_prefix[kr + int64_t(d) * kp_d_stride]) : 0.0f;
            }
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                v_reg[e] = (d < Dv) ? static_cast<float>(v_prefix[vr + int64_t(d) * vp_d_stride]) : 0.0f;
            }
            for (int bi = 0; bi < active_b; ++bi) {
                if (t >= p_start[bi] && t < p_end[bi]) {
                    float dot = 0.0f;
                    for (int e = 0; e < K_ELEMS; ++e) {
                        dot += q_reg[bi][e] * k_reg[e];
                    }
                    float score = simd_sum(dot) * attn_scale;
                    if (HasSoftcap != 0) {
                        score = cap * tanh(score / cap);
                    }
                    float m_new = max(m_arr[bi], score);
                    float alpha = (m_arr[bi] == -INFINITY) ? 0.0f : exp(m_arr[bi] - m_new);
                    float p = exp(score - m_new);
                    l_arr[bi] = l_arr[bi] * alpha + p;
                    for (int e = 0; e < V_ELEMS; ++e) {
                        acc_reg[bi][e] = acc_reg[bi][e] * alpha + p * v_reg[e];
                    }
                    m_arr[bi] = m_new;
                }
            }
        }
    }

    if (S_tail > 0 && int(split_idx) == Splits - 1) {
        int64_t kt_h_base = int64_t(hkv) * k_tail_strides[1];
        int64_t kt_t_stride = k_tail_strides[2];
        int64_t kt_d_stride = k_tail_strides[3];
        int64_t vt_h_base = int64_t(hkv) * v_tail_strides[1];
        int64_t vt_t_stride = v_tail_strides[2];
        int64_t vt_d_stride = v_tail_strides[3];

        for (int bi = 0; bi < active_b; ++bi) {
            uint b = b0 + uint(bi);
            int64_t kt_base = int64_t(b) * k_tail_strides[0] + kt_h_base;
            int64_t vt_base = int64_t(b) * v_tail_strides[0] + vt_h_base;
            for (int t = lt_start[bi]; t < lt_end[bi]; ++t) {
                int64_t kr = kt_base + int64_t(t) * kt_t_stride;
                int64_t vr = vt_base + int64_t(t) * vt_t_stride;
                float dot = 0.0f;
                for (int e = 0; e < K_ELEMS; ++e) {
                    int d = int(lane) + e * 32;
                    if (d < D) {
                        dot += q_reg[bi][e] * static_cast<float>(k_tail[kr + int64_t(d) * kt_d_stride]);
                    }
                }
                float score = simd_sum(dot) * attn_scale;
                if (HasSoftcap != 0) {
                    score = cap * tanh(score / cap);
                }
                float m_new = max(m_arr[bi], score);
                float alpha = (m_arr[bi] == -INFINITY) ? 0.0f : exp(m_arr[bi] - m_new);
                float p = exp(score - m_new);
                l_arr[bi] = l_arr[bi] * alpha + p;
                for (int e = 0; e < V_ELEMS; ++e) {
                    int d = int(lane) + e * 32;
                    float vv = (d < Dv) ? static_cast<float>(v_tail[vr + int64_t(d) * vt_d_stride]) : 0.0f;
                    acc_reg[bi][e] = acc_reg[bi][e] * alpha + p * vv;
                }
                m_arr[bi] = m_new;
            }
        }
    }

    for (int bi = 0; bi < active_b; ++bi) {
        uint b = b0 + uint(bi);
        ulong ml_idx = ((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Splits)) + ulong(split_idx);
        if (lane == 0u) {
            partial_m[ml_idx] = m_arr[bi];
            partial_l[ml_idx] = l_arr[bi];
        }
        ulong po_base = ml_idx * ulong(Dv);
        for (int e = 0; e < V_ELEMS; ++e) {
            int d = int(lane) + e * 32;
            if (d < Dv) {
                partial_out[po_base + ulong(d)] = acc_reg[bi][e];
            }
        }
    }
"#;

const SPLITK_REDUCE_SOURCE: &str = r#"
    constexpr int V_ELEMS = (Dv + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint q_idx = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;

    uint B = uint(partial_m_shape[0]);
    uint Hq = uint(partial_m_shape[1]);
    uint Q = uint(partial_m_shape[2]);
    int Splits = partial_m_shape[3];
    if (b >= B || hq >= Hq || q_idx >= Q) {
        return;
    }

    ulong ml_base = ((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Q) + ulong(q_idx)) * ulong(Splits);

    float m_global = -INFINITY;
    for (int s = 0; s < Splits; ++s) {
        if (partial_l[ml_base + ulong(s)] > 0.0f) {
            m_global = max(m_global, partial_m[ml_base + ulong(s)]);
        }
    }

    float l_global = 0.0f;
    float acc[V_ELEMS];
    for (int e = 0; e < V_ELEMS; ++e) {
        acc[e] = 0.0f;
    }

    for (int s = 0; s < Splits; ++s) {
        ulong ml_idx = ml_base + ulong(s);
        float ls = partial_l[ml_idx];
        if (ls > 0.0f) {
            float w = exp(partial_m[ml_idx] - m_global);
            l_global += w * ls;
            ulong po_base = ml_idx * ulong(Dv);
            for (int e = 0; e < V_ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < Dv) {
                    acc[e] += w * partial_out[po_base + ulong(d)];
                }
            }
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    ulong out_row_base = ((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Q) + ulong(q_idx)) * ulong(Dv);
    for (int e = 0; e < V_ELEMS; ++e) {
        int d = int(lane) + e * 32;
        if (d < Dv) {
            out[out_row_base + ulong(d)] = static_cast<T>(acc[e] * inv_l);
        }
    }
"#;

fn general_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_two_seg_sdpa_general",
            &[
                "q",
                "k_prefix",
                "v_prefix",
                "k_tail",
                "v_tail",
                "tail_lengths",
                "query_offsets",
                "iparams",
                "fparams",
            ],
            &["out"],
            GENERAL_SOURCE,
            HEADER,
        )
        .expect("pmetal_two_seg_sdpa_general kernel has no NUL byte")
        .allow_strided_inputs()
    })
}

fn batched_decode_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_two_seg_sdpa_batched_decode",
            &[
                "q",
                "k_prefix",
                "v_prefix",
                "k_tail",
                "v_tail",
                "tail_lengths",
                "query_offsets",
                "iparams",
                "fparams",
            ],
            &["out"],
            BATCHED_DECODE_SOURCE,
            HEADER,
        )
        .expect("pmetal_two_seg_sdpa_batched_decode kernel has no NUL byte")
        .allow_strided_inputs()
    })
}

fn splitk_general_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_two_seg_sdpa_splitk",
            &[
                "q",
                "k_prefix",
                "v_prefix",
                "k_tail",
                "v_tail",
                "tail_lengths",
                "query_offsets",
                "iparams",
                "fparams",
            ],
            &["partial_out", "partial_m", "partial_l"],
            SPLITK_GENERAL_SOURCE,
            HEADER,
        )
        .expect("pmetal_two_seg_sdpa_splitk kernel has no NUL byte")
        .allow_strided_inputs()
    })
}

fn batched_splitk_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_two_seg_sdpa_batched_splitk",
            &[
                "q",
                "k_prefix",
                "v_prefix",
                "k_tail",
                "v_tail",
                "tail_lengths",
                "query_offsets",
                "iparams",
                "fparams",
            ],
            &["partial_out", "partial_m", "partial_l"],
            BATCHED_SPLITK_SOURCE,
            HEADER,
        )
        .expect("pmetal_two_seg_sdpa_batched_splitk kernel has no NUL byte")
        .allow_strided_inputs()
    })
}

fn splitk_reduce_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_two_seg_sdpa_reduce",
            &["partial_out", "partial_m", "partial_l"],
            &["out"],
            SPLITK_REDUCE_SOURCE,
            HEADER,
        )
        .expect("pmetal_two_seg_sdpa_reduce kernel has no NUL byte")
    })
}

fn dim_batch_cap(max_dim: i32, tuning: AppleGpuTuning) -> i32 {
    if max_dim > 256 {
        2
    } else if max_dim > 128 {
        if tuning.max_batch_tile >= 12 { 6 } else { 4 }
    } else {
        tuning.max_batch_tile
    }
}

fn select_b_cap(b_tile: i32, dim_cap: i32) -> i32 {
    if dim_cap <= 4 || b_tile > 4 {
        dim_cap
    } else {
        4
    }
}

fn clamp_batch_tile(b: i32, max_dim: i32, tuning: AppleGpuTuning) -> i32 {
    b.min(dim_batch_cap(max_dim, tuning)).max(1)
}

fn choose_splits(
    s_prefix: i32,
    batch_or_tiles: i32,
    hq: i32,
    q_len: i32,
    tuning: AppleGpuTuning,
) -> i32 {
    let target_splits = (s_prefix / 256).clamp(1, tuning.max_splits);
    // Keep total workgroups well bounded while saturating high-core Ultra/Max dies.
    let active_heads = (batch_or_tiles * hq * q_len).max(1);
    let max_by_tgs = (2048 / active_heads).max(2);
    target_splits.min(max_by_tgs).max(1)
}

/// Fused two-segment SDPA over an immutable shared prefix `(k_prefix, v_prefix)`
/// and a per-request mutable tail `(k_tail, v_tail)` without ever concatenating
/// the two buffers.
///
/// * `q`: `[B, Hq, Q, D]`
/// * `k_prefix`: `[Bp, Hkv, S_prefix, D]` (`Bp == 1` or `Bp == B`)
/// * `v_prefix`: `[Bp, Hkv, S_prefix, Dv]`
/// * `k_tail`: `[B, Hkv, S_tail, D]` (`S_tail` may be `0`)
/// * `v_tail`: `[B, Hkv, S_tail, Dv]`
/// * `tail_lengths`: optional `[B]` i32 valid length inside `tail` per row (default `S_tail`)
/// * `query_offsets`: optional `[B]` i32 logical position of query 0 per row
///   (default `S_prefix + tail_len - Q`)
#[allow(clippy::too_many_arguments)]
pub fn two_segment_sdpa(
    q: &InlineArray,
    k_prefix: &InlineArray,
    v_prefix: &InlineArray,
    k_tail: &InlineArray,
    v_tail: &InlineArray,
    tail_lengths: Option<&InlineArray>,
    query_offsets: Option<&InlineArray>,
    scale: f32,
    is_causal: bool,
    sliding_window: Option<i32>,
    logit_softcap: Option<f32>,
) -> RuntimeResult<InlineArray> {
    if q.is_tracer()
        || k_prefix.is_tracer()
        || v_prefix.is_tracer()
        || k_tail.is_tracer()
        || v_tail.is_tracer()
        || tail_lengths.is_some_and(InlineArray::is_tracer)
        || query_offsets.is_some_and(InlineArray::is_tracer)
    {
        return Err(RuntimeError::CxxException(
            "two_segment_sdpa Metal kernel does not support autograd tracers".to_string(),
        ));
    }
    if q.ndim() != 4
        || k_prefix.ndim() != 4
        || v_prefix.ndim() != 4
        || k_tail.ndim() != 4
        || v_tail.ndim() != 4
    {
        return Err(RuntimeError::CxxException(
            "two_segment_sdpa expects 4D q, k_prefix, v_prefix, k_tail, v_tail".to_string(),
        ));
    }
    let b = q.dim(0);
    let hq = q.dim(1);
    let q_len = q.dim(2);
    let d = q.dim(3);
    let bp = k_prefix.dim(0);
    let hkv = k_prefix.dim(1);
    let s_prefix = k_prefix.dim(2);
    let dv = v_prefix.dim(3);
    let s_tail = k_tail.dim(2);

    if !matches!(q.dtype(), Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return Err(RuntimeError::CxxException(format!(
            "two_segment_sdpa requires floating-point q, got {:?}",
            q.dtype()
        )));
    }
    if (bp != 1 && bp != b) || v_prefix.dim(0) != bp {
        return Err(RuntimeError::CxxException(format!(
            "two_segment_sdpa prefix batch {bp} must be 1 or match q batch {b}"
        )));
    }
    if k_tail.dim(0) != b || v_tail.dim(0) != b {
        return Err(RuntimeError::CxxException(
            "two_segment_sdpa tail batch must match q".to_string(),
        ));
    }
    if v_prefix.dim(1) != hkv
        || v_prefix.dim(2) != s_prefix
        || k_prefix.dim(3) != d
        || k_tail.dim(1) != hkv
        || k_tail.dim(3) != d
        || v_tail.dim(1) != hkv
        || v_tail.dim(2) != s_tail
        || v_tail.dim(3) != dv
    {
        return Err(RuntimeError::CxxException(
            "two_segment_sdpa head or feature dimensions mismatch".to_string(),
        ));
    }
    if d <= 0 || dv <= 0 || hkv <= 0 || hq % hkv != 0 {
        return Err(RuntimeError::CxxException(format!(
            "two_segment_sdpa invalid dims Hq={hq}, Hkv={hkv}, D={d}, Dv={dv}"
        )));
    }

    let out_dtype = q.dtype();
    if b == 0 || q_len == 0 {
        return Ok(InlineArray::zeros(&[b, hq, q_len, dv], out_dtype.as_i32()));
    }

    let tail_len_arr = match tail_lengths {
        Some(t) => {
            if t.ndim() != 1 || t.dim(0) != b {
                return Err(RuntimeError::CxxException(format!(
                    "two_segment_sdpa tail_lengths expected [{b}], got {:?}",
                    t.shape()
                )));
            }
            if t.dtype() == Dtype::Int32 {
                t.clone()
            } else {
                t.as_dtype(Dtype::Int32.as_i32())
            }
        }
        None => InlineArray::from_i32_slice(&vec![s_tail; b as usize]),
    };

    let query_off_arr = match query_offsets {
        Some(o) => {
            if o.ndim() != 1 || o.dim(0) != b {
                return Err(RuntimeError::CxxException(format!(
                    "two_segment_sdpa query_offsets expected [{b}], got {:?}",
                    o.shape()
                )));
            }
            if o.dtype() == Dtype::Int32 {
                o.clone()
            } else {
                o.as_dtype(Dtype::Int32.as_i32())
            }
        }
        None => {
            let off = (s_prefix + s_tail - q_len).max(0);
            InlineArray::from_i32_slice(&vec![off; b as usize])
        }
    };

    let kp = if k_prefix.dtype() == out_dtype {
        k_prefix.clone()
    } else {
        k_prefix.as_dtype(out_dtype.as_i32())
    };
    let vp = if v_prefix.dtype() == out_dtype {
        v_prefix.clone()
    } else {
        v_prefix.as_dtype(out_dtype.as_i32())
    };
    let (kt, vt) = if s_tail == 0 {
        // Bind a minimal 1-slot buffer when tail is empty so every Metal driver
        // receives a non-zero allocation; tail_lengths/s_tail still guard reads.
        (
            InlineArray::zeros(&[1, hkv, 1, d], out_dtype.as_i32()),
            InlineArray::zeros(&[1, hkv, 1, dv], out_dtype.as_i32()),
        )
    } else {
        let kt = if k_tail.dtype() == out_dtype {
            k_tail.clone()
        } else {
            k_tail.as_dtype(out_dtype.as_i32())
        };
        let vt = if v_tail.dtype() == out_dtype {
            v_tail.clone()
        } else {
            v_tail.as_dtype(out_dtype.as_i32())
        };
        (kt, vt)
    };
    // Keep tail_len_arr clamped to 0 when we substituted a dummy 1-token buffer.
    let tail_len_arg = if s_tail == 0 {
        InlineArray::from_i32_slice(&vec![0i32; b as usize])
    } else {
        tail_len_arr
    };

    let window = sliding_window.filter(|&w| w > 0).unwrap_or(0);
    let (has_softcap, cap) = match logit_softcap {
        Some(c) if c > 0.0 && c.is_finite() => (1i32, c),
        _ => (0i32, 1.0f32),
    };
    let fparams = InlineArray::from_slice(&[scale, cap], &[2]);

    let tuning = AppleGpuTuning::detect();
    let max_dim = d.max(dv);
    let dim_cap = dim_batch_cap(max_dim, tuning);

    // Path 1: Batched decode (Q == 1, B >= 2, shared prefix Bp == 1) coalescing
    // multiple private tails over one shared prefix read.
    if q_len == 1 && b >= 2 && bp == 1 {
        let b_tile = clamp_batch_tile(b, max_dim, tuning);
        let b_cap = select_b_cap(b_tile, dim_cap);
        let num_tiles = (b + b_tile - 1) / b_tile;
        if s_prefix >= 1024 {
            let splits = choose_splits(s_prefix, num_tiles, hq, 1, tuning);
            if splits >= 2 {
                let iparams = InlineArray::from_i32_slice_shaped(
                    &[i32::from(is_causal), window, has_softcap, splits, b_tile],
                    &[5],
                );
                let mut partials = batched_splitk_kernel().call(
                    &[
                        q,
                        &kp,
                        &vp,
                        &kt,
                        &vt,
                        &tail_len_arg,
                        &query_off_arr,
                        &iparams,
                        &fparams,
                    ],
                    &[
                        (&[b, hq, 1, splits, dv], Dtype::Float32),
                        (&[b, hq, 1, splits], Dtype::Float32),
                        (&[b, hq, 1, splits], Dtype::Float32),
                    ],
                    [splits * 32, hq, num_tiles],
                    [32, 1, 1],
                    &[
                        ("T", TemplateArg::Dtype(out_dtype)),
                        ("D", TemplateArg::Int(d)),
                        ("Dv", TemplateArg::Int(dv)),
                        ("B_CAP", TemplateArg::Int(b_cap)),
                    ],
                )?;
                let part_l = partials.pop().ok_or_else(|| {
                    RuntimeError::CxxException(
                        "two_segment_sdpa splitk missing partial l output".to_string(),
                    )
                })?;
                let part_m = partials.pop().ok_or_else(|| {
                    RuntimeError::CxxException(
                        "two_segment_sdpa splitk missing partial m output".to_string(),
                    )
                })?;
                let part_o = partials.pop().ok_or_else(|| {
                    RuntimeError::CxxException(
                        "two_segment_sdpa splitk missing partial o output".to_string(),
                    )
                })?;
                let mut out = splitk_reduce_kernel().call(
                    &[&part_o, &part_m, &part_l],
                    &[(&[b, hq, 1, dv], out_dtype)],
                    [32, hq, b],
                    [32, 1, 1],
                    &[
                        ("T", TemplateArg::Dtype(out_dtype)),
                        ("Dv", TemplateArg::Int(dv)),
                    ],
                )?;
                return out.pop().ok_or_else(|| {
                    RuntimeError::CxxException("two_segment_sdpa reduce missing output".to_string())
                });
            }
        }

        let iparams = InlineArray::from_i32_slice_shaped(
            &[i32::from(is_causal), window, has_softcap, 1, b_tile],
            &[5],
        );
        let mut outputs = batched_decode_kernel().call(
            &[
                q,
                &kp,
                &vp,
                &kt,
                &vt,
                &tail_len_arg,
                &query_off_arr,
                &iparams,
                &fparams,
            ],
            &[(&[b, hq, 1, dv], out_dtype)],
            [32, hq, num_tiles],
            [32, 1, 1],
            &[
                ("T", TemplateArg::Dtype(out_dtype)),
                ("D", TemplateArg::Int(d)),
                ("Dv", TemplateArg::Int(dv)),
                ("B_CAP", TemplateArg::Int(b_cap)),
            ],
        )?;
        return outputs.pop().ok_or_else(|| {
            RuntimeError::CxxException("two_segment_sdpa batched decode missing output".to_string())
        });
    }

    // Path 2: Split-K FlashDecoding for long prefixes with small Q (single-stream
    // decode or small verification / suffix chunks).
    if s_prefix >= 1024 && q_len <= 8 {
        let splits = choose_splits(s_prefix, b, hq, q_len, tuning);
        if splits >= 2 {
            let iparams = InlineArray::from_i32_slice_shaped(
                &[i32::from(is_causal), window, has_softcap, splits, 1],
                &[5],
            );
            let mut partials = splitk_general_kernel().call(
                &[
                    q,
                    &kp,
                    &vp,
                    &kt,
                    &vt,
                    &tail_len_arg,
                    &query_off_arr,
                    &iparams,
                    &fparams,
                ],
                &[
                    (&[b, hq, q_len, splits, dv], Dtype::Float32),
                    (&[b, hq, q_len, splits], Dtype::Float32),
                    (&[b, hq, q_len, splits], Dtype::Float32),
                ],
                [splits * 32, hq, b * q_len],
                [32, 1, 1],
                &[
                    ("T", TemplateArg::Dtype(out_dtype)),
                    ("D", TemplateArg::Int(d)),
                    ("Dv", TemplateArg::Int(dv)),
                ],
            )?;
            let part_l = partials.pop().ok_or_else(|| {
                RuntimeError::CxxException(
                    "two_segment_sdpa splitk general missing partial l output".to_string(),
                )
            })?;
            let part_m = partials.pop().ok_or_else(|| {
                RuntimeError::CxxException(
                    "two_segment_sdpa splitk general missing partial m output".to_string(),
                )
            })?;
            let part_o = partials.pop().ok_or_else(|| {
                RuntimeError::CxxException(
                    "two_segment_sdpa splitk general missing partial o output".to_string(),
                )
            })?;
            let grid_x = q_len.checked_mul(32).ok_or_else(|| {
                RuntimeError::CxxException("two_segment_sdpa reduce grid overflow".to_string())
            })?;
            let mut out = splitk_reduce_kernel().call(
                &[&part_o, &part_m, &part_l],
                &[(&[b, hq, q_len, dv], out_dtype)],
                [grid_x, hq, b],
                [32, 1, 1],
                &[
                    ("T", TemplateArg::Dtype(out_dtype)),
                    ("Dv", TemplateArg::Int(dv)),
                ],
            )?;
            return out.pop().ok_or_else(|| {
                RuntimeError::CxxException("two_segment_sdpa reduce missing output".to_string())
            });
        }
    }

    // Path 3: General suffix prefill / short prefix decode.
    let iparams = InlineArray::from_i32_slice_shaped(
        &[i32::from(is_causal), window, has_softcap, 1, 1],
        &[5],
    );
    let grid_x = q_len.checked_mul(32).ok_or_else(|| {
        RuntimeError::CxxException("two_segment_sdpa general grid overflow".to_string())
    })?;
    let mut outputs = general_kernel().call(
        &[
            q,
            &kp,
            &vp,
            &kt,
            &vt,
            &tail_len_arg,
            &query_off_arr,
            &iparams,
            &fparams,
        ],
        &[(&[b, hq, q_len, dv], out_dtype)],
        [grid_x, hq, b],
        [32, 1, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("D", TemplateArg::Int(d)),
            ("Dv", TemplateArg::Int(dv)),
        ],
    )?;
    outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("two_segment_sdpa general missing output".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::ops;

    fn max_abs_diff(a: &InlineArray, b: &InlineArray) -> f32 {
        let d = a
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&b.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max_axis(0, false)
            .max_axis(0, false)
            .max_axis(0, false)
            .max_axis(0, false);
        d.eval();
        d.item::<f32>()
    }

    fn synth(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.13 + seed).sin()) * 0.45)
            .collect()
    }

    #[test]
    fn gpu_tuning_recognizes_m1_through_m5() {
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("applegpu_g13s", "Apple M1 Max").generation,
            AppleGpuGen::M1
        );
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("applegpu_g14d", "Apple M2 Ultra").generation,
            AppleGpuGen::M2
        );
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("applegpu_g15s", "Apple M3 Max").generation,
            AppleGpuGen::M3
        );
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("applegpu_g16s", "Apple M4 Max").generation,
            AppleGpuGen::M4
        );
        let m5 = AppleGpuTuning::from_arch_and_name("applegpu_g17s", "Apple M5 Max");
        assert_eq!(m5.generation, AppleGpuGen::M5);
        assert_eq!(m5.max_batch_tile, 12);

        // Canonical applegpu_g<N> parsing matches pmetal_metal::chip::architecture_gen,
        // handles future generations (>= 18), and avoids substring false positives.
        assert_eq!(parse_architecture_gen("applegpu_g13g"), 13);
        assert_eq!(parse_architecture_gen("applegpu_g16s"), 16);
        assert_eq!(parse_architecture_gen("applegpu_g18s"), 18);
        assert_eq!(parse_architecture_gen("air64_v27"), 0);
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("applegpu_g18s", "Apple M6 Max").generation,
            AppleGpuGen::M5
        );
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("air64_v27", "Apple Paravirtual device").generation,
            AppleGpuGen::Unknown
        );
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("", "Apple M4 Pro").generation,
            AppleGpuGen::M4
        );
        assert_eq!(
            AppleGpuTuning::from_arch_and_name("", "Apple M10").generation,
            AppleGpuGen::Unknown
        );
    }

    fn dense_sdpa_ref(
        q: &InlineArray,
        k: &InlineArray,
        v: &InlineArray,
        scale: f32,
        is_causal: bool,
        q_offset: i32,
    ) -> InlineArray {
        let qf = q.as_dtype(Dtype::Float32.as_i32());
        let kf = k.as_dtype(Dtype::Float32.as_i32());
        let vf = v.as_dtype(Dtype::Float32.as_i32());
        let hq = qf.dim(1);
        let hkv = kf.dim(1);
        let rep = hq / hkv;
        let expand_gqa = |x: InlineArray| -> InlineArray {
            if rep <= 1 {
                return x;
            }
            let (xb, xh, xs, xd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
            x.reshape(&[xb, xh, 1, xs, xd])
                .broadcast_to(&[xb, xh, rep, xs, xd])
                .reshape(&[xb, xh * rep, xs, xd])
        };
        let kf = expand_gqa(kf);
        let vf = expand_gqa(vf);
        let kt = kf.transpose_axes(&[0, 1, 3, 2]);
        let mut scores = qf.matmul(&kt).multiply(&InlineArray::from_f32(scale));
        if is_causal {
            let ql = qf.dim(2);
            let sl = kf.dim(2);
            let mut m = vec![0.0f32; (ql * sl) as usize];
            for qi in 0..ql {
                let lim = q_offset + qi + 1;
                for si in 0..sl {
                    if si >= lim {
                        m[(qi * sl + si) as usize] = f32::NEG_INFINITY;
                    }
                }
            }
            let mask = InlineArray::from_slice(&m, &[1, 1, ql, sl]);
            scores = scores.add(&mask);
        }
        let weights = crate::compat::nn::softmax(&scores, -1);
        weights.matmul(&vf).as_dtype(q.dtype().as_i32())
    }

    #[test]
    fn two_segment_sdpa_single_decode_and_suffix_prefill_match_concat() {
        let (b, hq, hkv, s_prefix, s_tail, d, dv) = (1, 4, 2, 48, 17, 64, 48);
        let kp = InlineArray::from_slice(
            &synth((hkv * s_prefix * d) as usize, 0.1),
            &[1, hkv, s_prefix, d],
        )
        .as_dtype(Dtype::Bfloat16.as_i32());
        let vp = InlineArray::from_slice(
            &synth((hkv * s_prefix * dv) as usize, 0.2),
            &[1, hkv, s_prefix, dv],
        )
        .as_dtype(Dtype::Bfloat16.as_i32());
        let kt = InlineArray::from_slice(
            &synth((hkv * s_tail * d) as usize, 0.3),
            &[b, hkv, s_tail, d],
        )
        .as_dtype(Dtype::Bfloat16.as_i32());
        let vt = InlineArray::from_slice(
            &synth((hkv * s_tail * dv) as usize, 0.4),
            &[b, hkv, s_tail, dv],
        )
        .as_dtype(Dtype::Bfloat16.as_i32());

        let k_cat = ops::concatenate_axis(&[&kp, &kt], 2);
        let v_cat = ops::concatenate_axis(&[&vp, &vt], 2);
        let scale = (d as f32).powf(-0.5);

        // 1. Single-token decode
        let q_dec = InlineArray::from_slice(&synth((hq * d) as usize, 0.5), &[b, hq, 1, d])
            .as_dtype(Dtype::Bfloat16.as_i32());
        let got_dec = two_segment_sdpa(
            &q_dec, &kp, &vp, &kt, &vt, None, None, scale, true, None, None,
        )
        .unwrap();
        let ref_dec = dense_sdpa_ref(&q_dec, &k_cat, &v_cat, scale, true, s_prefix + s_tail - 1);
        assert!(max_abs_diff(&got_dec, &ref_dec) < 1e-2);

        // 2. Suffix prefill (Q = 17)
        let q_pre =
            InlineArray::from_slice(&synth((hq * s_tail * d) as usize, 0.6), &[b, hq, s_tail, d])
                .as_dtype(Dtype::Bfloat16.as_i32());
        let got_pre = two_segment_sdpa(
            &q_pre, &kp, &vp, &kt, &vt, None, None, scale, true, None, None,
        )
        .unwrap();
        let ref_pre = dense_sdpa_ref(&q_pre, &k_cat, &v_cat, scale, true, s_prefix);
        assert!(max_abs_diff(&got_pre, &ref_pre) < 1e-2);
    }

    #[test]
    fn two_segment_sdpa_batched_11_users_and_splitk_match_reference() {
        // 11 concurrent users sharing 1 read-only prefix, with ragged private tail lengths.
        let b = 11i32;
        let (hq, hkv, d, dv) = (4i32, 2i32, 64i32, 64i32);
        for s_prefix in [64i32, 1280i32] {
            let max_tail = 9i32;
            let tail_lens: Vec<i32> = (0..b).map(|i| (i % 7) + 1).collect();
            let kp = InlineArray::from_slice(
                &synth((hkv * s_prefix * d) as usize, 0.1),
                &[1, hkv, s_prefix, d],
            )
            .as_dtype(Dtype::Float16.as_i32());
            let vp = InlineArray::from_slice(
                &synth((hkv * s_prefix * dv) as usize, 0.2),
                &[1, hkv, s_prefix, dv],
            )
            .as_dtype(Dtype::Float16.as_i32());
            let kt = InlineArray::from_slice(
                &synth((b * hkv * max_tail * d) as usize, 0.3),
                &[b, hkv, max_tail, d],
            )
            .as_dtype(Dtype::Float16.as_i32());
            let vt = InlineArray::from_slice(
                &synth((b * hkv * max_tail * dv) as usize, 0.4),
                &[b, hkv, max_tail, dv],
            )
            .as_dtype(Dtype::Float16.as_i32());
            let q = InlineArray::from_slice(&synth((b * hq * d) as usize, 0.5), &[b, hq, 1, d])
                .as_dtype(Dtype::Float16.as_i32());

            let tl_arr = InlineArray::from_i32_slice(&tail_lens);
            let q_offs: Vec<i32> = tail_lens.iter().map(|&tl| s_prefix + tl - 1).collect();
            let qo_arr = InlineArray::from_i32_slice(&q_offs);
            let scale = (d as f32).powf(-0.5);

            // Check both standard causal and sliding window + softcap.
            for (window, softcap, tol) in [(None, None, 5e-3f32), (Some(512), Some(30.0), 5e-3f32)]
            {
                let got = two_segment_sdpa(
                    &q,
                    &kp,
                    &vp,
                    &kt,
                    &vt,
                    Some(&tl_arr),
                    Some(&qo_arr),
                    scale,
                    true,
                    window,
                    softcap,
                )
                .unwrap();

                // Verify each row individually against dense reference.
                for row in 0..b {
                    let tl = tail_lens[row as usize];
                    let q_row = q.slice(&[row, 0, 0, 0], &[row + 1, hq, 1, d]);
                    let kt_row = kt.slice(&[row, 0, 0, 0], &[row + 1, hkv, tl, d]);
                    let vt_row = vt.slice(&[row, 0, 0, 0], &[row + 1, hkv, tl, dv]);
                    let ref_row = two_segment_sdpa(
                        &q_row, &kp, &vp, &kt_row, &vt_row, None, None, scale, true, window,
                        softcap,
                    )
                    .unwrap();
                    let got_row = got.slice(&[row, 0, 0, 0], &[row + 1, hq, 1, dv]);
                    let err = max_abs_diff(&got_row, &ref_row);
                    assert!(
                        err < tol,
                        "s_prefix={s_prefix} row={row} window={window:?} softcap={softcap:?}: err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn two_segment_sdpa_sweeps_batch_2_to_12_and_long_prefixes() {
        let (hq, hkv, d, dv) = (4i32, 2i32, 64i32, 64i32);
        let scale = (d as f32).powf(-0.5);
        let max_tail = 7i32;

        for s_prefix in [1024i32, 1536, 2048, 4096] {
            let kp = InlineArray::from_slice(
                &synth((hkv * s_prefix * d) as usize, 0.17),
                &[1, hkv, s_prefix, d],
            )
            .as_dtype(Dtype::Float16.as_i32());
            let vp = InlineArray::from_slice(
                &synth((hkv * s_prefix * dv) as usize, 0.29),
                &[1, hkv, s_prefix, dv],
            )
            .as_dtype(Dtype::Float16.as_i32());

            for b in 2..=12i32 {
                let tail_lens: Vec<i32> = (0..b).map(|i| (i % 6) + 1).collect();
                let kt = InlineArray::from_slice(
                    &synth((b * hkv * max_tail * d) as usize, 0.37),
                    &[b, hkv, max_tail, d],
                )
                .as_dtype(Dtype::Float16.as_i32());
                let vt = InlineArray::from_slice(
                    &synth((b * hkv * max_tail * dv) as usize, 0.43),
                    &[b, hkv, max_tail, dv],
                )
                .as_dtype(Dtype::Float16.as_i32());
                let q =
                    InlineArray::from_slice(&synth((b * hq * d) as usize, 0.53), &[b, hq, 1, d])
                        .as_dtype(Dtype::Float16.as_i32());

                let tl_arr = InlineArray::from_i32_slice(&tail_lens);
                let q_offs: Vec<i32> = tail_lens.iter().map(|&tl| s_prefix + tl - 1).collect();
                let qo_arr = InlineArray::from_i32_slice(&q_offs);

                let got = two_segment_sdpa(
                    &q,
                    &kp,
                    &vp,
                    &kt,
                    &vt,
                    Some(&tl_arr),
                    Some(&qo_arr),
                    scale,
                    true,
                    None,
                    None,
                )
                .unwrap();

                // Verify first, middle, and last row against single-stream reference.
                for row in [0, b / 2, b - 1] {
                    let tl = tail_lens[row as usize];
                    let q_row = q.slice(&[row, 0, 0, 0], &[row + 1, hq, 1, d]);
                    let kt_row = kt.slice(&[row, 0, 0, 0], &[row + 1, hkv, tl, d]);
                    let vt_row = vt.slice(&[row, 0, 0, 0], &[row + 1, hkv, tl, dv]);
                    let ref_row = two_segment_sdpa(
                        &q_row, &kp, &vp, &kt_row, &vt_row, None, None, scale, true, None, None,
                    )
                    .unwrap();
                    let got_row = got.slice(&[row, 0, 0, 0], &[row + 1, hq, 1, dv]);
                    let err = max_abs_diff(&got_row, &ref_row);
                    assert!(
                        err < 5e-3,
                        "sweep s_prefix={s_prefix} b={b} row={row}: err={err}"
                    );
                }
            }
        }
    }
}
