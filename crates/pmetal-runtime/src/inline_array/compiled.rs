#![allow(unsafe_code)]

//! Compiled and fused op entry points on [`InlineArray`].
//!
//! `compiled_*` methods wrap whole transformer sub-layers into a single
//! `mlx::core::compile` graph (fixed shapes) — replacing tens of dispatches
//! with one. `fused_*` methods wrap a handful of elementwise ops that
//! correspond to Python's `@mx.compile`-decorated helpers.

use std::mem::MaybeUninit;

use super::InlineArray;
use super::RawBuf;
use super::ffi::*;
use crate::native_weight::LayerWeight;

/// An optional array as the nullable pointer the C ABI takes.
fn raw_or_null(a: Option<&InlineArray>) -> *const RawBuf {
    a.map_or(std::ptr::null(), |a| &a.raw)
}

impl InlineArray {
    // ── Compiled fixed-shape sub-layers ─────────────────────────────────────

    /// Fixed-shape compiled GDN layer (shapeless=false).
    /// Works with ALL primitives. Traces on first T=1 call, replays tape on subsequent.
    /// Eliminates graph traversal overhead for ~10ms savings per step.
    ///
    /// `norm_eps` is the output norm's epsilon, `qk_eps` the query/key
    /// `rms_norm` one (see `qwen3_native::family::gdn_qk_rms_norm_eps`), and
    /// `sigmoid_gate` picks `sigmoid(z)` over `silu(z)` for the output gate.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_gdn_layer_fixed(
        normed: &Self,
        qkv_w: &Self,
        z_w: &Self,
        b_w: &Self,
        a_w: &Self,
        conv_w: &Self,
        q_nw: &Self,
        k_nw: &Self,
        a_log: &Self,
        dt_bias: &Self,
        norm_w: &Self,
        out_w: &Self,
        conv_state: &Self,
        ssm_state: &Self,
        nv: i32,
        nk: i32,
        dk: i32,
        dv: i32,
        cd: i32,
        ck: i32,
        kd: i32,
        norm_eps: f32,
        qk_eps: f32,
        sigmoid_gate: bool,
    ) -> (Self, Self, Self) {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let mut conv = std::mem::MaybeUninit::<RawBuf>::uninit();
        let mut ssm = std::mem::MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_compiled_gdn_layer_fixed(
                out.as_mut_ptr(),
                conv.as_mut_ptr(),
                ssm.as_mut_ptr(),
                &normed.raw,
                &qkv_w.raw,
                &z_w.raw,
                &b_w.raw,
                &a_w.raw,
                &conv_w.raw,
                &q_nw.raw,
                &k_nw.raw,
                &a_log.raw,
                &dt_bias.raw,
                &norm_w.raw,
                &out_w.raw,
                &conv_state.raw,
                &ssm_state.raw,
                nv,
                nk,
                dk,
                dv,
                cd,
                ck,
                kd,
                norm_eps,
                qk_eps,
                sigmoid_gate,
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: conv.assume_init(),
                },
                Self {
                    raw: ssm.assume_init(),
                },
            )
        }
    }

    /// Fixed-shape compiled attention decode layer (shapeless=false).
    /// Traces per cache-capacity bucket on first T=1 call, then replays.
    ///
    /// `rope` rotates exactly as [`crate::rope::RotaryEmbedding::apply`]
    /// does, scaled frequencies and attention factor included.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_attn_layer_fixed(
        normed: &Self,
        q_w: &Self,
        k_w: &Self,
        v_w: &Self,
        o_w: &Self,
        q_nw: &Self,
        k_nw: &Self,
        cache_keys_in: &Self,
        cache_vals_in: &Self,
        kv_offset: i32,
        rope_offset: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        scale: f32,
        rope_dims: i32,
        rope: crate::rope::RopeKernel<'_>,
        q_norm_eps: f32,
        k_norm_eps: f32,
        gated: bool,
    ) -> (Self, Self, Self) {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let mut cache_keys = std::mem::MaybeUninit::<RawBuf>::uninit();
        let mut cache_vals = std::mem::MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_compiled_attn_layer_fixed(
                out.as_mut_ptr(),
                cache_keys.as_mut_ptr(),
                cache_vals.as_mut_ptr(),
                &normed.raw,
                &q_w.raw,
                &k_w.raw,
                &v_w.raw,
                &o_w.raw,
                &q_nw.raw,
                &k_nw.raw,
                &cache_keys_in.raw,
                &cache_vals_in.raw,
                kv_offset,
                rope_offset,
                n_heads,
                n_kv,
                head_dim,
                scale,
                rope_dims,
                rope.base,
                rope.scale,
                raw_or_null(rope.periods),
                raw_or_null(rope.gain),
                q_norm_eps,
                k_norm_eps,
                gated,
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: cache_keys.assume_init(),
                },
                Self {
                    raw: cache_vals.assume_init(),
                },
            )
        }
    }

    /// Compiled fixed-shape GDN decode layer accepting either dense or packed
    /// [`LayerWeight`] projections (fast direct pointer path when all dense,
    /// quantized qweight path otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_gdn_layer_weight_fixed(
        normed: &Self,
        qkv_w: &LayerWeight,
        z_w: &LayerWeight,
        b_w: &LayerWeight,
        a_w: &LayerWeight,
        conv_w: &Self,
        q_nw: &Self,
        k_nw: &Self,
        a_log: &Self,
        dt_bias: &Self,
        norm_w: &Self,
        out_w: &LayerWeight,
        conv_state: &Self,
        ssm_state: &Self,
        nv: i32,
        nk: i32,
        dk: i32,
        dv: i32,
        cd: i32,
        ck: i32,
        kd: i32,
        norm_eps: f32,
        qk_eps: f32,
        sigmoid_gate: bool,
    ) -> (Self, Self, Self) {
        if let (
            LayerWeight::Dense(qkv_d),
            LayerWeight::Dense(z_d),
            LayerWeight::Dense(b_d),
            LayerWeight::Dense(a_d),
            LayerWeight::Dense(out_d),
        ) = (qkv_w, z_w, b_w, a_w, out_w)
        {
            return Self::compiled_gdn_layer_fixed(
                normed,
                qkv_d,
                z_d,
                b_d,
                a_d,
                conv_w,
                q_nw,
                k_nw,
                a_log,
                dt_bias,
                norm_w,
                out_d,
                conv_state,
                ssm_state,
                nv,
                nk,
                dk,
                dv,
                cd,
                ck,
                kd,
                norm_eps,
                qk_eps,
                sigmoid_gate,
            );
        }
        let mut out = MaybeUninit::<RawBuf>::uninit();
        let mut conv = MaybeUninit::<RawBuf>::uninit();
        let mut ssm = MaybeUninit::<RawBuf>::uninit();
        let qkv_raw = qkv_w.as_raw();
        let z_raw = z_w.as_raw();
        let b_raw = b_w.as_raw();
        let a_raw = a_w.as_raw();
        let out_raw = out_w.as_raw();
        unsafe {
            mlx_inline_compiled_gdn_layer_qweight_fixed(
                out.as_mut_ptr(),
                conv.as_mut_ptr(),
                ssm.as_mut_ptr(),
                &normed.raw,
                &qkv_raw,
                &z_raw,
                &b_raw,
                &a_raw,
                &conv_w.raw,
                &q_nw.raw,
                &k_nw.raw,
                &a_log.raw,
                &dt_bias.raw,
                &norm_w.raw,
                &out_raw,
                &conv_state.raw,
                &ssm_state.raw,
                nv,
                nk,
                dk,
                dv,
                cd,
                ck,
                kd,
                norm_eps,
                qk_eps,
                sigmoid_gate,
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: conv.assume_init(),
                },
                Self {
                    raw: ssm.assume_init(),
                },
            )
        }
    }

    /// Compiled fixed-shape attention decode layer accepting either dense or
    /// packed [`LayerWeight`] projections.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_attn_layer_weight_fixed(
        normed: &Self,
        q_w: &LayerWeight,
        k_w: &LayerWeight,
        v_w: &LayerWeight,
        o_w: &LayerWeight,
        q_nw: &Self,
        k_nw: &Self,
        cache_keys_in: &Self,
        cache_vals_in: &Self,
        kv_offset: i32,
        rope_offset: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        scale: f32,
        rope_dims: i32,
        rope: crate::rope::RopeKernel<'_>,
        q_norm_eps: f32,
        k_norm_eps: f32,
        gated: bool,
    ) -> (Self, Self, Self) {
        if let (
            LayerWeight::Dense(q_d),
            LayerWeight::Dense(k_d),
            LayerWeight::Dense(v_d),
            LayerWeight::Dense(o_d),
        ) = (q_w, k_w, v_w, o_w)
        {
            return Self::compiled_attn_layer_fixed(
                normed,
                q_d,
                k_d,
                v_d,
                o_d,
                q_nw,
                k_nw,
                cache_keys_in,
                cache_vals_in,
                kv_offset,
                rope_offset,
                n_heads,
                n_kv,
                head_dim,
                scale,
                rope_dims,
                rope,
                q_norm_eps,
                k_norm_eps,
                gated,
            );
        }
        let mut out = MaybeUninit::<RawBuf>::uninit();
        let mut cache_keys = MaybeUninit::<RawBuf>::uninit();
        let mut cache_vals = MaybeUninit::<RawBuf>::uninit();
        let q_raw = q_w.as_raw();
        let k_raw = k_w.as_raw();
        let v_raw = v_w.as_raw();
        let o_raw = o_w.as_raw();
        unsafe {
            mlx_inline_compiled_attn_layer_qweight_fixed(
                out.as_mut_ptr(),
                cache_keys.as_mut_ptr(),
                cache_vals.as_mut_ptr(),
                &normed.raw,
                &q_raw,
                &k_raw,
                &v_raw,
                &o_raw,
                &q_nw.raw,
                &k_nw.raw,
                &cache_keys_in.raw,
                &cache_vals_in.raw,
                kv_offset,
                rope_offset,
                n_heads,
                n_kv,
                head_dim,
                scale,
                rope_dims,
                rope.base,
                rope.scale,
                raw_or_null(rope.periods),
                raw_or_null(rope.gain),
                q_norm_eps,
                k_norm_eps,
                gated,
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: cache_keys.assume_init(),
                },
                Self {
                    raw: cache_vals.assume_init(),
                },
            )
        }
    }

    /// Fixed-shape compiled GPT-OSS attention decode layer.
    ///
    /// Mirrors [`Self::compiled_attn_layer_fixed`] but tuned for GPT-OSS:
    /// q/k/v/o biases, no q/k norm, per-head attention `sinks`, YaRN through
    /// `rope`. The new key and value go to cache slot `kv_write` and
    /// attention reads the first `kv_valid` slots, which serves a
    /// full-attention cache (`offset`, `offset + 1`) and a sliding ring
    /// (`offset % window`, `min(offset + 1, window)`) alike.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_gptoss_attn_layer_fixed(
        normed: &Self,
        q_w: &Self,
        k_w: &Self,
        v_w: &Self,
        o_w: &Self,
        q_b: &Self,
        k_b: &Self,
        v_b: &Self,
        o_b: &Self,
        sinks: &Self,
        cache_keys_in: &Self,
        cache_vals_in: &Self,
        kv_write: i32,
        kv_valid: i32,
        rope_offset: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        scale: f32,
        rope: crate::rope::RopeKernel<'_>,
    ) -> (Self, Self, Self) {
        let mut out = MaybeUninit::<RawBuf>::uninit();
        let mut cache_keys = MaybeUninit::<RawBuf>::uninit();
        let mut cache_vals = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_compiled_gptoss_attn_layer_fixed(
                out.as_mut_ptr(),
                cache_keys.as_mut_ptr(),
                cache_vals.as_mut_ptr(),
                &normed.raw,
                &q_w.raw,
                &k_w.raw,
                &v_w.raw,
                &o_w.raw,
                &q_b.raw,
                &k_b.raw,
                &v_b.raw,
                &o_b.raw,
                &sinks.raw,
                &cache_keys_in.raw,
                &cache_vals_in.raw,
                kv_write,
                kv_valid,
                rope_offset,
                n_heads,
                n_kv,
                head_dim,
                scale,
                rope.base,
                rope.scale,
                raw_or_null(rope.periods),
                raw_or_null(rope.gain),
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: cache_keys.assume_init(),
                },
                Self {
                    raw: cache_vals.assume_init(),
                },
            )
        }
    }

    /// Fixed-shape compiled Llama 4 iRoPE attention decode layer.
    ///
    /// One kernel covers both layer flavours via static flags captured into
    /// the compiled closure (each combo gets its own trace):
    ///   * `use_rope`    — traditional=true RoPE on Q/K (vs NoPE), rotated by
    ///     `rope` (Llama 3 bands included).
    ///   * `use_qk_norm` — weight-less RMS norm (eps `qk_norm_eps`, the
    ///     model's `rms_norm_eps`) on Q and K.
    ///   * `has_biases`  — gate q/k/v/o bias adds. When false, the four
    ///     `*_b` slots may be any same-dtype dummy array.
    ///   * `temp_tuning` — NoPE temperature scaling on Q derived from
    ///     `rope_offset`, `floor_scale`, and `temp_attn_scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_llama4_attn_layer_fixed(
        normed: &Self,
        q_w: &Self,
        k_w: &Self,
        v_w: &Self,
        o_w: &Self,
        q_b: &Self,
        k_b: &Self,
        v_b: &Self,
        o_b: &Self,
        cache_keys_in: &Self,
        cache_vals_in: &Self,
        kv_offset: i32,
        rope_offset: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        scale: f32,
        rope: crate::rope::RopeKernel<'_>,
        use_rope: bool,
        use_qk_norm: bool,
        has_biases: bool,
        temp_tuning: bool,
        floor_scale: i32,
        temp_attn_scale: f32,
        qk_norm_eps: f32,
        kv_start: i32,
    ) -> (Self, Self, Self) {
        let mut out = MaybeUninit::<RawBuf>::uninit();
        let mut cache_keys = MaybeUninit::<RawBuf>::uninit();
        let mut cache_vals = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_compiled_llama4_attn_layer_fixed(
                out.as_mut_ptr(),
                cache_keys.as_mut_ptr(),
                cache_vals.as_mut_ptr(),
                &normed.raw,
                &q_w.raw,
                &k_w.raw,
                &v_w.raw,
                &o_w.raw,
                &q_b.raw,
                &k_b.raw,
                &v_b.raw,
                &o_b.raw,
                &cache_keys_in.raw,
                &cache_vals_in.raw,
                kv_offset,
                rope_offset,
                n_heads,
                n_kv,
                head_dim,
                scale,
                rope.base,
                rope.scale,
                raw_or_null(rope.periods),
                raw_or_null(rope.gain),
                use_rope,
                use_qk_norm,
                has_biases,
                temp_tuning,
                floor_scale,
                temp_attn_scale,
                qk_norm_eps,
                kv_start,
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: cache_keys.assume_init(),
                },
                Self {
                    raw: cache_vals.assume_init(),
                },
            )
        }
    }

    /// Fixed-shape compiled dense MoE decode block (shapeless=false).
    /// Replays the routed-expert + shared-expert graph for T=1 decode.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_moe_layer_fixed(
        x: &Self,
        router_w: &Self,
        moe_gate_w: &Self,
        moe_up_w: &Self,
        moe_down_w: &Self,
        shared_gate_w: &Self,
        shared_up_w: &Self,
        shared_down_w: &Self,
        shared_expert_gate_w: &Self,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Self {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_compiled_moe_layer_fixed(
                out.as_mut_ptr(),
                &x.raw,
                &router_w.raw,
                &moe_gate_w.raw,
                &moe_up_w.raw,
                &moe_down_w.raw,
                &shared_gate_w.raw,
                &shared_up_w.raw,
                &shared_down_w.raw,
                &shared_expert_gate_w.raw,
                top_k,
                norm_topk_prob,
            );
            Self {
                raw: out.assume_init(),
            }
        }
    }

    /// Fixed-shape compiled quantized/mixed MoE decode block (shapeless=false).
    ///
    /// Supports Affine, MXFP4, NVFP4, MXFP8, and Dense weights, with or
    /// without a shared expert (`shared_weights: Option<(&LayerWeight, ...)>`).
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_moe_layer_weight_fixed(
        x: &Self,
        router_w: &LayerWeight,
        moe_gate_w: &LayerWeight,
        moe_up_w: &LayerWeight,
        moe_down_w: &LayerWeight,
        shared: Option<(&LayerWeight, &LayerWeight, &LayerWeight, &LayerWeight)>,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Self {
        if let (
            LayerWeight::Dense(router_d),
            LayerWeight::Dense(mg_d),
            LayerWeight::Dense(mu_d),
            LayerWeight::Dense(md_d),
            Some((
                LayerWeight::Dense(sg_d),
                LayerWeight::Dense(su_d),
                LayerWeight::Dense(sd_d),
                LayerWeight::Dense(seg_d),
            )),
        ) = (router_w, moe_gate_w, moe_up_w, moe_down_w, shared)
        {
            return Self::compiled_moe_layer_fixed(
                x,
                router_d,
                mg_d,
                mu_d,
                md_d,
                sg_d,
                su_d,
                sd_d,
                seg_d,
                top_k,
                norm_topk_prob,
            );
        }

        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let r_raw = router_w.as_raw();
        let mg_raw = moe_gate_w.as_raw();
        let mu_raw = moe_up_w.as_raw();
        let md_raw = moe_down_w.as_raw();
        let sh_raw = shared.map(|(g, u, d, s)| (g.as_raw(), u.as_raw(), d.as_raw(), s.as_raw()));
        let (sg_ptr, su_ptr, sd_ptr, sexp_ptr) = match &sh_raw {
            Some((g, u, d, s)) => (g as *const _, u as *const _, d as *const _, s as *const _),
            None => (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ),
        };
        unsafe {
            mlx_inline_compiled_moe_layer_qweight_fixed(
                out.as_mut_ptr(),
                &x.raw,
                &r_raw,
                &mg_raw,
                &mu_raw,
                &md_raw,
                sg_ptr,
                su_ptr,
                sd_ptr,
                sexp_ptr,
                top_k,
                norm_topk_prob,
            );
            Self {
                raw: out.assume_init(),
            }
        }
    }

    /// Fixed-shape compiled dense SwiGLU MLP block (`s=1`) supporting dense
    /// and quantized projections.
    pub fn compiled_dense_mlp_weight_fixed(
        mlp_in: &Self,
        gate_w: &LayerWeight,
        up_w: &LayerWeight,
        down_w: &LayerWeight,
    ) -> Self {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let g_raw = gate_w.as_raw();
        let u_raw = up_w.as_raw();
        let d_raw = down_w.as_raw();
        unsafe {
            mlx_inline_compiled_dense_mlp_qweight_fixed(
                out.as_mut_ptr(),
                &mlp_in.raw,
                &g_raw,
                &u_raw,
                &d_raw,
            );
            Self {
                raw: out.assume_init(),
            }
        }
    }

    /// Fixed-shape compiled Gemma 4 attention block. Fuses
    /// input_layernorm → q/k/v projections (with optional
    /// `attention_k_eq_v` collapse) → q_norm / k_norm / v_norm-no-scale
    /// → transpose → RoPE (custom freqs OR full base) → KV cache write
    /// → SDPA → o_proj → post_attention_layernorm into a single
    /// mlx::compile graph.
    ///
    /// Projections may be dense or packed. A dense one is expected in
    /// `[in, out]` form (pre-transposed by the caller at load time); a packed
    /// one keeps the checkpoint's `[out, in]` and transposes in-kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_gemma4_attn_block(
        x: &Self,
        in_norm_w: &Self,
        q_w: &LayerWeight,
        k_w: &LayerWeight,
        v_w: Option<&LayerWeight>,
        o_w: &LayerWeight,
        q_norm_w: &Self,
        k_norm_w: &Self,
        post_norm_w: &Self,
        rope_freqs: Option<&Self>,
        cache_keys_in: &Self,
        cache_vals_in: &Self,
        kv_offset: i32,
        cache_base: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        in_norm_eps: f32,
        qk_norm_eps: f32,
        post_norm_eps: f32,
        sliding_window: i32,
        rope_base: f32,
        rope_dims: i32,
    ) -> (Self, Self, Self) {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let mut ck_out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let mut cv_out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let use_k_eq_v = v_w.is_none();
        // Under k_eq_v there is no v_proj, so q_w stands in its slot and the
        // compiled block ignores it.
        let q_raw = q_w.as_raw();
        let k_raw = k_w.as_raw();
        let v_raw = v_w.unwrap_or(q_w).as_raw();
        let o_raw = o_w.as_raw();
        let freqs_ptr: *const RawBuf = match rope_freqs {
            Some(f) => &f.raw,
            None => std::ptr::null(),
        };
        unsafe {
            mlx_inline_compiled_gemma4_attn_block(
                out.as_mut_ptr(),
                ck_out.as_mut_ptr(),
                cv_out.as_mut_ptr(),
                &x.raw,
                &in_norm_w.raw,
                &q_raw,
                &k_raw,
                &v_raw,
                &o_raw,
                &q_norm_w.raw,
                &k_norm_w.raw,
                &post_norm_w.raw,
                freqs_ptr,
                &cache_keys_in.raw,
                &cache_vals_in.raw,
                kv_offset,
                cache_base,
                n_heads,
                n_kv,
                head_dim,
                in_norm_eps,
                qk_norm_eps,
                post_norm_eps,
                sliding_window,
                use_k_eq_v,
                rope_base,
                rope_dims,
            );
            (
                Self {
                    raw: out.assume_init(),
                },
                Self {
                    raw: ck_out.assume_init(),
                },
                Self {
                    raw: cv_out.assume_init(),
                },
            )
        }
    }

    /// Decode-only q-only attention path for Gemma 4 KV-shared layers.
    ///
    /// Reuses an already-populated source cache and applies the same
    /// input-layernorm → q_proj → q_norm → RoPE → SDPA → o_proj →
    /// post_attention_layernorm sequence as the full Gemma 4 block, but
    /// without projecting / appending fresh K/V.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_gemma4_shared_attn_decode(
        x: &Self,
        in_norm_w: &Self,
        q_w: &LayerWeight,
        o_w: &LayerWeight,
        q_norm_w: &Self,
        post_norm_w: &Self,
        rope_freqs: Option<&Self>,
        cache_keys_in: &Self,
        cache_vals_in: &Self,
        valid_kv_len: i32,
        rope_offset: i32,
        cache_base: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        in_norm_eps: f32,
        q_norm_eps: f32,
        post_norm_eps: f32,
        sliding_window: i32,
        rope_base: f32,
        rope_dims: i32,
    ) -> Self {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let q_raw = q_w.as_raw();
        let o_raw = o_w.as_raw();
        let freqs_ptr: *const RawBuf = match rope_freqs {
            Some(f) => &f.raw,
            None => std::ptr::null(),
        };
        unsafe {
            mlx_inline_compiled_gemma4_shared_attn_decode(
                out.as_mut_ptr(),
                &x.raw,
                &in_norm_w.raw,
                &q_raw,
                &o_raw,
                &q_norm_w.raw,
                &post_norm_w.raw,
                freqs_ptr,
                &cache_keys_in.raw,
                &cache_vals_in.raw,
                valid_kv_len,
                rope_offset,
                cache_base,
                n_heads,
                n_kv,
                head_dim,
                in_norm_eps,
                q_norm_eps,
                post_norm_eps,
                sliding_window,
                rope_base,
                rope_dims,
            );
            Self {
                raw: out.assume_init(),
            }
        }
    }

    /// Fixed-shape compiled Gemma 4 MLP block.
    ///
    /// Fuses `pre_feedforward_layernorm` + gate/up projections + tanh-approx
    /// GELU + element-wise multiply + down_proj + `post_feedforward_layernorm`
    /// into a single mlx::compile graph.
    #[allow(clippy::too_many_arguments)]
    pub fn compiled_gemma4_mlp_block(
        x: &Self,
        pre_norm_w: &Self,
        gate_w: &LayerWeight,
        up_w: &LayerWeight,
        down_w: &LayerWeight,
        post_norm_w: &Self,
        pre_norm_eps: f32,
        post_norm_eps: f32,
    ) -> Self {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let gate_raw = gate_w.as_raw();
        let up_raw = up_w.as_raw();
        let down_raw = down_w.as_raw();
        unsafe {
            mlx_inline_compiled_gemma4_mlp_block(
                out.as_mut_ptr(),
                &x.raw,
                &pre_norm_w.raw,
                &gate_raw,
                &up_raw,
                &down_raw,
                &post_norm_w.raw,
                pre_norm_eps,
                post_norm_eps,
            );
            Self {
                raw: out.assume_init(),
            }
        }
    }

    /// Decode-time compiled per-layer-input gating / projection block used by
    /// Gemma 4 E2B/E4B.
    pub fn compiled_gemma4_per_layer_input_block(
        x: &Self,
        layer_input: &Self,
        gate_w: &LayerWeight,
        projection_w: &LayerWeight,
        post_norm_w: &Self,
        post_norm_eps: f32,
    ) -> Self {
        let mut out = std::mem::MaybeUninit::<RawBuf>::uninit();
        let gate_raw = gate_w.as_raw();
        let projection_raw = projection_w.as_raw();
        unsafe {
            mlx_inline_compiled_gemma4_per_layer_input_block(
                out.as_mut_ptr(),
                &x.raw,
                &layer_input.raw,
                &gate_raw,
                &projection_raw,
                &post_norm_w.raw,
                post_norm_eps,
            );
            Self {
                raw: out.assume_init(),
            }
        }
    }

    // ── Fused compiled ops (match Python's @mx.compile) ─────────────────

    pub fn fused_swiglu(gate: &Self, up: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_swiglu(dst.as_mut_ptr(), &gate.raw, &up.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused tanh-approx GEGLU matching MLX's `nn.gelu_approx(gate) * up`.
    /// All scalar constants are cast to `gate.dtype()` inside the compiled
    /// lambda, so bf16 inputs stay bf16 — avoiding the silent f32 promotion
    /// that otherwise doubled MLP bandwidth on the Gemma 4 hot path.
    #[inline]
    pub fn fused_geglu_tanh(gate: &Self, up: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_geglu_tanh(dst.as_mut_ptr(), &gate.raw, &up.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused SiLU: `x * sigmoid(x)` → 1 compiled dispatch instead of 2.
    #[inline]
    pub fn fused_silu(&self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_silu(dst.as_mut_ptr(), &self.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused compute_g: `exp(-exp(A_log.f32()) * softplus(a + dt_bias))` → 1 compiled dispatch instead of 6.
    #[inline]
    pub fn fused_compute_g(a_log: &Self, a: &Self, dt_bias: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_compute_g(dst.as_mut_ptr(), &a_log.raw, &a.raw, &dt_bias.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused precise SwiGLU: `(silu(gate.f32()) * x.f32()).as(x.dtype)` → 1 compiled dispatch instead of 5.
    #[inline]
    pub fn fused_precise_swiglu(x: &Self, gate: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_precise_swiglu(dst.as_mut_ptr(), &x.raw, &gate.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused precise sigmoid gate: `(sigmoid(gate.f32()) * x.f32()).as(x.dtype)`,
    /// the `output_gate_type: "sigmoid"` counterpart of
    /// [`fused_precise_swiglu`](Self::fused_precise_swiglu).
    #[inline]
    pub fn precise_sigmoid_gate(x: &Self, gate: &Self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_precise_sigmoid_gate(dst.as_mut_ptr(), &x.raw, &gate.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) computed in f32
    /// and cast back to `self.dtype()` inside one compiled kernel.
    #[inline]
    pub fn fused_gelu_erf(&self) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_gelu_erf(dst.as_mut_ptr(), &self.raw);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused AdaLN modulation: `cast(layer_norm(x, eps) * (1 + scale) + shift, out_dtype)`
    /// in f32, then cast once to `out_dtype`.
    #[inline]
    pub fn fused_adaln_modulate(
        &self,
        shift: &Self,
        scale: &Self,
        eps: f32,
        out_dtype: crate::compat::Dtype,
    ) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_adaln_modulate(
                dst.as_mut_ptr(),
                &self.raw,
                &shift.raw,
                &scale.raw,
                eps,
                out_dtype.as_i32(),
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused gated residual in f32: `residual + gate * branch.f32() [+ bias]`.
    #[inline]
    pub fn fused_gated_residual(&self, gate: &Self, branch: &Self, bias: Option<&Self>) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_gated_residual(
                dst.as_mut_ptr(),
                &self.raw,
                &gate.raw,
                &branch.raw,
                raw_or_null(bias),
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Fused analytical LoRA delta: `scale * ((x @ A^T) @ B^T)` with custom VJP.
    #[inline]
    pub fn lora_delta_fused(&self, a: &Self, b: &Self, scale: f32) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_lora_delta_fused(dst.as_mut_ptr(), &self.raw, &a.raw, &b.raw, scale);
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Compiled MoE `ExpertLora` contribution (`scale * gather_mm(gather_mm(x, A^T), B^T)`).
    #[inline]
    pub fn fused_expert_lora(
        x: &Self,
        a: &Self,
        b: &Self,
        ids: &Self,
        scale: f32,
        sorted: bool,
    ) -> Self {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        unsafe {
            mlx_inline_fused_expert_lora(
                dst.as_mut_ptr(),
                &x.raw,
                &a.raw,
                &b.raw,
                &ids.raw,
                scale,
                sorted,
            );
            Self {
                raw: dst.assume_init(),
            }
        }
    }

    /// Custom-VJP fused 4-bit codebook linear projection (`x @ W^T`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn codebook_linear_fused(
        x: &Self,
        packed: &Self,
        absmax: &Self,
        table: &Self,
        group_size: i32,
        dtype: crate::compat::Dtype,
        header: &std::ffi::CStr,
        gemv_source: &std::ffi::CStr,
        gemm_source: &std::ffi::CStr,
        gemm_nt_source: &std::ffi::CStr,
    ) -> crate::error::RuntimeResult<Self> {
        let mut dst = MaybeUninit::<RawBuf>::uninit();
        let status = crate::expect_runtime_errors(|| unsafe {
            mlx_inline_codebook_linear_fused(
                dst.as_mut_ptr(),
                &x.raw,
                &packed.raw,
                &absmax.raw,
                &table.raw,
                group_size,
                dtype.as_i32(),
                header.as_ptr(),
                gemv_source.as_ptr(),
                gemm_source.as_ptr(),
                gemm_nt_source.as_ptr(),
            )
        });
        let out = Self {
            raw: unsafe { dst.assume_init() },
        };
        if status != 0 {
            drop(out);
            return Err(crate::error::RuntimeError::CxxException(
                "codebook_linear_fused returned non-zero status".to_string(),
            ));
        }
        Ok(out)
    }
}
