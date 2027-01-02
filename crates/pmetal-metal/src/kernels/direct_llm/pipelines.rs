use super::*;

/// MSL-matched parameter struct for `embed_lookup_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct EmbedLookupParams {
    /// Incoming sequence length.
    pub seq_len: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// Vocabulary row count.
    pub vocab_size: u32,
    /// Padding.
    pub reserved: u32,
}

/// MSL-matched parameter struct for `vec_add_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct VecAddParams {
    /// Element count.
    pub count: u32,
}

/// MSL-matched parameter struct for `linear_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct LinearF32Params {
    /// Rows of `X` / `Y`.
    pub m: u32,
    /// Output rows `N`.
    pub n: u32,
    /// Input width `K`.
    pub k: u32,
    /// Non-zero when bias buffer holds `N` elements.
    pub has_bias: u32,
}

/// Pre-compiled pipeline bundle for single-command-buffer direct-Metal dense
/// transformer execution (keeping all `objc2` / `MTLComputePipelineState` types
/// encapsulated inside `pmetal-metal`).
pub struct DirectTransformerPipelines {
    embed: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    norm: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    linear_f32: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    linear_f16_mv: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    linear_f16_mm: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    linear_bf16_mv: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    linear_bf16_mm: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    gguf_mv: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    gguf_mm: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    rope_kv: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    flash_split: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    flash_reduce: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    flash_prefill: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    swiglu: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    vec_add: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
    argmax: objc2::rc::Retained<ProtocolObject<dyn objc2_metal::MTLComputePipelineState>>,
}

impl DirectTransformerPipelines {
    /// Compile or fetch cached pipelines for a direct dense transformer using
    /// the given [`KvCacheDtype`].
    pub fn compile(ctx: &MetalContext, kv_dtype: KvCacheDtype) -> Result<Self> {
        let mut cache = ctx.pipeline_cache_mut();
        let get = |cache: &mut crate::pipeline::PipelineCache, name: &str, mode: MathMode| {
            cache.get_or_create_pipeline_with_mode(ctx.device(), name, None, mode)
        };
        let rope_name = match kv_dtype {
            KvCacheDtype::F32
            | KvCacheDtype::TurboQuant2
            | KvCacheDtype::TurboQuant3
            | KvCacheDtype::TurboQuant4 => "rope_kv_f32",
            KvCacheDtype::F16 => "rope_kv_f16",
            KvCacheDtype::Q8_0 => "rope_kv_q8_0",
            KvCacheDtype::Q4_0 => "rope_kv_q4_0",
        };
        Ok(Self {
            embed: get(&mut cache, "embed_lookup_f32", MathMode::Safe)?,
            norm: get(&mut cache, "norm_fused_f32", MathMode::Safe)?,
            linear_f32: get(&mut cache, "linear_f32", MathMode::Safe)?,
            linear_f16_mv: get(&mut cache, "linear_f16w_gemv", MathMode::Safe)?,
            linear_f16_mm: get(&mut cache, "linear_f16w_gemm", MathMode::Fast)?,
            linear_bf16_mv: get(&mut cache, "linear_bf16w_gemv", MathMode::Safe)?,
            linear_bf16_mm: get(&mut cache, "linear_bf16w_gemm", MathMode::Fast)?,
            gguf_mv: get(&mut cache, "gguf_mul_mv_f32", MathMode::Safe)?,
            gguf_mm: get(&mut cache, "gguf_mul_mm_f32", MathMode::Fast)?,
            rope_kv: get(&mut cache, rope_name, MathMode::Safe)?,
            flash_split: get(&mut cache, "flash_decode_splitk", MathMode::Safe)?,
            flash_reduce: get(&mut cache, "flash_decode_reduce_f32", MathMode::Safe)?,
            flash_prefill: get(&mut cache, "flash_prefill_f32", MathMode::Safe)?,
            swiglu: get(&mut cache, "swiglu_fused_f32", MathMode::Safe)?,
            vec_add: get(&mut cache, "vec_add_f32", MathMode::Safe)?,
            argmax: get(&mut cache, "gpu_argmax_f32", MathMode::Safe)?,
        })
    }

    /// Encode GPU token embedding lookup into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_embed_lookup(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        token_in_off: usize,
        embed_table: &MetalBuffer<f32>,
        out_off: usize,
        out_bytes: usize,
        seq_len: usize,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = EmbedLookupParams {
            seq_len: seq_len as u32,
            hidden_dim: hidden_size as u32,
            vocab_size: vocab_size as u32,
            reserved: 0,
        };
        cmd.encode_dispatch(
            &self.embed,
            &[
                (0, ab, token_in_off, seq_len * 4, false),
                (
                    1,
                    embed_table.as_metal_buffer(),
                    0,
                    vocab_size * hidden_size * 4,
                    false,
                ),
                (2, ab, out_off, out_bytes, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: hidden_size.div_ceil(16),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode RMSNorm into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rmsnorm_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        x_off: usize,
        x_bytes: usize,
        weight: &MetalBuffer<f32>,
        out_off: usize,
        out_bytes: usize,
        dummy_off: usize,
        dummy_bytes: usize,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        self.encode_norm_fused_f32(
            cmd,
            arena,
            x_off,
            x_bytes,
            None,
            weight,
            out_off,
            out_bytes,
            None,
            dummy_off,
            dummy_bytes,
            rows,
            cols,
            eps,
        )
    }

    /// Encode fused Residual Add + RMSNorm (`res_out = x + residual`, `out = rmsnorm(res_out)`)
    /// in a single compute dispatch via `norm_fused_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_norm_fused_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        x_off: usize,
        x_bytes: usize,
        residual: Option<(usize, usize)>,
        weight: &MetalBuffer<f32>,
        out_off: usize,
        out_bytes: usize,
        res_out: Option<(usize, usize)>,
        dummy_off: usize,
        dummy_bytes: usize,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let has_res = residual.is_some();
        let write_res = has_res && res_out.is_some();
        let (res_off, res_bytes) = residual.unwrap_or((dummy_off, dummy_bytes));
        let (res_out_off, res_out_bytes) = res_out.unwrap_or((dummy_off, dummy_bytes));
        let p = NormFusedParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_residual: u32::from(has_res),
            has_hadamard: 0,
            write_residual: u32::from(write_res),
        };
        let tg = cols.clamp(32, 256).div_ceil(32) * 32;
        cmd.encode_dispatch(
            &self.norm,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, ab, res_off, res_bytes, false),
                (2, weight.as_metal_buffer(), 0, cols * 4, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, out_off, out_bytes, true),
                (5, ab, res_out_off, res_out_bytes, write_res),
            ],
            &[(6, p.as_bytes())],
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode dense `F32` linear projection `Y[m, n] = X[m, k] @ W[n, k]^T` into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linear_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        weight: &MetalBuffer<f32>,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        dummy_off: usize,
        dummy_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = LinearF32Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            has_bias: 0,
        };
        cmd.encode_dispatch(
            &self.linear_f32,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, weight.as_metal_buffer(), 0, n * k * 4, false),
                (2, ab, dummy_off, dummy_bytes, false),
                (3, ab, y_off, y_bytes, true),
            ],
            &[(4, p.as_bytes())],
            MTLSize {
                width: n.div_ceil(4),
                height: m.div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode zero-expansion `F16` weight linear projection (`Y[m, n] = X @ W^T`)
    /// using 8-token vectorized GEMV for `m <= 8` and 32x32 `simdgroup_float8x8`
    /// MMA GEMM for `m > 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linear_f16w(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        weight: &MetalBuffer<u16>,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        dummy_off: usize,
        dummy_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = LinearF32Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            has_bias: 0,
        };
        let (pso, grid) = if m <= 8 {
            (
                &self.linear_f16_mv,
                MTLSize {
                    width: n.div_ceil(4),
                    height: m.div_ceil(8),
                    depth: 1,
                },
            )
        } else {
            (
                &self.linear_f16_mm,
                MTLSize {
                    width: n.div_ceil(32),
                    height: m.div_ceil(32),
                    depth: 1,
                },
            )
        };
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, weight.as_metal_buffer(), 0, n * k * 2, false),
                (2, ab, dummy_off, dummy_bytes, false),
                (3, ab, y_off, y_bytes, true),
            ],
            &[(4, p.as_bytes())],
            grid,
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode zero-expansion `BF16` weight linear projection (`Y[m, n] = X @ W^T`)
    /// using 8-token vectorized GEMV for `m <= 8` and 32x32 `simdgroup_float8x8`
    /// MMA GEMM for `m > 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linear_bf16w(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        weight: &MetalBuffer<u16>,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        dummy_off: usize,
        dummy_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = LinearF32Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            has_bias: 0,
        };
        let (pso, grid) = if m <= 8 {
            (
                &self.linear_bf16_mv,
                MTLSize {
                    width: n.div_ceil(4),
                    height: m.div_ceil(8),
                    depth: 1,
                },
            )
        } else {
            (
                &self.linear_bf16_mm,
                MTLSize {
                    width: n.div_ceil(32),
                    height: m.div_ceil(32),
                    depth: 1,
                },
            )
        };
        cmd.encode_dispatch(
            pso,
            &[
                (0, ab, x_off, x_bytes, false),
                (1, weight.as_metal_buffer(), 0, n * k * 2, false),
                (2, ab, dummy_off, dummy_bytes, false),
                (3, ab, y_off, y_bytes, true),
            ],
            &[(4, p.as_bytes())],
            grid,
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode zero-dequant GGML linear projection into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_linear_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        quant_type: crate::kernels::gguf_quant::GgufQuantType,
        w_buf: &MetalBuffer<u8>,
        w_offset: usize,
        x_off: usize,
        x_bytes: usize,
        y_off: usize,
        y_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
        gemm_threshold_m: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let w_bytes = n * quant_type.row_bytes(k)?;
        let p = crate::kernels::gguf_quant::GgufMatmulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            quant_type: quant_type as u32,
            top_k: 0,
            num_experts: 0,
            shared_x: 0,
            reserved: 0,
        };
        if m <= gemm_threshold_m {
            cmd.encode_dispatch(
                &self.gguf_mv,
                &[
                    (0, ab, x_off, x_bytes, false),
                    (1, w_buf.as_metal_buffer(), w_offset, w_bytes, false),
                    (2, ab, y_off, y_bytes, true),
                ],
                &[(3, p.as_bytes())],
                MTLSize {
                    width: n.div_ceil(4),
                    height: m.div_ceil(8),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            )?;
        } else {
            cmd.encode_dispatch(
                &self.gguf_mm,
                &[
                    (0, ab, x_off, x_bytes, false),
                    (1, w_buf.as_metal_buffer(), w_offset, w_bytes, false),
                    (2, ab, y_off, y_bytes, true),
                ],
                &[(3, p.as_bytes())],
                MTLSize {
                    width: n.div_ceil(16),
                    height: m.div_ceil(16),
                    depth: 1,
                },
                MTLSize {
                    width: 16,
                    height: 16,
                    depth: 1,
                },
            )?;
        }
        Ok(())
    }

    /// Encode fused (optional QK-Norm) + RoPE + KV cache write into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_kv(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        q_raw_off: usize,
        q_raw_bytes: usize,
        k_raw_off: usize,
        k_raw_bytes: usize,
        v_raw_off: usize,
        v_raw_bytes: usize,
        q_norm: Option<&MetalBuffer<f32>>,
        k_norm: Option<&MetalBuffer<f32>>,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        dummy_off: usize,
        params: RopeKvParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let has_qk = params.has_qk_norm != 0;
        let qn_buf = q_norm.map_or(ab, |b| b.as_metal_buffer());
        let qn_off = if has_qk { 0 } else { dummy_off };
        let kn_buf = k_norm.map_or(ab, |b| b.as_metal_buffer());
        let kn_off = if has_qk { 0 } else { dummy_off };
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            &self.rope_kv,
            &[
                (0, ab, q_raw_off, q_raw_bytes, false),
                (1, ab, k_raw_off, k_raw_bytes, false),
                (2, ab, v_raw_off, v_raw_bytes, false),
                (3, qn_buf, qn_off, (params.head_dim as usize) * 4, false),
                (4, kn_buf, kn_off, (params.head_dim as usize) * 4, false),
                (5, ab, q_rot_off, q_rot_bytes, true),
                (6, k_cache.as_metal_buffer(), 0, kv_bytes, true),
                (7, v_cache.as_metal_buffer(), 0, kv_bytes, true),
            ],
            &[(8, params.as_bytes())],
            MTLSize {
                width: (params.n_q_heads + params.n_kv_heads) as usize,
                height: params.seq_len as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode split-K Flash Decode + LSE reduction into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_flash_decode(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        dummy_off: usize,
        dummy_bytes: usize,
        partial_o_off: usize,
        partial_o_bytes: usize,
        partial_m_off: usize,
        partial_m_bytes: usize,
        partial_l_off: usize,
        partial_l_bytes: usize,
        attn_out_off: usize,
        attn_out_bytes: usize,
        params: FlashAttnParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            &self.flash_split,
            &[
                (0, ab, q_rot_off, q_rot_bytes, false),
                (1, k_cache.as_metal_buffer(), 0, kv_bytes, false),
                (2, v_cache.as_metal_buffer(), 0, kv_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, partial_o_off, partial_o_bytes, true),
                (5, ab, partial_m_off, partial_m_bytes, true),
                (6, ab, partial_l_off, partial_l_bytes, true),
            ],
            &[(7, params.as_bytes())],
            MTLSize {
                width: params.n_q_heads as usize,
                height: params.n_splits as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        cmd.encode_dispatch(
            &self.flash_reduce,
            &[
                (0, ab, partial_o_off, partial_o_bytes, false),
                (1, ab, partial_m_off, partial_m_bytes, false),
                (2, ab, partial_l_off, partial_l_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, attn_out_off, attn_out_bytes, true),
            ],
            &[(5, params.as_bytes())],
            MTLSize {
                width: params.n_q_heads as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode Flash Prefill attention into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_flash_prefill(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        q_rot_off: usize,
        q_rot_bytes: usize,
        k_cache: &MetalBuffer<u8>,
        v_cache: &MetalBuffer<u8>,
        dummy_off: usize,
        dummy_bytes: usize,
        attn_out_off: usize,
        attn_out_bytes: usize,
        params: FlashAttnParams,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let kv_bytes = k_cache.len();
        cmd.encode_dispatch(
            &self.flash_prefill,
            &[
                (0, ab, q_rot_off, q_rot_bytes, false),
                (1, k_cache.as_metal_buffer(), 0, kv_bytes, false),
                (2, v_cache.as_metal_buffer(), 0, kv_bytes, false),
                (3, ab, dummy_off, dummy_bytes, false),
                (4, ab, attn_out_off, attn_out_bytes, true),
            ],
            &[(5, params.as_bytes())],
            MTLSize {
                width: params.n_q_heads as usize,
                height: params.q_len as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode fused SwiGLU into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_swiglu_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        gate_off: usize,
        gate_bytes: usize,
        up_off: usize,
        up_bytes: usize,
        out_off: usize,
        out_bytes: usize,
        count: usize,
        limit: f32,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = SwigluFusedParams {
            count: count as u32,
            alpha: 1.0,
            limit,
            add_one_up: 0,
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.swiglu,
            &[
                (0, ab, gate_off, gate_bytes, false),
                (1, ab, up_off, up_bytes, false),
                (2, ab, out_off, out_bytes, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: count.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode residual elementwise add `out = a + b` into `cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_vec_add_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        a_off: usize,
        a_bytes: usize,
        b_off: usize,
        b_bytes: usize,
        out_off: usize,
        out_bytes: usize,
        count: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = VecAddParams {
            count: count as u32,
        };
        let tg = 256usize.min(count).max(1);
        cmd.encode_dispatch(
            &self.vec_add,
            &[
                (0, ab, a_off, a_bytes, false),
                (1, ab, b_off, b_bytes, false),
                (2, ab, out_off, out_bytes, true),
            ],
            &[(3, p.as_bytes())],
            MTLSize {
                width: count.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }

    /// Encode deterministic GPU argmax into `cmd`.
    pub fn encode_gpu_argmax_f32(
        &self,
        cmd: &mut crate::arena::DirectMetalCommandBuffer,
        arena: &crate::arena::MetalWorkspaceArena,
        logits_off: usize,
        token_out_off: usize,
        vocab_size: usize,
    ) -> Result<()> {
        let ab = arena.metal_buffer();
        let p = SampleParams {
            batch: 1,
            vocab_size: vocab_size as u32,
            top_k: 1,
            seed_lo: 0,
            temperature: 0.0,
            seed_hi: 0,
        };
        cmd.encode_dispatch(
            &self.argmax,
            &[
                (0, ab, logits_off, vocab_size * 4, false),
                (1, ab, token_out_off, 4, true),
            ],
            &[(2, p.as_bytes())],
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(())
    }
}
