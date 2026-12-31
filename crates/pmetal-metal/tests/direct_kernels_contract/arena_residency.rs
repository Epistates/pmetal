use super::*;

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
