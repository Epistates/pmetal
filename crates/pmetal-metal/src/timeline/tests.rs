use super::*;
use std::cell::Cell;

#[test]
fn disabled_profiler_is_zero_cost_and_records_nothing() {
    let profiler = TimelineProfiler::new(false);
    assert!(!profiler.is_enabled());

    let lazy_called = Cell::new(false);
    {
        let mut timer = profiler.begin_stage("prefill_attn");
        assert!(!timer.is_active());
        timer.add_dispatch();
        timer.add_dispatches(10);
        timer.record_gpu_duration(Duration::from_micros(500));
        timer.finish();
    }
    {
        let _lazy = profiler.begin_stage_lazy(|| {
            lazy_called.set(true);
            "should_not_allocate".to_string()
        });
    }
    profiler.record_span(
        "ignored",
        Duration::from_micros(100),
        Some(Duration::from_micros(50)),
        4,
    );

    assert!(
        !lazy_called.get(),
        "lazy stage builder must not run when disabled"
    );
    assert_eq!(profiler.span_count(), 0);
    let summary = profiler.summary();
    assert!(!summary.enabled);
    assert_eq!(summary.total_spans, 0);
    assert_eq!(summary.total_dispatches, 0);
    assert!(summary.stages.is_empty());
}

#[test]
fn env_flag_parser_distinguishes_booleans_and_export_paths() {
    assert!(!parse_env_enabled(None));
    assert!(!parse_env_enabled(Some("")));
    assert!(!parse_env_enabled(Some("   ")));
    assert!(!parse_env_enabled(Some("0")));
    assert!(!parse_env_enabled(Some("false")));
    assert!(!parse_env_enabled(Some("OFF")));
    assert!(!parse_env_enabled(Some("no")));

    assert!(parse_env_enabled(Some("1")));
    assert!(parse_env_enabled(Some("true")));
    assert!(parse_env_enabled(Some("YES")));
    assert!(parse_env_enabled(Some("on")));
    assert!(parse_env_enabled(Some("/tmp/timeline.json")));

    assert_eq!(parse_env_export_path(Some("1")), None);
    assert_eq!(parse_env_export_path(Some("true")), None);
    assert_eq!(parse_env_export_path(Some("0")), None);
    assert_eq!(
        parse_env_export_path(Some("/tmp/pmetal_timeline.json")),
        Some(PathBuf::from("/tmp/pmetal_timeline.json"))
    );
}

#[test]
fn span_recording_computes_accurate_percentiles_and_stage_ordering() {
    let profiler = TimelineProfiler::new(true);
    assert!(profiler.is_enabled());

    // Record 5 GPU-timed spans for "matmul" with exact durations [100, 200, 300, 400, 500] us.
    for (i, us) in [100u64, 500, 300, 200, 400].into_iter().enumerate() {
        profiler.record_span(
            "matmul",
            Duration::from_micros(us + 50),
            Some(Duration::from_micros(us)),
            (i as u64) + 1,
        );
    }

    // Record 2 host-only spans for "rmsnorm" with durations [40, 80] us.
    profiler.record_span("rmsnorm", Duration::from_micros(40), None, 2);
    profiler.record_span("rmsnorm", Duration::from_micros(80), None, 3);

    // Also test RAII StageTimer drop recording.
    {
        let mut t = profiler.begin_stage("host_prep");
        assert!(t.is_active());
        t.add_dispatch();
        t.record_gpu_duration(Duration::from_micros(25));
    }

    let summary = profiler.summary();
    assert!(summary.enabled);
    assert_eq!(summary.total_spans, 8);
    assert_eq!(summary.dropped_spans, 0);
    // dispatches: (1+2+3+4+5) + (2+3) + 1 = 21
    assert_eq!(summary.total_dispatches, 21);

    // Stages sorted by total_effective_ms descending: matmul (1.5ms) > rmsnorm (0.12ms) > host_prep (0.025ms).
    assert_eq!(summary.stages.len(), 3);
    let mm = &summary.stages[0];
    assert_eq!(mm.stage, "matmul");
    assert_eq!(mm.calls, 5);
    assert_eq!(mm.gpu_timed_calls, 5);
    assert_eq!(mm.total_dispatches, 15);
    assert!((mm.min_us - 100.0).abs() < 1e-6);
    assert!((mm.mean_us - 300.0).abs() < 1e-6);
    assert!((mm.p50_us - 300.0).abs() < 1e-6);
    assert!((mm.p95_us - 480.0).abs() < 1e-6);
    assert!((mm.p99_us - 496.0).abs() < 1e-6);
    assert!((mm.max_us - 500.0).abs() < 1e-6);
    assert!((mm.total_gpu_ms.unwrap() - 1.5).abs() < 1e-6);
    assert!((mm.total_host_ms - 1.75).abs() < 1e-6);

    let norm = &summary.stages[1];
    assert_eq!(norm.stage, "rmsnorm");
    assert_eq!(norm.calls, 2);
    assert_eq!(norm.gpu_timed_calls, 0);
    assert_eq!(norm.total_gpu_ms, None);
    assert!((norm.p50_us - 60.0).abs() < 1e-6);
}

#[test]
fn json_export_and_bounded_ring_roundtrip() {
    let profiler = TimelineProfiler::with_max_spans(true, 3);
    for i in 0..5u64 {
        profiler.record_span(
            "decode_step",
            Duration::from_micros(100 + i * 10),
            Some(Duration::from_micros(80 + i * 10)),
            1,
        );
    }

    let json = profiler.export_json().expect("pretty JSON export");
    let parsed: TimelineSummary = serde_json::from_str(&json).expect("valid JSON summary");
    assert!(parsed.enabled);
    assert_eq!(parsed.total_spans, 3);
    assert_eq!(parsed.dropped_spans, 2);
    assert_eq!(parsed.stages.len(), 1);
    assert_eq!(parsed.stages[0].stage, "decode_step");
    assert_eq!(parsed.stages[0].calls, 3);
    assert_eq!(parsed.spans[0].timing_source, TimingSource::MetalGpu);

    let tmp = tempfile::tempdir().unwrap();
    let out_path = tmp.path().join("nested").join("timeline.json");
    profiler.write_json_file(&out_path).unwrap();
    let from_disk: TimelineSummary =
        serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(from_disk.total_spans, 3);

    profiler.reset();
    assert_eq!(profiler.span_count(), 0);
}

#[test]
fn attaches_real_metal_command_buffer_timestamps() {
    use crate::buffer::{BufferUsage, MetalBuffer};
    use crate::context::{CommandQueueExt, MetalContext};
    use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandEncoder};

    let ctx = MetalContext::global().expect("MetalContext initialization");
    let buf = MetalBuffer::<f32>::new(&ctx, 16_384, BufferUsage::Shared).unwrap();
    let profiler = TimelineProfiler::new(true);

    {
        let mut timer = profiler.begin_stage("blit_fill");
        let cb = ctx.command_queue().new_command_buffer().unwrap();
        let enc = cb.blitCommandEncoder().unwrap();
        enc.fillBuffer_range_value(
            buf.metal_buffer(),
            (0..buf.metal_buffer().length()).into(),
            0,
        );
        enc.endEncoding();
        timer.add_dispatch();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none());
        timer.record_command_buffer(&cb);
        timer.finish();
    }

    let summary = profiler.summary();
    assert_eq!(summary.total_spans, 1);
    assert_eq!(summary.total_dispatches, 1);
    let span = &summary.spans[0];
    assert_eq!(span.stage, "blit_fill");
    assert!(span.host_duration_us >= 0.0);
    assert!(span.effective_duration_us >= 0.0);
    // Real Apple Silicon hardware provides GPUStartTime/GPUEndTime; virtual CI
    // runners may leave GPU timestamps 0.0 and fall back to HostMonotonic.
    if let Some(gpu_us) = span.gpu_duration_us {
        assert!(gpu_us >= 0.0);
        assert_eq!(span.timing_source, TimingSource::MetalGpu);
    } else {
        assert_eq!(span.timing_source, TimingSource::HostMonotonic);
    }
}

#[test]
fn records_live_metal4_counter_heap_timestamps() {
    use crate::buffer::{BufferUsage, MetalBuffer};
    use crate::context::MetalContext;
    use crate::metal4_encoder::{Metal4CommandContext, Metal4TimestampGranularity};
    use objc2_metal::MTLSize;

    let Ok(ctx) = MetalContext::global() else {
        return;
    };
    if !ctx.supports_metal4() {
        eprintln!(
            "Skipping records_live_metal4_counter_heap_timestamps on non-Metal4 device ({})",
            ctx.properties().name
        );
        return;
    }

    let Some(heap) = Metal4CounterHeap::try_new(&ctx, 4).unwrap() else {
        eprintln!("Skipping: MTL4CounterHeap unavailable on runtime");
        return;
    };
    assert!(heap.entry_size() >= std::mem::size_of::<u64>());
    heap.invalidate_range(0..4);
    let zeroed = heap.resolve_timestamps(0..4).expect("resolve invalidated");
    assert_eq!(zeroed, vec![0, 0, 0, 0]);

    let Some(mut m4) = Metal4CommandContext::try_new(ctx.clone()).unwrap() else {
        eprintln!("Skipping: Metal4CommandContext unavailable on runtime");
        return;
    };
    let freq_hz = Metal4CounterHeap::timestamp_frequency_hz(&ctx).unwrap_or(24_000_000);

    // Run a lightweight Metal 3 kernel (already in the default library) via Metal 4 encoder.
    let pipeline = ctx
        .pipeline_cache_mut()
        .get_or_create_pipeline(ctx.device(), "bandwidth_probe_f32", None)
        .expect("bandwidth_probe_f32 pipeline");
    let count: u32 = 1024;
    let src =
        MetalBuffer::<f32>::from_slice(&ctx, &vec![1.0f32; 4096], BufferUsage::Shared).unwrap();
    let dst = MetalBuffer::<f32>::zeros(&ctx, 4096, BufferUsage::Shared).unwrap();
    // Metal 4 requires every accessed buffer (even <1 MiB) to be resident.
    ctx.register_resident_buffer(src.metal_buffer());
    ctx.register_resident_buffer(dst.metal_buffer());

    let profiler = TimelineProfiler::new(true);
    let mut timer = profiler.begin_stage("metal4_copy_ts");

    m4.begin().unwrap();
    m4.write_timestamp_into_heap(&heap, 0).unwrap();
    {
        let mut enc = m4.compute_encoder().unwrap();
        enc.set_pipeline_state(&pipeline);
        enc.set_buffer(src.metal_buffer(), 0, 0).unwrap();
        enc.set_buffer(dst.metal_buffer(), 0, 1).unwrap();
        enc.set_bytes(&count.to_le_bytes(), 2).unwrap();
        enc.write_timestamp(Metal4TimestampGranularity::Precise, &heap, 1)
            .unwrap();
        enc.dispatch_threadgroups(
            MTLSize {
                width: 4,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.dispatch_barrier();
        enc.write_timestamp(Metal4TimestampGranularity::Precise, &heap, 2)
            .unwrap();
        enc.end_encoding();
        timer.add_dispatch();
    }
    m4.write_timestamp_into_heap(&heap, 3).unwrap();
    m4.commit_and_wait().unwrap();

    ctx.unregister_resident_buffer(src.metal_buffer());
    ctx.unregister_resident_buffer(dst.metal_buffer());

    // Verify the GPU actually executed the copy via Metal 4 argument table + staging ring.
    assert_eq!(dst.as_slice()[0], 1.0);
    assert_eq!(dst.as_slice()[4095], 1.0);

    let ticks = heap.resolve_timestamps(0..4).expect("resolve timestamps");
    eprintln!(
        "MTL4CounterHeap live ticks (freq={freq_hz} Hz, entry_size={} B): {ticks:?}",
        heap.entry_size()
    );
    assert_eq!(ticks.len(), 4);
    assert!(
        ticks[3] >= ticks[0],
        "command-buffer end tick must be >= start tick: {ticks:?}"
    );
    assert!(
        ticks[2] >= ticks[1],
        "encoder end tick must be >= start tick: {ticks:?}"
    );
    let us = ticks_to_duration_us(ticks[0], ticks[3], freq_hz).expect("valid duration");
    assert!(us.is_finite() && us >= 0.0, "invalid duration: {us}");

    timer.record_counter_heap_range(&heap, 0, 3, freq_hz);
    timer.finish();

    let summary = profiler.summary();
    assert_eq!(summary.total_spans, 1);
    assert_eq!(summary.spans[0].timing_source, TimingSource::MetalGpu);
    assert!(summary.spans[0].gpu_duration_us.unwrap().is_finite());
}
