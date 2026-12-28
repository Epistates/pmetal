use super::*;
use crate::context::MetalContext;
use crate::error::MetalError;
use objc2_metal::{MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder};
use std::sync::Arc;

#[test]
fn split_columns_zero_drop_across_edge_sizes_and_odd_widths() {
    let widths = [
        0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 383,
        513, 1025,
    ];
    let slice_widths = [1usize, 16, 64, 128, 256];
    let fractions = [0.0f32, 0.25, 0.5, 0.75, 1.0];

    for &total_cols in &widths {
        for &slice_width in &slice_widths {
            for &ane_fraction in &fractions {
                let cfg = CoExecConfig {
                    slice_width,
                    ane_fraction,
                    min_ane_width: DEFAULT_MIN_ANE_WIDTH,
                    split_alignment: DEFAULT_SPLIT_ALIGNMENT,
                    ..CoExecConfig::default()
                };
                let plan = split_columns(total_cols, &cfg);
                plan.validate().unwrap_or_else(|e| {
                    panic!(
                        "invalid plan for total_cols={total_cols}, slice_width={slice_width}, ane_fraction={ane_fraction}: {e}"
                    )
                });
                assert_eq!(plan.ane_cols + plan.gpu_cols, total_cols);

                // Verify every single column index appears exactly once.
                let mut seen = vec![0u8; total_cols];
                for slice in &plan.slices {
                    assert!(slice.len >= 1 && slice.len <= slice_width);
                    for col in slice.range() {
                        seen[col] += 1;
                    }
                }
                assert!(
                    seen.iter().all(|&c| c == 1),
                    "column drop or duplicate for total_cols={total_cols}, slice_width={slice_width}, frac={ane_fraction}"
                );
            }
        }
    }
}

#[test]
fn split_columns_default_128_and_tuned_shape_behavior() {
    assert_eq!(CoExecConfig::default().slice_width, 128);

    let tuned_wide = CoExecConfig::tuned_for_shape(4096, 512);
    assert_eq!(tuned_wide.slice_width, 256);

    let tuned_deep = CoExecConfig::tuned_for_shape(1024, 4096);
    assert_eq!(tuned_deep.slice_width, 128);
    assert!(tuned_deep.ane_fraction < 0.5);

    // 129 columns with slice_width=128 splits across ANE & GPU cleanly with zero drop.
    let plan_129 = split_columns(129, &CoExecConfig::default());
    plan_129.validate().unwrap();
    assert_eq!(plan_129.ane_cols + plan_129.gpu_cols, 129);
    assert!(plan_129.ane_cols > 0);
    assert!(plan_129.gpu_cols > 0);
    assert!(plan_129.slices.iter().all(|s| s.len <= 128));

    // 1 column routes entirely to GPU (< min_ane_width) without dropping.
    let plan_1 = split_columns(1, &CoExecConfig::default());
    plan_1.validate().unwrap();
    assert_eq!(plan_1.ane_cols, 0);
    assert_eq!(plan_1.gpu_cols, 1);
    assert_eq!(plan_1.slices.len(), 1);
    assert_eq!(plan_1.slices[0].target, CoExecBackend::Gpu);
}

#[test]
fn zero_copy_coexec_surface_shares_unified_memory_pointer() {
    let ctx = MetalContext::global().expect("MetalContext initialization");
    let exec = AneGpuCoExecutor::with_default_config(ctx);

    let surface = exec.alloc_shared_surface(129, 32, false).unwrap();
    let iosurface_ptr = surface.surface().with_fp16(|s| s.as_ptr().cast::<f32>());
    assert_eq!(surface.metal_buffer().as_slice().as_ptr(), iosurface_ptr);

    let data: Vec<f32> = (0..129 * 32).map(|i| (i as f32) * 0.125 - 10.0).collect();
    surface.write_all_f32(&data).unwrap();
    assert_eq!(&surface.metal_buffer().as_slice()[..data.len()], &data[..]);
    assert_eq!(surface.read_all_f32().unwrap(), data);
}

#[test]
fn concurrent_coexec_shared_event_and_cpu_fence_fallback_parity() {
    let ctx = MetalContext::global().expect("MetalContext initialization");
    // inner_dim = 32 f32s = 128 bytes per column so every column boundary
    // aligns cleanly to Apple Silicon's 128-byte cache line even for odd widths.
    let inner_dim = 32usize;

    for &total_cols in &[1usize, 127, 128, 129, 257] {
        let input_data: Vec<f32> = (0..total_cols * inner_dim)
            .map(|i| ((i as f32) * 0.03125).sin() * 4.0 + 1.0)
            .collect();

        let mut outputs: Vec<(SyncMode, Vec<f32>)> = Vec::new();
        for pref in [SyncPreference::Auto, SyncPreference::ForceCpuFence] {
            let cfg = CoExecConfig {
                slice_width: 128,
                ane_fraction: 0.5,
                min_ane_width: 32,
                split_alignment: 16,
                sync_preference: pref,
                handoff_timeout: Duration::from_secs(10),
            };
            let exec = AneGpuCoExecutor::new(Arc::clone(&ctx), cfg);
            if pref == SyncPreference::ForceCpuFence {
                assert_eq!(exec.sync_mode(), SyncMode::CpuFence);
            }

            let input = exec
                .alloc_shared_surface(total_cols, inner_dim, false)
                .unwrap();
            let output = exec
                .alloc_shared_surface(total_cols, inner_dim, false)
                .unwrap();
            input.write_all_f32(&input_data).unwrap();
            output
                .write_all_f32(&vec![-999.0f32; total_cols * inner_dim])
                .unwrap();

            let report = exec
                .execute_column_sliced(
                    &input,
                    &output,
                    |inp, out, ane_slices| {
                        let mut scratch = Vec::new();
                        for slice in ane_slices {
                            let n = slice.element_len(inner_dim);
                            scratch.resize(n, 0.0);
                            inp.read_slice_f32(slice, &mut scratch)?;
                            out.write_slice_f32(slice, &scratch)?;
                        }
                        Ok(())
                    },
                    |_ctx, cb, in_buf, out_buf, gpu_slices| {
                        let blit = cb.blitCommandEncoder().ok_or(MetalError::EncoderCreation)?;
                        for slice in gpu_slices {
                            let byte_off = slice.byte_offset_f32(inner_dim);
                            let byte_len = slice.byte_len_f32(inner_dim);
                            #[allow(unsafe_code)]
                            // SAFETY: `slice` bounds were validated against `input`/`output`
                            // `[total_cols, inner_dim]` shapes; both buffers are page-aligned
                            // allocations >= `total_cols * inner_dim * 4` bytes.
                            unsafe {
                                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                    in_buf.metal_buffer(),
                                    byte_off,
                                    out_buf.metal_buffer(),
                                    byte_off,
                                    byte_len,
                                );
                            }
                        }
                        blit.endEncoding();
                        Ok(())
                    },
                )
                .unwrap();

            assert_eq!(report.plan.total_cols, total_cols);
            assert!(report.handoff_ticket >= 1);
            assert!(exec.fence().signaled_value() >= report.handoff_ticket);

            let got = output.read_all_f32().unwrap();
            assert_eq!(
                got, input_data,
                "coexec output mismatch for total_cols={total_cols}, mode={:?}",
                report.sync_mode
            );
            outputs.push((report.sync_mode, got));
        }

        // SharedEvent (or Auto) and ForceCpuFence must match bit-for-bit.
        assert_eq!(
            outputs[0].1, outputs[1].1,
            "Auto ({:?}) vs CpuFence parity failed for total_cols={total_cols}",
            outputs[0].0
        );
    }
}

#[test]
fn wait_for_handoff_drains_inflight_cb_on_timeout_and_quarantines_surface() {
    use objc2_metal::{MTLCommandBufferStatus, MTLCommandQueue};

    let ctx = MetalContext::global().expect("MetalContext initialization");
    let fence = CoExecFence::new(&ctx, SyncPreference::Auto);
    if fence.mode() != SyncMode::SharedEvent {
        return;
    }

    // Commit a benign command buffer without encoding a signal for `unsignaled`.
    let unsignaled = 999_999u64;
    let cb = ctx.command_queue().commandBuffer().unwrap();
    let blit = cb.blitCommandEncoder().unwrap();
    blit.endEncoding();
    cb.commit();

    let err = fence
        .wait_for_handoff(unsignaled, Duration::from_millis(5), Some(&cb), true)
        .expect_err("unsignaled ticket must time out");
    assert!(matches!(
        err,
        MetalError::GpuTimeout {
            operation_id: 999_999,
            ..
        }
    ));
    assert!(
        matches!(
            cb.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ),
        "in-flight command buffer must be drained before returning timeout, got {:?}",
        cb.status()
    );

    let surface = CoExecSurface::new_f32(&ctx, 16, 8, false).unwrap();
    assert!(!surface.is_poisoned());
    surface.mark_poisoned();
    assert!(surface.is_poisoned());
    assert!(surface.write_all_f32(&vec![0.0; 16 * 8]).is_err());
    let slice = ColumnSlice {
        slice_index: 0,
        start: 0,
        len: 4,
        target: CoExecBackend::Gpu,
    };
    assert!(surface.write_slice_f32(&slice, &[0.0; 4 * 8]).is_err());
    let mut dst = vec![0.0; 4 * 8];
    assert!(surface.read_slice_f32(&slice, &mut dst).is_err());
    assert!(surface.read_all_f32().is_err());
}

#[test]
fn default_split_alignment_matches_128_byte_cache_line() {
    assert_eq!(DEFAULT_SPLIT_ALIGNMENT * std::mem::size_of::<f32>(), 128);
    let plan = split_columns(192, &CoExecConfig::default());
    plan.validate().unwrap();
    assert_eq!(plan.ane_cols % DEFAULT_SPLIT_ALIGNMENT, 0);
}

#[test]
fn coexec_surface_f16_alignment_io_and_read_only_enforcement() {
    let ctx = MetalContext::global().expect("MetalContext initialization");
    let cols = 129usize;
    let inner_dim = 32usize;
    let surface = CoExecSurface::new_f16(&ctx, cols, inner_dim, false).unwrap();
    assert!(surface.is_f16());
    assert_eq!(surface.elem_bytes(), 2);
    assert_eq!(surface.cols(), cols);
    assert_eq!(surface.inner_dim(), inner_dim);
    assert_eq!(surface.logical_len(), cols * inner_dim);

    // 16-KiB page-aligned unified memory backing and identical pointer.
    let raw_len = surface.raw_metal_buffer().length();
    assert!(
        raw_len.is_multiple_of(crate::buffer::APPLE_PAGE_SIZE),
        "f16 CoExecSurface backing ({raw_len} B) must be 16-KiB page-aligned"
    );
    let iosurface_ptr = surface.surface().with_fp16(|s| s.as_ptr());
    let metal_buf = surface.metal_buffer_f16().expect("f16 MetalBuffer view");
    assert!(surface.metal_buffer_f32().is_none());
    assert_eq!(metal_buf.as_slice().as_ptr(), iosurface_ptr);

    // Full round-trip + dtype guards.
    let data: Vec<u16> = (0..cols * inner_dim)
        .map(|i| half::f16::from_f32((i as f32) * 0.0625 - 4.0).to_bits())
        .collect();
    surface.write_all_f16(&data).unwrap();
    assert_eq!(&metal_buf.as_slice()[..data.len()], &data[..]);
    assert_eq!(surface.read_all_f16().unwrap(), data);
    assert!(matches!(
        surface.read_all_f32(),
        Err(MetalError::UnsupportedDtype(_))
    ));
    assert!(matches!(
        surface.write_all_f32(&vec![0.0; cols * inner_dim]),
        Err(MetalError::UnsupportedDtype(_))
    ));

    // Read-only f16 surface rejects writes cleanly.
    let ro = CoExecSurface::new_f16(&ctx, 4, 8, true).unwrap();
    let ro_err = ro
        .write_all_f16(&[0u16; 32])
        .expect_err("write_all_f16 must reject read-only surface");
    assert!(matches!(ro_err, MetalError::InvalidConfig(_)));
    let slice = ColumnSlice {
        slice_index: 0,
        start: 0,
        len: 2,
        target: CoExecBackend::Gpu,
    };
    let ro_slice_err = ro
        .write_slice_f16(&slice, &[0u16; 16])
        .expect_err("write_slice_f16 must reject read-only surface");
    assert!(matches!(ro_slice_err, MetalError::InvalidConfig(_)));

    // Poisoned f16 surface rejects reads and writes.
    surface.mark_poisoned();
    assert!(surface.read_all_f16().is_err());
    assert!(surface.write_all_f16(&data).is_err());
    assert!(
        surface
            .read_slice_f16(&slice, &mut vec![0u16; 2 * inner_dim])
            .is_err()
    );
    assert!(
        surface
            .write_slice_f16(&slice, &vec![0u16; 2 * inner_dim])
            .is_err()
    );
}

#[test]
fn execute_output_sliced_shape_validation_and_cpu_gpu_fallback_parity() {
    let ctx = MetalContext::global().expect("MetalContext initialization");
    let exec = AneGpuCoExecutor::with_default_config(Arc::clone(&ctx));

    // Mismatched inner_dim is rejected.
    let in_bad = exec.alloc_shared_surface_f16(16, 16, false).unwrap();
    let out_bad = exec.alloc_shared_surface_f16(64, 32, false).unwrap();
    let err = exec
        .execute_output_sliced(&in_bad, &out_bad, |_, _, _| Ok(()), |_, _, _, _, _| Ok(()))
        .expect_err("inner_dim mismatch must be rejected");
    assert!(matches!(err, MetalError::InvalidConfig(_)));

    // Rectangular [input_cols=16, inner_dim=32] -> [output_cols=129, inner_dim=32]
    // projection across Auto and ForceCpuFence modes must match bit-for-bit.
    let input_cols = 16usize;
    let output_cols = 129usize;
    let inner_dim = 32usize;
    let input_data: Vec<u16> = (0..input_cols * inner_dim)
        .map(|i| half::f16::from_f32(((i as f32) * 0.125).sin() * 2.0).to_bits())
        .collect();
    // Deterministic expected output row `r` is derived from input row `r % input_cols`.
    let expected: Vec<u16> = (0..output_cols * inner_dim)
        .map(|idx| {
            let r = idx / inner_dim;
            let c = idx % inner_dim;
            input_data[(r % input_cols) * inner_dim + c]
        })
        .collect();

    let mut outputs = Vec::new();
    for pref in [SyncPreference::Auto, SyncPreference::ForceCpuFence] {
        let cfg = CoExecConfig {
            slice_width: 64,
            ane_fraction: 0.5,
            min_ane_width: 32,
            split_alignment: 16,
            sync_preference: pref,
            handoff_timeout: Duration::from_secs(10),
        };
        let exec = AneGpuCoExecutor::new(Arc::clone(&ctx), cfg);
        let input = exec
            .alloc_shared_surface_f16(input_cols, inner_dim, false)
            .unwrap();
        let output = exec
            .alloc_shared_surface_f16(output_cols, inner_dim, false)
            .unwrap();
        input.write_all_f16(&input_data).unwrap();
        output
            .write_all_f16(&vec![0xDEADu16; output_cols * inner_dim])
            .unwrap();

        let report = exec
            .execute_output_sliced(
                &input,
                &output,
                |inp, out, ane_slices| {
                    let src = inp.read_all_f16()?;
                    let mut buf = Vec::new();
                    for slice in ane_slices {
                        buf.resize(slice.element_len(inner_dim), 0);
                        for local_r in 0..slice.len {
                            let src_r = (slice.start + local_r) % input_cols;
                            buf[local_r * inner_dim..(local_r + 1) * inner_dim]
                                .copy_from_slice(&src[src_r * inner_dim..(src_r + 1) * inner_dim]);
                        }
                        out.write_slice_f16(slice, &buf)?;
                    }
                    Ok(())
                },
                |_ctx, cb, inp, out, gpu_slices| {
                    let blit = cb.blitCommandEncoder().ok_or(MetalError::EncoderCreation)?;
                    let row_bytes = inner_dim * std::mem::size_of::<u16>();
                    for slice in gpu_slices {
                        for local_r in 0..slice.len {
                            let dst_r = slice.start + local_r;
                            let src_r = dst_r % input_cols;
                            #[allow(unsafe_code)]
                            // SAFETY: row offsets stay strictly within `input` (`[16, 32]`)
                            // and `output` (`[129, 32]`) page-aligned f16 surfaces.
                            unsafe {
                                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                    inp.raw_metal_buffer(),
                                    src_r * row_bytes,
                                    out.raw_metal_buffer(),
                                    dst_r * row_bytes,
                                    row_bytes,
                                );
                            }
                        }
                    }
                    blit.endEncoding();
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(report.plan.total_cols, output_cols);
        assert!(report.plan.ane_cols > 0 && report.plan.gpu_cols > 0);
        let got = output.read_all_f16().unwrap();
        assert_eq!(got, expected);
        outputs.push(got);
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
fn execute_output_sliced_rejects_poisoned_surface_and_quarantines_timeout() {
    let ctx = MetalContext::global().expect("MetalContext initialization");
    let exec = AneGpuCoExecutor::with_default_config(Arc::clone(&ctx));
    let input = exec.alloc_shared_surface_f16(16, 32, false).unwrap();
    let output = exec.alloc_shared_surface_f16(64, 32, false).unwrap();

    // Simulated timeout poisons both surfaces.
    let err = exec
        .execute_output_sliced(
            &input,
            &output,
            |_, _, _| Ok(()),
            |_, _, _, _, _| {
                Err(MetalError::GpuTimeout {
                    operation_id: 7,
                    timeout: Duration::from_millis(1),
                })
            },
        )
        .expect_err("simulated GpuTimeout must propagate");
    assert!(matches!(err, MetalError::GpuTimeout { .. }));
    assert!(input.is_poisoned());
    assert!(output.is_poisoned());

    // Subsequent calls reject quarantined surfaces immediately.
    let err2 = exec
        .execute_output_sliced(&input, &output, |_, _, _| Ok(()), |_, _, _, _, _| Ok(()))
        .expect_err("poisoned surface must be rejected");
    assert!(matches!(err2, MetalError::ExecutionFailed(_)));
}
