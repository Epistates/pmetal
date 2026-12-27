//! Allocation counts and invariant oracle for `pmetal-music`'s streaming window planner.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-music/src/window_plan.rs"]
mod window_plan;
use window_plan::{
    CHANNELS, CODEC_TAIL, CONTEXT, DECODER_CONTEXT_FRAMES, FRAME_RATE, HOP, SAMPLE_RATE,
    SAMPLES_PER_FRAME, WINDOW_FRAMES, WindowPlanner, WindowSpec,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn oracle_plan_next(
    total: usize,
    emitted_frames: usize,
    lm_done: bool,
    redo: usize,
) -> Option<WindowSpec> {
    if total <= emitted_frames {
        return None;
    }
    let overlap = if emitted_frames == 0 {
        0
    } else {
        CONTEXT.min(emitted_frames)
    };
    let start = emitted_frames - overlap;
    let end = total.min(start + WINDOW_FRAMES);
    let ready = if lm_done {
        end > emitted_frames
    } else {
        end - emitted_frames >= HOP || (emitted_frames == 0 && total >= WINDOW_FRAMES)
    };
    if !ready {
        return None;
    }
    let is_final = lm_done && end == total;
    let hold = if is_final { 0 } else { redo };
    let eff_redo = if overlap == 0 { 0 } else { redo.min(overlap) };
    Some(WindowSpec {
        start,
        end,
        overlap,
        redo: eff_redo,
        hold,
    })
}

fn oracle_sample_bounds(
    emitted_frames: usize,
    emitted_samples: usize,
    lm_done: bool,
    spec_end: usize,
    total_tokens: usize,
) -> Option<(usize, usize, usize, usize)> {
    let target_total_samples = emitted_frames * SAMPLES_PER_FRAME;
    let is_final = lm_done && spec_end == total_tokens;
    let publish_end = if is_final {
        target_total_samples
    } else {
        target_total_samples.saturating_sub(CODEC_TAIL)
    };
    if publish_end <= emitted_samples {
        return None;
    }
    let first_needed_frame = emitted_samples / SAMPLES_PER_FRAME;
    let ctx_start_frame = first_needed_frame.saturating_sub(DECODER_CONTEXT_FRAMES);
    let local_start = emitted_samples - ctx_start_frame * SAMPLES_PER_FRAME;
    let local_end = publish_end - ctx_start_frame * SAMPLES_PER_FRAME;
    Some((publish_end, ctx_start_frame, local_start, local_end))
}

fn drain_ready(
    planner: &mut WindowPlanner,
    redo: usize,
    seed: u64,
    total: usize,
    lm_done: bool,
    expected_frames: &mut usize,
    expected_samples: &mut usize,
    expected_idx: &mut usize,
    bytes: &mut usize,
) {
    loop {
        let before = BYTES.load(Relaxed);
        let got_spec = planner.plan_next_window();
        *bytes += BYTES.load(Relaxed) - before;
        let exp_spec = oracle_plan_next(total, *expected_frames, lm_done, redo);
        assert_eq!(
            black_box(got_spec),
            exp_spec,
            "plan mismatch: total={total}, emitted={expected_frames}, done={lm_done}, redo={redo}"
        );
        let Some(spec) = got_spec else {
            break;
        };

        // Check seam, overlap, window size, hold, and redo invariants.
        assert_eq!(spec.start + spec.overlap, *expected_frames, "seam mismatch");
        assert!(spec.end <= total, "window end exceeds buffered tokens");
        assert!(
            spec.end - spec.start <= WINDOW_FRAMES,
            "window exceeds WINDOW_FRAMES"
        );
        let is_final = lm_done && spec.end == total;
        assert_eq!(spec.hold, if is_final { 0 } else { redo }, "hold mismatch");
        assert_eq!(
            spec.redo,
            if spec.overlap == 0 {
                0
            } else {
                redo.min(spec.overlap)
            },
            "redo mismatch"
        );

        let before = BYTES.load(Relaxed);
        let got_seed = planner.window_seed();
        *bytes += BYTES.load(Relaxed) - before;
        assert_eq!(
            black_box(got_seed),
            seed.wrapping_add(*expected_idx as u64),
            "window_seed mismatch"
        );

        let before = BYTES.load(Relaxed);
        let commit_end = planner.advance_window(&spec);
        *bytes += BYTES.load(Relaxed) - before;
        let exp_commit = (spec.end - spec.start).saturating_sub(spec.hold);
        if exp_commit <= spec.overlap {
            assert_eq!(commit_end, None);
            break;
        }
        assert_eq!(commit_end, Some(exp_commit));
        *expected_frames = spec.start + exp_commit;
        *expected_idx += 1;
        assert_eq!(planner.emitted_frames(), *expected_frames);
        assert_eq!(planner.window_index(), *expected_idx);

        let before = BYTES.load(Relaxed);
        let got_bounds = planner.emit_sample_bounds(&spec);
        *bytes += BYTES.load(Relaxed) - before;
        let exp_bounds = oracle_sample_bounds(
            *expected_frames,
            *expected_samples,
            lm_done,
            spec.end,
            total,
        );
        match (black_box(got_bounds), exp_bounds) {
            (Some(b), Some((pub_end, ctx_start, l_start, l_end))) => {
                assert_eq!(b.publish_end, pub_end);
                assert_eq!(b.ctx_start_frame, ctx_start);
                assert_eq!(b.local_start_sample, l_start);
                assert_eq!(b.local_end_sample, l_end);
                assert!(b.local_end_sample > b.local_start_sample);
                assert_eq!(
                    b.publish_end - *expected_samples,
                    b.local_end_sample - b.local_start_sample
                );
                let chunk_len = b.local_end_sample - b.local_start_sample;
                let before = BYTES.load(Relaxed);
                planner.record_emitted_samples(chunk_len);
                *bytes += BYTES.load(Relaxed) - before;
                *expected_samples += chunk_len;
                assert_eq!(planner.emitted_samples(), *expected_samples);
            }
            (None, None) => {}
            (got, exp) => panic!("sample bounds mismatch: got={got:?}, exp={exp:?}"),
        }
    }
}

fn verify_stream(total: usize, chunk_size: usize, redo: usize, seed: u64) -> usize {
    let mut bytes = 0usize;
    let before = BYTES.load(Relaxed);
    let mut planner = WindowPlanner::new(black_box(redo), black_box(seed));
    bytes += BYTES.load(Relaxed) - before;

    let mut buffered = 0usize;
    let mut expected_frames = 0usize;
    let mut expected_samples = 0usize;
    let mut expected_idx = 0usize;

    while buffered < total {
        let step = chunk_size.min(total - buffered);
        let before = BYTES.load(Relaxed);
        planner.add_tokens(black_box(step));
        bytes += BYTES.load(Relaxed) - before;
        buffered += step;
        assert_eq!(planner.total_tokens(), buffered);
        drain_ready(
            &mut planner,
            redo,
            seed,
            buffered,
            false,
            &mut expected_frames,
            &mut expected_samples,
            &mut expected_idx,
            &mut bytes,
        );
    }

    let before = BYTES.load(Relaxed);
    planner.finish();
    bytes += BYTES.load(Relaxed) - before;
    assert!(planner.is_done());

    drain_ready(
        &mut planner,
        redo,
        seed,
        buffered,
        true,
        &mut expected_frames,
        &mut expected_samples,
        &mut expected_idx,
        &mut bytes,
    );

    assert_eq!(
        planner.emitted_frames(),
        total,
        "incomplete frame flush for total={total}, chunk={chunk_size}, redo={redo}"
    );
    assert_eq!(
        planner.emitted_samples(),
        total * SAMPLES_PER_FRAME,
        "incomplete sample flush for total={total}, chunk={chunk_size}, redo={redo}"
    );
    assert_eq!(planner.plan_next_window(), None);
    bytes
}

#[inline(never)]
fn run_pass(seed_base: u64) -> usize {
    assert_eq!(FRAME_RATE, 25);
    assert_eq!(SAMPLE_RATE, 48_000);
    assert_eq!(CHANNELS, 2);
    assert_eq!(SAMPLES_PER_FRAME, 1920);
    assert_eq!(CODEC_TAIL, 480);
    assert_eq!(CONTEXT, 256);
    assert_eq!(HOP, 512);
    assert_eq!(WINDOW_FRAMES, 768);

    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    let redos = [12usize, 16, 32];
    let lengths = [
        0usize, 1, 15, 255, 256, 499, 500, 511, 512, 513, 752, 767, 768, 769, 868, 1024, 1280,
        1536, 2000, 7500, // 5 minutes at 25 Hz
    ];

    // 1. Short songs, exact boundary lengths, and 5-minute songs flushed at once.
    for (r_idx, &redo) in redos.iter().enumerate() {
        for (l_idx, &len) in lengths.iter().enumerate() {
            let seed = seed_base.wrapping_add((r_idx * 100 + l_idx) as u64);
            bytes += verify_stream(len, len.max(1), redo, seed);
        }
    }

    // 2. Multi-window streaming arrivals with varied chunk sizes (including 5-minute song).
    for &redo in &redos {
        for &chunk in &[1usize, 37, 128, 256, 512, 768] {
            bytes += verify_stream(2000, chunk, redo, seed_base ^ (chunk as u64));
        }
        bytes += verify_stream(7500, 128, redo, seed_base ^ 0x55aa);
    }

    // 3. Early finish mid-stream (before reaching HOP or right at 768).
    for &(early_total, redo) in &[(100usize, 12usize), (500, 16), (768, 32), (1000, 16)] {
        let mut planner = WindowPlanner::new(redo, seed_base.wrapping_add(77));
        let mut ef = 0usize;
        let mut es = 0usize;
        let mut idx = 0usize;
        planner.add_tokens(early_total);
        drain_ready(
            &mut planner,
            redo,
            seed_base.wrapping_add(77),
            early_total,
            false,
            &mut ef,
            &mut es,
            &mut idx,
            &mut bytes,
        );
        planner.finish();
        drain_ready(
            &mut planner,
            redo,
            seed_base.wrapping_add(77),
            early_total,
            true,
            &mut ef,
            &mut es,
            &mut idx,
            &mut bytes,
        );
        assert_eq!(planner.emitted_frames(), early_total);
        assert_eq!(planner.emitted_samples(), early_total * SAMPLES_PER_FRAME);
    }

    // 4. Fork independence check.
    let mut parent = WindowPlanner::new(16, seed_base);
    parent.add_tokens(768);
    let mut p_ef = 0;
    let mut p_es = 0;
    let mut p_idx = 0;
    drain_ready(
        &mut parent,
        16,
        seed_base,
        768,
        false,
        &mut p_ef,
        &mut p_es,
        &mut p_idx,
        &mut bytes,
    );
    let before = BYTES.load(Relaxed);
    let mut child = parent.fork(32, seed_base.wrapping_add(10_000));
    bytes += BYTES.load(Relaxed) - before;
    child.add_tokens(500);
    child.finish();
    let mut c_ef = p_ef;
    let mut c_es = p_es;
    let mut c_idx = p_idx;
    drain_ready(
        &mut child,
        32,
        seed_base.wrapping_add(10_000),
        1268,
        true,
        &mut c_ef,
        &mut c_es,
        &mut c_idx,
        &mut bytes,
    );
    assert_eq!(parent.total_tokens(), 768);
    assert_eq!(parent.emitted_frames(), 752);
    assert_eq!(child.emitted_frames(), 1268);
    assert_eq!(child.emitted_samples(), 1268 * SAMPLES_PER_FRAME);

    let live_after = LIVE.load(Relaxed);
    assert_eq!(
        live_after, live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    let mut score = run_pass(0x1357_9bdf_0246_8ace);
    score += run_pass(0xfdb9_7531_eca8_6420);
    println!("{{\"score\":{score}}}");
}
