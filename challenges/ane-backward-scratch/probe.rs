//! Measure BackwardScratch size_bytes() + requested heap bytes across realistic
//! transformer geometries, verifying a single contiguous buffer, non-overlapping
//! disjoint mutable borrows, overwrite independence, zero hot-path allocations,
//! and read==write panic guards.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-metal/src/ane/scratch.rs"]
mod scratch;
use scratch::{
    BackwardScratch, BackwardScratchIds, ScratchId, backward_scratch_entries, backward_scratch_ids,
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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() & 0x00ff_ffff) as f32;
        (bits / 16_777_216.0) * 2.0 - 1.0
    }
}

#[derive(Clone, Copy)]
struct ModelConfig {
    dim: usize,
    hidden: usize,
    seq: usize,
    q_dim: usize,
    kv_dim: usize,
}

fn all_regions(ids: &BackwardScratchIds, cfg: ModelConfig) -> [(ScratchId, usize, &'static str); 13] {
    [
        (ids.dsilu_raw, cfg.hidden * cfg.seq, "dsilu_raw"),
        (ids.dh1, cfg.hidden * cfg.seq, "dh1"),
        (ids.dh3, cfg.hidden * cfg.seq, "dh3"),
        (ids.dx_ffn, cfg.dim * cfg.seq, "dx_ffn"),
        (ids.dx_ffn_norm, cfg.dim * cfg.seq, "dx_ffn_norm"),
        (ids.dv, cfg.kv_dim * cfg.seq, "dv"),
        (ids.dq, cfg.q_dim * cfg.seq, "dq"),
        (ids.dk, cfg.kv_dim * cfg.seq, "dk"),
        (ids.dxq, cfg.dim * cfg.seq, "dxq"),
        (ids.dxk, cfg.dim * cfg.seq, "dxk"),
        (ids.dxv, cfg.dim * cfg.seq, "dxv"),
        (ids.dx_attn, cfg.dim * cfg.seq, "dx_attn"),
        (ids.dx_attn_norm, cfg.dim * cfg.seq, "dx_attn_norm"),
    ]
}

fn assert_contiguous_and_disjoint(pool: &BackwardScratch, regions: &[(ScratchId, usize, &'static str)]) {
    let mut ranges: Vec<(usize, usize, &'static str)> = Vec::with_capacity(regions.len());
    let mut expected_total_bytes = 0usize;
    let align = std::mem::align_of::<f32>();

    for &(id, expected_len, name) in regions {
        let slice = pool.get(id);
        assert_eq!(slice.len(), expected_len, "region {name} len mismatch");
        let start = slice.as_ptr() as usize;
        assert_eq!(start % align, 0, "region {name} is misaligned");
        let byte_len = expected_len * std::mem::size_of::<f32>();
        let end = start.checked_add(byte_len).expect("pointer range overflow");
        ranges.push((start, end, name));
        expected_total_bytes += byte_len;
    }

    ranges.sort_by_key(|&(start, _, _)| start);
    for pair in ranges.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (next_start, _, next_name) = pair[1];
        assert!(
            prev_end <= next_start,
            "overlapping scratch regions: {prev_name} ends at {prev_end:#x}, {next_name} starts at {next_start:#x}"
        );
    }

    let min_start = ranges.first().map(|r| r.0).unwrap_or(0);
    let max_end = ranges.last().map(|r| r.1).unwrap_or(0);
    let span_bytes = max_end - min_start;
    assert_eq!(
        span_bytes, expected_total_bytes,
        "regions must pack tightly in a single contiguous buffer: span={span_bytes}, expected={expected_total_bytes}"
    );
    assert!(
        pool.size_bytes() >= span_bytes,
        "size_bytes()={} smaller than contiguous span={span_bytes}",
        pool.size_bytes()
    );
}

#[inline(never)]
fn run_config(seed: u64, cfg: ModelConfig) -> usize {
    let mut rng = SplitMix64(seed);
    let live_before = LIVE.load(Relaxed);
    let mut score = 0usize;

    {
        let before = BYTES.load(Relaxed);
        let entries = backward_scratch_entries(
            black_box(cfg.dim),
            black_box(cfg.hidden),
            black_box(cfg.seq),
            black_box(cfg.q_dim),
            black_box(cfg.kv_dim),
        );
        let ids = backward_scratch_ids(black_box(&entries));
        let mut pool = BackwardScratch::build(black_box(&entries));
        let alloc_bytes = BYTES.load(Relaxed) - before;
        score += alloc_bytes;
        score += pool.size_bytes();

        let regions = all_regions(&ids, cfg);
        assert_contiguous_and_disjoint(&pool, &regions);

        // Overwrite independence oracle: fill every region with a distinct deterministic
        // pattern, then verify all 13 regions retain exact bit patterns simultaneously.
        let mut expected_patterns: Vec<Vec<u32>> = Vec::with_capacity(regions.len());
        for &(id, expected_len, _) in &regions {
            let mut pat = Vec::with_capacity(expected_len);
            let dst = pool.get_mut(id);
            for slot in dst.iter_mut() {
                let v = rng.next_f32();
                *slot = v;
                pat.push(v.to_bits());
            }
            expected_patterns.push(pat);
        }
        for (i, &(id, _, name)) in regions.iter().enumerate() {
            let src = pool.get(id);
            for (j, &v) in src.iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    expected_patterns[i][j],
                    "overwrite corruption in region {name} at index {j}"
                );
            }
        }

        // Disjoint mutable borrows (zero heap allocations on hot path).
        let r0 = regions[0].0; // dsilu_raw (low)
        let r1 = regions[1].0; // dh1 (low-mid)
        let rm = regions[5].0; // dv (middle)
        let rhi1 = regions[11].0; // dx_attn (high-mid)
        let rhi2 = regions[12].0; // dx_attn_norm (high)

        let len_r0 = expected_patterns[0].len();
        let len_r1 = expected_patterns[1].len();
        let len_rm = expected_patterns[5].len();
        let len_hi1 = expected_patterns[11].len();
        let len_hi2 = expected_patterns[12].len();

        let borrow_before = BYTES.load(Relaxed);

        // get_and_mut: read < write
        let (rd, wr) = pool.get_and_mut(r0, rhi2);
        let copy_len = rd.len().min(wr.len());
        for i in 0..copy_len {
            wr[i] = rd[i] + 1.0;
        }
        black_box(&*wr);

        // get_and_mut: read > write
        let (rd, wr) = pool.get_and_mut(rhi1, r1);
        let copy_len = rd.len().min(wr.len());
        for i in 0..copy_len {
            wr[i] = rd[i] * 2.0;
        }
        black_box(&*wr);

        // get2_and_mut: write before both reads
        let (a, b, wr) = pool.get2_and_mut(rhi1, rhi2, r0);
        let n = a.len().min(b.len()).min(wr.len());
        for i in 0..n {
            wr[i] = a[i] - b[i];
        }
        black_box(&*wr);

        // get2_and_mut: write between reads
        let (a, b, wr) = pool.get2_and_mut(r0, rhi2, rm);
        let n = a.len().min(b.len()).min(wr.len());
        for i in 0..n {
            wr[i] = a[i] + b[i];
        }
        black_box(&*wr);

        // get2_and_mut: write after both reads
        let (a, b, wr) = pool.get2_and_mut(r0, r1, rhi2);
        let n = a.len().min(b.len()).min(wr.len());
        for i in 0..n {
            wr[i] = a[i] * b[i];
        }
        black_box(&*wr);

        // get2_and_mut: aliased shared reads (r1 == r2 != write) is valid
        let (a, b, wr) = pool.get2_and_mut(r1, r1, rm);
        assert_eq!(a.as_ptr(), b.as_ptr());
        let n = a.len().min(wr.len());
        for i in 0..n {
            wr[i] = a[i] + b[i];
        }
        black_box(&*wr);

        let borrow_alloc = BYTES.load(Relaxed) - borrow_before;
        assert_eq!(borrow_alloc, 0, "hot-path scratch borrows must not allocate");

        // Verify reference oracle after disjoint mutations.
        let mut exp_hi2 = expected_patterns[12]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect::<Vec<_>>();
        for i in 0..len_r0.min(len_hi2) {
            exp_hi2[i] = f32::from_bits(expected_patterns[0][i]) + 1.0;
        }
        let mut exp_r1 = expected_patterns[1]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect::<Vec<_>>();
        for i in 0..len_hi1.min(len_r1) {
            exp_r1[i] = f32::from_bits(expected_patterns[11][i]) * 2.0;
        }
        let mut exp_r0 = expected_patterns[0]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect::<Vec<_>>();
        for i in 0..len_hi1.min(len_hi2).min(len_r0) {
            exp_r0[i] = f32::from_bits(expected_patterns[11][i]) - exp_hi2[i];
        }
        let mut exp_rm = expected_patterns[5]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect::<Vec<_>>();
        for i in 0..len_r0.min(len_hi2).min(len_rm) {
            exp_rm[i] = exp_r0[i] + exp_hi2[i];
        }
        for i in 0..len_r0.min(len_r1).min(len_hi2) {
            exp_hi2[i] = exp_r0[i] * exp_r1[i];
        }
        for i in 0..len_r1.min(len_rm) {
            exp_rm[i] = exp_r1[i] + exp_r1[i];
        }

        for (name, id, exp) in [
            ("dsilu_raw", r0, &exp_r0),
            ("dh1", r1, &exp_r1),
            ("dv", rm, &exp_rm),
            ("dx_attn_norm", rhi2, &exp_hi2),
        ] {
            let actual = pool.get(id);
            for (j, (&a, &e)) in actual.iter().zip(exp.iter()).enumerate() {
                assert_eq!(a.to_bits(), e.to_bits(), "post-borrow mismatch in {name}[{j}]");
            }
        }
        // Unmutated region must remain untouched.
        for (j, &v) in pool.get(rhi1).iter().enumerate() {
            assert_eq!(v.to_bits(), expected_patterns[11][j], "dx_attn was mutated");
        }
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    score
}

#[inline(never)]
fn verify_panic_guards_and_custom_pool() {
    // Custom small pool with non-uniform sizes.
    let custom: &[(&'static str, usize)] = &[("a", 16), ("b", 8), ("c", 24)];
    let mut pool = BackwardScratch::build(custom);
    let a = BackwardScratch::id_of(custom, "a");
    let b = BackwardScratch::id_of(custom, "b");
    let c = BackwardScratch::id_of(custom, "c");
    assert_contiguous_and_disjoint(&pool, &[(a, 16, "a"), (b, 8, "b"), (c, 24, "c")]);

    let entries = backward_scratch_entries(64, 160, 8, 64, 16);
    let ids = backward_scratch_ids(&entries);
    let mut bp = BackwardScratch::build(&entries);

    // Run catch_unwind outside the BYTES/LIVE measurement window.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    let p1 = catch_unwind(AssertUnwindSafe(|| {
        let _ = bp.get_and_mut(ids.dq, ids.dq);
    }));
    let p2 = catch_unwind(AssertUnwindSafe(|| {
        let _ = bp.get2_and_mut(ids.dq, ids.dk, ids.dq);
    }));
    let p3 = catch_unwind(AssertUnwindSafe(|| {
        let _ = bp.get2_and_mut(ids.dq, ids.dk, ids.dk);
    }));
    let p4 = catch_unwind(AssertUnwindSafe(|| {
        let _ = BackwardScratch::id_of(&entries, "does_not_exist");
    }));
    let p5 = catch_unwind(AssertUnwindSafe(|| {
        let _ = pool.get_and_mut(b, b);
    }));

    std::panic::set_hook(prev_hook);

    assert!(p1.is_err(), "get_and_mut(read == write) must panic");
    assert!(p2.is_err(), "get2_and_mut(r1 == write) must panic");
    assert!(p3.is_err(), "get2_and_mut(r2 == write) must panic");
    assert!(p4.is_err(), "id_of unknown region must panic");
    assert!(p5.is_err(), "custom pool get_and_mut(b == b) must panic");
}

fn main() {
    let round1 = [
        ModelConfig {
            dim: 256,
            hidden: 688,
            seq: 64,
            q_dim: 256,
            kv_dim: 64,
        },
        ModelConfig {
            dim: 384,
            hidden: 1024,
            seq: 48,
            q_dim: 512,
            kv_dim: 128,
        },
        ModelConfig {
            dim: 192,
            hidden: 512,
            seq: 32,
            q_dim: 192,
            kv_dim: 192,
        },
    ];
    let round2 = [
        ModelConfig {
            dim: 128,
            hidden: 512,
            seq: 96,
            q_dim: 128,
            kv_dim: 32,
        },
        ModelConfig {
            dim: 512,
            hidden: 1408,
            seq: 32,
            q_dim: 512,
            kv_dim: 128,
        },
        ModelConfig {
            dim: 96,
            hidden: 256,
            seq: 17,
            q_dim: 128,
            kv_dim: 32,
        },
    ];

    let mut score = 0usize;
    for (i, cfg) in round1.into_iter().enumerate() {
        score += run_config(0x51a7_c0de_1234_5678 ^ (i as u64 + 1), cfg);
    }
    for (i, cfg) in round2.into_iter().enumerate() {
        score += run_config(0xd1b5_4a32_d192_ed03 ^ (i as u64 + 1), cfg);
    }

    verify_panic_guards_and_custom_pool();
    println!("{{\"score\":{score}}}");
}
