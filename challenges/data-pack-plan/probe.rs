//! Count requested heap bytes across sequence packing planning and cu_seqlens
//! with an independent reference bin-packing oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cmp::Reverse;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-data/src/pack_plan.rs"]
mod pack_plan;
use pack_plan::{
    PackPlan, PackPlanAlgorithm, PackPlanError, cu_seqlens, plan_best_fit, plan_bins,
    plan_first_fit, plan_greedy,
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

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn oracle_greedy(items: &[(u32, usize)], limit: usize) -> Vec<Vec<u32>> {
    let mut rows: Vec<Vec<u32>> = Vec::new();
    let mut used = 0usize;
    for &(idx, len) in items {
        if let Some(last) = rows.last_mut()
            && used + len <= limit
        {
            last.push(idx);
            used += len;
        } else {
            rows.push(vec![idx]);
            used = len;
        }
    }
    rows
}

fn oracle_first_fit(items: &[(u32, usize)], limit: usize) -> Vec<Vec<u32>> {
    let mut rows: Vec<(usize, Vec<u32>)> = Vec::new();
    for &(idx, len) in items {
        let mut placed = false;
        for (used, row) in &mut rows {
            if *used + len <= limit {
                *used += len;
                row.push(idx);
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push((len, vec![idx]));
        }
    }
    rows.into_iter().map(|(_, row)| row).collect()
}

fn oracle_best_fit(items: &[(u32, usize)], limit: usize) -> Vec<Vec<u32>> {
    let mut rows: Vec<(usize, Vec<u32>)> = Vec::new();
    for &(idx, len) in items {
        let mut best: Option<(usize, usize)> = None;
        for (r, (used, _)) in rows.iter().enumerate() {
            if *used + len <= limit {
                let rem = limit - (*used + len);
                if best.is_none_or(|(best_rem, _)| rem < best_rem) {
                    best = Some((rem, r));
                }
            }
        }
        if let Some((_, r)) = best {
            rows[r].0 += len;
            rows[r].1.push(idx);
        } else {
            rows.push((len, vec![idx]));
        }
    }
    rows.into_iter().map(|(_, row)| row).collect()
}

fn oracle_pack(
    items: &mut Vec<(u32, usize)>,
    limit: usize,
    algo: PackPlanAlgorithm,
) -> Vec<Vec<u32>> {
    match algo {
        PackPlanAlgorithm::Greedy => oracle_greedy(items, limit),
        PackPlanAlgorithm::FirstFitDecreasing => {
            items.sort_by_key(|&(_, len)| Reverse(len));
            oracle_first_fit(items, limit)
        }
        PackPlanAlgorithm::BestFitDecreasing => {
            items.sort_by_key(|&(_, len)| Reverse(len));
            oracle_best_fit(items, limit)
        }
    }
}

fn verify_plan(
    lengths: &[usize],
    width: usize,
    cap: usize,
    min_length: usize,
    algo: PackPlanAlgorithm,
    plan: &PackPlan,
) {
    let eff_min = min_length.max(1);
    let mut expected_dropped = 0usize;
    let mut expected_truncated = 0usize;
    let mut normal: Vec<(u32, usize)> = Vec::new();
    let mut overflow: Vec<(u32, usize)> = Vec::new();
    let mut expected_indices: Vec<bool> = vec![false; lengths.len()];

    for (i, &len) in lengths.iter().enumerate() {
        if len < eff_min {
            expected_dropped += 1;
            continue;
        }
        if len > cap {
            expected_truncated += 1;
        }
        let capped = len.min(cap);
        expected_indices[i] = true;
        if capped > width {
            overflow.push((i as u32, capped));
        } else {
            normal.push((i as u32, capped));
        }
    }

    let expected_normal_rows = oracle_pack(&mut normal, width, algo);
    let expected_overflow_rows = if overflow.is_empty() {
        Vec::new()
    } else {
        oracle_pack(&mut overflow, cap, algo)
    };
    let normal_count = expected_normal_rows.len();
    let mut expected_rows = expected_normal_rows;
    expected_rows.extend(expected_overflow_rows);

    assert_eq!(plan.dropped, expected_dropped, "dropped mismatch ({algo:?})");
    assert_eq!(
        plan.truncated, expected_truncated,
        "truncated mismatch ({algo:?})"
    );
    assert_eq!(
        plan.bins.len(),
        expected_rows.len(),
        "bin count mismatch ({algo:?})"
    );

    let mut seen = vec![false; lengths.len()];
    let mut total_assigned = 0usize;
    for (b_idx, (actual, expected_items)) in plan.bins.iter().zip(expected_rows.iter()).enumerate()
    {
        assert_eq!(
            actual.items, *expected_items,
            "bin {b_idx} items mismatch ({algo:?})"
        );
        let sum: usize = actual.items.iter().map(|&i| lengths[i as usize].min(cap)).sum();
        assert_eq!(actual.total_tokens, sum, "bin {b_idx} token sum mismatch");
        let bin_limit = if b_idx < normal_count { width } else { cap };
        assert!(
            actual.total_tokens <= bin_limit,
            "bin {b_idx} exceeded limit {bin_limit}: {}",
            actual.total_tokens
        );
        for &idx in &actual.items {
            let slot = idx as usize;
            assert!(expected_indices[slot], "dropped index {slot} reappeared");
            assert!(!seen[slot], "duplicate index {slot}");
            seen[slot] = true;
            total_assigned += 1;
        }
    }
    assert_eq!(
        total_assigned + plan.dropped,
        lengths.len(),
        "surviving + dropped != input len"
    );
    assert_eq!(seen, expected_indices, "surviving index set mismatch");
}

fn oracle_cu_seqlens(lengths: &[usize], padding: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(lengths.len() + 1 + usize::from(padding > 0));
    let mut acc = 0u64;
    out.push(0u32);
    for &len in lengths {
        acc += len as u64;
        out.push(u32::try_from(acc).expect("oracle test fits u32"));
    }
    if padding > 0 {
        acc += padding as u64;
        out.push(u32::try_from(acc).expect("oracle test fits u32"));
    }
    out
}

fn make_skewed_lengths(rng: &mut SplitMix64, count: usize, width: usize, cap: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let r = rng.next_usize(100);
        let len = if r < 3 {
            0
        } else if r < 10 {
            1 + rng.next_usize(8)
        } else if r < 72 {
            1 + rng.next_usize(width)
        } else if r < 92 {
            width + 1 + rng.next_usize(cap.saturating_sub(width).max(1))
        } else {
            cap + 1 + rng.next_usize(512)
        };
        out.push(len);
    }
    out
}

fn make_bimodal_overflow_lengths(
    rng: &mut SplitMix64,
    count: usize,
    width: usize,
    cap: usize,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = if rng.next_usize(2) == 0 {
            16 + rng.next_usize(width.saturating_sub(15).max(1))
        } else {
            let half = cap / 2;
            (width + 1).max(half / 2) + rng.next_usize(half.max(1))
        };
        out.push(len);
    }
    out
}

fn run_edge_checks() {
    assert_eq!(
        plan_bins(&[1], 0, 10, 1, PackPlanAlgorithm::Greedy),
        Err(PackPlanError::InvalidMaxLength(0))
    );
    assert_eq!(
        plan_bins(&[1], 10, 0, 1, PackPlanAlgorithm::Greedy),
        Err(PackPlanError::InvalidMaxSeqLength)
    );
    #[cfg(target_pointer_width = "64")]
    {
        let too_big = u32::MAX as usize + 1;
        assert_eq!(
            plan_bins(&[1], too_big, 10, 1, PackPlanAlgorithm::Greedy),
            Err(PackPlanError::InvalidMaxLength(too_big))
        );
        assert_eq!(
            plan_bins(&[1], 10, too_big, 1, PackPlanAlgorithm::Greedy),
            Err(PackPlanError::InvalidMaxSeqLength)
        );
    }
    assert_eq!(
        cu_seqlens(&[u32::MAX as usize, 1], 0),
        Err(PackPlanError::OffsetOverflow)
    );
    assert_eq!(
        cu_seqlens(&[u32::MAX as usize], 1),
        Err(PackPlanError::OffsetOverflow)
    );

    // Empty input and all-dropped input.
    let empty = plan_bins(&[], 64, 128, 1, PackPlanAlgorithm::FirstFitDecreasing).unwrap();
    assert!(empty.bins.is_empty() && empty.dropped == 0 && empty.truncated == 0);
    let dropped_only =
        plan_bins(&[0, 1, 2, 3], 64, 128, 4, PackPlanAlgorithm::BestFitDecreasing).unwrap();
    assert!(dropped_only.bins.is_empty() && dropped_only.dropped == 4);
    assert_eq!(cu_seqlens(&[], 0).unwrap(), vec![0]);
    assert_eq!(cu_seqlens(&[], 7).unwrap(), vec![0, 7]);

    // min_length=0 behaves identically to min_length=1 (drops zero-length sequences).
    let zero_min =
        plan_bins(&[0, 5, 0, 3], 10, 10, 0, PackPlanAlgorithm::FirstFitDecreasing).unwrap();
    verify_plan(
        &[0, 5, 0, 3],
        10,
        10,
        0,
        PackPlanAlgorithm::FirstFitDecreasing,
        &zero_min,
    );

    // Overflow sequences pack together up to cap instead of emitting singletons.
    let bimodal = [100, 100, 100, 100, 1800, 1800, 1800, 1800];
    let p = plan_bins(
        &bimodal,
        256,
        4096,
        1,
        PackPlanAlgorithm::FirstFitDecreasing,
    )
    .unwrap();
    assert_eq!(p.bins.len(), 4);
    verify_plan(
        &bimodal,
        256,
        4096,
        1,
        PackPlanAlgorithm::FirstFitDecreasing,
        &p,
    );

    // Exact tie-breaking difference between FFD and BFD.
    let tie = [7, 5, 4, 3, 2, 1];
    let ffd = plan_bins(&tie, 10, 10, 1, PackPlanAlgorithm::FirstFitDecreasing).unwrap();
    let bfd = plan_bins(&tie, 10, 10, 1, PackPlanAlgorithm::BestFitDecreasing).unwrap();
    let grd = plan_bins(&tie, 10, 10, 1, PackPlanAlgorithm::Greedy).unwrap();
    verify_plan(&tie, 10, 10, 1, PackPlanAlgorithm::FirstFitDecreasing, &ffd);
    verify_plan(&tie, 10, 10, 1, PackPlanAlgorithm::BestFitDecreasing, &bfd);
    verify_plan(&tie, 10, 10, 1, PackPlanAlgorithm::Greedy, &grd);

    // Direct entry points on empty slices.
    assert!(plan_greedy(&[], 16).is_empty());
    assert!(plan_first_fit(&[], 16).is_empty());
    assert!(plan_best_fit(&[], 16).is_empty());
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    let workloads = [
        (make_skewed_lengths(&mut rng, 420, 256, 1024), 256usize, 1024usize, 1usize),
        (make_skewed_lengths(&mut rng, 650, 128, 512), 128usize, 512usize, 8usize),
        (
            make_bimodal_overflow_lengths(&mut rng, 512, 256, 4096),
            256usize,
            4096usize,
            1usize,
        ),
        (make_skewed_lengths(&mut rng, 300, 512, 512), 512usize, 512usize, 0usize),
    ];

    let algos = [
        PackPlanAlgorithm::Greedy,
        PackPlanAlgorithm::FirstFitDecreasing,
        PackPlanAlgorithm::BestFitDecreasing,
    ];

    let live_before = LIVE.load(Relaxed);
    {
        for (lengths, width, cap, min_len) in &workloads {
            for &algo in &algos {
                let before = BYTES.load(Relaxed);
                let plan = plan_bins(
                    black_box(lengths.as_slice()),
                    black_box(*width),
                    black_box(*cap),
                    black_box(*min_len),
                    black_box(algo),
                )
                .expect("valid plan_bins workload");
                bytes += BYTES.load(Relaxed) - before;
                verify_plan(lengths, *width, *cap, *min_len, algo, &plan);

                // Compute cu_seqlens over bin token totals with and without trailing padding.
                let bin_lens: Vec<usize> = plan.bins.iter().map(|b| b.total_tokens).collect();
                let before = BYTES.load(Relaxed);
                let offsets = cu_seqlens(black_box(bin_lens.as_slice()), black_box(0))
                    .expect("cu_seqlens no padding");
                bytes += BYTES.load(Relaxed) - before;
                assert_eq!(offsets, oracle_cu_seqlens(&bin_lens, 0));

                let pad = 1 + rng.next_usize(128);
                let before = BYTES.load(Relaxed);
                let padded = cu_seqlens(black_box(bin_lens.as_slice()), black_box(pad))
                    .expect("cu_seqlens with padding");
                bytes += BYTES.load(Relaxed) - before;
                assert_eq!(padded, oracle_cu_seqlens(&bin_lens, pad));
                black_box((plan, offsets, padded));
            }
        }

        // Direct plan_greedy / plan_first_fit / plan_best_fit calls (exercises FirstFitTree growth).
        let cap = 256usize;
        let items: Vec<(u32, usize)> = (0..1200u32)
            .map(|i| (i, 1 + rng.next_usize(cap)))
            .collect();
        let before = BYTES.load(Relaxed);
        let grd = plan_greedy(black_box(items.as_slice()), black_box(cap));
        let ff = plan_first_fit(black_box(items.as_slice()), black_box(cap));
        let bf = plan_best_fit(black_box(items.as_slice()), black_box(cap));
        bytes += BYTES.load(Relaxed) - before;

        assert_eq!(grd, oracle_greedy(&items, cap));
        assert_eq!(ff, oracle_first_fit(&items, cap));
        assert_eq!(bf, oracle_best_fit(&items, cap));
        black_box((grd, ff, bf));
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    run_edge_checks();
    let mut bytes = run_pass(0x51a7_c0de_1234_5678);
    bytes += run_pass(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{bytes}}}");
}
