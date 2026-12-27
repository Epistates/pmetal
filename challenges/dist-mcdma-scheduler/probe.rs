//! Offline 4-seed heterogeneous multi-link transfer simulator and byte-conservation
//! oracle for `crates/pmetal-distributed/src/mcdma/stripe_plan.rs`.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod alloc_counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

    pub struct Counter;
    pub static BYTES: AtomicUsize = AtomicUsize::new(0);
    pub static LIVE: AtomicIsize = AtomicIsize::new(0);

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
}

use alloc_counter::{BYTES, LIVE};
use std::hint::black_box;
use std::sync::atomic::Ordering::Relaxed;

#[allow(dead_code)]
#[path = "../../crates/pmetal-distributed/src/mcdma/stripe_plan.rs"]
mod stripe_plan;

use stripe_plan::{
    MCDMA_DEFAULT_STRIPE_BYTES, MCDMA_MAX_LINKS, MCDMA_MAX_STRIPE_BYTES, McdmaLinkSlot, StripePlan,
    StripePlanError, StripedChunkScheduler,
};

const SEEDS: [u64; 4] = [13, 29, 43, 61];
const PER_STRIPE_OVERHEAD_US: f64 = 1.5;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Independent byte-conservation, health, alignment, and makespan oracle.
fn validate_and_score_plan(
    plan: &StripePlan,
    total_bytes: usize,
    stripe_bytes: usize,
    speeds_gbps: &[f64],
    healthy: &[bool],
    cumulative_bytes: &mut [u64],
    label: &str,
) -> f64 {
    let n = speeds_gbps.len();
    let expected_healthy = healthy.iter().filter(|&&h| h).count();
    assert_eq!(
        plan.total_bytes, total_bytes,
        "{label}: plan.total_bytes mismatch"
    );
    assert_eq!(
        plan.active_links, expected_healthy,
        "{label}: plan.active_links mismatch"
    );
    let max_chunk = stripe_bytes.clamp(1, MCDMA_MAX_STRIPE_BYTES);

    if total_bytes == 0 {
        assert_eq!(
            plan.stripes.len(),
            1,
            "{label}: empty transfer must emit 1 zero-length stripe"
        );
        let s = plan.stripes[0];
        assert_eq!(s.offset, 0, "{label}: empty stripe offset != 0");
        assert_eq!(s.len, 0, "{label}: empty stripe len != 0");
        assert!(
            s.link_idx < n && healthy[s.link_idx],
            "{label}: empty stripe assigned to unhealthy/invalid link {}",
            s.link_idx
        );
        return PER_STRIPE_OVERHEAD_US;
    }

    assert!(
        !plan.stripes.is_empty(),
        "{label}: non-empty transfer produced zero stripes"
    );

    let align = if max_chunk % 4096 == 0 {
        4096
    } else if max_chunk % 64 == 0 {
        64
    } else {
        1
    };

    let mut seen_idx = vec![false; plan.stripes.len()];
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(plan.stripes.len());
    let mut link_busy_us = vec![0.0f64; n];

    for s in &plan.stripes {
        let idx = s.stripe_idx as usize;
        assert!(
            idx < plan.stripes.len() && !seen_idx[idx],
            "{label}: duplicate or out-of-range stripe_idx {}",
            s.stripe_idx
        );
        seen_idx[idx] = true;
        assert!(
            s.link_idx < n && healthy[s.link_idx],
            "{label}: stripe {idx} assigned to unhealthy/invalid link {}",
            s.link_idx
        );
        assert!(s.len > 0, "{label}: zero-length stripe in non-empty plan");
        assert!(
            s.len <= max_chunk,
            "{label}: stripe {idx} len {} exceeds max_chunk {max_chunk}",
            s.len
        );
        let end = s
            .offset
            .checked_add(s.len)
            .expect("stripe offset+len overflow");
        assert!(
            end <= total_bytes,
            "{label}: stripe {idx} range {}..{end} exceeds total_bytes {total_bytes}",
            s.offset
        );
        if end < total_bytes && align > 1 {
            assert_eq!(
                s.offset % align,
                0,
                "{label}: stripe {idx} offset {} not aligned to {align}",
                s.offset
            );
            assert_eq!(
                s.len % align,
                0,
                "{label}: stripe {idx} len {} not aligned to {align}",
                s.len
            );
        }
        ranges.push((s.offset, end));
        cumulative_bytes[s.link_idx] = cumulative_bytes[s.link_idx].saturating_add(s.len as u64);

        let bytes_per_us = speeds_gbps[s.link_idx] * 125.0;
        link_busy_us[s.link_idx] += (s.len as f64) / bytes_per_us + PER_STRIPE_OVERHEAD_US;
    }

    ranges.sort_unstable();
    let mut cursor = 0usize;
    for (start, end) in ranges {
        assert_eq!(
            start, cursor,
            "{label}: gap or overlap at byte {cursor} (got {start}..{end})"
        );
        cursor = end;
    }
    assert_eq!(
        cursor, total_bytes,
        "{label}: final coverage {cursor} != total_bytes {total_bytes}"
    );

    link_busy_us.into_iter().fold(0.0f64, f64::max)
}

#[derive(Clone, Copy)]
struct SeedResult {
    simulated_makespan_us: f64,
    alloc_bytes: usize,
    transfers: usize,
}

fn build_heterogeneous_slots(seed: u64, n_links: usize) -> Vec<McdmaLinkSlot> {
    let speed_table = [80.0, 80.0, 40.0, 20.0, 80.0, 10.0, 40.0, 20.0];
    let mtu_table = [4096u32, 9000, 4096, 1500, 8192, 1500, 4096, 2048];
    let rot = (seed as usize) % speed_table.len();
    (0..n_links)
        .map(|i| {
            let p = (i + rot) % speed_table.len();
            McdmaLinkSlot {
                link_idx: i,
                mtu: mtu_table[p],
                link_speed_gbps: speed_table[p],
                healthy: true,
                bytes_scheduled: 0,
            }
        })
        .collect()
}

fn run_seed_once(seed: u64) -> SeedResult {
    let mut rng = SplitMix64(seed.wrapping_mul(0xd1b5_4a32_d192_ed03));
    let mut total_makespan_us = 0.0f64;
    let mut alloc_bytes = 0usize;
    let mut transfers = 0usize;

    let link_counts = [4usize, 6, 8, 2];
    for (cfg_idx, &n_links) in link_counts.iter().enumerate() {
        assert!((1..=MCDMA_MAX_LINKS).contains(&n_links));
        let slots = build_heterogeneous_slots(seed + cfg_idx as u64, n_links);
        let speeds: Vec<f64> = slots.iter().map(|s| s.link_speed_gbps).collect();
        let mut healthy = vec![true; n_links];
        let mut cumulative = vec![0u64; n_links];
        let mut sched = StripedChunkScheduler::new(slots);

        assert_eq!(sched.total_links(), n_links);
        assert_eq!(sched.healthy_link_count(), n_links);

        // 1. Edge cases: empty transfer, 1-byte, odd-byte, oversized stripe clamp.
        let edge_cases: &[(usize, usize)] = &[
            (0, MCDMA_DEFAULT_STRIPE_BYTES),
            (1, 16 * 1024),
            (32 * 1024 + 17, 16 * 1024),
            (256 * 1024, 1_000_000), // clamped to MCDMA_MAX_STRIPE_BYTES
        ];
        for (ei, &(total_bytes, stripe_bytes)) in edge_cases.iter().enumerate() {
            let b0 = BYTES.load(Relaxed);
            let plan = black_box(sched.plan(black_box(total_bytes), black_box(stripe_bytes)))
                .expect("healthy links should produce plan");
            alloc_bytes += BYTES.load(Relaxed) - b0;
            let label = format!("seed={seed} cfg={cfg_idx} edge={ei}");
            total_makespan_us += validate_and_score_plan(
                &plan,
                total_bytes,
                stripe_bytes,
                &speeds,
                &healthy,
                &mut cumulative,
                &label,
            );
            transfers += 1;
        }
        // Small stripe_bytes == 0 clamp test.
        {
            let b0 = BYTES.load(Relaxed);
            let plan = black_box(sched.plan(black_box(19), black_box(0)))
                .expect("stripe_bytes=0 must clamp to 1");
            alloc_bytes += BYTES.load(Relaxed) - b0;
            total_makespan_us += validate_and_score_plan(
                &plan,
                19,
                0,
                &speeds,
                &healthy,
                &mut cumulative,
                "stripe-zero-clamp",
            );
            transfers += 1;
        }

        // 2. Heterogeneous randomized transfer sequence with link failures & recoveries.
        let stripe_choices = [4096usize, 8192, 16 * 1024, 32 * 1024, 65_519];
        for step in 0..16usize {
            // Inject failure/recovery events while keeping >= 1 link up.
            if step == 3 || step == 8 {
                let victim = rng.next_usize(n_links);
                if healthy.iter().filter(|&&h| h).count() > 1 {
                    sched.mark_link_failed(victim);
                    healthy[victim] = false;
                }
            }
            if step == 6 && n_links >= 4 {
                let victim = (step + rng.next_usize(n_links)) % n_links;
                if healthy.iter().filter(|&&h| h).count() > 1 {
                    sched.mark_link_failed(victim);
                    healthy[victim] = false;
                }
            }
            if step == 10 || step == 13 {
                for idx in 0..n_links {
                    if !healthy[idx] {
                        sched.mark_link_recovered(idx);
                        healthy[idx] = true;
                        break;
                    }
                }
            }
            // Out-of-bounds link index must be safely ignored.
            sched.mark_link_failed(n_links + 5);
            sched.mark_link_recovered(n_links + 5);
            assert_eq!(
                sched.healthy_link_count(),
                healthy.iter().filter(|&&h| h).count()
            );

            // Failover selection check.
            let exclude = rng.next_usize(n_links);
            let eligible_other = (0..n_links).any(|i| i != exclude && healthy[i]);
            let fb = black_box(sched.next_healthy_link(Some(exclude)));
            if eligible_other {
                let f = fb.expect("expected healthy fallback link");
                assert!(f < n_links && healthy[f] && f != exclude);
            } else {
                assert_eq!(fb, None);
            }

            let total_bytes = (64 * 1024) + rng.next_usize(4 * 1024 * 1024);
            let stripe_bytes = stripe_choices[rng.next_usize(stripe_choices.len())];
            let b0 = BYTES.load(Relaxed);
            let plan = black_box(sched.plan(black_box(total_bytes), black_box(stripe_bytes)))
                .expect("at least one link is healthy");
            alloc_bytes += BYTES.load(Relaxed) - b0;
            let label = format!("seed={seed} cfg={cfg_idx} step={step}");
            total_makespan_us += validate_and_score_plan(
                &plan,
                total_bytes,
                stripe_bytes,
                &speeds,
                &healthy,
                &mut cumulative,
                &label,
            );
            transfers += 1;
        }

        // Verify cumulative bytes_scheduled matches oracle totals.
        for (i, slot) in sched.slots().iter().enumerate() {
            assert_eq!(
                slot.bytes_scheduled, cumulative[i],
                "seed={seed} cfg={cfg_idx} link={i}: bytes_scheduled mismatch"
            );
        }

        // 3. Fail all links: plan must return Err(AllLinksDown), next_healthy_link -> None.
        for i in 0..n_links {
            sched.mark_link_failed(i);
        }
        assert_eq!(sched.healthy_link_count(), 0);
        assert_eq!(sched.next_healthy_link(None), None);
        assert_eq!(
            sched.plan(4096, MCDMA_DEFAULT_STRIPE_BYTES),
            Err(StripePlanError::AllLinksDown)
        );
        // Recover one link and verify scheduling resumes cleanly.
        let r = rng.next_usize(n_links);
        sched.mark_link_recovered(r);
        let mut h_one = vec![false; n_links];
        h_one[r] = true;
        let p = sched
            .plan(128 * 1024, 32 * 1024)
            .expect("single recovered link must schedule");
        let _ = validate_and_score_plan(
            &p,
            128 * 1024,
            32 * 1024,
            &speeds,
            &h_one,
            &mut cumulative,
            "recovered-single-link",
        );
    }

    assert!(total_makespan_us.is_finite() && total_makespan_us > 0.0);
    SeedResult {
        simulated_makespan_us: total_makespan_us,
        alloc_bytes,
        transfers,
    }
}

fn main() {
    let mut samples = String::from("[");
    let mut receipt_rows = String::from("[");
    let mut makespan_sum = 0.0f64;

    for (i, &seed) in SEEDS.iter().enumerate() {
        let live_before = LIVE.load(Relaxed);
        let pass1 = run_seed_once(seed);
        let pass2 = run_seed_once(seed);
        let live_after = LIVE.load(Relaxed);
        assert_eq!(
            live_after, live_before,
            "seed {seed}: heap leak detected: live_before={live_before}, live_after={live_after}"
        );
        assert!(
            (pass1.simulated_makespan_us - pass2.simulated_makespan_us).abs() <= 1e-9,
            "seed {seed}: non-deterministic makespan {} vs {}",
            pass1.simulated_makespan_us,
            pass2.simulated_makespan_us
        );
        assert_eq!(pass1.alloc_bytes, pass2.alloc_bytes);
        makespan_sum += pass1.simulated_makespan_us;

        if i > 0 {
            samples.push(',');
            receipt_rows.push(',');
        }
        samples.push_str(&format!(
            "{{\"seed\":{seed},\"metrics\":{{\"simulated_makespan_us\":{:.3},\"alloc_bytes\":{}}}}}",
            pass1.simulated_makespan_us, pass1.alloc_bytes
        ));
        receipt_rows.push_str(&format!(
            "{{\"seed\":{seed},\"simulated_makespan_us\":{:.3},\"alloc_bytes\":{},\"transfers\":{}}}",
            pass1.simulated_makespan_us, pass1.alloc_bytes, pass1.transfers
        ));
    }
    samples.push(']');
    receipt_rows.push(']');

    let receipt = format!(
        "{{\"schema\":\"pmetal.challenge_receipt.v1\",\"challenge\":\"dist-mcdma-scheduler\",\"makespan_sum_us\":{makespan_sum:.3},\"samples\":{receipt_rows}}}"
    );
    let escaped_receipt = receipt.replace('\\', "\\\\").replace('"', "\\\"");
    println!("{{\"samples\":{samples},\"receipt\":\"{escaped_receipt}\"}}");
}
