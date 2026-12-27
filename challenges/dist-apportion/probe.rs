//! Count requested heap bytes in `largest_remainder` while verifying exact
//! parity with an independent u128 reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-distributed/src/apportion.rs"]
mod apportion;
use apportion::largest_remainder;

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_sub(layout.size(), Relaxed);
        LIVE.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Rng(u64);

impl Rng {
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

// Independent reference oracle using exact u128 arithmetic and selection of
// the highest remainder (lowest index on tie) one leftover item at a time.
fn oracle_largest_remainder(total: usize, weights: &[u64]) -> Vec<usize> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let all_zero = weights.iter().all(|&w| w == 0);
    let eff: Vec<u128> = weights
        .iter()
        .map(|&w| if all_zero { 1 } else { u128::from(w) })
        .collect();
    let sum: u128 = eff.iter().sum();

    let mut parts = vec![0usize; n];
    let mut rem = vec![0u128; n];
    let mut assigned = 0usize;
    for i in 0..n {
        let num = (total as u128) * eff[i];
        let q = (num / sum) as usize;
        parts[i] = q;
        rem[i] = num % sum;
        assigned += q;
    }

    let leftover = total - assigned;
    let mut used = vec![false; n];
    for _ in 0..leftover {
        let mut best = 0usize;
        let mut found = false;
        for i in 0..n {
            if used[i] {
                continue;
            }
            if !found || rem[i] > rem[best] {
                best = i;
                found = true;
            }
        }
        used[best] = true;
        parts[best] += 1;
    }
    parts
}

fn check_case(total: usize, weights: &[u64], expected: &[usize]) -> usize {
    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);
    let got = black_box(largest_remainder(black_box(total), black_box(weights)));
    let spent = BYTES.load(Relaxed) - bytes_before;
    let matches = got.as_slice() == expected;
    let sum_ok = if weights.is_empty() {
        got.is_empty()
    } else {
        got.iter().sum::<usize>() == total
    };
    drop(got);
    let live_after = LIVE.load(Relaxed);
    assert!(matches, "mismatch for total={total}, len={}", weights.len());
    assert!(sum_ok, "sum invariant violated for total={total}");
    assert_eq!(
        live_after, live_before,
        "live heap bytes leaked: before={live_before}, after={live_after}"
    );
    spent
}

fn run_pass(seed: u64) -> usize {
    let mut rng = Rng(seed);
    let mut cases: Vec<(usize, Vec<u64>)> = vec![
        (5, vec![]),
        (0, vec![1, 2, 3]),
        (7, vec![0, 0, 0]),
        (3, vec![1, 1, 1, 1, 1, 1]),
        (10, vec![0, 4, 0, 4, 0]),
        (100, vec![u64::MAX, u64::MAX / 3, u64::MAX - 1]),
        (1001, vec![u64::MAX, u64::MAX, 1, 0, u64::MAX / 2]),
        (17, vec![1, 1, 2, 2, 3, 3, 4, 4]),
        (1, vec![0, 0, 10, 10, 10]),
        (256, vec![48, 16, 32, 64, 96, 12]),
    ];

    let lengths = [1usize, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128];
    for _ in 0..240 {
        let len = lengths[rng.next_usize(lengths.len())];
        let mode = rng.next_usize(5);
        let weights: Vec<u64> = match mode {
            0 => vec![0; len],
            1 => (0..len).map(|_| 1 + (rng.next_u64() % 100)).collect(),
            2 => (0..len)
                .map(|_| if rng.next_usize(3) == 0 { 0 } else { rng.next_u64() % 1_000 })
                .collect(),
            3 => {
                // Deliberate ties with small repeated weights.
                let k = 1 + (rng.next_u64() % 4);
                (0..len).map(|_| (rng.next_u64() % k) * 7).collect()
            }
            _ => (0..len).map(|_| u64::MAX - (rng.next_u64() % 10_000)).collect(),
        };
        let total = match rng.next_usize(4) {
            0 => 0,
            1 => rng.next_usize(len.max(1) + 1),
            2 => rng.next_usize(200),
            _ => rng.next_usize(100_000),
        };
        cases.push((total, weights));
    }

    let expected: Vec<Vec<usize>> = cases
        .iter()
        .map(|(total, weights)| oracle_largest_remainder(*total, weights))
        .collect();

    let mut total_bytes = 0usize;
    for ((total, weights), exp) in cases.iter().zip(&expected) {
        total_bytes += check_case(*total, weights, exp);
    }
    total_bytes
}

fn main() {
    let mut bytes = 0usize;
    bytes += run_pass(0x243f_6a88_85a3_08d3);
    bytes += run_pass(0x1319_8a2e_0370_7344);
    println!("{{\"score\":{bytes}}}");
}
