//! Count requested heap bytes across `ZeroLayout::new`, `owner_of`,
//! `flatten`, and `unflatten` for 1,000 parameters across 8 ranks, verified
//! against an independent sorted-range bijection and error-rejection oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::fmt;
use std::hint::black_box;
use std::ops::Range;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

mod error {
    use super::fmt;

    #[derive(Debug)]
    #[allow(dead_code)]
    pub enum DistributedError {
        Config(String),
    }

    impl fmt::Display for DistributedError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Config(msg) => write!(f, "Configuration error: {msg}"),
            }
        }
    }

    impl std::error::Error for DistributedError {}
}

mod collective {
    use super::Range;

    /// The `idx`-th of `parts` contiguous chunks of `len` elements; the first
    /// `len % parts` chunks are one element longer.
    pub fn chunk_range(len: usize, parts: usize, idx: usize) -> Range<usize> {
        let base = len / parts;
        let extra = len % parts;
        let start = idx * base + idx.min(extra);
        start..start + base + usize::from(idx < extra)
    }
}

#[path = "../../crates/pmetal-distributed/src/zero/layout.rs"]
mod layout;

use layout::ZeroLayout;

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

fn oracle_chunk_range(len: usize, parts: usize, idx: usize) -> Range<usize> {
    let base = len / parts;
    let extra = len % parts;
    let start = idx * base + idx.min(extra);
    start..start + base + usize::from(idx < extra)
}

fn oracle_owner_of(total: usize, parts: usize, index: usize) -> usize {
    let base = total / parts;
    let extra = total % parts;
    let split = extra * (base + 1);
    if index < split {
        index / (base + 1)
    } else {
        extra + (index - split) / base
    }
}

fn build_params(seed: u64, count: usize) -> Vec<(String, usize)> {
    let mut rng = SplitMix64(seed);
    let suffixes = [
        "attn.q_proj.weight",
        "attn.k_proj.weight",
        "attn.v_proj.weight",
        "attn.o_proj.weight",
        "mlp.gate.weight",
        "mlp.up.weight",
        "mlp.down.weight",
        "norm.weight",
        "norm.bias",
        "embed.weight",
    ];
    let lengths = [0usize, 1, 3, 7, 13, 16, 23, 31, 48, 64];
    let mut params = Vec::with_capacity(count);
    for i in 0..count {
        let tag = (rng.next_u64() & 0xffff) as u16;
        let name = format!("m.l{:03}.{}.{:04x}", i / 10, suffixes[i % suffixes.len()], tag);
        let len = if i == count / 2 {
            257
        } else {
            lengths[rng.next_usize(lengths.len())]
        };
        params.push((name, len));
    }
    // Deterministically shuffle so layout must sort rather than trust input order.
    for i in (1..params.len()).rev() {
        let j = rng.next_usize(i + 1);
        params.swap(i, j);
    }
    params
}

fn build_values_and_oracle(
    seed: u64,
    params: &[(String, usize)],
) -> (
    Vec<(String, Range<usize>)>,
    usize,
    HashMap<String, Vec<f32>>,
    Vec<f32>,
) {
    let mut rng = SplitMix64(seed ^ 0xa5a5_5a5a_f0f0_0f0f);
    let mut sorted: Vec<(String, usize)> = params.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));

    let mut entries = Vec::with_capacity(sorted.len());
    let mut values = HashMap::with_capacity(sorted.len());
    let mut flat = Vec::new();
    let mut at = 0usize;
    for (name, len) in sorted {
        entries.push((name.clone(), at..at + len));
        let vec: Vec<f32> = (0..len)
            .map(|k| {
                let raw = (rng.next_u64() % 2048) as i32 - 1024;
                raw as f32 * 0.125 + (k as f32) * 0.001
            })
            .collect();
        flat.extend_from_slice(&vec);
        values.insert(name, vec);
        at += len;
    }
    (entries, at, values, flat)
}

fn check_edge_cases() {
    let base = vec![
        ("b.weight".to_string(), 100usize),
        ("a.bias".to_string(), 3),
        ("c.empty".to_string(), 0),
        ("d.embed".to_string(), 997),
    ];

    // Rank/world validation.
    assert!(ZeroLayout::new(&base, 0, 0).is_err());
    assert!(ZeroLayout::new(&base, 3, 3).is_err());
    assert!(ZeroLayout::new(&base, 5, 3).is_err());

    // Duplicate detection (even when non-adjacent in input).
    let dup = vec![
        ("a".to_string(), 2usize),
        ("b".to_string(), 3),
        ("a".to_string(), 4),
    ];
    assert!(ZeroLayout::new(&dup, 0, 1).is_err());

    // Empty layout round-trip.
    let empty = ZeroLayout::new(&[], 0, 4).expect("empty layout");
    assert_eq!(empty.total_elements(), 0);
    assert_eq!(empty.shard_range(), 0..0);
    assert!(empty.entries().is_empty());
    assert_eq!(empty.flatten(&HashMap::new()).expect("empty flatten"), Vec::<f32>::new());
    assert!(empty.unflatten(&[]).expect("empty unflatten").is_empty());
    assert!(empty.unflatten(&[1.0]).is_err());

    // Order independence.
    let mut rev = base.clone();
    rev.reverse();
    let la = ZeroLayout::new(&base, 1, 3).expect("layout a");
    let lb = ZeroLayout::new(&rev, 1, 3).expect("layout b");
    assert_eq!(la.entries(), lb.entries());
    assert_eq!(la.shard_range(), lb.shard_range());
    assert_eq!(la.range_of("c.empty"), Some(103..103));
    assert_eq!(la.range_of("missing"), None);

    // Missing / mismatched length rejection.
    let mut vals: HashMap<String, Vec<f32>> = base
        .iter()
        .map(|(n, l)| (n.clone(), vec![1.0f32; *l]))
        .collect();
    assert_eq!(la.flatten(&vals).expect("valid").len(), 1100);
    assert_eq!(lb.flatten(&vals).expect("valid rev"), la.flatten(&vals).expect("valid"));

    let removed = vals.remove("a.bias").expect("present");
    assert!(la.flatten(&vals).is_err(), "missing parameter must error");
    vals.insert("a.bias".to_string(), vec![1.0; 2]);
    assert!(la.flatten(&vals).is_err(), "short parameter must error");
    vals.insert("a.bias".to_string(), vec![1.0; 4]);
    assert!(la.flatten(&vals).is_err(), "long parameter must error");
    vals.insert("a.bias".to_string(), removed);
    assert!(la.flatten(&vals).is_ok());

    assert!(la.unflatten(&vec![0.0; 1099]).is_err(), "short flat must error");
    assert!(la.unflatten(&vec![0.0; 1101]).is_err(), "long flat must error");
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    const PARAMS: usize = 1_000;
    const WORLD: usize = 8;

    let params = build_params(seed, PARAMS);
    let (oracle_entries, oracle_total, values, oracle_flat) = build_values_and_oracle(seed, &params);
    assert!(oracle_total > 0);

    // Build boundary + strided query indices for owner_of.
    let mut queries = Vec::with_capacity(WORLD * 3 + 64);
    for r in 0..WORLD {
        let range = oracle_chunk_range(oracle_total, WORLD, r);
        queries.push(range.start);
        if range.end > range.start {
            queries.push(range.end - 1);
        }
        queries.push(range.start + range.len() / 2);
    }
    let step = (oracle_total / 64).max(1);
    let mut idx = 0usize;
    while idx < oracle_total {
        queries.push(idx);
        idx += step;
    }

    let mut bytes = 0usize;
    for rank in 0..WORLD {
        let live_before = LIVE.load(Relaxed);
        {
            let before = BYTES.load(Relaxed);
            let layout =
                black_box(ZeroLayout::new(black_box(&params), black_box(rank), black_box(WORLD)))
                    .expect("valid layout");
            bytes += BYTES.load(Relaxed) - before;

            assert_eq!(layout.total_elements(), oracle_total);
            assert_eq!(layout.entries(), oracle_entries.as_slice());

            let mut covered = 0usize;
            for r in 0..WORLD {
                let want = oracle_chunk_range(oracle_total, WORLD, r);
                let got = layout.shard_range_of(r);
                assert_eq!(got, want, "shard_range_of mismatch rank={r}");
                assert_eq!(got.start, covered);
                covered = got.end;
                if r == rank {
                    assert_eq!(layout.shard_range(), want);
                }
            }
            assert_eq!(covered, oracle_total);

            // Check range_of bijection on a sample of keys plus absent key.
            for k in (0..oracle_entries.len()).step_by(97) {
                let (ref name, ref range) = oracle_entries[k];
                assert_eq!(layout.range_of(name), Some(range.clone()));
            }
            assert_eq!(layout.range_of("__absent__"), None);

            // Measure owner_of lookups.
            let before = BYTES.load(Relaxed);
            for &q in &queries {
                let owner = black_box(layout.owner_of(black_box(q)));
                assert_eq!(
                    owner,
                    oracle_owner_of(oracle_total, WORLD, q),
                    "owner_of mismatch at idx={q}"
                );
            }
            bytes += BYTES.load(Relaxed) - before;

            // Measure flatten and unflatten round-trip.
            let before = BYTES.load(Relaxed);
            let flat = black_box(layout.flatten(black_box(&values))).expect("flatten");
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(flat.len(), oracle_flat.len());
            for (g, w) in flat.iter().zip(&oracle_flat) {
                assert_eq!(g.to_bits(), w.to_bits(), "flatten bit mismatch");
            }

            let before = BYTES.load(Relaxed);
            let unflat = black_box(layout.unflatten(black_box(&flat))).expect("unflatten");
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(unflat.len(), values.len());
            for (name, want_vec) in &values {
                let got_vec = unflat.get(name).expect("missing key after unflatten");
                assert_eq!(got_vec.len(), want_vec.len());
                for (g, w) in got_vec.iter().zip(want_vec) {
                    assert_eq!(g.to_bits(), w.to_bits(), "unflatten bit mismatch for {name}");
                }
            }
        }
        let live_after = LIVE.load(Relaxed);
        assert_eq!(
            live_after, live_before,
            "heap leak detected at rank {rank}: before={live_before}, after={live_after}"
        );
    }
    bytes
}

fn main() {
    // Initialize thread-local HashMap RandomState before measuring live bytes.
    let mut warmup: HashMap<u64, u64> = HashMap::new();
    warmup.insert(1, 2);
    black_box(warmup);

    check_edge_cases();
    let mut bytes = run_pass(0x51a7_c0de_1234_5678);
    bytes += run_pass(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{bytes}}}");
}
