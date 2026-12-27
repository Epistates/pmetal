//! Allocation counts for the pure-std workload benchmark length and throughput math.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal/src/commands/bench/workload_math.rs"]
mod workload_math;

use workload_math::{
    AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP, AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP,
    AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS, LengthStats, auto_inference_context,
    auto_inference_prompt_len_cap, auto_sampled_source, auto_training_seq_len_cap, length_stats,
    max_abs_diff, mean, mean_and_median, median, ms_per_token, tok_per_sec,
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

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64).
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

// ---------------------------------------------------------------------------
// Independent reference oracle (no code shared with the target).
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct OracleStats {
    median: usize,
    p95: usize,
    max: usize,
    truncated_pct: f64,
}

/// k-th smallest (0-based) by walking a value -> multiplicity histogram.
fn oracle_kth(histogram: &BTreeMap<usize, usize>, k: usize) -> usize {
    let mut seen = 0usize;
    for (&value, &count) in histogram {
        seen += count;
        if k < seen {
            return value;
        }
    }
    unreachable!("k is below the number of lengths")
}

fn oracle_length_stats(lengths: &[usize], cap: usize) -> Option<OracleStats> {
    let n = lengths.len();
    if n == 0 {
        return None;
    }
    let mut histogram = BTreeMap::new();
    for &length in lengths {
        *histogram.entry(length).or_insert(0usize) += 1;
    }
    // ceil(95 n / 100) - 1, computed without the target's saturating form.
    let rank = (95 * n + 99) / 100;
    let over = if cap == 0 {
        0
    } else {
        histogram
            .range(cap.saturating_add(1)..)
            .map(|(_, &count)| count)
            .sum::<usize>()
    };
    // cap == usize::MAX leaves nothing above it.
    let over = if cap == usize::MAX { 0 } else { over };
    Some(OracleStats {
        median: oracle_kth(&histogram, n / 2),
        p95: oracle_kth(&histogram, rank - 1),
        max: *histogram.keys().next_back().expect("non-empty"),
        truncated_pct: (over as f64 * 100.0) / n as f64,
    })
}

fn oracle_training_cap(model_max: Option<usize>) -> usize {
    match model_max {
        None => 2048,
        Some(m) if m < 64 => 64,
        Some(m) if m > 2048 => 2048,
        Some(m) => m,
    }
}

fn oracle_prompt_cap(model_max: Option<usize>, decode_steps: usize) -> usize {
    let window = match model_max {
        None => 1024u128,
        Some(m) => (m as u128).saturating_sub(decode_steps as u128 + 8),
    };
    window.clamp(32, 1024) as usize
}

fn oracle_context(p95: usize) -> (bool, String) {
    if p95 >= 64 {
        (true, "auto-prompt-p95-ge-64".to_owned())
    } else {
        (
            false,
            ["auto-short-prompt-p95-", &p95.to_string(), "-lt-64"].concat(),
        )
    }
}

fn oracle_source(cap: usize) -> String {
    ["auto-sampled-p95-capped-", &cap.to_string()].concat()
}

fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn oracle_tok_per_sec(tokens: usize, ms: f64) -> f64 {
    match (tokens, ms > 0.0) {
        (0, _) | (_, false) => 0.0,
        _ => {
            let seconds = ms / 1000.0;
            tokens as f64 / seconds
        }
    }
}

fn oracle_ms_per_token(ms: f64, tokens: usize) -> f64 {
    if tokens == 0 { 0.0 } else { ms / tokens as f64 }
}

fn oracle_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f64;
    for &v in values {
        total += v;
    }
    total / values.len() as f64
}

/// Median of a NaN-free slice: the element at index len / 2 of the sorted values.
fn oracle_median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut at = sorted[sorted.len() / 2];
    // total_cmp orders -0.0 before 0.0; the target treats them as equal, so any
    // of the two is acceptable and `same` compares them equal.
    if at == 0.0 {
        at = 0.0;
    }
    at
}

fn oracle_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut best = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

fn sorted_bits(values: &[f64]) -> Vec<u64> {
    let mut bits: Vec<u64> = values
        .iter()
        .map(|v| {
            if *v == 0.0 {
                0.0f64.to_bits()
            } else {
                v.to_bits()
            }
        })
        .collect();
    bits.sort_unstable();
    bits
}

// ---------------------------------------------------------------------------
// Case generation: several regimes per round, PRNG-driven.
// ---------------------------------------------------------------------------

fn lengths_case(rng: &mut Rng, regime: usize, n: usize) -> Vec<usize> {
    match regime % 8 {
        // Many ties in a tiny range.
        0 => (0..n).map(|_| 1 + rng.below(4)).collect(),
        // All equal.
        1 => vec![1 + rng.below(3000); n],
        // Ascending.
        2 => (0..n).map(|i| i * 3 + rng.below(3)).collect(),
        // Descending.
        3 => (0..n).rev().map(|i| i * 2 + rng.below(2)).collect(),
        // Uniform prompt lengths.
        4 => (0..n).map(|_| 1 + rng.below(4096)).collect(),
        // Heavy tail around the 32/64/1024/2048 caps.
        5 => (0..n)
            .map(|_| {
                let base = *rng.pick(&[31usize, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2047, 2048]);
                base + rng.below(3)
            })
            .collect(),
        // Log-uniform up to ~1M tokens.
        6 => (0..n)
            .map(|_| (2.0f64.powf(rng.unit() * 20.0)) as usize)
            .collect(),
        // Extremes, including zero and usize::MAX.
        _ => (0..n)
            .map(|_| match rng.below(6) {
                0 => 0,
                1 => usize::MAX,
                2 => usize::MAX - 1,
                3 => 1,
                _ => rng.below(1 << 20),
            })
            .collect(),
    }
}

fn float_case(rng: &mut Rng, regime: usize, n: usize, allow_nan: bool) -> Vec<f64> {
    (0..n)
        .map(|_| match regime % 6 {
            // Throughput-like numbers.
            0 => 1.0 + rng.unit() * 5000.0,
            // Cancelling magnitudes: summation order matters.
            1 => (rng.unit() - 0.5) * 1e16 + rng.unit() * 1e-3,
            // Heavy ties and signed zeros.
            2 => *rng.pick(&[0.0, -0.0, 1.5, -1.5, 2.0]),
            // Tiny, denormal and huge.
            3 => *rng.pick(&[
                5e-324,
                1e-300,
                1e300,
                -1e300,
                1.0,
                f64::MAX,
                f64::MIN_POSITIVE,
            ]),
            // Infinities.
            4 => *rng.pick(&[f64::INFINITY, f64::NEG_INFINITY, 1.0, 2.0, 3.0]),
            // Milliseconds, with a NaN once in a while (mean only).
            _ => {
                if allow_nan && rng.below(7) == 0 {
                    f64::NAN
                } else {
                    rng.unit() * 40.0
                }
            }
        })
        .collect()
}

fn f32_case(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| match rng.below(12) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => f32::MAX,
            _ => (rng.unit() as f32 - 0.5) * 8.0,
        })
        .collect()
}

struct LengthCase {
    lengths: Vec<usize>,
    cap: usize,
}

struct Cases {
    length_cases: Vec<LengthCase>,
    model_max: Vec<Option<usize>>,
    decode_steps: Vec<usize>,
    p95s: Vec<usize>,
    tok: Vec<(usize, f64)>,
    mean_sets: Vec<Vec<f64>>,
    median_sets: Vec<Vec<f64>>,
    f32_pairs: Vec<(Vec<f32>, Vec<f32>)>,
}

fn build_cases(round: usize) -> Cases {
    let mut rng = Rng(0x776f_726b_6c6f_6164 ^ (round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut length_cases = Vec::new();
    let sizes = [
        1usize, 2, 3, 4, 5, 19, 20, 21, 39, 40, 99, 100, 101, 257, 1000,
    ];
    for regime in 0..8 {
        for &n in &sizes {
            let lengths = lengths_case(&mut rng, regime, n);
            let max = lengths.iter().copied().max().unwrap_or(0);
            let caps = [
                0,
                1,
                32,
                64,
                1024,
                2048,
                max,
                max.saturating_sub(1),
                max.saturating_add(1),
                usize::MAX,
                rng.below(4096),
            ];
            let pick = caps[(regime + n + round) % caps.len()];
            length_cases.push(LengthCase {
                lengths: lengths.clone(),
                cap: pick,
            });
            length_cases.push(LengthCase {
                lengths,
                cap: *rng.pick(&caps),
            });
        }
    }
    for _ in 0..40 {
        let n = 1 + rng.below(20_000);
        let regime = rng.below(8);
        let lengths = lengths_case(&mut rng, regime, n);
        let cap = *rng.pick(&[0usize, 128, 512, 2048]);
        length_cases.push(LengthCase { lengths, cap });
    }

    let mut model_max = vec![
        None,
        Some(0),
        Some(1),
        Some(63),
        Some(64),
        Some(65),
        Some(2047),
        Some(2048),
        Some(2049),
        Some(8192),
        Some(131_072),
        Some(usize::MAX),
    ];
    for _ in 0..60 {
        model_max.push(Some(rng.below(200_000)));
    }
    let decode_steps = vec![
        0,
        1,
        8,
        32,
        256,
        1000,
        4096,
        usize::MAX - 8,
        usize::MAX - 7,
        usize::MAX,
    ];

    let mut p95s: Vec<usize> = (0..200).collect();
    p95s.extend([1023, 1024, 1_000_000, usize::MAX]);
    for _ in 0..100 {
        p95s.push(rng.below(100_000));
    }

    let mut tok = Vec::new();
    let token_counts = [0usize, 1, 7, 4096, 1 << 40, usize::MAX];
    let times = [
        0.0,
        -0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        5e-324,
        1e-9,
        0.5,
        1000.0,
        123_456.789,
    ];
    for &t in &token_counts {
        for &ms in &times {
            tok.push((t, ms));
        }
    }
    for _ in 0..300 {
        tok.push((rng.below(1 << 20), rng.unit() * 10_000.0));
    }

    let mut mean_sets = Vec::new();
    let mut median_sets = Vec::new();
    for regime in 0..6 {
        for &n in &[0usize, 1, 2, 3, 4, 5, 10, 63, 64, 65, 500, 2001] {
            mean_sets.push(float_case(&mut rng, regime, n, true));
            median_sets.push(float_case(&mut rng, regime, n, false));
        }
    }
    for _ in 0..20 {
        let n = rng.below(30_000);
        let regime = rng.below(6);
        mean_sets.push(float_case(&mut rng, regime, n, true));
        median_sets.push(float_case(&mut rng, regime, n, false));
    }

    let mut f32_pairs = Vec::new();
    for &(a, b) in &[
        (0usize, 0usize),
        (1, 1),
        (5, 3),
        (3, 5),
        (17, 17),
        (256, 256),
        (1000, 999),
    ] {
        f32_pairs.push((f32_case(&mut rng, a), f32_case(&mut rng, b)));
    }
    for _ in 0..40 {
        let n = rng.below(4000);
        f32_pairs.push((f32_case(&mut rng, n), f32_case(&mut rng, n)));
    }

    Cases {
        length_cases,
        model_max,
        decode_steps,
        p95s,
        tok,
        mean_sets,
        median_sets,
        f32_pairs,
    }
}

fn run_round(round: usize) -> usize {
    let cases = build_cases(round);
    assert!(cases.length_cases.len() >= 200);
    assert!(cases.mean_sets.len() >= 70);

    // Expected values, outside the measured section.
    let want_stats: Vec<Option<OracleStats>> = cases
        .length_cases
        .iter()
        .map(|c| oracle_length_stats(&c.lengths, c.cap))
        .collect();
    let want_train: Vec<usize> = cases
        .model_max
        .iter()
        .map(|&m| oracle_training_cap(m))
        .collect();
    let want_prompt: Vec<usize> = cases
        .model_max
        .iter()
        .flat_map(|&m| {
            cases
                .decode_steps
                .iter()
                .map(move |&d| oracle_prompt_cap(m, d))
        })
        .collect();
    let want_context: Vec<(bool, String)> = cases.p95s.iter().map(|&p| oracle_context(p)).collect();
    let want_source: Vec<String> = cases
        .model_max
        .iter()
        .map(|&m| oracle_source(oracle_training_cap(m)))
        .collect();
    let want_tok: Vec<(f64, f64)> = cases
        .tok
        .iter()
        .map(|&(t, ms)| (oracle_tok_per_sec(t, ms), oracle_ms_per_token(ms, t)))
        .collect();
    let want_mean: Vec<f64> = cases.mean_sets.iter().map(|v| oracle_mean(v)).collect();
    let want_median: Vec<f64> = cases.median_sets.iter().map(|v| oracle_median(v)).collect();
    let want_diff: Vec<f32> = cases
        .f32_pairs
        .iter()
        .map(|(a, b)| oracle_max_abs_diff(a, b))
        .collect();

    // Mutable work copies (median sorts in place), made before measuring.
    let mut median_work: Vec<Vec<f64>> = cases.median_sets.clone();
    let mut both_work: Vec<Vec<f64>> = cases.median_sets.clone();

    let before = LIVE.load(Relaxed);
    let mut got_stats: Vec<Option<LengthStats>> = Vec::with_capacity(cases.length_cases.len());
    let mut got_train: Vec<usize> = Vec::with_capacity(cases.model_max.len());
    let mut got_prompt: Vec<usize> =
        Vec::with_capacity(cases.model_max.len() * cases.decode_steps.len());
    let mut got_context: Vec<(bool, String)> = Vec::with_capacity(cases.p95s.len());
    let mut got_source: Vec<String> = Vec::with_capacity(cases.model_max.len());
    let mut got_tok: Vec<(f64, f64)> = Vec::with_capacity(cases.tok.len());
    let mut got_mean: Vec<f64> = Vec::with_capacity(cases.mean_sets.len());
    let mut got_median: Vec<f64> = Vec::with_capacity(median_work.len());
    let mut got_both: Vec<(f64, f64)> = Vec::with_capacity(both_work.len());
    let mut got_diff: Vec<f32> = Vec::with_capacity(cases.f32_pairs.len());

    let start = BYTES.load(Relaxed);
    for case in &cases.length_cases {
        got_stats.push(black_box(length_stats(
            black_box(&case.lengths),
            black_box(case.cap),
        )));
    }
    for &m in &cases.model_max {
        got_train.push(black_box(auto_training_seq_len_cap(black_box(m))));
        for &d in &cases.decode_steps {
            got_prompt.push(black_box(auto_inference_prompt_len_cap(
                black_box(m),
                black_box(d),
            )));
        }
        got_source.push(black_box(auto_sampled_source(black_box(
            auto_training_seq_len_cap(m),
        ))));
    }
    for &p in &cases.p95s {
        got_context.push(black_box(auto_inference_context(black_box(p))));
    }
    for &(t, ms) in &cases.tok {
        got_tok.push((
            black_box(tok_per_sec(black_box(t), black_box(ms))),
            black_box(ms_per_token(black_box(ms), black_box(t))),
        ));
    }
    for values in &cases.mean_sets {
        got_mean.push(black_box(mean(black_box(values))));
    }
    for values in &mut median_work {
        got_median.push(black_box(median(black_box(values))));
    }
    for values in &mut both_work {
        got_both.push(black_box(mean_and_median(black_box(values))));
    }
    for (a, b) in &cases.f32_pairs {
        got_diff.push(black_box(max_abs_diff(black_box(a), black_box(b))));
    }
    let score = BYTES.load(Relaxed) - start;

    // Verify against the oracle.
    for (i, (case, want)) in cases.length_cases.iter().zip(&want_stats).enumerate() {
        match (&got_stats[i], want) {
            (None, None) => {}
            (Some(got), Some(want)) => {
                assert_eq!(got.median, want.median, "median, case {i}");
                assert_eq!(
                    got.p95,
                    want.p95,
                    "p95, case {i} (n={})",
                    case.lengths.len()
                );
                assert_eq!(got.max, want.max, "max, case {i}");
                assert_eq!(
                    got.truncated_pct.to_bits(),
                    want.truncated_pct.to_bits(),
                    "truncated_pct, case {i}: {} vs {}",
                    got.truncated_pct,
                    want.truncated_pct
                );
            }
            (got, want) => panic!("length_stats presence mismatch in case {i}: {got:?} / {want:?}"),
        }
    }
    assert_eq!(got_train, want_train, "auto_training_seq_len_cap");
    assert_eq!(got_prompt, want_prompt, "auto_inference_prompt_len_cap");
    assert_eq!(got_context, want_context, "auto_inference_context");
    assert_eq!(got_source, want_source, "auto_sampled_source");
    for (i, ((gt, gm), (wt, wm))) in got_tok.iter().zip(&want_tok).enumerate() {
        assert!(
            same(*gt, *wt),
            "tok_per_sec {:?}: {gt} vs {wt}",
            cases.tok[i]
        );
        assert!(
            same(*gm, *wm),
            "ms_per_token {:?}: {gm} vs {wm}",
            cases.tok[i]
        );
    }
    for (i, (got, want)) in got_mean.iter().zip(&want_mean).enumerate() {
        assert!(same(*got, *want), "mean set {i}: {got} vs {want}");
    }
    for (i, (got, want)) in got_median.iter().zip(&want_median).enumerate() {
        assert!(same(*got, *want), "median set {i}: {got} vs {want}");
        // Sorting in place must keep the same multiset.
        assert_eq!(
            sorted_bits(&median_work[i]),
            sorted_bits(&cases.median_sets[i]),
            "median set {i} lost elements"
        );
    }
    for (i, ((gm, gd), want)) in got_both.iter().zip(&want_median).enumerate() {
        assert!(
            same(*gd, *want),
            "mean_and_median median {i}: {gd} vs {want}"
        );
        assert!(
            same(*gm, oracle_mean(&cases.median_sets[i])),
            "mean_and_median mean {i}"
        );
        assert_eq!(
            sorted_bits(&both_work[i]),
            sorted_bits(&cases.median_sets[i]),
            "mean_and_median set {i} lost elements"
        );
    }
    for (i, (got, want)) in got_diff.iter().zip(&want_diff).enumerate() {
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) || got == want,
            "max_abs_diff {i}: {got} vs {want}"
        );
    }

    drop(got_stats);
    drop(got_train);
    drop(got_prompt);
    drop(got_context);
    drop(got_source);
    drop(got_tok);
    drop(got_mean);
    drop(got_median);
    drop(got_both);
    drop(got_diff);
    assert_eq!(
        before,
        LIVE.load(Relaxed),
        "heap leak detected (round {round})"
    );
    drop(median_work);
    drop(both_work);
    score
}

fn main() {
    // The documented caps and margins, independent of the target's constants.
    assert_eq!(AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP, 2048);
    assert_eq!(AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP, 1024);
    assert_eq!(AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS, 64);
    let mut score = 0usize;
    score += run_round(0);
    score += run_round(1);
    println!("{{\"score\":{score}}}");
}
