//! Count requested heap bytes across PLD suffix drafting, repetition gating,
//! and exponential backoff with an independent suffix-match oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-models/src/pld_index.rs"]
mod pld_index;
use pld_index::{
    IndexedSuffixDrafter, PLD_NGRAM_WIDTHS, PldBackoff, PldConfig, PromptLookupDrafter,
    prompt_3gram_repetition_score, should_enable_pld_for_prompt,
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

/// Independent exact ring-buffer suffix-match oracle using linear scanning.
struct SuffixOracle {
    cap: usize,
    min_corroborations: usize,
    live: VecDeque<u32>,
    total_committed: u64,
}

impl SuffixOracle {
    fn new(cap: usize, min_corroborations: usize) -> Self {
        let cap = cap.max(PLD_NGRAM_WIDTHS[0] + 1);
        Self {
            cap,
            min_corroborations: min_corroborations.max(1),
            live: VecDeque::with_capacity(cap),
            total_committed: 0,
        }
    }

    fn push(&mut self, tok: u32) {
        if self.live.len() == self.cap {
            self.live.pop_front();
        }
        self.live.push_back(tok);
        self.total_committed += 1;
    }

    fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    fn draft_with_match(&self, budget: usize) -> Option<(usize, Vec<u32>)> {
        if budget == 0 {
            return None;
        }
        let len = self.live.len();
        for &width in &PLD_NGRAM_WIDTHS {
            if len <= width {
                continue;
            }
            let suffix_start = len - width;
            let mut best_end: Option<usize> = None;
            let mut matches = 0usize;

            for occ_end in (width..len).rev() {
                let occ_start = occ_end - width;
                let exact = (0..width)
                    .all(|off| self.live[occ_start + off] == self.live[suffix_start + off]);
                if exact {
                    if best_end.is_none() {
                        best_end = Some(occ_end);
                    }
                    matches += 1;
                    if matches >= self.min_corroborations {
                        break;
                    }
                }
            }

            if matches >= self.min_corroborations
                && let Some(match_end) = best_end
            {
                let avail = (len - match_end).min(budget);
                if avail > 0 {
                    let draft: Vec<u32> = (0..avail)
                        .map(|off| self.live[match_end + off])
                        .collect();
                    return Some((width, draft));
                }
            }
        }
        None
    }
}

fn oracle_prompt_lookup(context: &[u32], min_ngram: usize, max_ngram: usize, budget: usize) -> Vec<u32> {
    let min_n = min_ngram.max(1);
    let max_n = max_ngram.max(min_n);
    if budget == 0 || context.len() <= min_n {
        return Vec::new();
    }
    let upper = max_n.min(context.len() - 1);
    for n in (min_n..=upper).rev() {
        let suffix = &context[context.len() - n..];
        let limit = context.len() - n;
        for start in (0..limit).rev() {
            if &context[start..start + n] == suffix {
                let end = start + n;
                let avail = (context.len() - end).min(budget);
                if avail > 0 {
                    return context[end..end + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

fn oracle_3gram_score(tokens: &[u32]) -> f32 {
    if tokens.len() < 4 {
        return 0.0;
    }
    let mut grams: Vec<[u32; 3]> = tokens.windows(3).map(|w| [w[0], w[1], w[2]]).collect();
    let total = grams.len();
    grams.sort_unstable();
    let mut repeated = 0usize;
    for pair in grams.windows(2) {
        if pair[0] == pair[1] {
            repeated += 1;
        }
    }
    repeated as f32 / total as f32
}

fn gen_code_stream(rng: &mut SplitMix64, len: usize) -> Vec<u32> {
    let motifs: [&[u32]; 5] = [
        &[11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
        &[31, 32, 33, 34, 35, 36, 37, 38],
        &[41, 42, 43, 44, 45, 46],
        &[51, 52, 53, 54, 55],
        &[61, 62, 63, 64],
    ];
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let r = rng.next_usize(100);
        if r < 68 {
            let m = motifs[rng.next_usize(motifs.len())];
            out.extend_from_slice(m);
            // Vary continuations slightly so corroboration and recency are exercised.
            if rng.next_usize(3) == 0 {
                out.push(200 + rng.next_usize(8) as u32);
            }
        } else {
            let noise = 1 + rng.next_usize(5);
            for _ in 0..noise {
                out.push(500 + rng.next_usize(2000) as u32);
            }
        }
    }
    out.truncate(len);
    out
}

fn gen_doc_stream(rng: &mut SplitMix64, len: usize) -> Vec<u32> {
    let phrases: [&[u32]; 4] = [
        &[101, 102, 103, 104, 105, 106, 107],
        &[120, 121, 122, 123, 124],
        &[140, 141, 142, 143],
        &[160, 161, 162],
    ];
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        if rng.next_usize(100) < 42 {
            let p = phrases[rng.next_usize(phrases.len())];
            out.extend_from_slice(p);
        } else {
            out.push(1000 + rng.next_usize(400) as u32);
        }
    }
    out.truncate(len);
    out
}

fn gen_rag_stream(rng: &mut SplitMix64, len: usize) -> Vec<u32> {
    let passage_len = 96;
    let passage: Vec<u32> = (0..passage_len).map(|i| 3000 + i as u32).collect();
    let mut out = Vec::with_capacity(len);
    // Seed passage twice so 10-grams are corroborated across long spans.
    out.extend_from_slice(&passage);
    for _ in 0..24 {
        out.push(4000 + rng.next_usize(500) as u32);
    }
    out.extend_from_slice(&passage);
    while out.len() < len {
        let r = rng.next_usize(100);
        if r < 60 {
            let start = rng.next_usize(passage_len - 16);
            let span = 4 + rng.next_usize(13);
            out.extend_from_slice(&passage[start..start + span]);
        } else {
            out.push(5000 + rng.next_usize(1500) as u32);
        }
    }
    out.truncate(len);
    out
}

fn gen_novel_stream(rng: &mut SplitMix64, len: usize, base: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let jitter = rng.next_usize(3) as u32;
        out.push(base + (i as u32) * 4 + jitter);
    }
    out
}

fn run_edge_checks() {
    // 2-occurrence corroboration enforcement.
    let mut d = IndexedSuffixDrafter::new(128);
    d.extend_committed(&[10, 20, 30, 99, 98, 97, 50, 10, 20, 30]);
    assert!(d.draft(3).is_empty());
    d.extend_committed(&[7, 8, 9, 60, 10, 20, 30]);
    assert_eq!(d.draft_with_match(3), Some((3, vec![7, 8, 9])));
    assert!(d.draft(0).is_empty());

    // Longest-width precedence (10 > 5 > 4 > 3).
    let p10: Vec<u32> = (100..110).collect();
    let p5: Vec<u32> = (105..110).collect();
    let mut d_long = IndexedSuffixDrafter::new(256);
    d_long.extend_committed(&p10);
    d_long.extend_committed(&[11, 12, 13, 900]);
    d_long.extend_committed(&p10);
    d_long.extend_committed(&[1, 2, 3, 901]);
    d_long.extend_committed(&p5);
    d_long.extend_committed(&[40, 41, 42, 902]);
    d_long.extend_committed(&p5);
    d_long.extend_committed(&[50, 51, 52, 903]);
    d_long.extend_committed(&p10);
    assert_eq!(d_long.draft_with_match(3), Some((10, vec![1, 2, 3])));

    // Ring wrap-around evicts stale first occurrence.
    let mut d_wrap = IndexedSuffixDrafter::new(32);
    d_wrap.extend_committed(&[10, 20, 30, 1, 2, 10, 20, 30, 3, 4]);
    for tok in 1000..1026u32 {
        d_wrap.push_committed(tok);
    }
    d_wrap.extend_committed(&[10, 20, 30]);
    assert!(d_wrap.draft(2).is_empty());

    // Repeated single token stays bounded and exact.
    let mut d_same = IndexedSuffixDrafter::new(64);
    for _ in 0..256 {
        d_same.push_committed(7);
    }
    assert_eq!(d_same.draft_with_match(4), Some((10, vec![7])));

    // Exponential backoff 2..=256 and recovery.
    let mut bo = PldBackoff::new();
    for want in [2usize, 4, 8, 16, 32, 64, 128, 256, 256] {
        bo.observe_active(2, 0, 2, 0.15);
        assert!(bo.should_draft());
        bo.observe_active(2, 0, 2, 0.15);
        assert_eq!(bo.backoff_rounds(), want);
        assert_eq!(bo.skip_remaining(), want);
        for _ in 0..want {
            assert!(!bo.should_draft());
            bo.on_skipped_round();
        }
        assert!(bo.should_draft());
    }
    bo.observe_active(4, 3, 2, 0.15);
    bo.observe_active(4, 3, 2, 0.15);
    assert_eq!(bo.backoff_rounds(), 0);
    assert!(bo.should_draft());

    // Repetition gate edges.
    assert_eq!(prompt_3gram_repetition_score(&[1, 2, 3]), 0.0);
    let novel: Vec<u32> = (0..64).collect();
    let cfg = PldConfig::default();
    assert!(!should_enable_pld_for_prompt(&novel, &cfg));
    assert!(should_enable_pld_for_prompt(&novel[..16], &cfg));
    assert!(should_enable_pld_for_prompt(&novel, &PldConfig::ungated(6)));
}

#[inline(never)]
fn run_indexed_regime(
    cap: usize,
    min_corr: usize,
    stream: &[u32],
    draft_stride: usize,
    budget: usize,
) -> usize {
    let mut bytes = 0usize;
    let live_before = LIVE.load(Relaxed);
    {
        let mut oracle = SuffixOracle::new(cap, min_corr);
        let before = BYTES.load(Relaxed);
        let mut drafter = IndexedSuffixDrafter::with_params(black_box(cap), black_box(min_corr));
        bytes += BYTES.load(Relaxed) - before;

        let mut pos = 0usize;
        while pos < stream.len() {
            let chunk = (pos + draft_stride).min(stream.len());
            let slice = &stream[pos..chunk];
            let before = BYTES.load(Relaxed);
            if chunk - pos == 1 {
                drafter.push_committed(black_box(slice[0]));
            } else {
                drafter.extend_committed(black_box(slice));
            }
            bytes += BYTES.load(Relaxed) - before;
            oracle.extend(slice);

            assert_eq!(drafter.total_committed(), oracle.total_committed);
            assert_eq!(drafter.live_len(), oracle.live.len());

            let before = BYTES.load(Relaxed);
            let actual = drafter.draft_with_match(black_box(budget));
            bytes += BYTES.load(Relaxed) - before;
            let expected = oracle.draft_with_match(budget);
            assert_eq!(actual, expected, "IndexedSuffixDrafter mismatch at pos {chunk}");

            let before = BYTES.load(Relaxed);
            let plain = drafter.draft(black_box(budget));
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(
                plain,
                expected.map(|(_, v)| v).unwrap_or_default(),
                "draft() mismatch at pos {chunk}"
            );
            black_box(plain);

            pos = chunk;
        }
    }
    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    let code = gen_code_stream(&mut rng, 900);
    let doc = gen_doc_stream(&mut rng, 700);
    let rag = gen_rag_stream(&mut rng, 850);
    let novel_base = 10_000 + (rng.next_usize(1000) as u32);
    let novel = gen_novel_stream(&mut rng, 600, novel_base);

    // IndexedSuffixDrafter across 4 regimes and both wrap-around + larger rings.
    bytes += run_indexed_regime(128, 2, &code, 3, 6);
    bytes += run_indexed_regime(512, 2, &doc, 4, 8);
    bytes += run_indexed_regime(512, 2, &rag, 5, 10);
    bytes += run_indexed_regime(256, 2, &novel, 6, 6);
    bytes += run_indexed_regime(128, 1, &code[..320], 2, 5);

    // PromptLookupDrafter, repetition scoring, and gating.
    let cfg = PldConfig::default();
    let pld = PromptLookupDrafter::new(2, 5);
    let live_before = LIVE.load(Relaxed);
    for stream in [&code, &doc, &rag, &novel] {
        let before = BYTES.load(Relaxed);
        let score = prompt_3gram_repetition_score(black_box(stream.as_slice()));
        let enabled = should_enable_pld_for_prompt(black_box(stream.as_slice()), black_box(&cfg));
        bytes += BYTES.load(Relaxed) - before;

        let expected_score = oracle_3gram_score(stream);
        assert!(
            (score - expected_score).abs() <= 1e-6,
            "3-gram score mismatch: got {score}, expected {expected_score}"
        );
        let expected_enabled = !cfg.auto_gate
            || stream.len() < cfg.min_prompt_len_for_gate
            || expected_score >= cfg.min_prompt_repetition;
        assert_eq!(enabled, expected_enabled, "gate decision mismatch");

        // Sample PromptLookupDrafter calls across prefixes of each stream.
        for end in (32..=stream.len()).step_by(48) {
            let ctx = &stream[..end];
            let budget = 2 + (end % 6);
            let before = BYTES.load(Relaxed);
            let draft = pld.draft(black_box(ctx), black_box(budget));
            bytes += BYTES.load(Relaxed) - before;
            let expected = oracle_prompt_lookup(ctx, 2, 5, budget);
            assert_eq!(draft, expected, "PromptLookupDrafter mismatch at end {end}");
            black_box(draft);
        }
    }

    // Exercise PldBackoff state transitions under simulated decode rounds.
    let mut backoff = PldBackoff::new();
    let mut expected_bo = 0usize;
    let mut expected_skip = 0usize;
    let mut w_draft = 0usize;
    let mut w_accept = 0usize;
    let mut w_rounds = 0usize;
    for _ in 0..160 {
        assert_eq!(backoff.should_draft(), expected_skip == 0);
        if expected_skip > 0 {
            backoff.on_skipped_round();
            expected_skip -= 1;
        } else {
            let drafted = 1 + rng.next_usize(6);
            let accepted = rng.next_usize(drafted + 1);
            let before = BYTES.load(Relaxed);
            backoff.observe_active(
                black_box(drafted),
                black_box(accepted),
                black_box(cfg.warmup_rounds),
                black_box(cfg.min_acceptance_rate),
            );
            bytes += BYTES.load(Relaxed) - before;

            w_draft += drafted;
            w_accept += accepted;
            w_rounds += 1;
            if w_rounds >= cfg.warmup_rounds.max(1) {
                let rate = w_accept as f32 / w_draft as f32;
                if rate < cfg.min_acceptance_rate {
                    expected_bo = if expected_bo == 0 {
                        2
                    } else {
                        expected_bo.saturating_mul(2).min(256)
                    };
                    expected_skip = expected_bo;
                } else {
                    expected_bo = 0;
                    expected_skip = 0;
                }
                w_draft = 0;
                w_accept = 0;
                w_rounds = 0;
            }
            assert_eq!(backoff.backoff_rounds(), expected_bo);
            assert_eq!(backoff.skip_remaining(), expected_skip);
        }
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    // Warm up thread-local HashMap / HashSet RandomState before measuring live bytes.
    let mut hm: HashMap<u64, u64> = HashMap::new();
    hm.insert(1, 2);
    let mut hs: HashSet<[u32; 3]> = HashSet::new();
    hs.insert([1, 2, 3]);
    black_box((hm, hs));

    run_edge_checks();
    let mut bytes = run_pass(0x51a7_c0de_1234_5678);
    bytes += run_pass(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{bytes}}}");
}
