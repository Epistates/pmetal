//! Allocation counts for the pure-std GSM8K answer extractor and matcher.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-trainer/src/eval/gsm8k_parse.rs"]
mod gsm8k_parse;
use gsm8k_parse::{INVALID, STOP, exact_match, flexible_answer, strict_answer, truncate_at};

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

/// Independent oracle for `#### (-?[0-9.,]+)` (first match, trimmed).
fn oracle_strict(text: &str) -> String {
    let bytes = text.as_bytes();
    let needle = b"#### ";
    let mut pos = 0usize;
    while pos + needle.len() <= bytes.len() {
        if &bytes[pos..pos + needle.len()] == needle {
            let mut idx = pos + needle.len();
            let start = idx;
            if idx < bytes.len() && bytes[idx] == b'-' {
                idx += 1;
            }
            let digits_start = idx;
            while idx < bytes.len() && matches!(bytes[idx], b'0'..=b'9' | b'.' | b',') {
                idx += 1;
            }
            if idx > digits_start {
                return text[start..idx].trim().to_string();
            }
            pos += needle.len();
        } else {
            pos += 1;
        }
    }
    INVALID.to_string()
}

/// Independent oracle for `(-?[$0-9.,]{2,})|(-?[0-9]+)` (last match, trimmed).
fn oracle_flexible(text: &str) -> String {
    fn flex_char(b: u8) -> bool {
        matches!(b, b'$' | b'0'..=b'9' | b'.' | b',')
    }

    let bytes = text.as_bytes();
    let mut matches: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut alt1_end = None;
        let mut j = i;
        if bytes[j] == b'-' {
            j += 1;
        }
        let body_start = j;
        while j < bytes.len() && flex_char(bytes[j]) {
            j += 1;
        }
        if j - body_start >= 2 {
            alt1_end = Some(j);
        }

        let mut alt2_end = None;
        let mut k = i;
        if bytes[k] == b'-' {
            k += 1;
        }
        let d_start = k;
        while k < bytes.len() && bytes[k].is_ascii_digit() {
            k += 1;
        }
        if k > d_start {
            alt2_end = Some(k);
        }

        if let Some(end) = alt1_end.or(alt2_end) {
            matches.push(&text[i..end]);
            i = end;
        } else {
            i += 1;
        }
    }
    matches
        .last()
        .map_or_else(|| INVALID.to_string(), |m| m.trim().to_string())
}

/// Independent oracle following the exact 4-regex replacement sequence + lowercase.
fn oracle_normalize(text: &str) -> String {
    let step1 = text.replace(',', "");
    let step2 = step1.replace('$', "");
    let step3 = match step2.rfind("#### ") {
        Some(idx) => step2[idx + 5..].to_string(),
        None => step2,
    };
    let step4 = step3.strip_suffix('.').unwrap_or(&step3);
    step4.to_lowercase()
}

fn oracle_exact_match(pred: &str, reference: &str) -> bool {
    oracle_normalize(pred) == oracle_normalize(reference)
}

fn oracle_truncate<'a>(text: &'a str, stops: &[&str]) -> &'a str {
    let mut best = text.len();
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(at) = text.find(stop) {
            best = best.min(at);
        }
    }
    &text[..best]
}

struct Case {
    response: String,
    reference: String,
    stops: Vec<&'static str>,
}

fn build_long_cot(rng: &mut SplitMix64, steps: usize, final_ans: &str) -> String {
    let mut s = String::new();
    for i in 0..steps {
        let a = 10 + rng.next_usize(900);
        let b = 1 + rng.next_usize(50);
        let c = a + b * (i + 1);
        s.push_str(&format!(
            "Step {i}: José counted ${a},{b:02} items café naïve <<{a}+{b}={c}>>{c}.\n"
        ));
    }
    s.push_str(&format!("Therefore, the final value is {final_ans}.\n"));
    s
}

fn build_corpus(seed: u64) -> Vec<Case> {
    let mut rng = SplitMix64(seed);
    let mut cases = Vec::new();

    let fixed: &[(&str, &str, &[&'static str])] = &[
        (
            "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 72\n\nQuestion: next",
            "Natalia sold 48/2 = 24.\n#### 72",
            &STOP,
        ),
        (
            "#### -1,200.50 apples</s>trailing",
            "work\n#### -$1,200.50.",
            &STOP,
        ),
        ("#### 5\n#### 6<|im_end|>ignored", "#### 5", &STOP),
        ("#### 5\n#### 6", "first#### 6", &STOP),
        ("The answer is $18.", "#### 18", &STOP),
        ("it costs -3 and then 7", "#### 7", &STOP),
        ("total: 7", "#### 7", &STOP),
        ("no digits here, only words.", "#### 1200", &STOP),
        ("", "#### 0", &STOP),
        ("#### many", "#### 42", &STOP),
        ("#### -x then #### 99", "#### 99", &STOP),
        ("#### ", "#### 1", &STOP),
        ("1200.", "#### 1,200", &STOP),
        ("1200..", "#### 1200.", &STOP),
        ("72.\n", "#### 72", &STOP),
        ("72.,$", "#### 72", &STOP),
        ("##,## 72", "#### 72", &STOP),
        ("##$## 99", "#### 99", &STOP),
        ("a#### b#### 72.", "#### 72", &STOP),
        ("12.5", "#### 125", &STOP),
        ("Yes", "#### yes", &STOP),
        ("İSTANBUL", "#### i\u{0307}stanbul", &STOP),
        ("STRASSE ß café", "#### strasse ß CAFÉ", &STOP),
        ("wait...", "#### ...", &STOP),
        ("a-12.34$b", "#### -12.34", &STOP),
        ("--12", "#### -12", &STOP),
        ("-5", "#### -5", &STOP),
        ("-.", "#### -.", &STOP),
        ("-$", "#### -$", &STOP),
        ("1-23", "#### -23", &STOP),
        ("-7.a", "#### -7.", &STOP),
        ("7-.", "#### 7", &STOP),
        ("Question:", "#### 0", &STOP),
        ("no stop here 🦀 世界", "#### 0", &STOP),
        ("a</s>b<|im_end|>c", "#### a", &["", "</s>", "<|im_end|>"]),
        (
            "prefix αβγ 1,234.50 suffix",
            "#### 1234.50",
            &["", "Question:"],
        ),
        ("The answer is 72..", "#### 72..", &STOP),
        ("cost is $3,456,789.01 total", "#### 3456789.01", &STOP),
    ];

    for &(resp, reference, stops) in fixed {
        cases.push(Case {
            response: resp.to_string(),
            reference: reference.to_string(),
            stops: stops.to_vec(),
        });
    }

    // Long chain-of-thought responses with varying marker placement and stops.
    for i in 0..48 {
        let steps = 8 + rng.next_usize(32);
        let value = match i % 6 {
            0 => format!("{}", 100 + rng.next_usize(99999)),
            1 => format!(
                "-{},{:03}.{:02}",
                1 + rng.next_usize(99),
                rng.next_usize(1000),
                rng.next_usize(100)
            ),
            2 => format!("${},{:03}", 1 + rng.next_usize(500), rng.next_usize(1000)),
            3 => format!("{}.", rng.next_usize(5000)),
            4 => "forty-two".to_string(),
            _ => format!("{}</s>extra #### 999", 10 + rng.next_usize(800)),
        };
        let mut resp = build_long_cot(&mut rng, steps, &value);
        if i % 3 == 0 {
            resp.push_str(&format!("#### {value}\n\nQuestion: another one\n"));
        } else if i % 3 == 1 {
            resp.push_str(&format!("#### not-a-number\n#### {value}<|im_end|>"));
        }
        let ref_steps = 4 + rng.next_usize(6);
        let reference = format!(
            "{}#### {value}",
            build_long_cot(&mut rng, ref_steps, &value)
        );
        cases.push(Case {
            response: resp,
            reference,
            stops: STOP.to_vec(),
        });
    }

    cases
}

#[inline(never)]
fn run_round(seed: u64) -> usize {
    let cases = build_corpus(seed);

    // Precompute expected outputs outside the measured region.
    let mut expected = Vec::with_capacity(cases.len());
    for case in &cases {
        let trunc = oracle_truncate(&case.response, &case.stops);
        let s_ans = oracle_strict(trunc);
        let f_ans = oracle_flexible(trunc);
        let s_em = oracle_exact_match(&s_ans, &case.reference);
        let f_em = oracle_exact_match(&f_ans, &case.reference);
        let raw_em = oracle_exact_match(trunc, &case.reference);
        expected.push((trunc, s_ans, f_ans, s_em, f_em, raw_em));
    }

    let mut actual = Vec::with_capacity(cases.len());
    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);

    for case in &cases {
        let trunc = truncate_at(black_box(&case.response), black_box(&case.stops));
        let s_ans = black_box(strict_answer(black_box(trunc)));
        let f_ans = black_box(flexible_answer(black_box(trunc)));
        let s_em = black_box(exact_match(black_box(&s_ans), black_box(&case.reference)));
        let f_em = black_box(exact_match(black_box(&f_ans), black_box(&case.reference)));
        let raw_em = black_box(exact_match(black_box(trunc), black_box(&case.reference)));
        actual.push((trunc, s_ans, f_ans, s_em, f_em, raw_em));
    }

    let score = BYTES.load(Relaxed) - bytes_before;
    assert_eq!(black_box(&actual), &expected);
    actual.clear();
    assert!(
        LIVE.load(Relaxed) <= live_before,
        "heap leak detected: before={live_before}, after={}",
        LIVE.load(Relaxed)
    );
    score
}

fn main() {
    let mut score = run_round(0x9e37_79b9_7f4a_7c15);
    score += run_round(0x2545_f491_4f6c_dd1d);
    println!("{{\"score\":{score}}}");
}
