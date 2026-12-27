//! Count requested heap bytes in `fix_repetitions` while checking exact parity
//! against an independent reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-speech/src/stt/qwen3_asr/repetition.rs"]
mod repetition;
use repetition::{THRESHOLD, fix_repetitions};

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

// Independent reference oracle: matches the exact documented specification:
// 1. Collapse any run of > threshold identical chars to a single char.
// 2. Scan left-to-right; at each position try pattern lengths k = 1..=20 in order;
//    if repeated >= threshold times, emit one copy and jump past all repeats.
fn oracle_fix_repetitions(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut stage1 = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let mut j = i + 1;
        while j < chars.len() && chars[j] == chars[i] {
            j += 1;
        }
        let run = j - i;
        if run > THRESHOLD {
            stage1.push(chars[i]);
        } else {
            stage1.extend_from_slice(&chars[i..j]);
        }
        i = j;
    }

    let n = stage1.len();
    let min_repeat_chars = THRESHOLD * 2;
    if n < min_repeat_chars {
        return stage1.into_iter().collect();
    }
    let mut stage2 = Vec::with_capacity(n);
    let mut pos = 0;
    while pos <= n - min_repeat_chars {
        let mut matched: Option<(usize, usize)> = None;
        for k in 1..=20 {
            if pos + k * THRESHOLD > n {
                break;
            }
            let mut ok = true;
            for rep in 1..THRESHOLD {
                if stage1[pos + rep * k..pos + rep * k + k] != stage1[pos..pos + k] {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut end = pos + k * THRESHOLD;
                while end + k <= n && stage1[end..end + k] == stage1[pos..pos + k] {
                    end += k;
                }
                matched = Some((k, end));
                break;
            }
        }
        if let Some((k, end)) = matched {
            stage2.extend_from_slice(&stage1[pos..pos + k]);
            pos = end;
        } else {
            stage2.push(stage1[pos]);
            pos += 1;
        }
    }
    if pos < n {
        stage2.extend_from_slice(&stage1[pos..]);
    }
    stage2.into_iter().collect()
}

fn check_case(input: &str, expected: &str) -> usize {
    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);
    let got = black_box(fix_repetitions(black_box(input)));
    let spent = BYTES.load(Relaxed) - bytes_before;
    let matches = got == expected;
    drop(got);
    let live_after = LIVE.load(Relaxed);
    assert!(
        matches,
        "output mismatch for input of {} chars",
        input.chars().count()
    );
    assert_eq!(
        live_after, live_before,
        "live heap bytes leaked: before={live_before}, after={live_after}"
    );
    spent
}

fn build_corpus(seed: u64, block_count: usize) -> Vec<(String, String)> {
    let mut rng = Rng(seed);
    let mut cases = Vec::new();

    // 1. Exact threshold boundary cases for single-char runs and patterns.
    let mut boundary_cases = vec![
        String::new(),
        "plain transcript without any repetition.".to_string(),
        format!("ok{}done", "a".repeat(20)),
        format!("ok{}done", "a".repeat(21)),
        format!("ok{}done", "a".repeat(45)),
        format!("so {}end", "ha ".repeat(19)),
        format!("so {}end", "ha ".repeat(20)),
        format!("so {}end", "ha ".repeat(27)),
        format!("{}tail {}", "嗯".repeat(30), "好的".repeat(25)),
        format!("🦀{}end", "🎵🎶".repeat(22)),
        // Pattern length 21 must NOT collapse (MAX_PATTERN == 20).
        format!("x{}y", "abcdefghijklmnopqrstu".repeat(25)),
        // Pattern length 20 repeated 20 times MUST collapse.
        format!("x{}y", "abcdefghijklmnopqrst".repeat(20)),
        // Stage-1 char collapse changes pattern seen by stage 2.
        format!("p{}q", format!("{}z", "a".repeat(21)).repeat(22)),
        // Short string below 2 * THRESHOLD.
        "abc".repeat(12),
    ];

    // 2. Deterministic mixed ASCII / CJK / emoji transcript without loops.
    let tokens = [
        "hello", " world", " café", " 你好", " 音声", " 🦀", ", ", ". ", "test", " 123",
    ];
    let mut prose = String::new();
    for _ in 0..240 {
        prose.push_str(tokens[rng.next_usize(tokens.len())]);
    }
    boundary_cases.push(prose);

    // 3. Random pattern loops of lengths 1..=20 interleaved with prose.
    let alphabet: &[char] = &['a', 'b', 'c', 'd', ' ', '嗯', '好', 'é', '🦀'];
    let mut mixed = String::new();
    for _ in 0..16 {
        let noise_len = 5 + rng.next_usize(20);
        for _ in 0..noise_len {
            mixed.push(alphabet[rng.next_usize(alphabet.len())]);
        }
        let k = 1 + rng.next_usize(20);
        let pat: String = (0..k)
            .map(|_| alphabet[rng.next_usize(alphabet.len())])
            .collect();
        let reps = 18 + rng.next_usize(8);
        for _ in 0..reps {
            mixed.push_str(&pat);
        }
    }
    boundary_cases.push(mixed);

    // 4. Many distinct repeat blocks (catches recursive O(n^2) re-allocations
    //    while staying safely below the default stack limit on older HEAD).
    let mut many_blocks = String::new();
    for idx in 0..block_count {
        let tag = ((idx as u64 ^ (seed & 0xff)) + idx as u64) % 10_000;
        let pat = format!("p{tag:04}_");
        let reps = 20 + (idx % 3);
        for _ in 0..reps {
            many_blocks.push_str(&pat);
        }
        many_blocks.push(' ');
    }
    boundary_cases.push(many_blocks);

    for input in boundary_cases {
        let expected = oracle_fix_repetitions(&input);
        cases.push((input, expected));
    }
    cases
}

fn run_pass(seed: u64, block_count: usize) -> usize {
    let cases = build_corpus(seed, block_count);
    let mut total_bytes = 0usize;
    for (input, expected) in &cases {
        total_bytes += check_case(input, expected);
    }
    total_bytes
}

fn main() {
    assert_eq!(THRESHOLD, 20, "THRESHOLD constant must stay 20");
    let mut bytes = 0usize;
    bytes += run_pass(0x1357_9bdf_2468_ace0, 200);
    bytes += run_pass(0xfedc_ba98_7654_3210, 180);
    println!("{{\"score\":{bytes}}}");
}
