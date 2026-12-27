//! Count requested heap bytes across incremental 1..19B chunked banner,
//! thinking, answer, and footer streams with an independent reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

/// Exact 2-const shim for `crate::stream_format` (the full module depends on
/// tokenizer and tracing crates, which are unused by `infer_stream.rs`).
mod stream_format {
    pub const THINKING_LABEL: &str = "[thinking]\n";
    pub const ANSWER_LABEL: &str = "\n\n[answer]\n";
}

#[path = "../../crates/pmetal-data/src/infer_stream.rs"]
mod infer_stream;
use infer_stream::{GenerationStats, InferStream, split_reasoning, split_reasoning_streaming};
use stream_format::{ANSWER_LABEL, THINKING_LABEL};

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

/// Independent whole-buffer reference oracle matching `pmetal infer` framing.
fn oracle_parse(full: &str) -> (&str, bool, GenerationStats) {
    let mut offset = 0usize;
    let mut body_start = None;
    for raw_line in full.split_inclusive('\n') {
        if raw_line.ends_with('\n') {
            let trimmed = raw_line.trim_end();
            if trimmed == "Generating..." || trimmed == "Loading model..." {
                body_start = Some(offset + raw_line.len());
                break;
            }
        }
        offset += raw_line.len();
    }
    let Some(start) = body_start else {
        return ("", false, GenerationStats::default());
    };
    let body = &full[start..];
    let (text, complete, footer) = if let Some(after) = body.strip_prefix("---\n") {
        ("", true, after)
    } else if let Some(at) = body.find("\n---\n") {
        (body[..at].trim_end_matches('\n'), true, &body[at + 5..])
    } else {
        (body.trim_end_matches('\n'), false, "")
    };
    let mut stats = GenerationStats::default();
    let mut seconds = 0.0;
    for line in footer.lines() {
        if let Some(rest) = line.strip_prefix("Generated ") {
            stats.tokens = rest
                .split_whitespace()
                .next()
                .and_then(|w| w.parse().ok())
                .unwrap_or(0);
            seconds = rest
                .split(" in ")
                .nth(1)
                .and_then(|r| r.split('s').next())
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(0.0);
            stats.generating_seconds = seconds;
            stats.first_token_seconds = rest
                .split_once('(')
                .and_then(|(_, r)| r.split_once("s to the first token"))
                .and_then(|(s, _)| s.trim().parse::<f64>().ok());
        } else if let Some(rest) = line.strip_prefix("Decode: ") {
            if let Some(rate) = rest
                .split_whitespace()
                .next()
                .and_then(|w| w.parse::<f64>().ok())
            {
                stats.tokens_per_second = rate;
            }
        }
    }
    if stats.tokens_per_second == 0.0 && seconds > 0.0 {
        stats.tokens_per_second = stats.tokens as f64 / seconds;
    }
    (text, complete, stats)
}

/// Split `input` into valid UTF-8 chunks targeting 1..=19 bytes (or fixed size).
fn chunk_slices<'a>(input: &'a str, rng: &mut SplitMix64, fixed: Option<usize>) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let want = fixed.unwrap_or_else(|| 1 + rng.next_usize(19));
        let mut end = (pos + want).min(input.len());
        while end < input.len() && !input.is_char_boundary(end) {
            end += 1;
        }
        out.push(&input[pos..end]);
        pos = end;
    }
    out
}

fn assert_stats_eq(actual: GenerationStats, expected: GenerationStats, label: &str) {
    assert_eq!(actual.tokens, expected.tokens, "{label}: tokens mismatch");
    assert!(
        (actual.tokens_per_second - expected.tokens_per_second).abs() <= 1e-9,
        "{label}: tokens_per_second mismatch: got {}, expected {}",
        actual.tokens_per_second,
        expected.tokens_per_second
    );
    assert!(
        (actual.generating_seconds - expected.generating_seconds).abs() <= 1e-9,
        "{label}: generating_seconds mismatch: got {}, expected {}",
        actual.generating_seconds,
        expected.generating_seconds
    );
    match (actual.first_token_seconds, expected.first_token_seconds) {
        (Some(a), Some(e)) => assert!(
            (a - e).abs() <= 1e-9,
            "{label}: first_token_seconds mismatch: got {a}, expected {e}"
        ),
        (None, None) => {}
        (a, e) => panic!("{label}: first_token_seconds mismatch: got {a:?}, expected {e:?}"),
    }
}

#[inline(never)]
fn run_scenario(
    label: &str,
    full: &str,
    chunks: &[&str],
    use_default: bool,
    check_reasoning: Option<(&str, &str)>,
) -> usize {
    let (exp_text, exp_complete, exp_stats) = oracle_parse(full);
    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;
    let mut prev_emitted_len = 0usize;

    {
        let before = BYTES.load(Relaxed);
        let mut stream = if use_default {
            InferStream::default()
        } else {
            InferStream::new()
        };
        bytes += BYTES.load(Relaxed) - before;

        for &chunk in chunks {
            let before = BYTES.load(Relaxed);
            let (shown_len, shown_owned) = {
                let shown = stream.push(black_box(chunk));
                let delta = BYTES.load(Relaxed) - before;
                bytes += delta;
                assert!(
                    shown.len() >= prev_emitted_len,
                    "{label}: emitted text shrank mid-stream"
                );
                assert!(
                    exp_text.starts_with(shown),
                    "{label}: leaked non-text or wrong prefix: {shown:?}"
                );
                (shown.len(), shown.to_string())
            };
            assert_eq!(shown_owned, stream.text(), "{label}: push() != text()");
            prev_emitted_len = shown_len;
        }

        let before = BYTES.load(Relaxed);
        let finished_stats = stream.finish();
        bytes += BYTES.load(Relaxed) - before;

        assert_eq!(stream.text(), exp_text, "{label}: final text mismatch");
        assert_eq!(
            stream.is_complete(),
            exp_complete,
            "{label}: is_complete mismatch"
        );
        assert_stats_eq(finished_stats, exp_stats, label);
        assert_stats_eq(stream.stats(), exp_stats, label);

        if let Some((exp_thinking, exp_answer)) = check_reasoning {
            assert_eq!(
                split_reasoning(stream.text()),
                (Some(exp_thinking), exp_answer),
                "{label}: split_reasoning mismatch"
            );
        }
    }

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "{label}: heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn verify_reasoning_streaming_cuts() {
    let reasoning = "Step 1: factor out the common term.\nStep 2: simplify — résumé 🗼 日本語.";
    let answer = "The final answer is 42.";
    let whole = format!("{THINKING_LABEL}{reasoning}{ANSWER_LABEL}{answer}");

    // Partial opening label must yield (None, "").
    for cut in 1..THINKING_LABEL.len() {
        assert_eq!(
            split_reasoning_streaming(&whole[..cut]),
            (None, ""),
            "opening cut {cut}"
        );
    }

    // Plain answer with misleading prefix.
    assert_eq!(
        split_reasoning_streaming("[th is just text"),
        (None, "[th is just text")
    );
    assert_eq!(
        split_reasoning("just an answer"),
        (None, "just an answer")
    );

    // Every char boundary inside whole must never expose partial labels.
    let think_end = THINKING_LABEL.len() + reasoning.len();
    let ans_start = think_end + ANSWER_LABEL.len();
    for (idx, _) in whole.char_indices() {
        if idx == 0 || idx < THINKING_LABEL.len() {
            continue;
        }
        let (th, ans) = split_reasoning_streaming(&whole[..idx]);
        if idx <= think_end {
            let t = th.expect("must be inside thinking");
            assert!(reasoning.starts_with(t), "bad thinking prefix at {idx}: {t:?}");
            assert_eq!(ans, "", "answer leaked during thinking at {idx}");
        } else if idx < ans_start {
            assert_eq!(th, Some(reasoning), "thinking corrupted inside marker at {idx}");
            assert_eq!(ans, "", "answer leaked inside marker at {idx}");
        } else {
            assert_eq!(th, Some(reasoning), "thinking changed during answer at {idx}");
            assert!(answer.starts_with(ans), "bad answer prefix at {idx}: {ans:?}");
        }
    }
    assert_eq!(
        split_reasoning_streaming(&whole),
        (Some(reasoning), answer)
    );
    assert_eq!(
        split_reasoning(&format!("{THINKING_LABEL}still thinking")),
        (Some("still thinking"), "")
    );
}

fn build_long_banner(lines: usize) -> String {
    let mut s = String::new();
    s.push_str("========================================================================\n");
    for i in 0..lines {
        s.push_str(&format!("  PMetal Diagnostic Banner Line {i:03}: model=qwen3-8b dtype=bf16\n"));
    }
    s.push_str("========================================================================\n\n");
    s
}

#[inline(never)]
fn run_round(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    // 1. Long banner + Generating... + thinking/answer with Unicode + full footer.
    let thinking_1 = "Let us examine the prompt carefully.\nFirst check the constraints.\nNext verify Unicode handling: café — naïve 🗼 日本語.";
    let answer_1 = "Paris is the capital of France.\n\nIt sits along the Seine.";
    let full_1 = format!(
        "{}Generating...\n{THINKING_LABEL}{thinking_1}{ANSWER_LABEL}{answer_1}\n\n---\nModel load: 2.40s\nGenerated 128 tokens in 1.50s (0.20s to the first token)\nStopped by: EOS token\nDecode: 310 tok/s (avg=3.20ms p50=3.10ms over 127 steps)\n",
        build_long_banner(16)
    );
    let c1 = chunk_slices(&full_1, &mut rng, None);
    bytes += run_scenario("banner_thinking_full", &full_1, &c1, false, Some((thinking_1, answer_1)));

    // 2. Loading model... + dashes/blank lines + footer without Decode line (fallback rate).
    let full_2 = format!(
        "{}Loading model...\nline a --- b\n----\n--x\n\nparagraph two\n\n---\nGenerated 45 tokens in 3.00s\n",
        build_long_banner(10)
    );
    let c2 = chunk_slices(&full_2, &mut rng, None);
    bytes += run_scenario("loading_dashes_fallback", &full_2, &c2, true, None);

    // 3. Empty reply with leading newlines and immediate footer.
    let full_3a = "Generating...\n\n\n---\nGenerated 0 tokens in 0.10s\n";
    let c3a = chunk_slices(full_3a, &mut rng, Some(1));
    bytes += run_scenario("empty_leading_nl", full_3a, &c3a, false, None);

    let full_3b = "Generating...\n---\nGenerated 0 tokens in 0.05s\n";
    let c3b = chunk_slices(full_3b, &mut rng, Some(2));
    bytes += run_scenario("empty_immediate_footer", full_3b, &c3b, false, None);

    // 4. Heavy banner + streaming false-alarm footer prefixes + multi-KB body.
    let mut body_4 = String::new();
    for i in 0..40 {
        body_4.push_str(&format!(
            "Segment {i:02}: verifying incremental streaming without realloc churn.\n---not-footer\n--\n"
        ));
    }
    let full_4 = format!(
        "{}Generating...\n{body_4}\n\n---\nGenerated 512 tokens in 2.50s (0.18s to the first token)\nDecode: 224.5 tok/s\n",
        build_long_banner(32)
    );
    let c4 = chunk_slices(&full_4, &mut rng, None);
    bytes += run_scenario("heavy_banner_false_alarms", &full_4, &c4, false, None);

    // 5. Truncated stream ending with partial footer marker.
    let full_5 = "banner line\nGenerating...\nPartial response\n-";
    let c5 = chunk_slices(full_5, &mut rng, Some(3));
    bytes += run_scenario("truncated_partial_marker", full_5, &c5, false, None);

    // 6. Byte-by-byte (1B) chunking across thinking, answer, and footer.
    let thinking_6 = "Plan briefly before responding.";
    let answer_6 = "42";
    let full_6 = format!(
        "hdr\nGenerating...\n{THINKING_LABEL}{thinking_6}{ANSWER_LABEL}{answer_6}\n\n---\nGenerated 12 tokens in 0.40s (0.05s to the first token)\nDecode: 35 tok/s\n"
    );
    let c6 = chunk_slices(&full_6, &mut rng, Some(1));
    bytes += run_scenario("single_byte_chunks", &full_6, &c6, true, Some((thinking_6, answer_6)));

    // 7. Embedded second footer marker cuts at the first one.
    let full_7 = "Generating...\nItem one\n\n---\nGenerated 5 tokens in 0.25s\n---\nextra\n";
    let c7 = chunk_slices(full_7, &mut rng, Some(5));
    bytes += run_scenario("first_footer_wins", full_7, &c7, false, None);

    bytes
}

fn main() {
    verify_reasoning_streaming_cuts();

    // Two independent deterministic rounds.
    let mut bytes = run_round(0x51a7_c0de_1234_5678);
    bytes += run_round(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{bytes}}}");
}
