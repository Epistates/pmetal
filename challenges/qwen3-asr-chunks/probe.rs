//! Count requested heap bytes in Qwen3 ASR chunking with an independent
//! exact-window oracle (including NaN/Inf and extreme spike cancellation checks).
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::ops::Range;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-speech/src/stt/qwen3_asr/chunks.rs"]
mod chunks;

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

/// Independent reference oracle for quietest sample: sums each window from
/// scratch with explicit non-finite count so subtraction cancellation and
/// NaN/Inf poisoning are impossible.
fn ref_quietest(audio: &[f32], range: Range<usize>, rate: usize) -> Option<usize> {
    let window = ((0.1 * rate as f64) as usize).max(4);
    if range.len() <= window {
        return None;
    }
    let samples = &audio[range.clone()];
    let mut best_key = (usize::MAX, f64::INFINITY);
    let mut best_at = 0usize;
    for start in 0..=samples.len() - window {
        let mut nf = 0usize;
        let mut sum = 0.0f64;
        for &s in &samples[start..start + window] {
            let a = f64::from(s).abs();
            if a.is_finite() {
                sum += a;
            } else {
                nf += 1;
            }
        }
        let key = (nf, sum);
        if key < best_key {
            best_key = key;
            best_at = start;
        }
    }
    let mut inner = 0usize;
    let mut inner_key = (true, f64::INFINITY);
    for (i, &s) in samples[best_at..best_at + window].iter().enumerate() {
        let a = f64::from(s).abs();
        let key = if a.is_finite() {
            (false, a)
        } else {
            (true, f64::INFINITY)
        };
        if key < inner_key {
            inner_key = key;
            inner = i;
        }
    }
    Some(range.start + best_at + inner)
}

fn ref_split(audio: &[f32], rate: usize, max_seconds: f64) -> Vec<Range<usize>> {
    let total = audio.len();
    if total as f64 / rate as f64 <= max_seconds {
        return vec![0..total];
    }
    let max_len = (max_seconds * rate as f64) as usize;
    let expand = (5.0 * rate as f64) as usize;
    let mut out = Vec::new();
    let mut start = 0;
    while total - start > max_len {
        let cut = start + max_len;
        let left = start.max(cut.saturating_sub(expand));
        let right = total.min(cut);
        let boundary = ref_quietest(audio, left..right, rate)
            .unwrap_or(cut)
            .max(start + 1)
            .min(total);
        out.push(start..boundary);
        start = boundary;
    }
    out.push(start..total);
    out
}

fn ref_unspaced(c: char) -> bool {
    matches!(
        u32::from(c),
        0x3000..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
            | 0x2_0000..=0x2_FA1F
    )
}

fn ref_join(texts: &[String]) -> String {
    let mut out = String::new();
    for raw in texts {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if let (Some(a), Some(b)) = (out.chars().last(), t.chars().next())
            && !ref_unspaced(a)
            && !ref_unspaced(b)
        {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

fn ref_merge_languages(languages: &[Option<String>]) -> Option<String> {
    let mut merged: Vec<&str> = Vec::new();
    for lang in languages.iter().flatten() {
        let l = lang.trim();
        if !l.is_empty() && merged.last() != Some(&l) {
            merged.push(l);
        }
    }
    if merged.is_empty() {
        None
    } else {
        Some(merged.join(","))
    }
}

/// Build dyadic-rational audio so window sums are bit-exact in f64 regardless
/// of summation order.
fn make_audio(seed: u64, len: usize, quiet_pos: &[usize]) -> Vec<f32> {
    let mut rng = SplitMix64(seed);
    let mut audio = Vec::with_capacity(len);
    for i in 0..len {
        let amp = (32 + rng.next_usize(960)) as f32 / 1024.0;
        let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let mut s = sign * amp;
        // Inject a smooth dip around quiet markers so window choice is clear.
        for &qp in quiet_pos {
            let d = i.abs_diff(qp);
            if d < 120 {
                s = if d == 0 {
                    0.0
                } else {
                    sign * (d as f32 / 1024.0) * 0.25
                };
            }
        }
        audio.push(s);
    }
    audio
}

#[inline(never)]
fn check_numerical_hazards() {
    // 1. 1e10 spike leaving the sliding window must not cause catastrophic cancellation.
    let mut spike = vec![0.5f32; 400];
    spike[10] = 1e10;
    spike[320..360].fill(0.1);
    spike[337] = 0.05;
    let expected = ref_quietest(&spike, 0..spike.len(), 400);
    assert_eq!(expected, Some(337));
    let actual = chunks::quietest(black_box(&spike), black_box(0..spike.len()), black_box(400));
    assert_eq!(
        actual, expected,
        "quietest failed 1e10 spike cancellation check"
    );

    // 2. NaN and Inf inside earlier windows must not poison running loudness.
    let mut non_finite = vec![0.5f32; 400];
    non_finite[0] = f32::NAN;
    non_finite[5] = f32::INFINITY;
    non_finite[8] = f32::NEG_INFINITY;
    non_finite[280..320].fill(0.0);
    let expected_nf = ref_quietest(&non_finite, 0..non_finite.len(), 400);
    let actual_nf = chunks::quietest(
        black_box(&non_finite),
        black_box(0..non_finite.len()),
        black_box(400),
    );
    assert_eq!(
        actual_nf, expected_nf,
        "quietest failed NaN/Inf poisoning check"
    );

    // 3. Normalized replaces non-finite with 0.0 and scales finite peaks into [-1, 1].
    let raw = [2.0f32, -4.0, f32::NAN, f32::INFINITY, -f32::INFINITY, 0.5];
    let norm = chunks::normalized(black_box(&raw));
    assert_eq!(&*norm, &[0.5, -1.0, 0.0, 0.0, 0.0, 0.125]);

    // 4. Short range returns None.
    assert_eq!(chunks::quietest(&[0.1; 40], 0..40, 400), None);
}

#[inline(never)]
fn run_pass(seed: u64, rate: usize) -> usize {
    let mut bytes = 0usize;
    let total = 24 * rate; // 24 seconds at `rate` Hz, split with max_seconds=10.0 -> 3 chunks
    let quiet_marks = [7 * rate + 313, 15 * rate + 617];
    let audio = make_audio(seed, total, &quiet_marks);
    let q_len = 2 * rate;
    let q_audio = make_audio(seed ^ 0xa5a5_5a5a, q_len, &[q_len / 2 + 17]);
    let hi_rate = 16_000usize;
    let hi_len = 5 * hi_rate;
    let mut hi_audio = vec![0.5f32; hi_len];
    let valley = (seed as usize % (hi_len - 4_000)) + 2_000;
    hi_audio[valley..valley + 1_600].fill(0.0625);
    let inner = (seed.rotate_left(13) as usize) % 1_600;
    hi_audio[valley + inner] = 0.0;
    let mut loud = audio[..512].to_vec();
    loud[123] = 4.0;
    let parts: Vec<String> = [
        "First sentence.",
        "  Second part  ",
        "",
        "你好。",
        "世界",
        "pmetal",
        "很快",
        "done",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let langs: Vec<Option<String>> = [
        Some("English"),
        Some("English"),
        None,
        Some("  Chinese "),
        Some(""),
        Some("Chinese"),
        Some("Japanese"),
    ]
    .iter()
    .map(|o| o.map(str::to_string))
    .collect();
    let exp_chunks = ref_split(&audio, rate, 10.0);
    let exp_q = ref_quietest(&q_audio, 0..q_len, rate);
    let exp_joined = ref_join(&parts);
    let exp_merged = ref_merge_languages(&langs);

    assert!(chunks::MAX_TIMED_CHUNK_SECONDS < chunks::MAX_CHUNK_SECONDS);

    // Measure live-byte delta strictly across chunker calls (all oracle inputs/outputs live outside).
    let live_before = LIVE.load(Relaxed);

    // split()
    let before = BYTES.load(Relaxed);
    let got_chunks = chunks::split(black_box(&audio), black_box(rate), black_box(10.0));
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(got_chunks, exp_chunks, "split ranges mismatch");
    drop(got_chunks);

    // Standalone quietest() on a smaller window (fast for brute-force reference oracle).
    let before = BYTES.load(Relaxed);
    let got_q = chunks::quietest(black_box(&q_audio), black_box(0..q_len), black_box(rate));
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(got_q, exp_q);

    // High-rate quietest (16 kHz * 5s search window = 80,000 samples, window=1,600).
    let before = BYTES.load(Relaxed);
    let got_hi = chunks::quietest(black_box(&hi_audio), black_box(0..hi_len), black_box(hi_rate));
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(got_hi, Some(valley + inner), "high-rate quietest mismatch");

    // chunk_samples() padding and unpadded.
    let before = BYTES.load(Relaxed);
    let padded = chunks::chunk_samples(black_box(&audio), black_box(0..10), black_box(rate), true);
    bytes += BYTES.load(Relaxed) - before;
    let min_len = (0.5 * rate as f64) as usize;
    assert_eq!(padded.len(), min_len);
    assert_eq!(&padded[..10], &audio[..10]);
    assert!(padded[10..].iter().all(|&s| s == 0.0));
    drop(padded);

    // normalized() both borrowed (in-range) and owned (peak > 1).
    let before = BYTES.load(Relaxed);
    let borrowed = chunks::normalized(black_box(&audio));
    bytes += BYTES.load(Relaxed) - before;
    assert!(matches!(borrowed, std::borrow::Cow::Borrowed(_)));

    let before = BYTES.load(Relaxed);
    let owned = chunks::normalized(black_box(&loud));
    bytes += BYTES.load(Relaxed) - before;
    assert!(owned.iter().zip(loud.iter()).all(|(&a, &b)| a == (b / 4.0).clamp(-1.0, 1.0)));
    drop(owned);

    // join() and merge_languages()
    let before = BYTES.load(Relaxed);
    let joined = chunks::join(black_box(&parts));
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(joined, exp_joined);
    drop(joined);

    let before = BYTES.load(Relaxed);
    let merged = chunks::merge_languages(black_box(&langs));
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(merged, exp_merged);
    drop(merged);

    // mean_level() exact sanity check.
    let mean = chunks::mean_level(black_box(&[0.5, -0.5, 1.0, 0.0]));
    assert!((mean - 0.5).abs() < 1e-12);
    assert_eq!(chunks::mean_level(&[]), 0.0);

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    check_numerical_hazards();
    // Two independent passes with different seeds and sample rates.
    let mut bytes = run_pass(0x243f_6a88_85a3_08d3, 200);
    bytes += run_pass(0x1319_8a2e_0370_7344, 320);
    println!("{{\"score\":{bytes}}}");
}
