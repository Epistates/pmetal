//! Count requested heap bytes in Qwen3 ASR multilingual word splitting and
//! monotonic timestamp repair against an independent reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-speech/src/stt/qwen3_asr/word_split.rs"]
mod word_split;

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

fn ref_is_kept(c: char) -> bool {
    c.is_alphanumeric() || c == '\''
}

fn ref_is_separator(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{2013}' | '\u{2014}' | '\u{2015}')
}

fn ref_is_cjk(c: char) -> bool {
    matches!(
        u32::from(c),
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x2_0000..=0x2_A6DF
            | 0x2_A700..=0x2_B73F
            | 0x2_B740..=0x2_B81F
            | 0x2_B820..=0x2_CEAF
            | 0xF900..=0xFAFF
    )
}

/// Independent reference oracle for multilingual word splitting.
fn ref_words(text: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for seg in text.split(ref_is_separator) {
        let kept_chars: Vec<(usize, char)> = seg
            .char_indices()
            .filter(|&(_, c)| ref_is_kept(c))
            .collect();
        let (Some(&(start, _)), Some(&(last_idx, last_ch))) =
            (kept_chars.first(), kept_chars.last())
        else {
            continue;
        };
        let written = &seg[start..last_idx + last_ch.len_utf8()];
        let read: String = kept_chars.iter().map(|&(_, c)| c).collect();
        if !read.chars().any(ref_is_cjk) {
            out.push((written.to_owned(), vec![read]));
            continue;
        }
        let mut run = String::new();
        for c in read.chars() {
            if ref_is_cjk(c) {
                if !run.is_empty() {
                    let s = std::mem::take(&mut run);
                    out.push((s.clone(), vec![s]));
                }
                let s = c.to_string();
                out.push((s.clone(), vec![s]));
            } else {
                run.push(c);
            }
        }
        if !run.is_empty() {
            out.push((run.clone(), vec![run]));
        }
    }
    out
}

/// Independent reference oracle for monotonic timestamp repair:
/// longest non-decreasing subsequence (earliest-ending on ties), then
/// nearest-neighbour fill for gaps of 1..=2 (left on tie) and linear
/// interpolation for gaps of 3+, truncated to `i64`.
fn ref_fix_timestamps(times: &[f64]) -> Vec<i64> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }
    let mut len = vec![1usize; n];
    let mut prev = vec![None::<usize>; n];
    for i in 1..n {
        for j in 0..i {
            if times[j] <= times[i] && len[j] + 1 > len[i] {
                len[i] = len[j] + 1;
                prev[i] = Some(j);
            }
        }
    }
    let best = *len.iter().max().unwrap();
    let mut cur = len.iter().position(|&l| l == best);
    let mut keep = vec![false; n];
    while let Some(idx) = cur {
        keep[idx] = true;
        cur = prev[idx];
    }

    let mut out = times.to_vec();
    let mut i = 0;
    while i < n {
        if keep[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !keep[j] {
            j += 1;
        }
        let left = if i > 0 { Some(out[i - 1]) } else { None };
        let right = if j < n { Some(out[j]) } else { None };
        let gap = j - i;
        for (k, val) in out[i..j].iter_mut().enumerate() {
            *val = match (left, right) {
                (Some(l), Some(r)) if gap <= 2 => {
                    if k + 1 <= gap - k {
                        l
                    } else {
                        r
                    }
                }
                (Some(l), Some(r)) => l + (r - l) / (gap + 1) as f64 * (k + 1) as f64,
                (Some(l), None) => l,
                (None, Some(r)) => r,
                (None, None) => *val,
            };
        }
        i = j;
    }
    out.into_iter().map(|t| t as i64).collect()
}

fn assert_words_eq(actual: &[word_split::Word], expected: &[(String, Vec<String>)], label: &str) {
    assert_eq!(actual.len(), expected.len(), "word count mismatch: {label}");
    for (a, (ew, ep)) in actual.iter().zip(expected.iter()) {
        assert_eq!(&a.written, ew, "written mismatch: {label}");
        assert_eq!(&a.pieces, ep, "pieces mismatch: {label}");
    }
}

fn check_static_cases() {
    assert!(word_split::is_cjk('我'));
    assert!(word_split::is_cjk('\u{3400}'));
    assert!(word_split::is_cjk('\u{20000}'));
    assert!(word_split::is_cjk('\u{F900}'));
    assert!(!word_split::is_cjk('a'));
    assert!(!word_split::is_cjk('—'));

    assert_eq!(
        word_split::extract_kept("...state-of-the-art!"),
        Some(("state-of-the-art", "stateoftheart".to_owned()))
    );
    assert_eq!(word_split::extract_kept("  ---... "), None);

    let text_cases: &[(&str, &[(&str, &str)])] = &[
        (
            "Open TurboClipboard, then run `pmetal serve` -- it's 2x faster!",
            &[
                ("Open", "Open"),
                ("TurboClipboard", "TurboClipboard"),
                ("then", "then"),
                ("run", "run"),
                ("pmetal", "pmetal"),
                ("serve", "serve"),
                ("it's", "it's"),
                ("2x", "2x"),
                ("faster", "faster"),
            ],
        ),
        ("  ... --- ", &[]),
        (
            "我用pmetal转写",
            &[
                ("我", "我"),
                ("用", "用"),
                ("pmetal", "pmetal"),
                ("转", "转"),
                ("写", "写"),
            ],
        ),
        (
            "café naïve l'école",
            &[("café", "café"), ("naïve", "naïve"), ("l'école", "l'école")],
        ),
        (
            "a state-of-the-art \"3.14\" run.",
            &[
                ("a", "a"),
                ("state-of-the-art", "stateoftheart"),
                ("3.14", "314"),
                ("run", "run"),
            ],
        ),
        (
            "Madame was right\u{2014}quite right, this\u{2013}or that\u{2015}now",
            &[
                ("Madame", "Madame"),
                ("was", "was"),
                ("right", "right"),
                ("quite", "quite"),
                ("right", "right"),
                ("this", "this"),
                ("or", "or"),
                ("that", "that"),
                ("now", "now"),
            ],
        ),
        (
            "你好，world! \u{20000}测试\u{2014}rock'n'roll.",
            &[
                ("你", "你"),
                ("好", "好"),
                ("world", "world"),
                ("\u{20000}", "\u{20000}"),
                ("测", "测"),
                ("试", "试"),
                ("rock'n'roll", "rock'n'roll"),
            ],
        ),
    ];
    for &(input, expected) in text_cases {
        let actual = word_split::words(black_box(input));
        let exp: Vec<(String, Vec<String>)> = expected
            .iter()
            .map(|&(w, p)| (w.to_owned(), vec![p.to_owned()]))
            .collect();
        assert_words_eq(&actual, &exp, input);
    }

    let time_cases: &[(&[f64], &[i64])] = &[
        (&[], &[]),
        (&[0.0, 80.0, 80.0, 160.0], &[0, 80, 80, 160]),
        (&[0.0, 80.0, 999.0, 240.0, 320.0], &[0, 80, 80, 240, 320]),
        (
            &[0.0, 80.0, 900.0, 950.0, 240.0, 320.0],
            &[0, 80, 900, 950, 950, 950],
        ),
        (
            &[0.0, 100.0, 9.0, 8.0, 7.0, 500.0, 600.0],
            &[0, 100, 200, 300, 400, 500, 600],
        ),
        (&[900.0, 0.0, 80.0, 160.0], &[0, 0, 80, 160]),
        (
            &[0.0, 80.0, 160.0, 1.0, 2.0, 3.0, 240.0, 5.0],
            &[0, 0, 1, 1, 2, 3, 240, 240],
        ),
        (&[5.0, 4.0, 3.0, 2.0, 1.0], &[5, 5, 5, 5, 5]),
        (
            &[0.0, 300.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            &[0, 0, 10, 20, 30, 40, 50],
        ),
    ];
    for &(input, expected) in time_cases {
        let actual = word_split::fix_timestamps(black_box(input));
        assert_eq!(actual, expected, "fix_timestamps mismatch: {input:?}");
    }
}

fn build_transcript(seed: u64, segments: usize) -> String {
    const TOKENS: &[&str] = &[
        "Open",
        "it's",
        "state-of-the-art",
        "\"3.14\"",
        "café",
        "naïve",
        "don't",
        "pmetal-speech",
        "我用pmetal转写",
        "你好世界",
        "语音识别模型",
        "混合ABC123测试",
        "right\u{2014}quite",
        "this\u{2013}or",
        "alpha\u{2015}beta",
        "well-known\u{2014}self-contained",
        "l'école",
        "rock'n'roll",
        "'quoted'",
        "... --- !!!",
        "GPU's",
        "2x",
        "faster!",
        "日本語",
        "\u{20000}字\u{F900}",
        "   ",
    ];
    const SEPS: &[&str] = &[" ", "  ", "\u{2014}", "\u{2013}", "\u{2015}", ", ", " "];
    let mut rng = SplitMix64(seed);
    let mut text = String::new();
    for i in 0..segments {
        if i > 0 {
            text.push_str(SEPS[rng.next_usize(SEPS.len())]);
        }
        text.push_str(TOKENS[rng.next_usize(TOKENS.len())]);
    }
    text
}

fn build_timestamps(seed: u64, len: usize, plateau_heavy: bool) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    let mut times = Vec::with_capacity(len);
    let mut cur = 0i64;
    for _ in 0..len {
        let roll = rng.next_usize(100);
        if plateau_heavy && roll < 30 {
            times.push(cur as f64);
        } else if roll < 18 {
            let stray = if (rng.next_u64() & 1) == 0 {
                cur + 80 * (10 + rng.next_usize(40) as i64)
            } else {
                (cur - 80 * (1 + rng.next_usize(12) as i64)).max(0)
            };
            times.push(stray as f64);
        } else {
            cur += 80 * (rng.next_usize(4) as i64);
            times.push(cur as f64);
        }
    }
    times
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let en_text = "The quick brown fox's state-of-the-art parser didn't stall on \"3.14\", well-known\u{2014}fast\u{2013}clean\u{2015}ready! ".repeat(6);
    let zh_text =
        "今天我们测试多语言语音识别和强制对齐，我用pmetal转写中文和English混合句子。".repeat(6);
    let mixed_text = build_transcript(seed, 80);

    let ts_main = build_timestamps(seed ^ 0x9e37_79b9, 128, false);
    let ts_plateau = build_timestamps(seed ^ 0x517c_c1b7, 96, true);
    let ts_long_gap = {
        let mut v = build_timestamps(seed ^ 0x6a09_e667, 80, false);
        for (i, slot) in v[20..30].iter_mut().enumerate() {
            *slot = (5000 - (i as i64) * 160) as f64;
        }
        v[19] = 1600.0;
        v[30] = 4800.0;
        v
    };

    let exp_en = ref_words(&en_text);
    let exp_zh = ref_words(&zh_text);
    let exp_mixed = ref_words(&mixed_text);
    let exp_ts_main = ref_fix_timestamps(&ts_main);
    let exp_ts_plateau = ref_fix_timestamps(&ts_plateau);
    let exp_ts_long_gap = ref_fix_timestamps(&ts_long_gap);

    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    for (text, expected, label) in [
        (en_text.as_str(), &exp_en, "en"),
        (zh_text.as_str(), &exp_zh, "zh"),
        (mixed_text.as_str(), &exp_mixed, "mixed"),
    ] {
        let before = BYTES.load(Relaxed);
        let actual = word_split::words(black_box(text));
        bytes += BYTES.load(Relaxed) - before;
        assert_words_eq(&actual, expected, label);
        drop(actual);
    }

    for (times, expected, label) in [
        (ts_main.as_slice(), &exp_ts_main, "ts_main"),
        (ts_plateau.as_slice(), &exp_ts_plateau, "ts_plateau"),
        (ts_long_gap.as_slice(), &exp_ts_long_gap, "ts_long_gap"),
    ] {
        let before = BYTES.load(Relaxed);
        let actual = word_split::fix_timestamps(black_box(times));
        bytes += BYTES.load(Relaxed) - before;
        assert_eq!(actual, *expected, "fix_timestamps mismatch: {label}");
        drop(actual);
    }

    let live_after = LIVE.load(Relaxed);
    assert_eq!(
        live_after, live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    check_static_cases();
    let mut bytes = run_pass(0x243f_6a88_85a3_08d3);
    bytes += run_pass(0x1319_8a2e_0370_7344);
    println!("{{\"score\":{bytes}}}");
}
