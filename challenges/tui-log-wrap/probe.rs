//! Allocation counts for the pure-std TUI log buffer and line wrapper.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal/src/tui/widgets/log_wrap.rs"]
mod log_wrap;

use log_wrap::{LogBuffer, char_display_width, wrap};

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

fn oracle_width(c: char) -> usize {
    let cp = c as u32;
    if cp == 0 || cp < 0x20 || (0x7F..=0x9F).contains(&cp) {
        return 0;
    }
    if cp < 0x7F {
        return 1;
    }
    if matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0x20D0..=0x20FF
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xFEFF
    ) {
        return 0;
    }
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F900..=0x1F9FF
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
    ) {
        return 2;
    }
    1
}

fn oracle_wrap(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return vec![String::new()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cols = 0;
    for ch in text.chars() {
        let w = oracle_width(ch);
        if cols + w > width && !cur.is_empty() {
            out.push(cur);
            cur = String::new();
            cols = 0;
        }
        cur.push(ch);
        cols += w;
    }
    out.push(cur);
    out
}

fn oracle_rows(
    entries: &[(String, bool)],
    width: usize,
    height: usize,
    back: usize,
) -> Vec<(String, bool)> {
    let mut all = Vec::new();
    for (text, stderr) in entries {
        for row in oracle_wrap(text, width) {
            all.push((row, *stderr));
        }
    }
    let clamped = back.min(all.len().saturating_sub(height));
    let end = all.len().saturating_sub(clamped);
    let start = end.saturating_sub(height);
    all[start..end].to_vec()
}

fn run_round(round: usize, wrap_width: usize, large_lines: usize) -> usize {
    let samples: Vec<(&str, bool)> = vec![
        ("", false),
        ("short ascii line", false),
        ("error: something went wrong", true),
        ("abcdefghij0123456789", false),
        ("日本語日本語", false),
        ("混在ABC日本語123テスト", true),
        ("ＡＢＣＤＥＦ", false),
        ("한글테스트ログ", false),
        ("crab 🦀 rocket 🚀 ok", false),
        ("combining e\u{0301}a\u{0300} done", false),
        ("ctrl\x00bell\x07esc\x1b[31mred\x1b[0m", true),
        (
            "step=42 loss=0.1234 lr=1.5e-4 tok/s=987.6 mem=12.4GB",
            false,
        ),
    ];

    // Precompute expected wrap outputs.
    let wrap_widths = [0usize, 1, 3, 5, 6, 10, 17, 40];
    let mut expected_wraps: Vec<Vec<String>> =
        Vec::with_capacity(samples.len() * wrap_widths.len());
    for &(line, _) in &samples {
        for &w in &wrap_widths {
            expected_wraps.push(oracle_wrap(line, w));
        }
    }

    // Build expected entries for scroll-back + live push test.
    let mut history: Vec<(String, bool)> = Vec::new();
    for i in 0..40 {
        let (base, stderr) = samples[i % samples.len()];
        history.push((format!("[r{round}:{i}] {base}"), stderr));
    }
    let scroll_initial = oracle_rows(&history, wrap_width, 8, 5);
    let mut live_added = 0usize;
    let mut after_push = history.clone();
    for j in 0..10 {
        let text = format!(
            "live-{round}-{j} 日本語 payload {}",
            "x".repeat(wrap_width + 5)
        );
        let stderr = j % 2 == 1;
        live_added += oracle_wrap(&text, wrap_width).len();
        after_push.push((text, stderr));
    }
    let scroll_anchored = oracle_rows(&after_push, wrap_width, 8, 5 + live_added);
    let follow_view = oracle_rows(&after_push, wrap_width, 8, 0);
    let clamped_top = oracle_rows(&after_push, wrap_width, 8, 10_000);
    let clamped_down_one = oracle_rows(
        &after_push,
        wrap_width,
        8,
        clamped_top_back(&after_push, wrap_width, 8).saturating_sub(1),
    );

    // Large log tail slicing lines prepared outside the timed/counted region.
    let mut large: Vec<(String, bool)> = Vec::with_capacity(large_lines);
    for i in 0..large_lines {
        let payload = if i % 7 == 0 {
            format!("line={i:05} 日本語 {}", "あ".repeat(90))
        } else {
            format!("line={i:05} {}", "k".repeat(240 + (i % 19)))
        };
        large.push((payload, i % 5 == 0));
    }
    let large_expected_1 = oracle_rows(&large[large_lines - 12..], 40 + round * 3, 12, 0);
    let large_expected_2 = oracle_rows(&large[large_lines - 12..], 53 + round * 3, 12, 7);
    let expected_tail: Vec<&str> = large[large_lines - 10..]
        .iter()
        .map(|(t, _)| t.as_str())
        .collect();

    // Check char_display_width directly against oracle first (no heap).
    for ch in [
        '\0', '\x1b', ' ', 'A', 'é', '\u{0301}', '日', '本', '語', 'Ａ', '한', '🦀', '🚀',
    ] {
        assert_eq!(
            char_display_width(ch),
            oracle_width(ch),
            "width mismatch for {ch:?}"
        );
    }

    let mut got_wraps: Vec<Vec<String>> = Vec::with_capacity(expected_wraps.len());

    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);
    let (
        got_scroll_initial,
        got_scroll_anchored,
        got_follow,
        got_top,
        got_down_one,
        got_large_1,
        got_large_2,
        got_tail_ok,
        got_cap_ok,
    ) = {
        for &(line, _) in &samples {
            for &w in &wrap_widths {
                got_wraps.push(black_box(wrap(black_box(line), black_box(w))));
            }
        }

        // Scroll-back + live push anchoring.
        let mut buf = LogBuffer::new(100);
        buf.set_width(wrap_width);
        for (t, err) in &history {
            buf.push(black_box(t.as_str()), black_box(*err));
        }
        buf.scroll_up(5);
        let got_scroll_initial = black_box(buf.rows_for(wrap_width, 8));
        for j in 0..10 {
            let text = format!(
                "live-{round}-{j} 日本語 payload {}",
                "x".repeat(wrap_width + 5)
            );
            buf.push(black_box(text), black_box(j % 2 == 1));
        }
        let got_scroll_anchored = black_box(buf.rows_for(wrap_width, 8));
        buf.follow();
        assert!(buf.is_following());
        let got_follow = black_box(buf.rows_for(wrap_width, 8));
        buf.scroll_up(10_000);
        assert!(buf.is_scrolled_back());
        let got_top = black_box(buf.rows_for(wrap_width, 8));
        buf.scroll_down(1);
        let got_down_one = black_box(buf.rows_for(wrap_width, 8));
        buf.clear();
        assert!(buf.is_empty());

        // Cap eviction.
        let mut capped = LogBuffer::new(3);
        for i in 0..6 {
            capped.push(format!("c{i}"), false);
        }
        let got_cap_ok = capped.len() == 3
            && capped.dropped() == 3
            && capped.tail_text(10) == ["c3", "c4", "c5"]
            && capped.lines().count() == 3;

        // Large-log tail slicing (must stay bounded, never wrap all lines).
        let mut big = LogBuffer::new(large_lines + 16);
        for (t, err) in &large {
            big.push(black_box(t.as_str()), black_box(*err));
        }
        let got_large_1 = black_box(big.rows_for(40 + round * 3, 12));
        big.scroll_up(7);
        let got_large_2 = black_box(big.rows_for(53 + round * 3, 12));
        let tail = big.tail_text(10);
        let got_tail_ok = tail == expected_tail;
        (
            got_scroll_initial,
            got_scroll_anchored,
            got_follow,
            got_top,
            got_down_one,
            got_large_1,
            got_large_2,
            got_tail_ok,
            got_cap_ok,
        )
    };
    let score = BYTES.load(Relaxed) - start;

    assert_eq!(got_wraps, expected_wraps, "wrap mismatch in round {round}");
    assert_eq!(
        got_scroll_initial, scroll_initial,
        "scroll initial mismatch"
    );
    assert_eq!(
        got_scroll_anchored, scroll_anchored,
        "scroll anchored mismatch"
    );
    assert_eq!(got_follow, follow_view, "follow mismatch");
    assert_eq!(got_top, clamped_top, "clamped top mismatch");
    assert_eq!(got_down_one, clamped_down_one, "scroll down mismatch");
    assert_eq!(got_large_1, large_expected_1, "large view 1 mismatch");
    assert_eq!(got_large_2, large_expected_2, "large view 2 mismatch");
    assert!(got_tail_ok, "large tail_text mismatch");
    assert!(got_cap_ok, "cap eviction mismatch");

    got_wraps.clear();
    drop(got_scroll_initial);
    drop(got_scroll_anchored);
    drop(got_follow);
    drop(got_top);
    drop(got_down_one);
    drop(got_large_1);
    drop(got_large_2);
    assert_eq!(before, LIVE.load(Relaxed), "heap leak detected");
    score
}

fn clamped_top_back(entries: &[(String, bool)], width: usize, height: usize) -> usize {
    let mut total = 0usize;
    for (text, _) in entries {
        total += oracle_wrap(text, width).len();
    }
    total.saturating_sub(height)
}

fn main() {
    let mut score = 0usize;
    score += run_round(0, 12, 5_000);
    score += run_round(1, 17, 5_000);
    println!("{{\"score\":{score}}}");
}
