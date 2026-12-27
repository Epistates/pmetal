//! Allocation counts for the exact decoder used by the production supervisor.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-supervisor/src/log/stream.rs"]
mod stream;
use stream::{LineAssembler, Utf8Stream};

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

// Compute the lines independently, with the full source available.
fn reference(bytes: &[u8], cap: usize) -> Vec<String> {
    bytes
        .split_inclusive(|&b| b == b'\n')
        .map(|row| {
            let line = row.strip_suffix(b"\n").unwrap_or(row);
            let kept = &line[..line.len().min(cap)];
            let mut text =
                String::from_utf8_lossy(kept.strip_suffix(b"\r").unwrap_or(kept)).into_owned();
            if line.len() > cap {
                text += &format!(" … [{} more bytes dropped]", line.len() - cap);
            }
            text
        })
        .collect()
}

fn replay(bytes: &[u8], cap: usize, chunk: usize) -> usize {
    let expected = reference(bytes, cap);
    let mut actual = Vec::with_capacity(expected.len());
    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);
    {
        let mut lines = LineAssembler::new(black_box(cap));
        for piece in bytes.chunks(chunk) {
            lines.feed(black_box(piece), |line| actual.push(line));
        }
        lines.finish(|line| actual.push(line));
        lines.finish(|_| panic!("duplicate final line"));
    }
    let score = BYTES.load(Relaxed) - start;
    assert_eq!(black_box(&actual), &expected);
    actual.clear();
    assert_eq!(before, LIVE.load(Relaxed));
    score
}

fn decode(bytes: &[u8], chunk: usize) -> usize {
    // End every fixture with ASCII so there is no incomplete suffix at EOF.
    let expected = String::from_utf8_lossy(bytes);
    let mut actual = String::with_capacity(expected.len());
    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);
    {
        let mut decoder = Utf8Stream::default();
        for piece in bytes.chunks(chunk) {
            actual.push_str(&black_box(decoder.push(black_box(piece))));
        }
    }
    let score = BYTES.load(Relaxed) - start;
    assert_eq!(actual, expected);
    assert_eq!(before, LIVE.load(Relaxed));
    score
}

fn main() {
    let mut decoder = Utf8Stream::default();
    assert_eq!(decoder.push(b"a\xf0\x9f"), "a");
    assert_eq!(decoder.push(b""), "");
    assert_eq!(decoder.push(b"\xa6\x80b"), "🦀b");
    assert_eq!(decoder.push(b"\xe2"), "");
    assert_eq!(decoder.push(b"!"), "�!");
    let mut lines = LineAssembler::new(8);
    let mut emitted = Vec::new();
    lines.feed(b"first\r", |line| emitted.push(line));
    assert!(emitted.is_empty());
    lines.feed(b"\n\nnext", |line| emitted.push(line));
    assert_eq!(emitted, ["first", ""]);
    lines.finish(|line| emitted.push(line));
    assert_eq!(emitted, ["first", "", "next"]);
    let mut score = 0;
    let mut bytes = Vec::new();
    for i in 0..129 {
        bytes.extend_from_slice(format!("step={i} café 🦀 世界\r\n\n").as_bytes());
        bytes.extend_from_slice(&[0xff, 0xe2, 0x82, b'!', b'\n', i as u8]);
    }
    bytes.extend_from_slice(b"last line");
    for chunk in [1, 3, 17, 128, 4096] {
        score += decode(&bytes, chunk);
        for cap in [0, 13, 19, 16384] {
            score += replay(&bytes, cap, chunk);
        }
    }
    let long = vec![b'x'; 1 << 20];
    let cost = replay(&long, 16384, 257);
    assert!(
        cost < long.len(),
        "a truncated line must not buffer the entire input"
    );
    score += cost;
    println!("{{\"score\":{score}}}");
}
