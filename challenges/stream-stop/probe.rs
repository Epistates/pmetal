//! Count requested heap bytes while filtering already decoded, owned deltas.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-serve/src/stop.rs"]
mod stop;
use stop::StopFilter;

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

// On revisions predating the owned entry point, replay the assembler's old call.
// Rust prefers the inherent method when present.
#[allow(dead_code)]
trait Legacy {
    fn push_owned(&mut self, text: String) -> String;
}
impl Legacy for StopFilter {
    fn push_owned(&mut self, text: String) -> String {
        self.push(&text)
    }
}

// Independent oracle: visit every possible start in order, longest first.
fn visible<'a>(text: &'a str, stops: &'a [String], eof: bool) -> (&'a str, Option<&'a str>) {
    for (i, _) in text.char_indices() {
        for stop in stops {
            let tail = &text[i..];
            if tail.starts_with(stop) {
                return (&text[..i], Some(stop));
            }
            if !eof && stop.starts_with(tail) {
                return (&text[..i], None);
            }
        }
    }
    (text, None)
}

fn replay(patterns: &[&str], pieces: &[&str]) -> usize {
    let mut stops: Vec<_> = patterns.iter().map(|s| s.to_string()).collect();
    let mut filter = StopFilter::new(&stops);
    stops.retain(|s| !s.is_empty());
    stops.sort_by_key(|s| std::cmp::Reverse(s.len()));
    let mut input = String::new();
    let mut output = String::new();
    let mut bytes = 0;
    for piece in pieces.iter().copied().map(Some).chain([None, None]) {
        let owned = piece.map(String::from);
        input.push_str(piece.unwrap_or_default());
        let before = BYTES.load(Relaxed);
        let delta = match owned {
            Some(text) => filter.push_owned(text),
            None => filter.finish(),
        };
        bytes += BYTES.load(Relaxed) - before;
        output.push_str(&delta);
        let (expected, matched) = visible(&input, &stops, piece.is_none());
        assert_eq!(output, expected);
        assert_eq!(filter.matched(), matched);
        assert_eq!(filter.stopped(), matched.is_some());
    }
    bytes
}

fn main() {
    let prose = ["The", " model", " returns", " café", " 🦀", ".\n"].repeat(48);
    let mut bytes = replay(&[], &prose);
    bytes += replay(&["<|end|>", "\nUser:", "世界"], &prose);
    bytes += replay(
        &["END", "ENDING", ""],
        &["a E", "N", "D", "I", "NG!", "more"],
    );
    bytes += replay(&["END", "ENDING"], &["END", "I"]);
    bytes += replay(&["abcde", "bc"], &["a", "bc", "d", "x"]);
    bytes += replay(&["世界"], &["你世", "界!", ""]);
    bytes += replay(&["<stop>"], &["a <", "sto", "x", " <st"].repeat(32));
    println!("{{\"score\":{bytes}}}");
}
