//! Stop sequences, matched in the text.
//!
//! A stop sequence is a string, not a run of tokens: `END` can arrive as
//! ` E` then `ND`, or inside a token that goes on past it (` ENDING`). The
//! text before the match belongs to the reply however the tokens fell, and the
//! match and everything after it do not. [`StopFilter`] sees the reply's text
//! as it is decoded and passes on what is safe to show: the text up to the
//! first stop sequence, holding back the tail that could still grow into one.

const INLINE_CAP: usize = 24;

#[derive(Debug, Clone)]
enum Held {
    Inline { buf: [u8; INLINE_CAP], len: u8 },
    Heap(String),
}

impl Default for Held {
    fn default() -> Self {
        Self::Inline {
            buf: [0u8; INLINE_CAP],
            len: 0,
        }
    }
}

impl Held {
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(s) => s.len(),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                std::str::from_utf8(&buf[..usize::from(*len)]).expect("valid UTF-8 tail")
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(s) => s.clear(),
        }
    }

    fn set_inline(&mut self, tail: &str) {
        let mut buf = [0u8; INLINE_CAP];
        buf[..tail.len()].copy_from_slice(tail.as_bytes());
        *self = Self::Inline {
            buf,
            len: tail.len() as u8,
        };
    }

    fn set_from_owned(&mut self, text: String) {
        if text.len() <= INLINE_CAP {
            self.set_inline(&text);
        } else {
            *self = Self::Heap(text);
        }
    }

    fn take_heap(&mut self) -> String {
        match std::mem::take(self) {
            Self::Heap(s) => s,
            Self::Inline { buf, len } => {
                let n = usize::from(len);
                if n == 0 {
                    String::new()
                } else {
                    std::str::from_utf8(&buf[..n])
                        .expect("valid UTF-8 tail")
                        .to_owned()
                }
            }
        }
    }
}

/// Cuts a stream of text at the first of a set of stop sequences.
#[derive(Debug, Clone)]
pub struct StopFilter {
    stops: Vec<String>,
    /// The longest stop sequence's length in bytes.
    longest: usize,
    /// Text received and not yet released: it could be the start of a stop
    /// sequence. Short tails live inline to avoid per-chunk heap allocations.
    held: Held,
    /// The stop sequence that ended the text, once one has.
    matched: Option<usize>,
}

/// First suffix that could grow into a stop at or before the best match.
/// Both the engine and the wire decoder must allow this lookahead.
pub(crate) fn pending_start(
    text: &str,
    stops: &[String],
    longest: usize,
    until: usize,
) -> Option<usize> {
    let from = text.len().saturating_sub(longest.saturating_sub(1));
    (from..until).find(|&i| {
        text.get(i..).is_some_and(|tail| {
            stops
                .iter()
                .any(|s| s.len() > tail.len() && s.starts_with(tail))
        })
    })
}

enum Decision {
    ReleaseAll,
    StopAt(usize, usize),
    HoldFrom(usize),
}

impl StopFilter {
    /// A filter for `stops`; empty strings are ignored.
    pub fn new(stops: &[String]) -> Self {
        Self::from_owned(stops.to_vec())
    }

    pub(crate) fn from_owned(mut stops: Vec<String>) -> Self {
        stops.retain(|s| !s.is_empty());
        let longest = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            longest,
            held: Held::default(),
            matched: None,
        }
    }

    /// Whether a stop sequence has been seen. Text pushed after that is
    /// dropped.
    pub fn stopped(&self) -> bool {
        self.matched.is_some()
    }

    /// The stop sequence that was seen (the longest, when several begin at
    /// the same place).
    pub fn matched(&self) -> Option<&str> {
        self.matched.map(|index| self.stops[index].as_str())
    }

    fn decide(&self, text: &str, eof: bool) -> Decision {
        let complete = self
            .stops
            .iter()
            .enumerate()
            .filter_map(|(index, stop)| text.find(stop.as_str()).map(|at| (at, index)))
            .min_by_key(|(at, stop)| (*at, std::cmp::Reverse(self.stops[*stop].len())));

        // A complete match can still lose to an earlier partial one, or a
        // longer one at the same byte. At EOF only complete matches compete.
        let until = complete.map_or(text.len(), |(at, _)| at + 1);
        if !eof && let Some(i) = pending_start(text, &self.stops, self.longest, until) {
            return Decision::HoldFrom(i);
        }
        if let Some((at, stop)) = complete {
            Decision::StopAt(at, stop)
        } else {
            Decision::ReleaseAll
        }
    }

    fn exact_prefix(text: &str, len: usize) -> String {
        if len == 0 {
            String::new()
        } else {
            let mut out = String::with_capacity(len);
            out.push_str(&text[..len]);
            out
        }
    }

    fn release_owned(&mut self, mut text: String, eof: bool, mut spare: String) -> String {
        match self.decide(&text, eof) {
            Decision::HoldFrom(i) => {
                if i == 0 {
                    self.held.set_from_owned(text);
                    return String::new();
                }
                let kept_len = text.len() - i;
                if kept_len <= INLINE_CAP {
                    self.held.set_inline(&text[i..]);
                    text.truncate(i);
                    return text;
                }
                // A previous prefix and a fresh owned chunk were joined. The
                // chunk's allocation can now hold the next incomplete suffix.
                if kept_len <= spare.capacity() {
                    spare.clear();
                    spare.push_str(&text[i..]);
                    text.truncate(i);
                    self.held = Held::Heap(spare);
                    return text;
                }
                // When most of a chunk is a possible stop, retain the larger
                // allocation for continued matching and copy the shorter prefix.
                if i < kept_len {
                    let released = Self::exact_prefix(&text, i);
                    text.drain(..i);
                    self.held = Held::Heap(text);
                    return released;
                }
                let kept = text.split_off(i);
                self.held = Held::Heap(kept);
                text
            }
            Decision::StopAt(at, stop) => {
                self.matched = Some(stop);
                self.held.clear();
                text.truncate(at);
                text
            }
            Decision::ReleaseAll => {
                self.held.clear();
                text
            }
        }
    }

    fn release_borrowed(&mut self, text: &str, eof: bool) -> String {
        match self.decide(text, eof) {
            Decision::HoldFrom(i) => {
                let tail = &text[i..];
                if tail.len() <= INLINE_CAP {
                    self.held.set_inline(tail);
                } else {
                    self.held = Held::Heap(tail.to_owned());
                }
                Self::exact_prefix(text, i)
            }
            Decision::StopAt(at, stop) => {
                self.matched = Some(stop);
                self.held.clear();
                Self::exact_prefix(text, at)
            }
            Decision::ReleaseAll => {
                self.held.clear();
                Self::exact_prefix(text, text.len())
            }
        }
    }

    /// Take in `text`; returns the part of the reply that can be shown.
    pub fn push(&mut self, text: &str) -> String {
        if self.stopped() {
            return String::new();
        }
        if self.stops.is_empty() {
            return text.to_owned();
        }
        if self.held.is_empty() {
            return self.release_borrowed(text, false);
        }
        let held_len = self.held.len();
        if held_len + text.len() <= INLINE_CAP {
            let mut buf = [0u8; INLINE_CAP];
            buf[..held_len].copy_from_slice(self.held.as_str().as_bytes());
            buf[held_len..held_len + text.len()].copy_from_slice(text.as_bytes());
            let combined = std::str::from_utf8(&buf[..held_len + text.len()]).expect("valid UTF-8");
            return self.release_borrowed(combined, false);
        }
        let mut combined = self.held.take_heap();
        combined.reserve(text.len());
        combined.push_str(text);
        self.release_owned(combined, false, String::new())
    }

    /// The assembler already owns the decoded delta. Reuse its storage
    /// unless we need to append it to a prefix held from a previous delta.
    pub(crate) fn push_owned(&mut self, mut text: String) -> String {
        if self.stopped() {
            return String::new();
        }
        if self.stops.is_empty() {
            return text;
        }
        if self.held.is_empty() {
            return self.release_owned(text, false, String::new());
        }
        let held_len = self.held.len();
        if held_len + text.len() <= INLINE_CAP {
            let mut buf = [0u8; INLINE_CAP];
            buf[..held_len].copy_from_slice(self.held.as_str().as_bytes());
            buf[held_len..held_len + text.len()].copy_from_slice(text.as_bytes());
            let combined = std::str::from_utf8(&buf[..held_len + text.len()]).expect("valid UTF-8");
            let emit_len = match self.decide(combined, false) {
                Decision::HoldFrom(i) => {
                    let tail = &combined[i..];
                    self.held.set_inline(tail);
                    i
                }
                Decision::StopAt(at, stop) => {
                    self.matched = Some(stop);
                    self.held.clear();
                    at
                }
                Decision::ReleaseAll => {
                    self.held.clear();
                    combined.len()
                }
            };
            if emit_len == 0 {
                return String::new();
            }
            if emit_len <= text.capacity() {
                text.clear();
                text.push_str(&combined[..emit_len]);
                return text;
            }
            return Self::exact_prefix(combined, emit_len);
        }
        match &self.held {
            Held::Inline { .. } => {
                if held_len + text.len() <= text.capacity() {
                    text.insert_str(0, self.held.as_str());
                    self.held.clear();
                    self.release_owned(text, false, String::new())
                } else {
                    let mut combined = String::with_capacity(held_len + text.len());
                    combined.push_str(self.held.as_str());
                    combined.push_str(&text);
                    self.held.clear();
                    self.release_owned(combined, false, text)
                }
            }
            Held::Heap(_) => {
                let mut combined = self.held.take_heap();
                combined.push_str(&text);
                self.release_owned(combined, false, text)
            }
        }
    }

    /// Resolve ambiguous matches and release any remaining pre-stop text.
    pub fn finish(&mut self) -> String {
        if self.held.is_empty() {
            return String::new();
        }
        match &self.held {
            Held::Inline { .. } => {
                let mut buf = [0u8; INLINE_CAP];
                let len = self.held.len();
                buf[..len].copy_from_slice(self.held.as_str().as_bytes());
                let text = std::str::from_utf8(&buf[..len]).expect("valid UTF-8");
                self.release_borrowed(text, true)
            }
            Held::Heap(_) => {
                let combined = self.held.take_heap();
                self.release_owned(combined, true, String::new())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut filter = StopFilter::new(&stops);
        let mut out = String::new();
        for piece in pieces {
            out.push_str(&filter.push(piece));
        }
        out.push_str(&filter.finish());
        (out, filter.stopped())
    }

    #[test]
    fn owned_deltas_reuse_storage_and_resolve_split_stops() {
        for stops in [vec![], vec![String::from("END")]] {
            let mut filter = StopFilter::new(&stops);
            let delta = String::from("hello");
            let ptr = delta.as_ptr();
            let released = filter.push_owned(delta);
            assert_eq!(released, "hello");
            assert_eq!(released.as_ptr(), ptr);
        }

        let mut filter = StopFilter::new(&["世".into(), "世界".into()]);
        assert_eq!(filter.push_owned("你好世".into()), "你好");
        assert_eq!(filter.matched(), None);
        assert_eq!(filter.push_owned("界!".into()), "");
        assert_eq!(filter.matched(), Some("世界"));
        assert_eq!(filter.push_owned("more".into()), "");
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn text_before_a_stop_is_kept_whole() {
        // The stop starts in the middle of a piece: the pre-stop text of that
        // piece is still the reply's.
        assert_eq!(run(&["END"], &["hello ENDING"]), ("hello ".into(), true));
        assert_eq!(
            run(&["END"], &["hello", " E", "ND", " more"]),
            ("hello ".into(), true)
        );
        assert_eq!(run(&["\n\n"], &["a\n", "\nb"]), ("a".into(), true));
    }

    #[test]
    fn a_partial_stop_is_held_and_released_when_it_does_not_complete() {
        let stops = vec!["END".to_string()];
        let mut filter = StopFilter::new(&stops);
        assert_eq!(filter.push("an E"), "an ");
        assert_eq!(filter.push("N"), "");
        assert_eq!(filter.push("X"), "ENX");
        assert_eq!(filter.finish(), "");
        assert!(!filter.stopped());
        // Held at the end of the reply, released by finish.
        let mut filter = StopFilter::new(&stops);
        assert_eq!(filter.push("an EN"), "an ");
        assert_eq!(filter.finish(), "EN");
    }

    #[test]
    fn the_earliest_of_several_stops_wins() {
        assert_eq!(
            run(&["two", "one"], &["zero one two"]),
            ("zero ".into(), true)
        );
        assert_eq!(run(&["aaa", "aab"], &["xaab"]), ("x".into(), true));
    }

    #[test]
    fn multi_byte_text_is_never_split() {
        assert_eq!(
            run(&["\u{4e16}\u{754c}"], &["\u{4f60}\u{4e16}", "\u{754c}!"]),
            ("\u{4f60}".into(), true)
        );
        let (out, stopped) = run(&["stop"], &["caf\u{e9} \u{1f980} s", "top"]);
        assert_eq!((out.as_str(), stopped), ("caf\u{e9} \u{1f980} ", true));
    }

    #[test]
    fn no_stops_pass_everything() {
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
        assert_eq!(run(&[""], &["a", "b"]), ("ab".into(), false));
    }

    #[test]
    fn text_after_the_stop_is_dropped() {
        let mut filter = StopFilter::new(&["x".to_string()]);
        assert_eq!(filter.push("axb"), "a");
        assert_eq!(filter.push("more"), "");
        assert_eq!(filter.finish(), "");
    }

    /// Whatever the pieces, the output is the full text cut at the first
    /// stop: checked against the cut of the concatenation.
    #[test]
    fn splitting_does_not_change_the_cut() {
        let text = "the quick STOP brown fox ST jumped OVER";
        let stops = ["STOP".to_string(), "OVER".to_string()];
        let want = "the quick ";
        for size in 1..=text.len() {
            let mut filter = StopFilter::new(&stops);
            let mut out = String::new();
            for chunk in text.as_bytes().chunks(size) {
                out.push_str(&filter.push(std::str::from_utf8(chunk).unwrap()));
            }
            out.push_str(&filter.finish());
            assert_eq!(out, want, "chunks of {size}");
        }
    }
}
