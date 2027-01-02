//! Pure standard-library bounded log buffer and Unicode line wrapping.
//!
//! Extracted from `log_view.rs` so wrapping, scroll-back accounting, and tail
//! slicing can be tested and benchmarked standalone without `ratatui`.

use std::collections::VecDeque;

/// Maximum entries stored in one chunk of the ring buffer.
const CHUNK_CAP: usize = 256;

/// Default total byte ceiling for stored log text (4 MiB).
pub const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Maximum bytes retained for a single log line (64 KiB).
const MAX_LINE_BYTES: usize = 64 * 1024;

fn truncate_line_utf8(mut text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    const SUFFIX: &str = "... [truncated]";
    let keep = max_bytes.saturating_sub(SUFFIX.len());
    let mut end = keep.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text.push_str(SUFFIX);
    text
}

/// One line of a log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub text: String,
    /// It came from standard error.
    pub stderr: bool,
}

/// A capped log buffer with a scroll position and column-based wrapping.
#[derive(Debug)]
pub struct LogBuffer {
    chunks: VecDeque<Vec<LogEntry>>,
    /// Index of the oldest live entry in `chunks[0]`.
    head: usize,
    /// Total live entries across all chunks.
    len: usize,
    /// Total live text bytes across all chunks.
    bytes: usize,
    cap: usize,
    max_bytes: usize,
    /// Rows scrolled back from the newest; 0 follows the log.
    back: usize,
    /// Lines dropped from the front to stay under the cap.
    dropped: u64,
    /// The width the log was last drawn at, to know how many rows a new line
    /// adds while the reader is scrolled back.
    width: usize,
    wrapped_rows: usize,
}

impl LogBuffer {
    /// A log buffer that keeps at most `cap` lines and `DEFAULT_MAX_BYTES` bytes.
    pub fn new(cap: usize) -> Self {
        Self::with_max_bytes(cap, DEFAULT_MAX_BYTES)
    }

    /// A log buffer that keeps at most `cap` lines and `max_bytes` text bytes.
    pub fn with_max_bytes(cap: usize, max_bytes: usize) -> Self {
        Self {
            chunks: VecDeque::new(),
            head: 0,
            len: 0,
            bytes: 0,
            cap: cap.max(1),
            max_bytes: max_bytes.max(1),
            back: 0,
            dropped: 0,
            width: 80,
            wrapped_rows: 0,
        }
    }

    pub fn push(&mut self, text: impl Into<String>, stderr: bool) {
        let line_cap = MAX_LINE_BYTES.min(self.max_bytes.max(32));
        let text = truncate_line_utf8(text.into(), line_cap);
        let added_bytes = text.len();
        let added_rows = wrapped_row_count(&text, self.width);
        self.wrapped_rows += added_rows;
        if self.back > 0 {
            // Hold the reader's place: what they are looking at moves up by
            // the rows the new line adds.
            self.back += added_rows;
        }
        let target_cap = self.cap.min(CHUNK_CAP);
        let need_new_chunk = match self.chunks.back() {
            None => true,
            Some(last) => last.len() == last.capacity(),
        };
        if need_new_chunk {
            // Escalate chunk capacities (16 -> 48 -> 64 -> 128 -> 256) without
            // ever reallocating or copying existing `LogEntry` pages.
            let alloc = match self.chunks.len() {
                0 => self.cap.min(16),
                1 => self.cap.min(48),
                2 => self.cap.min(64),
                3 => self.cap.min(128),
                _ => target_cap,
            };
            self.chunks.push_back(Vec::with_capacity(alloc));
        }
        if let Some(last) = self.chunks.back_mut() {
            last.push(LogEntry { text, stderr });
        }
        self.len += 1;
        self.bytes += added_bytes;
        while self.len > self.cap || (self.len > 1 && self.bytes > self.max_bytes) {
            if let Some(front) = self.chunks.front()
                && let Some(evicted) = front.get(self.head)
            {
                self.bytes = self.bytes.saturating_sub(evicted.text.len());
                self.wrapped_rows -= wrapped_row_count(&evicted.text, self.width);
            }
            self.head += 1;
            self.len -= 1;
            self.dropped += 1;
            if let Some(front) = self.chunks.front()
                && self.head >= front.len()
            {
                self.chunks.pop_front();
                self.head = 0;
            }
        }
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        self.head = 0;
        self.len = 0;
        self.bytes = 0;
        self.wrapped_rows = 0;
        self.back = 0;
        self.dropped = 0;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The lines, oldest first.
    pub fn lines(&self) -> impl Iterator<Item = &LogEntry> {
        self.chunks.iter().enumerate().flat_map(|(idx, chunk)| {
            let start = if idx == 0 { self.head } else { 0 };
            chunk[start..].iter()
        })
    }

    /// The last `n` lines' text, oldest first.
    pub fn tail_text(&self, n: usize) -> Vec<&str> {
        let take = self.len.min(n);
        let mut out = Vec::with_capacity(take);
        if take == 0 {
            return out;
        }
        let mut skip = self.len - take;
        for (idx, chunk) in self.chunks.iter().enumerate() {
            let start = if idx == 0 { self.head } else { 0 };
            let slice = &chunk[start..];
            if skip >= slice.len() {
                skip -= slice.len();
                continue;
            }
            for entry in &slice[skip..] {
                out.push(entry.text.as_str());
            }
            skip = 0;
        }
        out
    }

    pub fn scroll_up(&mut self, rows: usize) {
        self.back = self.back.saturating_add(rows);
    }

    pub fn scroll_down(&mut self, rows: usize) {
        self.back = self.back.saturating_sub(rows);
    }

    /// Back to the newest line, following the log again.
    pub fn follow(&mut self) {
        self.back = 0;
    }

    pub fn is_following(&self) -> bool {
        self.back == 0
    }

    pub fn is_scrolled_back(&self) -> bool {
        self.back > 0
    }

    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    pub fn set_width(&mut self, width: usize) {
        if self.width != width {
            self.width = width;
            self.wrapped_rows = self
                .lines()
                .map(|e| wrapped_row_count(&e.text, width))
                .sum();
        }
    }

    pub fn scroll_state(&self, height: usize) -> (usize, usize) {
        let max = self.wrapped_rows.saturating_sub(height);
        (max.saturating_sub(self.back), max)
    }

    /// The `height` rows to show, each line wrapped to `width` columns, with
    /// the scroll position applied and clamped to what exists.
    pub fn rows_for(&mut self, width: usize, height: usize) -> Vec<(String, bool)> {
        if height == 0 {
            return Vec::new();
        }
        // Pass 1: count wrapped rows newest-first with zero heap allocation so
        // `self.back` is clamped identically before allocating any strings.
        let want = height.saturating_add(self.back);
        let mut available = 0usize;
        'count: for (idx, chunk) in self.chunks.iter().enumerate().rev() {
            let start = if idx == 0 { self.head } else { 0 };
            for entry in chunk[start..].iter().rev() {
                available += wrapped_row_count(&entry.text, width);
                if available >= want {
                    break 'count;
                }
            }
        }
        // Nothing earlier to scroll to: the scroll stops where the log starts.
        self.back = self.back.min(available.saturating_sub(height));
        let win_start = self.back;
        let win_end = win_start.saturating_add(height);
        let expected = available.saturating_sub(win_start).min(height);

        // Pass 2: materialize only the rows inside `[win_start, win_end)`.
        let mut shown: Vec<(String, bool)> = Vec::with_capacity(expected);
        let mut seen = 0usize;
        'fill: for (idx, chunk) in self.chunks.iter().enumerate().rev() {
            let start = if idx == 0 { self.head } else { 0 };
            for entry in chunk[start..].iter().rev() {
                if seen >= win_end {
                    break 'fill;
                }
                let row_count = wrapped_row_count(&entry.text, width);
                let next_seen = seen + row_count;
                if next_seen <= win_start {
                    seen = next_seen;
                    continue;
                }
                // Overlap in newest-first coordinates.
                let nf_start = win_start.saturating_sub(seen);
                let nf_end = win_end.min(next_seen) - seen;
                let fwd_start = row_count - nf_end;
                let fwd_end = row_count - nf_start;
                if width == 0 {
                    for _ in fwd_start..fwd_end {
                        shown.push((String::new(), entry.stderr));
                    }
                } else if row_count == 1 {
                    shown.push((entry.text.clone(), entry.stderr));
                } else {
                    push_wrap_slice_rows(
                        &entry.text,
                        width,
                        fwd_start,
                        fwd_end,
                        entry.stderr,
                        &mut shown,
                    );
                }
                seen = next_seen;
            }
        }
        shown.reverse();
        shown
    }
}

/// Terminal column width of a single Unicode scalar value (0, 1, or 2).
#[inline]
pub fn char_display_width(c: char) -> usize {
    let code = c as u32;
    if (0x20..0x7F).contains(&code) {
        return 1;
    }
    if code < 0x20 || code <= 0x9F {
        return 0;
    }
    // Combining marks, variation selectors, and zero-width format characters.
    if matches!(
        code,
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
    // East Asian Wide / Fullwidth and common emoji blocks.
    if matches!(
        code,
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

/// Count how many wrapped rows `text` produces at `width` columns without allocating.
fn wrapped_row_count(text: &str, width: usize) -> usize {
    if width == 0 {
        return 1;
    }
    if text.is_ascii() {
        let mut rows = 1usize;
        let mut used = 0usize;
        let mut row_non_empty = false;
        for &b in text.as_bytes() {
            let w = usize::from((0x20..0x7F).contains(&b));
            if used + w > width && row_non_empty {
                rows += 1;
                used = 0;
            }
            used += w;
            row_non_empty = true;
        }
        return rows;
    }
    let mut rows = 1usize;
    let mut used = 0usize;
    let mut row_non_empty = false;
    for c in text.chars() {
        let w = char_display_width(c);
        if used + w > width && row_non_empty {
            rows += 1;
            used = 0;
        }
        used += w;
        row_non_empty = true;
    }
    rows
}

/// Push wrapped rows in `[fwd_start, fwd_end)` in reverse order, using a
/// stack span buffer for typical viewport slices to avoid heap allocations.
fn push_wrap_slice_rows(
    text: &str,
    width: usize,
    fwd_start: usize,
    fwd_end: usize,
    stderr: bool,
    out: &mut Vec<(String, bool)>,
) {
    let want = fwd_end - fwd_start;
    if want <= 32 {
        let mut stack = [(0usize, 0usize); 32];
        let mut count = 0usize;
        for_each_wrap_slice_span(text, width, fwd_start, fwd_end, |s, e| {
            stack[count] = (s, e);
            count += 1;
        });
        for &(s, e) in stack[..count].iter().rev() {
            out.push((text[s..e].to_owned(), stderr));
        }
    } else {
        let mut spans = Vec::with_capacity(want);
        for_each_wrap_slice_span(text, width, fwd_start, fwd_end, |s, e| {
            spans.push((s, e));
        });
        for &(s, e) in spans.iter().rev() {
            out.push((text[s..e].to_owned(), stderr));
        }
    }
}

fn for_each_wrap_slice_span(
    text: &str,
    width: usize,
    fwd_start: usize,
    fwd_end: usize,
    mut emit: impl FnMut(usize, usize),
) {
    let mut row_idx = 0usize;
    let mut row_start = 0usize;
    let mut used = 0usize;
    for (byte_idx, c) in text.char_indices() {
        let w = char_display_width(c);
        if used + w > width && byte_idx > row_start {
            if row_idx >= fwd_start && row_idx < fwd_end {
                emit(row_start, byte_idx);
            }
            row_idx += 1;
            if row_idx >= fwd_end {
                return;
            }
            row_start = byte_idx;
            used = 0;
        }
        used += w;
    }
    if row_idx >= fwd_start && row_idx < fwd_end {
        emit(row_start, text.len());
    }
}

/// `text` cut into rows of at most `width` columns (always at least one row).
#[allow(dead_code)]
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return vec![String::new()];
    }
    let count = wrapped_row_count(text, width);
    let mut rows = Vec::with_capacity(count);
    if count == 1 {
        rows.push(text.to_owned());
        return rows;
    }
    let mut row_start = 0usize;
    let mut used = 0usize;
    if text.is_ascii() {
        for (i, &b) in text.as_bytes().iter().enumerate() {
            let w = usize::from((0x20..0x7F).contains(&b));
            if used + w > width && i > row_start {
                rows.push(text[row_start..i].to_owned());
                row_start = i;
                used = 0;
            }
            used += w;
        }
    } else {
        for (byte_idx, c) in text.char_indices() {
            let w = char_display_width(c);
            if used + w > width && byte_idx > row_start {
                rows.push(text[row_start..byte_idx].to_owned());
                row_start = byte_idx;
                used = 0;
            }
            used += w;
        }
    }
    rows.push(text[row_start..].to_owned());
    rows
}

#[cfg(test)]
mod byte_bound_tests {
    use super::*;

    #[test]
    fn scrollbar_tracks_wrapped_rows_through_resize_and_eviction() {
        let mut log = LogBuffer::new(2);
        log.set_width(4);
        log.push("12345678", false);
        log.push("abcd", true);
        assert_eq!(log.scroll_state(2), (1, 1));
        log.scroll_up(1);
        assert_eq!(log.scroll_state(2), (0, 1));
        log.push("ok", false);
        assert_eq!(log.scroll_state(2), (0, 0));
        log.set_width(2);
        log.follow();
        assert_eq!(log.scroll_state(2), (1, 1));
        log.clear();
        assert_eq!(log.scroll_state(2), (0, 0));
    }

    #[test]
    fn evicts_oldest_entries_when_byte_budget_exceeded() {
        let mut buf = LogBuffer::with_max_bytes(100, 30);
        buf.push("0123456789", false);
        buf.push("abcdefghij", false);
        buf.push("KLMNOPQRST", false);
        buf.push("UVWXYZ0123", false);
        assert!(buf.bytes <= 30);
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.dropped(), 1);
        assert_eq!(
            buf.tail_text(3),
            vec!["abcdefghij", "KLMNOPQRST", "UVWXYZ0123"]
        );
    }

    #[test]
    fn truncates_oversized_utf8_line_safely() {
        let mut buf = LogBuffer::with_max_bytes(10, 64);
        buf.push("é".repeat(100), false);
        assert_eq!(buf.len(), 1);
        let line = buf.tail_text(1)[0];
        assert!(line.ends_with("... [truncated]"));
        assert!(line.len() <= 64);
    }
}
