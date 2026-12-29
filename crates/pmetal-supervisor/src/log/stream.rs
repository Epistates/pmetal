//! Bounded line assembly and incremental decoding for job output.

use std::fmt::Write;

const INLINE_LINE_CAP: usize = 256;

#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
enum LineBuf {
    Inline {
        buf: [u8; INLINE_LINE_CAP],
        len: usize,
    },
    Heap(Vec<u8>),
}

impl LineBuf {
    fn new() -> Self {
        Self::Inline {
            buf: [0u8; INLINE_LINE_CAP],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }

    fn push_bounded(&mut self, chunk: &[u8], max: usize) {
        match self {
            Self::Inline { buf, len } => {
                let needed = *len + chunk.len();
                if needed <= INLINE_LINE_CAP {
                    buf[*len..needed].copy_from_slice(chunk);
                    *len = needed;
                    return;
                }
                let doubled = INLINE_LINE_CAP.saturating_mul(2).max(needed);
                let target = doubled.min(max);
                let mut heap = Vec::with_capacity(target);
                heap.extend_from_slice(&buf[..*len]);
                heap.extend_from_slice(chunk);
                *self = Self::Heap(heap);
            }
            Self::Heap(v) => {
                let needed = v.len() + chunk.len();
                if needed > v.capacity() {
                    let doubled = v.capacity().saturating_mul(2).max(needed);
                    let target = doubled.min(max);
                    v.reserve_exact(target - v.len());
                }
                v.extend_from_slice(chunk);
            }
        }
    }
}

/// Cuts a byte stream into lines of at most `max` bytes. What a longer line has
/// beyond `max` is dropped as it arrives, so a stream with no newline cannot grow
/// memory. Bytes that are not UTF-8 become U+FFFD.
#[derive(Debug)]
pub(crate) struct LineAssembler {
    line: LineBuf,
    dropped: usize,
    max: usize,
}

fn decimal_len(mut n: usize) -> usize {
    let mut digits = 1;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

fn visit_utf8_lossy(mut bytes: &[u8], mut emit: impl FnMut(&str)) {
    while !bytes.is_empty() {
        match std::str::from_utf8(bytes) {
            Ok(valid) => {
                emit(valid);
                break;
            }
            Err(e) => {
                let (valid, after) = bytes.split_at(e.valid_up_to());
                if !valid.is_empty() {
                    emit(std::str::from_utf8(valid).unwrap_or_default());
                }
                emit("\u{fffd}");
                let bad = e.error_len().unwrap_or(after.len());
                bytes = &after[bad..];
            }
        }
    }
}

fn format_line(raw: &[u8], dropped: usize) -> String {
    let trimmed = raw.strip_suffix(b"\r").unwrap_or(raw);
    let mut cap = 0usize;
    visit_utf8_lossy(trimmed, |s| cap += s.len());
    if dropped > 0 {
        const PREFIX: &str = " … [";
        const SUFFIX: &str = " more bytes dropped]";
        cap += PREFIX.len() + decimal_len(dropped) + SUFFIX.len();
    }
    if cap == 0 {
        return String::new();
    }
    let mut text = String::with_capacity(cap);
    visit_utf8_lossy(trimmed, |s| text.push_str(s));
    if dropped > 0 {
        let _ = write!(text, " … [{dropped} more bytes dropped]");
    }
    text
}

impl LineAssembler {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            line: LineBuf::new(),
            dropped: 0,
            max,
        }
    }

    /// Take the next bytes of the stream; `on_line` gets each line they complete.
    pub(crate) fn feed(&mut self, mut bytes: &[u8], mut on_line: impl FnMut(String)) {
        while !bytes.is_empty() {
            let (chunk, found_newline) = match bytes.iter().position(|&b| b == b'\n') {
                Some(i) => (&bytes[..i], true),
                None => (bytes, false),
            };
            bytes = &bytes[chunk.len() + usize::from(found_newline)..];
            if found_newline && self.line.is_empty() && self.dropped == 0 {
                let keep = chunk.len().min(self.max);
                on_line(format_line(&chunk[..keep], chunk.len() - keep));
                continue;
            }
            let room = self.max.saturating_sub(self.line.len());
            let keep = chunk.len().min(room);
            if keep > 0 {
                self.line.push_bounded(&chunk[..keep], self.max);
            }
            self.dropped += chunk.len() - keep;
            if found_newline {
                on_line(self.take());
            }
        }
    }

    /// The end of the stream: a last line with no newline is still a line.
    pub(crate) fn finish(&mut self, mut on_line: impl FnMut(String)) {
        if !self.line.is_empty() || self.dropped > 0 {
            on_line(self.take());
        }
    }

    fn take(&mut self) -> String {
        let text = format_line(self.line.as_slice(), self.dropped);
        self.line.clear();
        self.dropped = 0;
        text
    }
}

/// Decodes a byte stream to text a piece at a time. A character split across
/// two reads is held until its last byte arrives; bytes that are not UTF-8
/// become U+FFFD.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Utf8Stream {
    pending: [u8; 3],
    pending_len: u8,
}

impl Utf8Stream {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        let mut probe = *self;
        let mut cap = 0usize;
        probe.feed(bytes, |s| cap += s.len());
        if cap == 0 {
            *self = probe;
            return String::new();
        }
        let mut out = String::with_capacity(cap);
        self.feed(bytes, |s| out.push_str(s));
        out
    }

    pub(crate) fn finish(self) -> &'static str {
        if self.pending_len > 0 { "\u{FFFD}" } else { "" }
    }

    fn feed(&mut self, mut bytes: &[u8], mut emit: impl FnMut(&str)) {
        let old_len = self.pending_len as usize;
        if old_len > 0 {
            let mut head = [0u8; 4];
            head[..old_len].copy_from_slice(&self.pending[..old_len]);
            let take = (4 - old_len).min(bytes.len());
            head[old_len..old_len + take].copy_from_slice(&bytes[..take]);
            let head_len = old_len + take;
            let mut pos = 0usize;
            while pos < old_len {
                let slice = &head[pos..head_len];
                match std::str::from_utf8(slice) {
                    Ok(valid) => {
                        emit(valid);
                        pos = head_len;
                    }
                    Err(e) => {
                        let (valid, after) = slice.split_at(e.valid_up_to());
                        if !valid.is_empty() {
                            emit(std::str::from_utf8(valid).unwrap_or_default());
                        }
                        pos += e.valid_up_to();
                        if pos >= old_len {
                            break;
                        }
                        match e.error_len() {
                            None => {
                                let rem_len = after.len();
                                self.pending[..rem_len].copy_from_slice(after);
                                self.pending_len = rem_len as u8;
                                return;
                            }
                            Some(bad) => {
                                emit("\u{fffd}");
                                pos += bad;
                            }
                        }
                    }
                }
            }
            self.pending_len = 0;
            bytes = &bytes[pos - old_len..];
        }

        while !bytes.is_empty() {
            match std::str::from_utf8(bytes) {
                Ok(valid) => {
                    emit(valid);
                    return;
                }
                Err(e) => {
                    let (valid, after) = bytes.split_at(e.valid_up_to());
                    if !valid.is_empty() {
                        emit(std::str::from_utf8(valid).unwrap_or_default());
                    }
                    match e.error_len() {
                        None => {
                            let rem_len = after.len();
                            self.pending[..rem_len].copy_from_slice(after);
                            self.pending_len = rem_len as u8;
                            return;
                        }
                        Some(bad) => {
                            emit("\u{fffd}");
                            bytes = &after[bad..];
                        }
                    }
                }
            }
        }
    }
}
