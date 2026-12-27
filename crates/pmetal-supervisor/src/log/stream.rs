//! Bounded line assembly and incremental decoding for job output.

/// Cuts a byte stream into lines of at most `max` bytes. What a longer line has
/// beyond `max` is dropped as it arrives, so a stream with no newline cannot grow
/// memory. Bytes that are not UTF-8 become U+FFFD.
#[derive(Debug)]
pub(crate) struct LineAssembler {
    line: Vec<u8>,
    dropped: usize,
    max: usize,
}

impl LineAssembler {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            line: Vec::new(),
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
            let room = self.max.saturating_sub(self.line.len());
            let keep = chunk.len().min(room);
            self.line.extend_from_slice(&chunk[..keep]);
            self.dropped += chunk.len() - keep;
            bytes = &bytes[chunk.len() + usize::from(found_newline)..];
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
        if self.line.last() == Some(&b'\r') {
            self.line.pop();
        }
        let mut text = String::from_utf8_lossy(&self.line).into_owned();
        if self.dropped > 0 {
            text.push_str(&format!(" … [{} more bytes dropped]", self.dropped));
        }
        self.line.clear();
        self.dropped = 0;
        text
    }
}

/// Decodes a byte stream to text a piece at a time. A character split across
/// two reads is held until its last byte arrives; bytes that are not UTF-8
/// become U+FFFD.
#[derive(Debug, Default)]
pub(crate) struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest: &[u8] = &self.pending;
        loop {
            match std::str::from_utf8(rest) {
                Ok(valid) => {
                    out.push_str(valid);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (valid, after) = rest.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(valid).unwrap_or_default());
                    match e.error_len() {
                        // The bytes so far are the start of a character.
                        None => {
                            rest = after;
                            break;
                        }
                        Some(bad) => {
                            out.push('\u{fffd}');
                            rest = &after[bad..];
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }
}
