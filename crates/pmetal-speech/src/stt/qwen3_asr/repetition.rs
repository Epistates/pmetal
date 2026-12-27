//! The reference's clean-up of a transcript that has fallen into a loop.

/// Repeats at least this long are collapsed.
pub(crate) const THRESHOLD: usize = 20;
/// The longest repeated pattern looked for, in characters.
const MAX_PATTERN: usize = 20;

/// Power-of-two stack ring capacity covering `MAX_PATTERN * THRESHOLD` (400).
const RING_CAP: usize = 512;
const RING_MASK: usize = RING_CAP - 1;

/// Zero-allocation iterator applying stage-1 single-character run collapsing.
struct Stage1Chars<'a> {
    chars: std::str::Chars<'a>,
    peeked: Option<char>,
    cur: char,
    rem: usize,
}

impl<'a> Stage1Chars<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            chars: text.chars(),
            peeked: None,
            cur: '\0',
            rem: 0,
        }
    }
}

impl Iterator for Stage1Chars<'_> {
    type Item = char;

    fn next(&mut self) -> Option<char> {
        if self.rem > 0 {
            self.rem -= 1;
            return Some(self.cur);
        }
        let first = self.peeked.take().or_else(|| self.chars.next())?;
        let mut run = 1usize;
        for next in self.chars.by_ref() {
            if next == first {
                run += 1;
            } else {
                self.peeked = Some(next);
                break;
            }
        }
        self.cur = first;
        self.rem = if run > THRESHOLD { 0 } else { run - 1 };
        Some(first)
    }
}

/// Stream stage-1 and stage-2 collapsing over a fixed stack ring buffer.
///
/// Calls `emit` for every surviving character without allocating on the heap.
fn stream_collapsed(text: &str, mut emit: impl FnMut(char)) {
    let min_repeat_chars = THRESHOLD * 2;
    let mut src = Stage1Chars::new(text);
    let mut ring = ['\0'; RING_CAP];
    let mut head = 0usize;
    let mut len = 0usize;

    while len < MAX_PATTERN * THRESHOLD {
        let Some(c) = src.next() else {
            break;
        };
        ring[(head + len) & RING_MASK] = c;
        len += 1;
    }

    let mut pat = ['\0'; MAX_PATTERN];
    while len >= min_repeat_chars {
        let mut matched_k = 0usize;
        for k in 1..=MAX_PATTERN {
            let need = k * THRESHOLD;
            if need > len {
                break;
            }
            let mut ok = true;
            'check: for rep in 1..THRESHOLD {
                let base = rep * k;
                for j in 0..k {
                    if ring[(head + base + j) & RING_MASK] != ring[(head + j) & RING_MASK] {
                        ok = false;
                        break 'check;
                    }
                }
            }
            if ok {
                matched_k = k;
                break;
            }
        }

        if matched_k > 0 {
            let k = matched_k;
            for j in 0..k {
                let c = ring[(head + j) & RING_MASK];
                pat[j] = c;
                emit(c);
            }
            let skip = k * THRESHOLD;
            head = (head + skip) & RING_MASK;
            len -= skip;
            while len < MAX_PATTERN * THRESHOLD {
                let Some(c) = src.next() else {
                    break;
                };
                ring[(head + len) & RING_MASK] = c;
                len += 1;
            }
            while len >= k {
                let mut same = true;
                for j in 0..k {
                    if ring[(head + j) & RING_MASK] != pat[j] {
                        same = false;
                        break;
                    }
                }
                if !same {
                    break;
                }
                head = (head + k) & RING_MASK;
                len -= k;
                while len < MAX_PATTERN * THRESHOLD {
                    let Some(c) = src.next() else {
                        break;
                    };
                    ring[(head + len) & RING_MASK] = c;
                    len += 1;
                }
            }
        } else {
            emit(ring[head]);
            head = (head + 1) & RING_MASK;
            len -= 1;
            if let Some(c) = src.next() {
                ring[(head + len) & RING_MASK] = c;
                len += 1;
            }
        }
    }

    for i in 0..len {
        emit(ring[(head + i) & RING_MASK]);
    }
}

/// `text` with its loops collapsed, as the reference's
/// `detect_and_fix_repetitions` does: a run of more than [`THRESHOLD`] of one
/// character becomes the character once, then the first pattern of up to 20
/// characters repeated [`THRESHOLD`] times or more becomes the pattern once
/// (and the rest of the text is cleaned the same way).
pub(crate) fn fix_repetitions(text: &str) -> String {
    if text.len() <= THRESHOLD {
        return text.to_owned();
    }
    let mut exact_bytes = 0usize;
    stream_collapsed(text, |c| exact_bytes += c.len_utf8());
    let mut out = String::with_capacity(exact_bytes);
    if exact_bytes == text.len() {
        out.push_str(text);
        return out;
    }
    stream_collapsed(text, |c| out.push(c));
    out
}

#[cfg(test)]
mod tests {
    use super::fix_repetitions;

    /// Outputs of the reference's `detect_and_fix_repetitions`.
    #[test]
    fn loops_collapse_as_the_reference_collapses_them() {
        let cases = [
            ("plain text, nothing to fix.", "plain text, nothing to fix."),
            (&*format!("ok{}done", "a".repeat(25)), "okadone"),
            (
                &*format!("ok{}done", "a".repeat(20)),
                &*format!("ok{}done", "a".repeat(20)),
            ),
            (&*format!("so {}end", "ha ".repeat(22)), "so ha end"),
            (
                &*format!("{}tail {}", "嗯".repeat(30), "好的".repeat(25)),
                "嗯tail 好的",
            ),
        ];
        for (text, expected) in cases {
            assert_eq!(fix_repetitions(text), expected, "{text}");
        }
    }

    #[test]
    fn many_distinct_repeat_blocks_do_not_overflow_stack() {
        let mut input = String::new();
        let mut expected = String::new();
        for idx in 0..5_000usize {
            let pat = format!("p{idx:04}_");
            for _ in 0..20 {
                input.push_str(&pat);
            }
            input.push(' ');
            expected.push_str(&pat);
            expected.push(' ');
        }
        assert_eq!(fix_repetitions(&input), expected);
    }
}
