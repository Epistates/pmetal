//! Pure-std GSM8K answer extraction, normalization, exact match, and stop truncation.
//!
//! Matches the exact semantics of the standard 5-shot GSM8K regular expressions
//! without depending on the `regex` crate:
//!
//! - **strict**: first match of `#### (-?[0-9.,]+)`, trimmed (else `[invalid]`);
//! - **flexible**: last match of `(-?[$0-9.,]{2,})|(-?[0-9]+)`, trimmed (else `[invalid]`);
//! - **normalize**: remove `,`, then `$`, then `(?s).*#### `, then trailing `\.$`, then lowercase.

/// What an answer that matches no pattern is.
pub(crate) const INVALID: &str = "[invalid]";

/// The strings a generation stops at.
pub(crate) const STOP: [&str; 3] = ["Question:", "</s>", "<|im_end|>"];

#[inline]
fn is_strict_num_byte(b: u8) -> bool {
    b.is_ascii_digit() || b == b'.' || b == b','
}

#[inline]
fn is_flex_body_byte(b: u8) -> bool {
    b == b'$' || b.is_ascii_digit() || b == b'.' || b == b','
}

/// The answer after `#### `: the first match of `#### (-?[0-9.,]+)`, trimmed.
pub(crate) fn strict_answer(response: &str) -> String {
    const MARKER: &str = "#### ";
    let bytes = response.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = response[search..].find(MARKER) {
        let mut start = search + rel + MARKER.len();
        search = start;
        let num_start = start;
        if bytes.get(start) == Some(&b'-') {
            start += 1;
        }
        let mut end = start;
        while end < bytes.len() && is_strict_num_byte(bytes[end]) {
            end += 1;
        }
        if end > start {
            return response[num_start..end].trim().to_string();
        }
    }
    INVALID.to_string()
}

/// The last match of `(-?[$0-9.,]{2,})|(-?[0-9]+)` in `response`, trimmed.
pub(crate) fn flexible_answer(response: &str) -> String {
    let bytes = response.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut last: Option<(usize, usize)> = None;

    while i < len {
        let has_minus = bytes[i] == b'-';
        let body_start = if has_minus { i + 1 } else { i };
        if body_start < len && is_flex_body_byte(bytes[body_start]) {
            let mut end = body_start + 1;
            while end < len && is_flex_body_byte(bytes[end]) {
                end += 1;
            }
            if end - body_start >= 2 {
                last = Some((i, end));
                i = end;
                continue;
            }
            if bytes[body_start].is_ascii_digit() {
                last = Some((i, body_start + 1));
                i = body_start + 1;
                continue;
            }
        }
        i += 1;
    }

    match last {
        Some((start, end)) => response[start..end].trim().to_string(),
        None => INVALID.to_string(),
    }
}

/// Return the slice after the last `"#### "` once `,` and `$` are ignored,
/// with at most one trailing `'.'` byte (again ignoring `,` and `$`) removed
/// as a byte slice end index.
///
/// Because `','`, `'$'`, `' '`, `'#'`, and `'.'` are all ASCII bytes, scanning
/// byte-by-byte always yields valid UTF-8 char boundaries.
fn normalized_tail(text: &str) -> &str {
    const MARKER: [u8; 5] = *b"#### ";
    let bytes = text.as_bytes();
    let mut tail_start = 0usize;

    // Reverse scan for the last `#### ` ignoring `,` and `$` bytes.
    let mut i = bytes.len();
    let mut matched = MARKER.len();
    let mut end_after_marker = 0usize;
    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if b == b',' || b == b'$' {
            continue;
        }
        if b == MARKER[matched - 1] {
            if matched == MARKER.len() {
                end_after_marker = i + 1;
            }
            matched -= 1;
            if matched == 0 {
                tail_start = end_after_marker;
                break;
            }
        } else if b == b' ' {
            // Restart candidate marker at this space.
            matched = MARKER.len() - 1;
            end_after_marker = i + 1;
        } else {
            matched = MARKER.len();
        }
    }

    let tail = &text[tail_start..];
    let tbytes = tail.as_bytes();
    let mut j = tbytes.len();
    while j > 0 {
        j -= 1;
        let b = tbytes[j];
        if b == b',' || b == b'$' {
            continue;
        }
        if b == b'.' {
            return &tail[..j];
        }
        break;
    }
    tail
}

#[inline]
fn normalized_chars(text: &str) -> impl Iterator<Item = char> + '_ {
    normalized_tail(text)
        .chars()
        .filter(|&ch| ch != ',' && ch != '$')
        .flat_map(char::to_lowercase)
}

/// Whether `prediction` is `reference` by the task's exact match.
pub(crate) fn exact_match(prediction: &str, reference: &str) -> bool {
    normalized_chars(prediction).eq(normalized_chars(reference))
}

/// The text of a generation up to the first of `stops`.
pub(crate) fn truncate_at<'a>(text: &'a str, stops: &[&str]) -> &'a str {
    let end = stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
        .unwrap_or(text.len());
    &text[..end]
}
