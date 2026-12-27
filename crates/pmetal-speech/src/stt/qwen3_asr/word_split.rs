//! Pure-`std` multilingual word splitting and monotonic timestamp repair for
//! Qwen3-ForcedAligner.

/// Maximum timestamp sequence length repaired using stack scratch buffers.
const STACK_TIMESTAMPS: usize = 256;

/// A word of a transcript.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Word {
    /// As written, without the punctuation around it: `state-of-the-art`.
    pub(crate) written: String,
    /// As the aligner reads it, kept to letters, digits and apostrophes
    /// (`stateoftheart`), in the pieces it times: the word whole, or a
    /// Japanese number's digits, or a Korean word's morphemes. The word runs
    /// from its first piece's start to its last piece's end.
    pub(crate) pieces: Vec<String>,
}

/// Whether the aligner keeps `c` inside a word: letters, digits, or `'`.
fn is_kept(c: char) -> bool {
    c.is_alphanumeric() || c == '\''
}

/// What separates words: whitespace, and the dashes that join two words in
/// running text (en, em, the horizontal bar) where a hyphen makes one word.
fn is_separator(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{2013}' | '\u{2014}' | '\u{2015}')
}

/// A CJK ideograph, which the aligner times on its own.
pub(crate) fn is_cjk(c: char) -> bool {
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

/// Summary of the kept characters in a single segment, computed without
/// heap allocation.
struct SegmentSpan {
    start: usize,
    end: usize,
    kept_bytes: usize,
    has_cjk: bool,
    word_count: usize,
}

fn inspect_segment(segment: &str) -> Option<SegmentSpan> {
    let mut start = None;
    let mut end = 0usize;
    let mut kept_bytes = 0usize;
    let mut has_cjk = false;
    let mut in_run = false;
    let mut word_count = 0usize;
    for (idx, ch) in segment.char_indices() {
        if is_kept(ch) {
            if start.is_none() {
                start = Some(idx);
            }
            let len = ch.len_utf8();
            end = idx + len;
            kept_bytes += len;
            if is_cjk(ch) {
                has_cjk = true;
                in_run = false;
                word_count += 1;
            } else if !in_run {
                in_run = true;
                word_count += 1;
            }
        }
    }
    let start = start?;
    Some(SegmentSpan {
        start,
        end,
        kept_bytes,
        has_cjk,
        word_count: if has_cjk { word_count } else { 1 },
    })
}

/// Copy kept characters from `span` into an exact-sized `String`.
fn copy_kept(span: &str, kept_bytes: usize) -> String {
    if kept_bytes == span.len() {
        return span.to_owned();
    }
    let mut out = String::with_capacity(kept_bytes);
    for ch in span.chars() {
        if is_kept(ch) {
            out.push(ch);
        }
    }
    out
}

/// Extract the trimmed written span and concatenated aligner-read text
/// (letters, digits, and apostrophes) for a segment, or `None` if it holds
/// none of them.
pub(crate) fn extract_kept(segment: &str) -> Option<(&str, String)> {
    let span = inspect_segment(segment)?;
    let written = &segment[span.start..span.end];
    let read = copy_kept(written, span.kept_bytes);
    Some((written, read))
}

/// Push a non-CJK run of kept characters directly into `out`.
fn flush_run(
    out: &mut Vec<Word>,
    segment: &str,
    run_start: &mut Option<usize>,
    run_end: usize,
    run_kept_bytes: &mut usize,
) {
    if let Some(rs) = run_start.take() {
        let word = copy_kept(&segment[rs..run_end], *run_kept_bytes);
        *run_kept_bytes = 0;
        out.push(Word {
            written: word.clone(),
            pieces: vec![word],
        });
    }
}

/// The words of `text`, for a language written with spaces (and Chinese),
/// as the reference splits them: at whitespace, every CJK ideograph a word
/// of its own. Unlike the reference, en and em dashes separate words too,
/// where it times `right—quite` as one word, `rightquite`.
pub(crate) fn words(text: &str) -> Vec<Word> {
    let total_words: usize = text
        .split(is_separator)
        .filter_map(inspect_segment)
        .map(|s| s.word_count)
        .sum();
    if total_words == 0 {
        return Vec::new();
    }
    let mut words = Vec::with_capacity(total_words);
    for segment in text.split(is_separator) {
        let Some(span) = inspect_segment(segment) else {
            continue;
        };
        let written = &segment[span.start..span.end];
        if !span.has_cjk {
            let read = copy_kept(written, span.kept_bytes);
            words.push(Word {
                written: written.to_owned(),
                pieces: vec![read],
            });
            continue;
        }
        // Each ideograph alone; the runs between them as they read.
        let mut run_start = None;
        let mut run_end = 0usize;
        let mut run_kept_bytes = 0usize;
        for (idx, ch) in written.char_indices() {
            if !is_kept(ch) {
                continue;
            }
            if is_cjk(ch) {
                flush_run(
                    &mut words,
                    written,
                    &mut run_start,
                    run_end,
                    &mut run_kept_bytes,
                );
                let mut ideograph = String::with_capacity(ch.len_utf8());
                ideograph.push(ch);
                words.push(Word {
                    written: ideograph.clone(),
                    pieces: vec![ideograph],
                });
            } else {
                if run_start.is_none() {
                    run_start = Some(idx);
                }
                let len = ch.len_utf8();
                run_end = idx + len;
                run_kept_bytes += len;
            }
        }
        flush_run(
            &mut words,
            written,
            &mut run_start,
            run_end,
            &mut run_kept_bytes,
        );
    }
    words
}

/// Fill non-standing timestamp gaps directly into an exact-sized `Vec<i64>`,
/// reading standing anchor values from `times` without cloning the input slice.
fn fill_gaps(times: &[f64], is_standing: impl Fn(usize) -> bool) -> Vec<i64> {
    let n = times.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if is_standing(i) {
            out.push(times[i] as i64);
            i += 1;
            continue;
        }
        let j = (i..n).find(|&k| is_standing(k)).unwrap_or(n);
        let left = (i > 0).then(|| times[i - 1]);
        let right = (j < n).then(|| times[j]);
        let gap = j - i;
        for (offset, &t) in times[i..j].iter().enumerate() {
            let k = i + offset;
            let val = match (left, right) {
                (Some(l), Some(r)) if gap <= 2 => {
                    if k + 1 - i <= j - k {
                        l
                    } else {
                        r
                    }
                }
                (Some(l), Some(r)) => l + (r - l) / (gap + 1) as f64 * (k - i + 1) as f64,
                (Some(l), None) => l,
                (None, Some(r)) => r,
                // Every time stands in a run of at least one.
                (None, None) => t,
            };
            out.push(val as i64);
        }
        i = j;
    }
    out
}

/// Repair times (ms) that run backwards, as the reference does: the longest
/// non-decreasing run stands; a gap of one or two times takes its nearer
/// standing neighbour (the earlier on a tie), a longer gap is spread evenly
/// between its neighbours. Whole milliseconds, truncated.
pub(crate) fn fix_timestamps(times: &[f64]) -> Vec<i64> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }
    // Longest non-decreasing subsequence, earliest-ending on ties.
    if n <= STACK_TIMESTAMPS {
        let mut length = [1u16; STACK_TIMESTAMPS];
        let mut parent = [u16::MAX; STACK_TIMESTAMPS];
        let mut best_len = 1u16;
        let mut best_at = 0usize;
        for i in 1..n {
            let ti = times[i];
            let mut li = 1u16;
            let mut pi = u16::MAX;
            for j in 0..i {
                if times[j] <= ti {
                    let cand = length[j] + 1;
                    if cand > li {
                        li = cand;
                        pi = j as u16;
                    }
                }
            }
            length[i] = li;
            parent[i] = pi;
            if li > best_len {
                best_len = li;
                best_at = i;
            }
        }
        let mut standing = [0u64; STACK_TIMESTAMPS / 64];
        let mut at = best_at;
        loop {
            standing[at / 64] |= 1u64 << (at % 64);
            let p = parent[at];
            if p == u16::MAX {
                break;
            }
            at = usize::from(p);
        }
        return fill_gaps(times, |k| (standing[k / 64] & (1u64 << (k % 64))) != 0);
    }

    let mut length = vec![1usize; n];
    let mut parent = vec![usize::MAX; n];
    let mut best_len = 1usize;
    let mut best_at = 0usize;
    for i in 1..n {
        let ti = times[i];
        let mut li = 1usize;
        let mut pi = usize::MAX;
        for j in 0..i {
            if times[j] <= ti {
                let cand = length[j] + 1;
                if cand > li {
                    li = cand;
                    pi = j;
                }
            }
        }
        length[i] = li;
        parent[i] = pi;
        if li > best_len {
            best_len = li;
            best_at = i;
        }
    }
    let mut standing = vec![0u64; n.div_ceil(64)];
    let mut at = best_at;
    loop {
        standing[at / 64] |= 1u64 << (at % 64);
        match parent[at] {
            usize::MAX => break,
            p => at = p,
        }
    }
    fill_gaps(times, |k| (standing[k / 64] & (1u64 << (k % 64))) != 0)
}
