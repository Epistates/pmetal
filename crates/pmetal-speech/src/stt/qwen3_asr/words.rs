//! The words a forced aligner times, and the repair of the times it gives.

use regex::Regex;
use std::sync::LazyLock;

/// Letters, digits and apostrophes: what the aligner reads of a word.
static KEPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{L}\p{N}']+").expect("a valid pattern"));

/// What separates words: whitespace, and the dashes that join two words in
/// running text (en, em, the horizontal bar) where a hyphen makes one word.
static SEPARATOR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\s\u{2013}\u{2014}\u{2015}]+").expect("a valid pattern"));

/// A CJK ideograph, which the aligner times on its own.
fn is_cjk(c: char) -> bool {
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

/// A word of a transcript.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Word {
    /// As written, without the punctuation around it: `state-of-the-art`.
    pub(crate) written: String,
    /// As the aligner reads it, kept to letters, digits and apostrophes:
    /// `stateoftheart`.
    pub(crate) read: String,
}

/// The words of `text`, for a language written with spaces (and Chinese),
/// as the reference splits them: at whitespace, every CJK ideograph a word
/// of its own. Unlike the reference, en and em dashes separate words too,
/// where it times `right—quite` as one word, `rightquite`.
pub(crate) fn words(text: &str) -> Vec<Word> {
    let mut words = Vec::new();
    for segment in SEPARATOR.split(text) {
        let kept: Vec<_> = KEPT.find_iter(segment).collect();
        let (Some(first), Some(last)) = (kept.first(), kept.last()) else {
            continue;
        };
        let read: String = kept.iter().map(|m| m.as_str()).collect();
        if !read.chars().any(is_cjk) {
            words.push(Word {
                written: segment[first.start()..last.end()].to_owned(),
                read,
            });
            continue;
        }
        // Each ideograph alone; the runs between them as they read.
        let mut run = String::new();
        let mut push = |word: String| {
            words.push(Word {
                written: word.clone(),
                read: word,
            })
        };
        for c in read.chars() {
            if is_cjk(c) {
                if !run.is_empty() {
                    push(std::mem::take(&mut run));
                }
                push(c.to_string());
            } else {
                run.push(c);
            }
        }
        if !run.is_empty() {
            push(run);
        }
    }
    words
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
    // The longest non-decreasing subsequence, the earliest on ties.
    let mut length = vec![1usize; n];
    let mut parent = vec![usize::MAX; n];
    for i in 1..n {
        for j in 0..i {
            if times[j] <= times[i] && length[j] + 1 > length[i] {
                length[i] = length[j] + 1;
                parent[i] = j;
            }
        }
    }
    let longest = *length.iter().max().expect("not empty");
    let mut at = length.iter().position(|&l| l == longest).expect("present");
    let mut standing = vec![false; n];
    loop {
        standing[at] = true;
        match parent[at] {
            usize::MAX => break,
            p => at = p,
        }
    }

    let mut fixed = times.to_vec();
    let mut i = 0;
    while i < n {
        if standing[i] {
            i += 1;
            continue;
        }
        let j = (i..n).find(|&k| standing[k]).unwrap_or(n);
        let left = (0..i).rev().find(|&k| standing[k]).map(|k| fixed[k]);
        let right = (j..n).find(|&k| standing[k]).map(|k| fixed[k]);
        let gap = j - i;
        for (k, time) in fixed.iter_mut().enumerate().take(j).skip(i) {
            *time = match (left, right) {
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
                (None, None) => *time,
            };
        }
        i = j;
    }
    fixed.into_iter().map(|t| t as i64).collect()
}

#[cfg(test)]
mod tests {
    use super::{fix_timestamps, words};

    fn split(text: &str) -> (Vec<String>, Vec<String>) {
        words(text).into_iter().map(|w| (w.written, w.read)).unzip()
    }

    /// The words the aligner reads are the reference's `encode_timestamp`
    /// words; the written ones keep their inner punctuation.
    #[test]
    fn words_read_as_the_reference_reads_them() {
        let (written, read) =
            split("Open TurboClipboard, then run `pmetal serve` -- it's 2x faster!");
        let expected = [
            "Open",
            "TurboClipboard",
            "then",
            "run",
            "pmetal",
            "serve",
            "it's",
            "2x",
            "faster",
        ];
        assert_eq!(read, expected);
        assert_eq!(written, expected);
        assert_eq!(split("  ... --- "), (vec![], vec![]));
        // Ideographs are words of their own; Latin runs between them stay whole.
        let (written, read) = split("我用pmetal转写");
        assert_eq!(read, ["我", "用", "pmetal", "转", "写"]);
        assert_eq!(written, read);
        assert_eq!(split("café naïve").1, ["café", "naïve"]);
        let (written, read) = split("a state-of-the-art \"3.14\" run.");
        assert_eq!(read, ["a", "stateoftheart", "314", "run"]);
        assert_eq!(written, ["a", "state-of-the-art", "3.14", "run"]);
    }

    #[test]
    fn dashes_between_words_separate_them() {
        // The reference reads `rightquite` and `thisor`.
        let (written, read) = split("Madame was right\u{2014}quite right, this\u{2013}or that");
        assert_eq!(
            read,
            [
                "Madame", "was", "right", "quite", "right", "this", "or", "that"
            ]
        );
        assert_eq!(written, read);
    }

    /// Times and their repair by the reference's `fix_timestamp`.
    #[test]
    fn times_are_repaired_as_the_reference_repairs_them() {
        let cases: [(&[f64], &[i64]); 8] = [
            (&[0.0, 80.0, 80.0, 160.0], &[0, 80, 80, 160]),
            // A stray between 80 and 240 takes the left on the tie.
            (&[0.0, 80.0, 999.0, 240.0, 320.0], &[0, 80, 80, 240, 320]),
            // Two runs of four tie; the one that ends first stands.
            (
                &[0.0, 80.0, 900.0, 950.0, 240.0, 320.0],
                &[0, 80, 900, 950, 950, 950],
            ),
            // Three strays are spread between 100 and 500.
            (
                &[0.0, 100.0, 9.0, 8.0, 7.0, 500.0, 600.0],
                &[0, 100, 200, 300, 400, 500, 600],
            ),
            (&[900.0, 0.0, 80.0, 160.0], &[0, 0, 80, 160]),
            (
                &[0.0, 80.0, 160.0, 1.0, 2.0, 3.0, 240.0, 5.0],
                &[0, 0, 1, 1, 2, 3, 240, 240],
            ),
            (&[5.0, 4.0, 3.0, 2.0, 1.0], &[5, 5, 5, 5, 5]),
            (
                &[0.0, 300.0, 10.0, 20.0, 30.0, 40.0, 50.0],
                &[0, 0, 10, 20, 30, 40, 50],
            ),
        ];
        for (times, expected) in cases {
            assert_eq!(fix_timestamps(times), expected, "{times:?}");
        }
        assert_eq!(fix_timestamps(&[]), Vec::<i64>::new());
    }
}
