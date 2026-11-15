//! The words a forced aligner times, and the repair of the times it gives.

use crate::error::Result;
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
    /// As the aligner reads it, kept to letters, digits and apostrophes
    /// (`stateoftheart`), in the pieces it times: the word whole, or a
    /// Japanese number's digits, or a Korean word's morphemes. The word runs
    /// from its first piece's start to its last piece's end.
    pub(crate) pieces: Vec<String>,
}

/// The words of `text`, spoken in `language` (Qwen3-ASR's name for it), as
/// the aligner times them: Japanese as UniDic splits it, Korean at its
/// spaces, each word timed by its morphemes, and every other language as
/// [`words`] splits it.
pub(crate) fn words_in(text: &str, language: Option<&str>) -> Result<Vec<Word>> {
    match language.map(str::to_ascii_lowercase).as_deref() {
        Some("japanese") => japanese(text),
        Some("korean") => korean(text),
        _ => Ok(words(text)),
    }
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
                pieces: vec![read],
            });
            continue;
        }
        // Each ideograph alone; the runs between them as they read.
        let mut run = String::new();
        let mut push = |word: String| {
            words.push(Word {
                written: word.clone(),
                pieces: vec![word],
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

/// What a dictionary's token holds, for joining tokens back into words.
#[cfg_attr(not(feature = "japanese-word-timings"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// Letters of a script written with spaces (`D`, `iPhone`): a run of
    /// them is one word, read whole.
    Letters,
    /// Digits: a run of them is one number, read a digit at a time.
    Digits,
    /// Anything else, a word of its own.
    Other,
}

#[cfg_attr(not(feature = "japanese-word-timings"), allow(dead_code))]
fn kind(read: &str) -> Kind {
    let letter = |c: char| c.is_alphabetic() && !is_cjk(c) && !is_kana(c) && !is_hangul(c);
    if read.chars().all(|c| c.is_numeric()) {
        Kind::Digits
    } else if read.chars().all(|c| letter(c) || c == '\'') {
        Kind::Letters
    } else {
        Kind::Other
    }
}

/// A kana, or the prolonged sound mark.
#[cfg_attr(not(feature = "japanese-word-timings"), allow(dead_code))]
fn is_kana(c: char) -> bool {
    matches!(u32::from(c), 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F)
}

/// A Hangul syllable or jamo.
#[cfg_attr(not(feature = "japanese-word-timings"), allow(dead_code))]
fn is_hangul(c: char) -> bool {
    matches!(u32::from(c), 0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F)
}

/// The words of Japanese `text` from the byte ranges a dictionary split it
/// into, every byte in one. A token with no letter or digit (punctuation,
/// space) separates words; an apostrophe joins the token after it; a run of
/// tokens of Latin letters with nothing between them (`D`, `V`, `D`) is one
/// word, read whole, and a run of digits one number, its digits read one at
/// a time, as the reference reads them.
#[cfg_attr(not(feature = "japanese-word-timings"), allow(dead_code))]
fn join_tokens(text: &str, tokens: &[std::ops::Range<usize>]) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    // The last word's kind and where it ends, while the next token may join it.
    let mut open: Option<(Kind, usize)> = None;
    let mut apostrophes = String::new();
    for range in tokens {
        let token = &text[range.clone()];
        let kept: Vec<_> = KEPT.find_iter(token).collect();
        let (Some(first), Some(last)) = (kept.first(), kept.last()) else {
            open = None;
            continue;
        };
        let read: String = kept.iter().map(|m| m.as_str()).collect();
        if read.chars().all(|c| c == '\'') {
            apostrophes.push_str(&read);
            continue;
        }
        let written = &token[first.start()..last.end()];
        let kind = kind(&read);
        match (open, words.last_mut()) {
            (Some((open_kind, end)), Some(word))
                if open_kind == kind
                    && end == range.start
                    && kind != Kind::Other
                    && apostrophes.is_empty() =>
            {
                word.written.push_str(written);
                match (kind, word.pieces.last_mut()) {
                    (Kind::Letters, Some(piece)) => piece.push_str(&read),
                    _ => word.pieces.push(read),
                }
            }
            _ => {
                let apostrophes = std::mem::take(&mut apostrophes);
                words.push(Word {
                    written: format!("{apostrophes}{written}"),
                    pieces: vec![format!("{apostrophes}{read}")],
                });
            }
        }
        open = Some((kind, range.end));
    }
    if !apostrophes.is_empty()
        && let Some(word) = words.last_mut()
    {
        word.written.push_str(&apostrophes);
        if let Some(piece) = word.pieces.last_mut() {
            piece.push_str(&apostrophes);
        }
    }
    words
}

/// `read`, a word as the aligner reads it, in the pieces a dictionary split
/// it into; an apostrophe joins the piece after it.
#[cfg_attr(not(feature = "korean-word-timings"), allow(dead_code))]
fn pieces_of(read: &str, tokens: &[std::ops::Range<usize>]) -> Vec<String> {
    let mut pieces: Vec<String> = Vec::new();
    let mut apostrophes = String::new();
    for range in tokens {
        let token = &read[range.clone()];
        if token.chars().all(|c| c == '\'') {
            apostrophes.push_str(token);
        } else if !token.is_empty() {
            pieces.push(format!("{}{token}", std::mem::take(&mut apostrophes)));
        }
    }
    match pieces.last_mut() {
        Some(piece) => piece.push_str(&apostrophes),
        None if !apostrophes.is_empty() => pieces.push(apostrophes),
        None => {}
    }
    pieces
}

#[cfg(feature = "japanese-word-timings")]
fn japanese(text: &str) -> Result<Vec<Word>> {
    Ok(join_tokens(text, &super::dictionary::japanese(text)?))
}

#[cfg(not(feature = "japanese-word-timings"))]
fn japanese(_: &str) -> Result<Vec<Word>> {
    Err(crate::error::SpeechError::Request(
        "word timings for Japanese need pmetal built with the `japanese-word-timings` feature, \
         whose dictionary splits Japanese into words"
            .into(),
    ))
}

/// Korean words at its spaces, as it is written, each in the morphemes the
/// aligner times it by: its timings follow the reference's more closely
/// than whole words' do.
#[cfg(feature = "korean-word-timings")]
fn korean(text: &str) -> Result<Vec<Word>> {
    words(text)
        .into_iter()
        .map(|word| {
            let read = word.pieces.concat();
            let pieces = pieces_of(&read, &super::dictionary::korean(&read)?);
            Ok(Word {
                written: word.written,
                pieces: if pieces.is_empty() {
                    vec![read]
                } else {
                    pieces
                },
            })
        })
        .collect()
}

#[cfg(not(feature = "korean-word-timings"))]
fn korean(_: &str) -> Result<Vec<Word>> {
    Err(crate::error::SpeechError::Request(
        "word timings for Korean need pmetal built with the `korean-word-timings` feature, \
         whose dictionary splits Korean words into the morphemes they are timed by"
            .into(),
    ))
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
    use super::{fix_timestamps, join_tokens, pieces_of, words, words_in};
    use std::ops::Range;

    fn split(text: &str) -> (Vec<String>, Vec<String>) {
        words(text)
            .into_iter()
            .map(|w| (w.written, w.pieces.concat()))
            .unzip()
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

    /// `parts` laid end to end, and each one's byte range: a dictionary's
    /// tokens.
    fn laid(parts: &[&str]) -> (String, Vec<Range<usize>>) {
        let mut text = String::new();
        let ranges = parts
            .iter()
            .map(|part| {
                let start = text.len();
                text.push_str(part);
                start..text.len()
            })
            .collect();
        (text, ranges)
    }

    /// Japanese tokens as UniDic gives them, joined into words: Latin
    /// letters run into one word read whole, digits into one number read a
    /// digit at a time (as the reference reads them), punctuation between.
    #[test]
    fn japanese_tokens_join_into_words() {
        let (text, tokens) = laid(&[
            "D", "V", "D", "と", "、", "1", "9", "2", "3", "年", "に", "iPhone", "を", "'", "買う",
            "'", "C", "D", " ", "R", "O", "M",
        ]);
        let words = join_tokens(&text, &tokens);
        let written: Vec<_> = words.iter().map(|w| w.written.as_str()).collect();
        assert_eq!(
            written,
            [
                "DVD", "と", "1923", "年", "に", "iPhone", "を", "'買う", "'CD", "ROM"
            ]
        );
        let pieces: Vec<_> = words.iter().map(|w| w.pieces.join("|")).collect();
        assert_eq!(
            pieces,
            [
                "DVD", "と", "1|9|2|3", "年", "に", "iPhone", "を", "'買う", "'CD", "ROM"
            ]
        );
    }

    #[test]
    fn an_apostrophe_joins_the_piece_after_it() {
        let (read, tokens) = laid(&["'", "적대", "적"]);
        assert_eq!(pieces_of(&read, &tokens), ["'적대", "적"]);
        let (read, tokens) = laid(&["환경", "'", "에서", "'"]);
        assert_eq!(pieces_of(&read, &tokens), ["환경", "'에서'"]);
    }

    #[test]
    fn other_languages_split_at_spaces() {
        let words = words_in("Hello there", Some("English")).expect("split");
        assert_eq!(words, super::words("Hello there"));
        let words = words_in("你好", None).expect("split");
        assert_eq!(words.len(), 2);
    }

    #[cfg(not(feature = "japanese-word-timings"))]
    #[test]
    fn japanese_without_its_dictionary_is_refused_by_name() {
        let err = words_in("今日は", Some("Japanese")).expect_err("refused");
        assert!(err.to_string().contains("japanese-word-timings"), "{err}");
    }

    #[cfg(not(feature = "korean-word-timings"))]
    #[test]
    fn korean_without_its_dictionary_is_refused_by_name() {
        let err = words_in("오늘은", Some("korean")).expect_err("refused");
        assert!(err.to_string().contains("korean-word-timings"), "{err}");
    }

    /// With the reference's own splitter (nagisa), the sentence splits the
    /// same, except that a number is one word.
    #[cfg(feature = "japanese-word-timings")]
    #[test]
    fn japanese_splits_as_unidic_splits_it() {
        let words = words_in(
            "今日はとても良い天気ですね。DVDを1923年に買いました。",
            Some("Japanese"),
        )
        .expect("split");
        let written: Vec<_> = words.iter().map(|w| w.written.as_str()).collect();
        assert_eq!(
            written,
            [
                "今日",
                "は",
                "とても",
                "良い",
                "天気",
                "です",
                "ね",
                "DVD",
                "を",
                "1923",
                "年",
                "に",
                "買い",
                "まし",
                "た"
            ]
        );
    }

    /// Korean words are its spaced words, timed by their morphemes.
    #[cfg(feature = "korean-word-timings")]
    #[test]
    fn korean_words_are_timed_by_their_morphemes() {
        let words = words_in(
            "오늘은 날씨가 정말 좋네요. 학교에서 친구를 만났습니다.",
            Some("Korean"),
        )
        .expect("split");
        let written: Vec<_> = words.iter().map(|w| w.written.as_str()).collect();
        assert_eq!(
            written,
            [
                "오늘은",
                "날씨가",
                "정말",
                "좋네요",
                "학교에서",
                "친구를",
                "만났습니다"
            ]
        );
        let pieces: Vec<_> = words.iter().map(|w| w.pieces.join("|")).collect();
        assert_eq!(
            pieces,
            [
                "오늘|은",
                "날씨|가",
                "정말",
                "좋|네요",
                "학교|에서",
                "친구|를",
                "만났|습니다"
            ]
        );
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
