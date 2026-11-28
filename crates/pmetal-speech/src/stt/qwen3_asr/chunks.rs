//! Long recordings, as the reference transcribes them: cut into chunks at the
//! quietest moment near each limit, each chunk transcribed alone, and the
//! transcripts joined.

use std::ops::Range;

/// The longest chunk the recognizer reads at once, in seconds.
pub(crate) const MAX_CHUNK_SECONDS: f64 = 1200.0;
/// The longest chunk when its words are timed: the aligner's reach.
pub(crate) const MAX_TIMED_CHUNK_SECONDS: f64 = 180.0;
/// A chunk of a split recording shorter than this is padded with silence.
pub(crate) const MIN_CHUNK_SECONDS: f64 = 0.5;

/// How far either side of a limit the cut may move, in seconds.
const SEARCH_SECONDS: f64 = 5.0;
/// The window over which loudness is summed, in seconds.
const WINDOW_SECONDS: f64 = 0.1;

/// The chunks of `audio` (`rate` Hz) no longer than `max_seconds`, as sample
/// ranges that join back into the whole: each cut is the quietest sample of
/// the quietest 100 ms within 5 s of the limit, as the reference's
/// `split_audio_into_chunks` cuts. A recording within the limit is one chunk.
pub(crate) fn split(audio: &[f32], rate: usize, max_seconds: f64) -> Vec<Range<usize>> {
    let total = audio.len();
    if total as f64 / rate as f64 <= max_seconds {
        return std::iter::once(0..total).collect();
    }
    let max_len = (max_seconds * rate as f64) as usize;
    let expand = (SEARCH_SECONDS * rate as f64) as usize;
    let mut chunks = Vec::new();
    let mut start = 0;
    while total - start > max_len {
        let cut = start + max_len;
        let left = start.max(cut.saturating_sub(expand));
        let right = total.min(cut);
        let boundary = quietest(audio, left..right, rate).unwrap_or(cut);
        let boundary = boundary.max(start + 1).min(total);
        chunks.push(start..boundary);
        start = boundary;
    }
    chunks.push(start..total);
    chunks
}

/// The quietest moment of `audio[range]` (`rate` Hz): the first quietest
/// sample of its first quietest 100 ms, as the reference cuts. `None` when
/// the range is no longer than that window.
pub(crate) fn quietest(audio: &[f32], range: Range<usize>, rate: usize) -> Option<usize> {
    let window = ((WINDOW_SECONDS * rate as f64) as usize).max(4);
    if range.len() <= window {
        return None;
    }
    let left = range.start;
    let loudness: Vec<f64> = audio[range].iter().map(|s| f64::from(s.abs())).collect();
    // The first quietest window, by a running sum.
    let mut sum: f64 = loudness[..window].iter().sum();
    let (mut quiet, mut at) = (sum, 0);
    for i in 1..=loudness.len() - window {
        sum += loudness[i + window - 1] - loudness[i - 1];
        if sum < quiet {
            (quiet, at) = (sum, i);
        }
    }
    // Its first quietest sample.
    let inner = loudness[at..at + window]
        .iter()
        .enumerate()
        .fold(
            (0, f64::INFINITY),
            |best, (i, &v)| if v < best.1 { (i, v) } else { best },
        )
        .0;
    Some(left + at + inner)
}

/// The mean magnitude of `audio`, 0 for none.
pub(crate) fn mean_level(audio: &[f32]) -> f64 {
    if audio.is_empty() {
        return 0.0;
    }
    audio.iter().map(|s| f64::from(s.abs())).sum::<f64>() / audio.len() as f64
}

/// A chunk's samples, padded with silence to [`MIN_CHUNK_SECONDS`] when the
/// recording was split and the chunk is shorter.
pub(crate) fn chunk_samples(
    audio: &[f32],
    range: Range<usize>,
    rate: usize,
    split: bool,
) -> Vec<f32> {
    let mut samples = audio[range].to_vec();
    let min_len = (MIN_CHUNK_SECONDS * rate as f64) as usize;
    if split && samples.len() < min_len {
        samples.resize(min_len, 0.0);
    }
    samples
}

/// `audio` scaled into `[-1, 1]` if its peak lies outside it, as the
/// reference normalizes a recording before reading it.
pub(crate) fn normalized(audio: &[f32]) -> std::borrow::Cow<'_, [f32]> {
    let has_non_finite = audio.iter().any(|s| !s.is_finite());
    let peak = audio
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .fold(0.0f32, |m, s| m.max(s.abs()));
    if !has_non_finite && peak <= 1.0 {
        return std::borrow::Cow::Borrowed(audio);
    }
    let denom = peak.max(1.0);
    std::borrow::Cow::Owned(
        audio
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    (s / denom).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect(),
    )
}

/// Whether `c` belongs to a script written without spaces between words.
fn unspaced(c: char) -> bool {
    matches!(
        u32::from(c),
        0x3000..=0x30FF       // CJK punctuation, kana
            | 0x3400..=0x4DBF // CJK extension A
            | 0x4E00..=0x9FFF // CJK unified ideographs
            | 0xAC00..=0xD7AF // Hangul syllables
            | 0xF900..=0xFAFF // CJK compatibility ideographs
            | 0xFF00..=0xFFEF // full-width forms
            | 0x2_0000..=0x2_FA1F
    )
}

/// The chunks' transcripts as one: a space between two chunks unless either
/// side of the join is written without spaces (Chinese, Japanese). The
/// reference joins with nothing, which runs English sentences together.
pub(crate) fn join(texts: &[String]) -> String {
    let mut joined = String::new();
    for text in texts.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
        let spaced = match (joined.chars().last(), text.chars().next()) {
            (Some(a), Some(b)) => !unspaced(a) && !unspaced(b),
            _ => false,
        };
        if spaced {
            joined.push(' ');
        }
        joined.push_str(text);
    }
    joined
}

/// The chunks' languages as one: in order, consecutive repeats and unknowns
/// dropped, comma-separated (`Chinese,English`), as the reference merges them.
pub(crate) fn merge_languages(languages: &[Option<String>]) -> Option<String> {
    let mut merged: Vec<&str> = Vec::new();
    for language in languages.iter().flatten().map(|l| l.trim()) {
        if !language.is_empty() && merged.last() != Some(&language) {
            merged.push(language);
        }
    }
    (!merged.is_empty()).then(|| merged.join(","))
}

#[cfg(test)]
mod tests {
    use super::{chunk_samples, join, merge_languages, normalized, split};

    #[test]
    fn a_recording_within_the_limit_is_one_chunk() {
        let whole: Vec<_> = std::iter::once(0..1000).collect();
        assert_eq!(split(&[0.1; 1000], 100, 10.0), whole);
    }

    #[test]
    fn a_long_recording_is_cut_at_its_quietest_moment_near_each_limit() {
        // 100 Hz, chunks of at most 30 s; silence at 27.5 s and 54 s.
        let rate = 100;
        let mut audio = vec![0.5f32; 70 * rate];
        audio[2750] = 0.0;
        for s in &mut audio[5390..5420] {
            *s = 0.01;
        }
        audio[5405] = 0.0;
        let chunks = split(&audio, rate, 30.0);
        assert_eq!(chunks, [0..2750, 2750..5405, 5405..7000]);
        // They join back into the whole.
        assert_eq!(chunks.iter().map(|c| c.len()).sum::<usize>(), audio.len());
    }

    #[test]
    fn short_chunks_of_a_split_recording_are_padded() {
        let audio = [0.2f32; 10];
        assert_eq!(chunk_samples(&audio, 0..10, 100, true).len(), 50);
        assert_eq!(chunk_samples(&audio, 0..10, 100, false).len(), 10);
    }

    #[test]
    fn a_peak_beyond_full_scale_is_scaled_down() {
        assert_eq!(&*normalized(&[0.5, -1.0]), &[0.5, -1.0]);
        assert_eq!(&*normalized(&[2.0, -4.0]), &[0.5, -1.0]);
    }

    #[test]
    fn transcripts_join_with_a_space_except_between_unspaced_scripts() {
        let texts = |t: &[&str]| t.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            join(&texts(&["It ends.", " The next ", ""])),
            "It ends. The next"
        );
        assert_eq!(join(&texts(&["你好。", "世界"])), "你好。世界");
        assert_eq!(join(&texts(&["pmetal", "很快"])), "pmetal很快");
    }

    #[test]
    fn languages_merge_in_order_without_repeats() {
        let langs = |l: &[Option<&str>]| l.iter().map(|x| x.map(str::to_owned)).collect::<Vec<_>>();
        assert_eq!(
            merge_languages(&langs(&[
                Some("Chinese"),
                Some("English"),
                Some("English"),
                None
            ])),
            Some("Chinese,English".into())
        );
        assert_eq!(merge_languages(&langs(&[None])), None);
    }
}
