//! Japanese and Korean split into words by Lindera, with a dictionary
//! embedded when the crate is built: UniDic for Japanese
//! (`japanese-word-timings`), mecab-ko-dic for Korean
//! (`korean-word-timings`).

use crate::error::{Result, SpeechError};
use lindera::dictionary::load_dictionary;
use lindera::mode::Mode;
use lindera::segmenter::Segmenter;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::LazyLock;

/// A dictionary loaded once, on first use.
type Loaded = LazyLock<std::result::Result<Segmenter, String>>;

fn load(uri: &str) -> std::result::Result<Segmenter, String> {
    load_dictionary(uri)
        .map(|dictionary| Segmenter::new(Mode::Normal, dictionary, None))
        .map_err(|e| format!("loading the {uri} dictionary: {e}"))
}

#[cfg(feature = "japanese-word-timings")]
static UNIDIC: Loaded = LazyLock::new(|| load("embedded://unidic"));

#[cfg(feature = "korean-word-timings")]
static KO_DIC: Loaded = LazyLock::new(|| load("embedded://ko-dic"));

/// The tokens of `text` as the segmenter splits it, as byte ranges of
/// `text`, every byte in one.
fn tokens(segmenter: &Loaded, text: &str) -> Result<Vec<Range<usize>>> {
    let segmenter = segmenter
        .as_ref()
        .map_err(|e| SpeechError::Config(e.clone()))?;
    Ok(segmenter
        .segment(Cow::Borrowed(text))
        .map_err(|e| SpeechError::Request(format!("splitting words: {e}")))?
        .into_iter()
        .map(|t| t.byte_start..t.byte_end)
        .collect())
}

/// Japanese `text` in words, as UniDic splits it.
#[cfg(feature = "japanese-word-timings")]
pub(crate) fn japanese(text: &str) -> Result<Vec<Range<usize>>> {
    tokens(&UNIDIC, text)
}

/// Korean `text` in morphemes, as mecab-ko-dic splits it.
#[cfg(feature = "korean-word-timings")]
pub(crate) fn korean(text: &str) -> Result<Vec<Range<usize>>> {
    tokens(&KO_DIC, text)
}
