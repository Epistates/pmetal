//! Time each word of a transcript you already have, with a
//! Qwen3-ForcedAligner release.
//!
//! ```text
//! cargo run --release -p pmetal-speech --example align -- \
//!     ALIGNER_DIR clip.wav English "The words the clip says."
//! ```
//!
//! With `--list FILE` in place of the clip, each line of `FILE` is
//! `AUDIO.wav<TAB>LANGUAGE<TAB>TRANSCRIPT`, and each clip prints as a line of
//! JSON: `{"file", "words": [{"word", "start", "end"}]}`.
//!
//! Japanese and Korean words need the `japanese-word-timings` and
//! `korean-word-timings` features.

use pmetal_speech::Qwen3ForcedAligner;
use pmetal_speech::stt::{MAX_LOCAL_CLIP_SECONDS, clip_from_bytes};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: align ALIGNER_DIR (AUDIO.wav LANGUAGE TRANSCRIPT | --list FILE)";
    let (Some(dir), Some(first)) = (args.next(), args.next()) else {
        return Err(usage.into());
    };
    let clips: Vec<(String, String, String)> = if first == "--list" {
        let list = std::fs::read_to_string(args.next().ok_or(usage)?)?;
        list.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let mut f = l.splitn(3, '\t');
                match (f.next(), f.next(), f.next()) {
                    (Some(a), Some(b), Some(c)) => Ok((a.into(), b.into(), c.into())),
                    _ => Err(format!("not AUDIO<TAB>LANGUAGE<TAB>TRANSCRIPT: {l}")),
                }
            })
            .collect::<Result<_, _>>()?
    } else {
        let (Some(language), Some(text)) = (args.next(), args.next()) else {
            return Err(usage.into());
        };
        vec![(first, language, text)]
    };

    let mut aligner = Qwen3ForcedAligner::from_dir(&PathBuf::from(dir))?;
    for (file, language, text) in clips {
        let audio = clip_from_bytes(&std::fs::read(&file)?, MAX_LOCAL_CLIP_SECONDS)?;
        let words = aligner.align(&audio, &text, Some(&language))?;
        let words: Vec<_> = words
            .iter()
            .map(|w| serde_json::json!({"word": w.word, "start": w.start, "end": w.end}))
            .collect();
        println!("{}", serde_json::json!({"file": file, "words": words}));
    }
    Ok(())
}
