//! How alike recordings sound, to a Qwen3-TTS Base model's speaker encoder:
//! for instance, lines spoken by a fine-tuned or cloned voice against
//! recordings of the speaker it learned.
//!
//! ```text
//! cargo run --release -p pmetal-speech --example voice_similarity -- \
//!     BASE_MODEL_DIR --reference SPEAKER.txt CANDIDATES.txt [MORE.txt...]
//! ```
//!
//! Each list names recordings (WAV, FLAC, MP3, M4A, ...), one path a line.
//! The speaker's recordings are averaged into one speaker vector; each
//! candidate list prints as a line of JSON: the mean, least and greatest
//! cosine similarity of its recordings' vectors to that one.

use pmetal_runtime::compat::Dtype;
use pmetal_speech::Qwen3Tts;
use std::path::{Path, PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: voice_similarity BASE_MODEL_DIR --reference SPEAKER.txt CANDIDATES.txt...";
    let mut args = std::env::args().skip(1);
    let (Some(dir), Some(flag), Some(reference)) = (args.next(), args.next(), args.next()) else {
        return Err(usage.into());
    };
    if flag != "--reference" {
        return Err(usage.into());
    }
    let candidates: Vec<String> = args.collect();
    if candidates.is_empty() {
        return Err(usage.into());
    }
    let tts = Qwen3Tts::from_dir_as(Path::new(&dir), Dtype::Float32)?;
    let vectors = |list: &str| -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        read_list(list)?
            .iter()
            .map(|path| {
                let bytes = std::fs::read(path)?;
                let wav = pmetal_vocoder::audio::read_audio(&bytes, 600.0)?;
                let voice = tts.clone_voice(&wav.mono(), wav.sample_rate)?;
                let vector = voice.embedding().as_dtype(Dtype::Float32);
                Ok(vector.as_slice::<f32>().to_vec())
            })
            .collect()
    };
    let speaker = vectors(&reference)?;
    let width = speaker[0].len();
    let mut centroid = vec![0.0f32; width];
    for vector in &speaker {
        for (c, v) in centroid.iter_mut().zip(vector) {
            *c += v / speaker.len() as f32;
        }
    }
    for list in &candidates {
        let scores: Vec<f32> = vectors(list)?
            .iter()
            .map(|v| cosine(v, &centroid))
            .collect();
        let mean = scores.iter().sum::<f32>() / scores.len() as f32;
        let least = scores.iter().copied().fold(f32::INFINITY, f32::min);
        let greatest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!(
            "{}",
            serde_json::json!({
                "list": list,
                "recordings": scores.len(),
                "mean": mean,
                "least": least,
                "greatest": greatest,
            })
        );
    }
    Ok(())
}

fn read_list(list: &str) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let paths: Vec<PathBuf> = std::fs::read_to_string(list)?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .collect();
    if paths.is_empty() {
        return Err(format!("{list} names no recordings").into());
    }
    Ok(paths)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b)).max(f32::MIN_POSITIVE)
}
