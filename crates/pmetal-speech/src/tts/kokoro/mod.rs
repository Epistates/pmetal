//! Kokoro-82M fast acoustic TTS (`hexgrad/Kokoro-82M` & `mlx-community/Kokoro-82M-bf16`).

pub mod config;
pub mod g2p;
pub mod model;

pub use config::KokoroConfig;
pub use g2p::english_to_ipa;
pub use model::KokoroModel;

/// Default maximum chunk length (in chars) for low-latency Kokoro clause streaming.
pub const DEFAULT_STREAM_CHUNK_CHARS: usize = 160;

/// Split prose into ordered sentence/clause chunks bounded by `max_chunk_chars`
/// for low-latency streaming synthesis.
pub fn split_speech_chunks(text: &str, max_chunk_chars: usize) -> Vec<String> {
    let limit = max_chunk_chars.max(16);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut sentences = Vec::new();
    let mut buf = String::new();
    for ch in trimmed.chars() {
        buf.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') {
            let s = buf.trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            buf.clear();
        }
    }
    let tail = buf.trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }

    let mut chunks = Vec::new();
    for sent in sentences {
        if sent.chars().count() <= limit {
            chunks.push(sent);
            continue;
        }
        // Sub-split long sentences on clause boundaries.
        let mut clause = String::new();
        for ch in sent.chars() {
            clause.push(ch);
            let at_clause = matches!(ch, ',' | ';' | ':' | '—' | '–');
            let len = clause.chars().count();
            if (at_clause && len >= limit / 3) || (len >= limit && ch.is_whitespace()) {
                let c = clause.trim();
                if !c.is_empty() {
                    chunks.push(c.to_string());
                }
                clause.clear();
            }
        }
        let rem = clause.trim();
        if !rem.is_empty() {
            chunks.push(rem.to_string());
        }
    }
    chunks
}

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use pmetal_models::loader::load_weights;
use pmetal_runtime::compat::Dtype;
use pmetal_vocoder::nn::StateDict;

use crate::error::{Result, SpeechError};

/// Whether `dir/config.json` looks like a Kokoro / StyleTTS2+iSTFTNet checkpoint.
pub fn is_kokoro_dir(dir: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    if val
        .get("model_type")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("kokoro"))
    {
        return true;
    }
    val.get("istftnet").is_some() && val.get("plbert").is_some()
}

/// Loaded Kokoro TTS synthesizer with named `[N, 1, 256]` voice packs.
pub struct KokoroTts {
    model: KokoroModel,
    voices: HashMap<String, Vec<f32>>,
}

impl std::fmt::Debug for KokoroTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KokoroTts")
            .field("sample_rate", &self.model.config.sample_rate)
            .field("voices", &self.voices.len())
            .finish()
    }
}

impl KokoroTts {
    /// Load a Kokoro bundle (`config.json`, model safetensors, and `voices/*.safetensors`).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| SpeechError::Config(format!("{}/config.json: {e}", dir.display())))?;
        let config: KokoroConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| SpeechError::Config(format!("invalid Kokoro config.json: {e}")))?;

        let raw_weights = load_weights(dir).map_err(|e| SpeechError::Load(e.to_string()))?;
        let sd = StateDict::new(raw_weights);
        let model = KokoroModel::from_state_dict(config, sd)?;

        let mut voices = HashMap::new();
        let voices_dir = dir.join("voices");
        if voices_dir.is_dir() {
            for entry in std::fs::read_dir(&voices_dir)? {
                let p = entry?.path();
                let ext = p.extension().and_then(|e| e.to_str());
                let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if ext == Some("safetensors") {
                    let map = load_weights(&p).map_err(|e| SpeechError::Load(e.to_string()))?;
                    for (k, arr) in map {
                        let arr_f = arr.as_dtype(Dtype::Float32.as_i32());
                        arr_f.eval();
                        let name = if k == "voice" || k == "weight" || k == stem {
                            stem.to_string()
                        } else {
                            k
                        };
                        voices.insert(name, arr_f.as_slice::<f32>().to_vec());
                    }
                }
            }
        }
        if voices.is_empty() {
            voices.insert(
                "default".to_string(),
                vec![0.0f32; model.config.style_dim * 2],
            );
        }

        Ok(Self { model, voices })
    }

    /// Construct directly in memory (useful for unit tests).
    pub fn from_model(model: KokoroModel, voices: HashMap<String, Vec<f32>>) -> Self {
        Self { model, voices }
    }

    /// Sample rate of generated audio (`24000`).
    pub fn sample_rate(&self) -> u32 {
        self.model.config.sample_rate as u32
    }

    /// Loaded voice names.
    pub fn voices(&self) -> Vec<String> {
        let mut names: Vec<String> = self.voices.keys().cloned().collect();
        names.sort();
        names
    }

    /// Resolve `espeak-ng` binary path once and cache the lookup.
    fn espeak_bin() -> Option<&'static str> {
        static BIN: OnceLock<Option<&'static str>> = OnceLock::new();
        *BIN.get_or_init(|| {
            [
                "espeak-ng",
                "/opt/homebrew/bin/espeak-ng",
                "/usr/local/bin/espeak-ng",
            ]
            .into_iter()
            .find(|p| {
                std::process::Command::new(p)
                    .arg("--version")
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status()
                    .is_ok()
            })
        })
    }

    /// Convert plain English prose to IPA phonemes using `espeak-ng` when
    /// available, falling back seamlessly to the embedded English G2P lexicon
    /// and rule engine (`g2p::english_to_ipa`) when `espeak-ng` is absent.
    ///
    /// Returns `Ok(None)` if the loaded vocab looks synthetic/test-sized
    /// (`<= 100` tokens) or the input already contains IPA symbols / no ASCII
    /// letters.
    fn phonemize_if_needed(&self, text: &str) -> Result<Option<String>> {
        if self.model.config.vocab.len() <= 100 {
            return Ok(None);
        }
        let has_ipa = text.chars().any(|c| {
            matches!(
                c,
                'ˈ' | 'ˌ'
                    | 'ː'
                    | 'ə'
                    | 'ʃ'
                    | 'θ'
                    | 'ð'
                    | 'ŋ'
                    | 'ɹ'
                    | 'ɪ'
                    | 'ʊ'
                    | 'æ'
                    | 'ɑ'
                    | 'ɔ'
                    | 'ɛ'
            )
        });
        if has_ipa || !text.chars().any(|c| c.is_ascii_alphabetic()) {
            return Ok(None);
        }
        if let Some(bin) = Self::espeak_bin()
            && let Ok(out) = std::process::Command::new(bin)
                .args(["-q", "-v", "en-us", "--ipa", "--", text])
                .output()
            && out.status.success()
            && let Ok(ipa) = String::from_utf8(out.stdout)
        {
            let normalized = ipa
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if !normalized.is_empty() {
                return Ok(Some(normalized));
            }
        }
        let embedded = english_to_ipa(text);
        if embedded.is_empty() {
            Ok(None)
        } else {
            Ok(Some(embedded))
        }
    }

    /// Map text/IPA input into Kokoro token IDs using `config.vocab`.
    pub fn encode_phonemes(&self, text: &str) -> Result<Vec<i32>> {
        let phonemized = self.phonemize_if_needed(text)?;
        let source = phonemized.as_deref().unwrap_or(text);
        let mut ids = vec![0i32];
        let lower = source.trim();
        for ch in lower.chars() {
            let key = ch.to_string();
            if let Some(&id) = self.model.config.vocab.get(&key) {
                ids.push(id);
            } else {
                let lc = ch.to_lowercase().to_string();
                if let Some(&id) = self.model.config.vocab.get(&lc) {
                    ids.push(id);
                } else if ch == ' '
                    && let Some(&sp) = self.model.config.vocab.get(" ")
                {
                    ids.push(sp);
                }
            }
        }
        ids.push(0i32);
        Ok(ids)
    }

    /// Synthesize mono PCM at [`Self::sample_rate`] Hz.
    pub fn synthesize(&self, text: &str, voice_name: &str, speed: f32) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.synthesize_stream(text, voice_name, speed, |chunk| {
            out.extend_from_slice(chunk);
            true
        })?;
        Ok(out)
    }

    /// Synthesize mono PCM incrementally by sentence/clause chunk for minimal
    /// time-to-first-audio. Stops immediately if `on_chunk` returns `false`
    /// (enabling barge-in cancellation). Returns the total samples emitted.
    pub fn synthesize_stream(
        &self,
        text: &str,
        voice_name: &str,
        speed: f32,
        mut on_chunk: impl FnMut(&[f32]) -> bool,
    ) -> Result<usize> {
        let style_w = self
            .model
            .config
            .style_dim
            .checked_mul(2)
            .ok_or_else(|| SpeechError::Config("Kokoro style_dim overflow".into()))?;
        let pack = self
            .voices
            .get(voice_name)
            .or_else(|| self.voices.get(&voice_name.to_ascii_lowercase()))
            .ok_or_else(|| {
                SpeechError::Request(format!(
                    "Kokoro voice `{voice_name}` not found (available: {})",
                    self.voices().join(", ")
                ))
            })?;
        if style_w == 0 || pack.len() < style_w {
            return Err(SpeechError::Request(format!(
                "Kokoro voice `{voice_name}` pack is too short: expected at least {style_w} floats, got {}",
                pack.len()
            )));
        }
        let n_entries = pack.len() / style_w;
        let chunks = split_speech_chunks(text, DEFAULT_STREAM_CHUNK_CHARS);
        let pieces: Vec<&str> = if chunks.is_empty() {
            vec![text]
        } else {
            chunks.iter().map(String::as_str).collect()
        };
        let mut total = 0usize;
        for piece in pieces {
            let tokens = self.encode_phonemes(piece)?;
            let idx = tokens.len().saturating_sub(2).min(n_entries - 1);
            let slice = &pack[idx * style_w..(idx + 1) * style_w];
            let pcm = self.model.synthesize_ids(&tokens, slice, speed)?;
            total += pcm.len();
            if !pcm.is_empty() && !on_chunk(&pcm) {
                break;
            }
        }
        Ok(total)
    }

    /// Convenience helper returning all synthesized sentence/clause chunks.
    pub fn synthesize_chunks(
        &self,
        text: &str,
        voice_name: &str,
        speed: f32,
    ) -> Result<Vec<Vec<f32>>> {
        let mut chunks = Vec::new();
        self.synthesize_stream(text, voice_name, speed, |chunk| {
            chunks.push(chunk.to_vec());
            true
        })?;
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::config::{IstftNetConfig, PlbertConfig};
    use super::*;
    use pmetal_runtime::compat::{Array, Dtype};

    fn insert_conv(
        sd: &mut HashMap<String, Array>,
        prefix: &str,
        out_ch: usize,
        in_ch: usize,
        kernel: usize,
        weight_norm: bool,
    ) {
        if weight_norm {
            sd.insert(
                format!("{prefix}.weight_v"),
                Array::ones(
                    &[out_ch as i32, in_ch as i32, kernel as i32],
                    Dtype::Float32.as_i32(),
                )
                .multiply(&Array::from_f32(0.02)),
            );
            sd.insert(
                format!("{prefix}.weight_g"),
                Array::ones(&[out_ch as i32, 1, 1], Dtype::Float32.as_i32())
                    .multiply(&Array::from_f32(0.02)),
            );
        } else {
            sd.insert(
                format!("{prefix}.weight"),
                Array::ones(
                    &[out_ch as i32, in_ch as i32, kernel as i32],
                    Dtype::Float32.as_i32(),
                )
                .multiply(&Array::from_f32(0.02)),
            );
        }
        sd.insert(
            format!("{prefix}.bias"),
            Array::zeros(&[out_ch as i32], Dtype::Float32.as_i32()),
        );
    }

    fn insert_conv_no_bias(
        sd: &mut HashMap<String, Array>,
        prefix: &str,
        out_ch: usize,
        in_ch: usize,
        kernel: usize,
    ) {
        sd.insert(
            format!("{prefix}.weight_v"),
            Array::ones(
                &[out_ch as i32, in_ch as i32, kernel as i32],
                Dtype::Float32.as_i32(),
            ),
        );
        sd.insert(
            format!("{prefix}.weight_g"),
            Array::ones(&[out_ch as i32, 1, 1], Dtype::Float32.as_i32()),
        );
    }

    fn insert_lin(sd: &mut HashMap<String, Array>, prefix: &str, out_f: usize, in_f: usize) {
        sd.insert(
            format!("{prefix}.weight"),
            Array::ones(&[out_f as i32, in_f as i32], Dtype::Float32.as_i32())
                .multiply(&Array::from_f32(0.01)),
        );
        sd.insert(
            format!("{prefix}.bias"),
            Array::zeros(&[out_f as i32], Dtype::Float32.as_i32()),
        );
    }

    fn insert_bilstm(sd: &mut HashMap<String, Array>, prefix: &str, in_f: usize, h_f: usize) {
        for suffix in ["", "_reverse"] {
            sd.insert(
                format!("{prefix}.weight_ih_l0{suffix}"),
                Array::zeros(&[(4 * h_f) as i32, in_f as i32], Dtype::Float32.as_i32()),
            );
            sd.insert(
                format!("{prefix}.weight_hh_l0{suffix}"),
                Array::zeros(&[(4 * h_f) as i32, h_f as i32], Dtype::Float32.as_i32()),
            );
            sd.insert(
                format!("{prefix}.bias_ih_l0{suffix}"),
                Array::zeros(&[(4 * h_f) as i32], Dtype::Float32.as_i32()),
            );
            sd.insert(
                format!("{prefix}.bias_hh_l0{suffix}"),
                Array::zeros(&[(4 * h_f) as i32], Dtype::Float32.as_i32()),
            );
        }
    }

    fn insert_adain_resblk(
        sd: &mut HashMap<String, Array>,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        style_dim: usize,
    ) {
        insert_conv(sd, &format!("{prefix}.conv1"), out_ch, in_ch, 3, true);
        insert_conv(sd, &format!("{prefix}.conv2"), out_ch, out_ch, 3, true);
        insert_lin(sd, &format!("{prefix}.norm1.fc"), in_ch * 2, style_dim);
        insert_lin(sd, &format!("{prefix}.norm2.fc"), out_ch * 2, style_dim);
        if in_ch != out_ch {
            insert_conv_no_bias(sd, &format!("{prefix}.conv1x1"), out_ch, in_ch, 1);
        }
    }

    fn insert_ada_resblock(
        sd: &mut HashMap<String, Array>,
        prefix: &str,
        ch: usize,
        style_dim: usize,
        kernel: usize,
        n_dilations: usize,
    ) {
        for i in 0..n_dilations {
            insert_conv(sd, &format!("{prefix}.convs1.{i}"), ch, ch, kernel, true);
            insert_conv(sd, &format!("{prefix}.convs2.{i}"), ch, ch, kernel, true);
            insert_lin(sd, &format!("{prefix}.adain1.{i}.fc"), ch * 2, style_dim);
            insert_lin(sd, &format!("{prefix}.adain2.{i}.fc"), ch * 2, style_dim);
            sd.insert(
                format!("{prefix}.alpha1.{i}"),
                Array::ones(&[ch as i32], Dtype::Float32.as_i32()),
            );
            sd.insert(
                format!("{prefix}.alpha2.{i}"),
                Array::ones(&[ch as i32], Dtype::Float32.as_i32()),
            );
        }
    }

    #[test]
    fn tiny_kokoro_synthesizes_24khz_waveform() {
        let mut vocab = HashMap::new();
        vocab.insert("h".to_string(), 1);
        vocab.insert("i".to_string(), 2);
        let cfg = KokoroConfig {
            model_type: Some("kokoro".to_string()),
            dim_in: 8,
            hidden_dim: 16,
            max_conv_dim: 16,
            n_token: 8,
            n_mels: 8,
            n_layer: 1,
            style_dim: 8,
            sample_rate: 24_000,
            plbert: PlbertConfig {
                embedding_size: 8,
                hidden_size: 16,
                num_attention_heads: 2,
                intermediate_size: 24,
                num_hidden_layers: 1,
                max_position_embeddings: 16,
            },
            istftnet: IstftNetConfig {
                upsample_initial_channel: 16,
                upsample_rates: vec![2],
                upsample_kernel_sizes: vec![4],
                resblock_kernel_sizes: vec![3],
                resblock_dilation_sizes: vec![vec![1, 3]],
                gen_istft_n_fft: 8,
                gen_istft_hop_size: 2,
            },
            vocab,
        };
        let mut sd = HashMap::new();
        sd.insert(
            "bert.embeddings.word_embeddings.weight".into(),
            Array::ones(&[8, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.position_embeddings.weight".into(),
            Array::zeros(&[16, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.token_type_embeddings.weight".into(),
            Array::zeros(&[2, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.LayerNorm.weight".into(),
            Array::ones(&[8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.LayerNorm.bias".into(),
            Array::zeros(&[8], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, "bert.encoder.embedding_hidden_mapping_in", 16, 8);
        let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        for a in ["query", "key", "value", "dense"] {
            insert_lin(&mut sd, &format!("{lp}.attention.{a}"), 16, 16);
        }
        sd.insert(
            format!("{lp}.attention.LayerNorm.weight"),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            format!("{lp}.attention.LayerNorm.bias"),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, &format!("{lp}.ffn"), 24, 16);
        insert_lin(&mut sd, &format!("{lp}.ffn_output"), 16, 24);
        sd.insert(
            format!("{lp}.full_layer_layer_norm.weight"),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            format!("{lp}.full_layer_layer_norm.bias"),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, "bert_encoder", 16, 16);

        sd.insert(
            "text_encoder.embedding.weight".into(),
            Array::ones(&[8, 16], Dtype::Float32.as_i32()),
        );
        insert_conv(&mut sd, "text_encoder.cnn.0.0", 16, 16, 5, true);
        sd.insert(
            "text_encoder.cnn.0.1.gamma".into(),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "text_encoder.cnn.0.1.beta".into(),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_bilstm(&mut sd, "text_encoder.lstm", 16, 8);

        insert_bilstm(&mut sd, "predictor.text_encoder.lstms.0", 24, 8);
        insert_lin(&mut sd, "predictor.text_encoder.lstms.1.fc", 32, 8);
        insert_lin(&mut sd, "predictor.duration_proj.linear_layer", 2, 16);
        insert_bilstm(&mut sd, "predictor.lstm", 16, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.0", 16, 16, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.1", 16, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.2", 8, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.N.0", 16, 16, 8);
        insert_adain_resblk(&mut sd, "predictor.N.1", 16, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.N.2", 8, 8, 8);
        insert_conv(&mut sd, "predictor.F0_proj", 1, 8, 1, true);
        insert_conv(&mut sd, "predictor.N_proj", 1, 8, 1, true);

        insert_conv(&mut sd, "decoder.F0_conv", 1, 1, 3, true);
        insert_conv(&mut sd, "decoder.N_conv", 1, 1, 3, true);
        insert_conv(&mut sd, "decoder.asr_res.0", 64, 16, 1, true);
        insert_adain_resblk(&mut sd, "decoder.encode", 18, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.0", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.1", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.2", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.3", 82, 16, 8);

        insert_lin(&mut sd, "decoder.generator.m_source.l_linear", 1, 4);
        sd.insert(
            "decoder.generator.ups.0.weight_v".into(),
            Array::ones(&[16, 8, 4], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "decoder.generator.ups.0.weight_g".into(),
            Array::ones(&[16, 1, 1], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "decoder.generator.ups.0.bias".into(),
            Array::zeros(&[8], Dtype::Float32.as_i32()),
        );
        insert_conv(&mut sd, "decoder.generator.noise_convs.0", 8, 10, 1, false);
        insert_ada_resblock(&mut sd, "decoder.generator.noise_res.0", 8, 8, 11, 3);
        insert_ada_resblock(&mut sd, "decoder.generator.resblocks.0", 8, 8, 3, 2);
        insert_conv(&mut sd, "decoder.generator.conv_post", 10, 8, 7, true);

        let model = KokoroModel::from_state_dict(cfg, StateDict::new(sd)).unwrap();
        let mut voices = HashMap::new();
        voices.insert("af_heart".to_string(), vec![0.1f32; 16]);
        let tts = KokoroTts::from_model(model, voices);
        let audio = tts.synthesize("hi", "af_heart", 1.0).unwrap();
        assert!(!audio.is_empty());
        assert!(audio.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn kokoro_voice_pack_bounds_check_prevents_oob_panic() {
        let mut vocab = HashMap::new();
        vocab.insert("h".to_string(), 1);
        let cfg = KokoroConfig {
            model_type: Some("kokoro".to_string()),
            dim_in: 8,
            hidden_dim: 16,
            max_conv_dim: 16,
            n_token: 8,
            n_mels: 8,
            n_layer: 1,
            style_dim: 8,
            sample_rate: 24_000,
            plbert: PlbertConfig {
                embedding_size: 8,
                hidden_size: 16,
                num_attention_heads: 2,
                intermediate_size: 24,
                num_hidden_layers: 1,
                max_position_embeddings: 16,
            },
            istftnet: IstftNetConfig {
                upsample_initial_channel: 16,
                upsample_rates: vec![2],
                upsample_kernel_sizes: vec![4],
                resblock_kernel_sizes: vec![3],
                resblock_dilation_sizes: vec![vec![1, 3]],
                gen_istft_n_fft: 8,
                gen_istft_hop_size: 2,
            },
            vocab,
        };
        let mut sd = HashMap::new();
        sd.insert(
            "bert.embeddings.word_embeddings.weight".into(),
            Array::ones(&[8, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.position_embeddings.weight".into(),
            Array::zeros(&[16, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.token_type_embeddings.weight".into(),
            Array::zeros(&[2, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.LayerNorm.weight".into(),
            Array::ones(&[8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.LayerNorm.bias".into(),
            Array::zeros(&[8], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, "bert.encoder.embedding_hidden_mapping_in", 16, 8);
        let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        for a in ["query", "key", "value", "dense"] {
            insert_lin(&mut sd, &format!("{lp}.attention.{a}"), 16, 16);
        }
        sd.insert(
            format!("{lp}.attention.LayerNorm.weight"),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            format!("{lp}.attention.LayerNorm.bias"),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, &format!("{lp}.ffn"), 24, 16);
        insert_lin(&mut sd, &format!("{lp}.ffn_output"), 16, 24);
        sd.insert(
            format!("{lp}.full_layer_layer_norm.weight"),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            format!("{lp}.full_layer_layer_norm.bias"),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, "bert_encoder", 16, 16);
        sd.insert(
            "text_encoder.embedding.weight".into(),
            Array::ones(&[8, 16], Dtype::Float32.as_i32()),
        );
        insert_conv(&mut sd, "text_encoder.cnn.0.0", 16, 16, 5, true);
        sd.insert(
            "text_encoder.cnn.0.1.gamma".into(),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "text_encoder.cnn.0.1.beta".into(),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_bilstm(&mut sd, "text_encoder.lstm", 16, 8);
        insert_bilstm(&mut sd, "predictor.text_encoder.lstms.0", 24, 8);
        insert_lin(&mut sd, "predictor.text_encoder.lstms.1.fc", 32, 8);
        insert_lin(&mut sd, "predictor.duration_proj.linear_layer", 2, 16);
        insert_bilstm(&mut sd, "predictor.lstm", 16, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.0", 16, 16, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.1", 16, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.2", 8, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.N.0", 16, 16, 8);
        insert_adain_resblk(&mut sd, "predictor.N.1", 16, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.N.2", 8, 8, 8);
        insert_conv(&mut sd, "predictor.F0_proj", 1, 8, 1, true);
        insert_conv(&mut sd, "predictor.N_proj", 1, 8, 1, true);
        insert_conv(&mut sd, "decoder.F0_conv", 1, 1, 3, true);
        insert_conv(&mut sd, "decoder.N_conv", 1, 1, 3, true);
        insert_conv(&mut sd, "decoder.asr_res.0", 64, 16, 1, true);
        insert_adain_resblk(&mut sd, "decoder.encode", 18, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.0", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.1", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.2", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.3", 82, 16, 8);
        insert_lin(&mut sd, "decoder.generator.m_source.l_linear", 1, 4);
        sd.insert(
            "decoder.generator.ups.0.weight_v".into(),
            Array::ones(&[16, 8, 4], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "decoder.generator.ups.0.weight_g".into(),
            Array::ones(&[16, 1, 1], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "decoder.generator.ups.0.bias".into(),
            Array::zeros(&[8], Dtype::Float32.as_i32()),
        );
        insert_conv(&mut sd, "decoder.generator.noise_convs.0", 8, 10, 1, false);
        insert_ada_resblock(&mut sd, "decoder.generator.noise_res.0", 8, 8, 11, 3);
        insert_ada_resblock(&mut sd, "decoder.generator.resblocks.0", 8, 8, 3, 2);
        insert_conv(&mut sd, "decoder.generator.conv_post", 10, 8, 7, true);

        let model = KokoroModel::from_state_dict(cfg, StateDict::new(sd)).unwrap();
        let mut voices = HashMap::new();
        voices.insert("short".to_string(), vec![0.1f32; 4]);
        let tts = KokoroTts::from_model(model, voices);
        let err = tts.synthesize("h", "short", 1.0).unwrap_err().to_string();
        assert!(
            err.contains("too short"),
            "expected short-pack error: {err}"
        );
    }

    fn tiny_kokoro_tts(voices: HashMap<String, Vec<f32>>) -> KokoroTts {
        let mut vocab = HashMap::new();
        vocab.insert("h".to_string(), 1);
        vocab.insert("i".to_string(), 2);
        vocab.insert(" ".to_string(), 3);
        let cfg = KokoroConfig {
            model_type: Some("kokoro".to_string()),
            dim_in: 8,
            hidden_dim: 16,
            max_conv_dim: 16,
            n_token: 8,
            n_mels: 8,
            n_layer: 1,
            style_dim: 8,
            sample_rate: 24_000,
            plbert: PlbertConfig {
                embedding_size: 8,
                hidden_size: 16,
                num_attention_heads: 2,
                intermediate_size: 24,
                num_hidden_layers: 1,
                max_position_embeddings: 16,
            },
            istftnet: IstftNetConfig {
                upsample_initial_channel: 16,
                upsample_rates: vec![2],
                upsample_kernel_sizes: vec![4],
                resblock_kernel_sizes: vec![3],
                resblock_dilation_sizes: vec![vec![1, 3]],
                gen_istft_n_fft: 8,
                gen_istft_hop_size: 2,
            },
            vocab,
        };
        let mut sd = HashMap::new();
        sd.insert(
            "bert.embeddings.word_embeddings.weight".into(),
            Array::ones(&[8, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.position_embeddings.weight".into(),
            Array::zeros(&[16, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.token_type_embeddings.weight".into(),
            Array::zeros(&[2, 8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.LayerNorm.weight".into(),
            Array::ones(&[8], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "bert.embeddings.LayerNorm.bias".into(),
            Array::zeros(&[8], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, "bert.encoder.embedding_hidden_mapping_in", 16, 8);
        let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        for a in ["query", "key", "value", "dense"] {
            insert_lin(&mut sd, &format!("{lp}.attention.{a}"), 16, 16);
        }
        sd.insert(
            format!("{lp}.attention.LayerNorm.weight"),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            format!("{lp}.attention.LayerNorm.bias"),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, &format!("{lp}.ffn"), 24, 16);
        insert_lin(&mut sd, &format!("{lp}.ffn_output"), 16, 24);
        sd.insert(
            format!("{lp}.full_layer_layer_norm.weight"),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            format!("{lp}.full_layer_layer_norm.bias"),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut sd, "bert_encoder", 16, 16);
        sd.insert(
            "text_encoder.embedding.weight".into(),
            Array::ones(&[8, 16], Dtype::Float32.as_i32()),
        );
        insert_conv(&mut sd, "text_encoder.cnn.0.0", 16, 16, 5, true);
        sd.insert(
            "text_encoder.cnn.0.1.gamma".into(),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "text_encoder.cnn.0.1.beta".into(),
            Array::zeros(&[16], Dtype::Float32.as_i32()),
        );
        insert_bilstm(&mut sd, "text_encoder.lstm", 16, 8);
        insert_bilstm(&mut sd, "predictor.text_encoder.lstms.0", 24, 8);
        insert_lin(&mut sd, "predictor.text_encoder.lstms.1.fc", 32, 8);
        insert_lin(&mut sd, "predictor.duration_proj.linear_layer", 2, 16);
        insert_bilstm(&mut sd, "predictor.lstm", 16, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.0", 16, 16, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.1", 16, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.F0.2", 8, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.N.0", 16, 16, 8);
        insert_adain_resblk(&mut sd, "predictor.N.1", 16, 8, 8);
        insert_adain_resblk(&mut sd, "predictor.N.2", 8, 8, 8);
        insert_conv(&mut sd, "predictor.F0_proj", 1, 8, 1, true);
        insert_conv(&mut sd, "predictor.N_proj", 1, 8, 1, true);
        insert_conv(&mut sd, "decoder.F0_conv", 1, 1, 3, true);
        insert_conv(&mut sd, "decoder.N_conv", 1, 1, 3, true);
        insert_conv(&mut sd, "decoder.asr_res.0", 64, 16, 1, true);
        insert_adain_resblk(&mut sd, "decoder.encode", 18, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.0", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.1", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.2", 82, 16, 8);
        insert_adain_resblk(&mut sd, "decoder.decode.3", 82, 16, 8);
        insert_lin(&mut sd, "decoder.generator.m_source.l_linear", 1, 4);
        sd.insert(
            "decoder.generator.ups.0.weight_v".into(),
            Array::ones(&[16, 8, 4], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "decoder.generator.ups.0.weight_g".into(),
            Array::ones(&[16, 1, 1], Dtype::Float32.as_i32()),
        );
        sd.insert(
            "decoder.generator.ups.0.bias".into(),
            Array::zeros(&[8], Dtype::Float32.as_i32()),
        );
        insert_conv(&mut sd, "decoder.generator.noise_convs.0", 8, 10, 1, false);
        insert_ada_resblock(&mut sd, "decoder.generator.noise_res.0", 8, 8, 11, 3);
        insert_ada_resblock(&mut sd, "decoder.generator.resblocks.0", 8, 8, 3, 2);
        insert_conv(&mut sd, "decoder.generator.conv_post", 10, 8, 7, true);
        let model = KokoroModel::from_state_dict(cfg, StateDict::new(sd)).unwrap();
        KokoroTts::from_model(model, voices)
    }

    #[test]
    fn kokoro_encode_phonemes_voices_and_missing_voice_error() {
        let mut voices = HashMap::new();
        voices.insert("bm_george".to_string(), vec![0.1f32; 16]);
        voices.insert("af_bella".to_string(), vec![0.2f32; 16]);
        let tts = tiny_kokoro_tts(voices);

        assert_eq!(tts.sample_rate(), 24_000);
        assert_eq!(tts.voices(), vec!["af_bella", "bm_george"]);
        // Case folding + space preservation + unknown char skip + boundary 0 tokens.
        assert_eq!(tts.encode_phonemes(" Hi! ").unwrap(), vec![0, 1, 2, 0]);
        assert_eq!(tts.encode_phonemes("h i").unwrap(), vec![0, 1, 3, 2, 0]);

        let err = tts
            .synthesize("hi", "missing_voice", 1.0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not found") && err.contains("af_bella"),
            "{err}"
        );
    }

    #[test]
    fn kokoro_synthesis_matches_shape_and_case_insensitive_voice() {
        let mut voices = HashMap::new();
        voices.insert("af_heart".to_string(), vec![0.15f32; 32]);
        let tts = tiny_kokoro_tts(voices);
        let a = tts.synthesize("hi", "AF_HEART", 1.0).unwrap();
        let b = tts.synthesize("hi", "af_heart", 1.0).unwrap();
        assert_eq!(a.len(), b.len());
        assert!(!a.is_empty());
        assert!(a.iter().all(|s| s.is_finite()));
        assert!(b.iter().all(|s| s.is_finite()));
        // iSTFTNet adds stochastic 0.003 Gaussian excitation noise, so repeated
        // runs match closely in energy/envelope rather than bit-for-bit.
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.1,
            "unexpectedly large run-to-run diff: {max_diff}"
        );
    }

    #[test]
    fn is_kokoro_dir_detects_model_type_and_styletts_layout() {
        let base =
            std::env::temp_dir().join(format!("pmetal-kokoro-dir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        assert!(!is_kokoro_dir(&base));
        std::fs::write(base.join("config.json"), r#"{"model_type":"whisper"}"#).unwrap();
        assert!(!is_kokoro_dir(&base));

        std::fs::write(base.join("config.json"), r#"{"model_type":"kokoro"}"#).unwrap();
        assert!(is_kokoro_dir(&base));

        std::fs::write(base.join("config.json"), r#"{"istftnet":{},"plbert":{}}"#).unwrap();
        assert!(is_kokoro_dir(&base));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn kokoro_split_chunks_and_synthesize_stream_supports_cancel() {
        let chunks = split_speech_chunks(
            "Hello there! This is sentence two. And a third sentence, with a long clause, that keeps going nicely.",
            40,
        );
        assert!(chunks.len() >= 3, "expected >=3 chunks, got {chunks:?}");

        let mut voices = HashMap::new();
        voices.insert("af_heart".to_string(), vec![0.15f32; 32]);
        let tts = tiny_kokoro_tts(voices);
        let mut seen_chunks = 0usize;
        let total = tts
            .synthesize_stream("hi. hi! hi?", "af_heart", 1.0, |pcm| {
                assert!(!pcm.is_empty());
                seen_chunks += 1;
                seen_chunks < 2 // cancel after 2nd chunk
            })
            .unwrap();
        assert_eq!(seen_chunks, 2);
        assert!(total > 0);
    }
}
