//! Whisper ASR frontend, 30-second windowing, and autoregressive decoder.

pub mod config;
pub mod model;

pub use config::WhisperConfig;
pub use model::WhisperModel;

use std::path::Path;

use pmetal_models::loader::load_weights;
use pmetal_runtime::compat::{Array, Dtype, ops};
use tokenizers::Tokenizer;

use super::WordTiming;
use super::features::{LogMel, SAMPLE_RATE};
use super::qwen3_asr::{TranscribeOptions, Transcription};
use crate::error::{Result, SpeechError};

const CHUNK_SECONDS: usize = 30;
const CHUNK_SAMPLES: usize = (SAMPLE_RATE as usize) * CHUNK_SECONDS;
const CHUNK_MEL_FRAMES: i32 = 3000;

/// Loaded Whisper ASR pipeline (`config.json` + safetensors + `tokenizer.json`).
pub struct WhisperAsr {
    model: WhisperModel,
    log_mel: LogMel,
    tokenizer: Option<Tokenizer>,
}

impl std::fmt::Debug for WhisperAsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperAsr")
            .field("d_model", &self.model.config.d_model)
            .field("num_mel_bins", &self.model.config.num_mel_bins)
            .field("has_tokenizer", &self.tokenizer.is_some())
            .finish()
    }
}

impl WhisperAsr {
    /// Load a Whisper release from `dir` using `Dtype::Bfloat16`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_dir_as(dir, Dtype::Bfloat16)
    }

    /// Load a Whisper release from `dir` in `dtype`.
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg: WhisperConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| SpeechError::Config(format!("invalid Whisper config.json: {e}")))?;
        let tensors = load_weights(dir).map_err(|e| SpeechError::Load(e.to_string()))?;
        let model = WhisperModel::from_tensors(cfg.clone(), tensors, dtype)?;
        let log_mel = LogMel::new(cfg.num_mel_bins as i32)?;

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            Some(
                Tokenizer::from_file(&tok_path)
                    .map_err(|e| SpeechError::Tokenizer(format!("{}: {e}", tok_path.display())))?,
            )
        } else {
            None
        };
        Ok(Self {
            model,
            log_mel,
            tokenizer,
        })
    }

    /// Construct directly from a pre-loaded [`WhisperModel`] (useful in unit tests).
    pub fn from_model(model: WhisperModel, tokenizer: Option<Tokenizer>) -> Result<Self> {
        let log_mel = LogMel::new(model.config.num_mel_bins as i32)?;
        Ok(Self {
            model,
            log_mel,
            tokenizer,
        })
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.as_ref()?.token_to_id(token)
    }

    fn build_prompt_tokens(&self, options: &TranscribeOptions, with_timestamps: bool) -> Vec<i32> {
        let mut prefix = vec![self.model.config.decoder_start_token_id as i32];
        if let Some(ref lang) = options.language {
            let code = lang.trim().to_ascii_lowercase();
            let lang_tok = format!("<|{code}|>");
            if let Some(id) = self.special_token_id(&lang_tok) {
                prefix.push(id as i32);
            }
        }
        if let Some(id) = self.special_token_id("<|transcribe|>") {
            prefix.push(id as i32);
        }
        if !with_timestamps && let Some(id) = self.special_token_id("<|notimestamps|>") {
            prefix.push(id as i32);
        }
        prefix
    }

    fn decode_chunk(
        &self,
        chunk_samples: &[f32],
        options: &TranscribeOptions,
        with_timestamps: bool,
    ) -> Result<Vec<u32>> {
        let mut padded = chunk_samples.to_vec();
        if padded.len() < CHUNK_SAMPLES {
            padded.resize(CHUNK_SAMPLES, 0.0);
        }
        let wave = Array::from_f32_slice(&padded[..CHUNK_SAMPLES], &[CHUNK_SAMPLES as i32]);
        let mel = self.log_mel.features(&wave)?;
        let mel = if mel.dim(1) > CHUNK_MEL_FRAMES {
            ops::slice_axis(&mel, 1, 0, CHUNK_MEL_FRAMES)
        } else {
            mel
        };
        let mel_bct = mel.reshape(&[1, self.model.config.num_mel_bins as i32, mel.dim(1)]);
        let enc_hidden = self.model.encode_mel(&mel_bct);
        enc_hidden.eval();

        let mut cache = self.model.init_cache(&enc_hidden);
        let prompt = self.build_prompt_tokens(options, with_timestamps);
        let prompt_len = prompt.len();
        let prompt_arr = Array::from_slice(&prompt, &[1, prompt_len as i32]);
        let mut logits = self.model.decode_step(&prompt_arr, &mut cache)?;

        let max_gen = self
            .model
            .config
            .max_target_positions
            .saturating_sub(prompt_len);
        let eos = self.model.config.eos_token_id;
        let mut generated = Vec::new();
        for _ in 0..max_gen {
            let last_idx = logits.dim(1) - 1;
            let step_logits = ops::slice_axis(&logits, 1, last_idx, last_idx + 1)
                .reshape(&[self.model.config.vocab_size as i32])
                .as_dtype(Dtype::Float32.as_i32());
            step_logits.eval();
            let slice = step_logits.as_slice::<f32>();
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in slice.iter().enumerate() {
                let id = idx as u32;
                if self.model.config.suppress_tokens.contains(&id) {
                    continue;
                }
                if val > best_val {
                    best_val = val;
                    best_id = id;
                }
            }
            if best_id == eos {
                break;
            }
            generated.push(best_id);
            let next_arr = Array::from_slice(&[best_id as i32], &[1, 1]);
            logits = self.model.decode_step(&next_arr, &mut cache)?;
        }
        Ok(generated)
    }

    /// Transcribe mono 16 kHz audio.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<Transcription> {
        let (tr, _) = self.transcribe_inner(audio, options, false)?;
        Ok(tr)
    }

    /// Transcribe mono 16 kHz audio and estimate word-level timestamps using Whisper's chunk & token spans.
    pub fn transcribe_timed(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        let (tr, words) = self.transcribe_inner(audio, options, true)?;
        Ok((tr, words))
    }

    fn transcribe_inner(
        &mut self,
        audio: &[f32],
        options: &TranscribeOptions,
        with_timestamps: bool,
    ) -> Result<(Transcription, Vec<WordTiming>)> {
        if audio.is_empty() {
            return Ok((
                Transcription {
                    language: options.language.clone(),
                    text: String::new(),
                },
                Vec::new(),
            ));
        }

        let mut all_text = Vec::new();
        let mut all_words = Vec::new();
        let timestamp_begin = self.special_token_id("<|0.00|>");

        for (chunk_idx, chunk) in audio.chunks(CHUNK_SAMPLES).enumerate() {
            let chunk_start = (chunk_idx * CHUNK_SAMPLES) as f64 / f64::from(SAMPLE_RATE);
            let chunk_dur = chunk.len() as f64 / f64::from(SAMPLE_RATE);
            let token_ids = self.decode_chunk(chunk, options, with_timestamps)?;

            let text_tokens: Vec<u32> = token_ids
                .iter()
                .copied()
                .filter(|&id| timestamp_begin.is_none_or(|tb| id < tb))
                .collect();
            let piece = if let Some(ref tok) = self.tokenizer {
                tok.decode(&text_tokens, true)
                    .map_err(|e| SpeechError::Tokenizer(e.to_string()))?
            } else {
                String::new()
            };
            let trimmed = piece.trim().to_string();
            if !trimmed.is_empty() {
                if with_timestamps {
                    let mut span_words = Vec::new();
                    if let (Some(tb), Some(tok)) = (timestamp_begin, self.tokenizer.as_ref()) {
                        let mut cur_start: Option<f64> = None;
                        let mut span_tokens: Vec<u32> = Vec::new();
                        for &id in &token_ids {
                            if id >= tb {
                                let t = (id - tb) as f64 * 0.02;
                                match (cur_start, span_tokens.is_empty()) {
                                    (Some(st), false) if t >= st => {
                                        let seg_text = tok
                                            .decode(&span_tokens, true)
                                            .map_err(|e| SpeechError::Tokenizer(e.to_string()))?;
                                        let words: Vec<&str> =
                                            seg_text.split_whitespace().collect();
                                        let n = words.len().max(1);
                                        let step = (t - st).max(0.02) / (n as f64);
                                        for (wi, word) in words.into_iter().enumerate() {
                                            span_words.push(WordTiming {
                                                word: word.to_string(),
                                                start: chunk_start + st + (wi as f64) * step,
                                                end: chunk_start + st + ((wi + 1) as f64) * step,
                                            });
                                        }
                                        span_tokens.clear();
                                        cur_start = Some(t);
                                    }
                                    _ => {
                                        cur_start = Some(t);
                                        span_tokens.clear();
                                    }
                                }
                            } else {
                                span_tokens.push(id);
                            }
                        }
                    }
                    if !span_words.is_empty() {
                        all_words.extend(span_words);
                    } else {
                        let words: Vec<&str> = trimmed.split_whitespace().collect();
                        let n = words.len().max(1);
                        let step = chunk_dur / (n as f64);
                        for (wi, word) in words.into_iter().enumerate() {
                            all_words.push(WordTiming {
                                word: word.to_string(),
                                start: chunk_start + (wi as f64) * step,
                                end: chunk_start + ((wi + 1) as f64) * step,
                            });
                        }
                    }
                }
                all_text.push(trimmed);
            }
        }

        Ok((
            Transcription {
                language: options.language.clone(),
                text: all_text.join(" "),
            },
            all_words,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn tiny_whisper_encoder_and_decoder_step_produce_expected_shapes() {
        let cfg = WhisperConfig {
            vocab_size: 32,
            num_mel_bins: 16,
            d_model: 8,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            decoder_layers: 1,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 16,
            max_source_positions: 32,
            max_target_positions: 16,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            suppress_tokens: Vec::new(),
        };
        let d = cfg.d_model as i32;
        let ff = cfg.encoder_ffn_dim as i32;
        let v = cfg.vocab_size as i32;
        let mut t = HashMap::new();
        t.insert(
            "model.encoder.conv1.weight".into(),
            Array::ones(&[d, cfg.num_mel_bins as i32, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv1.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.weight".into(),
            Array::ones(&[d, d, 3], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.conv2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_tokens.weight".into(),
            Array::ones(&[v, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.embed_positions.weight".into(),
            Array::zeros(
                &[cfg.max_target_positions as i32, d],
                Dtype::Float32.as_i32(),
            ),
        );
        t.insert(
            "model.decoder.layer_norm.weight".into(),
            Array::ones(&[d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layer_norm.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        let add_ln = |t: &mut HashMap<String, Array>, k: &str| {
            t.insert(
                format!("{k}.weight"),
                Array::ones(&[d], Dtype::Float32.as_i32()),
            );
            t.insert(
                format!("{k}.bias"),
                Array::zeros(&[d], Dtype::Float32.as_i32()),
            );
        };
        let add_attn = |t: &mut HashMap<String, Array>, k: &str| {
            for p in ["q_proj", "v_proj", "out_proj"] {
                t.insert(
                    format!("{k}.{p}.weight"),
                    Array::ones(&[d, d], Dtype::Float32.as_i32()),
                );
                t.insert(
                    format!("{k}.{p}.bias"),
                    Array::zeros(&[d], Dtype::Float32.as_i32()),
                );
            }
            t.insert(
                format!("{k}.k_proj.weight"),
                Array::ones(&[d, d], Dtype::Float32.as_i32()),
            );
        };

        add_ln(&mut t, "model.encoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.encoder.layers.0.self_attn");
        add_ln(&mut t, "model.encoder.layers.0.final_layer_norm");
        t.insert(
            "model.encoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.encoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        add_ln(&mut t, "model.decoder.layers.0.self_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.self_attn");
        add_ln(&mut t, "model.decoder.layers.0.encoder_attn_layer_norm");
        add_attn(&mut t, "model.decoder.layers.0.encoder_attn");
        add_ln(&mut t, "model.decoder.layers.0.final_layer_norm");
        t.insert(
            "model.decoder.layers.0.fc1.weight".into(),
            Array::ones(&[ff, d], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc1.bias".into(),
            Array::zeros(&[ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.weight".into(),
            Array::ones(&[d, ff], Dtype::Float32.as_i32()),
        );
        t.insert(
            "model.decoder.layers.0.fc2.bias".into(),
            Array::zeros(&[d], Dtype::Float32.as_i32()),
        );

        let model = WhisperModel::from_tensors(cfg, t, Dtype::Float32).unwrap();
        let mel = Array::zeros(&[1, 16, 20], Dtype::Float32.as_i32());
        let enc = model.encode_mel(&mel);
        enc.eval();
        assert_eq!(enc.shape(), &[1, 10, 8]);

        let mut cache = model.init_cache(&enc);
        let logits = model
            .decode_step(&Array::from_slice(&[1i32, 3], &[1, 2]), &mut cache)
            .unwrap();
        logits.eval();
        assert_eq!(logits.shape(), &[1, 2, 32]);
    }
}
