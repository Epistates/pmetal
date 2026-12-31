//! Native Rust/MLX StepAudio2 / CosyVoice2 Token2Wav vocoder for MiniCPM-o 5.5.
//!
//! Loads `flow.pt`, `hift_original.pt`, `hift.pt`, `campplus.onnx`, and
//! `speech_tokenizer_v2_25hz.onnx` directly with zero Python or ONNXRuntime.

pub mod dit;
pub mod encoder;
pub mod flow;
pub mod hift;
pub mod onnx;
pub mod s3_tokenizer;
pub mod speaker;

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, ops};
use safetensors::{SafeTensors, tensor::TensorView};

use crate::audio::mel_filterbank::{MelConfig, MelNorm, mel_filterbank_values};
use crate::audio::{PadMode, Resampler, StftConfig, Window, read_audio, stft, stft_magnitude};
use crate::error::{Result, VocoderError};

pub use dit::DiT;
pub use encoder::UpsampleConformerEncoderV2;
pub use flow::{
    CausalConditionalCfm, CausalMaskedDiffWithXvec, DEFAULT_CAUSAL_FLOW_STEPS,
    DEFAULT_SIMPLEX_FLOW_STEPS, Token2WavPrecision,
};
pub use hift::{CausalHiFTGenerator, CausalHiftCache, StepAudio2HiFTGenerator};
pub use s3_tokenizer::S3TokenizerV2;
pub use speaker::StepAudio2CampPlus;

/// Output sample rate of Token2Wav waveforms (24 kHz).
pub const TOKEN2WAV_SAMPLE_RATE: u32 = 24_000;
/// Input sample rate expected by `S3TokenizerV2` and `StepAudio2CampPlus` (16 kHz).
pub const S3_SAMPLE_RATE: u32 = 16_000;
/// S3TokenizerV2 silence token ID (`0.04 s` per token) used for turn-start padding.
pub const T2W_SILENCE_TOKEN: u32 = 4218;
/// Nominal S3 token chunk size per 1 s duplex unit (25 Hz).
pub const T2W_CHUNK_SIZE: usize = 25;
/// Audio samples per 50 Hz mel frame at 24 kHz (`24000 / 50 = 480`).
pub const T2W_HOP_SAMPLES: usize = 480;

/// Turn-start and streaming flush policy matching MiniCPM-o 5.5's `cap_duplex.py`
/// and `cap_fc_duplex.py` (`T2WFlushPolicy`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct T2wFlushPolicy {
    /// Number of [`T2W_SILENCE_TOKEN`] (`4218`) tokens prepended at each turn start.
    pub silence_prefix: usize,
    /// Whether to flatten the initial mel frames of each turn to silence log-mel.
    pub mel_flat_prefix: bool,
    /// Number of leading mel frames flattened (`0` flattens the full `2 * silence_prefix`).
    pub mel_flat_frames: usize,
    /// Half-width (ms) of the raised-cosine seam notch centered at the silence/speech junction.
    pub seam_notch_half_ms: f32,
    /// Optional minimum buffered token count (including prefix) to force the first flush.
    pub first_flush_min: Option<usize>,
    /// Pad short turns that end before any flush to this many tokens (`0` disables).
    pub short_turn_pad_to: usize,
    /// Left-pad non-final emitted chunks shorter than 1 s (24,000 samples) with zeros.
    pub left_pad_non_final_to_1s: bool,
    /// Flow-matching ODE steps per streaming chunk.
    pub n_timesteps: usize,
}

impl Default for T2wFlushPolicy {
    fn default() -> Self {
        Self {
            silence_prefix: 3,
            mel_flat_prefix: true,
            mel_flat_frames: 2,
            seam_notch_half_ms: 30.0,
            first_flush_min: Some(10),
            short_turn_pad_to: 8,
            left_pad_non_final_to_1s: true,
            n_timesteps: DEFAULT_CAUSAL_FLOW_STEPS,
        }
    }
}

impl T2wFlushPolicy {
    /// Flush policy preset matching `FcDuplex` (`cap_fc_duplex.py`).
    pub fn fc_duplex() -> Self {
        Self {
            first_flush_min: None,
            short_turn_pad_to: 0,
            left_pad_non_final_to_1s: false,
            ..Self::default()
        }
    }

    /// Validate flush policy parameters against the flow model's `pre_lookahead`.
    pub fn validate(&self, pre_lookahead: usize) -> Result<()> {
        if self.seam_notch_half_ms < 0.0 || !self.seam_notch_half_ms.is_finite() {
            return Err(VocoderError::Config(format!(
                "t2w seam_notch_half_ms ({}) must be finite and >= 0",
                self.seam_notch_half_ms
            )));
        }
        let prefix_ms = self.silence_prefix as f32 * 40.0;
        if self.silence_prefix > 0 && self.seam_notch_half_ms > prefix_ms {
            return Err(VocoderError::Config(format!(
                "t2w seam_notch_half_ms ({}) must not exceed silence prefix duration ({prefix_ms} ms)",
                self.seam_notch_half_ms
            )));
        }
        if let Some(min_flush) = self.first_flush_min
            && min_flush <= pre_lookahead
        {
            return Err(VocoderError::Config(format!(
                "t2w first_flush_min ({min_flush}) must exceed pre_lookahead ({pre_lookahead})"
            )));
        }
        Ok(())
    }

    /// Number of leading mel frames to flatten into silence at each turn start.
    pub fn floor_budget(&self) -> usize {
        if !self.mel_flat_prefix || self.silence_prefix == 0 {
            return 0;
        }
        let max_frames = 2 * self.silence_prefix;
        if self.mel_flat_frames == 0 {
            max_frames
        } else {
            self.mel_flat_frames.min(max_frames)
        }
    }
}

/// Apply the raised-cosine seam notch centered on the silence-prefix/speech
/// junction (`2 * silence_prefix * 480` samples from turn start).
pub fn apply_seam_notch(
    wav: &mut [f32],
    global_sample_offset: usize,
    silence_prefix: usize,
    seam_notch_half_ms: f32,
) {
    if silence_prefix == 0 || seam_notch_half_ms <= 0.0 {
        return;
    }
    let center = (2 * silence_prefix * T2W_HOP_SAMPLES) as f64;
    let half = seam_notch_half_ms as f64 * (TOKEN2WAV_SAMPLE_RATE as f64 / 1000.0);
    for (i, sample) in wav.iter_mut().enumerate() {
        let d = (global_sample_offset + i) as f64 - center;
        if d.abs() < half {
            let gain = 0.5 * (1.0 - (std::f64::consts::PI * d / half).cos());
            *sample *= gain as f32;
        }
    }
}

/// Stateful streaming Token2Wav turn session implementing silence-prefix
/// priming, mel-prefix flattening, raised-cosine seam notching, and causal
/// HiFT tail caching across 1 s duplex units.
#[derive(Debug, Clone)]
pub struct Token2WavStreamSession {
    /// Active turn-start and flush policy.
    pub policy: T2wFlushPolicy,
    /// Flow encoder pre-lookahead token count.
    pub pre_lookahead: usize,
    token_buffer: Vec<u32>,
    hift_cache: CausalHiftCache,
    turn_flushed: bool,
    prefix_floor_left: usize,
    emitted_samples: usize,
}

impl Token2WavStreamSession {
    /// Create a validated streaming session primed for the first turn.
    pub fn new(policy: T2wFlushPolicy, pre_lookahead: usize) -> Result<Self> {
        policy.validate(pre_lookahead)?;
        let mut session = Self {
            policy,
            pre_lookahead,
            token_buffer: Vec::new(),
            hift_cache: CausalHiftCache::default(),
            turn_flushed: false,
            prefix_floor_left: 0,
            emitted_samples: 0,
        };
        session.reset_turn();
        Ok(session)
    }

    /// Reset buffers and causal HiFT state for a new speaking turn (or after barge-in).
    pub fn reset_turn(&mut self) {
        self.hift_cache = CausalHiftCache::default();
        self.token_buffer.clear();
        self.token_buffer
            .resize(self.policy.silence_prefix, T2W_SILENCE_TOKEN);
        self.turn_flushed = false;
        self.prefix_floor_left = self.policy.floor_budget();
        self.emitted_samples = 0;
    }

    /// Inspect currently buffered S3 tokens (including silence prefix).
    pub fn buffered_tokens(&self) -> &[u32] {
        &self.token_buffer
    }

    /// Whether at least one waveform chunk has been flushed in this turn.
    pub fn turn_flushed(&self) -> bool {
        self.turn_flushed
    }

    /// Remaining silence mel frames to flatten at the start of the turn.
    pub fn prefix_floor_left(&self) -> usize {
        self.prefix_floor_left
    }

    fn render_chunk(
        &mut self,
        t2w: &Token2Wav,
        prompt: &VoicePromptCache,
        tokens: &[u32],
        finalize: bool,
    ) -> Result<Vec<f32>> {
        let mel = t2w.flow.inference_streaming_chunk(
            tokens,
            &prompt.prompt_token,
            &prompt.prompt_feat,
            &prompt.embedding,
            self.policy.n_timesteps,
            finalize,
        )?;
        let t_frames = mel.dim(2) as usize;
        let flat_n = self.prefix_floor_left.min(t_frames);
        let mel = if flat_n > 0 {
            let floor_val = (1e-5f32).ln();
            let flat = ops::ones(&[1, mel.dim(1), flat_n as i32], Dtype::Float32)
                .multiply(&Array::from_f32(floor_val));
            self.prefix_floor_left -= flat_n;
            if flat_n < t_frames {
                let tail = ops::slice_axis(&mel, 2, flat_n as i32, t_frames as i32);
                ops::concatenate_axis(&[&flat, &tail], 2)
            } else {
                flat
            }
        } else {
            mel
        };

        let mut wav = if let Some(ref hift_causal) = t2w.hift_causal {
            hift_causal.decode_streaming(&mel, &mut self.hift_cache, finalize)?
        } else {
            t2w.hift_original.inference(&mel)?
        };
        apply_seam_notch(
            &mut wav,
            self.emitted_samples,
            self.policy.silence_prefix,
            self.policy.seam_notch_half_ms,
        );
        self.emitted_samples += wav.len();
        Ok(wav)
    }

    /// Push newly decoded 25 Hz S3 tokens and synthesize any ready 24 kHz PCM chunks.
    pub fn push_tokens(
        &mut self,
        t2w: &Token2Wav,
        prompt: &VoicePromptCache,
        new_tokens: &[u32],
        is_last_chunk: bool,
        force_flush: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.token_buffer.extend_from_slice(new_tokens);
        let mut out_wav: Vec<f32> = Vec::new();
        let look = self.pre_lookahead;

        if let Some(min_flush) = self.policy.first_flush_min
            && force_flush
        {
            while self.token_buffer.len() >= min_flush {
                let chunk_len = (T2W_CHUNK_SIZE + look).min(self.token_buffer.len());
                let chunk: Vec<u32> = self.token_buffer[..chunk_len].to_vec();
                let wav = self.render_chunk(t2w, prompt, &chunk, false)?;
                out_wav.extend_from_slice(&wav);
                let step = T2W_CHUNK_SIZE.min(chunk_len.saturating_sub(look));
                if step == 0 {
                    break;
                }
                self.token_buffer.drain(..step);
                self.turn_flushed = true;
            }
        } else {
            let threshold = T2W_CHUNK_SIZE + look;
            while self.token_buffer.len() >= threshold {
                let chunk: Vec<u32> = self.token_buffer[..threshold].to_vec();
                let wav = self.render_chunk(t2w, prompt, &chunk, false)?;
                out_wav.extend_from_slice(&wav);
                self.token_buffer.drain(..T2W_CHUNK_SIZE);
                self.turn_flushed = true;
            }
        }

        if is_last_chunk {
            if self.policy.short_turn_pad_to > 0
                && !self.turn_flushed
                && self.token_buffer.len() < self.policy.short_turn_pad_to
            {
                let pad = self.policy.short_turn_pad_to - self.token_buffer.len();
                self.token_buffer
                    .resize(self.token_buffer.len() + pad, T2W_SILENCE_TOKEN);
            }
            if !self.token_buffer.is_empty() {
                let final_tokens = std::mem::take(&mut self.token_buffer);
                let wav = self.render_chunk(t2w, prompt, &final_tokens, true)?;
                out_wav.extend_from_slice(&wav);
                self.turn_flushed = true;
            }
        }

        if out_wav.is_empty() {
            return Ok(None);
        }
        if self.policy.left_pad_non_final_to_1s
            && !is_last_chunk
            && out_wav.len() < TOKEN2WAV_SAMPLE_RATE as usize
        {
            let pad = TOKEN2WAV_SAMPLE_RATE as usize - out_wav.len();
            let mut padded = Vec::with_capacity(TOKEN2WAV_SAMPLE_RATE as usize);
            padded.resize(pad, 0.0f32);
            padded.extend_from_slice(&out_wav);
            out_wav = padded;
        }
        Ok(Some(out_wav))
    }
}

/// Compute the 24 kHz 80-bin mel spectrogram `[1, T, 80]` used as the flow prompt
/// conditioning feature (`n_fft=1920, hop=480, fmax=8000, center=false`, reflect-padded 720).
pub fn mel_spectrogram_24k(audio_24k: &Array) -> Result<Array> {
    let mut y = if audio_24k.ndim() == 1 {
        ops::expand_dims(audio_24k, 0)
    } else {
        audio_24k.clone()
    }
    .as_dtype(Dtype::Float32);

    let pad_amount = (1920 - 480) / 2; // 720
    if y.dim(1) <= pad_amount {
        return Err(VocoderError::Audio(format!(
            "prompt audio ({} samples at 24 kHz) is too short for reflect padding of {pad_amount}",
            y.dim(1)
        )));
    }
    y = ops::pad(
        &y,
        &[(0, 0), (pad_amount, pad_amount)],
        Some(ops::PadMode::Reflect),
        None,
    );
    let stft_cfg = StftConfig {
        n_fft: 1920,
        hop_length: 480,
        win_length: Some(1920),
        center: false,
        pad_mode: PadMode::Reflect,
        window: Window::Hann,
    };
    let spec = stft(&y, &stft_cfg)?; // [B, 961, T]
    let mag = stft_magnitude(&spec)?;
    let fb_vals = mel_filterbank_values(&MelConfig {
        sr: TOKEN2WAV_SAMPLE_RATE as i32,
        n_fft: 1920,
        n_mels: 80,
        fmin: 0.0,
        fmax: Some(8_000.0),
        htk: false,
        norm: MelNorm::Slaney,
    })
    .map_err(|e| VocoderError::Audio(e.to_string()))?;
    let filters = Array::from_f32_slice(&fb_vals, &[80, 961]);
    // [B, T, 961] @ [961, 80] -> [B, T, 80]
    let mel = mag
        .transpose_axes(&[0, 2, 1])
        .matmul(&filters.transpose_axes(&[1, 0]));
    Ok(ops::maximum(&mel, &Array::from_f32(1e-5)).log())
}

/// Precomputed voice cloning prompt consumed by [`Token2Wav`].
#[derive(Debug, Clone)]
pub struct VoicePromptCache {
    /// Discrete 25 Hz S3 tokens `[1, N]`.
    pub prompt_token: Array,
    /// Aligned 50 Hz 80-bin mel features `[1, 2*N, 80]`.
    pub prompt_feat: Array,
    /// CAMPPlus speaker embedding `[1, 192]`.
    pub embedding: Array,
}

impl VoicePromptCache {
    /// Persist prompt cache to a compact `.safetensors` file for instant reuse.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let tok = self.prompt_token.as_dtype(Dtype::Int32);
        let feat = self.prompt_feat.as_dtype(Dtype::Float32);
        let emb = self.embedding.as_dtype(Dtype::Float32);
        tok.eval();
        feat.eval();
        emb.eval();

        let tok_bytes: Vec<u8> = tok
            .as_slice::<i32>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let feat_bytes: Vec<u8> = feat
            .as_slice::<f32>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let emb_bytes: Vec<u8> = emb
            .as_slice::<f32>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let to_usize =
            |shape: &[i32]| -> Vec<usize> { shape.iter().map(|&d| d as usize).collect() };
        let mut tensors = HashMap::new();
        tensors.insert(
            "prompt_token",
            TensorView::new(safetensors::Dtype::I32, to_usize(tok.shape()), &tok_bytes)
                .map_err(|e| VocoderError::Serialization(e.to_string()))?,
        );
        tensors.insert(
            "prompt_feat",
            TensorView::new(safetensors::Dtype::F32, to_usize(feat.shape()), &feat_bytes)
                .map_err(|e| VocoderError::Serialization(e.to_string()))?,
        );
        tensors.insert(
            "embedding",
            TensorView::new(safetensors::Dtype::F32, to_usize(emb.shape()), &emb_bytes)
                .map_err(|e| VocoderError::Serialization(e.to_string()))?,
        );
        let bytes = safetensors::serialize(tensors, None)
            .map_err(|e| VocoderError::Serialization(e.to_string()))?;
        std::fs::write(path.as_ref(), bytes)?;
        Ok(())
    }

    /// Load a previously saved prompt cache `.safetensors` file.
    pub fn load_safetensors(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| VocoderError::Serialization(e.to_string()))?;
        let read_i32 = |name: &str| -> Result<Array> {
            let v = st
                .tensor(name)
                .map_err(|e| VocoderError::Serialization(e.to_string()))?;
            let shape: Vec<i32> = v.shape().iter().map(|&d| d as i32).collect();
            let vals: Vec<i32> = v
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            Ok(Array::from_i32_slice_shaped(&vals, &shape))
        };
        let read_f32 = |name: &str| -> Result<Array> {
            let v = st
                .tensor(name)
                .map_err(|e| VocoderError::Serialization(e.to_string()))?;
            let shape: Vec<i32> = v.shape().iter().map(|&d| d as i32).collect();
            let vals: Vec<f32> = v
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            Ok(Array::from_f32_slice(&vals, &shape))
        };
        Ok(Self {
            prompt_token: read_i32("prompt_token")?,
            prompt_feat: read_f32("prompt_feat")?,
            embedding: read_f32("embedding")?,
        })
    }
}

/// Complete native Rust/MLX Token2Wav pipeline matching MiniCPM-o 5.5's
/// `assets/token2wav_causal_vocoder/`.
#[derive(Debug)]
pub struct Token2Wav {
    /// Flow-matching mel generator (`flow.pt`).
    pub flow: CausalMaskedDiffWithXvec,
    /// Non-streaming simplex HiFT vocoder (`hift_original.pt`).
    pub hift_original: StepAudio2HiFTGenerator,
    /// Optional causal streaming HiFT vocoder (`hift.pt`).
    pub hift_causal: Option<CausalHiFTGenerator>,
    /// Optional 25 Hz S3 speech tokenizer (`speech_tokenizer_v2_25hz.onnx`).
    pub s3_tokenizer: Option<S3TokenizerV2>,
    /// Optional CAMPPlus speaker encoder (`campplus.onnx`).
    pub speaker_encoder: Option<StepAudio2CampPlus>,
}

impl Token2Wav {
    /// Load all available Token2Wav assets from `vocoder_dir`
    /// (typically `<model_dir>/assets/token2wav_causal_vocoder`) using default
    /// [`Token2WavPrecision::BFloat16`] precision for the flow encoder and DiT.
    pub fn load(vocoder_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_precision(vocoder_dir, Token2WavPrecision::default())
    }

    /// Load Token2Wav assets with explicit [`Token2WavPrecision`].
    pub fn load_with_precision(
        vocoder_dir: impl AsRef<Path>,
        precision: Token2WavPrecision,
    ) -> Result<Self> {
        let dir = vocoder_dir.as_ref();
        let flow =
            CausalMaskedDiffWithXvec::load_pt_with_precision(dir.join("flow.pt"), precision)?;
        let hift_original_path = dir.join("hift_original.pt");
        let hift_causal_path = dir.join("hift.pt");
        let hift_original = if hift_original_path.is_file() {
            StepAudio2HiFTGenerator::load_pt(&hift_original_path)?
        } else {
            return Err(VocoderError::WeightLoad(format!(
                "missing {}",
                hift_original_path.display()
            )));
        };
        let hift_causal = hift_causal_path
            .is_file()
            .then(|| CausalHiFTGenerator::load_pt(&hift_causal_path))
            .transpose()?;
        let s3_path = dir.join("speech_tokenizer_v2_25hz.onnx");
        let s3_tokenizer = s3_path
            .is_file()
            .then(|| S3TokenizerV2::load_onnx(&s3_path))
            .transpose()?;
        let spk_path = dir.join("campplus.onnx");
        let speaker_encoder = spk_path
            .is_file()
            .then(|| StepAudio2CampPlus::load_onnx(&spk_path))
            .transpose()?;
        Ok(Self {
            flow,
            hift_original,
            hift_causal,
            s3_tokenizer,
            speaker_encoder,
        })
    }

    /// Build a [`VoicePromptCache`] from mono PCM samples at `sample_rate`.
    pub fn prepare_prompt_audio(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<VoicePromptCache> {
        if samples.is_empty() || sample_rate == 0 {
            return Err(VocoderError::Audio("prompt audio must be non-empty".into()));
        }
        let s3 = self.s3_tokenizer.as_ref().ok_or_else(|| {
            VocoderError::Config("speech_tokenizer_v2_25hz.onnx is not loaded".into())
        })?;
        let spk = self
            .speaker_encoder
            .as_ref()
            .ok_or_else(|| VocoderError::Config("campplus.onnx is not loaded".into()))?;

        let raw = Array::from_f32_slice(samples, &[samples.len() as i32]);
        let audio_16k = if sample_rate == S3_SAMPLE_RATE {
            raw.clone()
        } else {
            Resampler::new(sample_rate as i32, S3_SAMPLE_RATE as i32)?.forward(&raw)?
        };
        let audio_24k = if sample_rate == TOKEN2WAV_SAMPLE_RATE {
            raw
        } else {
            Resampler::new(sample_rate as i32, TOKEN2WAV_SAMPLE_RATE as i32)?.forward(&raw)?
        };

        let tok_vec = s3.tokenize_waveform(&audio_16k)?;
        if tok_vec.is_empty() {
            return Err(VocoderError::Audio(
                "prompt audio produced zero S3 tokens".into(),
            ));
        }
        let tok_i32: Vec<i32> = tok_vec.iter().map(|&t| t as i32).collect();
        let prompt_token = Array::from_i32_slice_shaped(&tok_i32, &[1, tok_i32.len() as i32]);
        let embedding = spk.extract_embedding(&audio_16k)?;
        let mut prompt_feat = mel_spectrogram_24k(&audio_24k)?;

        let target_mel_len = (tok_vec.len() * self.flow.token_mel_ratio) as i32;
        let cur_len = prompt_feat.dim(1);
        if cur_len < target_mel_len {
            let last = ops::slice_axis(&prompt_feat, 1, cur_len - 1, cur_len);
            let pad = ops::broadcast_to(&last, &[1, target_mel_len - cur_len, 80]);
            prompt_feat = ops::concatenate_axis(&[&prompt_feat, &pad], 1);
        } else if cur_len > target_mel_len {
            prompt_feat = ops::slice_axis(&prompt_feat, 1, 0, target_mel_len);
        }
        prompt_token.eval();
        prompt_feat.eval();
        embedding.eval();
        Ok(VoicePromptCache {
            prompt_token,
            prompt_feat,
            embedding,
        })
    }

    /// Build a [`VoicePromptCache`] by decoding any audio file supported by macOS AudioToolbox / WAV.
    pub fn prepare_prompt_file(&self, path: impl AsRef<Path>) -> Result<VoicePromptCache> {
        let bytes = std::fs::read(path.as_ref())?;
        let wav = read_audio(&bytes, 60.0)?;
        self.prepare_prompt_audio(&wav.mono(), wav.sample_rate)
    }

    /// Build or load a disk-cached [`VoicePromptCache`] keyed by the SHA-256 of
    /// `wav_path`'s raw bytes, skipping ONNX S3 + CAMPPlus extraction on hits.
    pub fn prepare_prompt_file_cached(
        &self,
        wav_path: impl AsRef<Path>,
        cache_dir: impl AsRef<Path>,
    ) -> Result<VoicePromptCache> {
        use sha2::{Digest, Sha256};

        let bytes = std::fs::read(wav_path.as_ref())?;
        let digest = Sha256::digest(&bytes);
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        let cache_path = cache_dir.as_ref().join(format!("{hex}.safetensors"));
        if cache_path.is_file()
            && let Ok(cached) = VoicePromptCache::load_safetensors(&cache_path)
        {
            return Ok(cached);
        }
        let wav = read_audio(&bytes, 60.0)?;
        let prompt = self.prepare_prompt_audio(&wav.mono(), wav.sample_rate)?;
        if std::fs::create_dir_all(cache_dir.as_ref()).is_ok() {
            let _ = prompt.save_safetensors(&cache_path);
        }
        Ok(prompt)
    }

    /// Synthesize 24 kHz mono PCM from discrete S3 tokens using non-streaming `hift_original.pt`.
    pub fn synthesize(
        &self,
        speech_tokens: &[u32],
        prompt: &VoicePromptCache,
        n_timesteps: usize,
    ) -> Result<Vec<f32>> {
        let mel = self.flow.inference(
            speech_tokens,
            &prompt.prompt_token,
            &prompt.prompt_feat,
            &prompt.embedding,
            n_timesteps,
        )?;
        self.hift_original.inference(&mel)
    }

    /// Synthesize 24 kHz mono PCM from discrete S3 tokens using causal `hift.pt`.
    pub fn synthesize_causal(
        &self,
        speech_tokens: &[u32],
        prompt: &VoicePromptCache,
        n_timesteps: usize,
    ) -> Result<Vec<f32>> {
        let hift = self
            .hift_causal
            .as_ref()
            .ok_or_else(|| VocoderError::Config("causal hift.pt is not loaded".into()))?;
        let mel = self.flow.inference(
            speech_tokens,
            &prompt.prompt_token,
            &prompt.prompt_feat,
            &prompt.embedding,
            n_timesteps,
        )?;
        hift.inference(&mel)
    }
}

#[cfg(test)]
mod tests;
