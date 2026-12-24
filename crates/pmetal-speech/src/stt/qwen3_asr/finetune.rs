//! Fine-tuning a Qwen3-ASR model on recordings and their transcripts.
//!
//! Each recording becomes the prompt transcription reads (the context, if
//! any, as the system turn; the audio as the user's), followed by what the
//! model is to write: `language {name}<asr_text>{transcript}` and the end of
//! its turn. The loss is the cross-entropy of those tokens alone, as the
//! reference script trains it, and the audio encoder trains with the
//! language model. The encoder attends within its 8 s windows, as
//! transcription does here.
//!
//! The weights train in float32 and are saved in bfloat16, in the official
//! release's layout. The reference trains the bfloat16 weights themselves,
//! where a step at its learning rate is smaller than bfloat16 resolves beside
//! most weights.

use super::chunks;
use super::encoder::conv_weight_to_torch;
use super::model::Thinker;
use super::{Qwen3Asr, SAMPLE_RATE, TEXT_MARKER};
use crate::error::{Result, SpeechError};
use crate::finetune::{
    CacheLimit, FinetuneOptions, FinetuneReport, copy_model_files, cross_entropy_sum,
};
use crate::stt::audio::to_model_rate;
use pmetal_core::{LrSchedulerType, TrainingCallback};
use pmetal_runtime::compat::{Array, Dtype, Exception, ModuleParametersExt, ops};
use std::collections::BTreeMap;
use std::path::Path;

/// The longest recording trained on, in seconds: the longest transcription
/// reads in one piece.
const MAX_SECONDS: f64 = chunks::MAX_CHUNK_SECONDS;

/// One recording and its transcript.
#[derive(Debug, Clone)]
pub struct TranscriptSample {
    /// Mono samples in `[-1, 1]`.
    pub audio: Vec<f32>,
    /// Its rate, in Hz.
    pub sample_rate: u32,
    /// What it says, as written; or the model's whole output,
    /// `language English<asr_text>...`, as the reference's data gives it.
    pub text: String,
    /// The language spoken (`English`, `en`); left out, `None`, which teaches
    /// the model no language for it, as the reference does.
    pub language: Option<String>,
    /// Words the recording is likely to hold, as transcription's `context`.
    pub context: Option<String>,
}

/// A recording made ready to train on.
#[derive(Debug, Clone)]
pub(crate) struct Example {
    /// Its log-mel features, `[n_mels, frames]`.
    pub(crate) features: Array,
    /// The prompt's token ids, then the target's.
    pub(crate) ids: Vec<u32>,
    /// How many of `ids` are the prompt's.
    pub(crate) prompt_len: usize,
}

impl Example {
    fn target_len(&self) -> usize {
        self.ids.len() - self.prompt_len
    }
}

/// Recordings ready to fine-tune a recognizer on.
#[derive(Debug, Clone, Default)]
pub struct TranscriptData {
    examples: Vec<Example>,
}

/// What a recognizer fine-tune reads: what it is to learn, what it is to keep
/// knowing, and what it is measured on.
#[derive(Debug, Clone, Copy)]
pub struct TranscriptSets<'a> {
    /// The recordings to learn from.
    pub train: &'a TranscriptData,
    /// General speech, drawn into every batch at
    /// [`FinetuneOptions::replay_share`], so the model keeps transcribing what
    /// it did: fine-tuned on 120 sentences of new names alone, a recognizer
    /// learned the names and tripled its word error rate on general speech.
    pub replay: Option<&'a TranscriptData>,
    /// Held out and evaluated as training goes (with a `patience`, choosing
    /// the weights kept); general speech here measures what is forgotten.
    pub held_out: Option<&'a TranscriptData>,
}

impl TranscriptData {
    /// How many recordings.
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// The tokens the model learns to write, across every recording.
    pub fn target_tokens(&self) -> usize {
        self.examples.iter().map(Example::target_len).sum()
    }
}

impl FinetuneOptions {
    /// A recognizer fine-tune's settings, chosen to learn new words without
    /// forgetting: low-rank adapters of rank 16 at 1e-4 (falling linearly),
    /// two passes, 8 recordings a step, half of each drawn from the replay
    /// recordings when there are any; no weight decay, gradients clipped to a
    /// norm of 1. A full fine-tune (`lora_rank: 0`) wants about 5e-6. The
    /// reference script's settings (every weight at 2e-5) tripled the word
    /// error rate on general speech of a model taught 496 sentences of new
    /// names; these left it as it was, given general recordings to replay.
    pub fn transcription() -> Self {
        Self {
            epochs: 2,
            batch_size: 8,
            learning_rate: 1e-4,
            warmup_steps: 0,
            schedule: LrSchedulerType::Linear,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            seed: 0,
            replay_share: 0.5,
            eval_every: 0,
            patience: 0,
            lora_rank: 16,
        }
    }
}

impl Qwen3Asr {
    /// Make recordings and their transcripts ready to fine-tune this model
    /// on: each one's features, prompt and target.
    pub fn prepare_transcripts(&self, samples: &[TranscriptSample]) -> Result<TranscriptData> {
        let audio_token = self.model.config.thinker_config.audio_token_id;
        let end = self
            .tokenizer
            .inner()
            .token_to_id("<|im_end|>")
            .ok_or_else(|| SpeechError::Config("the tokenizer has no <|im_end|>".into()))?;
        let _cache = CacheLimit::set();
        let mut examples = Vec::with_capacity(samples.len());
        for (i, sample) in samples.iter().enumerate() {
            let audio = to_model_rate(&sample.audio, sample.sample_rate)?;
            let seconds = audio.len() as f64 / f64::from(SAMPLE_RATE);
            if audio.len() < SAMPLE_RATE as usize / 10 {
                return Err(SpeechError::Request(format!(
                    "recording {i} is shorter than a tenth of a second"
                )));
            }
            if seconds > MAX_SECONDS {
                return Err(SpeechError::Request(format!(
                    "recording {i} runs {seconds:.0} s; split it into recordings of at most {MAX_SECONDS:.0} s"
                )));
            }
            let audio = chunks::normalized(&audio);
            let waveform = Array::from_f32_slice(&audio, &[audio.len() as i32]);
            let features = self.front_end.features(&waveform)?;
            let audio_tokens = self
                .model
                .config
                .thinker_config
                .audio_config
                .audio_tokens(features.dim(1)) as usize;
            let prompt = self.prompt_ids(audio_tokens, sample.context.as_deref(), None)?;
            let target = self.target(sample).map_err(|e| match e {
                SpeechError::Request(why) => SpeechError::Request(format!("recording {i}: {why}")),
                other => other,
            })?;
            let mut ids = prompt.clone();
            ids.extend(self.tokenizer.encode(&target)?);
            ids.push(end);
            debug_assert_eq!(
                ids.iter().filter(|&&t| t == audio_token).count(),
                audio_tokens
            );
            examples.push(Example {
                features,
                ids,
                prompt_len: prompt.len(),
            });
        }
        Ok(TranscriptData { examples })
    }

    /// What the model is to write for `sample`.
    fn target(&self, sample: &TranscriptSample) -> Result<String> {
        let text = sample.text.trim();
        if text.starts_with("language ") && text.contains(TEXT_MARKER) {
            return Ok(text.to_owned());
        }
        if text.is_empty() {
            return Err(SpeechError::Request("the transcript is empty".into()));
        }
        let language = match sample.language.as_deref().map(str::trim) {
            Some(asked) if !asked.is_empty() => self.language(asked)?,
            _ => "None".to_owned(),
        };
        Ok(format!("language {language}{TEXT_MARKER}{text}"))
    }

    /// Fine-tune the encoder and the language model on `data`, in place;
    /// [`save`](Self::save) then writes the model. The model must be an
    /// unquantized release loaded in float32 ([`from_dir_as`](Self::from_dir_as)).
    pub fn finetune(
        &mut self,
        data: TranscriptSets<'_>,
        options: &FinetuneOptions,
        callbacks: &mut dyn TrainingCallback,
    ) -> Result<FinetuneReport> {
        if self.model.config.quantization.is_some() {
            return Err(SpeechError::Request(
                "a quantized model cannot be fine-tuned; start from the official release".into(),
            ));
        }
        if options.lora_rank == 0 && self.model.dtype != Dtype::Float32 {
            return Err(SpeechError::Request(format!(
                "full fine-tuning needs the model in float32 (load it with from_dir_as); in {:?} a step at learning rate {} rounds away (or set lora_rank > 0 to train f32 LoRA adapters over a {:?} base)",
                self.model.dtype, options.learning_rate, self.model.dtype
            )));
        }
        let none = TranscriptData::default();
        train(
            &mut self.model.weights.thinker,
            self.model.config.thinker_config.audio_token_id,
            crate::finetune::Examples {
                train: &data.train.examples,
                replay: &data.replay.unwrap_or(&none).examples,
                held_out: &data.held_out.unwrap_or(&none).examples,
            },
            options,
            callbacks,
        )
    }

    /// Write the fine-tuned model to `out_dir`, beside the model it started
    /// from in `base_dir`: that model's config, tokenizer and processor
    /// settings, and the weights in bfloat16 in the official release's layout.
    pub fn save(&self, base_dir: &Path, out_dir: &Path) -> Result<()> {
        if self.model.config.quantization.is_some() {
            return Err(SpeechError::Request(
                "cannot save a quantized ASR model as bfloat16 safetensors".into(),
            ));
        }
        std::fs::create_dir_all(out_dir)?;
        let canon_base = std::fs::canonicalize(base_dir)?;
        let canon_out = std::fs::canonicalize(out_dir)?;
        if canon_base == canon_out || canon_out.starts_with(&canon_base) {
            return Err(SpeechError::Request(
                "the fine-tuned model must be written outside the base model directory".into(),
            ));
        }
        copy_model_files(base_dir, out_dir)?;
        std::fs::copy(base_dir.join("config.json"), out_dir.join("config.json"))?;
        let tensors = release_tensors(&self.model.weights.thinker, Dtype::Bfloat16);
        let entries: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(
            out_dir.join("model.safetensors").to_string_lossy().as_ref(),
            &entries,
        )
        .map_err(Exception::from)?;
        Ok(())
    }
}

/// The thinker's weights as the official release names and lays them out
/// (`thinker.`-prefixed, convolutions in PyTorch's layout), in `dtype`.
pub(crate) fn release_tensors(thinker: &Thinker, dtype: Dtype) -> BTreeMap<String, Array> {
    let convolutions =
        ["conv2d1", "conv2d2", "conv2d3"].map(|name| format!("audio_tower.{name}.weight"));
    thinker
        .flatten_params()
        .into_iter()
        .map(|(key, value)| {
            let value = match convolutions.iter().any(|c| **c == *key) {
                true => conv_weight_to_torch(&value),
                false => value,
            };
            (format!("thinker.{key}"), value.as_dtype(dtype))
        })
        .collect()
}

/// Train the thinker on `examples`: a batch's loss is the mean cross-entropy
/// over its targets' tokens.
pub(crate) fn train(
    thinker: &mut Thinker,
    audio_token: u32,
    examples: crate::finetune::Examples<'_, Example>,
    options: &FinetuneOptions,
    callbacks: &mut dyn TrainingCallback,
) -> Result<FinetuneReport> {
    crate::finetune::train(
        thinker,
        examples,
        options,
        callbacks,
        // The language model's layers; the audio encoder stays as it is.
        |name| name.starts_with("model.layers."),
        |batch| 1.0 / batch.iter().map(|e| e.target_len()).sum::<usize>().max(1) as f32,
        |thinker, example, &scale| {
            Ok(example_loss(thinker, audio_token, example)?.multiply(&Array::from_f32(scale)))
        },
        Example::target_len,
    )
}

/// One recording's cross-entropy, summed over its target's tokens: the
/// encoder reads its features, the language model the prompt with them in
/// place of its audio placeholders and the target after it.
pub(crate) fn example_loss(
    thinker: &mut Thinker,
    audio_token: u32,
    example: &Example,
) -> Result<Array> {
    let audio = thinker.audio_tower.forward(&example.features)?;
    let embeds = thinker.prompt_embeds(&example.ids, audio_token, &audio)?;
    let hidden = thinker.hidden_states(&embeds)?;
    // The state at each position names the token after it.
    let (from, to) = (example.prompt_len as i32 - 1, example.ids.len() as i32 - 1);
    let logits = thinker.logits(&ops::slice_axis(&hidden, 1, from, to));
    let labels: Vec<i32> = example.ids[example.prompt_len..]
        .iter()
        .map(|&t| t as i32)
        .collect();
    Ok(cross_entropy_sum(&logits, &labels))
}
