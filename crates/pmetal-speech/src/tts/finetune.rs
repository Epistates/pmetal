//! Fine-tuning a Qwen3-TTS Base model on one speaker, into a CustomVoice
//! model that speaks in their voice by name.
//!
//! Each recording becomes a training sequence laid out as a CustomVoice
//! request's prompt is at inference: the speaker's vector in the speaker
//! slot and the whole text before the speech, then the recording's frames,
//! each the sum of its codebooks' embeddings with the text track's padding.
//! The talker learns each frame's first code from the state before the frame
//! (and the end of speech from the state after the last), and the code
//! predictor learns the frame's other codes from that same state and the
//! codes before each, as generation draws them. The loss is the talker's mean
//! cross-entropy plus 0.3 times the code predictor's, the reference's
//! weighting.
//!
//! The reference's script trains a different objective from the one its
//! inference runs, which pmetal does not copy: it leaves out the text
//! projection (on the 0.6B models the sum then fails); it shifts the talker's
//! labels twice, so a state learns the first code of the frame after next;
//! it gives the code predictor the state of the frame itself, which has
//! already read the frame's codes, rather than the state before it; and it
//! shifts the code predictor's labels twice too, so each head learns the
//! next codebook's code and the last learns none.
//!
//! The weights are trained in float32: at the learning rates speaker
//! fine-tuning takes (about 2e-6), a step is smaller than bfloat16 can
//! represent beside most weights, and would be rounded away.

use super::config::Qwen3TtsConfig;
use super::model::Talker;
use super::prompt::{self, PromptParts, SpeakerSlot, TextInput};
use super::{Qwen3Tts, TtsModelKind, to_speaker_rate};
use crate::error::{Result, SpeechError};
use pmetal_core::{LearningRateScheduler, LrSchedulerType, StepMetrics, TrainingCallback};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParameters, ModuleParametersExt, nn, ops,
    optimizers::{AdamWBuilder, Optimizer},
};
use pmetal_runtime::nn::with_training_mode;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// The codec id a fine-tuned speaker takes, as the reference saves it.
pub const SPEAKER_CODEC_ID: u32 = 3000;

/// One recording of the speaker and what it says.
#[derive(Debug, Clone)]
pub struct SpeakerSample {
    /// Mono samples in `[-1, 1]`.
    pub audio: Vec<f32>,
    /// Its rate, in Hz.
    pub sample_rate: u32,
    /// What it says.
    pub text: String,
    /// The language spoken, as the model names it, or `auto`.
    pub language: String,
}

/// A recording made ready to train on: the turn's token ids and the codes.
#[derive(Debug, Clone)]
pub(crate) struct Example {
    /// `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`.
    pub(crate) turn_ids: Vec<u32>,
    /// The language, as the model names it, or `auto`.
    pub(crate) language: String,
    /// `[frames][codebooks]`.
    pub(crate) codes: Vec<Vec<u32>>,
}

/// The speaker's recordings, ready to train on, and their voice.
#[derive(Debug, Clone)]
pub struct SpeakerData {
    examples: Vec<Example>,
    /// The speaker's vector, `[hidden]`.
    embedding: Array,
}

impl SpeakerData {
    /// How many recordings.
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// The frames of codes across every recording (12.5 a second).
    pub fn frames(&self) -> usize {
        self.examples.iter().map(|e| e.codes.len()).sum()
    }
}

/// How the fine-tune runs.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneOptions {
    /// Passes over the recordings.
    pub epochs: usize,
    /// Recordings a step.
    pub batch_size: usize,
    /// The peak learning rate.
    pub learning_rate: f32,
    /// Steps the learning rate rises over at the start.
    pub warmup_steps: usize,
    /// AdamW's weight decay.
    pub weight_decay: f32,
    /// The longest gradient norm a step takes; 0 for no clipping.
    pub max_grad_norm: f32,
    /// The code predictor's share of the loss.
    pub predictor_weight: f32,
    /// The order the recordings come in, each epoch.
    pub seed: u64,
}

impl Default for FinetuneOptions {
    fn default() -> Self {
        Self {
            epochs: 3,
            batch_size: 2,
            learning_rate: 2e-6,
            warmup_steps: 0,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            predictor_weight: 0.3,
            seed: 0,
        }
    }
}

/// What a fine-tune did.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneReport {
    /// Each step's loss.
    pub losses: Vec<f32>,
    /// Whether a callback stopped it before the last step.
    pub stopped: bool,
}

impl Qwen3Tts {
    /// Make a speaker's recordings ready to fine-tune this Base model on:
    /// each one's codes, from the codec's encoder, and its text; and the
    /// speaker's vector, from `reference` (a few seconds of the speaker,
    /// mono, at `reference_rate` Hz).
    pub fn prepare_speaker(
        &self,
        samples: &[SpeakerSample],
        reference: &[f32],
        reference_rate: u32,
    ) -> Result<SpeakerData> {
        if self.kind != TtsModelKind::Base {
            return Err(SpeechError::Request(format!(
                "a speaker is fine-tuned from a Base model; this is a {:?} model",
                self.kind
            )));
        }
        let Some(encoder) = self.codec_encoder.as_ref() else {
            return Err(SpeechError::Config(
                "this Base model has no codec encoder".into(),
            ));
        };
        let embedding = self.clone_voice(reference, reference_rate)?.embedding;
        let groups = self.model.config.talker_config.num_code_groups as usize;
        let languages = self.languages();
        let mut examples = Vec::with_capacity(samples.len());
        for (i, sample) in samples.iter().enumerate() {
            let Some(language) = languages
                .iter()
                .find(|l| l.eq_ignore_ascii_case(sample.language.trim()))
            else {
                return Err(SpeechError::Request(format!(
                    "recording {i}: `{}` is not one of the model's languages ({})",
                    sample.language,
                    languages.join(", ")
                )));
            };
            let text = sample.text.trim();
            if text.is_empty() {
                return Err(SpeechError::Request(format!("recording {i} has no text")));
            }
            let audio = to_speaker_rate(&sample.audio, sample.sample_rate)?;
            let codes = encoder.encode(&audio, groups)?;
            if codes.is_empty() {
                return Err(SpeechError::Request(format!(
                    "recording {i} holds no audio"
                )));
            }
            let turn_ids = self.tokenize(&format!(
                "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
            ))?;
            examples.push(Example {
                turn_ids,
                language: (*language).to_owned(),
                codes,
            });
        }
        Ok(SpeakerData {
            examples,
            embedding,
        })
    }

    /// Fine-tune this Base model's talker and code predictor on `data`, in
    /// place; [`save_custom_voice`](Self::save_custom_voice) then writes the
    /// CustomVoice model it has become. The model must have been loaded in
    /// float32 ([`from_dir_as`](Self::from_dir_as)): in bfloat16 most steps
    /// would round away.
    pub fn finetune_speaker(
        &mut self,
        data: &SpeakerData,
        options: &FinetuneOptions,
        callbacks: &mut dyn TrainingCallback,
    ) -> Result<FinetuneReport> {
        if self.kind != TtsModelKind::Base {
            return Err(SpeechError::Request(format!(
                "a speaker is fine-tuned from a Base model; this is a {:?} model",
                self.kind
            )));
        }
        if self.model.dtype != Dtype::Float32 {
            return Err(SpeechError::Request(format!(
                "fine-tuning needs the model in float32 (load it with from_dir_as); in {:?} a step at learning rate {} rounds away",
                self.model.dtype, options.learning_rate
            )));
        }
        let embedding = data.embedding.as_dtype(Dtype::Float32);
        train(
            &mut self.model.weights.talker,
            &self.model.config,
            &data.examples,
            SpeakerSlot::Vector(&embedding),
            options,
            callbacks,
        )
    }

    /// Write the fine-tuned model to `out_dir` as a CustomVoice model whose
    /// one speaker, `name`, is the one trained: the files of `base_dir` (the
    /// Base model it started from: tokenizer, codec), the config naming the
    /// speaker, and the talker's weights in bfloat16, with the speaker's
    /// vector in the codec embedding's row [`SPEAKER_CODEC_ID`].
    pub fn save_custom_voice(
        &self,
        base_dir: &Path,
        out_dir: &Path,
        name: &str,
        data: &SpeakerData,
    ) -> Result<()> {
        let name = name.trim().to_lowercase();
        if name.is_empty() || name.contains(char::is_whitespace) {
            return Err(SpeechError::Request(format!(
                "a speaker's name is one word, not `{name}`"
            )));
        }
        std::fs::create_dir_all(out_dir)?;
        if std::fs::canonicalize(base_dir)? == std::fs::canonicalize(out_dir)? {
            return Err(SpeechError::Request(
                "the fine-tuned model is written beside its Base model, not over it".into(),
            ));
        }
        copy_model_files(base_dir, out_dir)?;

        // The config: a CustomVoice model with one speaker.
        let config_path = base_dir.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&config_path)?)
                .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
        let root = config
            .as_object_mut()
            .ok_or_else(|| SpeechError::Config("the config is not an object".into()))?;
        root.insert("tts_model_type".into(), "custom_voice".into());
        root.remove("speaker_encoder_config");
        let talker = root
            .get_mut("talker_config")
            .and_then(|t| t.as_object_mut())
            .ok_or_else(|| SpeechError::Config("the config has no talker_config".into()))?;
        let mut speakers = serde_json::Map::new();
        speakers.insert(name.clone(), SPEAKER_CODEC_ID.into());
        talker.insert("spk_id".into(), speakers.into());
        let mut dialects = serde_json::Map::new();
        dialects.insert(name, false.into());
        talker.insert("spk_is_dialect".into(), dialects.into());
        std::fs::write(
            out_dir.join("config.json"),
            serde_json::to_string_pretty(&config)
                .map_err(|e| SpeechError::Config(e.to_string()))?,
        )?;

        // The weights: the talker's, the speaker's vector in its row.
        let mut tensors: BTreeMap<String, Array> = self
            .model
            .weights
            .talker
            .flatten_params()
            .into_iter()
            .map(|(key, value)| (format!("talker.{key}"), value.as_dtype(Dtype::Bfloat16)))
            .collect();
        let table_key = "talker.model.codec_embedding.weight";
        let table = tensors
            .remove(table_key)
            .ok_or_else(|| SpeechError::Config(format!("the talker has no `{table_key}`")))?;
        let row = SPEAKER_CODEC_ID as i32;
        if row >= table.dim(0) {
            return Err(SpeechError::Config(format!(
                "the codec embedding has {} rows, none for the speaker at {row}",
                table.dim(0)
            )));
        }
        let vector = data.embedding.as_dtype(Dtype::Bfloat16).reshape(&[1, -1]);
        let table = ops::concatenate_axis(
            &[
                &ops::slice_axis(&table, 0, 0, row),
                &vector,
                &ops::slice_axis(&table, 0, row + 1, table.dim(0)),
            ],
            0,
        );
        tensors.insert(table_key.to_owned(), table);
        let entries: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(
            out_dir.join("model.safetensors").to_string_lossy().as_ref(),
            &entries,
        )
        .map_err(Exception::from)?;
        Ok(())
    }
}

/// Train the talker and its code predictor on `examples`, each read with
/// `speaker` in the prompt's speaker slot.
pub(crate) fn train(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    examples: &[Example],
    speaker: SpeakerSlot<'_>,
    options: &FinetuneOptions,
    callbacks: &mut dyn TrainingCallback,
) -> Result<FinetuneReport> {
    if examples.is_empty() {
        return Err(SpeechError::Request("no recordings to train on".into()));
    }
    let epochs = options.epochs.max(1);
    let batch_size = options.batch_size.max(1);
    let steps = examples.len().div_ceil(batch_size) * epochs;
    let mut optimizer = AdamWBuilder::new(options.learning_rate)
        .weight_decay(options.weight_decay)
        .build()?;
    let scheduler = LearningRateScheduler::new(
        f64::from(options.learning_rate),
        steps,
        options.warmup_steps,
        LrSchedulerType::Constant,
    );
    let predictor_weight = options.predictor_weight;

    let mut losses = Vec::with_capacity(steps);
    let mut stopped = false;
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let mut step = 0;
    callbacks.on_train_start();
    'epochs: for epoch in 0..epochs {
        callbacks.on_epoch_start(epoch);
        shuffle(&mut order, options.seed.wrapping_add(epoch as u64));
        for chunk in order.chunks(batch_size) {
            let started = Instant::now();
            callbacks.on_step_start(step + 1);
            let lr = scheduler.get_lr(step);
            optimizer.set_lr(lr as f32);
            let batch: Vec<&Example> = chunk.iter().map(|&i| &examples[i]).collect();
            let mut vag = nn::value_and_grad(|talker: &mut Talker, examples: &[&Example]| {
                batch_loss(talker, config, examples, speaker, predictor_weight)
            });
            let (loss, mut grads) = with_training_mode(|| vag(talker, &batch))?;
            let grad_norm = (options.max_grad_norm > 0.0).then(|| {
                pmetal_runtime::training::clip_grad_norm_map(&mut grads, options.max_grad_norm)
            });
            optimizer.update(talker, grads)?;
            pmetal_runtime::compat::eval_params(talker.trainable_parameters())?;
            loss.eval();
            pmetal_runtime::check_unobserved_error().map_err(Exception::from)?;
            let value = loss.item_f32();
            if !value.is_finite() {
                return Err(SpeechError::Request(format!(
                    "the loss became {value} at step {}; try a lower learning rate",
                    step + 1
                )));
            }
            losses.push(value);
            step += 1;
            let tokens: usize = batch.iter().map(|e| e.codes.len()).sum();
            let seconds = started.elapsed().as_secs_f64();
            callbacks.on_step_end_with_metrics(&StepMetrics {
                step,
                epoch,
                total_epochs: epochs,
                total_steps: steps,
                loss: f64::from(value),
                lr,
                tok_sec: tokens as f64 / seconds.max(1e-9),
                total_ms: seconds * 1e3,
                tokens,
                grad_norm: grad_norm.map(|n| f64::from(n.item_f32())),
                ..StepMetrics::default()
            });
            if callbacks.should_stop() {
                stopped = step < steps;
                break 'epochs;
            }
        }
    }
    callbacks.on_train_end();
    Ok(FinetuneReport { losses, stopped })
}

/// The batch's loss: the talker's mean cross-entropy over its predicted
/// first codes (and the ends of speech), plus `predictor_weight` times the
/// code predictor's over the other codes.
fn batch_loss(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    examples: &[&Example],
    speaker: SpeakerSlot<'_>,
    predictor_weight: f32,
) -> std::result::Result<Array, Exception> {
    let mut talker_sum = Array::from_f32(0.0);
    let mut predictor_sum = Array::from_f32(0.0);
    let (mut talker_count, mut predictor_count) = (0usize, 0usize);
    for example in examples {
        let sums = example_loss(talker, config, example, speaker)
            .map_err(|e| Exception::custom(e.to_string()))?;
        talker_sum = talker_sum.add(&sums.talker);
        predictor_sum = predictor_sum.add(&sums.predictor);
        talker_count += sums.talker_count;
        predictor_count += sums.predictor_count;
    }
    let talker_mean = talker_sum.divide(&Array::from_f32(talker_count.max(1) as f32));
    let predictor_mean = predictor_sum.divide(&Array::from_f32(predictor_count.max(1) as f32));
    Ok(talker_mean.add(&predictor_mean.multiply(&Array::from_f32(predictor_weight))))
}

/// One recording's summed cross-entropies, and how many codes each sums.
pub(crate) struct LossSums {
    pub(crate) talker: Array,
    pub(crate) predictor: Array,
    pub(crate) talker_count: usize,
    pub(crate) predictor_count: usize,
}

/// One recording's losses, from one pass of the talker over its prompt and
/// frames and one of the code predictor over every frame at once.
pub(crate) fn example_loss(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    example: &Example,
    speaker: SpeakerSlot<'_>,
) -> Result<LossSums> {
    let t = &config.talker_config;
    let groups = t.num_code_groups as usize;
    let frames = example.codes.len() as i32;
    let parts = PromptParts {
        turn_ids: &example.turn_ids,
        instruct_ids: None,
        speaker,
        language: &example.language,
        text_input: TextInput::Prompt,
        reference: None,
    };
    let prompt = prompt::build(talker, config, &parts)?;
    let prompt_len = prompt.embeds.dim(1);
    // Each frame with the text track's padding, as generation reads it.
    let frame_embeds = talker.embed_frames(&example.codes)?.add(&prompt.text_pad);
    let input = ops::concatenate_axis(&[&prompt.embeds, &frame_embeds], 1);
    let hidden = talker.hidden_states(&input)?;

    // The talker: the state before each frame names its first code, the
    // state after the last the end of speech.
    let states = ops::slice_axis(&hidden, 1, prompt_len - 1, prompt_len + frames);
    let logits = talker
        .codec_head
        .forward(&states)
        .reshape(&[frames + 1, -1]);
    let column = |g: usize| -> Vec<i32> { example.codes.iter().map(|f| f[g] as i32).collect() };
    let mut first = column(0);
    first.push(t.codec_eos_token_id as i32);
    let talker_ce = cross_entropy_sum(&logits, &first);

    // The code predictor, every frame a row: the state that named the
    // frame's first code, the first code's embedding, then each later
    // codebook's code before the next is predicted.
    let width = hidden.dim(2);
    let before = ops::slice_axis(&states, 1, 0, frames).reshape(&[frames, 1, width]);
    let mut inputs = vec![
        before,
        talker.embed_codec_token(&Array::from_i32_slice(&column(0))),
    ];
    for g in 1..groups - 1 {
        inputs.push(
            talker
                .code_predictor
                .embed(g, &Array::from_i32_slice(&column(g)))?,
        );
    }
    let refs: Vec<&Array> = inputs.iter().collect();
    let predictor_hidden = talker
        .code_predictor
        .hidden_states(&ops::concatenate_axis(&refs, 1))?;
    let mut predictor_ce = Array::from_f32(0.0);
    for g in 1..groups {
        let state = ops::slice_axis(&predictor_hidden, 1, g as i32, g as i32 + 1);
        let logits = talker
            .code_predictor
            .head(g, &state)?
            .reshape(&[frames, -1]);
        predictor_ce = predictor_ce.add(&cross_entropy_sum(&logits, &column(g)));
    }
    Ok(LossSums {
        talker: talker_ce,
        predictor: predictor_ce,
        talker_count: frames as usize + 1,
        predictor_count: frames as usize * (groups - 1),
    })
}

/// The summed cross-entropy of `logits` (`[n, vocab]`) against `labels`.
fn cross_entropy_sum(logits: &Array, labels: &[i32]) -> Array {
    logits
        .as_dtype(Dtype::Float32)
        .cross_entropy_sparse(&Array::from_i32_slice(labels), -1)
        .sum(None)
}

/// A fixed shuffle of `order` (xorshift from `seed`).
fn shuffle(order: &mut [usize], seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..order.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
}

/// Copy a Base model's files that a CustomVoice model shares into `to`:
/// the tokenizer, the codec (`speech_tokenizer/`, weights and all) and the
/// generation settings. Its own weights, config and README are not the
/// fine-tuned model's.
fn copy_model_files(from: &Path, to: &Path) -> Result<()> {
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let own = name.starts_with("model") && name.contains(".safetensors")
            || name == "config.json"
            || name == "README.md";
        if own || name.starts_with("._") || name.starts_with('.') {
            continue;
        }
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    // Weights a previous save left that would load beside the new ones.
    for entry in std::fs::read_dir(to)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("model") && name.contains(".safetensors") {
            std::fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

/// Copy a directory, recursively (following links, as a Hub cache's
/// snapshot holds them), leaving out dot files.
fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}
