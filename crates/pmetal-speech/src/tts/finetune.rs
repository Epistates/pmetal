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
use crate::finetune::{
    CacheLimit, FinetuneOptions, FinetuneReport, copy_model_files, cross_entropy_sum,
};
use pmetal_core::{LrSchedulerType, TrainingCallback};
use pmetal_runtime::compat::{Array, Dtype, Exception, ModuleParametersExt, ops};
use std::collections::BTreeMap;
use std::path::Path;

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

/// The code predictor's share of the loss, the reference's weighting.
const PREDICTOR_WEIGHT: f32 = 0.3;

impl FinetuneOptions {
    /// A speaker fine-tune's settings: three passes over the recordings,
    /// two a step, at a constant 2e-6 with AdamW's weight decay at 0.01 and
    /// gradients clipped to a norm of 1.
    pub fn speaker() -> Self {
        Self {
            epochs: 3,
            batch_size: 2,
            learning_rate: 2e-6,
            warmup_steps: 0,
            schedule: LrSchedulerType::Constant,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            seed: 0,
            replay_share: 0.0,
            eval_every: 0,
            patience: 0,
            lora_rank: 0,
        }
    }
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
        let _cache = CacheLimit::set();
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
        if options.lora_rank == 0 && self.model.dtype != Dtype::Float32 {
            return Err(SpeechError::Request(format!(
                "full fine-tuning needs the model in float32 (load it with from_dir_as); in {:?} a step at learning rate {} rounds away (or set lora_rank > 0 to train f32 LoRA adapters over a {:?} base)",
                self.model.dtype, options.learning_rate, self.model.dtype
            )));
        }
        if options.replay_share > 0.0 {
            return Err(SpeechError::Request(
                "speaker fine-tuning does not take a replay corpus; set replay_share = 0.0"
                    .to_string(),
            ));
        }
        let embedding = data.embedding.as_dtype(self.model.dtype);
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
/// `speaker` in the prompt's speaker slot. A batch's loss is the talker's
/// mean cross-entropy over its first codes and ends of speech, plus
/// [`PREDICTOR_WEIGHT`] times the code predictor's over the other codes.
pub(crate) fn train(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    examples: &[Example],
    speaker: SpeakerSlot<'_>,
    options: &FinetuneOptions,
    callbacks: &mut dyn TrainingCallback,
) -> Result<FinetuneReport> {
    let groups = config.talker_config.num_code_groups as usize;
    // When eval_every / patience is requested and we have at least 2 examples,
    // carve out a deterministic held-out split (10%, min 1) so early stopping
    // and best-checkpoint restoration actually run instead of silently no-oping.
    let (train_slice, held_out_slice) =
        if (options.eval_every > 0 || options.patience > 0) && examples.len() >= 2 {
            let held = (examples.len() / 10).max(1);
            let split = examples.len() - held;
            (&examples[..split], &examples[split..])
        } else {
            (examples, &examples[..0])
        };
    crate::finetune::train(
        talker,
        crate::finetune::Examples {
            train: train_slice,
            replay: &[],
            held_out: held_out_slice,
        },
        options,
        callbacks,
        // The talker's decoder and the code predictor's.
        |name| {
            name.starts_with("model.layers.") || name.starts_with("code_predictor.model.layers.")
        },
        |batch| {
            // Each mean's count, known before the batch runs.
            let frames: usize = batch.iter().map(|e| e.codes.len()).sum();
            let first = (frames + batch.len()) as f32;
            let others = (frames * (groups - 1)).max(1) as f32;
            (1.0 / first, PREDICTOR_WEIGHT / others)
        },
        |talker, example, &(talker_scale, predictor_scale)| {
            let sums = example_loss(talker, config, example, speaker)?;
            Ok(sums
                .talker
                .multiply(&Array::from_f32(talker_scale))
                .add(&sums.predictor.multiply(&Array::from_f32(predictor_scale))))
        },
        |example| example.codes.len(),
    )
}

/// One recording's summed cross-entropies: the talker's over its frames'
/// first codes and the end of speech, the code predictor's over the frames'
/// other codes.
pub(crate) struct LossSums {
    pub(crate) talker: Array,
    pub(crate) predictor: Array,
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
    })
}
