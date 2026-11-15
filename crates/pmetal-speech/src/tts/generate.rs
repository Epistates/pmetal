//! Generating a clip's codes, frame by frame.
//!
//! Each step of the talker draws the next frame's first codebook; the code
//! predictor then draws the frame's other codebooks one after the other, from
//! the talker's state and the codes before them. The frame's embedding (the
//! sum of its codebooks' embeddings, plus the text track's padding) is the
//! talker's next input. A frame's draws stay on the GPU as one lazy chain;
//! the host reads one token a frame, to see whether speech has ended.

use super::config::Qwen3TtsConfig;
use super::model::Talker;
use super::prompt::Prompt;
use crate::error::Result;
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::decode::{DecodeSampler, SamplingParams};
use pmetal_runtime::logits_processor::LogitsProcessor;
use std::ops::ControlFlow;

/// How the codes are drawn. The defaults are the release's
/// `generation_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechSampling {
    /// Sample (`true`) or take the most likely code (`false`).
    pub do_sample: bool,
    /// The talker's temperature.
    pub temperature: f32,
    /// The talker's top-k (`0` disables).
    pub top_k: usize,
    /// The talker's top-p (`1.0` disables).
    pub top_p: f32,
    /// Repetition penalty on the talker's codes (`1.0` disables).
    pub repetition_penalty: f32,
    /// The code predictor's temperature.
    pub predictor_temperature: f32,
    /// The code predictor's top-k.
    pub predictor_top_k: usize,
    /// The code predictor's top-p.
    pub predictor_top_p: f32,
    /// Frames at most (80 ms each).
    pub max_frames: usize,
}

impl Default for SpeechSampling {
    fn default() -> Self {
        Self {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            predictor_temperature: 0.9,
            predictor_top_k: 50,
            predictor_top_p: 1.0,
            max_frames: 8192,
        }
    }
}

impl SpeechSampling {
    /// The most likely codes at every step (with the repetition penalty), as
    /// the parity checks run.
    pub fn greedy() -> Self {
        Self {
            do_sample: false,
            ..Self::default()
        }
    }
}

/// The talker draws from the codebook and the end-of-speech token only, and
/// not the end in its first `MIN_TOKENS` draws (the reference's
/// `suppress_tokens` and `min_new_tokens`).
const MIN_TOKENS: usize = 2;

/// Rules out the talker's control tokens other than the end of speech, and
/// the end of speech for the first [`MIN_TOKENS`] draws.
#[derive(Clone)]
struct TalkerTokens {
    codebook: i32,
    end: u32,
    draws: usize,
    rows: Option<(i32, Array, Array)>,
}

impl TalkerTokens {
    fn rows(&mut self, vocab: i32) -> &(i32, Array, Array) {
        if self.rows.as_ref().is_none_or(|(v, _, _)| *v != vocab) {
            let mut without_end = vec![f32::NEG_INFINITY; vocab.max(0) as usize];
            without_end[..self.codebook.clamp(0, vocab) as usize].fill(0.0);
            let mut with_end = without_end.clone();
            if let Some(slot) = with_end.get_mut(self.end as usize) {
                *slot = 0.0;
            }
            self.rows = Some((
                vocab,
                Array::from_f32_slice(&without_end, &[1, vocab]),
                Array::from_f32_slice(&with_end, &[1, vocab]),
            ));
        }
        self.rows.as_ref().expect("just built")
    }
}

impl LogitsProcessor for TalkerTokens {
    fn process(&mut self, logits_2d: &Array) -> Array {
        let logits = logits_2d.as_dtype(Dtype::Float32);
        let early = self.draws < MIN_TOKENS;
        self.draws += 1;
        let (_, without_end, with_end) = self.rows(logits.dim(-1));
        logits.add(if early { without_end } else { with_end })
    }

    fn fork(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }
}

fn sampler(
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
) -> SamplingParams {
    let mut params = SamplingParams::new(if do_sample { temperature } else { 0.0 });
    params.top_k = top_k;
    params.top_p = top_p;
    params.seed = Some(seed);
    params
}

/// Separates the code predictor's draws from the talker's under one seed.
const PREDICTOR_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Generate a clip's codes after `prompt`, calling `on_frame` with each
/// frame's codes (`num_code_groups` of them) as soon as it is complete; it
/// stops the clip early by returning [`ControlFlow::Break`]. Returns every
/// frame. The same `seed`, prompt and model give the same codes.
pub(crate) fn generate(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    prompt: &Prompt,
    sampling: &SpeechSampling,
    seed: u64,
    dtype: Dtype,
    mut on_frame: impl FnMut(&[u32]) -> ControlFlow<()>,
) -> Result<Vec<Vec<u32>>> {
    let t = &config.talker_config;
    let groups = t.num_code_groups as usize;
    let capacity = prompt.embeds.dim(1) as usize + sampling.max_frames + 1;

    let mut talker_sampler = DecodeSampler::new(
        {
            let mut p = sampler(
                sampling.do_sample,
                sampling.temperature,
                sampling.top_k,
                sampling.top_p,
                seed,
            );
            p.repetition_penalty = sampling.repetition_penalty;
            p
        },
        &[],
    )
    .with_processor(Box::new(TalkerTokens {
        codebook: t.code_predictor_config.vocab_size,
        end: t.codec_eos_token_id,
        draws: 0,
        rows: None,
    }));
    let mut predictor_sampler = DecodeSampler::new(
        sampler(
            sampling.do_sample,
            sampling.predictor_temperature,
            sampling.predictor_top_k,
            sampling.predictor_top_p,
            seed ^ PREDICTOR_SEED_SALT,
        ),
        &[],
    );

    let mut talker_cache = talker.new_cache(config, capacity, dtype);
    let mut predictor_cache = talker.code_predictor.new_cache(config, dtype);
    let (mut hidden, logits) = talker.step(&prompt.embeds.as_dtype(dtype), &mut talker_cache)?;
    let mut first = talker_sampler.sample(&logits);
    let mut drawn = 1;
    let mut frames = Vec::new();
    loop {
        let code = first.item_u32();
        // `drawn` counts this frame's first code, so at the limit it is one past.
        if code == t.codec_eos_token_id || drawn > sampling.max_frames {
            break;
        }
        predictor_cache.reset();
        let first_embed = talker.embed_codec_token(&first);
        let mut input = ops::concatenate_axis(&[&hidden, &first_embed], 1);
        let mut frame_embed = first_embed;
        let mut tokens = Vec::with_capacity(groups);
        tokens.push(first.reshape(&[1]));
        for group in 1..groups {
            let logits = talker
                .code_predictor
                .step(&input, group, &mut predictor_cache)?;
            let token = predictor_sampler.sample(&logits).reshape(&[1]);
            let embed = talker.code_predictor.embed(group, &token)?;
            frame_embed = frame_embed.add(&embed);
            tokens.push(token);
            input = embed;
        }
        let codes = ops::concatenate_owned_axis(&tokens, 0);
        // The next talker step, queued before the frame is read back.
        let next = frame_embed.add(&prompt.text_track(drawn - 1).as_dtype(dtype));
        let (next_hidden, logits) = talker.step(&next, &mut talker_cache)?;
        hidden = next_hidden;
        first = talker_sampler.sample(&logits);
        drawn += 1;
        first.async_eval_ref();
        let frame = codes.as_dtype(Dtype::Uint32).as_slice::<u32>().to_vec();
        let stop = on_frame(&frame).is_break();
        frames.push(frame);
        if stop {
            break;
        }
    }
    Ok(frames)
}
