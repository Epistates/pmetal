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

    /// These settings with a caller's choices, as a request names them: a
    /// `temperature` (0 draws greedily), `top_k` and `top_p` for both the
    /// talker and the code predictor, and the talker's `repetition_penalty`.
    /// The values are taken as given; a surface checks their ranges.
    #[must_use]
    pub fn with(
        mut self,
        temperature: Option<f32>,
        top_k: Option<usize>,
        top_p: Option<f32>,
        repetition_penalty: Option<f32>,
    ) -> Self {
        match temperature {
            Some(0.0) => self.do_sample = false,
            Some(t) => {
                self.temperature = t;
                self.predictor_temperature = t;
            }
            None => {}
        }
        if let Some(k) = top_k {
            self.top_k = k;
            self.predictor_top_k = k;
        }
        if let Some(p) = top_p {
            self.top_p = p;
            self.predictor_top_p = p;
        }
        if let Some(penalty) = repetition_penalty {
            self.repetition_penalty = penalty;
        }
        self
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

/// The talker's and the code predictor's samplers for a clip drawn under
/// `sampling` from `seed`.
fn samplers(
    config: &Qwen3TtsConfig,
    sampling: &SpeechSampling,
    seed: u64,
) -> (DecodeSampler, DecodeSampler) {
    let t = &config.talker_config;
    let talker = DecodeSampler::new(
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
    let predictor = DecodeSampler::new(
        sampler(
            sampling.do_sample,
            sampling.predictor_temperature,
            sampling.predictor_top_k,
            sampling.predictor_top_p,
            seed ^ PREDICTOR_SEED_SALT,
        ),
        &[],
    );
    (talker, predictor)
}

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

    let (mut talker_sampler, mut predictor_sampler) = samplers(config, sampling, seed);

    let mut talker_cache = talker.new_cache(config, capacity, dtype);
    let mut predictor_cache = talker.code_predictor.new_cache(config, dtype);
    let (mut hidden, logits) = talker.step(&prompt.embeds.as_dtype(dtype), &mut talker_cache)?;
    let mut first = talker_sampler.sample(&logits);
    let mut drawn = 1;
    let mut frames = Vec::new();
    loop {
        let code = first.item_u32();
        pmetal_runtime::check_unobserved_error()
            .map_err(pmetal_runtime::compat::Exception::from)?;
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
        pmetal_runtime::check_unobserved_error()
            .map_err(pmetal_runtime::compat::Exception::from)?;
        let stop = on_frame(&frame).is_break();
        frames.push(frame);
        if stop {
            break;
        }
    }
    Ok(frames)
}

/// One clip of [`generate_batch`]: its prompt, how its codes are drawn, and
/// its seed.
pub(crate) struct BatchClip<'a> {
    pub(crate) prompt: &'a Prompt,
    pub(crate) sampling: &'a SpeechSampling,
    pub(crate) seed: u64,
}

/// Generate several clips' codes at once, each as [`generate`] generates it
/// alone: each prompt is filled on its own, its RoPE positions shifted to
/// end where the longest prompt does (RoPE is relative, so the shift
/// changes nothing), and its keys and values padded on the left into one
/// cache; then the talker and the code predictor run every clip together,
/// each clip's padding masked, each clip drawing from its own samplers.
/// `on_frame(clip, codes)` gets each frame as soon as it is complete; a clip
/// stops at its end of speech, its frame limit, or a [`ControlFlow::Break`]
/// from `on_frame`, while the others go on. Returns every clip's frames.
pub(crate) fn generate_batch(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    clips: &[BatchClip<'_>],
    dtype: Dtype,
    mut on_frame: impl FnMut(usize, &[u32]) -> ControlFlow<()>,
) -> Result<Vec<Vec<Vec<u32>>>> {
    let t = &config.talker_config;
    let groups = t.num_code_groups as usize;
    let rows = clips.len();
    let len = clips
        .iter()
        .map(|c| c.prompt.embeds.dim(1) as usize)
        .max()
        .unwrap_or(0);
    let max_frames = clips
        .iter()
        .map(|c| c.sampling.max_frames)
        .max()
        .unwrap_or(0);
    if rows == 0 {
        return Ok(Vec::new());
    }
    let layers = config.talker_decoder().num_hidden_layers as usize;
    let mut samplers: Vec<_> = clips
        .iter()
        .map(|c| samplers(config, c.sampling, c.seed))
        .collect();

    // Each prompt alone, shifted to end at `len`.
    let mut keys: Vec<Vec<Array>> = (0..layers).map(|_| Vec::with_capacity(rows)).collect();
    let mut values: Vec<Vec<Array>> = (0..layers).map(|_| Vec::with_capacity(rows)).collect();
    let mut hidden_rows = Vec::with_capacity(rows);
    let mut first_rows = Vec::with_capacity(rows);
    for (clip, (talker_sampler, _)) in clips.iter().zip(&mut samplers) {
        let n = clip.prompt.embeds.dim(1) as usize;
        let pad = (len - n) as i32;
        // A prompt as long as the longest runs at its own positions, as alone.
        let positions = (pad > 0).then(|| ops::arange_from(pad, len as i32));
        let mut cache = talker.new_cache(config, n, dtype);
        let (hidden, logits) = talker.step_with(
            &clip.prompt.embeds.as_dtype(dtype),
            &mut cache,
            positions.as_ref(),
            None,
        )?;
        hidden_rows.push(hidden);
        first_rows.push(talker_sampler.sample(&logits).reshape(&[1]));
        for layer in 0..layers {
            let (k, v) = cache.get(layer).ok_or_else(|| {
                crate::error::SpeechError::Request(format!(
                    "talker layer {layer} kept nothing of the prompt"
                ))
            })?;
            let padded = |x: &Array| {
                let zeros = ops::zeros(&[1, x.dim(1), pad, x.dim(3)], x.dtype());
                ops::concatenate_axis(&[&zeros, x], 2)
            };
            keys[layer].push(padded(&k));
            values[layer].push(padded(&v));
        }
    }
    let capacity = len + max_frames + 1;
    let mut talker_cache = talker.new_cache(config, capacity, dtype);
    for layer in 0..layers {
        let k: Vec<&Array> = keys[layer].iter().collect();
        let v: Vec<&Array> = values[layer].iter().collect();
        talker_cache.update_and_fetch(
            layer,
            &ops::concatenate_axis(&k, 0),
            &ops::concatenate_axis(&v, 0),
        )?;
    }
    drop((keys, values));

    // Each clip's padding, masked for every step: `[rows, 1, 1, capacity]`;
    // none when no clip is padded.
    let padded = clips.iter().any(|c| c.prompt.embeds.dim(1) as usize != len);
    let mask = padded.then(|| {
        let mut mask = vec![0f32; rows * capacity];
        for (row, clip) in clips.iter().enumerate() {
            let pad = len - clip.prompt.embeds.dim(1) as usize;
            mask[row * capacity..row * capacity + pad].fill(f32::MIN);
        }
        Array::from_f32_slice(&mask, &[rows as i32, 1, 1, capacity as i32]).as_dtype(dtype)
    });

    let mut hidden = ops::concatenate_owned_axis(&hidden_rows, 0);
    let mut first = ops::concatenate_owned_axis(&first_rows, 0);
    let mut predictor_cache = talker.code_predictor.new_cache(config, dtype);
    let mut frames = vec![Vec::new(); rows];
    let mut done = vec![false; rows];
    let mut drawn = 1;
    loop {
        let firsts = first.as_dtype(Dtype::Uint32).as_slice::<u32>().to_vec();
        pmetal_runtime::check_unobserved_error()
            .map_err(pmetal_runtime::compat::Exception::from)?;
        for (row, &code) in firsts.iter().enumerate() {
            // `drawn` counts this frame's first code, so at the limit it is one past.
            if code == t.codec_eos_token_id || drawn > clips[row].sampling.max_frames {
                done[row] = true;
            }
        }
        if done.iter().all(|&d| d) {
            break;
        }
        predictor_cache.reset();
        let first_embed = talker.embed_codec_token(&first);
        let mut input = ops::concatenate_axis(&[&hidden, &first_embed], 1);
        let mut frame_embed = first_embed;
        let mut tokens = Vec::with_capacity(groups);
        tokens.push(first.reshape(&[rows as i32, 1]));
        for group in 1..groups {
            let logits = talker
                .code_predictor
                .step(&input, group, &mut predictor_cache)?;
            let vocab = logits.dim(1);
            let drawn_rows: Vec<Array> = samplers
                .iter_mut()
                .enumerate()
                .map(|(row, (_, predictor))| {
                    let r = row as i32;
                    predictor
                        .sample(&logits.slice(&[r, 0], &[r + 1, vocab]))
                        .reshape(&[1])
                })
                .collect();
            let token = ops::concatenate_owned_axis(&drawn_rows, 0);
            let embed = talker.code_predictor.embed(group, &token)?;
            frame_embed = frame_embed.add(&embed);
            tokens.push(token.reshape(&[rows as i32, 1]));
            input = embed;
        }
        let codes = ops::concatenate_owned_axis(&tokens, 1);
        // The next talker step, queued before the frame is read back.
        let tracks: Vec<Array> = clips
            .iter()
            .map(|c| c.prompt.text_track(drawn - 1).as_dtype(dtype))
            .collect();
        let next = frame_embed.add(&ops::concatenate_owned_axis(&tracks, 0));
        let width = (len + drawn) as i32;
        let step_mask = mask
            .as_ref()
            .map(|m| m.slice(&[0, 0, 0, 0], &[rows as i32, 1, 1, width]));
        let (next_hidden, logits) =
            talker.step_with(&next, &mut talker_cache, None, step_mask.as_ref())?;
        hidden = next_hidden;
        let vocab = logits.dim(1);
        let next_rows: Vec<Array> = samplers
            .iter_mut()
            .enumerate()
            .map(|(row, (talker_sampler, _))| {
                let r = row as i32;
                talker_sampler
                    .sample(&logits.slice(&[r, 0], &[r + 1, vocab]))
                    .reshape(&[1])
            })
            .collect();
        first = ops::concatenate_owned_axis(&next_rows, 0);
        drawn += 1;
        first.async_eval_ref();
        let codes = codes.as_dtype(Dtype::Uint32);
        let codes = codes.as_slice::<u32>();
        pmetal_runtime::check_unobserved_error()
            .map_err(pmetal_runtime::compat::Exception::from)?;
        for row in 0..rows {
            if done[row] {
                continue;
            }
            let frame = codes[row * groups..(row + 1) * groups].to_vec();
            if on_frame(row, &frame).is_break() {
                done[row] = true;
            }
            frames[row].push(frame);
        }
    }
    Ok(frames)
}
