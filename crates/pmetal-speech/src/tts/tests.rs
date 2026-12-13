//! The talker and code predictor against the reference implementation.
//!
//! `tests/fixtures/qwen3_tts_talker.safetensors` holds a tiny seeded
//! Qwen3-TTS model dumped from the reference `qwen_tts` package (the real
//! layout: codebook entries then 1024 control tokens, a text width and a code
//! predictor narrower than the talker's, grouped-query attention, speakers
//! and a dialect speaker), and for three prompts (a language tag with an
//! instruction, a dialect speaker under `auto`, plain `auto`) the reference's
//! prompt embeddings, prompt logits and greedily generated codes.

use super::finetune::{Example, example_loss, train};
use super::model::Talker;
use super::prompt::{self, PromptParts, SpeakerSlot, TextInput};
use super::{Qwen3TtsConfig, SpeechSampling, TtsModel};
use crate::finetune::FinetuneOptions;
use pmetal_runtime::compat::{Array, Dtype, ops};
use serde::Deserialize;
use std::collections::HashMap;
use std::ops::ControlFlow;

struct Fixture {
    tensors: HashMap<String, (Vec<i32>, Vec<f32>)>,
    metadata: HashMap<String, String>,
}

impl Fixture {
    fn load(name: &str) -> Self {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(format!("{name}.safetensors"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes).expect("metadata");
        let tensors = st
            .tensors()
            .into_iter()
            .map(|(key, view)| {
                assert_eq!(view.dtype(), safetensors::Dtype::F32, "{key}");
                let shape = view.shape().iter().map(|&d| d as i32).collect();
                let data = view
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                (key, (shape, data))
            })
            .collect();
        Self {
            tensors,
            metadata: meta.metadata().clone().unwrap_or_default(),
        }
    }

    fn array(&self, key: &str) -> Array {
        let (shape, data) = self
            .tensors
            .get(key)
            .unwrap_or_else(|| panic!("fixture has no `{key}`"));
        Array::from_f32_slice(data, shape)
    }

    fn values(&self, key: &str) -> &[f32] {
        &self.tensors[key].1
    }

    fn shape(&self, key: &str) -> &[i32] {
        &self.tensors[key].0
    }

    fn weights(&self, prefix: &str) -> HashMap<String, Array> {
        self.tensors
            .keys()
            .filter(|k| k.starts_with(prefix))
            .map(|k| (k.clone(), self.array(k)))
            .collect()
    }
}

#[derive(Deserialize)]
struct Case {
    input_ids: Vec<u32>,
    instruct: Option<Vec<u32>>,
    speaker: String,
    language: String,
}

fn load() -> (TtsModel, Fixture, Vec<Case>) {
    let fx = Fixture::load("qwen3_tts_talker");
    let config = Qwen3TtsConfig::from_json(&fx.metadata["config"]).expect("config");
    let model = TtsModel::from_tensors(config, fx.weights("talker.")).expect("load every tensor");
    let cases = serde_json::from_str(&fx.metadata["cases"]).expect("cases");
    (model, fx, cases)
}

fn parts(case: &Case) -> PromptParts<'_> {
    PromptParts {
        turn_ids: &case.input_ids,
        instruct_ids: case.instruct.as_deref(),
        speaker: SpeakerSlot::Named(&case.speaker),
        language: &case.language,
        text_input: TextInput::Prompt,
        reference: None,
    }
}

fn host(array: &Array) -> Vec<f32> {
    array.as_dtype(Dtype::Float32).as_slice::<f32>().to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn prompt_embeddings_match_reference() {
    let (model, fx, cases) = load();
    for (i, case) in cases.iter().enumerate() {
        let key = format!("case{i}.prefill_embeds");
        let embeds = model.prompt_embeds(&parts(case)).expect("prompt");
        assert_eq!(
            &embeds.shape()[1..],
            fx.shape(&key),
            "case {i} prompt shape"
        );
        let diff = max_abs_diff(&host(&embeds), fx.values(&key));
        assert!(diff < 1e-5, "case {i}: prompt embeddings differ by {diff}");
    }
}

#[test]
fn prompt_logits_match_reference() {
    let (mut model, fx, cases) = load();
    for (i, case) in cases.iter().enumerate() {
        let key = format!("case{i}.prefill_logits");
        let logits = model.prompt_logits(&parts(case)).expect("logits");
        assert_eq!(logits.shape(), fx.shape(&key), "case {i} logits shape");
        let diff = max_abs_diff(&host(&logits), fx.values(&key));
        assert!(diff < 1e-4, "case {i}: prompt logits differ by {diff}");
    }
}

#[test]
fn greedy_codes_match_reference() {
    let (mut model, fx, cases) = load();
    for (i, case) in cases.iter().enumerate() {
        let key = format!("case{i}.codes");
        let expected: Vec<u32> = fx.values(&key).iter().map(|&c| c as u32).collect();
        let groups = fx.shape(&key)[1] as usize;
        let sampling = SpeechSampling {
            // The reference generated 12 talker tokens: 11 complete frames.
            max_frames: 11,
            ..SpeechSampling::greedy()
        };
        let mut streamed = 0;
        let frames = model
            .generate(&parts(case), &sampling, 0, |frame| {
                assert_eq!(frame.len(), groups);
                streamed += 1;
                ControlFlow::Continue(())
            })
            .expect("generate");
        assert_eq!(streamed, frames.len());
        let got: Vec<u32> = frames.concat();
        assert_eq!(got, expected, "case {i}: generated codes");
    }
}

#[test]
fn a_seed_gives_the_same_reading_and_another_seed_another() {
    let (mut model, _, cases) = load();
    let sampling = SpeechSampling {
        max_frames: 8,
        ..SpeechSampling::default()
    };
    let run = |model: &mut TtsModel, seed| {
        model
            .generate(&parts(&cases[0]), &sampling, seed, |_| {
                ControlFlow::Continue(())
            })
            .expect("generate")
    };
    let first = run(&mut model, 7);
    assert_eq!(
        run(&mut model, 7),
        first,
        "the same seed must give the same codes"
    );
    assert_ne!(
        run(&mut model, 8),
        first,
        "another seed should give another reading"
    );
}

/// The cases' prompts differ in length, so a batch pads them: greedily,
/// each clip's codes are the reference's, as alone; sampled, each clip draws
/// what it draws alone from its seed, and one clip stopping early leaves the
/// others be.
#[test]
fn a_batch_generates_each_clip_as_it_is_generated_alone() {
    let (mut model, fx, cases) = load();
    let lens: Vec<_> = cases
        .iter()
        .map(|c| model.prompt_embeds(&parts(c)).expect("prompt").dim(1))
        .collect();
    assert!(lens.windows(2).any(|w| w[0] != w[1]), "{lens:?}");

    let greedy = SpeechSampling {
        max_frames: 11,
        ..SpeechSampling::greedy()
    };
    let lines: Vec<_> = cases
        .iter()
        .rev()
        .map(|c| (parts(c), &greedy, 0u64))
        .collect();
    let mut streamed = vec![0; lines.len()];
    let frames = model
        .generate_batch(&lines, |line, _| {
            streamed[line] += 1;
            ControlFlow::Continue(())
        })
        .expect("generate");
    let n = cases.len();
    for (line, clip) in frames.iter().enumerate() {
        let case = n - 1 - line;
        let expected: Vec<u32> = fx
            .values(&format!("case{case}.codes"))
            .iter()
            .map(|&c| c as u32)
            .collect();
        assert_eq!(clip.concat(), expected, "line {line} (case {case})");
        assert_eq!(streamed[line], clip.len());
    }

    let sampled = SpeechSampling {
        max_frames: 8,
        ..SpeechSampling::default()
    };
    let lines: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(i, c)| (parts(c), &sampled, 7 + i as u64))
        .collect();
    let alone: Vec<_> = lines
        .iter()
        .map(|(p, s, seed)| {
            model
                .generate(p, s, *seed, |_| ControlFlow::Continue(()))
                .expect("generate")
        })
        .collect();
    let together = model
        .generate_batch(&lines, |_, _| ControlFlow::Continue(()))
        .expect("generate");
    assert_eq!(together, alone, "sampled clips, batched and alone");
    // The first line stops after three frames.
    let mut kept = 0;
    let stopped = model
        .generate_batch(&lines, |line, _| {
            if line == 0 {
                kept += 1;
                if kept == 3 {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        })
        .expect("generate");
    assert_eq!(stopped[0], alone[0][..3].to_vec());
    assert_eq!(stopped[1..], alone[1..]);
}

#[test]
fn unknown_speaker_and_language_are_refused_by_name() {
    let (mut model, _, cases) = load();
    let mut case = Case {
        input_ids: cases[0].input_ids.clone(),
        instruct: None,
        speaker: "nobody".into(),
        language: "english".into(),
    };
    let err = model
        .generate(&parts(&case), &SpeechSampling::greedy(), 0, |_| {
            ControlFlow::Continue(())
        })
        .expect_err("an unknown speaker is refused");
    assert!(err.to_string().contains("nobody"), "{err}");
    case.speaker = "ryan".into();
    case.language = "klingon".into();
    let err = model
        .generate(&parts(&case), &SpeechSampling::greedy(), 0, |_| {
            ControlFlow::Continue(())
        })
        .expect_err("an unknown language is refused");
    assert!(err.to_string().contains("klingon"), "{err}");
}

/// What generation's own steps make of `codes` after `parts`: the summed
/// negative log-likelihood of each frame's first code and of the end of
/// speech under the talker's logits, and of the frame's other codes under
/// the code predictor's, each step fed as generation feeds it.
fn generation_nll(
    talker: &mut Talker,
    config: &Qwen3TtsConfig,
    parts: &PromptParts<'_>,
    codes: &[Vec<u32>],
) -> (f64, f64) {
    let groups = config.talker_config.num_code_groups as usize;
    let prompt = prompt::build(talker, config, parts).expect("prompt");
    let capacity = prompt.embeds.dim(1) as usize + codes.len() + 1;
    let mut cache = talker.new_cache(config, capacity, Dtype::Float32);
    let mut predictor_cache = talker.code_predictor.new_cache(config, Dtype::Float32);
    let (mut hidden, mut logits) = talker.step(&prompt.embeds, &mut cache).expect("prompt");
    let (mut talker_nll, mut predictor_nll) = (0.0, 0.0);
    for (i, frame) in codes.iter().enumerate() {
        talker_nll += nll(&logits, frame[0]);
        predictor_cache.reset();
        let first = talker.embed_codec_token(&Array::from_i32_slice(&[frame[0] as i32]));
        let mut input = ops::concatenate_axis(&[&hidden, &first], 1);
        let mut frame_embed = first;
        for (g, &code) in frame.iter().enumerate().skip(1) {
            let logits = talker
                .code_predictor
                .step(&input, g, &mut predictor_cache)
                .expect("predictor step");
            predictor_nll += nll(&logits, code);
            let embed = talker
                .code_predictor
                .embed(g, &Array::from_i32_slice(&[code as i32]))
                .expect("embed");
            frame_embed = frame_embed.add(&embed);
            input = embed;
        }
        assert_eq!(frame.len(), groups);
        (hidden, logits) = talker
            .step(&frame_embed.add(&prompt.text_track(i)), &mut cache)
            .expect("talker step");
    }
    talker_nll += nll(&logits, config.talker_config.codec_eos_token_id);
    (talker_nll, predictor_nll)
}

/// `-log softmax(logits)[label]` of a one-row `[1, vocab]` logits, on the host.
fn nll(logits: &Array, label: u32) -> f64 {
    let row: Vec<f64> = host(logits).into_iter().map(f64::from).collect();
    let max = row.iter().copied().fold(f64::MIN, f64::max);
    let lse = max + row.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
    lse - row[label as usize]
}

/// Codes `[frames][groups]` from a fixed linear congruential sequence.
fn codes(frames: usize, groups: usize, codebook: u32, seed: u64) -> Vec<Vec<u32>> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..frames)
        .map(|_| {
            (0..groups)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) % u64::from(codebook)) as u32
                })
                .collect()
        })
        .collect()
}

struct Quiet;
impl pmetal_core::TrainingCallback for Quiet {}

#[test]
fn training_scores_a_recording_as_generation_draws_it() {
    let (mut model, _, cases) = load();
    let config = model.config.clone();
    let groups = config.talker_config.num_code_groups as usize;
    let codebook = config.talker_config.code_predictor_config.vocab_size as u32;
    for (i, case) in cases.iter().enumerate() {
        let example = Example {
            turn_ids: case.input_ids.clone(),
            language: case.language.clone(),
            codes: codes(7, groups, codebook, i as u64),
        };
        let parts = PromptParts {
            instruct_ids: None,
            ..parts(case)
        };
        let talker = &mut model.weights.talker;
        let (talker_nll, predictor_nll) = generation_nll(talker, &config, &parts, &example.codes);
        let sums = example_loss(talker, &config, &example, SpeakerSlot::Named(&case.speaker))
            .expect("loss");
        let (t, p) = (
            f64::from(sums.talker.item_f32()),
            f64::from(sums.predictor.item_f32()),
        );
        assert!(
            (t - talker_nll).abs() < 1e-4 * talker_nll,
            "case {i}: the talker's loss {t} is not generation's {talker_nll}"
        );
        assert!(
            (p - predictor_nll).abs() < 1e-4 * predictor_nll,
            "case {i}: the code predictor's loss {p} is not generation's {predictor_nll}"
        );
    }
}

#[test]
fn fine_tuning_memorizes_ten_recordings() {
    let (mut model, _, cases) = load();
    let config = model.config.clone();
    let groups = config.talker_config.num_code_groups as usize;
    let codebook = config.talker_config.code_predictor_config.vocab_size as u32;
    // Ten recordings of one speaker, each its own text (tokens below the
    // specials) and its own random codes.
    let ids = &cases[2].input_ids;
    let (role, tail) = (&ids[..3], &ids[ids.len() - 5..]);
    let examples: Vec<Example> = (0..10u32)
        .map(|n| {
            let text = (0..4).map(|k| (n * 17 + k * 29) % 190);
            Example {
                turn_ids: role
                    .iter()
                    .copied()
                    .chain(text)
                    .chain(tail.iter().copied())
                    .collect(),
                language: "auto".into(),
                codes: codes(6, groups, codebook, 100 + u64::from(n)),
            }
        })
        .collect();
    let options = FinetuneOptions {
        epochs: 150,
        batch_size: 5,
        learning_rate: 3e-3,
        weight_decay: 0.0,
        ..FinetuneOptions::speaker()
    };
    let report = train(
        &mut model.weights.talker,
        &config,
        &examples,
        SpeakerSlot::Named("ryan"),
        &options,
        &mut Quiet,
    )
    .expect("train");
    assert_eq!(report.losses.len(), 300);
    assert!(!report.stopped);
    let (first, last) = (report.losses[0], *report.losses.last().unwrap());
    assert!(first > 3.0, "random codes start near ln 48: {first}");
    assert!(
        last < 0.05,
        "ten recordings are memorized: {first} -> {last}"
    );
}

#[test]
fn a_callback_stops_a_fine_tune_after_its_step() {
    struct StopAt(usize, usize);
    impl pmetal_core::TrainingCallback for StopAt {
        fn on_step_end(&mut self, step: usize, _loss: f64) {
            self.1 = step;
        }
        fn should_stop(&self) -> bool {
            self.1 >= self.0
        }
    }
    let (mut model, _, cases) = load();
    let config = model.config.clone();
    let groups = config.talker_config.num_code_groups as usize;
    let example = Example {
        turn_ids: cases[2].input_ids.clone(),
        language: "auto".into(),
        codes: codes(3, groups, 48, 7),
    };
    let mut stop = StopAt(3, 0);
    let report = train(
        &mut model.weights.talker,
        &config,
        &[example],
        SpeakerSlot::Named("ryan"),
        &FinetuneOptions {
            epochs: 10,
            batch_size: 1,
            ..FinetuneOptions::speaker()
        },
        &mut stop,
    )
    .expect("train");
    assert_eq!(report.losses.len(), 3);
    assert!(report.stopped);
}

#[test]
fn interleaved_and_speaker_slot_variants_build_expected_prompts() {
    let (model, _, cases) = load();
    let case = &cases[0];
    let hidden = model.config.talker_config.hidden_size as usize;

    // Empty speaker slot (VoiceDesign style).
    let mut empty_parts = parts(case);
    empty_parts.speaker = SpeakerSlot::Empty;
    let empty_prompt =
        prompt::build(&model.weights.talker, &model.config, &empty_parts).expect("empty");
    assert!(empty_prompt.trailing.is_none());

    // Cloned vector speaker slot.
    let speaker_vec = Array::from_f32_slice(&vec![0.1f32; hidden], &[hidden as i32]);
    let mut vec_parts = parts(case);
    vec_parts.speaker = SpeakerSlot::Vector(&speaker_vec);
    let vec_prompt =
        prompt::build(&model.weights.talker, &model.config, &vec_parts).expect("vector");
    assert_eq!(vec_prompt.embeds.dim(2) as usize, hidden);

    // TextInput::Interleaved without reference moves remaining text tokens to trailing.
    let mut interleaved = parts(case);
    interleaved.text_input = TextInput::Interleaved;
    let prompt_mode =
        prompt::build(&model.weights.talker, &model.config, &parts(case)).expect("prompt mode");
    let inter_prompt =
        prompt::build(&model.weights.talker, &model.config, &interleaved).expect("interleaved");
    let trailing = inter_prompt
        .trailing
        .as_ref()
        .expect("interleaved leaves trailing text track");
    assert!(inter_prompt.embeds.dim(1) < prompt_mode.embeds.dim(1));
    assert!(trailing.dim(1) >= 1);

    // TextInput::Interleaved with a longer reference pads the shorter text track to codec length.
    let groups = model.config.talker_config.num_code_groups as usize;
    let ref_codes = vec![vec![1u32; groups]; 12];
    let mut inter_ref = interleaved;
    inter_ref.reference = Some(super::prompt::Reference {
        text_ids: &[1, 2],
        codes: &ref_codes,
    });
    let padded_ref = prompt::build(&model.weights.talker, &model.config, &inter_ref)
        .expect("interleaved with reference");
    assert!(padded_ref.trailing.is_none());
}
