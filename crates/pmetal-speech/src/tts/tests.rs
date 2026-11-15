//! The talker and code predictor against the reference implementation.
//!
//! `tests/fixtures/qwen3_tts_talker.safetensors` holds a tiny seeded
//! Qwen3-TTS model dumped from the reference `qwen_tts` package (the real
//! layout: codebook entries then 1024 control tokens, a text width and a code
//! predictor narrower than the talker's, grouped-query attention, speakers
//! and a dialect speaker), and for three prompts (a language tag with an
//! instruction, a dialect speaker under `auto`, plain `auto`) the reference's
//! prompt embeddings, prompt logits and greedily generated codes.

use super::prompt::{PromptParts, SpeakerSlot, TextInput};
use super::{Qwen3TtsConfig, SpeechSampling, TtsModel};
use pmetal_runtime::compat::{Array, Dtype};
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
