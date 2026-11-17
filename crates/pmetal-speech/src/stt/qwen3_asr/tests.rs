//! Qwen3-ASR against the reference implementation.
//!
//! `tests/fixtures/qwen3_asr.safetensors` holds a tiny seeded Qwen3-ASR
//! thinker dumped from the reference `qwen_asr` package: the real chunking
//! (100 mel frames a chunk, 13 audio embeddings each, a tail chunk of 73
//! frames) with an attention window of two chunks, shorter than the clip;
//! grouped-query attention and a tied head. For a prompt without and with a
//! context and forced language: the encoder's output, the logits of every
//! position, and a greedy continuation. The reference encoder attends within
//! windows, as its vLLM backend does: the transformers encoder builds the
//! window mask but never applies it, which the dump corrects.
//!
//! `tests/fixtures/qwen3_forced_aligner.safetensors` holds a tiny forced
//! aligner (a head of 40 time classes, untied) on the same features, with a
//! transcript of five words: the logits of every position, the raw times of
//! its `<timestamp>` tokens and their repair.

use super::aligner::raw_times;
use super::finetune::{Example, example_loss, release_tensors, train};
use super::words::fix_timestamps;
use super::{AsrModel, Qwen3AsrConfig, audio_tokens};
use crate::finetune::FinetuneOptions;
use pmetal_runtime::compat::{Array, Dtype};
use serde::Deserialize;
use std::collections::HashMap;

struct Fixture {
    tensors: HashMap<String, (Vec<i32>, Vec<f32>)>,
    metadata: HashMap<String, String>,
}

impl Fixture {
    fn load() -> Self {
        Self::named("qwen3_asr")
    }

    fn named(name: &str) -> Self {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/{name}.safetensors"));
        let bytes = std::fs::read(&path).expect("fixture");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes).expect("metadata");
        let tensors = st
            .tensors()
            .into_iter()
            .map(|(key, view)| {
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
        let (shape, data) = &self.tensors[key];
        Array::from_f32_slice(data, shape)
    }

    fn values(&self, key: &str) -> &[f32] {
        &self.tensors[key].1
    }
}

#[derive(Deserialize)]
struct Case {
    input_ids: Vec<u32>,
}

fn model(fx: &Fixture) -> AsrModel {
    let config = Qwen3AsrConfig::from_json(&fx.metadata["config"]).expect("config");
    let tensors = fx
        .tensors
        .keys()
        .filter(|k| k.starts_with("thinker."))
        .map(|k| (k.clone(), fx.array(k)))
        .collect();
    AsrModel::from_tensors(config, tensors).expect("load every tensor")
}

fn load() -> (AsrModel, Fixture, Vec<Case>) {
    let fx = Fixture::load();
    let model = model(&fx);
    let cases = serde_json::from_str(&fx.metadata["cases"]).expect("cases");
    (model, fx, cases)
}

fn host(a: &Array) -> Vec<f32> {
    a.as_dtype(Dtype::Float32).as_slice::<f32>().to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn audio_tokens_count_as_the_reference_does() {
    // 13 per full chunk of 100 frames, then the tail's.
    assert_eq!(audio_tokens(100), 13);
    assert_eq!(audio_tokens(373), 49);
    assert_eq!(audio_tokens(1000), 130);
    assert_eq!(audio_tokens(1), 1);
}

#[test]
fn encoder_matches_reference() {
    let (model, fx, _) = load();
    let encoded = model.encode(&fx.array("features")).expect("encode");
    let expected = fx.values("case0.encoded");
    assert_eq!(encoded.dim(0), 49);
    let diff = max_abs_diff(&host(&encoded), expected);
    assert!(
        diff < 2e-4,
        "encoder output differs from the reference by {diff}"
    );
}

#[test]
fn prompt_logits_match_reference() {
    let (mut model, fx, cases) = load();
    let encoded = model.encode(&fx.array("features")).expect("encode");
    for (i, case) in cases.iter().enumerate() {
        let logits = model
            .prompt_logits(&case.input_ids, &encoded)
            .expect("logits");
        let expected = fx.values(&format!("case{i}.logits"));
        let diff = max_abs_diff(&host(&logits), expected);
        assert!(
            diff < 5e-4,
            "case {i}: logits differ from the reference by {diff}"
        );
    }
}

#[test]
fn greedy_continuation_matches_reference() {
    let (mut model, fx, cases) = load();
    let encoded = model.encode(&fx.array("features")).expect("encode");
    for (i, case) in cases.iter().enumerate() {
        let expected: Vec<u32> = fx
            .values(&format!("case{i}.generated"))
            .iter()
            .map(|&t| t as u32)
            .collect();
        // The reference stops at <|im_end|> (241) or after 10 tokens.
        let got = model
            .generate(&case.input_ids, &encoded, 10, &[241])
            .expect("generate");
        assert_eq!(got, expected, "case {i}");
    }
}

/// Prompts of different lengths decode together as each decodes alone:
/// the reference's continuations, a shorter prompt padded on the left.
#[test]
fn a_batch_decodes_as_its_rows_do_alone() {
    let (mut model, fx, cases) = load();
    let encoded = model.encode(&fx.array("features")).expect("encode");
    assert!(
        cases
            .windows(2)
            .any(|w| w[0].input_ids.len() != w[1].input_ids.len()),
        "the cases' prompts differ in length, so a row is padded"
    );
    let expected: Vec<Vec<u32>> = (0..cases.len())
        .map(|i| {
            fx.values(&format!("case{i}.generated"))
                .iter()
                .map(|&t| t as u32)
                .collect()
        })
        .collect();
    // The rows in both orders, and one row cut short.
    let mut prompts: Vec<super::BatchPrompt> = cases
        .iter()
        .chain(cases.iter().rev())
        .map(|case| super::BatchPrompt {
            ids: case.input_ids.clone(),
            audio: encoded.clone(),
            max_new: 10,
        })
        .collect();
    prompts[0].max_new = 3;
    let got = model.generate_batch(&prompts, &[241]).expect("generate");
    let n = cases.len();
    for (row, tokens) in got.iter().enumerate() {
        let case = if row < n { row } else { 2 * n - 1 - row };
        let want = if row == 0 {
            &expected[case][..expected[case].len().min(3)]
        } else {
            &expected[case][..]
        };
        assert_eq!(tokens, want, "row {row} (case {case})");
    }
}

#[test]
fn an_mlx_conversion_loads_as_the_release_does() {
    // No `thinker.` prefix, and convolutions already `[out, kh, kw, in]`.
    let fx = Fixture::load();
    let config = Qwen3AsrConfig::from_json(&fx.metadata["config"]).expect("config");
    let tensors = fx
        .tensors
        .keys()
        .filter_map(|k| Some((k.strip_prefix("thinker.")?.to_owned(), fx.array(k))))
        .map(
            |(key, value)| match key.contains("conv2d") && key.ends_with(".weight") {
                true => (key, value.transpose_axes(&[0, 2, 3, 1])),
                false => (key, value),
            },
        )
        .collect();
    let model = AsrModel::from_tensors(config, tensors).expect("load every tensor");
    let encoded = model.encode(&fx.array("features")).expect("encode");
    let diff = max_abs_diff(&host(&encoded), fx.values("case0.encoded"));
    assert!(
        diff < 2e-4,
        "encoder output differs from the reference by {diff}"
    );
}

#[test]
fn aligner_times_words_as_the_reference_does() {
    let fx = Fixture::named("qwen3_forced_aligner");
    let mut model = model(&fx);
    let config = &model.config;
    let token = config.timestamp_token_id.expect("timestamp token");
    let segment_ms = config.timestamp_segment_time.expect("segment time");
    let ids: Vec<u32> = serde_json::from_str(&fx.metadata["input_ids"]).expect("ids");
    let encoded = model.encode(&fx.array("features")).expect("encode");

    let logits = model.prompt_logits(&ids, &encoded).expect("logits");
    assert_eq!(logits.dim(1), 40, "a head of time classes");
    let diff = max_abs_diff(&host(&logits), fx.values("logits"));
    assert!(diff < 5e-4, "logits differ from the reference by {diff}");

    let raw = raw_times(&mut model, &ids, &encoded, token, segment_ms).expect("times");
    let expected: Vec<f64> = fx.values("raw_ms").iter().map(|&t| f64::from(t)).collect();
    assert_eq!(raw, expected);
    let fixed: Vec<i64> = fx.values("fixed_ms").iter().map(|&t| t as i64).collect();
    assert_eq!(fix_timestamps(&raw), fixed);
}

/// `-log softmax(logits)[label]` of a one-row logits, on the host.
fn nll(logits: &Array, label: u32) -> f64 {
    let row: Vec<f64> = host(logits).into_iter().map(f64::from).collect();
    let max = row.iter().copied().fold(f64::MIN, f64::max);
    let lse = max + row.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
    lse - row[label as usize]
}

struct Quiet;
impl pmetal_core::TrainingCallback for Quiet {}

#[test]
fn training_scores_a_transcript_as_decoding_reads_it() {
    let (mut model, fx, cases) = load();
    let features = fx.array("features");
    let audio_token = model.config.thinker_config.audio_token_id;
    for (i, case) in cases.iter().enumerate() {
        let target: Vec<u32> = (0..6).map(|k| (17 + 31 * k + 7 * i as u32) % 200).collect();
        let example = Example {
            features: features.clone(),
            ids: case.input_ids.iter().chain(&target).copied().collect(),
            prompt_len: case.input_ids.len(),
        };

        // Decoding: the prompt filled, then each target token fed back.
        let encoded = model.encode(&features).expect("encode");
        let thinker = &mut model.weights.thinker;
        let embeds = thinker
            .prompt_embeds(&case.input_ids, audio_token, &encoded)
            .expect("prompt");
        let mut cache = thinker.new_cache(&model.config, example.ids.len(), Dtype::Float32);
        let hidden = thinker
            .hidden(&embeds, &mut cache, None, None)
            .expect("fill");
        let mut logits = thinker.last_logits(&hidden);
        let mut expected = 0.0;
        for (k, &token) in target.iter().enumerate() {
            expected += nll(&logits, token);
            if k + 1 < target.len() {
                let next = thinker.embed_token(&Array::from_i32_slice(&[token as i32]));
                logits = thinker.step(&next, &mut cache, None).expect("step");
            }
        }

        let got = f64::from(
            example_loss(thinker, audio_token, &example)
                .expect("loss")
                .item_f32(),
        );
        assert!(
            (got - expected).abs() < 1e-4 * expected,
            "case {i}: the training loss {got} is not decoding's {expected}"
        );
    }
}

#[test]
fn fine_tuning_memorizes_four_transcripts() {
    let (mut model, fx, cases) = load();
    let features = fx.array("features");
    let audio_token = model.config.thinker_config.audio_token_id;
    // Four recordings (the features, each shifted) with transcripts of their own.
    let examples: Vec<Example> = (0..4u32)
        .map(|n| Example {
            features: features.add(&Array::from_f32(0.25 * n as f32)),
            ids: cases[0]
                .input_ids
                .iter()
                .copied()
                .chain((0..5).map(|k| (n * 41 + k * 13 + 3) % 200))
                .collect(),
            prompt_len: cases[0].input_ids.len(),
        })
        .collect();
    let options = FinetuneOptions {
        epochs: 100,
        batch_size: 2,
        learning_rate: 3e-3,
        warmup_steps: 0,
        schedule: pmetal_core::LrSchedulerType::Constant,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        seed: 0,
        replay_share: 0.0,
        eval_every: 0,
        patience: 0,
        lora_rank: 0,
    };
    let report = train(
        &mut model.weights.thinker,
        audio_token,
        crate::finetune::Examples {
            train: &examples,
            replay: &[],
            held_out: &[],
        },
        &options,
        &mut Quiet,
    )
    .expect("train");
    assert_eq!(report.losses.len(), 200);
    let (first, last) = (report.losses[0], *report.losses.last().unwrap());
    assert!(first > 3.0, "random tokens start near ln 256: {first}");
    assert!(
        last < 0.05,
        "four transcripts are memorized: {first} -> {last}"
    );
}

#[test]
fn a_saved_model_loads_back_as_the_same_model() {
    let (mut model, fx, cases) = load();
    let features = fx.array("features");
    let tensors = release_tensors(&model.weights.thinker, Dtype::Float32);
    assert!(tensors.keys().all(|k| k.starts_with("thinker.")));
    assert_eq!(
        tensors["thinker.audio_tower.conv2d1.weight"].dim(1),
        1,
        "the first convolution is saved [out, in, kh, kw], as the release stores it"
    );
    let mut reloaded = AsrModel::from_tensors(model.config.clone(), tensors.into_iter().collect())
        .expect("the saved layout loads");
    let encoded = model.encode(&features).expect("encode");
    let again = reloaded.encode(&features).expect("encode");
    assert_eq!(host(&encoded), host(&again));
    let ids = &cases[0].input_ids;
    assert_eq!(
        host(&model.prompt_logits(ids, &encoded).expect("logits")),
        host(&reloaded.prompt_logits(ids, &again).expect("logits"))
    );
}

#[test]
fn low_rank_adapters_tune_the_language_model_and_leave_the_encoder() {
    use pmetal_runtime::compat::ModuleParametersExt;
    let (mut model, fx, cases) = load();
    let features = fx.array("features");
    let audio_token = model.config.thinker_config.audio_token_id;
    let examples: Vec<Example> = (0..4u32)
        .map(|n| Example {
            features: features.add(&Array::from_f32(0.25 * n as f32)),
            ids: cases[0]
                .input_ids
                .iter()
                .copied()
                .chain((0..5).map(|k| (n * 41 + k * 13 + 3) % 200))
                .collect(),
            prompt_len: cases[0].input_ids.len(),
        })
        .collect();
    let before = model.weights.thinker.flatten_params();
    let report = train(
        &mut model.weights.thinker,
        audio_token,
        crate::finetune::Examples {
            train: &examples,
            replay: &[],
            held_out: &[],
        },
        &FinetuneOptions {
            epochs: 30,
            batch_size: 2,
            learning_rate: 1e-2,
            warmup_steps: 0,
            schedule: pmetal_core::LrSchedulerType::Constant,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            seed: 0,
            replay_share: 0.0,
            eval_every: 0,
            patience: 0,
            lora_rank: 4,
        },
        &mut Quiet,
    )
    .expect("train");
    let (first, last) = (report.losses[0], *report.losses.last().unwrap());
    assert!(
        last < 0.5 * first,
        "the adapters learned nothing: {first} -> {last}"
    );
    let after = model.weights.thinker.flatten_params();
    assert_eq!(after.len(), before.len(), "an adapter was left attached");
    let changed = |key: &str| {
        after[key]
            .subtract(&before[key])
            .abs()
            .max(None)
            .as_dtype(Dtype::Float32)
            .item_f32()
    };
    for key in before.keys() {
        if key.starts_with("audio_tower.") || key.starts_with("model.embed_tokens") {
            assert_eq!(changed(key), 0.0, "{key} trained");
        }
    }
    assert!(changed("model.layers.0.self_attn.q_proj.weight") > 0.0);
    assert!(changed("model.layers.1.mlp.down_proj.weight") > 0.0);
}
