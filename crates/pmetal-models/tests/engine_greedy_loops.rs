//! Each architecture's own engine against the shared model, each through its
//! own greedy loop, on the parity fixtures' checkpoints and prompts: the
//! engine `pmetal infer` runs by default (`pmetal_runtime::*_native`: the
//! prefill, the priming of the first decode step, then `generate`) and the
//! shared model (`DynamicModel` through `generate_cached_async_streaming`),
//! 16 tokens each.
//!
//! The parity tests hold every engine to `transformers` one step at a time,
//! on the reference's tokens. This holds what feeds each engine its own
//! tokens instead: the cache's advance, the priming and the sampler. The two
//! engines must choose the same tokens until two candidates are within bf16
//! rounding of each other, the rule `engine_ab_real_weights` applies to real
//! checkpoints.

use crate::common;

use std::path::Path;

use common::gemma4::{moe_synthetic_config_json, synthetic_config_json};
use common::{fixture_path, load_shard, ref_tensor};
use pmetal_cache::test_utils::to_f32_vec_eval;
use pmetal_models::dispatcher::DynamicModel;
use pmetal_models::generation::{GenerationConfig, generate_cached_async_streaming};
use pmetal_runtime::decode::{SamplingParams, prompt_tokens_to_input};
use serial_test::serial;

/// Tokens each engine generates.
const TOKENS: usize = 16;

/// The engine `pmetal infer` picks for an architecture by default.
#[derive(Clone, Copy, Debug)]
enum NativeEngine {
    Qwen3,
    Gemma4,
    Llama4,
    DeepSeek,
    GptOss,
}

/// A parity fixture as a checkpoint directory, with its reference prompt.
struct Checkpoint {
    dir: tempfile::TempDir,
    prompt: Vec<u32>,
}

impl Checkpoint {
    fn new(config_json: &str, weights: &str, reference: &str) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), config_json).expect("write config");
        std::fs::copy(fixture_path(weights), dir.path().join("model.safetensors"))
            .expect("copy weights");
        let prompt = to_f32_vec_eval(ref_tensor(
            &load_shard(&fixture_path(reference)),
            "input_ids",
        ))
        .into_iter()
        .map(|id| id as u32)
        .collect();
        Self { dir, prompt }
    }

    /// The `<name>_config.json`, `<name>_weights.safetensors` and
    /// `<name>_reference.safetensors` fixtures.
    fn named(name: &str) -> Self {
        let config = std::fs::read_to_string(fixture_path(&format!("{name}_config.json")))
            .expect("read config");
        Self::new(
            &config,
            &format!("{name}_weights.safetensors"),
            &format!("{name}_reference.safetensors"),
        )
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }
}

/// The first token from the prefill, then `generate`'s loop for the rest,
/// greedily, as `pmetal infer` runs the architecture's own engine.
fn native_greedy(engine: NativeEngine, dir: &Path, prompt: &[u32]) -> Vec<u32> {
    let greedy = || SamplingParams::new(0.0);
    let (first, rest) = match engine {
        NativeEngine::Qwen3 => {
            use pmetal_native_models::qwen3_native as e;
            let config = e::load_config(dir).expect("config");
            let weights = e::load_model(dir, &config).expect("weights");
            let mut cache = e::NativeCache::new_empty(&weights);
            let (first, sampler) = e::prefill_first_token(&weights, &mut cache, prompt, greedy());
            let (rest, _) = e::generate(&weights, &mut cache, first, TOKENS - 1, sampler, |_| true);
            (first, rest)
        }
        NativeEngine::Gemma4 => {
            use pmetal_native_models::gemma4_native as e;
            let config = e::load_config(dir).expect("config");
            let weights = e::load_model(dir, &config).expect("weights");
            let mut cache = e::build_cache(&weights, &config);
            let (first, sampler) = e::prefill_first_token(&weights, &mut cache, prompt, greedy());
            let (rest, _) = e::generate(
                &weights,
                &config,
                &mut cache,
                first,
                TOKENS - 1,
                sampler,
                &mut |_| true,
            );
            (first, rest)
        }
        NativeEngine::Llama4 => {
            use pmetal_native_models::llama4_native as e;
            let config = e::load_config(dir).expect("config");
            let weights = e::load_model(dir, &config).expect("weights");
            let mut cache = e::NativeCache::new_empty(&weights);
            let (first, sampler) = e::prefill_first_token(&weights, &mut cache, prompt, greedy());
            let (rest, _) = e::generate(&weights, &mut cache, first, TOKENS - 1, sampler, |_| true);
            (first, rest)
        }
        NativeEngine::DeepSeek => {
            use pmetal_native_models::deepseek_native as e;
            let config = e::load_config(dir).expect("config");
            let weights = e::load_model(dir, &config).expect("weights");
            let mut cache = e::NativeCache::new_empty(&weights);
            let (first, sampler) = e::prefill_first_token(&weights, &mut cache, prompt, greedy());
            let (rest, _) = e::generate(&weights, &mut cache, first, TOKENS - 1, sampler, |_| true);
            (first, rest)
        }
        NativeEngine::GptOss => {
            use pmetal_native_models::gpt_oss_native as e;
            let config = e::load_config(dir).expect("config");
            let weights = e::load_model(dir, &config).expect("weights");
            let mut cache = e::NativeCache::new_empty(&weights);
            let (first, sampler) = e::prefill_first_token(&weights, &mut cache, prompt, greedy());
            let (rest, _) = e::generate(&weights, &mut cache, first, TOKENS - 1, sampler, |_| true);
            (first, rest)
        }
    };
    pmetal_runtime::check_unobserved_error().expect("no native op failed");
    std::iter::once(first).chain(rest).collect()
}

/// A greedy decode on the shared model, as `pmetal infer` runs it.
fn shared_greedy(model: &mut DynamicModel, prompt: &[u32]) -> Vec<u32> {
    let mut cache = model.create_cache(prompt.len() + TOKENS + 64);
    let mut mamba = model.create_mamba_cache();
    let out = generate_cached_async_streaming(
        |input, cache| {
            model.forward_with_hybrid_cache_last(input, None, Some(cache), mamba.as_mut())
        },
        prompt,
        GenerationConfig::greedy(TOKENS),
        &mut cache,
        |_| true,
    )
    .expect("shared decode");
    pmetal_runtime::check_unobserved_error().expect("no shared op failed");
    // The output carries the prompt first.
    out.token_ids[prompt.len()..].to_vec()
}

/// The shared model's logits for two candidate next tokens after `prefix`,
/// and its largest logit, to tell a near-tie that bf16 arithmetic can flip
/// from a real disagreement.
fn logits_of(
    model: &mut DynamicModel,
    prompt: &[u32],
    prefix: &[u32],
    candidates: [u32; 2],
) -> ([f32; 2], f32) {
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(prefix);
    let mut cache = model.create_cache(ids.len() + 8);
    let mut mamba = model.create_mamba_cache();
    let logits = model
        .forward_with_hybrid_cache_last(
            &prompt_tokens_to_input(&ids),
            None,
            Some(&mut cache),
            mamba.as_mut(),
        )
        .expect("logits");
    let values = to_f32_vec_eval(&logits);
    let top = values.iter().copied().fold(f32::MIN, f32::max);
    (candidates.map(|t| values[t as usize]), top)
}

/// Both engines' greedy loops on one checkpoint choose the same tokens, up
/// to a near-tie.
fn the_engines_choose_the_same_tokens(name: &str, engine: NativeEngine, checkpoint: Checkpoint) {
    let native = native_greedy(engine, checkpoint.path(), &checkpoint.prompt);
    let mut shared_model = DynamicModel::load(checkpoint.path()).expect("the shared model loads");
    let shared = shared_greedy(&mut shared_model, &checkpoint.prompt);
    assert_eq!(native.len(), TOKENS, "{name}: native {native:?}");
    assert_eq!(shared.len(), TOKENS, "{name}: shared {shared:?}");
    let agree = native
        .iter()
        .zip(&shared)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!("{name} ({engine:?}): the engines agree on {agree}/{TOKENS} tokens");
    if agree < TOKENS {
        // Two engines that round differently part at a token the model
        // scores alike, to within a few bf16 steps of its largest logit
        // (8 bits of mantissa: 3%). A gap of whole logits is a different
        // computation.
        let ([native_logit, shared_logit], top) = logits_of(
            &mut shared_model,
            &checkpoint.prompt,
            &shared[..agree],
            [native[agree], shared[agree]],
        );
        let gap = (native_logit - shared_logit).abs();
        assert!(
            gap <= 0.03 * top.abs().max(1.0),
            "{name}: the engines part at token {agree} (native {native:?}, shared {shared:?}), \
             where the shared model scores the two picks {gap:.3} apart (largest logit \
             {top:.3}): not a rounding tie"
        );
    }
}

#[test]
#[serial]
fn qwen3_dense_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "qwen3_yarn",
        NativeEngine::Qwen3,
        Checkpoint::named("qwen3_yarn"),
    );
}

#[test]
#[serial]
fn qwen3_moe_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "qwen3_moe",
        NativeEngine::Qwen3,
        Checkpoint::named("qwen3_moe"),
    );
}

#[test]
#[serial]
fn qwen3_5_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "qwen3_5_swish",
        NativeEngine::Qwen3,
        Checkpoint::named("qwen3_5_swish"),
    );
}

#[test]
#[serial]
fn qwen3_5_moe_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "qwen3_5_moe",
        NativeEngine::Qwen3,
        Checkpoint::named("qwen3_5_moe"),
    );
}

#[test]
#[serial]
fn gemma4_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "gemma4_synth",
        NativeEngine::Gemma4,
        Checkpoint::new(
            synthetic_config_json(),
            "gemma4_synth_weights.safetensors",
            "gemma4_synth_reference.safetensors",
        ),
    );
}

#[test]
#[serial]
fn gemma4_moe_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "gemma4_moe_synth",
        NativeEngine::Gemma4,
        Checkpoint::new(
            moe_synthetic_config_json(),
            "gemma4_moe_synth_weights.safetensors",
            "gemma4_moe_synth_reference.safetensors",
        ),
    );
}

#[test]
#[serial]
fn llama4_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "llama4_text",
        NativeEngine::Llama4,
        Checkpoint::named("llama4_text"),
    );
}

#[test]
#[serial]
fn llama4_moe_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "llama4_moe",
        NativeEngine::Llama4,
        Checkpoint::named("llama4_moe"),
    );
}

#[test]
#[serial]
fn deepseek_v3_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "deepseek_native_v3",
        NativeEngine::DeepSeek,
        Checkpoint::named("deepseek_native_v3"),
    );
}

#[test]
#[serial]
fn gpt_oss_engines_choose_the_same_tokens() {
    the_engines_choose_the_same_tokens(
        "gpt_oss_native",
        NativeEngine::GptOss,
        Checkpoint::named("gpt_oss_native"),
    );
}
