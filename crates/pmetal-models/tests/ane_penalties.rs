//! Sampling on the ANE is the GPU path's sampling, penalties included.
//!
//!     PMETAL_TEST_QWEN3_0_6B=<dir> [PMETAL_TEST_QWEN3_4B=<dir>] \
//!     cargo test -p pmetal-models --features ane --release --test integration -- ane_penalties --ignored --nocapture
//!
//! The ANE engine sampled greedily or top-k on its own and dropped the
//! repetition, frequency and presence penalties (and top-p and min-p). It now
//! hands each position's logits to a [`HostLogitsSampler`], the GPU path's
//! sampler and penalties, so greedy decoding under a penalty picks the tokens
//! `generate_cached` picks on the GPU, and verifying guesses, which asks the
//! sampler for each position only while it agrees with the guess before it,
//! still changes only the speed.

#![cfg(all(target_os = "macos", feature = "ane"))]

use std::path::PathBuf;

use pmetal_metal::ane::extend::WeightFormat;
use pmetal_metal::ane::lm::{AneLm, AneLmOptions, GenerateOptions, Greedy, NoDraft, PromptLookup};
use pmetal_models::DynamicModel;
use pmetal_models::generation::{GenerationConfig, HostLogitsSampler, generate_cached};

/// "The capital of France is"
const PROMPT: [u32; 5] = [785, 6722, 315, 9625, 374];
const NEW_TOKENS: usize = 10;

fn qwen3_0_6b() -> Option<PathBuf> {
    std::env::var_os("PMETAL_TEST_QWEN3_0_6B").map(PathBuf::from)
}

fn penalized(max_new: usize) -> GenerationConfig {
    GenerationConfig::greedy(max_new)
        .with_repetition_penalty(1.3)
        .with_frequency_penalty(0.4)
        .with_presence_penalty(0.3)
}

fn on_ane(lm: &mut AneLm, prompt: &[u32], config: &GenerationConfig) -> Vec<u32> {
    let opts = GenerateOptions {
        max_new: config.max_new_tokens,
        stop: Vec::new(),
    };
    let mut sampler = HostLogitsSampler::new(config, prompt);
    lm.generate(prompt, &opts, &mut sampler, &mut NoDraft, |_| true)
        .expect("generate")
        .0
}

fn load_fp16(dir: &std::path::Path) -> AneLm {
    let opts = AneLmOptions {
        capacity: 512,
        weights: WeightFormat::Fp16,
        ..AneLmOptions::default()
    };
    AneLm::load(dir, &opts).expect("load")
}

/// Greedy decoding under the penalties picks the same tokens on the ANE
/// (fp16 weights) as `generate_cached` on the GPU, and other tokens than
/// without them.
#[test]
#[ignore = "requires ANE hardware and PMETAL_TEST_QWEN3_0_6B"]
fn penalized_greedy_decoding_matches_the_gpu() {
    let dir = qwen3_0_6b().expect("PMETAL_TEST_QWEN3_0_6B must be set");
    let config = penalized(NEW_TOKENS);
    let mut model = DynamicModel::load(&dir).expect("load on the GPU");
    let mut cache = model.create_cache(PROMPT.len() + NEW_TOKENS + 8);
    let want = generate_cached(
        |input, cache| model.forward_with_cache(input, None, Some(cache)),
        &PROMPT,
        config.clone(),
        &mut cache,
    )
    .expect("generate on the GPU")
    .token_ids[PROMPT.len()..]
        .to_vec();
    pmetal_runtime::check_unobserved_error().expect("GPU decode: no bridge op failed");

    let mut lm = load_fp16(&dir);
    let got = on_ane(&mut lm, &PROMPT, &config);
    let plain = on_ane(&mut lm, &PROMPT, &GenerationConfig::greedy(NEW_TOKENS));
    eprintln!("GPU {want:?}\nANE {got:?}\nANE without penalties {plain:?}");
    assert_ne!(
        got, plain,
        "the penalties changed nothing, so this checks nothing"
    );
    assert_eq!(got, want);
}

/// Verifying prompt-lookup guesses under the penalties keeps the tokens of
/// decoding one at a time under them: a guess is penalized for the guesses
/// before it, and a rejected one never reaches the history.
#[test]
#[ignore = "requires ANE hardware and PMETAL_TEST_QWEN3_0_6B"]
fn speculation_keeps_penalized_output() {
    let dir = qwen3_0_6b().expect("PMETAL_TEST_QWEN3_0_6B must be set");
    let mut lm = load_fp16(&dir);
    // "def fibonacci(n):\n    " and its body twice over, then its start
    // again: prompt lookup guesses the body.
    let mut prompt: Vec<u32> = Vec::new();
    for _ in 0..2 {
        prompt.extend([
            750, 75698, 1445, 982, 257, 421, 308, 621, 220, 15, 510, 260, 470, 220, 15, 198,
        ]);
    }
    prompt.extend([750, 75698, 1445, 982, 257]);
    let opts = GenerateOptions {
        max_new: 40,
        stop: Vec::new(),
    };
    let config = penalized(40);
    let mut sampler = HostLogitsSampler::new(&config, &prompt);
    let (plain, _) = lm
        .generate(&prompt, &opts, &mut sampler, &mut NoDraft, |_| true)
        .expect("plain");
    let mut sampler = HostLogitsSampler::new(&config, &prompt);
    let (spec, stats) = lm
        .generate(
            &prompt,
            &opts,
            &mut sampler,
            &mut PromptLookup::default(),
            |_| true,
        )
        .expect("lookup");
    let (unpenalized, _) = lm
        .generate(&prompt, &opts, &mut Greedy, &mut NoDraft, |_| true)
        .expect("unpenalized");
    eprintln!(
        "{}/{} guesses kept\npenalized   {plain:?}\nunpenalized {unpenalized:?}",
        stats.accepted_tokens, stats.drafted_tokens
    );
    // Early enough that most positions decide under a history the
    // penalties changed.
    let diverges = plain.iter().zip(&unpenalized).position(|(a, b)| a != b);
    assert!(
        diverges.is_some_and(|at| at < 20),
        "the penalties change the output from {diverges:?} on; expected within 20 tokens"
    );
    assert_eq!(spec, plain);
    assert!(stats.accepted_tokens > 0, "no guess was kept");
}
