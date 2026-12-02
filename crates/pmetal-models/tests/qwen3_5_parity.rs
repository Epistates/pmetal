//! Numerical parity for the Qwen3.5 family (`model_type = "qwen3_5"`: Qwen3.5,
//! 3.6 and 3.8 dense) against the authoritative Hugging Face `transformers`
//! `Qwen3_5ForConditionalGeneration` oracle, on both of pmetal's engines: the
//! `DynamicModel` path (`architectures/qwen3_next.rs`) and the native bridge
//! (`pmetal_runtime::qwen3_native`), which is what `pmetal infer` runs.
//!
//! Each fixture is a whole checkpoint directory from transformers 5.19 (torch
//! 2.14.1, seed 7): the nested `config.json` Qwen
//! ships, an fp32 `model.safetensors` under the released key names (vision
//! tower and bundled `mtp.*` predictor included), and the reference
//! activations. Both engines load it through their production loaders.
//!
//! Three profiles cover the config surface Qwen3.8 exercises:
//!
//! * `swish`: Qwen3.8-27B's text config shrunk. `output_gate_type: "swish"`,
//!   `layer_types` omitted so the layout comes from `full_attention_interval`,
//!   an untied head, partial rotary 0.25 under an interleaved mRoPE section.
//! * `sigmoid`: `output_gate_type: "sigmoid"`, an explicit `layer_types` that no
//!   interval reproduces, a head tied by the outer `tie_word_embeddings` while
//!   the text config says untied (transformers goes by the outer one; the
//!   checkpoint has no `lm_head.weight`), and a legacy top-level `rope_theta`
//!   that `rope_parameters` overrides.
//! * `yarn`: `swish` with the static YaRN block the Qwen3.8 card gives for
//!   long contexts (`factor` 4), shrunk to `original_max_position_embeddings`
//!   16 so the prompt runs past it.
//!
//! `vocab_size` differs from `hidden_size`, so a head applied untransposed is
//! a bridge error here, which every step drains, instead of a silently wrong
//! matrix.
//!
//! Every profile is checked on an uncached prefill and on a cached decode that
//! prefills part of the prompt and then feeds the rest one token at a time,
//! each step compared to the reference's row for that position. The sequence
//! is 70 tokens, past the reference's 64-token chunk boundary.

use crate::common;

use std::collections::HashMap;
use std::path::Path;

use common::{fixture_path, load_shard, ref_tensor};
use pmetal_cache::speculative::SpecCapture;
use pmetal_cache::test_utils::{ParityReport, Tolerance, argmax_last_axis, print_report_table};
use pmetal_models::DynamicModel;
use pmetal_models::architectures::qwen3_next_mtp::load_qwen3_next_mtp_from_dir;
use pmetal_runtime::compat::{Array, ops::slice_axis};
use serial_test::serial;

/// Tokens fed as one prefill before the cached decode takes over.
const PREFILL: i32 = 40;

/// fp32 against fp32. The reference's own fp32-vs-fp64 noise on these logits
/// is 0.8-1.4e-5 (recorded in each fixture's meta), and every engine lands at
/// or under 1.2e-5 on every tap, step and profile. The gate is ~4x that: the
/// query/key epsilon this suite was written to catch moved the logits by
/// 3e-3, a wrong gate activation or conv state by O(1).
const PREFILL_TOL: Tolerance = Tolerance::new(5e-5, 0.0);
const DECODE_TOL: Tolerance = Tolerance::new(5e-5, 0.0);

struct Fixture {
    _dir: tempfile::TempDir,
    reference: HashMap<String, Array>,
}

impl Fixture {
    fn path(&self) -> &Path {
        self._dir.path()
    }

    fn input_ids(&self) -> Array {
        ref_tensor(&self.reference, "input_ids").clone()
    }

    fn seq_len(&self) -> i32 {
        self.input_ids().dim(1)
    }

    fn tensor(&self, key: &str) -> Array {
        ref_tensor(&self.reference, key).clone()
    }
}

/// Lay the profile out as a checkpoint directory: `config.json` +
/// `model.safetensors`, nothing else.
fn checkpoint(profile: &str) -> Fixture {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        fixture_path(&format!("qwen3_5_{profile}_config.json")),
        dir.path().join("config.json"),
    )
    .expect("copy config");
    std::fs::copy(
        fixture_path(&format!("qwen3_5_{profile}_weights.safetensors")),
        dir.path().join("model.safetensors"),
    )
    .expect("copy weights");
    let reference = load_shard(&fixture_path(&format!(
        "qwen3_5_{profile}_reference.safetensors"
    )));
    Fixture {
        _dir: dir,
        reference,
    }
}

/// Positions `[start, end)` of a `[1, T, D]` tensor.
fn rows(a: &Array, start: i32, end: i32) -> Array {
    slice_axis(a, 1, start, end)
}

fn drain_bridge(op: &str) {
    pmetal_runtime::check_unobserved_error().unwrap_or_else(|e| panic!("{op}: bridge error: {e}"));
}

fn assert_all_pass(title: &str, reports: &[ParityReport]) {
    println!("\n== {title} ==");
    print_report_table(reports);
    let failed: Vec<&str> = reports
        .iter()
        .filter(|r| !r.passed())
        .map(|r| r.name.as_str())
        .collect();
    assert!(failed.is_empty(), "{title}: {failed:?} out of tolerance");
}

fn assert_same_argmax(title: &str, got: &Array, want: &Array) {
    assert_eq!(
        argmax_last_axis(got),
        argmax_last_axis(want),
        "{title}: greedy tokens differ from the reference"
    );
}

// ---------------------------------------------------------------------------
// DynamicModel path
// ---------------------------------------------------------------------------

fn dynamic_prefill(profile: &str) {
    let fx = checkpoint(profile);
    let mut model = DynamicModel::load(fx.path()).expect("checkpoint loads");
    let qwen = model
        .as_qwen3_next_mut()
        .expect("qwen3_5 routes to Qwen3Next");

    let taps = vec![0, 1, 2, 3];
    let mut capture = SpecCapture::with_layers_and_embedding(taps.clone(), false);
    let (hidden, logits) = qwen
        .forward_hidden_with_capture(&fx.input_ids(), None, None, None, &mut capture)
        .expect("forward runs");
    drain_bridge("dynamic prefill");

    let mut reports = Vec::new();
    for idx in taps {
        let got = capture.hidden_states.get(&idx).expect("tap captured");
        let name = format!("layer_{idx}_hidden");
        reports.push(ParityReport::compute(
            &name,
            got,
            &fx.tensor(&name),
            PREFILL_TOL,
        ));
    }
    reports.push(ParityReport::compute(
        "final_hidden",
        &hidden,
        &fx.tensor("final_hidden"),
        PREFILL_TOL,
    ));
    reports.push(ParityReport::compute_with_per_position(
        "logits",
        &logits,
        &fx.tensor("logits"),
        PREFILL_TOL,
    ));
    assert_all_pass(&format!("{profile}: dynamic prefill"), &reports);
    assert_same_argmax(profile, &logits, &fx.tensor("logits"));
}

fn dynamic_cached_decode(profile: &str) {
    let fx = checkpoint(profile);
    let mut model = DynamicModel::load(fx.path()).expect("checkpoint loads");
    let t = fx.seq_len();
    let ids = fx.input_ids();
    let want = fx.tensor("logits");

    let mut kv = model.create_cache(t as usize + 1);
    let mut mamba = model
        .create_mamba_cache()
        .expect("hybrid model has a GDN cache");

    let prefill = model
        .forward_with_hybrid_cache(
            &rows(&ids, 0, PREFILL),
            None,
            Some(&mut kv),
            Some(&mut mamba),
        )
        .expect("cached prefill");
    drain_bridge("dynamic cached prefill");
    let mut reports = vec![ParityReport::compute(
        "prefill_logits",
        &prefill,
        &rows(&want, 0, PREFILL),
        DECODE_TOL,
    )];

    for pos in PREFILL..t {
        let step = model
            .forward_with_hybrid_cache(
                &rows(&ids, pos, pos + 1),
                None,
                Some(&mut kv),
                Some(&mut mamba),
            )
            .expect("decode step");
        drain_bridge("dynamic decode step");
        reports.push(ParityReport::compute(
            &format!("step_{pos}"),
            &step,
            &rows(&want, pos, pos + 1),
            DECODE_TOL,
        ));
    }
    assert_all_pass(&format!("{profile}: dynamic cached decode"), &reports);
}

/// The prompt prefilled in passes of several sizes through the `DynamicModel`
/// caches, the sizes chosen to split it inside a GDN layer's convolution window
/// (kernel 4) and the reference's 64-token chunk: the logits of every pass, and
/// the decode that follows the last, must be `transformers`'.
fn dynamic_chunked_prefill(profile: &str) {
    let fx = checkpoint(profile);
    let mut model = DynamicModel::load(fx.path()).expect("checkpoint loads");
    let ids = fx.input_ids();
    let t = fx.seq_len();
    let want = fx.tensor("logits");

    let mut reports = Vec::new();
    for chunk in [1, 2, 3, 7, 33, 64, 69] {
        let mut kv = model.create_cache(t as usize + 1);
        let mut mamba = model
            .create_mamba_cache()
            .expect("hybrid model has a GDN cache");
        // Everything but the last token, `chunk` tokens per pass; then the last
        // token alone, a decode step from the state the passes left.
        let mut start = 0;
        while start < t - 1 {
            let end = (start + chunk).min(t - 1);
            let logits = model
                .forward_with_hybrid_cache(
                    &rows(&ids, start, end),
                    None,
                    Some(&mut kv),
                    Some(&mut mamba),
                )
                .expect("prefill pass");
            drain_bridge("dynamic chunked prefill");
            reports.push(ParityReport::compute(
                &format!("chunk_{chunk}_rows_{start}_{end}"),
                &logits,
                &rows(&want, start, end),
                DECODE_TOL,
            ));
            start = end;
        }
        let step = model
            .forward_with_hybrid_cache(&rows(&ids, t - 1, t), None, Some(&mut kv), Some(&mut mamba))
            .expect("decode step");
        drain_bridge("dynamic decode after chunked prefill");
        reports.push(ParityReport::compute(
            &format!("chunk_{chunk}_decode"),
            &step,
            &rows(&want, t - 1, t),
            DECODE_TOL,
        ));
    }
    assert_all_pass(&format!("{profile}: dynamic chunked prefill"), &reports);
}

/// A prefill or decode step that wants one position's logits gets `[B, 1,
/// vocab]` from the head run on that position alone, equal to the last row of
/// the full forward and to the reference's.
fn dynamic_last_position_logits(profile: &str) {
    let fx = checkpoint(profile);
    let mut model = DynamicModel::load(fx.path()).expect("checkpoint loads");
    let t = fx.seq_len();
    let ids = fx.input_ids();
    let want = rows(&fx.tensor("logits"), t - 1, t);

    let mut kv = model.create_cache(t as usize + 1);
    let mut mamba = model.create_mamba_cache().expect("GDN cache");
    let last = model
        .forward_with_hybrid_cache_last(&ids, None, Some(&mut kv), Some(&mut mamba))
        .expect("last-position prefill");
    drain_bridge("dynamic last-position prefill");
    assert_eq!(last.dim(0), 1);
    assert_eq!(last.dim(1), 1, "one position's logits");
    assert_eq!(last.dim(2), want.dim(2));
    let reports = vec![ParityReport::compute(
        "last_logits",
        &last,
        &want,
        PREFILL_TOL,
    )];
    assert_all_pass(&format!("{profile}: last-position logits"), &reports);

    // The cache it leaves is the full forward's: the next token decodes alike.
    let next = rows(&ids, t - 1, t);
    let mut kv_full = model.create_cache(t as usize + 2);
    let mut mamba_full = model.create_mamba_cache().expect("GDN cache");
    model
        .forward_with_hybrid_cache(&ids, None, Some(&mut kv_full), Some(&mut mamba_full))
        .expect("full prefill");
    let a = model
        .forward_with_hybrid_cache_last(&next, None, Some(&mut kv), Some(&mut mamba))
        .expect("decode after the last-position prefill");
    let b = model
        .forward_with_hybrid_cache(&next, None, Some(&mut kv_full), Some(&mut mamba_full))
        .expect("decode after the full prefill");
    drain_bridge("dynamic decode");
    let reports = vec![ParityReport::compute(
        "decode",
        &a,
        &b,
        Tolerance::new(1e-6, 0.0),
    )];
    assert_all_pass(
        &format!("{profile}: decode after last-position prefill"),
        &reports,
    );
}

fn dynamic_mtp(profile: &str) {
    let fx = checkpoint(profile);
    let config_text = std::fs::read_to_string(fx.path().join("config.json")).unwrap();
    let model = DynamicModel::from_config(&config_text).expect("config builds");
    let DynamicModel::Qwen3Next(target) = model else {
        panic!("qwen3_5 routes to Qwen3Next");
    };
    let mut mtp = load_qwen3_next_mtp_from_dir(fx.path(), target.config()).expect("MTP head loads");

    let t = fx.seq_len();
    let next_ids = rows(&fx.input_ids(), 1, t);
    let hidden = rows(&fx.tensor("final_hidden"), 0, t - 1);
    let (_, logits) = mtp
        .forward_logits(&next_ids, &hidden, None, None, 0)
        .expect("MTP forward");
    drain_bridge("mtp forward");

    let reports = vec![ParityReport::compute_with_per_position(
        "mtp_logits",
        &logits,
        &fx.tensor("mtp_logits"),
        PREFILL_TOL,
    )];
    assert_all_pass(&format!("{profile}: MTP head"), &reports);
}

// ---------------------------------------------------------------------------
// Native bridge path (`pmetal infer`)
// ---------------------------------------------------------------------------

fn native_prefill_and_decode(profile: &str) {
    use pmetal_runtime::qwen3_native::{NativeCache, forward_step_hidden, load_config, load_model};

    let fx = checkpoint(profile);
    let config = load_config(fx.path()).expect("native config parses");
    let weights = load_model(fx.path(), &config).expect("native weights load");
    drain_bridge("native load");
    let t = fx.seq_len();
    let ids = fx.input_ids();
    let want = fx.tensor("logits");

    // Uncached prefill over the whole sequence.
    let mut cache = NativeCache::new_empty(&weights);
    let (hidden, logits) = forward_step_hidden(&weights, &ids, &mut cache);
    drain_bridge("native prefill");
    let reports = vec![
        ParityReport::compute(
            "final_hidden",
            &hidden,
            &fx.tensor("final_hidden"),
            PREFILL_TOL,
        ),
        ParityReport::compute_with_per_position("logits", &logits, &want, PREFILL_TOL),
    ];
    assert_all_pass(&format!("{profile}: native prefill"), &reports);
    assert_same_argmax(profile, &logits, &want);

    // Partial prefill, then one token at a time.
    let mut cache = NativeCache::new_empty(&weights);
    let (_, prefill) = forward_step_hidden(&weights, &rows(&ids, 0, PREFILL), &mut cache);
    drain_bridge("native cached prefill");
    let mut reports = vec![ParityReport::compute(
        "prefill_logits",
        &prefill,
        &rows(&want, 0, PREFILL),
        DECODE_TOL,
    )];
    for pos in PREFILL..t {
        let (_, step) = forward_step_hidden(&weights, &rows(&ids, pos, pos + 1), &mut cache);
        drain_bridge("native decode step");
        reports.push(ParityReport::compute(
            &format!("step_{pos}"),
            &step,
            &rows(&want, pos, pos + 1),
            DECODE_TOL,
        ));
    }
    assert_all_pass(&format!("{profile}: native cached decode"), &reports);
}

/// The prompt in prefill passes of several sizes, the sizes chosen to split it
/// inside a GDN layer's convolution window (kernel 4) and the reference's
/// 64-token chunk: the last position's logits, and the caches the passes leave
/// (a GDN layer's recurrent state included) for the decode that follows, must
/// be `transformers`'.
fn native_chunked_prefill(profile: &str) {
    use pmetal_cache::test_utils::to_f32_vec_eval;
    use pmetal_runtime::decode::{prefill_last_logits, prompt_tokens_to_input};
    use pmetal_runtime::qwen3_native::{NativeCache, forward_step_last, load_config, load_model};

    let fx = checkpoint(profile);
    let config = load_config(fx.path()).expect("native config parses");
    let weights = load_model(fx.path(), &config).expect("native weights load");
    drain_bridge("native load");
    let ids: Vec<u32> = to_f32_vec_eval(&fx.input_ids())
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let t = ids.len() as i32;
    let last = rows(&fx.tensor("logits"), t - 1, t);

    let mut reports = Vec::new();
    for chunk in [1, 2, 7, 33, 64, 69, 70, 1000] {
        let mut cache = NativeCache::new_empty(&weights);
        let logits = prefill_last_logits(&weights, &mut cache, &ids, chunk, forward_step_last);
        drain_bridge("native chunked prefill");
        reports.push(ParityReport::compute(
            &format!("chunk_{chunk}_last_logits"),
            &logits.reshape(&[1, 1, -1]),
            &last,
            PREFILL_TOL,
        ));

        let mut cache = NativeCache::new_empty(&weights);
        let head = &ids[..ids.len() - 1];
        prefill_last_logits(&weights, &mut cache, head, chunk, forward_step_last).eval();
        let step = forward_step_last(
            &weights,
            &prompt_tokens_to_input(&ids[ids.len() - 1..]),
            &mut cache,
        );
        drain_bridge("native decode after chunked prefill");
        reports.push(ParityReport::compute(
            &format!("chunk_{chunk}_decode"),
            &step.reshape(&[1, 1, -1]),
            &last,
            DECODE_TOL,
        ));
    }
    assert_all_pass(&format!("{profile}: native chunked prefill"), &reports);
}

/// Prefix reuse: a cache forked after a prompt's first part continues with the
/// rest to the logits of the whole prompt, and a continuation on the fork
/// leaves the original (its GatedDeltaNet state and KV buffers included) as it
/// was, so a second request can continue from it again.
#[test]
#[serial]
fn swish_native_forked_prefix_continues_to_the_whole_prompts_logits() {
    use pmetal_cache::test_utils::to_f32_vec_eval;
    use pmetal_runtime::decode::prefill_last_logits;
    use pmetal_runtime::qwen3_native::{NativeCache, forward_step_last, load_config, load_model};

    let fx = checkpoint("swish");
    let config = load_config(fx.path()).expect("native config parses");
    let weights = load_model(fx.path(), &config).expect("native weights load");
    let ids: Vec<u32> = to_f32_vec_eval(&fx.input_ids())
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let t = ids.len() as i32;
    let last = rows(&fx.tensor("logits"), t - 1, t);
    let (prefix, suffix) = ids.split_at(PREFILL as usize);

    let mut origin = NativeCache::new_empty(&weights);
    prefill_last_logits(&weights, &mut origin, prefix, 16, forward_step_last).eval();
    let mut fork = origin.fork();

    let continue_with = |cache: &mut NativeCache, tokens: &[u32], what: &str| {
        let logits = prefill_last_logits(&weights, cache, tokens, 16, forward_step_last);
        drain_bridge(what);
        ParityReport::compute(what, &logits.reshape(&[1, 1, -1]), &last, PREFILL_TOL)
    };
    // A request that takes another path through the same prefix, then the one
    // that matches the reference, on the fork; the original after both.
    let other: Vec<u32> = suffix.iter().rev().copied().collect();
    continue_with(&mut origin.fork(), &other, "other continuation");
    let reports = vec![
        continue_with(&mut fork, suffix, "fork continues"),
        continue_with(&mut origin, suffix, "original continues after the fork did"),
    ];
    assert_all_pass("forked prefix", &reports);
}

/// An affine-quantized KV cache quantizes each token's keys and values over
/// the head dimension alone, so the passes a prompt is prefilled in must not
/// change what it holds: the last logits and the decode after them come out
/// the same whatever the chunking, and stay near the unquantized reference.
#[test]
#[serial]
fn swish_native_quantized_kv_prefill_does_not_depend_on_the_passes() {
    use pmetal_cache::test_utils::{max_abs_diff, to_f32_vec_eval};
    use pmetal_runtime::decode::{prefill_last_logits, prompt_tokens_to_input};
    use pmetal_runtime::qwen3_native::{
        NativeCache, QuantCacheConfig, forward_step_last, load_config, load_model,
    };

    let fx = checkpoint("swish");
    let config = load_config(fx.path()).expect("native config parses");
    let weights = load_model(fx.path(), &config).expect("native weights load");
    drain_bridge("native load");
    let ids: Vec<u32> = to_f32_vec_eval(&fx.input_ids())
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let t = ids.len() as i32;
    let last = rows(&fx.tensor("logits"), t - 1, t);
    let quantized_cache = || {
        let mut cache = NativeCache::new_empty(&weights);
        for kv in &mut cache.kv_caches {
            kv.quant_config = Some(QuantCacheConfig {
                bits: 8,
                group_size: 32,
                mixed_bit: None,
                qjl: false,
            });
        }
        cache
    };
    let run = |chunk: usize| {
        let mut cache = quantized_cache();
        let prefill = prefill_last_logits(
            &weights,
            &mut cache,
            &ids[..ids.len() - 1],
            chunk,
            forward_step_last,
        );
        prefill.eval();
        forward_step_last(
            &weights,
            &prompt_tokens_to_input(&ids[ids.len() - 1..]),
            &mut cache,
        )
        .reshape(&[1, 1, -1])
    };

    let whole = run(1000);
    drain_bridge("quantized-cache decode");
    // 8-bit keys and values are close to the reference, not equal to it.
    let drift = max_abs_diff(&whole, &last);
    assert!(
        drift < 0.05,
        "an 8-bit KV cache drifted from the reference by {drift}"
    );
    for chunk in [1, 7, 33] {
        let got = run(chunk);
        drain_bridge("quantized-cache chunked prefill");
        let diff = max_abs_diff(&got, &whole);
        // Not bit for bit: a pass of another size reaches the same keys by a
        // matmul of another shape, whose rounding differs in the last place,
        // and a value near a quantization boundary lands one level over. That
        // is 2e-4 of a logit for single-token passes and shrinks with the
        // pass (2e-5 at 7 tokens, 8e-7 at 33); a wrong offset or a lost
        // chunk moves it by O(1).
        println!("chunk {chunk}: max |difference| {diff:e}");
        assert!(
            diff < 2e-3,
            "chunk {chunk}: quantized-cache logits differ from the whole-prompt prefill by {diff}"
        );
    }
}

/// A benchmark trial runs on the cache it is given, built as generation builds
/// it, so a benchmark of an affine-quantized cache times that cache: every
/// attention layer holds the run as packed keys and values.
#[test]
#[serial]
fn swish_native_benchmark_trial_runs_on_the_cache_it_is_given() {
    use pmetal_cache::test_utils::to_f32_vec_eval;
    use pmetal_runtime::qwen3_native::{
        NativeCache, QuantCacheConfig, benchmark_trial, load_config, load_model,
    };

    let fx = checkpoint("swish");
    let config = load_config(fx.path()).expect("native config parses");
    let weights = load_model(fx.path(), &config).expect("native weights load");
    drain_bridge("native load");
    let ids: Vec<u32> = to_f32_vec_eval(&fx.input_ids())
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let mut cache = NativeCache::new_empty(&weights);
    for kv in &mut cache.kv_caches {
        kv.quant_config = Some(QuantCacheConfig {
            bits: 8,
            group_size: 32,
            mixed_bit: None,
            qjl: false,
        });
    }

    let trial = benchmark_trial(&weights, &mut cache, &ids, 4);
    drain_bridge("quantized-cache benchmark trial");
    assert!(trial.prompt_secs > 0.0 && trial.generation_secs > 0.0);
    let attention: Vec<_> = cache.kv_caches.iter().filter(|kv| kv.offset > 0).collect();
    assert!(!attention.is_empty(), "no attention layer saw the run");
    for kv in attention {
        assert!(kv.offset as usize >= ids.len(), "offset {}", kv.offset);
        let (Some(keys), Some(values)) = (&kv.quantized_keys, &kv.quantized_values) else {
            panic!("the run was not kept quantized");
        };
        // The packed time axis holds every token the run wrote.
        assert!(keys.packed.dim(2) >= kv.offset && values.packed.dim(2) >= kv.offset);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
#[serial]
fn swish_dynamic_prefill_matches_transformers() {
    dynamic_prefill("swish");
}

#[test]
#[serial]
fn swish_dynamic_cached_decode_matches_transformers() {
    dynamic_cached_decode("swish");
}

#[test]
#[serial]
fn swish_mtp_head_matches_reference() {
    dynamic_mtp("swish");
}

#[test]
#[serial]
fn swish_native_matches_transformers() {
    native_prefill_and_decode("swish");
}

#[test]
#[serial]
fn swish_native_chunked_prefill_matches_transformers() {
    native_chunked_prefill("swish");
}

/// The routed-experts profile (`qwen3_5_moe`): every layer a sparse block of
/// 8 experts, 2 per token, plus a shared expert behind its own sigmoid gate,
/// in transformers' fused `gate_up_proj` layout. 40 tokens.
#[test]
#[serial]
fn swish_dynamic_chunked_prefill_matches_transformers() {
    dynamic_chunked_prefill("swish");
}

#[test]
#[serial]
fn swish_dynamic_last_position_logits_are_the_last_row() {
    dynamic_last_position_logits("swish");
}

#[test]
#[serial]
fn moe_dynamic_last_position_logits_are_the_last_row() {
    dynamic_last_position_logits("moe");
}

#[test]
#[serial]
fn moe_dynamic_prefill_matches_transformers() {
    dynamic_prefill("moe");
}

#[test]
#[serial]
fn moe_dynamic_cached_decode_matches_transformers() {
    dynamic_cached_decode("moe");
}

#[test]
#[serial]
fn moe_dynamic_chunked_prefill_matches_transformers() {
    dynamic_chunked_prefill("moe");
}

#[test]
#[serial]
fn moe_native_matches_transformers() {
    native_prefill_and_decode("moe");
}

#[test]
#[serial]
fn moe_native_chunked_prefill_matches_transformers() {
    native_chunked_prefill("moe");
}

#[test]
#[serial]
fn sigmoid_dynamic_prefill_matches_transformers() {
    dynamic_prefill("sigmoid");
}

#[test]
#[serial]
fn sigmoid_dynamic_cached_decode_matches_transformers() {
    dynamic_cached_decode("sigmoid");
}

#[test]
#[serial]
fn sigmoid_mtp_head_matches_reference() {
    dynamic_mtp("sigmoid");
}

#[test]
#[serial]
fn sigmoid_native_matches_transformers() {
    native_prefill_and_decode("sigmoid");
}

// Static YaRN (`rope_parameters.rope_type: "yarn"`), the long-context setting
// the Qwen3.8 card documents: blended frequencies, and the attention factor on
// the rotated quarter of each head only. The 70-token prompt runs past
// `original_max_position_embeddings` (16), and the cached decode continues
// there, through the fused kernel's explicit periods.

#[test]
#[serial]
fn yarn_dynamic_prefill_matches_transformers() {
    dynamic_prefill("yarn");
}

#[test]
#[serial]
fn yarn_dynamic_cached_decode_matches_transformers() {
    dynamic_cached_decode("yarn");
}

#[test]
#[serial]
fn yarn_mtp_head_matches_reference() {
    dynamic_mtp("yarn");
}

#[test]
#[serial]
fn yarn_native_matches_transformers() {
    native_prefill_and_decode("yarn");
}
