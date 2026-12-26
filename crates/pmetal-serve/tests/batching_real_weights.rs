//! Continuous batching on a real checkpoint: what a request gets in a batch
//! against what it gets alone, and what batching buys in throughput.
//!
//! Opt-in: needs a small dense checkpoint.
//!
//! ```text
//! PMETAL_BATCH_CHECKPOINT=<model dir> \
//!     cargo test --release -p pmetal-serve --test integration -- batching_real_weights:: --ignored --nocapture
//! ```
//!
//! Four properties are checked, each against the reply the same request gets
//! on the single-request path:
//!
//! * decoding every request on its own cache (`per_slot_decode`) is **bit for
//!   bit** the single-request path's, however requests join and leave;
//! * a request that decodes **alone** in a fused pump is bit for bit the
//!   single-request path's too: a one-row fused forward is the serial one;
//! * the rows of a fused batch are **independent**: with the number of rows
//!   fixed, a row's logits do not change with what the other rows hold;
//! * a fused batch with company is within **bf16 rounding** of the
//!   single-request path: its matmuls are `[N, hidden]` products where a lone
//!   request's are vector products, which add in another order, so the last
//!   bit of a bf16 logit (about 0.1 at the size these reach) can differ and a
//!   greedy near-tie can fall the other way. (They differ between batch sizes
//!   too, since MLX picks another matmul kernel by the number of rows.)
//!
//! The throughput test and the reports are `#[ignore]`d; run them with
//! `--ignored` and nothing else on the GPU.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pmetal_models::DynamicModel;
use pmetal_models::cache_policy::CacheModeRequest;
use pmetal_serve::InferenceEngine;
use pmetal_serve::continuous_batch::BatcherConfig;
use pmetal_serve::engine::{SamplingParams, TokenEvent};
use tokio::sync::mpsc::Receiver;

fn checkpoint() -> PathBuf {
    std::env::var_os("PMETAL_BATCH_CHECKPOINT")
        .map(PathBuf::from)
        .expect("PMETAL_BATCH_CHECKPOINT must be set")
}

/// An engine over the checkpoint with batching on, decoding fused or, with
/// `per_slot`, one request at a time.
fn engine(dir: &PathBuf, max_slots: usize, per_slot: Option<bool>) -> Arc<InferenceEngine> {
    engine_with_cache(dir, max_slots, per_slot, None)
}

/// [`engine`] with every request's KV cache chosen as `cache` asks.
fn engine_with_cache(
    dir: &PathBuf,
    max_slots: usize,
    per_slot: Option<bool>,
    cache: Option<CacheModeRequest>,
) -> Arc<InferenceEngine> {
    let load_dir = dir.clone();
    let engine = InferenceEngine::new_with_backend(
        move || Ok(DynamicModel::load(&load_dir)?),
        pmetal_data::Tokenizer::from_model_dir(dir).unwrap(),
        "batching-test".into(),
        dir,
        2048,
        false,
        4096,
    )
    .unwrap();
    let engine = match cache {
        Some(request) => engine.with_cache_request(request),
        None => engine,
    };
    // No request shares a prefix with another, so the prefix cache plays no
    // part.
    engine.set_prefix_cache_limits(0, 0);
    if let Some(per_slot_decode) = per_slot {
        engine
            .enable_continuous_batching_auto(BatcherConfig {
                max_slots,
                per_slot_decode,
                ..BatcherConfig::default()
            })
            .unwrap();
    }
    Arc::new(engine)
}

fn params(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        temperature: 0.0,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
        seed: None,
        extra_stop_token_ids: vec![],
        stop_sequences: vec![],
        logprobs_top_n: Some(0),
        prompt_logprobs_top_n: None,
        logit_bias: Vec::new(),
        constraint: None,
        thinking_budget: None,
        adapter: None,
    }
}

/// Prompts of very different lengths that share no prefix.
fn prompts(dir: &PathBuf) -> Vec<Vec<u32>> {
    let tokenizer = pmetal_data::Tokenizer::from_model_dir(dir).unwrap();
    let texts = [
        "The capital of France is",
        "Write a short poem about the sea at night, with waves and stars and a lonely lighthouse.",
        "1, 1, 2, 3, 5, 8, 13, 21,",
        "Explain in simple terms why the sky is blue during the day but turns red at sunset, \
         and mention what happens to the light as it passes through the atmosphere on its way \
         to the eye of an observer standing on the ground.",
        "def fibonacci(n):",
        "Once upon a time, in a village at the edge of a great forest, there lived",
    ];
    texts.iter().map(|t| tokenizer.encode(t).unwrap()).collect()
}

type Request = (Vec<u32>, SamplingParams);

/// Greedy requests with different budgets, so they leave while others go on
/// decoding.
fn greedy_requests(dir: &PathBuf) -> Vec<Request> {
    let budgets = [40usize, 24, 56, 16, 48, 32];
    prompts(dir)
        .into_iter()
        .zip(budgets)
        .map(|(prompt, n)| (prompt, params(n)))
        .collect()
}

/// Seeded requests with a sampling filter and, by turns, a repetition
/// penalty, frequency and presence penalties, and a logit bias.
fn sampled_requests(dir: &PathBuf) -> Vec<Request> {
    prompts(dir)
        .into_iter()
        .enumerate()
        .map(|(i, prompt)| {
            let mut p = params(40);
            p.temperature = 0.8;
            p.top_p = Some(0.9);
            p.top_k = Some(40);
            p.seed = Some(100 + i as u64);
            match i % 3 {
                0 => p.repetition_penalty = Some(1.2),
                1 => {
                    p.frequency_penalty = Some(0.4);
                    p.presence_penalty = Some(0.3);
                }
                _ => p.logit_bias = vec![(prompt[0], -5.0), (prompt[prompt.len() - 1], 2.0)],
            }
            (prompt, p)
        })
        .collect()
}

struct Reply {
    tokens: Vec<u32>,
    logprobs: Vec<f32>,
    first_token: Option<Duration>,
    finish: String,
}

async fn collect(mut rx: Receiver<TokenEvent>, start: Instant) -> Reply {
    let mut reply = Reply {
        tokens: Vec::new(),
        logprobs: Vec::new(),
        first_token: None,
        finish: String::new(),
    };
    while let Some(event) = rx.recv().await {
        match event {
            TokenEvent::Token { id, logprob } => {
                reply.first_token.get_or_insert_with(|| start.elapsed());
                reply.tokens.push(id);
                if let Some(entry) = logprob {
                    reply.logprobs.push(entry.logprob);
                }
            }
            TokenEvent::Done { finish_reason, .. } => {
                reply.finish = finish_reason;
                return reply;
            }
            TokenEvent::Error(e) => panic!("stream failed: {e}"),
            // Prompt log-probabilities, and any event a reply carries
            // besides its tokens and its end.
            _ => {}
        }
    }
    panic!("stream closed without Done");
}

/// Each request alone, on the single-request path, one after another.
async fn alone(engine: &InferenceEngine, requests: &[Request]) -> Vec<Reply> {
    let mut replies = Vec::new();
    for (prompt, p) in requests {
        let start = Instant::now();
        replies.push(collect(engine.generate_streaming(prompt, p.clone()), start).await);
    }
    replies
}

/// Run `requests` through the pump, the `i`-th submitted `i * gap` after the
/// first, and return their replies in order.
async fn batched(engine: &Arc<InferenceEngine>, requests: &[Request], gap: Duration) -> Vec<Reply> {
    let mut tasks = Vec::new();
    let begin = Instant::now();
    for (i, (prompt, p)) in requests.iter().enumerate() {
        tokio::time::sleep_until((begin + gap * i as u32).into()).await;
        let start = Instant::now();
        let rx = engine.generate_batched(prompt, p.clone()).unwrap();
        tasks.push(tokio::spawn(collect(rx, start)));
    }
    let mut replies = Vec::new();
    for task in tasks {
        replies.push(task.await.unwrap());
    }
    replies
}

/// The requests one at a time through the pump: each decodes without company.
async fn batched_one_by_one(engine: &Arc<InferenceEngine>, requests: &[Request]) -> Vec<Reply> {
    let mut replies = Vec::new();
    for request in requests {
        replies.extend(batched(engine, std::slice::from_ref(request), Duration::ZERO).await);
    }
    replies
}

/// First index where two replies' tokens differ (or the shorter length, when
/// one is a prefix of the other), and the worst difference in chosen-token
/// log-probability before it.
fn compare(a: &Reply, b: &Reply) -> (Option<usize>, f32) {
    let n = a.tokens.len().min(b.tokens.len());
    let first = (0..n)
        .find(|&i| a.tokens[i] != b.tokens[i])
        .or_else(|| (a.tokens.len() != b.tokens.len()).then_some(n));
    let upto = first.unwrap_or(n);
    let worst = (0..upto.min(a.logprobs.len()).min(b.logprobs.len()))
        .map(|i| (a.logprobs[i] - b.logprobs[i]).abs())
        .fold(0.0f32, f32::max);
    (first, worst)
}

/// The replies are the same token for token, with the same finish reason and
/// log-probabilities no further apart than `tolerance`.
fn assert_same(label: &str, got: &Reply, want: &Reply, tolerance: f32) {
    let (first, worst) = compare(got, want);
    assert!(
        first.is_none(),
        "{label}: the replies differ at token {first:?} (lengths {} and {})\n  got: {:?}\n want: {:?}",
        got.tokens.len(),
        want.tokens.len(),
        got.tokens,
        want.tokens,
    );
    assert_eq!(got.finish, want.finish, "{label}: finish reason");
    assert!(
        !worst.is_nan() && worst <= tolerance,
        "{label}: log-probabilities differ by {worst}"
    );
    println!(
        "{label}: {} tokens identical, worst log-probability difference {worst:.3e}",
        got.tokens.len()
    );
}

/// Decoding every request on its own cache gives exactly what the
/// single-request path gives, through requests joining and leaving a pump
/// with fewer slots than requests, a stop token, seeded sampling, penalties
/// and a logit bias.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
async fn per_slot_decode_is_bit_identical_to_the_single_request_path() {
    let dir = checkpoint();
    let engine = engine(&dir, 3, Some(true));
    let mut requests = greedy_requests(&dir);
    requests.extend(sampled_requests(&dir));
    let mut want = alone(&engine, &requests).await;
    // A stop token taken from one of the replies, so a request ends on it.
    requests[2].1.extra_stop_token_ids = vec![want[2].tokens[10]];
    want[2] = alone(&engine, &requests[2..3]).await.remove(0);
    assert_eq!(want[2].finish, "stop");
    // A stop sequence of text from the middle of another reply.
    let tokenizer = pmetal_data::Tokenizer::from_model_dir(&dir).unwrap();
    let phrase = tokenizer.decode(&want[0].tokens[9..13]).unwrap();
    let mut with_sequence = requests[0].clone();
    with_sequence.1.stop_sequences = vec![phrase];
    want.push(
        alone(&engine, std::slice::from_ref(&with_sequence))
            .await
            .remove(0),
    );
    assert_eq!(want[12].finish, "stop", "the stop sequence matched");
    requests.push(with_sequence);

    let got = batched(&engine, &requests, Duration::from_millis(30)).await;
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_same(&format!("request {i}"), got, want, 0.0);
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A quantized or TurboQuant cache cannot share the fused buffer, so its
/// requests decode one forward each: through joins and leaves they still get,
/// bit for bit, what the single-request path gives them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
async fn compressed_caches_decode_per_slot_exactly() {
    let dir = checkpoint();
    let modes = [
        (
            "8-bit",
            CacheModeRequest {
                kv_quant: Some(8),
                ..CacheModeRequest::default()
            },
        ),
        (
            "turboquant 4/4",
            CacheModeRequest {
                kv_quant: Some(4),
                kv_turboquant: true,
                ..CacheModeRequest::default()
            },
        ),
    ];
    for (label, request) in modes {
        // Fused decode is asked for, and refused for these caches.
        let engine = engine_with_cache(&dir, 3, Some(false), Some(request));
        let mut requests = greedy_requests(&dir);
        requests.extend(sampled_requests(&dir).into_iter().take(3));
        let want = alone(&engine, &requests).await;
        let got = batched(&engine, &requests, Duration::from_millis(30)).await;
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_same(&format!("{label} request {i}"), got, want, 0.0);
        }
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A request that decodes alone in a fused pump gets exactly what the
/// single-request path gives it, seeded sampling, penalties and bias included.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
async fn a_lone_request_in_a_fused_pump_matches_the_single_request_path() {
    let dir = checkpoint();
    let engine = engine(&dir, 8, Some(false));
    for (what, requests) in [
        ("greedy", greedy_requests(&dir)),
        ("sampled", sampled_requests(&dir)),
    ] {
        let want = alone(&engine, &requests).await;
        let got = batched_one_by_one(&engine, &requests).await;
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_same(&format!("{what} {i}"), got, want, 0.0);
        }
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A fused batch with company is within bf16 rounding of the single-request
/// path: the same first token (the prefill is the same), log-probabilities
/// within the size of a bf16 step at these logits, and agreement token for
/// token until a greedy near-tie falls the other way, which the test reports.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
async fn fused_replies_track_the_single_request_path_within_bf16() {
    let dir = checkpoint();
    let engine = engine(&dir, 8, Some(false));
    let requests = greedy_requests(&dir);
    let want = alone(&engine, &requests).await;
    let got = batched(&engine, &requests, Duration::from_millis(30)).await;
    let mut agreeing = 0;
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        let (first, worst) = compare(got, want);
        println!(
            "request {i}: {}, worst log-probability difference {worst:.3}",
            match first {
                None => format!("all {} tokens identical", got.tokens.len()),
                Some(at) => format!("tokens differ from {at} of {}", want.tokens.len()),
            }
        );
        assert_eq!(got.tokens[0], want.tokens[0], "request {i}: first token");
        assert!(
            worst <= 0.3,
            "request {i}: log-probabilities differ by {worst}"
        );
        agreeing += usize::from(first.is_none());
    }
    // Most replies of a few dozen tokens agree entirely.
    assert!(
        agreeing * 2 >= requests.len(),
        "only {agreeing} replies agree"
    );
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A row's logits do not depend on the contents of the other rows of its
/// batch: with the number of rows fixed, the first row's decode step is bit
/// for bit the same beside rows of any other lengths. (The attention kernel
/// MLX picks depends on how many keys the batch reaches, so a row beside one
/// of 1100 keys or more is computed another way; this test reports that
/// boundary rather than pinning it.)
#[test]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
fn fused_rows_do_not_depend_on_the_contents_of_the_others() {
    use pmetal_cache::kv_cache::{FusedBatchKVCache, KVCache};
    use pmetal_runtime::compat::{Array, Dtype};

    let dir = checkpoint();
    let mut model = DynamicModel::load(&dir).unwrap();
    let base = prompts(&dir).remove(3);
    let prefill = |model: &mut DynamicModel, len: usize| -> KVCache {
        let mut tokens = Vec::new();
        while tokens.len() < len {
            tokens.extend_from_slice(&base);
        }
        tokens.truncate(len);
        let mut cache = model.create_cache(4096);
        let ids = Array::from_u32_slice(&tokens, &[1, len as i32]);
        model
            .forward_with_cache_last(&ids, None, Some(&mut cache))
            .unwrap()
            .eval();
        cache
    };
    let flat = |a: &Array| -> Vec<f32> {
        a.as_dtype(Dtype::Float32.as_i32())
            .as_slice::<f32>()
            .to_vec()
    };
    let target = prefill(&mut model, 40);
    let config = target.config().clone();
    let others: Vec<(usize, KVCache)> = [10usize, 40, 100, 400, 1100]
        .iter()
        .map(|&n| (n, prefill(&mut model, n)))
        .collect();

    // The first row's logits with rows of the given context lengths beside it.
    let mut first_row = |beside: &[usize]| -> Vec<f32> {
        let mut fused = FusedBatchKVCache::new(config.clone(), 16).unwrap();
        fused.admit(0).unwrap();
        fused.load_slot(0, &target).unwrap();
        for (i, n) in beside.iter().enumerate() {
            fused.admit(i + 1).unwrap();
            let (_, cache) = others.iter().find(|(len, _)| len == n).unwrap();
            fused.load_slot(i + 1, cache).unwrap();
        }
        let rows = 1 + beside.len();
        let ids = Array::from_i32_slice(&vec![1234; rows]).reshape(&[rows as i32, 1]);
        let active: Vec<usize> = (0..rows).collect();
        let out = flat(&model.forward_batched(&ids, &active, &mut fused).unwrap());
        out[..out.len() / rows].to_vec()
    };

    for rows in [2usize, 3, 4, 8] {
        let reference = first_row(&vec![40; rows - 1]);
        for lengths in [10usize, 100, 400] {
            let mut beside = vec![40; rows - 1];
            beside[rows - 2] = lengths;
            assert!(
                first_row(&beside) == reference,
                "with {rows} rows the first row differs beside {beside:?}"
            );
        }
        let reaching = first_row(&{
            let mut beside = vec![40; rows - 1];
            beside[0] = 1100;
            beside
        });
        println!(
            "{rows} rows, one reaching 1100 keys: the first row {}",
            if reaching == reference {
                "is unchanged"
            } else {
                "differs in the last bits (attention switches kernels at 1024 keys)"
            }
        );
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// Tokens per second and time to first token at 1, 4 and 16 concurrent
/// requests: one after another on the single-request path, through a pump
/// that decodes a request per forward, and through one that decodes a batch
/// per forward. Run alone on the machine.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "benchmark: requires PMETAL_BATCH_CHECKPOINT; run with --ignored on an idle machine"]
async fn throughput_by_concurrency() {
    let dir = checkpoint();
    let tokenizer = pmetal_data::Tokenizer::from_model_dir(&dir).unwrap();
    let new_tokens = 128usize;
    // Distinct prompts of about 100 tokens each.
    let prompt_for = |i: usize| -> Vec<u32> {
        let text = format!(
            "Request {i}. Summarize the history of the number {} and its role in mathematics, \
             music, and architecture, giving three examples from different centuries and \
             explaining why each one mattered to the people who used it at the time. \
             Begin your answer with the word number and keep it brief.",
            i * 7 + 3
        );
        tokenizer.encode(&text).unwrap()
    };
    let per_slot = engine(&dir, 16, Some(true));
    let fused = engine(&dir, 16, Some(false));

    // Warm up the kernels.
    for e in [&per_slot, &fused] {
        let warm = batched(e, &[(prompt_for(99), params(16))], Duration::ZERO).await;
        assert!(!warm[0].tokens.is_empty());
        let _ = batched(
            e,
            &(0..4)
                .map(|i| (prompt_for(90 + i), params(8)))
                .collect::<Vec<_>>(),
            Duration::ZERO,
        )
        .await;
    }

    println!("\nconcurrency | path        | tokens/s | mean TTFT ms | wall s");
    for concurrency in [1usize, 4, 16] {
        let requests: Vec<Request> = (0..concurrency)
            .map(|i| {
                let mut p = params(new_tokens);
                p.logprobs_top_n = None;
                (prompt_for(i), p)
            })
            .collect();

        // All at once on the single-request path: they run one after another
        // on the model thread.
        let begin = Instant::now();
        let mut handles = Vec::new();
        for (prompt, p) in &requests {
            let start = Instant::now();
            let rx = per_slot.generate_streaming(prompt, p.clone());
            handles.push(tokio::spawn(collect(rx, start)));
        }
        let mut replies = Vec::new();
        for h in handles {
            replies.push(h.await.unwrap());
        }
        report("single", concurrency, &replies, begin.elapsed());

        for (label, e) in [("per-slot", &per_slot), ("fused", &fused)] {
            let begin = Instant::now();
            let replies = batched(e, &requests, Duration::ZERO).await;
            report(label, concurrency, &replies, begin.elapsed());
        }
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

fn report(path: &str, concurrency: usize, replies: &[Reply], wall: Duration) {
    let tokens: usize = replies.iter().map(|r| r.tokens.len()).sum();
    let ttft: f64 = replies
        .iter()
        .filter_map(|r| r.first_token)
        .map(|d| d.as_secs_f64() * 1000.0)
        .sum::<f64>()
        / replies.len() as f64;
    println!(
        "{concurrency:>11} | {path:<11} | {:>8.1} | {ttft:>12.0} | {:>6.2}",
        tokens as f64 / wall.as_secs_f64(),
        wall.as_secs_f64()
    );
}

/// A lone row in the fused cache, step after step, against the serial
/// forward: logits bit for bit.
#[test]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
fn a_lone_fused_row_matches_the_serial_forward_step_by_step() {
    use pmetal_cache::kv_cache::FusedBatchKVCache;
    use pmetal_runtime::compat::{Array, Dtype};

    let dir = checkpoint();
    let mut model = DynamicModel::load(&dir).unwrap();
    let prompt = prompts(&dir).remove(3);
    let mut serial = model.create_cache(2048);
    let ids = Array::from_u32_slice(&prompt, &[1, prompt.len() as i32]);
    model
        .forward_with_cache_last(&ids, None, Some(&mut serial))
        .unwrap()
        .eval();
    let mut fused = FusedBatchKVCache::new(serial.config().clone(), 8).unwrap();
    fused.admit(0).unwrap();
    fused.load_slot(0, &serial).unwrap();
    let flat = |a: &Array| -> Vec<f32> {
        a.as_dtype(Dtype::Float32.as_i32())
            .as_slice::<f32>()
            .to_vec()
    };
    for step in 0..40 {
        let token = Array::from_i32_slice(&[1000 + step * 7]).reshape(&[1, 1]);
        let want = flat(
            &model
                .forward_with_cache_last(&token, None, Some(&mut serial))
                .unwrap(),
        );
        let got = flat(&model.forward_batched(&token, &[0], &mut fused).unwrap());
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(want == got, "step {step}: logits differ by {worst}");
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// Requests that share a long prefix reuse its K/V, and what they generate
/// is what a cold prefill gives, within bf16 rounding (the prefix's keys and
/// values were computed in another chunk shape).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
async fn prefix_hits_continue_as_a_cold_prefill_does() {
    let dir = checkpoint();
    let tokenizer = pmetal_data::Tokenizer::from_model_dir(&dir).unwrap();
    let system = "You are a careful assistant who answers questions about geography, history and \
        science in short, plain sentences. You never guess; when you do not know, you say so. \
        You always give the name of the thing asked about first and a reason second. \
        Questions come one at a time. ";
    let ask = |q: &str| {
        tokenizer
            .encode(&format!("{system}Question: {q} Answer:"))
            .unwrap()
    };
    let first = ask("What is the capital of Australia?");
    let second = ask("Why is the sea salty?");
    let shared = first
        .iter()
        .zip(&second)
        .take_while(|(a, b)| a == b)
        .count();
    assert!(shared > 50, "the prompts share {shared} tokens");

    for per_slot in [true, false] {
        let label = if per_slot { "per-slot" } else { "fused" };
        let engine = engine(&dir, 4, Some(per_slot));
        // The default prefix cache, which `engine` turned off.
        engine.set_prefix_cache_limits(16, 1 << 30);
        let request = |prompt: &Vec<u32>| -> Request { (prompt.clone(), params(32)) };

        // Cold: the second prompt with nothing cached.
        let cold = batched(&engine, &[request(&second)], Duration::ZERO).await;
        engine.set_prefix_cache_limits(0, 0);
        engine.set_prefix_cache_limits(16, 1 << 30);
        // Warm: the first prompt first, then the second beside its prefix.
        let _ = batched(&engine, &[request(&first)], Duration::ZERO).await;
        let hits_before = engine.prefix_cache_stats().2;
        let warm = batched(&engine, &[request(&second)], Duration::ZERO).await;
        let hits = engine.prefix_cache_stats().2 - hits_before;
        assert_eq!(
            hits, 1,
            "{label}: the second prompt found the first's prefix"
        );

        let (differ, worst) = compare(&warm[0], &cold[0]);
        println!(
            "{label}: warm vs cold: {} ({} shared tokens), worst log-probability difference {worst:.3}",
            match differ {
                None => "identical".to_string(),
                Some(at) => format!("tokens differ from {at}"),
            },
            shared
        );
        assert_eq!(warm[0].tokens[0], cold[0].tokens[0], "{label}: first token");
        assert!(worst <= 0.3, "{label}: log-probabilities differ by {worst}");
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A pump with nothing in flight holds no K/V: the allocator's active memory
/// after a round of requests (and one whose clients hang up half way) is the
/// model's alone, round after round.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT"]
async fn memory_returns_to_the_models_when_requests_finish_or_hang_up() {
    use pmetal_runtime::inline_array::get_active_memory;

    let dir = checkpoint();
    for per_slot in [true, false] {
        let engine = engine(&dir, 4, Some(per_slot));
        let requests = greedy_requests(&dir);
        let mut after = Vec::new();
        for _round in 0..4 {
            let _ = batched(&engine, &requests, Duration::ZERO).await;
            // Clients that read a few tokens and leave.
            for (prompt, p) in requests.iter().take(3) {
                let mut rx = engine.generate_batched(prompt, p.clone()).unwrap();
                for _ in 0..3 {
                    let _ = rx.recv().await;
                }
                drop(rx);
            }
            // The pump notices the hang-ups on its next steps.
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert_eq!(engine.continuous_batching_depth(), (0, 0));
            after.push(get_active_memory());
        }
        let growth = after[3].saturating_sub(after[1]);
        println!(
            "{}: active memory after each round: {:?} MiB",
            if per_slot { "per-slot" } else { "fused" },
            after.iter().map(|b| b >> 20).collect::<Vec<_>>()
        );
        assert!(
            growth < (4 << 20),
            "active memory grew by {} KiB over two rounds",
            growth >> 10
        );
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

fn hybrid_checkpoint() -> PathBuf {
    std::env::var_os("PMETAL_BATCH_HYBRID_CHECKPOINT")
        .map(PathBuf::from)
        .expect("PMETAL_BATCH_HYBRID_CHECKPOINT must be set")
}

/// A hybrid model (recurrent layers beside attention) in a batch: each
/// request has state of its own, and gets bit for bit what the single-request
/// path gives it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_HYBRID_CHECKPOINT"]
async fn hybrid_requests_in_a_batch_match_the_single_request_path() {
    let dir = hybrid_checkpoint();
    let engine = engine(&dir, 3, Some(false));
    let mut requests = greedy_requests(&dir);
    requests.extend(sampled_requests(&dir).into_iter().take(3));
    let want = alone(&engine, &requests).await;
    let got = batched(&engine, &requests, Duration::from_millis(30)).await;
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_same(&format!("hybrid request {i}"), got, want, 0.0);
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// Short unscored greedy requests exercise the grouped recurrent path.
/// Scored requests in the exact test above must remain serial.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_HYBRID_CHECKPOINT and PMETAL_BATCH_GDN=1"]
async fn hybrid_grouped_greedy_first_steps() {
    assert_eq!(std::env::var("PMETAL_BATCH_GDN").as_deref(), Ok("1"));
    let dir = hybrid_checkpoint();
    let engine = engine(&dir, 3, Some(false));
    let mut requests = greedy_requests(&dir);
    for (_, params) in &mut requests {
        params.logprobs_top_n = None;
        params.max_tokens = 4;
    }
    let want = alone(&engine, &requests).await;
    let got = batched(&engine, &requests, Duration::ZERO).await;
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(&want) {
        assert_eq!(got.tokens, want.tokens);
        assert_eq!(got.finish, want.finish);
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// A hybrid chat's next turn repeats the conversation so far: the pump
/// restores the recurrent state the earlier prompt left and the KV beside it,
/// runs only the new turn, and replies as a cold prefill would, within bf16
/// rounding.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_HYBRID_CHECKPOINT"]
async fn a_hybrid_conversation_reuses_the_state_its_earlier_prompt_left() {
    let dir = hybrid_checkpoint();
    let tokenizer = pmetal_data::Tokenizer::from_model_dir(&dir).unwrap();
    let turn_one = tokenizer
        .encode(
            "You are a careful assistant who answers questions about geography, history and \
             science in short, plain sentences. Question: What is the capital of Australia? \
             Answer: Canberra is the capital of Australia.",
        )
        .unwrap();
    let mut turn_two = turn_one.clone();
    turn_two.extend(
        tokenizer
            .encode(" Question: Why is the sea salty? Answer:")
            .unwrap(),
    );

    let engine = engine(&dir, 4, Some(false));
    engine.set_prefix_cache_limits(16, 1 << 30);
    let request = |prompt: &Vec<u32>| -> Request { (prompt.clone(), params(32)) };

    let cold = batched(&engine, &[request(&turn_two)], Duration::ZERO).await;
    engine.set_prefix_cache_limits(0, 0);
    engine.set_prefix_cache_limits(16, 1 << 30);
    let _ = batched(&engine, &[request(&turn_one)], Duration::ZERO).await;
    let hits_before = engine.prefix_cache_stats().2;
    let warm = batched(&engine, &[request(&turn_two)], Duration::ZERO).await;
    assert_eq!(
        engine.prefix_cache_stats().2 - hits_before,
        1,
        "the second turn found the first prompt's state"
    );
    let (differ, worst) = compare(&warm[0], &cold[0]);
    println!(
        "hybrid warm vs cold: {} ({} shared tokens), worst log-probability difference {worst:.3}",
        match differ {
            None => "identical".to_string(),
            Some(at) => format!("tokens differ from {at}"),
        },
        turn_one.len()
    );
    assert_eq!(warm[0].tokens[0], cold[0].tokens[0], "first token");
    assert!(worst <= 0.3, "log-probabilities differ by {worst}");
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// The fastest of 40 steps of the fused forward by number of rows, with 128
/// tokens of context in each (the matmul kernel MLX picks depends on the
/// number of rows, and with it the cost of a row), beside the serial step for
/// one row. Run alone on the machine.
#[test]
#[ignore = "diagnostic: requires PMETAL_BATCH_CHECKPOINT; run with --ignored on an idle machine"]
fn fused_step_cost_by_rows() {
    use pmetal_cache::kv_cache::FusedBatchKVCache;
    use pmetal_runtime::compat::Array;

    let dir = checkpoint();
    let mut model = DynamicModel::load(&dir).unwrap();
    let base = prompts(&dir).remove(3);
    let mut tokens = Vec::new();
    while tokens.len() < 128 {
        tokens.extend_from_slice(&base);
    }
    tokens.truncate(128);
    let mut cache = model.create_cache(2048);
    let ids = Array::from_u32_slice(&tokens, &[1, 128]);
    model
        .forward_with_cache_last(&ids, None, Some(&mut cache))
        .unwrap()
        .eval();
    let config = cache.config().clone();

    let token = Array::from_i32_slice(&[1234]).reshape(&[1, 1]);
    let mut serial = cache.fork();
    let mut best = f64::MAX;
    for _ in 0..40 {
        let out = model
            .forward_with_cache_last(&token, None, Some(&mut serial))
            .unwrap();
        let t = Instant::now();
        out.eval();
        best = best.min(t.elapsed().as_secs_f64() * 1000.0);
    }
    println!("rows | step ms | tokens/s");
    println!("serial 1 | {best:.2} | {:.0}", 1000.0 / best);
    for n in [1usize, 2, 3, 4, 6, 8, 10, 12, 14, 16, 24, 32] {
        let mut fused = FusedBatchKVCache::new(config.clone(), 32).unwrap();
        for row in 0..n {
            fused.admit(row).unwrap();
            fused.load_slot(row, &cache).unwrap();
        }
        let ids = Array::from_i32_slice(&vec![1234; n]).reshape(&[n as i32, 1]);
        let active: Vec<usize> = (0..n).collect();
        let mut best = f64::MAX;
        for _ in 0..40 {
            let out = model.forward_batched(&ids, &active, &mut fused).unwrap();
            let t = Instant::now();
            out.eval();
            best = best.min(t.elapsed().as_secs_f64() * 1000.0);
        }
        println!("{n:>4} | {best:.2} | {:.0}", n as f64 * 1000.0 / best);
    }
    pmetal_runtime::check_unobserved_error().unwrap();
}

/// Exercise real TCP disconnects, queue admission, and reuse of a fused row
/// while its neighbour continues decoding. Use a one-entry RAM cache so
/// that an unrelated prompt deterministically evicts the previous prefix.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires PMETAL_BATCH_CHECKPOINT pointing to mlx-community/Qwen3-0.6B-4bit"]
async fn packed_qwen3_http_prefix_eviction_and_disconnect() {
    use pmetal_models::dispatcher::DynamicModelLoadOptions;
    use serde_json::{Value, json};
    use tokio::time::{sleep, timeout};

    let dir = checkpoint();
    let load = dir.clone();
    let engine = InferenceEngine::new_with_backend(
        move || {
            Ok(DynamicModel::load_with_options(
                &load,
                DynamicModelLoadOptions {
                    keep_quantized: true,
                    ..Default::default()
                },
            )?)
        },
        pmetal_data::Tokenizer::from_model_dir(&dir).unwrap(),
        "qwen3".into(),
        &dir,
        2048,
        false,
        4096,
    )
    .unwrap();
    engine.set_prefix_cache_limits(1, 16 << 20);
    engine
        .enable_continuous_batching_auto(BatcherConfig {
            max_slots: 2,
            per_slot_decode: false,
            ..Default::default()
        })
        .unwrap();
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let mut config = pmetal_serve::ServeConfig::default();
    config.port = addr.port();
    config.max_concurrent = 4;
    let router = pmetal_serve::server::build_router_with(engine, &config);
    let base = format!("http://{addr}/v1");
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap();
    let complete = |ids: Vec<u32>| {
        let req = client.post(format!("{base}/completions")).json(&json!({
            "model":"qwen3", "prompt":ids, "temperature":0, "max_tokens":24, "logprobs":1
        }));
        async move {
            let response = req.send().await.unwrap();
            let status = response.status();
            let body = response.json::<Value>().await.unwrap();
            assert!(status.is_success(), "{body}");
            body
        }
    };
    let cached = |reply: &Value| {
        reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    let prompt = vec![1, 2, 3, 4];
    let cold = complete(prompt.clone()).await;
    assert_eq!(cached(&cold), 0);
    let hit = complete(prompt.clone()).await;
    assert_eq!(cached(&hit), 3);
    assert_eq!(cold["usage"]["completion_tokens"], 24);
    assert_eq!(hit["choices"][0]["text"], cold["choices"][0]["text"]);
    let extended = complete(vec![1, 2, 3, 4, 5, 6]).await;
    assert_eq!(cached(&extended), 4);

    let wait_depth = |active, queued| {
        let client = client.clone();
        let url = format!("{base}/metrics");
        async move {
            timeout(Duration::from_secs(10), async {
                loop {
                    let metrics = client
                        .get(&url)
                        .send()
                        .await
                        .unwrap()
                        .error_for_status()
                        .unwrap()
                        .json::<Value>()
                        .await
                        .unwrap();
                    let batch = &metrics["continuous_batching"];
                    if batch["active_slots"] == active && batch["queued_requests"] == queued {
                        return;
                    }
                    sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("batch depth did not converge");
        }
    };
    let mut streams = Vec::new();
    for id in [21, 37] {
        let mut response = client
            .post(format!("{base}/completions"))
            .json(&json!({
                "model":"qwen3", "prompt":[id,13,8,5,3,2,1], "temperature":0,
                "max_tokens":1500, "stream":true, "logit_bias":{"64":100}
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert!(response.chunk().await.unwrap().is_some());
        streams.push(response);
    }
    let queued = tokio::spawn(complete(prompt.clone()));
    wait_depth(2usize, 1usize).await;
    drop(streams.remove(0));
    let resumed = queued.await.unwrap();
    wait_depth(1, 0).await;
    assert_eq!(
        cached(&resumed),
        0,
        "unrelated streams should evict the prefix"
    );
    assert_eq!(resumed["choices"], cold["choices"]);
    drop(streams);
    wait_depth(0, 0).await;
    let retry = complete(prompt).await;
    assert_eq!(cached(&retry), 3);
    assert_eq!(retry["choices"], hit["choices"]);
    server.abort();
    pmetal_runtime::check_unobserved_error().unwrap();
}
