use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::InlineArray;
pub use crate::logits_processor::{AllowedTokens, LogitBias, LogitsProcessor};

static COMPILED_DECODE: OnceLock<AtomicBool> = OnceLock::new();

fn compiled_decode_flag() -> &'static AtomicBool {
    COMPILED_DECODE.get_or_init(|| {
        AtomicBool::new(std::env::var_os("PMETAL_DISABLE_COMPILED_DECODE").is_none())
    })
}

/// Whether the native engines take their compiled single-token attention
/// graphs: on unless `PMETAL_DISABLE_COMPILED_DECODE` is set or
/// [`set_compiled_decode`] turned them off. Off, every step runs the per-op
/// path the graph replaces, which is how the parity tests and decode
/// benchmarks compare the two.
pub fn compiled_decode_enabled() -> bool {
    compiled_decode_flag().load(Ordering::Relaxed)
}

/// Turn the compiled single-token attention graphs on or off, process-wide.
/// See [`compiled_decode_enabled`].
pub fn set_compiled_decode(enabled: bool) {
    compiled_decode_flag().store(enabled, Ordering::Relaxed);
}

fn trace_decode_graph_enabled() -> bool {
    crate::env_flag::env_flag!("PMETAL_TRACE_DECODE_GRAPH")
}

fn trace_decode_graph(tag: &str, step: usize, logits: &InlineArray, sampled: &InlineArray) {
    let should_log = step < 2 || (step + 1) % 16 == 0;
    if !trace_decode_graph_enabled() || !should_log {
        return;
    }

    tracing::debug!(
        "[{tag}] decode_graph step={step} logits_descs={} sampled_descs={} logits_shape={:?}",
        crate::inline_array::graph_desc_count(logits),
        crate::inline_array::graph_desc_count(sampled),
        logits.shape()
    );
}

#[derive(Debug, Clone, Copy)]
pub struct BenchmarkTrial {
    pub prompt_secs: f64,
    pub generation_secs: f64,
    pub peak_memory_bytes: usize,
}

/// Per-token decode performance metrics returned from generation loops.
#[derive(Debug, Clone, Copy)]
pub struct DecodeMetrics {
    /// Tokens per second (excludes warmup steps).
    pub tok_per_sec: f64,
    /// Average milliseconds per decode step.
    pub avg_step_ms: f64,
    /// Median (p50) milliseconds per decode step.
    pub p50_step_ms: f64,
    /// Number of decode steps measured (excluding warmup).
    pub measured_steps: usize,
}

impl DecodeMetrics {
    /// The metrics of a decode whose steps took `step_times`, in the order
    /// they ran. The first step is the warm-up (it also takes up the
    /// prefill's fall-out and the first kernels' compilation) and is left
    /// out, whatever its time; `None` unless a step follows it.
    pub fn from_step_times(step_times: &[std::time::Duration]) -> Option<Self> {
        let measured = step_times.get(1..).filter(|steps| !steps.is_empty())?;
        let total: std::time::Duration = measured.iter().sum();
        let mut sorted = measured.to_vec();
        sorted.sort_unstable();
        let ms = |t: std::time::Duration| t.as_secs_f64() * 1000.0;
        Some(Self {
            tok_per_sec: if total.is_zero() {
                0.0
            } else {
                measured.len() as f64 / total.as_secs_f64()
            },
            avg_step_ms: ms(total) / measured.len() as f64,
            p50_step_ms: ms(sorted[sorted.len() / 2]),
            measured_steps: measured.len(),
        })
    }
}

/// The decode rate of a generation of `tokens` tokens whose first and last
/// came `first_to_last` apart, in tokens per second: n tokens span n - 1
/// intervals, so `(n - 1) / first_to_last` (the inverse of the time per
/// output token vLLM and llama.cpp report). `None` below two tokens, or when
/// no time passed between them.
pub fn decode_rate(tokens: usize, first_to_last: std::time::Duration) -> Option<f64> {
    (tokens >= 2 && !first_to_last.is_zero())
        .then(|| (tokens - 1) as f64 / first_to_last.as_secs_f64())
}

/// Convert token ids (a prompt, or tokens to feed or verify) to the `[1, T]`
/// int32 input bridge-backed forward passes take.
pub fn prompt_tokens_to_input(input_ids: &[u32]) -> InlineArray {
    let ids_i32: Vec<i32> = input_ids.iter().map(|&t| t as i32).collect();
    InlineArray::from_i32_slice_shaped(&ids_i32, &[1, ids_i32.len() as i32])
}

/// Extract the last sequence-position logits from a `[B, T, vocab]` tensor:
/// `[B, vocab]`.
pub fn last_token_logits(logits: &InlineArray) -> InlineArray {
    let b = logits.dim(0);
    let t = logits.dim(1);
    let vocab = logits.dim(2);
    logits
        .slice(&[0, t - 1, 0], &[b, t, vocab])
        .reshape(&[b, vocab])
}

/// The last sequence position of a `[B, T, D]` tensor (hidden states),
/// keeping the sequence axis: `[B, 1, D]`.
pub fn last_token_hidden(values: &InlineArray) -> InlineArray {
    let b = values.dim(0);
    let t = values.dim(1);
    let d = values.dim(2);
    values.slice(&[0, t - 1, 0], &[b, t, d])
}

/// The greedy token of `[1, vocab]` (or `[vocab]`) logits, read back to the
/// host.
pub fn greedy_token(logits: &InlineArray) -> u32 {
    logits.argmax(-1).item::<u32>()
}

/// Top-`k` `(token_id, logit)` pairs from `[1, vocab]` or `[vocab]` logits,
/// sorted descending by logit value (ties broken by ascending token id).
///
/// Upcasts to float32 before gathering on the device so only `k` pairs cross
/// back to the host. Returns an empty vec when `k == 0` or the vocabulary is
/// empty.
pub fn top_k_logits(logits: &InlineArray, k: usize) -> Vec<(u32, f32)> {
    let vocab = logits.shape().last().copied().unwrap_or(0).max(0) as usize;
    let k = k.min(vocab);
    if k == 0 {
        return Vec::new();
    }
    let row = logits.reshape(&[1, vocab as i32]);
    let f32_dtype = crate::compat::Dtype::Float32.as_i32();
    let row_f32 = if row.dtype_raw() == f32_dtype {
        row
    } else {
        row.as_dtype(f32_dtype)
    };
    let kth = (vocab - k) as i32;
    let ids = row_f32
        .argpartition(kth, -1)
        .slice(&[0, kth], &[1, vocab as i32]);
    let values = row_f32.take_along_axis(&ids, -1);
    ids.eval();
    values.eval();
    let mut pairs: Vec<(u32, f32)> = ids
        .as_slice::<u32>()
        .iter()
        .copied()
        .zip(values.as_slice::<f32>().iter().copied())
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    pairs
}

/// Top-`k` `(token_id, logit)` pairs from host-resident float32 logits,
/// sorted descending by logit value (ties broken by ascending token id).
pub fn top_k_logits_host(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k, cmp);
        pairs.truncate(k);
    }
    pairs.sort_by(cmp);
    pairs
}

struct FirstStepLogitsCapture {
    top_k: usize,
    captured: Option<Vec<(u32, f32)>>,
}

thread_local! {
    static FIRST_STEP_LOGITS: std::cell::RefCell<Option<FirstStepLogitsCapture>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` while capturing the top-`top_k` raw `(token_id, logit)` pairs from
/// the first generation step sampled on this thread (before penalties,
/// logit bias, or temperature).
///
/// When `top_k == 0`, runs `f` with no capture overhead and returns `None`.
pub fn capture_first_step_logits<R>(
    top_k: usize,
    f: impl FnOnce() -> R,
) -> (R, Option<Vec<(u32, f32)>>) {
    if top_k == 0 {
        return (f(), None);
    }
    struct Guard(Option<FirstStepLogitsCapture>);
    impl Drop for Guard {
        fn drop(&mut self) {
            FIRST_STEP_LOGITS.with(|slot| {
                *slot.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = FIRST_STEP_LOGITS.with(|slot| {
        slot.borrow_mut().replace(FirstStepLogitsCapture {
            top_k,
            captured: None,
        })
    });
    let mut guard = Guard(prev);
    let result = f();
    let captured = FIRST_STEP_LOGITS.with(|slot| {
        let prev = guard.0.take();
        let current = std::mem::replace(&mut *slot.borrow_mut(), prev);
        current.and_then(|c| c.captured)
    });
    std::mem::forget(guard);
    (result, captured)
}

/// If a [`capture_first_step_logits`] scope is active on this thread, return
/// its requested `top_k` so worker-thread engines (such as ANE) can mirror it.
pub fn active_first_step_logits_top_k() -> Option<usize> {
    FIRST_STEP_LOGITS.with(|slot| slot.borrow().as_ref().map(|c| c.top_k))
}

/// Record host-resident first-step logits into an active
/// [`capture_first_step_logits`] scope, if one is active and not yet filled.
pub fn record_first_step_logits_host(logits: &[f32]) {
    let top_k = FIRST_STEP_LOGITS.with(|slot| {
        let borrow = slot.borrow();
        let cap = borrow.as_ref()?;
        cap.captured.is_none().then_some(cap.top_k)
    });
    if let Some(k) = top_k {
        let pairs = top_k_logits_host(logits, k);
        FIRST_STEP_LOGITS.with(|slot| {
            if let Some(cap) = slot.borrow_mut().as_mut()
                && cap.captured.is_none()
            {
                cap.captured = Some(pairs);
            }
        });
    }
}

fn maybe_capture_first_step_logits(logits_2d: &InlineArray) {
    let top_k = FIRST_STEP_LOGITS.with(|slot| {
        let borrow = slot.borrow();
        let cap = borrow.as_ref()?;
        cap.captured.is_none().then_some(cap.top_k)
    });
    if let Some(k) = top_k {
        let pairs = top_k_logits(logits_2d, k);
        FIRST_STEP_LOGITS.with(|slot| {
            if let Some(cap) = slot.borrow_mut().as_mut()
                && cap.captured.is_none()
            {
                cap.captured = Some(pairs);
            }
        });
    }
}

/// Create an f32 scalar cast to a specific MLX dtype.
///
/// Any scalar introduced into a decode graph must match the surrounding tensor
/// dtype unless the reference MLX path intentionally keeps it in float32.
#[inline(always)]
pub fn scalar_f32_dtype(value: f32, dtype: i32) -> InlineArray {
    InlineArray::from_f32(value).as_dtype(dtype)
}

/// Create an f32 scalar that matches the dtype of an existing tensor.
#[inline(always)]
pub fn scalar_f32_like(value: f32, like: &InlineArray) -> InlineArray {
    scalar_f32_dtype(value, like.dtype_raw())
}

/// Sampling parameters for the bridge decode loop.
///
/// Includes the full filter pipeline: temperature, top-k,
/// top-p (nucleus), and min-p, plus repetition / frequency / presence
/// penalties. Defaults are no-ops for every filter so callers that only
/// care about temperature can use [`SamplingParams::new`] and ignore the
/// rest. [`filtered_log_probs`] applies the filters, after the temperature.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// Temperature; at or below 0, greedy decoding.
    pub temperature: f32,
    /// Top-K filter. `0` disables. Keeps the tokens at least as likely as
    /// the `k`-th most likely.
    pub top_k: usize,
    /// Top-P (nucleus) filter. `1.0` (or `0.0`) disables. Keeps the most
    /// likely tokens whose probabilities sum to at least `p`.
    pub top_p: f32,
    /// Min-P filter. `0.0` disables. Drops tokens with probability less
    /// than `min_p * top_token_probability`.
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Seed of the sampled draws: with one, the `n`-th sampled token is
    /// drawn with [`draw_key`]`(seed, n)`, so the same seed, prompt and
    /// model give the same tokens. `None` draws from the thread's MLX key.
    pub seed: Option<u64>,
    /// `(token, bias)` pairs added to the logits before sampling, after the
    /// penalties ([`LogitBias`]). Empty
    /// for none.
    pub logit_bias: Vec<(u32, f32)>,
}

impl SamplingParams {
    pub fn new(temperature: f32) -> Self {
        Self {
            temperature,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            logit_bias: Vec::new(),
        }
    }

    /// The key for the `draw`-th sampled token, if these params are seeded.
    pub fn draw_key(&self, draw: u64) -> Option<InlineArray> {
        self.seed.map(|seed| draw_key(seed, draw))
    }

    /// Whether any penalty is active (requires token counting).
    pub fn has_penalties(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
    }

    /// Whether any logit filter (top-k, top-p, min-p) is active.
    pub fn has_filters(&self) -> bool {
        self.top_k > 0 || (self.top_p < 1.0 && self.top_p > 0.0) || self.min_p > 0.0
    }
}

/// The log-probabilities a sampled token is drawn from: `[B, vocab]` logits
/// in f32, scaled by the temperature, as log-probabilities, then filtered by
/// top-k, top-p and min-p, in that order. That is the order and the
/// semantics of transformers' sampling warpers (`TemperatureLogitsWarper`,
/// `TopKLogitsWarper`, `TopPLogitsWarper`, `MinPLogitsWarper`, each keeping
/// at least one token), so each filter reads the distribution the ones
/// before it left:
///
/// - top-k keeps the tokens at least as likely as the `k`-th most likely
///   (all of them on a tie);
/// - top-p keeps the most likely tokens whose probabilities, renormalized
///   after top-k, sum to at least `p`: it drops the least likely tokens
///   while their total stays at most `1 - p`, and on a tie at the cut keeps
///   every token as likely as the least likely one it keeps;
/// - min-p keeps the tokens at least `min_p` times as likely as the most
///   likely one.
///
/// A dropped token's log-probability is `-inf`; the rest are the tempered
/// distribution's, not renormalized over what is kept, which a categorical
/// draw doesn't need (a caller wanting probabilities subtracts their
/// `logsumexp`). A `temperature` at or below 0 is taken as 1; greedy
/// decoding doesn't come here ([`sample_token`]).
///
/// Every sampler in the workspace draws from this, through
/// [`DecodeSampler`]: the native engines, the dynamic models, the serving
/// engine, and the speculative decoders, which verify against the
/// distribution [`DecodeSampler::log_probs`] reports.
pub fn filtered_log_probs(logits_2d: &InlineArray, params: &SamplingParams) -> InlineArray {
    let mut scores = logits_2d.as_dtype(crate::compat::Dtype::Float32.as_i32());
    if params.temperature.is_finite() && params.temperature > 0.0 && params.temperature != 1.0 {
        scores = scores.multiply(&InlineArray::from_f32(1.0 / params.temperature));
    }
    let mut log_probs = scores.subtract(&scores.logsumexp(-1, true));
    if !params.has_filters() {
        return log_probs;
    }
    let neg_inf = InlineArray::from_f32(f32::NEG_INFINITY);
    let vocab = log_probs.dim(-1);
    if params.top_k > 0 && (params.top_k as i32) < vocab {
        // The k-th largest value: the smallest of the top k.
        let kth = log_probs.topk(params.top_k as i32, -1).min_axis(-1, true);
        log_probs = log_probs.less(&kth).where_cond(&neg_inf, &log_probs);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        // Ascending, the dropped tokens are a prefix: those whose running
        // total of probability (renormalized over what top-k kept) is at
        // most 1 - p, short of the last, most likely, token.
        let order = log_probs.argsort(-1);
        let sorted = log_probs.take_along_axis(&order, -1);
        let renormalized = sorted.subtract(&sorted.logsumexp(-1, true));
        let below = renormalized
            .exp()
            .cumsum(-1)
            .less_equal(&InlineArray::from_f32(1.0 - params.top_p));
        let dropped = below
            .as_dtype(crate::compat::Dtype::Int32.as_i32())
            .sum_axes(&[-1], true)
            .minimum(&InlineArray::from_i32(vocab - 1));
        let cut = sorted.take_along_axis(&dropped, -1);
        log_probs = log_probs.less(&cut).where_cond(&neg_inf, &log_probs);
    }
    if params.min_p > 0.0 && params.min_p <= 1.0 {
        // p < min_p * p_max, in log space, where renormalizing cancels.
        let floor = log_probs
            .max_axis(-1, true)
            .add(&InlineArray::from_f32(params.min_p.ln()));
        log_probs = log_probs.less(&floor).where_cond(&neg_inf, &log_probs);
    }
    log_probs
}

/// The repetition penalty applied to the logits of tokens already in the
/// sequence: a positive logit is divided by `penalty`, a negative one
/// multiplied by it, so a penalty above 1 makes every repeat less likely
/// (CTRL, Keskar et al., arXiv 1909.05858; transformers'
/// `RepetitionPenaltyLogitsProcessor`).
pub fn repetition_penalized(logits: &InlineArray, penalty: f32) -> InlineArray {
    if !penalty.is_finite() || penalty <= 0.0 || penalty == 1.0 {
        return logits.clone();
    }
    let penalty = scalar_f32_like(penalty, logits);
    let zero = scalar_f32_like(0.0, logits);
    logits
        .less(&zero)
        .where_cond(&logits.multiply(&penalty), &logits.divide(&penalty))
}

/// How many `PenaltyHistory::record` scatter updates accumulate before we
/// evaluate and detach `counts`, keeping the lazy graph O(1)-bounded across
/// long generations without full-vocab scans.
const PENALTY_DETACH_INTERVAL: usize = 64;

/// The repetition, frequency and presence penalties of one generation, with
/// the token history they read kept on the GPU.
///
/// The repetition penalty covers every token in the sequence, prompt
/// included, as transformers' `RepetitionPenaltyLogitsProcessor` does for a
/// decoder-only model; the frequency and presence penalties (OpenAI's
/// `logit -= frequency * count + presence * (count > 0)`) count the
/// generated tokens only. Repetition is applied first, as the samplers of
/// `pmetal-models` do.
///
/// [`record`](Self::record) folds a sampled token in via a 1-element
/// scatter-add without reading it back or scanning the full vocabulary, so a
/// pipelined decode loop keeps its next step queued behind the sample and
/// every step still sees every token before it.
///
/// A clone shares the history's arrays and records on its own, so a
/// speculative decoder can follow its drafts on a clone and keep only the
/// tokens it accepts in the original.
#[derive(Clone)]
pub struct DecodePenalties {
    repetition: f32,
    frequency: f32,
    presence: f32,
    /// The prompt, until the first logits give the vocabulary size.
    prompt: Vec<u32>,
    /// Host-known generated tokens recorded before the first logits.
    pending_ids: Vec<u32>,
    /// Device-side tokens recorded before the first logits.
    pending: Vec<InlineArray>,
    history: Option<PenaltyHistory>,
}

/// Compact token history backing [`DecodePenalties`].
///
/// Instead of broadcasting `[1, vocab]` comparisons/ORs/adds on every token,
/// generated token counts live in a 1D `[vocab + 1]` float32 table updated by
/// a single-element `scatter_add` (index `vocab` is a sentinel sink for
/// out-of-range token IDs), while `prompt_seen` is built once and never
/// mutated.
#[derive(Clone)]
struct PenaltyHistory {
    vocab: i32,
    /// Immutable `[1, vocab]` bool mask of in-range prompt tokens, or `None`
    /// when no prompt token falls inside `0..vocab`.
    prompt_seen: Option<InlineArray>,
    /// 1D `[vocab + 1]` float32 counts of generated tokens (`counts[vocab]`
    /// absorbs out-of-range IDs).
    counts: InlineArray,
    zero_i32: InlineArray,
    vocab_i32: InlineArray,
    one_update: InlineArray,
    updates_since_detach: usize,
}

impl DecodePenalties {
    /// The penalties of a generation from `prompt`, or `None` when none is
    /// active (a repetition penalty of 1, frequency and presence 0).
    pub fn new(repetition: f32, frequency: f32, presence: f32, prompt: &[u32]) -> Option<Self> {
        let repetition = if repetition.is_finite() && repetition > 0.0 {
            repetition
        } else {
            1.0
        };
        let frequency = if frequency.is_finite() {
            frequency
        } else {
            0.0
        };
        let presence = if presence.is_finite() { presence } else { 0.0 };
        (repetition != 1.0 || frequency != 0.0 || presence != 0.0).then(|| Self {
            repetition,
            frequency,
            presence,
            prompt: prompt.to_vec(),
            pending_ids: Vec::new(),
            pending: Vec::new(),
            history: None,
        })
    }

    fn history(&mut self, vocab: i32) -> &mut PenaltyHistory {
        let prompt = &mut self.prompt;
        let pending_ids = &mut self.pending_ids;
        let pending = &mut self.pending;
        self.history.get_or_insert_with(|| {
            let vocab = vocab.max(0);
            let vocab_usize = vocab as usize;
            // Tokens past the logits' vocabulary have no logit to penalize.
            let mut prompt_mask = vec![0.0f32; vocab_usize];
            let mut any_prompt_in_range = false;
            for &token in prompt.iter() {
                if let Some(slot) = prompt_mask.get_mut(token as usize) {
                    *slot = 1.0;
                    any_prompt_in_range = true;
                }
            }
            prompt.clear();

            // Extra sentinel element at index `vocab` absorbs out-of-range
            // device-side token IDs without requiring a host readback.
            let mut init_counts = vec![0.0f32; vocab_usize + 1];
            for token in pending_ids.drain(..) {
                if let Some(slot) = init_counts.get_mut(token as usize) {
                    *slot += 1.0;
                }
            }

            let zero_f32 = InlineArray::from_f32(0.0);
            let prompt_seen = any_prompt_in_range
                .then(|| InlineArray::from_f32_slice(&prompt_mask, &[1, vocab]).greater(&zero_f32));

            let mut hist = PenaltyHistory {
                vocab,
                prompt_seen,
                counts: InlineArray::from_f32_slice(&init_counts, &[vocab + 1]),
                zero_i32: InlineArray::from_i32(0),
                vocab_i32: InlineArray::from_i32(vocab),
                one_update: InlineArray::from_f32_slice(&[1.0], &[1, 1]),
                updates_since_detach: 0,
            };
            for token in std::mem::take(pending) {
                hist.record(&token);
            }
            hist
        })
    }

    /// `[1, vocab]` logits with the penalties applied, in f32.
    pub fn apply(&mut self, logits_2d: &InlineArray) -> InlineArray {
        let (repetition, frequency, presence) = (self.repetition, self.frequency, self.presence);
        let logits = logits_2d.as_dtype(crate::compat::Dtype::Float32.as_i32());
        let history = self.history(logits.dim(-1));
        let counts = history.counts_row();
        let zero = InlineArray::from_f32(0.0);
        let generated = if repetition != 1.0 || presence != 0.0 {
            Some(counts.greater(&zero))
        } else {
            None
        };

        let mut out = logits;
        if repetition != 1.0
            && let Some(generated_mask) = generated.as_ref()
        {
            let seen = match history.prompt_seen.as_ref() {
                Some(prompt_seen) => prompt_seen.logical_or(generated_mask),
                None => generated_mask.clone(),
            };
            out = seen.where_cond(&repetition_penalized(&out, repetition), &out);
        }
        if frequency != 0.0 || presence != 0.0 {
            let mut penalty: Option<InlineArray> = None;
            if frequency != 0.0 {
                penalty = Some(counts.multiply(&InlineArray::from_f32(frequency)));
            }
            if presence != 0.0
                && let Some(generated_mask) = generated.as_ref()
            {
                let pres_term = generated_mask
                    .as_dtype(crate::compat::Dtype::Float32.as_i32())
                    .multiply(&InlineArray::from_f32(presence));
                penalty = Some(match penalty {
                    Some(freq_term) => freq_term.add(&pres_term),
                    None => pres_term,
                });
            }
            if let Some(penalty) = penalty {
                out = out.subtract(&penalty);
            }
        }
        out
    }

    /// Add a generated token (a one-element array, read lazily) to the
    /// history.
    pub fn record(&mut self, token: &InlineArray) {
        match self.history.as_mut() {
            Some(history) => history.record(token),
            None => self.pending.push(token.clone()),
        }
    }

    /// [`record`](Self::record) a token the host already holds.
    pub fn record_id(&mut self, token: u32) {
        match self.history.as_mut() {
            Some(history) => history.record_id(token),
            None => self.pending_ids.push(token),
        }
    }
}

impl PenaltyHistory {
    fn counts_row(&self) -> InlineArray {
        self.counts
            .slice(&[0], &[self.vocab])
            .reshape(&[1, self.vocab])
    }

    fn record(&mut self, token: &InlineArray) {
        let token_i32 = token
            .reshape(&[1])
            .as_dtype(crate::compat::Dtype::Int32.as_i32());
        let in_range = token_i32
            .greater_equal(&self.zero_i32)
            .logical_and(&token_i32.less(&self.vocab_i32));
        let safe_idx = in_range.where_cond(&token_i32, &self.vocab_i32);
        self.record_checked_index(&safe_idx);
    }

    fn record_id(&mut self, token: u32) {
        if token >= self.vocab as u32 {
            return;
        }
        let idx = InlineArray::from_i32_slice_shaped(&[token as i32], &[1]);
        self.record_checked_index(&idx);
    }

    fn record_checked_index(&mut self, safe_idx: &InlineArray) {
        self.counts = self.counts.scatter_add_axis(safe_idx, &self.one_update, 0);
        self.updates_since_detach += 1;
        if self.updates_since_detach >= PENALTY_DETACH_INTERVAL {
            // Queue asynchronously instead of blocking the decode pipeline with
            // a synchronous host-GPU eval() stall every 64 tokens.
            self.counts.async_eval_ref();
            self.counts.detach();
            self.updates_since_detach = 0;
        }
    }
}

/// The sampler of one generation: its [`SamplingParams`], the penalties over
/// the prompt and every token drawn so far, its logit bias and
/// [`LogitsProcessor`]s, and the index of its next draw. This is the one
/// sampler of the workspace: the native engines, the dynamic models, the
/// serving engine and the speculative decoders all draw through it.
///
/// A step's logits go through, in order:
///
/// 1. the repetition, frequency and presence penalties,
/// 2. the logit bias and then the processors added with
///    [`with_processor`](Self::with_processor),
/// 3. [`filtered_log_probs`]: temperature, top-k, top-p, min-p,
///
/// and the token is drawn from what is left (the argmax at temperature 0).
///
/// Every token of the generation comes from [`sample`](Self::sample): the
/// prompt's last position (draw 0), the primed step (draw 1), and each step
/// of the decode loop after them, so each is penalized for all the tokens
/// before it. A speculative decoder reads the distribution a position would
/// be drawn from with [`log_probs`](Self::log_probs), follows its drafts on a
/// [`fork`](Self::fork), and [`record`](Self::record)s the tokens it keeps.
pub struct DecodeSampler {
    params: SamplingParams,
    penalties: Option<DecodePenalties>,
    processors: Vec<Box<dyn LogitsProcessor>>,
    draws: u64,
    /// The newest token, drawn and recorded but not yet passed to the
    /// processors that follow the generation. Reading it back when it is
    /// recorded would stall the host until the GPU had finished the step that
    /// drew it, with the next step's forward not yet queued behind it; it is
    /// read when the next step needs it, after that forward has been queued
    /// (see [`constrained_logits`](Self::constrained_logits)).
    pending: Option<InlineArray>,
}

impl DecodeSampler {
    /// The sampler of a generation continuing `prompt`.
    pub fn new(params: SamplingParams, prompt: &[u32]) -> Self {
        let penalties = DecodePenalties::new(
            params.repetition_penalty,
            params.frequency_penalty,
            params.presence_penalty,
            prompt,
        );
        let processors = LogitBias::new(&params.logit_bias)
            .map(|bias| Box::new(bias) as Box<dyn LogitsProcessor>)
            .into_iter()
            .collect();
        Self {
            params,
            penalties,
            processors,
            draws: 0,
            pending: None,
        }
    }

    /// Add a constraint that runs after the ones already here.
    #[must_use]
    pub fn with_processor(mut self, processor: Box<dyn LogitsProcessor>) -> Self {
        self.processors.push(processor);
        self
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// A copy that records on its own, with the same history, processors'
    /// state and next draw: a speculative decoder follows its drafts on one
    /// and keeps only the accepted tokens in the original.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            params: self.params.clone(),
            penalties: self.penalties.clone(),
            processors: self.processors.iter().map(|p| p.fork()).collect(),
            draws: self.draws,
            pending: self.pending.clone(),
        }
    }

    /// Whether every token is the plain argmax of the logits: temperature 0
    /// with no penalty, bias or processor to change them, so a caller that
    /// holds the logits on the host can take the argmax there.
    pub fn is_plain_argmax(&self) -> bool {
        self.params.temperature <= 0.0 && self.penalties.is_none() && self.processors.is_empty()
    }

    /// Whether a processor needs every token on the host before the next
    /// step ([`LogitsProcessor::needs_host_tokens`]).
    pub fn needs_host_tokens(&self) -> bool {
        self.processors.iter().any(|p| p.needs_host_tokens())
    }

    /// `[1, vocab]` f32 logits after the penalties, the bias and the
    /// processors: what the temperature and the filters read, and what a
    /// greedy decoder takes the argmax of. Reads the history without
    /// recording a token.
    pub fn constrained_logits(&mut self, logits_2d: &InlineArray) -> InlineArray {
        // The step that made these logits was queued behind the token the
        // processors are waiting for. Start it on the GPU, then read that
        // token (it is ready as soon as the GPU gets to it) and let the
        // processors work out their constraint while the step runs.
        if self.pending.is_some() {
            logits_2d.async_eval_ref();
            self.flush_pending();
        }
        let mut logits = match self.penalties.as_mut() {
            Some(penalties) => penalties.apply(logits_2d),
            None => logits_2d.clone(),
        };
        for processor in &mut self.processors {
            logits = processor.process(&logits);
        }
        logits
    }

    /// The normalized log-probabilities the next token is drawn from, for
    /// `[B, vocab]` logits: after the penalties, the bias, the processors,
    /// the temperature and the filters, `-inf` for a token ruled out. At
    /// temperature 0 the distribution is the argmax's point mass. Reads the
    /// history without recording a token.
    pub fn log_probs(&mut self, logits_2d: &InlineArray) -> InlineArray {
        let logits = self.constrained_logits(logits_2d);
        if self.params.temperature <= 0.0 {
            let vocab = logits.dim(-1);
            let ids = InlineArray::arange(vocab, crate::compat::Dtype::Int32.as_i32());
            let best = logits
                .argmax(-1)
                .reshape(&[-1, 1])
                .as_dtype(crate::compat::Dtype::Int32.as_i32());
            return ids.equal(&best).where_cond(
                &InlineArray::from_f32(0.0),
                &InlineArray::from_f32(f32::NEG_INFINITY),
            );
        }
        let filtered = filtered_log_probs(&logits, &self.params);
        filtered.subtract(&filtered.logsumexp(-1, true))
    }

    /// Sample the next token from `[1, vocab]` logits ([`sample_token`]
    /// after the constraints) and record it. The token is not read back,
    /// unless a processor needs it on the host.
    pub fn sample(&mut self, logits_2d: &InlineArray) -> InlineArray {
        let draw = self.draws;
        self.draws += 1;
        if draw == 0 {
            maybe_capture_first_step_logits(logits_2d);
        }
        let token = if self.penalties.is_none() && self.processors.is_empty() {
            sample_token(logits_2d, &self.params, draw)
        } else {
            let logits = self.constrained_logits(logits_2d);
            sample_token(&logits, &self.params, draw)
        };
        self.record(&token);
        token
    }

    /// Sample the tokens of a block of positions from `[B, vocab]` logits,
    /// the rows in order, as `B` successive [`sample`](Self::sample) calls
    /// would, each row's token recorded before the next row is drawn: `[B]`,
    /// not read back. Row `j` takes draw `n + j` of the generation's seed,
    /// so the tokens are the ones plain one-token-at-a-time decoding draws.
    ///
    /// This is the verification step of a speculative decoder that checks a
    /// block of guesses with one forward: it asks what the model would have
    /// drawn at every position, assuming each guess before it was right, and
    /// keeps the guesses that agree. When some of the block is not kept, run
    /// it on a [`fork`](Self::fork) and [`commit`](Self::commit) the kept
    /// tokens to the sampler of the generation.
    ///
    /// Without penalties (and with no processor that follows the tokens) the
    /// rows do not depend on each other, so the temperature and the filters
    /// run once over the whole block; with them, the rows are drawn one
    /// after the other.
    pub fn sample_block(&mut self, logits: &InlineArray) -> InlineArray {
        let rows = logits.dim(0);
        let history = self.penalties.is_some() || self.needs_host_tokens();
        if history || rows <= 1 {
            let drawn: Vec<InlineArray> = (0..rows)
                .map(|row| {
                    let one = logits.slice(&[row, 0], &[row + 1, logits.dim(1)]);
                    self.sample(&one).reshape(&[1])
                })
                .collect();
            let refs: Vec<&InlineArray> = drawn.iter().collect();
            return crate::compat::ops::concatenate_axis(&refs, 0);
        }
        let first = self.draws;
        self.draws += rows as u64;
        if first == 0 && rows > 0 {
            let row0 = logits.slice(&[0, 0], &[1, logits.dim(1)]);
            maybe_capture_first_step_logits(&row0);
        }
        let mut constrained = logits.clone();
        for processor in &mut self.processors {
            constrained = processor.process(&constrained);
        }
        if self.params.temperature <= 0.0 {
            return constrained.argmax(-1);
        }
        let log_probs = filtered_log_probs(&constrained, &self.params);
        let drawn: Vec<InlineArray> = (0..rows)
            .map(|row| {
                let one = log_probs.slice(&[row, 0], &[row + 1, log_probs.dim(1)]);
                one.categorical(-1, self.params.draw_key(first + row as u64).as_ref())
                    .reshape(&[1])
            })
            .collect();
        let refs: Vec<&InlineArray> = drawn.iter().collect();
        crate::compat::ops::concatenate_axis(&refs, 0)
    }

    /// Take tokens another sampler drew into this one, as if this one had
    /// drawn them: each recorded in order, and the draw counter moved past
    /// them. A speculative decoder that verified a block on a
    /// [`fork`](Self::fork) commits the tokens it kept.
    pub fn commit(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.record_id(token);
        }
        self.draws += tokens.len() as u64;
    }

    /// Take a generated token (a one-element array, read lazily unless a
    /// processor needs it on the host) into the history.
    pub fn record(&mut self, token: &InlineArray) {
        if let Some(penalties) = self.penalties.as_mut() {
            penalties.record(token);
        }
        if self.needs_host_tokens() {
            // The previous token goes first, whatever order the two were
            // recorded in.
            self.flush_pending();
            self.pending = Some(token.clone());
        }
    }

    /// Pass the token waiting to the processors that follow the generation.
    fn flush_pending(&mut self) {
        if let Some(token) = self.pending.take() {
            let id = token.item_u32();
            for processor in self.processors.iter_mut().filter(|p| p.needs_host_tokens()) {
                processor.accept(id);
            }
        }
    }

    /// [`record`](Self::record) a token the host already holds.
    pub fn record_id(&mut self, token: u32) {
        if let Some(penalties) = self.penalties.as_mut() {
            penalties.record_id(token);
        }
        self.flush_pending();
        for processor in self.processors.iter_mut().filter(|p| p.needs_host_tokens()) {
            processor.accept(token);
        }
    }
}

/// The MLX PRNG key for draw `draw` of a generation seeded with `seed`.
///
/// It is the key for the `draw`-th output of a SplitMix64 sequence started
/// at `seed` (Steele, Lea and Flood, *Fast Splittable Pseudorandom Number
/// Generators*, OOPSLA 2014), so every sampled token has its own key and no
/// key state is threaded through the decode loop: a seeded generation picks
/// the same tokens whichever thread runs it and whatever else draws random
/// numbers meanwhile, which the thread's shared MLX key cannot promise.
pub fn draw_key(seed: u64, draw: u64) -> InlineArray {
    InlineArray::random_key(draw_bits(seed, draw))
}

/// The `draw`-th output of the SplitMix64 sequence started at `seed`: the
/// bits [`draw_key`] makes its key from, for a draw taken on the host.
pub fn draw_bits(seed: u64, draw: u64) -> u64 {
    let mut z = seed.wrapping_add(draw.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sample a token from `[B, vocab]` logits under `params`: a categorical
/// draw from [`filtered_log_probs`] (temperature, then top-k, top-p and
/// min-p), with the key for `draw` (the token's index in the generated text)
/// when `params` has a seed. At `temperature == 0` it is argmax.
///
/// The penalties (`repetition_penalty`, `frequency_penalty`,
/// `presence_penalty`) are not applied here: they act on the raw logits and
/// read the token history, which [`DecodeSampler`] keeps.
pub fn sample_token(logits_2d: &InlineArray, params: &SamplingParams, draw: u64) -> InlineArray {
    if params.temperature <= 0.0 {
        return logits_2d.argmax(-1);
    }
    filtered_log_probs(logits_2d, params).categorical(-1, params.draw_key(draw).as_ref())
}

/// Run prompt prefill and return the first sampled token (draw 0) with the
/// generation's sampler, which [`prime_generation`] and
/// [`generate_from_primed_sample`] continue.
pub fn prefill_first_token<Weights, Cache>(
    weights: &Weights,
    cache: &mut Cache,
    input_ids: &[u32],
    params: SamplingParams,
    mut forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> (u32, DecodeSampler) {
    let mut sampler = DecodeSampler::new(params, input_ids);
    let prompt = prompt_tokens_to_input(input_ids);
    let logits = forward_step(weights, &prompt, cache);
    let last_logits = last_token_logits(&logits);
    let token = sampler.sample(&last_logits);
    token.eval();
    (token.item_u32(), sampler)
}

/// Prompt tokens a prefill forward pass takes at once.
///
/// A longer prompt goes through in passes of this many, each attending to the
/// cache the ones before it filled. That bounds the activations a forward
/// holds (a MoE layer's token-expert rows, a sliding-window layer's mask) by
/// the chunk rather than the prompt, and ends each pass's graph at the cache
/// writes, where one graph over the whole prompt would grow with it.
pub const PREFILL_CHUNK: usize = 2048;

/// Run `tokens` through a model in passes of at most `chunk` tokens, and return
/// the `[1, vocab]` logits of the last position.
///
/// `forward_last` takes one chunk as the `[1, T]` int32 input
/// [`prompt_tokens_to_input`] builds, advances `cache` by it, and returns the
/// logits of its last position only, `[1, vocab]`. Taking the LM head to one
/// row instead of the chunk's `T` is the point: over a Gemma 4 vocabulary
/// (262144) the logits of a 4096-token chunk are 4 GB in bf16, and the head
/// matmul over them is more work than a small model's layers. Only the last
/// chunk's logits are wanted, so the others are evaluated just to finish their
/// cache writes and are dropped.
///
/// `cache` may already hold earlier tokens (a reused prefix): `tokens` are then
/// the ones after it.
///
/// # Panics
///
/// If `tokens` is empty or `chunk` is 0.
pub fn prefill_last_logits<Weights, Cache>(
    weights: &Weights,
    cache: &mut Cache,
    tokens: &[u32],
    chunk: usize,
    mut forward_last: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> InlineArray {
    assert!(!tokens.is_empty(), "prefill needs at least one token");
    assert!(chunk > 0, "a prefill chunk holds at least one token");
    let passes = tokens.len().div_ceil(chunk);
    let mut logits = None;
    for (index, part) in tokens.chunks(chunk).enumerate() {
        let out = forward_last(weights, &prompt_tokens_to_input(part), cache);
        if index + 1 < passes {
            out.eval();
            if !crate::env_flag::env_flag!("PMETAL_REUSE_PREFILL_CACHE") {
                crate::inline_array::clear_cache();
            }
        } else {
            logits = Some(out);
        }
    }
    logits.expect("tokens is not empty")
}

/// [`prefill_first_token`] for engines whose forward can return the last
/// position's logits alone and take the prompt in chunks: see
/// [`prefill_last_logits`].
pub fn prefill_first_token_chunked<Weights, Cache>(
    weights: &Weights,
    cache: &mut Cache,
    input_ids: &[u32],
    params: SamplingParams,
    chunk: usize,
    forward_last: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> (u32, DecodeSampler) {
    let mut sampler = DecodeSampler::new(params, input_ids);
    let last_logits = prefill_last_logits(weights, cache, input_ids, chunk, forward_last);
    let token = sampler.sample(&last_logits);
    token.eval();
    (token.item_u32(), sampler)
}

/// Cache-aware causal attention.
///
/// Uses `mask=None` for single-token decode (`N == 1`) and `"causal"`
/// for multi-token prefill. Keeping decode on the unmasked fast path matters
/// for decode throughput.
#[inline(always)]
pub fn sdpa_causal_like_mlx(
    queries: &InlineArray,
    keys: &InlineArray,
    values: &InlineArray,
    scale: f32,
    query_len: i32,
) -> InlineArray {
    if query_len == 1 {
        queries.sdpa_with_mask(keys, values, scale, None)
    } else {
        queries.sdpa(keys, values, scale, "causal")
    }
}

/// Checked variant of [`sdpa_causal_like_mlx`] for paths that must not accept
/// the bridge's scalar-zero sentinel after a C++ exception.
#[inline(always)]
pub fn try_sdpa_causal_like_mlx(
    queries: &InlineArray,
    keys: &InlineArray,
    values: &InlineArray,
    scale: f32,
    query_len: i32,
) -> crate::error::RuntimeResult<InlineArray> {
    crate::expect_runtime_errors(|| {
        let output = sdpa_causal_like_mlx(queries, keys, values, scale, query_len);
        crate::error::check_last_error()?;
        Ok(output)
    })
}

/// Quantized scaled-dot-product attention using MLX's fused `quantized_matmul`.
///
/// Same algorithm as the reference `quantized_scaled_dot_product_attention`.
/// K/V are stored as `(packed_uint32, scales, biases)` tuples and never fully
/// dequantized — `quantized_matmul` dequantizes inside the Metal kernel during
/// the matmul, yielding zero overhead vs standard SDPA.
///
/// - `queries`: `[B, n_q_heads, L, D]`
/// - `q_keys` / `q_values`: `(packed, scales, biases)` where packed is uint32
/// - For GQA (`n_q_heads > n_kv_heads`): queries are reshaped and quantized
///   tuples are broadcast, matching upstream behavior exactly.
/// - `sinks`: per-head attention sink logits `[n_q_heads]` (gpt-oss), or
///   `None`.
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa(
    queries: &InlineArray,
    q_keys: (&InlineArray, &InlineArray, &InlineArray),
    q_values: (&InlineArray, &InlineArray, &InlineArray),
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    group_size: i32,
    bits: i32,
    sinks: Option<&InlineArray>,
) -> InlineArray {
    quantized_sdpa_kv(
        queries, q_keys, q_values, scale, query_len, n_q_heads, n_kv_heads, group_size, bits, bits,
        sinks,
    )
}

/// [`quantized_sdpa`] with keys and values quantized at different widths
/// (`key_bits`, `value_bits`).
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa_kv(
    queries: &InlineArray,
    q_keys: (&InlineArray, &InlineArray, &InlineArray),
    q_values: (&InlineArray, &InlineArray, &InlineArray),
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    group_size: i32,
    key_bits: i32,
    value_bits: i32,
    sinks: Option<&InlineArray>,
) -> InlineArray {
    quantized_sdpa_kv_with_mask(
        queries, q_keys, q_values, scale, query_len, n_q_heads, n_kv_heads, group_size, key_bits,
        value_bits, sinks, None, None,
    )
}

/// [`quantized_sdpa_kv`] with an optional custom attention mask and Gemma-style
/// logit softcapping (`cap * tanh(scores / cap)` applied before masking).
///
/// Handles 5D GQA reshape `[B, n_kv_heads, n_repeats, L, D]` when
/// `n_q_heads > n_kv_heads`, broadcasting 2D `[ql, kl]` or 4D
/// `[B|1, 1|n_q_heads, ql, kl]` additive or boolean masks cleanly.
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa_kv_with_mask(
    queries: &InlineArray,
    q_keys: (&InlineArray, &InlineArray, &InlineArray),
    q_values: (&InlineArray, &InlineArray, &InlineArray),
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    group_size: i32,
    key_bits: i32,
    value_bits: i32,
    sinks: Option<&InlineArray>,
    mask: Option<&InlineArray>,
    logit_softcap: Option<f32>,
) -> InlineArray {
    let b = queries.dim(0);
    let l = queries.dim(2);
    let d = queries.dim(3);
    let n_repeats = n_q_heads / n_kv_heads;

    // Scale queries (matches: queries *= scale)
    let scale_arr = InlineArray::from_f32(scale).as_dtype(queries.dtype_raw());
    let queries_scaled = queries.multiply(&scale_arr);

    // GQA expansion: reshape queries [B, n_kv, n_rep, L, D], expand quantized tuples
    let (queries_work, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases) =
        if n_repeats > 1 {
            let q = queries_scaled.reshape(&[b, n_kv_heads, n_repeats, l, d]);
            // expand_dims(-3) on each quantized component
            let kp = q_keys.0.expand_dims(-3);
            let ks = q_keys.1.expand_dims(-3);
            let kb = q_keys.2.expand_dims(-3);
            let vp = q_values.0.expand_dims(-3);
            let vs = q_values.1.expand_dims(-3);
            let vb = q_values.2.expand_dims(-3);
            (q, kp, ks, kb, vp, vs, vb)
        } else {
            (
                queries_scaled,
                q_keys.0.clone(),
                q_keys.1.clone(),
                q_keys.2.clone(),
                q_values.0.clone(),
                q_values.1.clone(),
                q_values.2.clone(),
            )
        };

    // Score: Q @ K^T via quantized_matmul (fused dequant inside Metal kernel)
    let scores = queries_work.quantized_matmul(
        &k_packed,
        &k_scales,
        Some(&k_biases),
        true, // transpose=true for Q @ K^T
        group_size,
        key_bits,
    );

    // Apply logit softcapping before masking (matches Gemma 2/4 attention semantics).
    let scores = match logit_softcap {
        Some(cap) if cap > 0.0 && cap.is_finite() => {
            let score_dt = scores.dtype_raw();
            let f32_dt = crate::compat::Dtype::Float32.as_i32();
            let sf = scores
                .as_dtype(f32_dt)
                .div_scalar(cap)
                .tanh()
                .mul_scalar(cap);
            sf.as_dtype(score_dt)
        }
        _ => scores,
    };

    // Apply explicit mask when provided, else causal mask for prefill (`query_len > 1`).
    let scores =
        apply_quantized_attention_mask(scores, mask, n_repeats, n_q_heads, n_kv_heads, query_len);

    // Softmax with precise=true. Attention sinks (`[n_q_heads]`) join each
    // row as one more logit and are dropped again, as MLX's fused SDPA
    // computes them.
    let weights = match sinks {
        Some(sinks) => {
            let mut sink_shape = scores.shape().to_vec();
            let n = sink_shape.len();
            sink_shape[n - 1] = 1;
            let head_shape: Vec<i32> = if n_repeats > 1 {
                vec![1, n_kv_heads, n_repeats, 1, 1]
            } else {
                vec![1, n_q_heads, 1, 1]
            };
            let sink_col = sinks
                .as_dtype(scores.dtype_raw())
                .reshape(&head_shape)
                .broadcast_to(&sink_shape);
            let kv_len = scores.dim(-1);
            crate::compat::ops::slice_axis(
                &scores.concatenate_2(&sink_col, -1).softmax_precise(-1),
                -1,
                0,
                kv_len,
            )
        }
        None => scores.softmax_precise(-1),
    };

    // Value aggregation: weights @ V via quantized_matmul (fused dequant)
    let out = weights.quantized_matmul(
        &v_packed,
        &v_scales,
        Some(&v_biases),
        false, // transpose=false for weights @ V
        group_size,
        value_bits,
    );

    // Reshape back for GQA
    if n_repeats > 1 {
        out.reshape(&[b, n_q_heads, l, d])
    } else {
        out
    }
}

fn apply_quantized_attention_mask(
    scores: InlineArray,
    mask: Option<&InlineArray>,
    n_repeats: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    query_len: i32,
) -> InlineArray {
    if let Some(custom_mask) = mask {
        let kl = scores.dim(-1);
        let ql = scores.dim(-2);
        let m = if n_repeats > 1 {
            match custom_mask.ndim() {
                2 => custom_mask.reshape(&[1, 1, 1, ql, kl]),
                4 if custom_mask.dim(1) == 1 => {
                    custom_mask.reshape(&[custom_mask.dim(0), 1, 1, ql, kl])
                }
                4 if custom_mask.dim(1) == n_q_heads => {
                    custom_mask.reshape(&[custom_mask.dim(0), n_kv_heads, n_repeats, ql, kl])
                }
                _ => custom_mask.clone(),
            }
        } else {
            custom_mask.clone()
        };
        if m.dtype() == crate::compat::Dtype::Bool {
            let neg_inf = InlineArray::from_f32(f32::NEG_INFINITY).as_dtype(scores.dtype_raw());
            m.where_cond(&scores, &neg_inf)
        } else {
            scores.add(&m.as_dtype(scores.dtype_raw()))
        }
    } else if query_len > 1 {
        let kl = scores.dim(-1);
        let ql = scores.dim(-2);
        let dtype_i32 = crate::compat::Dtype::Int32.as_i32();
        let k_indices = InlineArray::arange(kl, dtype_i32);
        let offset = InlineArray::from_i32(kl - ql);
        let q_indices = InlineArray::arange(ql, dtype_i32).add(&offset);
        let q_col = q_indices.reshape(&[ql, 1]);
        let k_row = k_indices.reshape(&[1, kl]);
        let causal = q_col.greater_equal(&k_row);
        let neg_inf = InlineArray::from_f32(f32::NEG_INFINITY).as_dtype(scores.dtype_raw());
        causal.where_cond(&scores, &neg_inf)
    } else {
        scores
    }
}

/// Mixed-bit quantized SDPA for TurboQuant v2 presets (Q2.5 / Q3.5).
///
/// Splits queries into outlier and regular channels, computes attention scores
/// via two `quantized_matmul` calls (one per group), sums them, then applies
/// softmax. Values are also split and aggregated separately, then concatenated
/// back to reconstruct the full `[B, H, L, D]` output.
///
/// Channel layout (post-permutation): `[outlier_count | head_dim - outlier_count]`
///
/// - `queries`: `[B, n_q_heads, L, D]`
/// - `q_keys_lo` / `q_values_lo`: regular-channel (lower-bit) `(packed, scales, biases)`
/// - `q_keys_hi` / `q_values_hi`: outlier-channel (higher-bit) `(packed, scales, biases)`
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa_mixed(
    queries: &InlineArray,
    q_keys_lo: (&InlineArray, &InlineArray, &InlineArray),
    q_values_lo: (&InlineArray, &InlineArray, &InlineArray),
    q_keys_hi: (&InlineArray, &InlineArray, &InlineArray),
    q_values_hi: (&InlineArray, &InlineArray, &InlineArray),
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    outlier_count: i32,
    group_size: i32,
    bits_lo: i32,
    bits_hi: i32,
) -> InlineArray {
    quantized_sdpa_mixed_with_mask(
        queries,
        q_keys_lo,
        q_values_lo,
        q_keys_hi,
        q_values_hi,
        scale,
        query_len,
        n_q_heads,
        n_kv_heads,
        outlier_count,
        group_size,
        bits_lo,
        bits_hi,
        None,
    )
}

/// [`quantized_sdpa_mixed`] with an optional explicit tree/custom attention mask.
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa_mixed_with_mask(
    queries: &InlineArray,
    q_keys_lo: (&InlineArray, &InlineArray, &InlineArray),
    q_values_lo: (&InlineArray, &InlineArray, &InlineArray),
    q_keys_hi: (&InlineArray, &InlineArray, &InlineArray),
    q_values_hi: (&InlineArray, &InlineArray, &InlineArray),
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    outlier_count: i32,
    group_size: i32,
    bits_lo: i32,
    bits_hi: i32,
    mask: Option<&InlineArray>,
) -> InlineArray {
    let b = queries.dim(0);
    let l = queries.dim(2);
    let d = queries.dim(3);
    let n_repeats = n_q_heads / n_kv_heads;
    let rc = d - outlier_count; // regular channel count

    // Scale queries
    let scale_arr = InlineArray::from_f32(scale).as_dtype(queries.dtype_raw());
    let queries_scaled = queries.multiply(&scale_arr);

    // Split scaled queries along last dim: outlier (hi) and regular (lo) halves
    let q_hi_raw = queries_scaled.slice(&[0, 0, 0, 0], &[b, n_q_heads, l, outlier_count]);
    let q_lo_raw = queries_scaled.slice(&[0, 0, 0, outlier_count], &[b, n_q_heads, l, d]);

    // GQA expansion
    let (
        q_hi,
        q_lo,
        kp_hi,
        ks_hi,
        kb_hi,
        vp_hi,
        vs_hi,
        vb_hi,
        kp_lo,
        ks_lo,
        kb_lo,
        vp_lo,
        vs_lo,
        vb_lo,
    ) = if n_repeats > 1 {
        let q_h = q_hi_raw.reshape(&[b, n_kv_heads, n_repeats, l, outlier_count]);
        let q_l = q_lo_raw.reshape(&[b, n_kv_heads, n_repeats, l, rc]);
        (
            q_h,
            q_l,
            q_keys_hi.0.expand_dims(-3),
            q_keys_hi.1.expand_dims(-3),
            q_keys_hi.2.expand_dims(-3),
            q_values_hi.0.expand_dims(-3),
            q_values_hi.1.expand_dims(-3),
            q_values_hi.2.expand_dims(-3),
            q_keys_lo.0.expand_dims(-3),
            q_keys_lo.1.expand_dims(-3),
            q_keys_lo.2.expand_dims(-3),
            q_values_lo.0.expand_dims(-3),
            q_values_lo.1.expand_dims(-3),
            q_values_lo.2.expand_dims(-3),
        )
    } else {
        (
            q_hi_raw,
            q_lo_raw,
            q_keys_hi.0.clone(),
            q_keys_hi.1.clone(),
            q_keys_hi.2.clone(),
            q_values_hi.0.clone(),
            q_values_hi.1.clone(),
            q_values_hi.2.clone(),
            q_keys_lo.0.clone(),
            q_keys_lo.1.clone(),
            q_keys_lo.2.clone(),
            q_values_lo.0.clone(),
            q_values_lo.1.clone(),
            q_values_lo.2.clone(),
        )
    };

    // Scores: Q_hi @ K_hi^T + Q_lo @ K_lo^T (both fused-dequant inside Metal kernel)
    let scores_hi = q_hi.quantized_matmul(&kp_hi, &ks_hi, Some(&kb_hi), true, group_size, bits_hi);
    let scores_lo = q_lo.quantized_matmul(&kp_lo, &ks_lo, Some(&kb_lo), true, group_size, bits_lo);
    let scores = scores_hi.add(&scores_lo);

    // Explicit tree/custom mask when supplied, else causal mask for prefill.
    let scores =
        apply_quantized_attention_mask(scores, mask, n_repeats, n_q_heads, n_kv_heads, query_len);

    let weights = scores.softmax_precise(-1);

    // Value aggregation: split into outlier and regular, each via fused-dequant matmul
    let out_hi = weights.quantized_matmul(&vp_hi, &vs_hi, Some(&vb_hi), false, group_size, bits_hi);
    let out_lo = weights.quantized_matmul(&vp_lo, &vs_lo, Some(&vb_lo), false, group_size, bits_lo);

    // Concatenate outlier and regular value outputs along last dim
    let out = out_hi.kv_cache_append(&out_lo, -1);

    // Reshape back for GQA
    if n_repeats > 1 {
        out.reshape(&[b, n_q_heads, l, d])
    } else {
        out
    }
}

/// Quantized SDPA with QJL residual correction for unbiased key inner products.
///
/// Adds an additive correction term to attention scores computed from affine-
/// quantized keys. The correction makes `E[⟨q, k̃⟩] = ⟨q, k⟩` (unbiased),
/// using the 1-bit QJL sign vectors stored alongside the quantized cache.
///
/// # Correction formula
///
/// From TurboQuant Algorithm 2:
///
/// ```text
/// q_proj = queries @ S            [B, Hq, L, D]
/// correction_raw = q_proj @ qjl_signs^T  [B, Hq, L, KV_T]
/// correction = residual_norms^T * sqrt(π/2) / D * correction_raw
/// scores_corrected = scores_affine + correction
/// ```
///
/// # Arguments
///
/// - `queries`: `[B, n_q_heads, L, D]`
/// - `q_keys` / `q_values`: `(packed, scales, biases)` quantized KV tuples
/// - `qjl_signs`: `[B, n_kv_heads, KV_T, D]` — sign(S · residual), ±1.0
/// - `qjl_residual_norms`: `[B, n_kv_heads, KV_T, 1]` f32 — L2 norm of residual
/// - `qjl_s`: `[D, D]` Gaussian projection matrix S (model dtype)
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa_with_qjl(
    queries: &InlineArray,
    q_keys: (&InlineArray, &InlineArray, &InlineArray),
    q_values: (&InlineArray, &InlineArray, &InlineArray),
    qjl_signs: &InlineArray,          // [B, Hkv, KV_T, D] ±1.0 model_dtype
    qjl_residual_norms: &InlineArray, // [B, Hkv, KV_T, 1] f32
    qjl_s: &InlineArray,              // [D, D] model_dtype
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    group_size: i32,
    bits: i32,
) -> InlineArray {
    quantized_sdpa_with_qjl_mask(
        queries,
        q_keys,
        q_values,
        qjl_signs,
        qjl_residual_norms,
        qjl_s,
        scale,
        query_len,
        n_q_heads,
        n_kv_heads,
        group_size,
        bits,
        None,
    )
}

/// [`quantized_sdpa_with_qjl`] with an optional explicit tree/custom attention mask.
#[allow(clippy::too_many_arguments)]
pub fn quantized_sdpa_with_qjl_mask(
    queries: &InlineArray,
    q_keys: (&InlineArray, &InlineArray, &InlineArray),
    q_values: (&InlineArray, &InlineArray, &InlineArray),
    qjl_signs: &InlineArray,          // [B, Hkv, KV_T, D] ±1.0 model_dtype
    qjl_residual_norms: &InlineArray, // [B, Hkv, KV_T, 1] f32
    qjl_s: &InlineArray,              // [D, D] model_dtype
    scale: f32,
    query_len: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    group_size: i32,
    bits: i32,
    mask: Option<&InlineArray>,
) -> InlineArray {
    let b = queries.dim(0);
    let l = queries.dim(2);
    let d = queries.dim(3);
    let n_repeats = n_q_heads / n_kv_heads;

    // Scale queries (matches: queries *= scale)
    let scale_arr = InlineArray::from_f32(scale).as_dtype(queries.dtype_raw());
    let queries_scaled = queries.multiply(&scale_arr);

    // GQA expansion
    let (
        queries_work,
        k_packed,
        k_scales,
        k_biases,
        v_packed,
        v_scales,
        v_biases,
        signs_work,
        norms_work,
    ) = if n_repeats > 1 {
        let q = queries_scaled.reshape(&[b, n_kv_heads, n_repeats, l, d]);
        (
            q,
            q_keys.0.expand_dims(-3),
            q_keys.1.expand_dims(-3),
            q_keys.2.expand_dims(-3),
            q_values.0.expand_dims(-3),
            q_values.1.expand_dims(-3),
            q_values.2.expand_dims(-3),
            qjl_signs.expand_dims(-3),
            qjl_residual_norms.expand_dims(-3),
        )
    } else {
        (
            queries_scaled,
            q_keys.0.clone(),
            q_keys.1.clone(),
            q_keys.2.clone(),
            q_values.0.clone(),
            q_values.1.clone(),
            q_values.2.clone(),
            qjl_signs.clone(),
            qjl_residual_norms.clone(),
        )
    };

    // Affine attention scores: Q_scaled @ K^T via quantized_matmul
    let scores_affine = queries_work.quantized_matmul(
        &k_packed,
        &k_scales,
        Some(&k_biases),
        true,
        group_size,
        bits,
    );

    // QJL correction:
    //   q_proj = queries_work @ S      [B, Hq/Hkv, (n_rep,) L, D]
    //   correction_raw = q_proj @ signs^T  [B, Hq/Hkv, (n_rep,) L, KV_T]
    //
    // queries_work is [B, Hkv, n_rep, L, D] (GQA) or [B, Hq, L, D] (uniform).
    // We apply S as a linear map on the last dimension, then matmul with signs^T.
    //
    // signs_work is [B, Hkv, (n_rep,) KV_T, D] — transpose last two dims to get
    // [B, Hkv, (n_rep,) D, KV_T] for the matmul.
    // Project queries through S^T: q_proj = queries @ S^T
    // Signs were computed as sign(S · r), so the inner product estimate is:
    //   E[q^T s] ≈ sqrt(π/2) * q^T S^T sign(S r) / ||sign(S r)||
    // giving unbiased E[q · r] recovery after scaling by ||r||.
    let qjl_s_t = qjl_s.transpose_axes(&[1, 0]); // [D, D]
    let q_proj = queries_work.matmul(&qjl_s_t); // [*, L, D] @ [D, D] = [*, L, D]
    // signs^T: swap last two axes of signs_work
    let ndim_signs = signs_work.ndim();
    let signs_t = signs_work.transpose_axes(&{
        let mut axes: Vec<i32> = (0..ndim_signs).collect();
        let last = (ndim_signs - 1) as usize;
        let second_last = (ndim_signs - 2) as usize;
        axes.swap(last, second_last);
        axes
    }); // [*, D, KV_T]
    let correction_raw = q_proj.matmul(&signs_t); // [*, L, KV_T]

    // Scale factor: sqrt(π/2) / D (cast to query dtype for graph coherence)
    let qjl_factor = ((std::f32::consts::PI / 2.0).sqrt()) / (d as f32);
    let qjl_factor_arr = InlineArray::from_f32(qjl_factor).as_dtype(queries.dtype_raw());

    // norms_work is [B, Hkv, (n_rep,) KV_T, 1] f32.
    // We need [B, Hkv, (n_rep,) 1, KV_T] to broadcast against [*, L, KV_T].
    let ndim_norms = norms_work.ndim();
    let norms_t = norms_work.transpose_axes(&{
        let mut axes: Vec<i32> = (0..ndim_norms).collect();
        let last = (ndim_norms - 1) as usize;
        let second_last = (ndim_norms - 2) as usize;
        axes.swap(last, second_last);
        axes
    }); // [*, 1, KV_T] f32
    // Cast norms to query dtype for multiply
    let norms_t_cast = norms_t.as_dtype(queries.dtype_raw());
    let correction = correction_raw
        .multiply(&norms_t_cast)
        .multiply(&qjl_factor_arr);

    let scores = scores_affine.add(&correction);

    // Apply explicit tree/custom mask when supplied, else causal mask for prefill.
    let scores =
        apply_quantized_attention_mask(scores, mask, n_repeats, n_q_heads, n_kv_heads, query_len);

    let weights = scores.softmax_precise(-1);

    // Value aggregation
    let out = weights.quantized_matmul(
        &v_packed,
        &v_scales,
        Some(&v_biases),
        false,
        group_size,
        bits,
    );

    // Reshape back for GQA
    if n_repeats > 1 {
        out.reshape(&[b, n_q_heads, l, d])
    } else {
        out
    }
}

/// A generation's stream, memory limits, and OS latency assertion, held for as
/// long as it decodes: this thread's generation stream as the default stream
/// ([`GenerationStream`](crate::inline_array::GenerationStream)), the wired
/// memory limit at the device's recommended maximum
/// ([`WiredLimit`](crate::inline_array::WiredLimit)), and the macOS
/// `NSActivityLatencyCritical | NSActivityUserInitiated` assertion
/// ([`LatencyGuard`](crate::memory::LatencyGuard)). Dropping it waits for the
/// stream's pending work and puts everything back, on every path out of the
/// generation, a panic included (a default stream left pointing at the
/// generation stream makes array destructors race Metal's teardown).
#[must_use = "the stream, wired limit, and latency activity are in force only while this lives"]
pub struct GenerationSession {
    // Drop order: synchronize & restore the stream first, then restore the
    // wired memory limit, then release the latency-critical OS activity.
    _stream: crate::inline_array::GenerationStream,
    _wired: crate::inline_array::WiredLimit,
    _latency: crate::memory::LatencyGuard,
}

impl GenerationSession {
    /// Enter the generation stream, raise the wired limit, and acquire the
    /// latency-critical activity guard.
    pub fn enter() -> Self {
        Self {
            _stream: crate::inline_array::GenerationStream::enter(),
            _wired: crate::inline_array::WiredLimit::max(),
            _latency: crate::memory::LatencyGuard::for_generation(),
        }
    }

    /// Whether this session currently holds an active OS latency-critical
    /// activity guard.
    #[inline]
    pub fn is_latency_guard_active(&self) -> bool {
        self._latency.is_active()
    }
}

/// The asynchronously-primed first decode token paired with the live
/// [`GenerationSession`] that queued it.
///
/// Passing this directly from [`prime_generation`] into
/// [`generate_from_primed_sample`] keeps the generation stream, wired memory
/// limit, and latency assertion continuously active across the handoff so
/// step 0's `async_eval_ref()` overlaps with step 1's graph enqueue instead of
/// stalling on a premature session drop.
#[must_use = "holds the active GenerationSession and primed async token"]
pub struct PrimedSample {
    // Declared before `current_y` so dropping `PrimedSample` directly
    // synchronizes and restores the default stream before dropping `current_y`.
    session: GenerationSession,
    /// The asynchronously evaluated first decode token (`[1]`).
    pub current_y: InlineArray,
}

impl PrimedSample {
    /// Inspect the primed token without dropping the active session.
    #[inline]
    pub fn token(&self) -> &InlineArray {
        &self.current_y
    }

    /// Whether the underlying [`GenerationSession`] holds an active OS latency guard.
    #[inline]
    pub fn is_latency_guard_active(&self) -> bool {
        self.session.is_latency_guard_active()
    }

    /// End the session (synchronizing and restoring defaults) and return the
    /// primed token array.
    #[inline]
    pub fn into_token(self) -> InlineArray {
        let Self { session, current_y } = self;
        drop(session);
        current_y
    }
}

/// Shared generation-session setup for native decode loops.
///
/// `mlx::core::enable_compile()` was benchmarked and shown to regress decode
/// throughput on the active native paths, so the canonical runtime path keeps
/// it disabled here.
fn begin_generation_session_impl(reset_peak_memory: bool) -> GenerationSession {
    crate::inline_array::clear_cache();
    if reset_peak_memory {
        crate::inline_array::reset_peak_memory();
    }
    GenerationSession::enter()
}

/// Clear the allocator's cache, reset its peak and enter a
/// [`GenerationSession`].
pub fn begin_generation_session(_tag: &str, _model_dtype: i32) -> GenerationSession {
    begin_generation_session_impl(true)
}

/// [`begin_generation_session`] keeping the allocator's peak.
pub fn begin_generation_session_preserve_peak(_tag: &str, _model_dtype: i32) -> GenerationSession {
    begin_generation_session_impl(false)
}

/// Prime a decode loop by entering a [`GenerationSession`], preparing the
/// cache, running one forward step, and asynchronously sampling the first
/// decode token.
///
/// Returns a [`PrimedSample`] carrying both the primed async token and the
/// live [`GenerationSession`] so [`generate_from_primed_sample`] continues on
/// the same generation stream without a mid-handoff stall or wired-limit reset.
#[allow(clippy::too_many_arguments)]
pub fn prime_generation<Weights, Cache>(
    tag: &str,
    model_dtype: i32,
    weights: &Weights,
    cache: &mut Cache,
    first_token: u32,
    sampler: &mut DecodeSampler,
    reset_peak_memory: bool,
    log_session: bool,
    prepare_cache: impl FnMut(&mut Cache),
    forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> PrimedSample {
    let _ = (tag, model_dtype, log_session);
    let primed = prepare_generation_sample(
        weights,
        cache,
        first_token,
        sampler,
        reset_peak_memory,
        prepare_cache,
        forward_step,
    );
    primed.current_y.async_eval_ref();
    primed
}

/// Build the first decode graph. The caller submits it on the session's
/// stream, choosing checked or unchecked submission.
pub fn prepare_generation_sample<Weights, Cache>(
    weights: &Weights,
    cache: &mut Cache,
    first_token: u32,
    sampler: &mut DecodeSampler,
    reset_peak_memory: bool,
    mut prepare_cache: impl FnMut(&mut Cache),
    mut forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> PrimedSample {
    if reset_peak_memory {
        crate::inline_array::reset_peak_memory();
    }
    let session = GenerationSession::enter();
    prepare_cache(cache);
    // Clear prefill temporaries once after `prepare_cache` (skipping if the
    // engine's `prepare_cache` already cleared the cache or clearing is disabled).
    if !crate::env_flag::env_flag!("PMETAL_SKIP_CLEAR_CACHE")
        && crate::inline_array::get_cache_memory() > 0
    {
        crate::inline_array::clear_cache();
    }

    let input_token = InlineArray::from_i32(first_token as i32).reshape(&[1, 1]);
    let logits = forward_step(weights, &input_token, cache);
    let logits_2d = logits.squeeze(1);
    let current_y = sampler.sample(&logits_2d);
    PrimedSample { session, current_y }
}

/// Continue generation from an already-primed async sample, drawing every
/// token with `sampler` (the one that drew `primed.current_y`).
///
/// `on_token` sees each token as it is drawn and returns `false` to stop
/// after it. The tokens returned are all those `on_token` saw, the one it
/// stopped on included: a caller that refuses a token it does not want in
/// its output, such as a stop token, takes it off the end.
#[allow(clippy::too_many_arguments)]
pub fn generate_from_primed_sample<Weights, Cache>(
    tag: &str,
    weights: &Weights,
    cache: &mut Cache,
    primed: PrimedSample,
    max_tokens: usize,
    sampler: DecodeSampler,
    log_stats: bool,
    on_token: impl FnMut(u32) -> bool,
    forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> (Vec<u32>, Option<DecodeMetrics>) {
    decode_from_primed_sample(
        tag,
        weights,
        cache,
        primed,
        max_tokens,
        sampler,
        log_stats,
        on_token,
        forward_step,
        std::time::Instant::now,
        InlineArray::item_u32,
    )
}

/// [`generate_from_primed_sample`]'s loop, with the clock its step times
/// are read from (`now`) and the readback of each token (`read`) passed in,
/// so a test can see where a step's time starts and ends.
#[allow(clippy::too_many_arguments)]
fn decode_from_primed_sample<Weights, Cache>(
    tag: &str,
    weights: &Weights,
    cache: &mut Cache,
    primed: PrimedSample,
    max_tokens: usize,
    sampler: DecodeSampler,
    log_stats: bool,
    mut on_token: impl FnMut(u32) -> bool,
    forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
    now: impl FnMut() -> std::time::Instant,
    mut read: impl FnMut(&InlineArray) -> u32,
) -> (Vec<u32>, Option<DecodeMetrics>) {
    let mut collected = Vec::new();
    let res = try_decode_from_primed_sample(
        tag,
        weights,
        cache,
        primed,
        max_tokens,
        sampler,
        log_stats,
        |tok| {
            collected.push(tok);
            on_token(tok)
        },
        forward_step,
        now,
        InlineArray::try_async_eval_ref,
        InlineArray::try_eval,
        |y| {
            let tok = read(y);
            crate::check_unobserved_error().map(|()| tok)
        },
    );
    match res {
        Ok(out) => out,
        Err(err) => {
            tracing::error!(tag, error = %err, "aborting decode loop on runtime error (refusing to emit placeholder token 0)");
            (collected, None)
        }
    }
}

/// Checked counterpart to [`generate_from_primed_sample`]: verifies async
/// evaluation submission, initial evaluation, and every token readback,
/// returning `Err` immediately on failure without emitting a placeholder `0`.
#[allow(clippy::too_many_arguments)]
pub fn try_generate_from_primed_sample<Weights, Cache>(
    tag: &str,
    weights: &Weights,
    cache: &mut Cache,
    primed: PrimedSample,
    max_tokens: usize,
    sampler: DecodeSampler,
    log_stats: bool,
    on_token: impl FnMut(u32) -> bool,
    forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
) -> crate::RuntimeResult<(Vec<u32>, Option<DecodeMetrics>)> {
    try_decode_from_primed_sample(
        tag,
        weights,
        cache,
        primed,
        max_tokens,
        sampler,
        log_stats,
        on_token,
        forward_step,
        std::time::Instant::now,
        InlineArray::try_async_eval_ref,
        InlineArray::try_eval,
        InlineArray::try_item_u32,
    )
}

/// [`try_generate_from_primed_sample`]'s loop with clock, eval, and readback
/// seams for deterministic unit tests.
#[allow(clippy::too_many_arguments)]
fn try_decode_from_primed_sample<Weights, Cache>(
    tag: &str,
    weights: &Weights,
    cache: &mut Cache,
    primed: PrimedSample,
    max_tokens: usize,
    mut sampler: DecodeSampler,
    log_stats: bool,
    mut on_token: impl FnMut(u32) -> bool,
    mut forward_step: impl FnMut(&Weights, &InlineArray, &mut Cache) -> InlineArray,
    mut now: impl FnMut() -> std::time::Instant,
    mut async_submit: impl FnMut(&InlineArray) -> crate::RuntimeResult<()>,
    mut sync_eval: impl FnMut(&InlineArray) -> crate::RuntimeResult<()>,
    mut try_read: impl FnMut(&InlineArray) -> crate::RuntimeResult<u32>,
) -> crate::RuntimeResult<(Vec<u32>, Option<DecodeMetrics>)> {
    // Keep the handed-off session alive on the generation stream until the loop
    // finishes, whichever way it exits. `_session` is declared after `current_y`
    // so Rust drops `_session` first (synchronizing the stream and restoring
    // the default stream) before `current_y`, `sampler`, and the caller's
    // weights/cache are dropped.
    let mut current_y = primed.current_y;
    let _session = primed.session;
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut step_times = Vec::new();

    for step in 0..max_tokens {
        let t_step = log_stats.then(&mut now);
        let next_y = if step + 1 < max_tokens {
            let next_input = current_y.reshape(&[1, 1]);
            let next_logits = forward_step(weights, &next_input, cache);
            let next_logits_2d = next_logits.squeeze(1);
            let next_y = sampler.sample(&next_logits_2d);

            trace_decode_graph(tag, step, &next_logits_2d, &next_y);
            async_submit(&next_y)?;
            Some(next_y)
        } else {
            None
        };

        if step == 0 {
            sync_eval(&current_y)?;
        }
        let token_val = try_read(&current_y)?;
        crate::check_unobserved_error()?;
        if let Some(start) = t_step {
            step_times.push(now().duration_since(start));
        }

        tokens.push(token_val);
        if !on_token(token_val) {
            break;
        }
        let Some(next_y) = next_y else {
            break;
        };
        current_y = next_y;

        if step % 256 == 255 {
            crate::inline_array::clear_cache();
        }
    }

    let metrics = if log_stats {
        DecodeMetrics::from_step_times(&step_times)
    } else {
        None
    };

    Ok((tokens, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(steps: &[u64]) -> Vec<std::time::Duration> {
        steps
            .iter()
            .map(|&m| std::time::Duration::from_millis(m))
            .collect()
    }

    /// The first step is the warm-up in the order the steps ran, however fast
    /// the steps after it are: ten fast steps that come first are measured,
    /// not dropped as if they were the warm-up.
    #[test]
    fn decode_metrics_leave_out_the_first_step_in_time_order() {
        let mut steps = vec![40];
        steps.extend([2; 10]);
        steps.extend([10; 10]);
        let m = DecodeMetrics::from_step_times(&ms(&steps)).unwrap();
        assert_eq!(m.measured_steps, 20);
        assert!((m.avg_step_ms - 6.0).abs() < 1e-9, "avg {}", m.avg_step_ms);
        assert!(
            (m.tok_per_sec - 1000.0 / 6.0).abs() < 1e-9,
            "rate {}",
            m.tok_per_sec
        );
        assert!((m.p50_step_ms - 10.0).abs() < 1e-9, "p50 {}", m.p50_step_ms);
    }

    #[test]
    fn decode_metrics_need_a_step_after_the_warm_up() {
        assert!(DecodeMetrics::from_step_times(&[]).is_none());
        assert!(DecodeMetrics::from_step_times(&ms(&[5])).is_none());
        let m = DecodeMetrics::from_step_times(&ms(&[5, 3])).unwrap();
        assert_eq!(m.measured_steps, 1);
        assert!((m.avg_step_ms - 3.0).abs() < 1e-9);
    }

    /// A decode step runs from the start of its iteration, through queueing
    /// the next forward, to its token's readback, and leaves the callback out,
    /// as the shared engine's steps do. The wait for the GPU happens in the
    /// readback, so a step timed only to the queueing leaves it out.
    #[test]
    fn a_decode_step_is_timed_through_its_tokens_readback() {
        use std::cell::{Cell, RefCell};
        use std::time::{Duration, Instant};

        // A clock that moves only as the loop's parts say they take time.
        let start = Instant::now();
        let elapsed = Cell::new(Duration::ZERO);
        let events = RefCell::new(Vec::new());
        let happen = |event: &'static str, takes_ms: u64| {
            events.borrow_mut().push(event);
            elapsed.set(elapsed.get() + Duration::from_millis(takes_ms));
        };
        let (tokens, metrics) = decode_from_primed_sample(
            "TEST",
            &(),
            &mut (),
            PrimedSample {
                session: GenerationSession::enter(),
                current_y: InlineArray::from_i32(2).reshape(&[1]),
            },
            4,
            DecodeSampler::new(SamplingParams::new(0.0), &[]),
            true,
            |_| {
                happen("token", 5);
                true
            },
            |_, _, _| {
                happen("forward", 0);
                // Logits whose argmax is token 2.
                InlineArray::from_f32_slice(&[0.0, 1.0, 3.0, 2.0], &[1, 1, 4])
            },
            || {
                happen("clock", 0);
                start + elapsed.get()
            },
            |y| {
                happen("read", 10);
                y.item_u32()
            },
        );
        assert_eq!(tokens, [2, 2, 2, 2]);
        let queueing = ["clock", "forward", "read", "clock", "token"];
        let last = ["clock", "read", "clock", "token"];
        let want: Vec<&str> = queueing.repeat(3).into_iter().chain(last).collect();
        assert_eq!(*events.borrow(), want);
        // Four steps of 10 ms each, the readback's, without the callback's
        // 5 ms; the first is the warm-up.
        let m = metrics.unwrap();
        assert_eq!(m.measured_steps, 3);
        assert!((m.avg_step_ms - 10.0).abs() < 1e-9, "avg {}", m.avg_step_ms);
        assert!((m.p50_step_ms - 10.0).abs() < 1e-9, "p50 {}", m.p50_step_ms);
    }

    #[test]
    fn try_decode_returns_err_without_emitting_placeholder_token_zero() {
        let mut emitted = Vec::new();
        let mut reads = 0usize;
        let res = try_decode_from_primed_sample(
            "TEST",
            &(),
            &mut (),
            PrimedSample {
                session: GenerationSession::enter(),
                current_y: InlineArray::from_i32(7).reshape(&[1]),
            },
            4,
            DecodeSampler::new(SamplingParams::new(0.0), &[]),
            false,
            |tok| {
                emitted.push(tok);
                true
            },
            |_, _, _| InlineArray::from_f32_slice(&[0.0, 1.0, 3.0, 2.0], &[1, 1, 4]),
            std::time::Instant::now,
            InlineArray::try_async_eval_ref,
            InlineArray::try_eval,
            |y| {
                let idx = reads;
                reads += 1;
                if idx == 1 {
                    // Inject a real C++ bridge error (non-scalar readback) after token 0.
                    let bad = InlineArray::from_f32_slice(&[1.0, 2.0], &[2]);
                    bad.try_item_u32()
                } else {
                    y.try_item_u32()
                }
            },
        );
        assert!(res.is_err(), "expected bridge error to propagate");
        assert_eq!(emitted, vec![7], "must not emit placeholder token 0");
        crate::check_unobserved_error().expect("error was observed and cleared");
    }

    #[test]
    fn try_decode_propagates_async_submit_and_initial_eval_errors() {
        let mut emitted = Vec::new();
        let res = try_decode_from_primed_sample(
            "TEST",
            &(),
            &mut (),
            PrimedSample {
                session: GenerationSession::enter(),
                current_y: InlineArray::from_i32(5).reshape(&[1]),
            },
            3,
            DecodeSampler::new(SamplingParams::new(0.0), &[]),
            false,
            |tok| {
                emitted.push(tok);
                true
            },
            |_, _, _| InlineArray::from_f32_slice(&[0.0, 1.0, 3.0, 2.0], &[1, 1, 4]),
            std::time::Instant::now,
            |_| {
                Err(crate::RuntimeError::CxxException(
                    "async submit failed".into(),
                ))
            },
            InlineArray::try_eval,
            InlineArray::try_item_u32,
        );
        assert!(res.is_err());
        assert!(
            emitted.is_empty(),
            "must not emit any token on async submit failure"
        );

        let mut emitted = Vec::new();
        let res = try_decode_from_primed_sample(
            "TEST",
            &(),
            &mut (),
            PrimedSample {
                session: GenerationSession::enter(),
                current_y: InlineArray::from_i32(5).reshape(&[1]),
            },
            1,
            DecodeSampler::new(SamplingParams::new(0.0), &[]),
            false,
            |tok| {
                emitted.push(tok);
                true
            },
            |_, _, _| InlineArray::from_f32_slice(&[0.0, 1.0, 3.0, 2.0], &[1, 1, 4]),
            std::time::Instant::now,
            InlineArray::try_async_eval_ref,
            |_| {
                Err(crate::RuntimeError::CxxException(
                    "initial eval failed".into(),
                ))
            },
            InlineArray::try_item_u32,
        );
        assert!(res.is_err());
        assert!(
            emitted.is_empty(),
            "must not emit any token on initial eval failure"
        );
    }

    /// n tokens span n - 1 intervals from the first to the last.
    #[test]
    fn the_decode_rate_counts_the_intervals_between_tokens() {
        let secs = std::time::Duration::from_secs;
        assert_eq!(decode_rate(0, secs(1)), None);
        assert_eq!(decode_rate(1, secs(1)), None);
        assert_eq!(decode_rate(2, std::time::Duration::ZERO), None);
        assert_eq!(decode_rate(5, secs(2)), Some(2.0));
        assert_eq!(decode_rate(101, secs(4)), Some(25.0));
    }

    #[test]
    fn scalar_like_matches_reference_dtype() {
        let like = InlineArray::from_f32(1.0).as_dtype(crate::compat::Dtype::Bfloat16.as_i32());
        let scalar = scalar_f32_like(0.5, &like);
        assert_eq!(scalar.dtype_raw(), like.dtype_raw());
        let scalar_f32 = scalar.as_dtype(crate::compat::Dtype::Float32.as_i32());
        scalar_f32.eval();
        assert_eq!(scalar_f32.item_f32(), 0.5);
    }

    #[test]
    fn prompt_tokens_to_input_uses_single_batch_i32_layout() {
        let prompt = prompt_tokens_to_input(&[11, 22, 33]);
        assert_eq!(prompt.shape(), &[1, 3]);
        assert_eq!(prompt.dtype_raw(), crate::compat::Dtype::Int32.as_i32());
    }

    #[test]
    fn last_token_logits_selects_final_sequence_position() {
        let logits = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3]);
        let last = last_token_logits(&logits);
        assert_eq!(last.shape(), &[1, 3]);
        let first = last.slice(&[0, 0], &[1, 1]).item_f32();
        let third = last.slice(&[0, 2], &[1, 3]).reshape(&[1]).item_f32();
        assert_eq!(first, 4.0);
        assert_eq!(third, 6.0);
    }

    #[test]
    fn last_token_hidden_keeps_the_sequence_axis() {
        let hidden = InlineArray::from_f32_slice(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            &[2, 3, 2],
        );
        let last = last_token_hidden(&hidden);
        assert_eq!(last.shape(), &[2, 1, 2]);
        let mut last = last.reshape(&[4]);
        assert_eq!(last.to_f32_vec(4).unwrap(), [5.0, 6.0, 11.0, 12.0]);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// The slices are the gathers they replace, element for element.
    #[test]
    fn last_position_slices_equal_the_gather_of_the_last_index() {
        use crate::compat::ops::select_axis;
        let x = crate::compat::random::normal_keyed(
            &[1, 5, 7],
            crate::compat::Dtype::Float32,
            Some(&draw_key(3, 0)),
        );
        let values = |a: InlineArray| {
            let mut a = a.reshape(&[-1]);
            let n = a.size();
            a.to_f32_vec(n).unwrap()
        };
        assert_eq!(
            values(last_token_logits(&x)),
            values(select_axis(&x, 4, 1)),
            "last_token_logits"
        );
        assert_eq!(last_token_hidden(&x).shape(), &[1, 1, 7]);
        assert_eq!(
            values(last_token_hidden(&x)),
            values(select_axis(&x, 4, 1).reshape(&[1, 1, -1])),
            "last_token_hidden"
        );
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// The passes take the prompt in order, each the size asked for but the
    /// last, which takes the rest; each sees the cache the ones before it
    /// filled; and what comes back is the last pass's result alone.
    #[test]
    fn prefill_last_logits_runs_the_passes_in_order_and_returns_the_last() {
        let tokens: Vec<u32> = (10..20).collect();
        for (chunk, passes) in [(1, 10), (3, 4), (4, 3), (10, 1), (11, 1), (usize::MAX, 1)] {
            let mut cache: Vec<u32> = Vec::new();
            let mut sizes = Vec::new();
            let logits = prefill_last_logits(&(), &mut cache, &tokens, chunk, |_, part, cache| {
                let mut part = part.reshape(&[-1]);
                let n = part.size();
                let ids: Vec<u32> = part
                    .to_f32_vec(n)
                    .unwrap()
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                sizes.push(ids.len());
                cache.extend(&ids);
                // The cache so far, and the pass's own last token.
                InlineArray::from_f32_slice(
                    &[cache.len() as f32, *ids.last().unwrap() as f32],
                    &[1, 2],
                )
            });
            assert_eq!(sizes.len(), passes, "chunk {chunk}");
            assert!(
                sizes[..passes - 1].iter().all(|&s| s == chunk),
                "chunk {chunk}: {sizes:?}"
            );
            assert_eq!(cache, tokens, "chunk {chunk}: tokens in order");
            assert_eq!(values(&logits), [10.0, 19.0], "chunk {chunk}");
        }
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    #[should_panic(expected = "at least one token")]
    fn prefill_last_logits_refuses_an_empty_prompt() {
        prefill_last_logits(&(), &mut (), &[], 8, |_, _, _| InlineArray::from_f32(0.0));
    }

    #[test]
    fn greedy_token_is_the_argmax_of_the_last_axis() {
        let logits = InlineArray::from_f32_slice(&[0.5, -1.0, 3.0, 2.0], &[1, 4]);
        assert_eq!(greedy_token(&logits), 2);
        let flat = InlineArray::from_f32_slice(&[9.0, -1.0, 3.0], &[3]);
        assert_eq!(greedy_token(&flat), 0);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    fn values(array: &InlineArray) -> Vec<f32> {
        let mut array = array.reshape(&[-1]);
        let n = array.size();
        array.to_f32_vec(n).unwrap()
    }

    fn token(id: u32) -> InlineArray {
        InlineArray::from_slice(&[id], &[1])
    }

    /// Repetition over the prompt and the generated tokens, then frequency
    /// and presence over the generated ones, worked out by hand:
    ///
    /// | token | logit | in prompt | generated | penalized                  |
    /// |-------|-------|-----------|-----------|----------------------------|
    /// | 0     |  2.0  |           |           |  2.0                       |
    /// | 1     | -1.0  | yes       |           | -1.0 * 2 = -2.0            |
    /// | 2     |  0.5  |           | twice     |  0.5 / 2 - (2 * 0.5 + 0.25) = -1.0 |
    /// | 3     | -3.0  |           |           | -3.0                       |
    /// | 4     |  4.0  | twice     | once      |  4.0 / 2 - (0.5 + 0.25) = 1.25 |
    /// | 5     |  1.0  |           |           |  1.0                       |
    ///
    /// Token 99 of the prompt is past the vocabulary and penalizes nothing.
    #[test]
    fn penalties_match_hand_computed_logits() {
        let logits = InlineArray::from_f32_slice(&[2.0, -1.0, 0.5, -3.0, 4.0, 1.0], &[1, 6]);
        let mut penalties = DecodePenalties::new(2.0, 0.5, 0.25, &[1, 4, 4, 99]).unwrap();
        // Recorded before the first logits fix the vocabulary.
        penalties.record(&token(2));
        assert_eq!(
            values(&penalties.apply(&logits)),
            [2.0, -2.0, 0.25 - 0.75, -3.0, 2.0, 1.0]
        );
        penalties.record(&token(4));
        penalties.record(&token(2));
        let penalized = penalties.apply(&logits);
        assert_eq!(
            penalized.dtype_raw(),
            crate::compat::Dtype::Float32.as_i32()
        );
        assert_eq!(values(&penalized), [2.0, -2.0, -1.0, -3.0, 1.25, 1.0]);

        // bf16 logits come out penalized in f32.
        let bf16 = logits.as_dtype(crate::compat::Dtype::Bfloat16.as_i32());
        assert_eq!(
            values(&penalties.apply(&bf16)),
            [2.0, -2.0, -1.0, -3.0, 1.25, 1.0]
        );
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// A clone records on its own: what a speculative decoder records on a
    /// clone for its drafts leaves the original's history as it was.
    #[test]
    fn a_clone_keeps_its_own_history() {
        let logits = InlineArray::from_f32_slice(&[1.0, 1.0, 1.0], &[1, 3]);
        let mut committed = DecodePenalties::new(1.0, 1.0, 0.0, &[]).unwrap();
        committed.record_id(0);
        assert_eq!(values(&committed.apply(&logits)), [0.0, 1.0, 1.0]);

        let mut drafting = committed.clone();
        drafting.record_id(1);
        drafting.record_id(0);
        assert_eq!(values(&drafting.apply(&logits)), [-1.0, 0.0, 1.0]);
        assert_eq!(values(&committed.apply(&logits)), [0.0, 1.0, 1.0]);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn no_penalty_means_no_penalties() {
        assert!(DecodePenalties::new(1.0, 0.0, 0.0, &[1, 2, 3]).is_none());
        assert!(DecodePenalties::new(1.0, 0.0, 0.1, &[]).is_some());
    }

    /// A greedy sampler takes every token it draws into the penalties
    /// before the next draw, without the host reading the token first.
    #[test]
    fn the_sampler_penalizes_the_tokens_it_drew() {
        let logits = InlineArray::from_f32_slice(&[3.0, 2.9, 0.0], &[1, 3]);
        let params = SamplingParams {
            repetition_penalty: 1.1,
            ..SamplingParams::new(0.0)
        };
        let mut sampler = DecodeSampler::new(params, &[0]);
        // The prompt's token 0: 3.0 / 1.1 < 2.9.
        let first = sampler.sample(&logits);
        // Both seen: 3.0 / 1.1 > 2.9 / 1.1.
        let second = sampler.sample(&logits);
        assert_eq!((first.item_u32(), second.item_u32()), (1, 0));

        let mut plain = DecodeSampler::new(SamplingParams::new(0.0), &[0]);
        assert_eq!(plain.sample(&logits).item_u32(), 0);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// Which tokens of the distribution `probs` [`filtered_log_probs`]
    /// keeps under `params`, and their probabilities renormalized.
    fn kept(probs: &[f32], params: &SamplingParams) -> Vec<Option<f32>> {
        let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        let lp = filtered_log_probs(
            &InlineArray::from_f32_slice(&logits, &[1, probs.len() as i32]),
            params,
        );
        let lp = lp.subtract(&lp.logsumexp(-1, true));
        lp.eval();
        crate::check_unobserved_error().expect("no bridge op failed");
        lp.as_slice::<f32>()
            .iter()
            .map(|&v| (v > f32::NEG_INFINITY).then(|| v.exp()))
            .collect()
    }

    fn sampling(temperature: f32) -> SamplingParams {
        SamplingParams::new(temperature)
    }

    fn kept_ids(probs: &[f32], params: &SamplingParams) -> Vec<usize> {
        kept(probs, params)
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|_| i))
            .collect()
    }

    /// Temperature comes first, as transformers applies its warpers, so
    /// top-p reads the tempered distribution: at 0.5, `[0.5, 0.3, 0.2]`
    /// becomes `[0.66, 0.24, 0.11]`, whose top 0.6 is the first token alone.
    #[test]
    fn top_p_reads_the_tempered_distribution() {
        let probs = [0.5, 0.3, 0.2];
        let top_p = |t| SamplingParams {
            top_p: 0.6,
            ..sampling(t)
        };
        assert_eq!(kept_ids(&probs, &top_p(1.0)), [0, 1]);
        assert_eq!(kept_ids(&probs, &top_p(0.5)), [0]);
        let only = kept(&probs, &top_p(0.5));
        assert!((only[0].unwrap() - 1.0).abs() < 1e-6);
    }

    /// Top-k keeps every token tied with the k-th, and top-p then reads
    /// what top-k kept, renormalized: `[0.4, 0.3]` is `[0.57, 0.43]`, which
    /// top 0.6 keeps whole.
    #[test]
    fn top_k_keeps_ties_and_top_p_renormalizes_after_it() {
        let tied = [0.3, 0.3, 0.3, 0.1];
        let top_k = |k| SamplingParams {
            top_k: k,
            ..sampling(1.0)
        };
        assert_eq!(kept_ids(&tied, &top_k(2)), [0, 1, 2]);
        assert_eq!(kept_ids(&tied, &top_k(4)), [0, 1, 2, 3]);

        let probs = [0.4, 0.3, 0.2, 0.1];
        let both = SamplingParams {
            top_k: 2,
            top_p: 0.6,
            ..sampling(1.0)
        };
        assert_eq!(kept_ids(&probs, &both), [0, 1]);
        let renormalized = kept(&probs, &both);
        assert!((renormalized[0].unwrap() - 4.0 / 7.0).abs() < 1e-6);
    }

    /// Top-p drops the least likely tokens while their total is at most
    /// `1 - p`, always keeping the most likely one; on a tie at the cut it
    /// keeps every token as likely as the last one kept.
    #[test]
    fn top_p_keeps_the_most_likely_token_and_ties_at_the_cut() {
        let top_p = |p| SamplingParams {
            top_p: p,
            ..sampling(1.0)
        };
        // Ascending totals 0.1, 0.3, 0.6: at p = 0.65 the first two are at
        // most 0.35.
        assert_eq!(kept_ids(&[0.4, 0.3, 0.2, 0.1], &top_p(0.65)), [0, 1]);
        assert_eq!(kept_ids(&[0.9, 0.1], &top_p(1e-6)), [0]);
        assert_eq!(kept_ids(&[0.25; 4], &top_p(0.5)), [0, 1, 2, 3]);
    }

    /// Min-p keeps the tokens at least `min_p` times as likely as the most
    /// likely, after the temperature: `[0.5, 0.3, 0.15, 0.05]` at 0.4 keeps
    /// two, and at temperature 2 (ratios 1, 0.77, 0.55, 0.32) three.
    #[test]
    fn min_p_scales_with_the_most_likely_token_after_the_temperature() {
        let min_p = |t| SamplingParams {
            min_p: 0.4,
            ..sampling(t)
        };
        let probs = [0.5, 0.3, 0.15, 0.05];
        assert_eq!(kept_ids(&probs, &min_p(1.0)), [0, 1]);
        assert_eq!(kept_ids(&probs, &min_p(2.0)), [0, 1, 2]);
    }

    /// The filters run on `[B, vocab]` rows independently and in f32,
    /// whatever the logits' dtype.
    #[test]
    fn the_filters_run_per_row_in_f32() {
        let logits = InlineArray::from_f32_slice(&[0.0, 1.0, 2.0, 2.0, 1.0, 0.0], &[2, 3])
            .as_dtype(crate::compat::Dtype::Bfloat16.as_i32());
        let params = SamplingParams {
            top_k: 1,
            ..sampling(0.7)
        };
        let lp = filtered_log_probs(&logits, &params);
        assert_eq!(lp.dtype_raw(), crate::compat::Dtype::Float32.as_i32());
        lp.eval();
        let finite: Vec<bool> = lp.as_slice::<f32>().iter().map(|v| v.is_finite()).collect();
        assert_eq!(finite, [false, false, true, true, false, false]);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// The probabilities of `logits` under `sampler`, read without drawing.
    fn probabilities(sampler: &mut DecodeSampler, logits: &[f32]) -> Vec<f32> {
        let row = InlineArray::from_f32_slice(logits, &[1, logits.len() as i32]);
        let lp = sampler.log_probs(&row);
        lp.eval();
        crate::check_unobserved_error().expect("no bridge op failed");
        lp.as_slice::<f32>().iter().map(|v| v.exp()).collect()
    }

    /// A bias is added to the logits after the penalties: a ban keeps its
    /// full size where a penalty before it would have divided it down.
    #[test]
    fn the_logit_bias_shifts_the_logits_after_the_penalties() {
        let logits = InlineArray::from_f32_slice(&[3.0, 2.0, 0.0, 0.0], &[1, 4]);
        let sampler = |bias: Vec<(u32, f32)>, repetition: f32| {
            DecodeSampler::new(
                SamplingParams {
                    logit_bias: bias,
                    repetition_penalty: repetition,
                    ..SamplingParams::new(0.0)
                },
                &[0],
            )
        };
        // Greedy: the banned top token gives way to the next.
        assert_eq!(
            sampler(vec![(0, -100.0)], 1.0).sample(&logits).item_u32(),
            1
        );
        // A boost forces a token the model gave nothing, and a token
        // outside the vocabulary is ignored.
        assert_eq!(
            sampler(vec![(3, 100.0), (99, 100.0)], 1.0)
                .sample(&logits)
                .item_u32(),
            3
        );
        // Penalty first: 3 / 2 = 1.5, then the bias 0.75: 2.25 beats 2.0.
        assert_eq!(sampler(vec![(0, 0.75)], 2.0).sample(&logits).item_u32(), 0);
        assert_eq!(sampler(vec![(0, 0.25)], 2.0).sample(&logits).item_u32(), 1);
        // A bias of zero is no bias.
        assert!(LogitBias::new(&[(1, 0.0)]).is_none());
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// An allowed set is the only thing a sampled generation can emit, and
    /// the distribution it reports is the model's, renormalized over the set.
    #[test]
    fn allowed_tokens_are_all_a_generation_can_emit() {
        let logits = [2.0f32, 1.0, 0.5, 3.0, -1.0];
        let allowed = || Box::new(AllowedTokens::new(&[1, 2, 4])) as Box<dyn LogitsProcessor>;
        let mut greedy =
            DecodeSampler::new(SamplingParams::new(0.0), &[]).with_processor(allowed());
        let row = InlineArray::from_f32_slice(&logits, &[1, 5]);
        assert_eq!(greedy.sample(&row).item_u32(), 1);

        let mut sampler = DecodeSampler::new(
            SamplingParams {
                seed: Some(5),
                ..SamplingParams::new(1.0)
            },
            &[],
        )
        .with_processor(allowed());
        let p = probabilities(&mut sampler, &logits);
        let z: f32 = [1.0f32, 0.5, -1.0].iter().map(|l| l.exp()).sum();
        for (token, want) in [
            (0, 0.0),
            (3, 0.0),
            (1, 1.0f32.exp() / z),
            (2, 0.5f32.exp() / z),
        ] {
            assert!(
                (p[token] - want).abs() < 1e-5,
                "token {token}: {}",
                p[token]
            );
        }
        for _ in 0..300 {
            let token = sampler.sample(&row).item_u32();
            assert!([1, 2, 4].contains(&token), "drew {token}");
        }
        // Nothing allowed that the vocabulary has leaves the logits alone.
        let mut none = DecodeSampler::new(SamplingParams::new(0.0), &[])
            .with_processor(Box::new(AllowedTokens::new(&[99])));
        assert_eq!(none.sample(&row).item_u32(), 3);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// Only an even token may follow an odd one and the reverse: a grammar in
    /// miniature, whose state is the last token the sampler recorded.
    #[derive(Clone)]
    struct Alternating {
        last: Option<u32>,
    }

    impl LogitsProcessor for Alternating {
        fn process(&mut self, logits_2d: &InlineArray) -> InlineArray {
            let vocab = logits_2d.dim(-1) as u32;
            let legal: Vec<u32> = (0..vocab)
                .filter(|t| self.last.is_none_or(|l| t % 2 != l % 2))
                .collect();
            AllowedTokens::new(&legal).process(logits_2d)
        }

        fn accept(&mut self, token: u32) {
            self.last = Some(token);
        }

        fn needs_host_tokens(&self) -> bool {
            true
        }

        fn fork(&self) -> Box<dyn LogitsProcessor> {
            Box::new(self.clone())
        }
    }

    /// A processor that follows the generation sees every token in order,
    /// and a fork follows its own tokens without touching the original.
    #[test]
    fn a_stateful_processor_follows_the_tokens_the_sampler_records() {
        let logits = InlineArray::from_f32_slice(&[1.0; 6], &[1, 6]);
        let params = SamplingParams {
            seed: Some(9),
            ..SamplingParams::new(1.0)
        };
        let mut sampler =
            DecodeSampler::new(params, &[]).with_processor(Box::new(Alternating { last: None }));
        assert!(sampler.needs_host_tokens());
        let mut tokens = Vec::new();
        for _ in 0..12 {
            tokens.push(sampler.sample(&logits).item_u32());
        }
        assert!(
            tokens.windows(2).all(|w| w[0] % 2 != w[1] % 2),
            "{tokens:?}"
        );

        // The fork continues from the same state; recording a token of the
        // same parity as the last on it (which the grammar would refuse)
        // moves only its own state.
        let last = *tokens.last().unwrap();
        let mut fork = sampler.fork();
        fork.record_id(last + 2);
        let from_original = probabilities(&mut sampler, &[1.0; 6]);
        let from_fork = probabilities(&mut fork, &[1.0; 6]);
        let only = |p: &[f32], parity: u32| {
            p.iter()
                .enumerate()
                .all(|(t, &p)| (p > 0.0) == (t as u32 % 2 == parity))
        };
        assert!(only(&from_original, 1 - last % 2), "{from_original:?}");
        assert!(only(&from_fork, 1 - last % 2), "{from_fork:?}");
        let odd_fork = {
            let mut f = sampler.fork();
            f.record_id(last + 1);
            probabilities(&mut f, &[1.0; 6])
        };
        assert!(only(&odd_fork, last % 2), "{odd_fork:?}");
        assert!(only(&from_original, 1 - last % 2), "original untouched");
    }

    /// Records the order of the tokens it is told, and how many it has been
    /// told, where the test can see.
    struct Tally {
        told: std::sync::Arc<std::sync::Mutex<Vec<u32>>>,
    }

    impl LogitsProcessor for Tally {
        fn process(&mut self, logits_2d: &InlineArray) -> InlineArray {
            logits_2d.clone()
        }

        fn accept(&mut self, token: u32) {
            self.told.lock().unwrap().push(token);
        }

        fn needs_host_tokens(&self) -> bool {
            true
        }

        fn fork(&self) -> Box<dyn LogitsProcessor> {
            Box::new(Tally {
                told: std::sync::Arc::clone(&self.told),
            })
        }
    }

    /// A token is read back for the processors that follow the generation
    /// when the next step needs them, not when it is recorded: reading it
    /// then would stall the host until the GPU had finished the step that
    /// drew it, before the next step's forward could be queued behind it.
    /// What the processors see, and when they see it relative to the steps
    /// that depend on it, does not change.
    #[test]
    fn processors_are_told_a_token_when_the_next_step_needs_it() {
        let told = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sampler =
            DecodeSampler::new(SamplingParams::new(0.0), &[]).with_processor(Box::new(Tally {
                told: std::sync::Arc::clone(&told),
            }));
        let logits = InlineArray::from_f32_slice(&[0.0, 0.0, 5.0, 1.0], &[1, 4]);
        let first = sampler.sample(&logits);
        assert!(
            told.lock().unwrap().is_empty(),
            "recording a token must not read it back"
        );
        let second = sampler.sample(&logits);
        assert_eq!(*told.lock().unwrap(), vec![first.item_u32()]);
        // A token the host holds goes after the one waiting.
        sampler.record_id(3);
        assert_eq!(
            *told.lock().unwrap(),
            vec![first.item_u32(), second.item_u32(), 3]
        );
        // A fork starts with the token its original had not yet passed on.
        let third = sampler.sample(&logits);
        let mut fork = sampler.fork();
        fork.record_id(1);
        let told = told.lock().unwrap();
        assert_eq!(told[told.len() - 2..], [third.item_u32(), 1]);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// Six positions' logits, one row each, spread enough that a draw at
    /// temperature 1 lands on different tokens from row to row.
    fn block_logits() -> InlineArray {
        let rows: Vec<f32> = (0..6 * 7)
            .map(|i| (((i * 37 + 11) % 13) as f32) * 0.31)
            .collect();
        InlineArray::from_f32_slice(&rows, &[6, 7])
    }

    /// A block drawn at once is the rows drawn one after the other, each
    /// recorded before the next: the same tokens, whether the sampler has
    /// history (the rows are drawn in turn) or not (the filters run once over
    /// the block), and a fork that drew a block and committed a prefix of it
    /// leaves the sampler where drawing that prefix would have.
    #[test]
    fn a_block_is_the_rows_drawn_in_turn_and_a_commit_is_a_prefix_of_it() {
        let logits = block_logits();
        let row = |i: i32| logits.slice(&[i, 0], &[i + 1, 7]);
        let configs = [
            SamplingParams::new(0.0),
            SamplingParams {
                seed: Some(21),
                top_k: 4,
                top_p: 0.9,
                ..SamplingParams::new(1.0)
            },
            SamplingParams {
                seed: Some(21),
                min_p: 0.05,
                logit_bias: vec![(2, 1.5), (5, -3.0)],
                ..SamplingParams::new(0.8)
            },
            SamplingParams {
                seed: Some(4),
                repetition_penalty: 1.4,
                presence_penalty: 0.5,
                ..SamplingParams::new(1.0)
            },
        ];
        for (c, params) in configs.iter().enumerate() {
            let mut turn = DecodeSampler::new(params.clone(), &[1, 3]);
            let want: Vec<u32> = (0..6).map(|i| turn.sample(&row(i)).item_u32()).collect();

            let mut block = DecodeSampler::new(params.clone(), &[1, 3]);
            let got = block.sample_block(&logits);
            assert_eq!(got.shape(), &[6], "config {c}");
            assert_eq!(
                (0..6)
                    .map(|i| got.slice(&[i], &[i + 1]).item_u32())
                    .collect::<Vec<_>>(),
                want,
                "config {c}"
            );
            // Both go on to draw the same next token.
            let next = |s: &mut DecodeSampler| s.sample(&row(0)).item_u32();
            assert_eq!(
                next(&mut block),
                next(&mut turn),
                "config {c}: after the block"
            );

            // A fork draws the block; only the first three tokens are kept.
            let mut kept = DecodeSampler::new(params.clone(), &[1, 3]);
            let mut fork = kept.fork();
            let drawn = fork.sample_block(&logits);
            drawn.eval();
            kept.commit(&want[..3]);
            let mut prefix = DecodeSampler::new(params.clone(), &[1, 3]);
            for i in 0..3 {
                prefix.sample(&row(i)).item_u32();
            }
            assert_eq!(
                next(&mut kept),
                next(&mut prefix),
                "config {c}: after the commit"
            );
        }
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    /// `log_probs` is the distribution a draw comes from, normalized, and
    /// reading it records nothing: at temperature 0 it is the argmax's point
    /// mass, penalized.
    #[test]
    fn log_probs_is_the_drawn_distribution_and_records_nothing() {
        let logits = [2.0f32, 1.0, 0.0, -1.0];
        let params = SamplingParams {
            top_k: 3,
            ..SamplingParams::new(0.5)
        };
        let mut sampler = DecodeSampler::new(params, &[]);
        let p = probabilities(&mut sampler, &logits);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{p:?}");
        assert_eq!(p[3], 0.0);
        assert!(p[0] > p[1] && p[1] > p[2]);

        let penalized = SamplingParams {
            repetition_penalty: 4.0,
            ..SamplingParams::new(0.0)
        };
        let mut greedy = DecodeSampler::new(penalized, &[0]);
        // Token 0's 2.0 / 4 falls under token 1's 1.0, every time asked.
        for _ in 0..2 {
            assert_eq!(probabilities(&mut greedy, &logits), [0.0, 1.0, 0.0, 0.0]);
        }
        let row = InlineArray::from_f32_slice(&logits, &[1, 4]);
        assert_eq!(greedy.sample(&row).item_u32(), 1);
    }

    #[test]
    fn top_k_logits_matches_host_and_breaks_ties_by_token_id() {
        let raw = [1.5f32, 4.0, -2.0, 4.0, 3.25, 0.0];
        let arr = InlineArray::from_f32_slice(&raw, &[1, raw.len() as i32]);
        let device = top_k_logits(&arr, 4);
        let host = top_k_logits_host(&raw, 4);
        assert_eq!(device, vec![(1, 4.0), (3, 4.0), (4, 3.25), (0, 1.5)]);
        assert_eq!(host, device);
        // k larger than vocab is clamped cleanly.
        assert_eq!(top_k_logits(&arr, 99).len(), raw.len());
        assert_eq!(top_k_logits_host(&raw, 99).len(), raw.len());
        assert!(top_k_logits(&arr, 0).is_empty());
        assert!(top_k_logits_host(&raw, 0).is_empty());
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn capture_first_step_logits_captures_raw_step_zero_before_penalties() {
        let step0 = [10.0f32, 2.0, 5.0, -1.0];
        let step1 = [0.0f32, 20.0, 1.0, 3.0];
        // Token 0 is in prompt with a strong repetition penalty so greedy picks
        // token 2, while the captured first-step logits must still report the
        // raw unpenalized values from step 0 (not step 1).
        let params = SamplingParams {
            repetition_penalty: 5.0,
            ..SamplingParams::new(0.0)
        };
        let (tokens, captured) = capture_first_step_logits(3, || {
            let mut sampler = DecodeSampler::new(params, &[0]);
            let t0 = sampler
                .sample(&InlineArray::from_f32_slice(&step0, &[1, 4]))
                .item_u32();
            let t1 = sampler
                .sample(&InlineArray::from_f32_slice(&step1, &[1, 4]))
                .item_u32();
            (t0, t1)
        });
        assert_eq!(tokens, (2, 1));
        assert_eq!(captured, Some(vec![(0, 10.0), (2, 5.0), (1, 2.0)]));
        assert!(active_first_step_logits_top_k().is_none());
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn prime_generation_keeps_session_alive_across_handoff() {
        let mut sampler = DecodeSampler::new(SamplingParams::new(0.0), &[]);
        let mut prepared = false;
        let primed = prime_generation(
            "TEST",
            crate::compat::Dtype::Float32.as_i32(),
            &(),
            &mut (),
            0,
            &mut sampler,
            false,
            false,
            |_| {
                prepared = true;
            },
            |_, _, _| InlineArray::from_f32_slice(&[0.0, 1.0, 5.0, 2.0], &[1, 1, 4]),
        );
        assert!(prepared);
        #[cfg(target_os = "macos")]
        assert!(
            primed.is_latency_guard_active(),
            "GenerationSession and its LatencyGuard must remain alive across prime_generation -> decode"
        );
        let (tokens, metrics) = generate_from_primed_sample(
            "TEST",
            &(),
            &mut (),
            primed,
            3,
            sampler,
            true,
            |_| true,
            |_, _, _| InlineArray::from_f32_slice(&[0.0, 1.0, 5.0, 2.0], &[1, 1, 4]),
        );
        assert_eq!(tokens, vec![2, 2, 2]);
        assert_eq!(metrics.expect("metrics").measured_steps, 2);
        crate::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    fn penalty_history_scatter_matches_cpu_oracle_and_handles_oob_and_detach() {
        let vocab = 16usize;
        let prompt = [1u32, 3, 999];
        let rep = 1.5f32;
        let freq = 0.35f32;
        let pres = 0.7f32;

        let mut penalties = DecodePenalties::new(rep, freq, pres, &prompt).expect("active");
        // Mix pre-init host record_id and device record, including out-of-range IDs.
        penalties.record_id(2);
        penalties.record_id(vocab as u32);
        penalties.record(&InlineArray::from_i32_slice_shaped(&[-5], &[1]));
        penalties.record(&InlineArray::from_slice(&[u32::MAX], &[1]));
        penalties.record(&InlineArray::from_slice(&[3u32], &[1]));

        let raw_logits: Vec<f32> = (0..vocab).map(|i| (i as f32 - 7.5) * 0.6).collect();
        let logits_arr = InlineArray::from_f32_slice(&raw_logits, &[1, vocab as i32]);

        let expected = |counts: &[usize]| -> Vec<f32> {
            let mut out = raw_logits.clone();
            for (tok, val) in out.iter_mut().enumerate() {
                let in_prompt = prompt.contains(&(tok as u32));
                let c = counts[tok];
                if in_prompt || c > 0 {
                    *val = if *val < 0.0 { *val * rep } else { *val / rep };
                }
                if c > 0 {
                    *val -= freq * (c as f32) + pres;
                }
            }
            out
        };

        let mut counts = vec![0usize; vocab];
        counts[2] += 1;
        counts[3] += 1;

        let first = penalties.apply(&logits_arr);
        first.eval();
        let got_first = first.as_slice::<f32>();
        let want_first = expected(&counts);
        for (i, (&g, &w)) in got_first.iter().zip(want_first.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "first token {i}: got {g}, want {w}");
        }

        // Fork isolation: updates on clone must not affect original.
        let mut forked = penalties.clone();
        forked.record_id(0);
        forked.record(&InlineArray::from_slice(&[0u32], &[1]));

        // Drive past multiple PENALTY_DETACH_INTERVAL cycles with mix of valid and OOB tokens.
        for step in 0..140usize {
            let tok = (step % vocab) as u32;
            if step.is_multiple_of(3) {
                penalties.record_id(tok);
            } else {
                penalties.record(&InlineArray::from_slice(&[tok], &[1]));
            }
            counts[tok as usize] += 1;
            if step.is_multiple_of(17) {
                penalties.record(&InlineArray::from_slice(&[vocab as u32 + 7], &[1]));
                penalties.record(&InlineArray::from_i32_slice_shaped(&[-1], &[1]));
                penalties.record_id(u32::MAX);
            }
        }

        // Lazy graph on `counts` must remain bounded by periodic eval+detach.
        let counts_descs = crate::inline_array::graph_desc_count(
            &penalties.history.as_ref().expect("initialized").counts,
        );
        assert!(
            counts_descs < PENALTY_DETACH_INTERVAL * 8,
            "penalty counts graph grew unbounded: {counts_descs} descs"
        );

        let after = penalties.apply(&logits_arr);
        after.eval();
        let got_after = after.as_slice::<f32>();
        let want_after = expected(&counts);
        for (i, (&g, &w)) in got_after.iter().zip(want_after.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-4,
                "after 140 steps token {i}: got {g}, want {w}"
            );
        }

        // Verify fork still matches its independent history (only +2 on token 0).
        let mut fork_counts = vec![0usize; vocab];
        fork_counts[2] = 1;
        fork_counts[3] = 1;
        fork_counts[0] = 2;
        let fork_out = forked.apply(&logits_arr);
        fork_out.eval();
        let got_fork = fork_out.as_slice::<f32>();
        let want_fork = expected(&fork_counts);
        for (i, (&g, &w)) in got_fork.iter().zip(want_fork.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "fork token {i}: got {g}, want {w}");
        }
        crate::check_unobserved_error().expect("no bridge op failed");
    }
}
