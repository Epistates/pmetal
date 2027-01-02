//! The ANE models and the one thread they live on.
//!
//! A model compiled for the ANE takes seconds to load and holds its weights
//! on the ANE, so there is one per checkpoint, kept between requests. They
//! live on a single long-lived [`ModelThread`] and every request runs there,
//! one at a time: callers on any thread (a server's blocking pool, the CLI's
//! main thread) find the model already loaded, and the models and their GPU
//! drafters never cross threads. Tokens come back to the caller as they're
//! generated, and the caller's answer (go on or stop) goes back.
//!
//! Unlike most model threads, this one drops its models when a request
//! panics (see [`generate`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use pmetal_metal::ane::coexec::{
    AneDraftOutcome, AneDraftRequest, AneDraftRunner, AneParallelDraftConfig,
    AneParallelDraftScheduler, AneParallelDraftStats, AnePrefillConfig, AnePrefillSplitter,
    ThermalState, TriProcessorPrefillDecision,
};
use pmetal_metal::ane::extend::WeightFormat;
use pmetal_metal::ane::lm::{
    AneLm, AneLmOptions, Drafter, GenerateOptions, GenerationStats, PromptLookup,
};
use pmetal_metal::error::{MetalError, Result};

use crate::dflash_drafter::DFlashDrafter;
use crate::generation::{GenerationConfig, HostLogitsSampler};
use crate::model_thread::ModelThread;

/// How the DFlash drafter's weights are packed. At 8 bits its guesses are as
/// good as at bf16 (Qwen3-4B: 7.1, 4.7 and 3.1 tokens per pass on three chat
/// prompts against 6.9, 4.7 and 3.0) and a draft takes ~2.5 ms less, with
/// half the GPU memory.
const DRAFT_QUANT: pmetal_runtime::native_weight::QuantParams =
    pmetal_runtime::native_weight::QuantParams {
        group_size: 64,
        bits: 8,
        mode: pmetal_runtime::QuantizedMode::Affine,
    };

/// Maximum number of compiled ANE engines kept warm simultaneously.
const MAX_CACHED_ANE_ENGINES: usize = 2;

/// A model on the ANE, and the DFlash drafter (on the GPU) reading its
/// hidden states, if it has one.
struct AneEngine {
    lm: AneLm,
    drafter: Option<(PathBuf, DFlashDrafter)>,
    weights: WeightFormat,
    last_used: u64,
}

/// The ANE thread's models, bounded LRU by checkpoint path.
struct Engines {
    map: HashMap<PathBuf, AneEngine>,
    clock: u64,
}

impl Engines {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            clock: 0,
        }
    }

    fn clear(&mut self) {
        self.map.clear();
    }

    fn touch(&mut self, path: &Path) {
        self.clock = self.clock.wrapping_add(1);
        if let Some(entry) = self.map.get_mut(path) {
            entry.last_used = self.clock;
        }
    }

    fn evict_lru_if_full(&mut self, incoming: &Path) {
        if self.map.contains_key(incoming) || self.map.len() < MAX_CACHED_ANE_ENGINES {
            return;
        }
        if let Some(victim) = self
            .map
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| k.clone())
        {
            tracing::info!(evicted = %victim.display(), "Evicting LRU ANE engine to bound memory");
            self.map.remove(&victim);
        }
    }
}

/// One generation on the ANE.
pub(crate) struct AneRequest {
    pub model_path: PathBuf,
    /// DFlash draft model to draft with; prompt lookup without one.
    pub draft_path: Option<PathBuf>,
    /// KV cache slots the request needs.
    pub context: usize,
    /// Weight encoding for ANE execution (fp16, int8, lut6, lut4).
    pub weights: WeightFormat,
    pub input_ids: Vec<u32>,
    pub opts: GenerateOptions,
    /// How each token is sampled: a [`HostLogitsSampler`] built from it on
    /// the ANE thread, where its GPU arrays stay.
    pub sampling: GenerationConfig,
    /// When `Some(k)`, capture the top-`k` raw `(token_id, logit)` pairs of
    /// the first generation step.
    pub first_step_top_logits: Option<usize>,
}

/// What one request on the ANE produced.
pub(crate) struct AneOutput {
    /// The tokens generated.
    pub tokens: Vec<u32>,
    pub stats: GenerationStats,
    /// Time spent loading the model for the request: compiling it for the
    /// ANE, and its drafter; next to nothing when it was loaded already.
    pub load_time: Duration,
    /// Captured first-step top-k raw logits, if requested.
    pub first_step_logits: Option<Vec<(u32, f32)>>,
}

enum Event {
    Token(u32),
    Done(Result<AneOutput>),
}

/// Run `request` on the ANE thread, calling `on_token` on this thread for
/// each token generated; returning false stops generation. Returns the
/// generated tokens.
pub(crate) fn generate(
    request: AneRequest,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<AneOutput> {
    let (events, from_worker) = mpsc::channel::<Event>();
    let cancelled = std::sync::Arc::new(AtomicBool::new(false));
    let worker_cancelled = std::sync::Arc::clone(&cancelled);
    ane_thread()?
        .submit(move |engines| {
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(engines, &request, |token| {
                    if worker_cancelled.load(Ordering::Acquire) {
                        return false;
                    }
                    events.send(Event::Token(token)).is_ok()
                })
            }));
            let result = ran.unwrap_or_else(|_| {
                // A panic can leave a model half built, or its KV cache
                // half written, and both outlive the request. Reloading
                // costs seconds; generating from a damaged model would cost
                // wrong output on every later request. So start over.
                tracing::error!("an ANE request panicked; dropping the loaded models");
                engines.clear();
                Err(MetalError::Internal("the ANE request panicked".into()))
            });
            let _ = events.send(Event::Done(result));
        })
        .map_err(|e| MetalError::Internal(e.to_string()))?;
    for event in from_worker {
        match event {
            Event::Token(token) => {
                if !on_token(token) {
                    cancelled.store(true, Ordering::Release);
                }
            }
            Event::Done(result) => return result,
        }
    }
    Err(MetalError::Internal(
        "the ANE thread stopped during the request".into(),
    ))
}

/// The ANE thread, started on first use. It lives as long as the process.
fn ane_thread() -> Result<&'static ModelThread<Engines>> {
    static THREAD: OnceLock<std::result::Result<ModelThread<Engines>, String>> = OnceLock::new();
    THREAD
        .get_or_init(|| {
            ModelThread::spawn("pmetal-ane", || {
                Ok::<_, std::convert::Infallible>(Engines::new())
            })
            .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| MetalError::Internal(format!("can't start the ANE thread: {e}")))
}

/// Generate for `request` with its model, loading or rebuilding the model
/// first if it isn't loaded with room for the request and the same drafter.
fn run(
    engines: &mut Engines,
    request: &AneRequest,
    on_token: impl FnMut(u32) -> bool,
) -> Result<AneOutput> {
    let started = Instant::now();
    let engine = engine_for(
        engines,
        &request.model_path,
        request.draft_path.as_deref(),
        request.context,
        request.weights,
    )?;
    let load_time = started.elapsed();
    let mut lookup = PromptLookup::default();
    let drafter: &mut dyn Drafter = match &mut engine.drafter {
        Some((_, dflash)) => dflash,
        None => &mut lookup,
    };
    let mut sampler = HostLogitsSampler::new(&request.sampling, &request.input_ids);
    let (generated, first_step_logits) = pmetal_runtime::decode::capture_first_step_logits(
        request.first_step_top_logits.unwrap_or(0),
        || {
            engine.lm.generate(
                &request.input_ids,
                &request.opts,
                &mut sampler,
                drafter,
                on_token,
            )
        },
    );
    let (tokens, stats) = generated?;
    Ok(AneOutput {
        tokens,
        stats,
        load_time,
        first_step_logits,
    })
}

fn engine_for<'a>(
    engines: &'a mut Engines,
    model_path: &Path,
    draft_path: Option<&Path>,
    context: usize,
    weights: WeightFormat,
) -> Result<&'a mut AneEngine> {
    let fits = engines.map.get(model_path).is_some_and(|engine| {
        engine.lm.capacity() >= context
            && engine.weights == weights
            && engine.drafter.as_ref().map(|(path, _)| path.as_path()) == draft_path
    });
    if !fits {
        // Free the old model's ANE memory before compiling the new one.
        engines.map.remove(model_path);
        engines.evict_lru_if_full(model_path);
        // The drafter decides which layers the ANE programs output.
        let drafter = draft_path
            .map(|path| {
                tracing::info!(draft = %path.display(), "Loading the DFlash drafter");
                DFlashDrafter::load(path, model_path, context, Some(DRAFT_QUANT))
                    .map(|drafter| (path.to_path_buf(), drafter))
                    .map_err(|e| MetalError::InvalidConfig(e.to_string()))
            })
            .transpose()?;
        tracing::info!(
            model = %model_path.display(),
            context,
            ?weights,
            "Compiling the model for the ANE (cached by the system after the first run)"
        );
        let opts = AneLmOptions {
            capacity: context,
            weights,
            taps: drafter
                .as_ref()
                .map(|(_, d)| d.target_layer_ids().to_vec())
                .unwrap_or_default(),
            ..AneLmOptions::default()
        };
        let lm = AneLm::load(model_path, &opts)?;
        engines.clock = engines.clock.wrapping_add(1);
        let last_used = engines.clock;
        engines.map.insert(
            model_path.to_path_buf(),
            AneEngine {
                lm,
                drafter,
                weights,
                last_used,
            },
        );
    } else {
        engines.touch(model_path);
    }
    engines
        .map
        .get_mut(model_path)
        .ok_or_else(|| MetalError::Internal("ANE engine missing after insert".into()))
}

// ────────────────────────────────────────────────────────────────────────────
// Tri-Processor Co-Execution: Concurrent ANE-Resident Speculative Drafter
// & Power-Aware Prefill Split Controller
// ────────────────────────────────────────────────────────────────────────────

/// Wraps an ANE-resident [`AneLm`] so it can execute speculative draft passes
/// concurrently on the Apple Neural Engine while Metal GPU runs target
/// verification (zero GPU SM/NAX contention).
pub(crate) struct AneLmDraftRunner {
    lm: AneLm,
    /// Absolute KV position currently synced inside `lm`.
    synced_pos: usize,
}

impl AneLmDraftRunner {
    /// Load and compile an ANE-resident draft model (`fp16` / `int8` / `lut6` / `lut4`).
    pub(crate) fn load(model_path: &Path, capacity: usize, weights: WeightFormat) -> Result<Self> {
        let opts = AneLmOptions {
            capacity,
            weights,
            ..AneLmOptions::default()
        };
        let lm = AneLm::load(model_path, &opts)?;
        Ok(Self { lm, synced_pos: 0 })
    }
}

impl AneDraftRunner for AneLmDraftRunner {
    fn draft(&mut self, req: &AneDraftRequest) -> Result<(Vec<u32>, Vec<f32>)> {
        if let Some(pos) = req.rewind_to_pos {
            let clamped = pos.min(self.lm.position());
            self.lm.truncate(clamped);
            self.synced_pos = clamped;
        }
        // Ingest newly committed prefix / accepted tokens in chunks up to `lm.width()`.
        let width = self.lm.width().max(1);
        if !req.committed_tokens.is_empty() {
            for chunk in req.committed_tokens.chunks(width) {
                let _ = self.lm.step(chunk)?;
                self.synced_pos = self.lm.position();
            }
        }
        let mut drafted = Vec::with_capacity(req.draft_count);
        let mut confidences = Vec::with_capacity(req.draft_count);
        let mut cur = req.anchor_token;
        for _ in 0..req.draft_count {
            if self.lm.position() >= self.lm.capacity() {
                break;
            }
            let logits = self.lm.step(&[cur])?;
            let row = logits.row(0);
            if row.is_empty() {
                break;
            }
            // Exact greedy argmax + calibrated softmax top-1 confidence (zero Gumbel noise).
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = idx as u32;
                }
            }
            let sum_exp: f32 = row.iter().map(|&v| (v - best_val).exp()).sum();
            let conf = if sum_exp.is_finite() && sum_exp > 0.0 {
                (1.0 / sum_exp).clamp(0.0, 1.0)
            } else {
                0.5
            };
            drafted.push(best_id);
            confidences.push(conf);
            cur = best_id;
        }
        Ok((drafted, confidences))
    }

    fn reset(&mut self) {
        self.lm.truncate(0);
        self.synced_pos = 0;
    }
}

/// Process-wide handle for coordinating concurrent ANE-resident speculative
/// drafting and power-aware GPU + ANE + CPU AMX prefill splits.
pub(crate) struct TriProcessorCoordinator {
    prefill_splitter: AnePrefillSplitter,
    parallel_drafter: Option<AneParallelDraftScheduler>,
}

#[allow(dead_code)]
impl TriProcessorCoordinator {
    /// Create a coordinator with default thermal-aware prefill split settings
    /// and no attached ANE parallel drafter yet.
    pub(crate) fn new(prefill_cfg: AnePrefillConfig) -> Self {
        Self {
            prefill_splitter: AnePrefillSplitter::new(prefill_cfg),
            parallel_drafter: None,
        }
    }

    /// Attach a custom [`AneDraftRunner`] (e.g. [`AneLmDraftRunner`] or a test runner)
    /// running on its own passive-wait thread concurrently with Metal GPU decode.
    pub(crate) fn with_parallel_drafter<R: AneDraftRunner>(
        mut self,
        runner: R,
        cfg: AneParallelDraftConfig,
    ) -> Result<Self> {
        let sched = AneParallelDraftScheduler::spawn(runner, cfg)?;
        self.parallel_drafter = Some(sched);
        Ok(self)
    }

    /// Load an ANE-resident LM checkpoint as the concurrent speculative drafter.
    pub(crate) fn with_ane_draft_model(
        self,
        draft_model_path: &Path,
        capacity: usize,
        weights: WeightFormat,
        cfg: AneParallelDraftConfig,
    ) -> Result<Self> {
        let runner = AneLmDraftRunner::load(draft_model_path, capacity, weights)?;
        self.with_parallel_drafter(runner, cfg)
    }

    /// Plan a power-aware GPU + ANE + CPU AMX prefill split.
    pub(crate) fn plan_prefill_ffn(
        &self,
        seq_len: usize,
        total_cols: usize,
        is_decode: bool,
    ) -> TriProcessorPrefillDecision {
        self.prefill_splitter
            .plan_ffn_tri_processor(seq_len, total_cols, is_decode)
    }

    /// Schedule an asynchronous ANE draft round to overlap with GPU verification.
    pub(crate) fn schedule_ane_draft(
        &self,
        committed_tokens: Vec<u32>,
        anchor_token: u32,
        draft_count: usize,
        rewind_to_pos: Option<usize>,
    ) -> Option<u64> {
        self.parallel_drafter.as_ref()?.schedule_draft(
            committed_tokens,
            anchor_token,
            draft_count,
            rewind_to_pos,
        )
    }

    /// Passively collect a previously scheduled ANE draft outcome (bounded timeout).
    pub(crate) fn collect_ane_draft(&self, epoch: u64) -> Result<Option<AneDraftOutcome>> {
        match self.parallel_drafter.as_ref() {
            Some(sched) => sched.take_draft(epoch),
            None => Ok(None),
        }
    }

    /// Invalidate in-flight ANE lookahead after a target mismatch or cancellation.
    pub(crate) fn invalidate_ane_draft(&self) {
        if let Some(sched) = self.parallel_drafter.as_ref() {
            let _ = sched.invalidate();
        }
    }

    /// Reset ANE drafter KV state at sequence boundaries.
    pub(crate) fn reset_ane_draft(&self) {
        if let Some(sched) = self.parallel_drafter.as_ref() {
            sched.reset();
        }
    }

    /// Override thermal state across both the prefill splitter and parallel drafter.
    pub(crate) fn set_thermal_override(&self, state: Option<ThermalState>) {
        self.prefill_splitter.set_thermal_override(state);
        if let Some(sched) = self.parallel_drafter.as_ref() {
            sched.set_thermal_override(state);
        }
    }

    /// Current parallel ANE drafter statistics, if active.
    pub(crate) fn drafter_stats(&self) -> Option<AneParallelDraftStats> {
        self.parallel_drafter
            .as_ref()
            .map(AneParallelDraftScheduler::stats)
    }

    /// Borrow the underlying [`AnePrefillSplitter`].
    pub(crate) fn prefill_splitter(&self) -> &AnePrefillSplitter {
        &self.prefill_splitter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAneRunner;

    impl AneDraftRunner for MockAneRunner {
        fn draft(&mut self, req: &AneDraftRequest) -> Result<(Vec<u32>, Vec<f32>)> {
            let tokens: Vec<u32> = (1..=req.draft_count)
                .map(|i| req.anchor_token + i as u32)
                .collect();
            let confs = vec![0.92; tokens.len()];
            Ok((tokens, confs))
        }
    }

    #[test]
    fn tri_processor_coordinator_schedules_parallel_ane_draft_and_thermal_prefill() {
        let coord = TriProcessorCoordinator::new(AnePrefillConfig {
            disabled: false,
            ..AnePrefillConfig::default()
        })
        .with_parallel_drafter(MockAneRunner, AneParallelDraftConfig::default())
        .unwrap();

        // Mark ANE prefill ready via background prepare.
        assert!(coord.prefill_splitter().prepare_ane(|| Ok(())));
        let _ = coord.prefill_splitter().wait_prepared();

        // Nominal thermal state enables GPU + ANE + CPU AMX split on long prefill.
        coord.set_thermal_override(Some(ThermalState::Nominal));
        match coord.plan_prefill_ffn(512, 1024, false) {
            TriProcessorPrefillDecision::TriProcessorSplit(plan) => {
                assert!(plan.ane_cols > 0);
                assert!(plan.gpu_cols > 0);
                assert!(plan.amx_cols > 0);
                assert!(plan.passive_wait_enforced);
            }
            other => panic!("expected TriProcessorSplit, got {other:?}"),
        }

        // Parallel ANE drafter runs asynchronously and returns proposals.
        let epoch = coord.schedule_ane_draft(vec![1, 2], 2, 4, None).unwrap();
        let outcome = coord.collect_ane_draft(epoch).unwrap().unwrap();
        assert_eq!(outcome.tokens, vec![3, 4, 5, 6]);
        assert_eq!(coord.drafter_stats().unwrap().completed_rounds, 1);

        // Critical thermal state sheds both prefill offload and ANE drafting.
        coord.set_thermal_override(Some(ThermalState::Critical));
        assert!(matches!(
            coord.plan_prefill_ffn(512, 1024, false),
            TriProcessorPrefillDecision::GpuOnlyFallback {
                reason: "thermal_critical",
                ..
            }
        ));
        assert!(coord.schedule_ane_draft(vec![3], 3, 4, None).is_none());
    }
}
