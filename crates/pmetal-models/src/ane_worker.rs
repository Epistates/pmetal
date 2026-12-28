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
    Ok(engines.map.get_mut(model_path).expect("inserted above"))
}
