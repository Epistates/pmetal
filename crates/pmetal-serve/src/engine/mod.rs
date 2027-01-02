//! Core inference engine that wraps model + tokenizer + generation.

use crate::continuous_pump::ContinuousPump;
use crate::error::{ServeError, ServeResult};
use crate::types::ChatMessage;
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_cache::prefix_cache::PrefixCache;
use pmetal_data::chat_templates::{ChatTemplate, ChatTemplateType};
use pmetal_data::image_processing::{
    Gemma4ImageProcessor, MllamaImageProcessor, MllamaImageProcessorConfig,
    expand_gemma4_image_placeholders, mllama_cross_attention_mask,
};
use pmetal_data::inference_config::collect_all_stop_tokens;
use pmetal_data::minicpm_image::{MiniCpmImageConfig, MiniCpmProcessedImage};
use pmetal_data::qwen_vl_processing::{ProcessedMedia, QwenVlProcessor, RgbImage};
use pmetal_models::architectures::gemma4_vision::{
    Gemma4MultimodalConfig, Gemma4Vision, merge_gemma4_image_features,
};
use pmetal_models::architectures::inkling2::{
    Inkling2ImageProcessor, Inkling2ProcessedImage, Inkling2VisionModel, expand_image_placeholders,
    merge_inkling2_image_features,
};
use pmetal_models::architectures::minicpmo_vision::{
    MiniCpmOMultimodalConfig, MiniCpmOVisionModel, MiniCpmSpecialTokenIds,
    compute_canvas_rope_index, merge_minicpmo_vision_features,
};
use pmetal_models::architectures::mllama::{CrossAttentionInputs, MllamaVisionInputs};
use pmetal_models::architectures::qwen3_5_vision::{Qwen3_5MultimodalConfig, Qwen3_5Vision};
use pmetal_models::cache_policy::{
    CacheModeRequest, log_cache_selection, select_cache_mode_for_model,
};
use pmetal_models::dispatcher::DynamicModel;
use pmetal_models::generation::GenerationConfig;
use pmetal_models::model_thread::{Background, ModelThread, ModelThreadStartError};
use pmetal_models::speculator::Speculator;
pub use pmetal_models::speculator::SpeculatorSpec;
use pmetal_models::{GenerationOutput, generate_cached_ane_streaming, is_ane_inference_compatible};
use pmetal_runtime::compat::{Array, Dtype, ModuleParameters as _};
use pmetal_runtime::decode::DecodeSampler;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ────────────────────────────────────────────────────────────────────────────
// Per-request sampling parameters
// ────────────────────────────────────────────────────────────────────────────

/// All sampling parameters for a single generation request.
#[derive(Debug, Clone, Default)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,
    /// `(token, bias)` added to the logits before sampling (OpenAI's
    /// `logit_bias`).
    pub logit_bias: Vec<(u32, f32)>,
    pub extra_stop_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
    /// When `Some(n)`, emit per-token log-probabilities alongside generated
    /// tokens. `n == 0` means chosen-token logprob only; `n > 0` also
    /// includes the top-`n` alternative logprobs. `None` (default) skips
    /// logprob computation entirely to keep the hot path unchanged.
    pub logprobs_top_n: Option<usize>,
    /// When `Some(n)`, also score the prompt: the log-probability of each
    /// prompt token after the first, given the tokens before it, with the top
    /// `n` alternatives (OpenAI's `echo` with `logprobs`). It arrives as one
    /// [`TokenEvent::PromptLogprobs`] ahead of the first token. The prompt is
    /// prefilled in full, bypassing the prefix cache, and a request that asks
    /// for this may set `max_tokens` to 0 to only score.
    pub prompt_logprobs_top_n: Option<usize>,
    /// A grammar the output must conform to (see [`crate::structured`]),
    /// enforced by masking the logits at every step through the request's own
    /// sampler, in a batch as well as alone.
    pub constraint: Option<crate::structured::Constraint>,
    /// Optional cap on reasoning tokens before forcing the close marker.
    pub thinking_budget: Option<usize>,
    /// Optional registered LoRA adapter name to fuse for this request (`None`
    /// runs the unmodified base weights).
    pub adapter: Option<String>,
}

/// Per-token logprob data returned from [`InferenceEngine::generate`] when
/// [`SamplingParams::logprobs_top_n`] is set.
///
/// The `token` field matches the corresponding entry in the returned tokens
/// vec at the same index. `top_logprobs` is sorted descending by logprob
/// and excludes the chosen token itself (OpenAI's wire convention).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TokenLogprobEntry {
    pub token: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

// ────────────────────────────────────────────────────────────────────────────
// Per-request metrics
// ────────────────────────────────────────────────────────────────────────────

/// Timing and throughput metrics for a single generation request.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RequestMetrics {
    /// Time from request start to the first generated token (ms).
    pub first_token_latency_ms: f64,
    /// Total time from start to last token (ms).
    pub total_latency_ms: f64,
    /// Generated tokens per second (completion_tokens / total_latency).
    pub tokens_per_second: f64,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// How many of the prompt's tokens the prefix cache supplied: their keys
    /// and values were restored, not computed (OpenAI's `cached_tokens`).
    pub cached_prompt_tokens: usize,
    /// Number of completion tokens.
    pub completion_tokens: usize,
    /// What speculative decoding did for this request, when it ran.
    pub speculative: Option<SpeculativeUsage>,
    /// Formal exactness certificate, sticky provenance taint,
    /// active serving engine, and mid-tick/replay/overshoot counters.
    pub exactness: crate::contracts::ExactnessCertificate,
}

/// How a speculative decode fared: tokens proposed by the draft model or MTP
/// head and how many of them the target model kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpeculativeUsage {
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
}

impl SpeculativeUsage {
    /// Fraction of drafted tokens accepted; 0 when none were drafted.
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.drafted_tokens as f64
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Token event (sent through the mpsc channel during streaming)
// ────────────────────────────────────────────────────────────────────────────

/// A single event emitted during token-by-token streaming generation.
#[non_exhaustive]
pub enum TokenEvent {
    /// A generated token. `logprob` is `Some` only when the request set
    /// `SamplingParams::logprobs_top_n`; otherwise it stays `None` so the
    /// hot path is unchanged for callers that don't care.
    Token {
        id: u32,
        logprob: Option<TokenLogprobEntry>,
    },
    /// The prompt's own log-probabilities, once, before any token: one entry
    /// per prompt token after the first (`token` is that prompt token), for a
    /// request that set `SamplingParams::prompt_logprobs_top_n`.
    PromptLogprobs(Vec<TokenLogprobEntry>),
    /// Generation is complete — carries finish reason and final metrics.
    Done {
        finish_reason: String,
        metrics: RequestMetrics,
        /// How many of the newest tokens end in a stop sequence. Every token
        /// is emitted as a `Token` event; where the text is cut is decided
        /// by [`crate::stop::StopFilter`], which also finds a stop sequence
        /// that starts inside a token. The single-request path reports 0.
        stripped_tokens: usize,
    },
    /// Generation failed.
    Error(String),
}

/// Per-token signal returned by the decode emit callback.
///
/// `Cancel` is used by the streaming path when the client has dropped the
/// receiver — the loop then returns with a "cancelled" finish reason so the
/// caller can shut down cleanly.
enum StepOutcome {
    Continue,
    Cancel,
}

/// Aggregated result of a single async decode run.
struct DecodeRun {
    /// What speculative decoding did, when the request ran on it.
    speculative: Option<SpeculativeUsage>,
    /// Prompt tokens restored from the prefix cache.
    cached_prompt_tokens: usize,
    /// Finish reason: `"length"`, `"stop"`, or `"cancelled"`.
    finish_reason: &'static str,
    /// Milliseconds to first generated token (TTFT).
    first_token_time_ms: Option<f64>,
    /// How many tokens were generated.
    completion_tokens: usize,
    /// Formal exactness attestation produced by this execution path.
    exactness: crate::contracts::ExactnessCertificate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreferredGenerationBackend {
    Gpu,
    Ane,
}

fn build_generation_config_from_parts(
    stop_token_ids: &[u32],
    max_seq_len: usize,
    params: &SamplingParams,
) -> GenerationConfig {
    let temperature = params.temperature;
    let do_sample = temperature > 0.0;

    let max_tokens = params.max_tokens.min(max_seq_len);

    let mut stop_tokens = stop_token_ids.to_vec();
    stop_tokens.extend_from_slice(&params.extra_stop_token_ids);
    stop_tokens.sort_unstable();
    stop_tokens.dedup();

    let mut config = if do_sample {
        GenerationConfig::builder()
            .max_new_tokens(max_tokens)
            .temperature(temperature)
            .do_sample(true)
            .stop_tokens(stop_tokens)
            .seed_opt(params.seed)
            .build()
    } else {
        GenerationConfig::greedy(max_tokens).with_stop_tokens(stop_tokens)
    };

    if let Some(top_k) = params.top_k {
        config = config.with_top_k(top_k);
    }
    if let Some(top_p) = params.top_p {
        config = config.with_top_p(top_p);
    }
    if let Some(min_p) = params.min_p {
        config = config.with_min_p(min_p);
    }
    if let Some(rp) = params.repetition_penalty {
        config = config.with_repetition_penalty(rp);
    }
    if let Some(fp) = params.frequency_penalty {
        config = config.with_frequency_penalty(fp);
    }
    if let Some(pp) = params.presence_penalty {
        config = config.with_presence_penalty(pp);
    }
    config.logit_bias = params.logit_bias.clone();
    config
}

/// Raw engine callers can request suffix stops without an answer assembler.
/// Retain only the decode window, independent of the completion budget.
#[derive(Debug)]
pub(crate) struct StopWindow {
    stops: Vec<String>,
    longest: usize,
    tokens: Vec<u32>,
}

impl StopWindow {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let longest = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            longest,
            tokens: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, tokenizer: &pmetal_data::Tokenizer, token: u32) -> Option<&str> {
        if self.longest == 0 {
            return None;
        }
        // Keep the same four tokens of tokenizer context as the suffix
        // check. Compact in batches to amortize moving the live window.
        let width = self.longest.saturating_add(4);
        if self.tokens.len() >= width.saturating_mul(2) {
            self.tokens.drain(..width);
        }
        self.tokens.push(token);
        let from = self.tokens.len().saturating_sub(width);
        let decoded = tokenizer.decode(&self.tokens[from..]).ok()?;
        let matched = self
            .stops
            .iter()
            .filter(|seq| !seq.is_empty() && decoded.ends_with(seq.as_str()))
            .max_by_key(|seq| seq.len())?;
        let until = decoded.len() - matched.len() + 1;
        crate::stop::pending_start(&decoded, &self.stops, self.longest, until)
            .is_none()
            .then_some(matched.as_str())
    }
}

/// The `vocab_size` of the checkpoint's config (the width of its logits), 0
/// when it states none.
fn model_vocab_size(model_path: &Path) -> usize {
    let Ok(text) = std::fs::read_to_string(model_path.join("config.json")) else {
        return 0;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) else {
        return 0;
    };
    let text_config = config.get("text_config").filter(|c| c.is_object());
    text_config
        .and_then(|c| c.get("vocab_size"))
        .or_else(|| config.get("vocab_size"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize
}

fn estimate_parameter_count(config_json: &serde_json::Value) -> Option<u64> {
    let hidden = config_json.get("hidden_size")?.as_u64()?;
    let layers = config_json.get("num_hidden_layers")?.as_u64()?;
    let vocab = config_json.get("vocab_size")?.as_u64()?;

    Some(
        12u64
            .saturating_mul(hidden)
            .saturating_mul(hidden)
            .saturating_mul(layers)
            .saturating_add(hidden.saturating_mul(vocab)),
    )
}

/// The backend `--ane` asks for, or why the model cannot have it.
///
/// Asking for the ANE is an instruction, not a hint: a model it cannot run is
/// an error, and so is every request it later fails, never a quiet fall back
/// to the GPU that would answer slower than asked and hide that the ANE path
/// is broken. (A model under ~2B parameters decodes faster on the GPU; that
/// is logged, and the ANE is used as asked.)
fn select_accelerated_backend(
    config_json: &serde_json::Value,
    ane_enabled: bool,
) -> Result<PreferredGenerationBackend, String> {
    if !ane_enabled {
        return Ok(PreferredGenerationBackend::Gpu);
    }
    is_ane_inference_compatible(config_json).map_err(|reason| {
        format!("--ane was asked for, but the ANE cannot run this model: {reason}")
    })?;
    if estimate_parameter_count(config_json).is_some_and(|params| params < 2_000_000_000) {
        tracing::warn!(
            "models under ~2B parameters decode faster on the GPU than on the ANE; running on the \
             ANE as asked"
        );
    }
    Ok(PreferredGenerationBackend::Ane)
}

// ────────────────────────────────────────────────────────────────────────────
// Inference engine
// ────────────────────────────────────────────────────────────────────────────

/// The inference engine encapsulates model, tokenizer, and generation parameters.
///
/// The model lives on its own thread (see [`ModelThread`]): it is loaded there,
/// every request that touches it runs there, one at a time, and so does the
/// continuous-batching scheduler when it is enabled. MLX streams belong to the
/// thread that created them, so a model moved between tokio's blocking-pool
/// threads failed with "There is no Stream(gpu, N) in current thread" as soon
/// as a request landed on a thread other than the one that built its arrays.
pub struct InferenceEngine {
    /// The thread that owns the model.
    model: ModelThread<EngineState>,
    /// The tokenizer.
    tokenizer: Arc<pmetal_data::Tokenizer>,
    /// Detected chat template.
    chat_template: ChatTemplate,
    /// What bytes each token stands for, built on first use.
    vocab: Arc<std::sync::OnceLock<Option<Arc<crate::vocab::ByteVocab>>>>,
    /// The grammar compiler for this tokenizer, built by the first request
    /// that has a grammar.
    grammar: Arc<std::sync::OnceLock<Result<Arc<crate::structured::GrammarFactory>, String>>>,
    /// How many logits the model emits per step (its `vocab_size`).
    model_vocab: usize,
    /// The loaded trunk is bidirectional and cannot autoregress.
    encoder_only: bool,
    /// How the model embeds text.
    embedding: retrieval::EmbeddingProfile,
    /// How the model reads images and videos, if it can.
    vision: Vision,
    /// Model name/ID for API responses.
    model_id: String,
    /// Resolved local model directory (used by the ANE backend).
    model_path: std::path::PathBuf,
    /// Maximum sequence length for KV cache.
    max_seq_len: usize,
    /// Prompt plus output a request may take: the model's context window,
    /// within `max_seq_len`.
    context_tokens: usize,
    /// Fixed ANE bucket cap for accelerated backends.
    ane_max_seq_len: usize,
    /// DFlash draft model drafting for the ANE engine, if any.
    ane_draft_path: Option<std::path::PathBuf>,
    /// Where requests generate: the GPU, or the ANE when `--ane` was asked
    /// for (and the model can run there). Never changes at run time.
    backend: PreferredGenerationBackend,
    /// Stop token IDs collected from all available sources.
    stop_token_ids: Vec<u32>,
    /// Model creation timestamp.
    created_at: i64,
    /// What the operator asked of the KV cache (see
    /// [`pmetal_models::cache_policy`]); nothing leaves it to the memory budget.
    cache_request: CacheModeRequest,
    /// Cross-request KV prefix cache. Consulted at the start of every
    /// request to skip the prefill of any prompt prefix we've already
    /// processed. Empty for hybrid/recurrent models (they can't be
    /// safely snapshot-truncated) and for every request where the
    /// engine is also running the ANE backend.
    /// Its entries are only touched on the model thread.
    prefix_cache: Arc<Mutex<pmetal_cache::prefix_cache::PrefixCache>>,
    /// Optional unified block-paged RAM/SSD prefix store (dense `CacheMode::Standard`).
    paged_prefix: SharedPagedPrefixSlot,
    /// Lock-free cumulative block-paged RAM hit and SSD promotion counters for Prometheus.
    paged_prefix_counters: Arc<PagedPrefixCounters>,
    /// Shared queue budget across the model mailbox and the pump's pending queue.
    continuous: Mutex<Option<Arc<tokio::sync::Semaphore>>>,
    /// Lock-free mirror of continuous-batching `(active_slots, pending_depth, max_slots)`
    /// updated on enqueue, tick, enable, and disable so HTTP callers never block on `pump`.
    continuous_depth: Arc<ContinuousDepthCounters>,
    /// Lock-free mirror of continuous-batching shared-prefix burst & replay stats.
    continuous_burst_counters: Arc<ContinuousBurstCounters>,
    /// Whether `DirectMetalDecoder` is loaded and ready on the model thread.
    direct_metal_ready: Arc<AtomicBool>,
    /// Backing format (`"gguf"` or `"safetensors"`) when `DirectMetalDecoder` is active.
    direct_metal_source: Arc<Mutex<Option<&'static str>>>,
    /// Tracks admitted batched requests that have not yet been enqueued on the
    /// model thread, closing the `continuous_depth == (0, 0)` adapter-switch race.
    adapter_reservation: Arc<Mutex<AdapterReservation>>,
    /// How the engine drafts, when it does.
    speculation: Mutex<Option<SpeculationInfo>>,
    /// Mirror of the currently active LoRA adapter on the model thread (`None`
    /// = unmodified base model weights), readable without blocking the thread.
    /// Currently active adapter mirror for single-request / legacy fused mode.
    active_adapter: Arc<Mutex<Option<String>>>,
    /// Mirror of `AdapterRuntime::is_multi_lora_active()` so continuous batch
    /// admission lifts the global single-adapter conflict check when
    /// zero-mutation multi-LoRA is active.
    multi_lora_active: Arc<AtomicBool>,
    /// Detected architecture / family / quantization / load-time metadata for
    /// discovery endpoints (`/api/tags`, `/api/show`, `/api/ps`).
    model_meta: ModelMetadata,
    /// Optional remote disaggregated prefill server (`--disaggregated-role decode`).
    #[cfg(feature = "distributed")]
    disaggregated_prefill:
        Arc<Mutex<Option<(std::net::SocketAddr, pmetal_distributed::KvWireCodec)>>>,
}

/// Model metadata surfaced by Ollama-compatible discovery endpoints.
#[derive(Debug, Clone)]
pub struct ModelMetadata {
    /// Output labels from the loaded sequence-classification head.
    pub classifier: Option<pmetal_models::architectures::encoder::ClassifierMetadata>,
    pub family: String,
    pub architecture: String,
    pub parameter_size: String,
    pub quantization_level: String,
    pub has_vision: bool,
    pub has_thinking: bool,
    pub load_duration_ns: u64,
    /// Per-model weight/directory footprint on disk (bytes), falling back to an
    /// estimate from parameter count & quantization when loaded without weight files.
    pub model_size_bytes: u64,
}

fn estimate_model_size_bytes(
    model_path: &Path,
    num_parameters: usize,
    quantization_level: &str,
) -> u64 {
    let disk_bytes = pmetal_hub::local::dir_size(model_path);
    let has_weight_files = model_path.is_file()
        || std::fs::read_dir(model_path).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.ends_with(".safetensors") || name.ends_with(".gguf") || name.ends_with(".bin")
            })
        });
    if disk_bytes > 0 && has_weight_files {
        return disk_bytes;
    }
    let lower = quantization_level.to_ascii_lowercase();
    let params = num_parameters as u64;
    let estimated = if lower.contains("4bit") || lower.contains("q4") || lower.contains("fp4") {
        params / 2
    } else if lower.contains("8bit") || lower.contains("q8") || lower.contains("fp8") {
        params
    } else {
        params.saturating_mul(2)
    };
    estimated.max(disk_bytes)
}

impl ModelMetadata {
    fn from_model(
        model_id: &str,
        model_path: &Path,
        num_parameters: usize,
        classifier: Option<pmetal_models::architectures::encoder::ClassifierMetadata>,
        has_vision: bool,
        has_thinking: bool,
        load_duration_ns: u64,
    ) -> Self {
        let cfg = std::fs::read_to_string(model_path.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        let family = cfg
            .as_ref()
            .and_then(|c| c.get("model_type").and_then(|v| v.as_str()))
            .map(str::to_owned)
            .unwrap_or_else(|| "pmetal".to_owned());
        let architecture = cfg
            .as_ref()
            .and_then(|c| {
                c.get("architectures")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
            })
            .map(str::to_owned)
            .unwrap_or_else(|| family.clone());
        let parameter_size = if num_parameters >= 1_000_000_000 {
            format!("{:.1}B", num_parameters as f64 / 1e9)
        } else if num_parameters >= 1_000_000 {
            format!("{}M", (num_parameters as f64 / 1e6).round() as u64)
        } else if num_parameters > 0 {
            format!("{num_parameters}")
        } else {
            "unknown".to_owned()
        };
        let quantization_level = cfg
            .as_ref()
            .and_then(|c| {
                let q = c
                    .get("quantization")
                    .or_else(|| c.get("quantization_config"))?;
                if let Some(bits) = q.get("bits").and_then(|v| v.as_u64()) {
                    let mode = q.get("mode").and_then(|v| v.as_str()).unwrap_or("affine");
                    return Some(format!("{mode}-{bits}bit"));
                }
                q.get("quant_method")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| {
                let lower = model_id.to_ascii_lowercase();
                if lower.contains("4bit") || lower.contains("q4") {
                    "4bit".to_owned()
                } else if lower.contains("8bit") || lower.contains("q8") {
                    "8bit".to_owned()
                } else if lower.contains("fp8") {
                    "fp8".to_owned()
                } else {
                    "bf16".to_owned()
                }
            });
        let model_size_bytes =
            estimate_model_size_bytes(model_path, num_parameters, &quantization_level);
        Self {
            classifier,
            family,
            architecture,
            parameter_size,
            quantization_level,
            has_vision,
            has_thinking,
            load_duration_ns,
            model_size_bytes,
        }
    }
}

/// Lock-free continuous-batching depth & capacity counters.
#[derive(Default)]
struct ContinuousDepthCounters {
    active: AtomicUsize,
    pending: AtomicUsize,
    capacity: AtomicUsize,
}

impl ContinuousDepthCounters {
    fn update(&self, active: usize, pending: usize) {
        self.active.store(active, Ordering::Release);
        self.pending.store(pending, Ordering::Release);
    }

    fn set_capacity(&self, capacity: usize) {
        self.capacity.store(capacity, Ordering::Release);
    }

    fn clear(&self) {
        self.active.store(0, Ordering::Release);
        self.pending.store(0, Ordering::Release);
        self.capacity.store(0, Ordering::Release);
    }

    fn depth(&self) -> (usize, usize) {
        (
            self.active.load(Ordering::Acquire),
            self.pending.load(Ordering::Acquire),
        )
    }

    fn capacity(&self) -> usize {
        self.capacity.load(Ordering::Acquire)
    }
}

/// Pending adapter pin held between synchronous admission in
/// `generate_batched_with_salt` and enqueueing on the model thread.
///
/// Lock order: `continuous` -> `adapter_reservation` (leaf) -> `active_adapter` (leaf).
/// Neither leaf lock is ever held while blocking on the model thread.
#[derive(Debug, Default)]
pub(super) struct AdapterReservation {
    adapter: Option<String>,
    count: usize,
}

impl AdapterReservation {
    pub(super) fn allows(&self, requested: Option<&str>) -> bool {
        self.count == 0 || self.adapter.as_deref() == requested
    }

    pub(super) fn acquire(&mut self, requested: Option<&str>) {
        if self.count == 0 {
            self.adapter = requested.map(str::to_owned);
        }
        self.count += 1;
    }

    fn release(&mut self) {
        debug_assert!(self.count > 0, "adapter reservation underflow");
        self.count = self.count.saturating_sub(1);
        if self.count == 0 {
            self.adapter = None;
        }
    }
}

/// RAII guard releasing one pending [`AdapterReservation`] slot on drop.
pub(super) struct AdapterReservationGuard {
    reservation: Arc<Mutex<AdapterReservation>>,
}

impl AdapterReservationGuard {
    pub(super) fn new(reservation: Arc<Mutex<AdapterReservation>>) -> Self {
        Self { reservation }
    }
}

impl Drop for AdapterReservationGuard {
    fn drop(&mut self) {
        let mut guard = self.reservation.lock().unwrap_or_else(|e| e.into_inner());
        guard.release();
    }
}

/// Lock-free cumulative counters for block-paged RAM/SSD prefix cache hits.
#[derive(Default)]
pub(super) struct PagedPrefixCounters {
    ram_blocks: AtomicU64,
    ssd_promoted_blocks: AtomicU64,
}

impl PagedPrefixCounters {
    pub(super) fn record(&self, ram_blocks: usize, ssd_promoted_blocks: usize) {
        if ram_blocks > 0 {
            self.ram_blocks
                .fetch_add(ram_blocks as u64, Ordering::Relaxed);
        }
        if ssd_promoted_blocks > 0 {
            self.ssd_promoted_blocks
                .fetch_add(ssd_promoted_blocks as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn snapshot(&self) -> (u64, u64) {
        (
            self.ram_blocks.load(Ordering::Relaxed),
            self.ssd_promoted_blocks.load(Ordering::Relaxed),
        )
    }
}

/// Lock-free cumulative mirrors of shared-prefix burst coalescing, GPU
/// blit-cloning, mid-tick partial emits, preemption `decode_replay`, and
/// speculative `overshoot` counters from `ContinuousPump`.
#[derive(Default)]
struct ContinuousBurstCounters {
    coalesced_requests: AtomicU64,
    blit_clones: AtomicU64,
    deduped_prefill_tokens: AtomicU64,
    active_deferred: AtomicUsize,
    leader_handoffs: AtomicU64,
    partial_emits: AtomicU64,
    overshoot_trimmed: AtomicU64,
    decode_replayed_tokens: AtomicU64,
}

impl ContinuousBurstCounters {
    fn sync_from(&self, pump: &ContinuousPump) {
        let burst = pump.prefix_burst_stats();
        let spec = pump.spec_stats();
        self.coalesced_requests
            .store(burst.coalesced_requests, Ordering::Relaxed);
        self.blit_clones.store(burst.blit_clones, Ordering::Relaxed);
        self.deduped_prefill_tokens
            .store(burst.deduped_prefill_tokens, Ordering::Relaxed);
        self.active_deferred
            .store(burst.active_deferred, Ordering::Relaxed);
        self.leader_handoffs
            .store(burst.leader_handoffs, Ordering::Relaxed);
        self.partial_emits
            .store(spec.partial_emits, Ordering::Relaxed);
        self.overshoot_trimmed
            .store(spec.overshoot_trimmed, Ordering::Relaxed);
        self.decode_replayed_tokens
            .store(spec.decode_replayed_tokens, Ordering::Relaxed);
    }

    fn burst_snapshot(&self) -> crate::continuous_pump::PrefixBurstStats {
        crate::continuous_pump::PrefixBurstStats {
            coalesced_requests: self.coalesced_requests.load(Ordering::Relaxed),
            blit_clones: self.blit_clones.load(Ordering::Relaxed),
            deduped_prefill_tokens: self.deduped_prefill_tokens.load(Ordering::Relaxed),
            active_deferred: self.active_deferred.load(Ordering::Relaxed),
            leader_handoffs: self.leader_handoffs.load(Ordering::Relaxed),
        }
    }

    fn spec_snapshot(&self) -> crate::continuous_pump::SpecPumpStats {
        crate::continuous_pump::SpecPumpStats {
            drafted_tokens: 0,
            accepted_tokens: 0,
            replayed_tokens: 0,
            partial_emits: self.partial_emits.load(Ordering::Relaxed),
            overshoot_trimmed: self.overshoot_trimmed.load(Ordering::Relaxed),
            decode_replayed_tokens: self.decode_replayed_tokens.load(Ordering::Relaxed),
        }
    }
}

/// What lives on the model thread.
struct EngineState {
    // MLX arrays stay on this thread, including per-adapter embedding heads.
    embedding_head: Option<pmetal_models::pooling::PreparedSentenceTransformerPipeline>,
    adapter_heads: std::collections::HashMap<
        String,
        pmetal_models::pooling::PreparedSentenceTransformerPipeline,
    >,
    model: DynamicModel,
    /// Optional zero-allocation direct-Metal fast-path decoder for eligible
    /// dense GGUF / SafeTensors checkpoints (`llama`, `qwen2`, `qwen3`, `mistral`).
    direct_metal: Option<pmetal_models::direct_metal_engine::DirectMetalDecoder>,
    /// Source format (`"gguf"` or `"safetensors"`) backing `direct_metal`.
    direct_metal_source: Option<&'static str>,
    /// The continuous-batching pump, while enabled. The thread runs one of its
    /// steps whenever no request is queued.
    continuous: Option<Arc<Mutex<ContinuousPump>>>,
    /// Lock-free depth mirror shared with [`InferenceEngine`].
    continuous_depth: Arc<ContinuousDepthCounters>,
    /// Lock-free burst & replay counters shared with [`InferenceEngine`].
    continuous_burst_counters: Arc<ContinuousBurstCounters>,
    /// A Qwen 3.5-family vision tower, loaded by the first request with
    /// media and kept.
    qwen_vision: Option<Qwen3_5Vision>,
    /// An Inkling 2 vision tower, loaded lazily by the first image request.
    inkling_vision: Option<Inkling2VisionModel>,
    glimmer_vision: Option<pmetal_models::architectures::glimmer_vision::GlimmerVision>,
    /// A Gemma 4 vision tower + multimodal embedder, loaded lazily by the first image request.
    gemma4_vision: Option<Gemma4Vision>,
    /// A MiniCPM-o 5.5 vision tower + resampler, loaded lazily by the first image request.
    minicpmo_vision: Option<MiniCpmOVisionModel>,
    /// A MiniCPM-o 5.5 audio encoder (`apm.*`, `audio_projection_layer.*`), loaded lazily.
    #[cfg(feature = "speech")]
    minicpmo_audio: Option<pmetal_speech::omni::minicpmo::MiniCpmOAudioEncoder>,
    /// A MiniCPM-o 5.5 TTS decoder (`tts.*`), loaded lazily for audio output requests.
    #[cfg(feature = "speech")]
    minicpmo_tts: Option<pmetal_speech::omni::minicpmo::MiniCpmOTtsDecoder>,
    /// Native Token2Wav vocoder + default reference voice prompt cache, loaded lazily.
    #[cfg(feature = "speech")]
    minicpmo_token2wav: Option<(
        pmetal_vocoder::token2wav::Token2Wav,
        pmetal_vocoder::token2wav::VoicePromptCache,
    )>,
    /// Active `/v1/realtime` MiniCPM-o 5.5 full-duplex sessions (kept strictly on the model thread).
    #[cfg(feature = "speech")]
    realtime_sessions: std::collections::HashMap<String, MiniCpmOActiveRealtime>,
    /// The drafter that speeds single-request decoding up, once enabled (see
    /// [`InferenceEngine::enable_speculation`]).
    speculator: Option<Speculator>,
    /// Hot-swappable LoRA weight deltas and bit-exact base weight snapshots.
    adapters: crate::adapters::AdapterRuntime,
}

#[cfg(feature = "speech")]
enum MiniCpmOActiveRealtime {
    Fc(Box<pmetal_speech::omni::minicpmo_fc::FcDuplexSession>),
    Standard(Box<pmetal_speech::omni::minicpmo_duplex::MiniCpmODuplexSession>),
}

impl EngineState {
    fn has_continuous_work(&self) -> bool {
        self.continuous
            .as_ref()
            .and_then(|pump| pump.lock().ok())
            .is_some_and(|pump| pump.active_slots() > 0 || pump.pending_depth() > 0)
    }

    fn has_active_adapter_name(&self, name: &str) -> bool {
        let Some(adapter_id) = self.adapters.id_of(name) else {
            return false;
        };
        self.continuous
            .as_ref()
            .and_then(|pump| pump.lock().ok())
            .is_some_and(|pump| pump.has_active_adapter(adapter_id))
    }

    /// Block until any in-flight pipelined continuous-batching decode step
    /// finishes before a foreground job touches `state.model`.
    fn flush_pending_decode(&mut self) {
        if let Some(pump) = self.continuous.as_ref()
            && let Ok(mut pump) = pump.lock()
        {
            let mut forward = ModelForward {
                model: &mut self.model,
            };
            pump.flush_pending_decode_with(&mut forward);
            self.continuous_depth
                .update(pump.active_slots(), pump.pending_depth());
        }
    }

    fn sync_active_adapter(&self, mirror: &Mutex<Option<String>>) {
        if let Ok(mut guard) = mirror.lock() {
            *guard = self.adapters.active_name().map(str::to_owned);
        }
    }

    fn activate_adapter(
        &mut self,
        requested: Option<&str>,
        prefix_cache: &Arc<Mutex<PrefixCache>>,
        mirror: &Mutex<Option<String>>,
    ) -> ServeResult<()> {
        let _ = self.activate_adapter_with_binding(requested, prefix_cache, mirror)?;
        Ok(())
    }

    fn activate_adapter_with_binding(
        &mut self,
        requested: Option<&str>,
        prefix_cache: &Arc<Mutex<PrefixCache>>,
        mirror: &Mutex<Option<String>>,
    ) -> ServeResult<(u32, Option<uuid::Uuid>)> {
        let has_active = self.has_continuous_work();
        self.adapters
            .activate(requested, &mut self.model, prefix_cache, has_active)?;
        self.sync_active_adapter(mirror);
        if self.adapters.is_multi_lora_active() {
            self.adapters.adapter_binding(requested)
        } else {
            Ok((0, None))
        }
    }
}

/// How the engine drafts, once speculative decoding is enabled.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpeculationInfo {
    /// What drafts: `qwen-mtp`, `gemma4-assistant` or `dflash`.
    pub kind: &'static str,
    /// Tokens a round drafts.
    pub draft_tokens: usize,
}

// ────────────────────────────────────────────────────────────────────────────
// Images and videos
// ────────────────────────────────────────────────────────────────────────────

/// How the engine's model reads images and videos.
enum Vision {
    /// A Qwen 3.5-family checkpoint with a vision tower. Its processor runs
    /// with the request, off the model thread; the tower runs on it.
    Qwen3_5 {
        processor: Box<QwenVlProcessor>,
        config: Box<Qwen3_5MultimodalConfig>,
    },
    /// Llama 3.2 Vision: images only, one `<|image|>` token each, read by
    /// the text model's cross-attention layers. The tower is part of the
    /// loaded model.
    Mllama {
        processor: Box<MllamaImageProcessor>,
        image_token_id: u32,
    },
    Glimmer(pmetal_data::glimmer_image::GlimmerTokens),
    /// Inkling 2 multimodal vision-language checkpoint (`inkling2` / `inkling2_loop`).
    Inkling2 {
        processor: Box<Inkling2ImageProcessor>,
    },
    /// Gemma 4 multimodal checkpoint (`gemma4` / `gemma4_unified` with a vision tower).
    Gemma4 {
        processor: Box<Gemma4ImageProcessor>,
        config: Box<Gemma4MultimodalConfig>,
    },
    /// MiniCPM-o 5.5 multimodal checkpoint (`minicpmo` with `vision_config`).
    MiniCpmO {
        image_config: Box<MiniCpmImageConfig>,
    },
    /// It can't; the reason goes into the 400.
    Unsupported(String),
}

impl Vision {
    fn detect(model_path: &Path) -> Self {
        let config = match std::fs::read_to_string(model_path.join("config.json")) {
            Ok(text) => match serde_json::from_str::<serde_json::Value>(&text) {
                Ok(config) => config,
                Err(e) => return Self::Unsupported(format!("its config.json is unreadable: {e}")),
            },
            Err(_) => return Self::Unsupported("it has no config.json".into()),
        };
        let model_type = config["model_type"].as_str().unwrap_or("unknown");
        if pmetal_models::architectures::minicpmo_vision::is_minicpmo_vision_model_type(model_type)
        {
            let init_vision = config
                .get("init_vision")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            if !init_vision || !config.get("vision_config").is_some_and(|v| v.is_object()) {
                return Self::Unsupported("it is a text-only model".into());
            }
            let vision = MiniCpmOMultimodalConfig::from_config_value(&config).and_then(|_cfg| {
                let img_cfg = MiniCpmImageConfig::from_model_dir(model_path)
                    .map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))?;
                Ok(Self::MiniCpmO {
                    image_config: Box::new(img_cfg),
                })
            });
            return vision.unwrap_or_else(|e| Self::Unsupported(e.to_string()));
        }
        if pmetal_models::architectures::qwen3_5_vision::is_qwen3_5_vision_model_type(model_type) {
            let vision = Qwen3_5MultimodalConfig::from_config_value(&config).and_then(|config| {
                let processor = QwenVlProcessor::from_model_dir(model_path)
                    .map_err(|e| pmetal_runtime::compat::Exception::custom(e.to_string()))?;
                Ok(Self::Qwen3_5 {
                    processor: Box::new(processor),
                    config: Box::new(config),
                })
            });
            return vision.unwrap_or_else(|e| Self::Unsupported(e.to_string()));
        }
        let has_tower = config.get("vision_config").is_some_and(|v| v.is_object());
        if model_type == "muse_glimmer" {
            return pmetal_models::architectures::glimmer_vision::GlimmerVision::media_tokens(
                model_path,
            )
            .map(Self::Glimmer)
            .unwrap_or_else(|e| Self::Unsupported(e.to_string()));
        }
        if model_type == "mllama" && has_tower {
            // The processor's settings; every field has the released
            // checkpoint's value as its default.
            let processor_config =
                match std::fs::read_to_string(model_path.join("preprocessor_config.json")) {
                    Ok(text) => match serde_json::from_str::<MllamaImageProcessorConfig>(&text) {
                        Ok(config) => config,
                        Err(e) => {
                            return Self::Unsupported(format!(
                                "its preprocessor_config.json is unreadable: {e}"
                            ));
                        }
                    },
                    Err(_) => MllamaImageProcessorConfig::default(),
                };
            return match MllamaImageProcessor::new(processor_config) {
                Ok(processor) => Self::Mllama {
                    processor: Box::new(processor),
                    image_token_id: config["image_token_index"].as_u64().unwrap_or(128_256) as u32,
                },
                Err(e) => Self::Unsupported(e.to_string()),
            };
        }
        if matches!(model_type, "inkling2" | "inkling2_loop") && has_tower {
            return match Inkling2ImageProcessor::from_model_dir(model_path) {
                Ok(processor) => Self::Inkling2 {
                    processor: Box::new(processor),
                },
                Err(e) => Self::Unsupported(e),
            };
        }
        if matches!(model_type, "gemma4" | "gemma4_unified") && has_tower {
            let vision = Gemma4MultimodalConfig::from_model_dir(model_path).and_then(|config| {
                let processor = Gemma4ImageProcessor::from_model_dir(model_path)?;
                Ok(Self::Gemma4 {
                    processor: Box::new(processor),
                    config: Box::new(config),
                })
            });
            return vision.unwrap_or_else(|e| Self::Unsupported(e.to_string()));
        }
        if has_tower {
            return Self::Unsupported(format!(
                "pmetal does not run the vision tower of {model_type} checkpoints in generation"
            ));
        }
        Self::Unsupported("it is a text-only model".into())
    }
}

/// A prompt ready to generate from: its token ids and, when it carries images
/// or videos, the preprocessed media they stand for.
///
/// Built by [`InferenceEngine::prepare_chat`]; a text-only prompt is just its
/// ids ([`PreparedPrompt::from_tokens`]).
#[derive(Debug, Clone)]
pub struct PreparedPrompt {
    /// The prompt's ids, each image and video expanded to its token run.
    pub input_ids: Vec<u32>,
    media: Option<Arc<PromptMedia>>,
    /// Optional SHA-256 content digest covering multimodal inputs in prompt order.
    media_digest: Option<[u8; 32]>,
    /// Tenant isolation salt mixed into prefix-cache lookup/insert keys (`0` = shared).
    cache_salt: u64,
    /// Optional lock-free observer capturing [`pmetal_cache::prefix_cache::CacheWhy::to_u8`].
    cache_why: Option<Arc<std::sync::atomic::AtomicU8>>,
    /// Optional lock-free observer capturing the restored prefix token count
    /// post-prefill (used by Anthropic streaming `message_start`).
    cached_tokens: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

impl PreparedPrompt {
    /// A text-only prompt.
    pub fn from_tokens(input_ids: Vec<u32>) -> Self {
        Self {
            input_ids,
            media: None,
            media_digest: None,
            cache_salt: 0,
            cache_why: None,
            cached_tokens: None,
        }
    }

    /// Attach a multimodal SHA-256 content digest for prefix-cache isolation.
    pub fn with_media_digest(mut self, digest: [u8; 32]) -> Self {
        self.media_digest = Some(digest);
        self
    }

    /// Update or clear the multimodal SHA-256 content digest.
    pub fn set_media_digest(&mut self, digest: Option<[u8; 32]>) {
        self.media_digest = digest;
    }

    /// Optional multimodal SHA-256 content digest covering this prompt's media.
    pub fn media_digest(&self) -> Option<[u8; 32]> {
        self.media_digest
    }

    /// Attach a tenant isolation salt for prefix-cache lookup and insertion.
    pub fn with_cache_salt(mut self, salt: u64) -> Self {
        self.cache_salt = salt;
        self
    }

    /// Update the tenant isolation salt for prefix-cache lookup and insertion.
    pub fn set_cache_salt(&mut self, salt: u64) {
        self.cache_salt = salt;
    }

    /// Active prefix-cache isolation salt (`0` for shared/unsalted).
    pub fn cache_salt(&self) -> u64 {
        self.cache_salt
    }

    /// Attach a lock-free observer slot that receives the lookup's [`pmetal_cache::prefix_cache::CacheWhy`].
    pub(crate) fn attach_cache_why(&mut self) -> Arc<std::sync::atomic::AtomicU8> {
        let slot = Arc::new(std::sync::atomic::AtomicU8::new(0));
        self.cache_why = Some(Arc::clone(&slot));
        slot
    }

    /// Attach a lock-free observer slot that receives the restored prefix token
    /// count once prefix lookup completes (before the first output token is sent).
    pub(crate) fn attach_cached_tokens(&mut self) -> Arc<std::sync::atomic::AtomicUsize> {
        let slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        self.cached_tokens = Some(Arc::clone(&slot));
        slot
    }

    /// Return the attached cached-token observer, if any.
    pub(crate) fn cached_tokens_slot(&self) -> Option<Arc<std::sync::atomic::AtomicUsize>> {
        self.cached_tokens.clone()
    }

    /// Whether the prompt carries images or videos. Such a prompt runs on the
    /// single-request GPU path: the prefix cache and the continuous-batching
    /// pump key and drive a prompt by its token ids alone, and every image's
    /// tokens are the same placeholder id whatever its pixels.
    pub fn has_media(&self) -> bool {
        self.media.is_some()
    }
}

/// A prompt's media, preprocessed: plain pixels, built off the model thread.
#[derive(Debug)]
enum PromptMedia {
    Qwen3_5 {
        images: Vec<ProcessedMedia>,
        videos: Vec<ProcessedMedia>,
    },
    /// The decoded images (their tiles are cut on the model thread, where
    /// the processor's arrays are made) and which tiles each prompt token
    /// may attend to, `[prompt, images, max_tiles]`.
    Mllama {
        processor: Box<MllamaImageProcessor>,
        images: Vec<RgbImage>,
        cross_attention_mask: Vec<f32>,
    },
    Glimmer {
        items: Vec<pmetal_data::glimmer_image::GlimmerMedia>,
    },
    /// Inkling 2 preprocessed image tiles ready to encode on the model thread.
    Inkling2 {
        images: Vec<Inkling2ProcessedImage>,
        image_token_id: u32,
    },
    /// Gemma 4 decoded images (preprocessed into arrays on the model thread).
    Gemma4 {
        processor: Box<Gemma4ImageProcessor>,
        images: Vec<RgbImage>,
        image_token_id: u32,
    },
    /// MiniCPM-o 5.5 preprocessed image slices, decoded 16 kHz mono audio clips,
    /// and Canvas M-RoPE token IDs.
    MiniCpmO {
        images: Vec<MiniCpmProcessedImage>,
        audios: Vec<Vec<f32>>,
        special_ids: MiniCpmSpecialTokenIds,
    },
}

/// A prompt's media, encoded on the model thread: what its prefill and decode
/// steps feed the model instead of plain token ids.
enum MediaForward {
    /// The prompt's embeddings with the media rows replaced by vision
    /// features, at 3-D positions; decoding continues from `next_position`,
    /// one past the prompt's largest position.
    Qwen3_5 {
        input_ids: Array,
        embeddings: Array,
        positions: Array,
        deepstack: Option<Box<(Array, Vec<Array>)>>,
        next_position: i32,
    },
    /// The prompt's ids and the projected image features with the prompt's
    /// cross-attention mask; decoding reads the features with the mask's
    /// last row, as the reference extends it for each generated token.
    Mllama {
        input_ids: Array,
        prefill: Box<CrossAttentionInputs>,
        decode: Box<CrossAttentionInputs>,
    },
    Glimmer {
        embeddings: Array,
    },
    /// Prompt embeddings with image placeholder spans replaced by Inkling 2 vision features.
    Inkling2 {
        embeddings: Array,
    },
    /// Prompt embeddings with image spans replaced by Gemma 4 vision features.
    Gemma4 {
        input_ids: Array,
        embeddings: Array,
        image_token_id: u32,
    },
}

/// The model as Llama 3.2 Vision, for a prompt the Mllama processor prepared.
fn mllama(
    model: &mut DynamicModel,
) -> Result<
    &mut pmetal_models::architectures::mllama::MllamaForConditionalGeneration,
    pmetal_runtime::compat::Exception,
> {
    model
        .as_mllama_mut()
        .ok_or_else(|| pmetal_runtime::compat::Exception::custom("not a Llama 3.2 Vision model"))
}

/// The model as the continuous-batching pump drives it.
struct ModelForward<'a> {
    model: &'a mut DynamicModel,
}

impl crate::continuous_driver::SlotForward for ModelForward<'_> {
    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut KVCache,
        recurrent: Option<&mut MambaCache>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        let input = Array::from_u32_slice(tokens, &[1, tokens.len() as i32])
            .as_dtype(Dtype::Int32.as_i32());
        self.model
            .forward_with_hybrid_cache_last(&input, None, Some(cache), recurrent)
    }

    fn forward_hybrid_batch(
        &mut self,
        input: &Array,
        rows: &[usize],
        kv: &mut pmetal_cache::kv_cache::BatchKVCache,
        states: &mut [MambaCache],
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        self.model
            .as_qwen3_next_mut()
            .ok_or_else(|| pmetal_runtime::compat::Exception::custom("unsupported hybrid model"))?
            .decode_batch(input, rows, kv, states)
    }

    fn forward_batched(
        &mut self,
        input_ids: &Array,
        active_indices: &[usize],
        cache: &mut pmetal_cache::kv_cache::FusedBatchKVCache,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        self.model.forward_batched(input_ids, active_indices, cache)
    }
}

/// The padded tokens (sequences times the longest's length) one embedding
/// batch may hold.
const EMBED_BATCH_TOKENS: usize = 8192;

/// How a model's embeddings are made, from its sentence-transformers
/// configuration (`modules.json`, the pooling module, `Normalize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EmbeddingDefaults {
    /// The pooling the model was trained with (mean when it says nothing).
    pub pooling: pmetal_models::pooling::PoolingMode,
    /// Whether its vectors are unit length. OpenAI's are, and clients
    /// compare with a dot product, so a model that states nothing is
    /// normalized too.
    pub normalize: bool,
    /// The longest input it was trained for, if it states one.
    pub max_input_tokens: Option<usize>,
}

mod retrieval;

/// Bound unread tokens and their alternative logprobs. One slot is always
/// reserved for the terminal event, even for a zero-token scoring request.
pub(crate) fn event_capacity(max_tokens: usize, alternatives: Option<usize>) -> usize {
    let window = match alternatives {
        None => 512,
        Some(n) => {
            const ALTERNATIVE_BYTES: usize = 16 * 1024;
            let bytes = n.saturating_mul(size_of::<(u32, f32)>()).max(1);
            (ALTERNATIVE_BYTES / bytes).clamp(1, 128)
        }
    };
    max_tokens.clamp(1, window) + 1
}

fn stream_capacity(params: &SamplingParams) -> usize {
    event_capacity(params.max_tokens.min(256), params.logprobs_top_n)
        + usize::from(params.prompt_logprobs_top_n.is_some())
}

/// Each stream has a single producer. A slow reader must not park the
/// shared model thread or exhaust the slot reserved for a terminal event.
fn send_bounded(tx: &tokio::sync::mpsc::Sender<TokenEvent>, ev: TokenEvent) -> bool {
    if matches!(ev, TokenEvent::Token { .. }) && tx.capacity() < 2 {
        let _ = tx.try_send(TokenEvent::Error(
            "slow consumer: unread token limit reached".into(),
        ));
        return false;
    }
    tx.try_send(ev).is_ok()
}

/// One continuous-batching step, run by the model thread between jobs: a
/// prefill chunk for one slot or a decode step for every decoding slot.
/// Reports idle when no request is pending or in flight; the job that
/// enqueues the next one wakes the thread.
fn continuous_step(state: &mut EngineState) -> Background {
    use crate::continuous_pump::Tick;

    let Some(pump) = state.continuous.as_ref() else {
        return Background::Idle;
    };
    let Ok(mut pump) = pump.lock() else {
        tracing::error!(target: "pmetal_serve::continuous_batch", "pump mutex poisoned");
        return Background::Idle;
    };
    // Admission pins a single weight set for every active and pending
    // slot. Both adapter switches and unloads refuse to change it until
    // the last request retires, including between prefill chunks.
    let mut forward = ModelForward {
        model: &mut state.model,
    };
    let result = pump.tick_pipelined(&mut forward);
    state
        .continuous_depth
        .update(pump.active_slots(), pump.pending_depth());
    state.continuous_burst_counters.sync_from(&pump);
    match result {
        Ok(Tick::Ran) => Background::Busy,
        Ok(Tick::Idle) => Background::Idle,
        // A failed step already failed its requests; anything else left
        // here is the pump's own bookkeeping, which another step won't fix.
        Err(e) => {
            tracing::error!(
                target: "pmetal_serve::continuous_batch",
                "continuous-batching scheduler error: {e:?}"
            );
            Background::Idle
        }
    }
}

/// Run an accelerated (ANE) generation and report it on `tx`: each token as
/// `run` hands it over, then `Done`, or `Error` if `run` fails. `run` is
/// given the callback to call with each token; the callback returns `false`
/// when the receiver is gone, which `run` must take as the signal to stop.
fn pump_accelerated<R>(prompt_tokens: usize, tx: &tokio::sync::mpsc::Sender<TokenEvent>, run: R)
where
    R: FnOnce(&mut dyn FnMut(u32) -> bool) -> Result<GenerationOutput, String>,
{
    if tx.is_closed() {
        return;
    }
    let start = Instant::now();
    let mut first_token_time_ms = None;
    let mut completion_tokens = 0usize;
    let mut receiver_dropped = false;
    let output = run(&mut |token| {
        if first_token_time_ms.is_none() {
            first_token_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        completion_tokens += 1;
        let sent = send_bounded(
            tx,
            TokenEvent::Token {
                id: token,
                logprob: None,
            },
        );
        receiver_dropped = !sent;
        sent
    });
    if receiver_dropped {
        return;
    }
    match output {
        Ok(output) => {
            let mut metrics = InferenceEngine::build_metrics(
                start,
                prompt_tokens,
                completion_tokens,
                first_token_time_ms,
            );
            metrics.exactness = crate::contracts::ExactnessCertificate::certify(
                crate::contracts::ServingEngineKind::Ane,
                crate::contracts::SamplingModeClass::Greedy,
                crate::contracts::ProvenanceTaint::QUANTIZED_DEMOTION,
                None,
            );
            let _ = send_bounded(
                tx,
                TokenEvent::Done {
                    finish_reason: InferenceEngine::finish_reason(&output),
                    metrics,
                    stripped_tokens: 0,
                },
            );
        }
        Err(err) => {
            tracing::error!("the ANE engine failed after {completion_tokens} tokens: {err}");
            let _ = send_bounded(
                tx,
                TokenEvent::Error(format!("the ANE engine failed: {err}")),
            );
        }
    }
}

// Default prefix-cache budgets. Generous on entries since each one is
// just a token sequence + a KV fork; the byte budget is the hard cap.
const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 16;
const DEFAULT_PREFIX_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB

/// Shared slot holding the active block-paged RAM/SSD prefix store so both the
/// single-request path and `ContinuousPump` share the same store instance.
pub(super) type SharedPagedPrefixSlot =
    Arc<Mutex<Option<Arc<Mutex<pmetal_cache::paged_prefix::PagedPrefixStore>>>>>;

/// What a GPU request needs on the model thread, besides the model.
#[derive(Clone)]
struct GpuRequestContext {
    model_path: PathBuf,
    max_seq_len: usize,
    cache_request: CacheModeRequest,
    tokenizer: Arc<pmetal_data::Tokenizer>,
    prefix_cache: Arc<Mutex<pmetal_cache::prefix_cache::PrefixCache>>,
    paged_prefix: SharedPagedPrefixSlot,
    paged_prefix_counters: Arc<PagedPrefixCounters>,
    /// Currently active adapter mirror for single-request / legacy fused mode.
    active_adapter: Arc<Mutex<Option<String>>>,
}

/// One GPU generation request, run on the model thread.
struct GpuRequest {
    input_ids: Vec<u32>,
    gen_config: GenerationConfig,
    stop_sequences: Vec<String>,
    logprobs_top_n: Option<usize>,
    /// Score the prompt, with this many alternatives per token.
    prompt_logprobs_top_n: Option<usize>,
    /// The grammar the output must conform to.
    constraint: Option<crate::structured::Constraint>,
    /// Optional cap on reasoning tokens.
    thinking_budget: Option<usize>,
    /// The images and videos the prompt's media tokens stand for.
    media: Option<Arc<PromptMedia>>,
    /// Optional SHA-256 content digest covering multimodal inputs.
    media_digest: Option<[u8; 32]>,
    /// Registered LoRA adapter to activate before running the forward pass.
    adapter: Option<String>,
    /// Tenant prefix-cache isolation salt (`0` = shared).
    cache_salt: u64,
    /// Optional lock-free observer slot for `CacheWhy`.
    cache_why: Option<Arc<std::sync::atomic::AtomicU8>>,
    cached_tokens: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

mod config;
mod decode;
mod generate;
#[cfg(feature = "speech")]
pub use generate::{
    RealtimeSessionConfig, RealtimeToolCall, RealtimeUnitReply, RealtimeUnitRequest,
};
mod prompt;

#[cfg(test)]
mod tests;
