//! Core inference engine that wraps model + tokenizer + generation.

use crate::continuous_pump::ContinuousPump;
use crate::error::{ServeError, ServeResult};
use crate::types::ChatMessage;
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_cache::prefix_cache::PrefixCache;
use pmetal_data::chat_templates::{ChatTemplate, ChatTemplateType, detect_chat_template};
use pmetal_data::image_processing::{
    Gemma4ImageProcessor, MllamaImageProcessor, MllamaImageProcessorConfig,
    expand_gemma4_image_placeholders, mllama_cross_attention_mask,
};
use pmetal_data::inference_config::collect_all_stop_tokens;
use pmetal_data::qwen_vl_processing::{ProcessedMedia, QwenVlProcessor, RgbImage};
use pmetal_models::architectures::gemma4_vision::{
    Gemma4MultimodalConfig, Gemma4Vision, merge_gemma4_image_features,
};
use pmetal_models::architectures::inkling2::{
    Inkling2ImageProcessor, Inkling2ProcessedImage, Inkling2VisionModel, expand_image_placeholders,
    merge_inkling2_image_features,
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
use std::sync::atomic::{AtomicUsize, Ordering};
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

/// How many of the newest generated tokens a stop sequence ends in, when the
/// generated text now ends with one of `stop_sequences` (the longest, if
/// several): those tokens are stripped from the output.
///
/// A stop sequence need not start where a token does (`END` can arrive as
/// ` E` and `ND`), so the tokens counted are all those that overlap it; the
/// text before it in the first of them goes with the token. Only the tail of
/// the generation is decoded, as many tokens as the longest stop sequence
/// has bytes (every token decodes to at least one), because this runs after
/// every token and decoding all of it would make a long generation quadratic.
pub(crate) fn detect_stop_sequence_suffix(
    tokenizer: &pmetal_data::Tokenizer,
    generated: &[u32],
    stop_sequences: &[String],
) -> Option<usize> {
    let longest = stop_sequences.iter().map(String::len).max().unwrap_or(0);
    if generated.is_empty() || longest == 0 {
        return None;
    }
    let tail = &generated[generated.len().saturating_sub(longest + 4)..];

    let decoded = tokenizer.decode(tail).unwrap_or_default();
    let matched = stop_sequences
        .iter()
        .filter(|seq| !seq.is_empty() && decoded.ends_with(seq.as_str()))
        .max_by_key(|seq| seq.len())?;

    (1..=tail.len()).find(|&strip_tokens| {
        tokenizer
            .decode(&tail[tail.len() - strip_tokens..])
            .is_ok_and(|suffix| suffix.ends_with(matched.as_str()))
    })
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
    /// How the model embeds text.
    embedding: EmbeddingDefaults,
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
    /// The continuous-batching pump while it is enabled (`None` by
    /// default). The model thread drives it.
    continuous: Mutex<Option<Arc<Mutex<ContinuousPump>>>>,
    /// Lock-free mirror of continuous-batching `(active_slots, pending_depth, max_slots)`
    /// updated on enqueue, tick, enable, and disable so HTTP callers never block on `pump`.
    continuous_depth: Arc<ContinuousDepthCounters>,
    /// How the engine drafts, when it does.
    speculation: Mutex<Option<SpeculationInfo>>,
    /// Mirror of the currently active LoRA adapter on the model thread (`None`
    /// = unmodified base model weights), readable without blocking the thread.
    active_adapter: Arc<Mutex<Option<String>>>,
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
        self.active.store(active, Ordering::Relaxed);
        self.pending.store(pending, Ordering::Relaxed);
    }

    fn set_capacity(&self, capacity: usize) {
        self.capacity.store(capacity, Ordering::Relaxed);
    }

    fn clear(&self) {
        self.active.store(0, Ordering::Relaxed);
        self.pending.store(0, Ordering::Relaxed);
        self.capacity.store(0, Ordering::Relaxed);
    }

    fn depth(&self) -> (usize, usize) {
        (
            self.active.load(Ordering::Relaxed),
            self.pending.load(Ordering::Relaxed),
        )
    }

    fn capacity(&self) -> usize {
        self.capacity.load(Ordering::Relaxed)
    }
}

/// What lives on the model thread.
struct EngineState {
    model: DynamicModel,
    /// The continuous-batching pump, while enabled. The thread runs one of its
    /// steps whenever no request is queued.
    continuous: Option<Arc<Mutex<ContinuousPump>>>,
    /// Lock-free depth mirror shared with [`InferenceEngine`].
    continuous_depth: Arc<ContinuousDepthCounters>,
    /// A Qwen 3.5-family vision tower, loaded by the first request with
    /// media and kept.
    qwen_vision: Option<Qwen3_5Vision>,
    /// An Inkling 2 vision tower, loaded lazily by the first image request.
    inkling_vision: Option<Inkling2VisionModel>,
    /// A Gemma 4 vision tower + multimodal embedder, loaded lazily by the first image request.
    gemma4_vision: Option<Gemma4Vision>,
    /// The drafter that speeds single-request decoding up, once enabled (see
    /// [`InferenceEngine::enable_speculation`]).
    speculator: Option<Speculator>,
    /// Hot-swappable LoRA weight deltas and bit-exact base weight snapshots.
    adapters: crate::adapters::AdapterRuntime,
}

impl EngineState {
    fn has_continuous_work(&self, include_pending: bool) -> bool {
        self.continuous
            .as_ref()
            .and_then(|pump| pump.lock().ok())
            .is_some_and(|pump| {
                pump.active_slots() > 0 || (include_pending && pump.pending_depth() > 0)
            })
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
        include_pending: bool,
    ) -> ServeResult<()> {
        let has_active = self.has_continuous_work(include_pending);
        self.adapters
            .activate(requested, &mut self.model, prefix_cache, has_active)?;
        self.sync_active_adapter(mirror);
        Ok(())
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
    /// Inkling 2 multimodal vision-language checkpoint (`inkling2` / `inkling2_loop`).
    Inkling2 {
        processor: Box<Inkling2ImageProcessor>,
    },
    /// Gemma 4 multimodal checkpoint (`gemma4` / `gemma4_unified` with a vision tower).
    Gemma4 {
        processor: Box<Gemma4ImageProcessor>,
        config: Box<Gemma4MultimodalConfig>,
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
    /// Tenant isolation salt mixed into prefix-cache lookup/insert keys (`0` = shared).
    cache_salt: u64,
    /// Optional lock-free observer capturing [`pmetal_cache::prefix_cache::CacheWhy::to_u8`].
    cache_why: Option<Arc<std::sync::atomic::AtomicU8>>,
}

impl PreparedPrompt {
    /// A text-only prompt.
    pub fn from_tokens(input_ids: Vec<u32>) -> Self {
        Self {
            input_ids,
            media: None,
            cache_salt: 0,
            cache_why: None,
        }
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
    /// Prompt embeddings with image placeholder spans replaced by Inkling 2 vision features.
    Inkling2 { embeddings: Array },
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

impl EmbeddingDefaults {
    fn read(model_path: &Path) -> Self {
        let defaults = Self {
            pooling: pmetal_models::pooling::PoolingMode::Mean,
            normalize: true,
            max_input_tokens: None,
        };
        // A single-file model (a GGUF) has no sibling configuration to read.
        if model_path.is_file() {
            return defaults;
        }
        match pmetal_models::pooling::SentenceTransformerConfig::from_dir(model_path) {
            Ok(Some(config)) => Self {
                pooling: config.pooling,
                normalize: config.normalize,
                max_input_tokens: config.max_seq_length,
            },
            Ok(None) => defaults,
            Err(e) => {
                tracing::warn!(
                    "the sentence-transformers configuration is not usable ({e}); embedding with mean pooling"
                );
                defaults
            }
        }
    }
}

/// Push an event into a per-client channel without letting a stalled TCP
/// reader deadlock the shared `ModelThread` (Slowloris DoS).
fn send_bounded(tx: &tokio::sync::mpsc::Sender<TokenEvent>, mut ev: TokenEvent) -> bool {
    const STALL_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);
    let deadline = std::time::Instant::now() + STALL_LIMIT;
    loop {
        match tx.try_send(ev) {
            Ok(()) => return true,
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => return false,
            Err(tokio::sync::mpsc::error::TrySendError::Full(returned)) => {
                if std::time::Instant::now() >= deadline {
                    tracing::warn!(
                        "Cancelling stalled streaming client (write backpressure exceeded 250ms)"
                    );
                    return false;
                }
                ev = returned;
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }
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
    // Continuous batching serves unmodified base weights only. Never step a
    // batch while a LoRA adapter is still fused into `state.model`.
    if state.adapters.active_name().is_some() {
        if pump.active_slots() == 0 && pump.pending_depth() == 0 {
            return Background::Idle;
        }
        tracing::error!(
            target: "pmetal_serve::continuous_batch",
            active_adapter = ?state.adapters.active_name(),
            "refusing to run continuous-batching step while a LoRA adapter is active"
        );
        return Background::Idle;
    }
    let mut forward = ModelForward {
        model: &mut state.model,
    };
    let result = pump.tick(&mut forward);
    state
        .continuous_depth
        .update(pump.active_slots(), pump.pending_depth());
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
            let metrics = InferenceEngine::build_metrics(
                start,
                prompt_tokens,
                completion_tokens,
                first_token_time_ms,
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

/// What a GPU request needs on the model thread, besides the model.
#[derive(Clone)]
struct GpuRequestContext {
    model_path: PathBuf,
    max_seq_len: usize,
    cache_request: CacheModeRequest,
    tokenizer: Arc<pmetal_data::Tokenizer>,
    prefix_cache: Arc<Mutex<pmetal_cache::prefix_cache::PrefixCache>>,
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
    /// Registered LoRA adapter to activate before running the forward pass.
    adapter: Option<String>,
    /// Tenant prefix-cache isolation salt (`0` = shared).
    cache_salt: u64,
    /// Optional lock-free observer slot for `CacheWhy`.
    cache_why: Option<Arc<std::sync::atomic::AtomicU8>>,
}

impl InferenceEngine {
    fn create_request_caches(
        model: &DynamicModel,
        model_path: &Path,
        max_seq_len: usize,
        request: CacheModeRequest,
    ) -> (KVCache, Option<MambaCache>) {
        let base_cache = model.create_cache(max_seq_len);
        let selection = select_cache_mode_for_model(
            base_cache.config(),
            model_path,
            model.num_parameters(),
            request,
        );
        log_cache_selection(&selection, max_seq_len);
        let cache = model.create_cache_with_mode(max_seq_len, selection.mode);
        let mamba_cache = model.create_mamba_cache();
        (cache, mamba_cache)
    }

    /// Create a new inference engine, loading the model with `load`.
    ///
    /// `load` runs on the engine's model thread, where the model stays: it
    /// has to be built there, since arrays it leaves unevaluated can't be
    /// evaluated on any other thread. Returns once the model is loaded, or
    /// with the error `load` returned.
    pub fn new(
        load: impl FnOnce() -> anyhow::Result<DynamicModel> + Send + 'static,
        tokenizer: pmetal_data::Tokenizer,
        model_id: String,
        model_path: &std::path::Path,
        max_seq_len: usize,
    ) -> anyhow::Result<Self> {
        Self::new_with_backend(
            load,
            tokenizer,
            model_id,
            model_path,
            max_seq_len,
            true,
            4096,
        )
    }

    /// Create a new inference engine with explicit backend controls. See
    /// [`new`](Self::new) for `load`.
    pub fn new_with_backend(
        load: impl FnOnce() -> anyhow::Result<DynamicModel> + Send + 'static,
        tokenizer: pmetal_data::Tokenizer,
        model_id: String,
        model_path: &std::path::Path,
        max_seq_len: usize,
        ane_enabled: bool,
        ane_max_seq_len: usize,
    ) -> anyhow::Result<Self> {
        let chat_template = detect_chat_template(model_path, &model_id);

        // Collect stop tokens from all available sources using the canonical
        // `collect_all_stop_tokens` implementation from pmetal-data.
        // This merges generation_config.json EOS, chat-template EOS, tokenizer
        // EOS, and 11 well-known special token probes — deduplicated.
        let template_type: Option<ChatTemplateType> = Some(chat_template.template_type);
        let stop_token_ids = collect_all_stop_tokens(model_path, &tokenizer, template_type);

        let preferred_backend = match std::fs::read_to_string(model_path.join("config.json")) {
            Ok(config_text) => match serde_json::from_str::<serde_json::Value>(&config_text) {
                Ok(config_json) => select_accelerated_backend(&config_json, ane_enabled)
                    .map_err(anyhow::Error::msg)?,
                Err(err) if ane_enabled => {
                    anyhow::bail!("--ane was asked for, but config.json does not parse: {err}")
                }
                Err(_) => PreferredGenerationBackend::Gpu,
            },
            Err(err) if ane_enabled => {
                anyhow::bail!("--ane was asked for, but config.json cannot be read: {err}")
            }
            Err(_) => PreferredGenerationBackend::Gpu,
        };

        let load_started = Instant::now();
        let continuous_depth = Arc::new(ContinuousDepthCounters::default());
        let continuous_depth_thread = Arc::clone(&continuous_depth);
        let num_params_holder = Arc::new(AtomicUsize::new(0));
        let num_params_thread = Arc::clone(&num_params_holder);

        let model = ModelThread::spawn_with_background(
            "pmetal-model",
            move || {
                load().and_then(|mut model| {
                    num_params_thread.store(model.num_parameters(), Ordering::Relaxed);
                    if let Ok(group) = pmetal_runtime::distributed::Group::init(false)
                        && group.size() > 1
                    {
                        let world_size = group.size();
                        match model.shard_for_tensor_parallel(Arc::new(group)) {
                            Ok(true) => tracing::info!(
                                world_size,
                                "Inference engine sharded model across JACCL tensor-parallel ranks"
                            ),
                            Ok(false) => tracing::warn!(
                                world_size,
                                "Distributed group active, but tensor parallelism is not supported for this architecture; running replicated"
                            ),
                            Err(e) => return Err(anyhow::anyhow!(
                                "tensor-parallel model sharding failed: {e}"
                            )),
                        }
                    }
                    Ok(EngineState {
                        model,
                        continuous: None,
                        continuous_depth: continuous_depth_thread,
                        qwen_vision: None,
                        inkling_vision: None,
                        gemma4_vision: None,
                        speculator: None,
                        adapters: crate::adapters::AdapterRuntime::new(),
                    })
                })
            },
            continuous_step,
        )
        .map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;

        tracing::info!(
            "Inference engine ready: model_id={}, stop_tokens={:?}",
            model_id,
            stop_token_ids
        );
        tracing::info!(
            model = %model_path.display(),
            backend = ?preferred_backend,
            ane_enabled,
            ane_max_seq_len,
            "Selected serving generation backend"
        );

        let canonical_ns = model_path
            .canonicalize()
            .unwrap_or_else(|_| model_path.to_path_buf())
            .display()
            .to_string();
        let vision = Vision::detect(model_path);
        let has_vision = !matches!(vision, Vision::Unsupported(_));
        let has_thinking = chat_template.has_thinking();
        let load_duration_ns = load_started.elapsed().as_nanos() as u64;
        let model_meta = ModelMetadata::from_model(
            &model_id,
            model_path,
            num_params_holder.load(Ordering::Relaxed),
            has_vision,
            has_thinking,
            load_duration_ns,
        );
        Ok(Self {
            model,
            tokenizer: Arc::new(tokenizer),
            chat_template,
            vocab: Arc::new(std::sync::OnceLock::new()),
            grammar: Arc::new(std::sync::OnceLock::new()),
            model_vocab: model_vocab_size(model_path),
            embedding: EmbeddingDefaults::read(model_path),
            vision,
            model_id,
            model_path: model_path.to_path_buf(),
            max_seq_len,
            context_tokens: pmetal_data::inference_config::context_window(model_path)
                .map_or(max_seq_len, |window| window.min(max_seq_len)),
            ane_max_seq_len,
            ane_draft_path: None,
            backend: preferred_backend,
            stop_token_ids,
            created_at: chrono::Utc::now().timestamp(),
            cache_request: CacheModeRequest::default(),
            prefix_cache: Arc::new(Mutex::new(
                pmetal_cache::prefix_cache::PrefixCache::new(
                    DEFAULT_PREFIX_CACHE_ENTRIES,
                    DEFAULT_PREFIX_CACHE_BYTES,
                )
                .with_model_namespace(format!("{canonical_ns}|fp8=false")),
            )),
            continuous: Mutex::new(None),
            continuous_depth,
            speculation: Mutex::new(None),
            active_adapter: Arc::new(Mutex::new(None)),
            model_meta,
            #[cfg(feature = "distributed")]
            disaggregated_prefill: Arc::new(Mutex::new(None)),
        })
    }

    /// Draft with the DFlash draft model in `path` when generating on the ANE
    /// (run on the GPU, reading the ANE model's hidden states).
    pub fn with_ane_drafter(mut self, path: std::path::PathBuf) -> Self {
        self.ane_draft_path = Some(path);
        self
    }

    /// Choose every request's KV cache as `request` asks, by the one policy
    /// `pmetal infer` uses (see [`pmetal_models::cache_policy`]): an explicit
    /// mode is honoured, anything else is fp16 unless the weights and the
    /// cache would crowd the device, then 8-bit.
    pub fn with_cache_request(mut self, request: CacheModeRequest) -> Self {
        self.cache_request = request;
        if let Ok(mut pc) = self.prefix_cache.lock() {
            let base = pc
                .model_namespace()
                .split_once("|fp8=")
                .map_or_else(|| pc.model_namespace().to_owned(), |(b, _)| b.to_owned());
            pc.set_model_namespace(format!("{base}|fp8={}", request.fp8));
        }
        self
    }

    /// Stamp a prefix-cache namespace suffix (e.g. startup LoRA adapter path) so
    /// prefix entries are strictly isolated across adapters and model configurations.
    pub fn set_prefix_cache_lora_namespace(&self, lora_path: Option<&Path>) {
        if let Ok(mut pc) = self.prefix_cache.lock() {
            let cur = pc.model_namespace().to_owned();
            let base = cur
                .split_once("|lora=")
                .map_or(cur.as_str(), |(b, _)| b)
                .to_owned();
            let next = match lora_path {
                Some(p) => {
                    let canon = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
                    format!("{base}|lora={}", canon.display())
                }
                None => base,
            };
            pc.set_model_namespace(next);
        }
    }

    /// Override the default prefix-cache budgets. `max_entries = 0`
    /// disables RAM entries; `max_bytes = 0` leaves the byte axis unbounded.
    pub fn set_prefix_cache_limits(&self, max_entries: usize, max_bytes: usize) {
        if let Ok(mut pc) = self.prefix_cache.lock() {
            pc.set_limits(max_entries, max_bytes);
        }
    }

    /// Attach an SSD-backed spillover & persistence tier to the prefix cache.
    pub fn enable_prefix_cache_disk(&self, dir: PathBuf, max_bytes: usize) -> ServeResult<()> {
        let mut pc = self.prefix_cache.lock().map_err(|_| ServeError::Busy)?;
        pc.enable_disk_tier(dir, max_bytes)
            .map_err(|e| ServeError::Internal(format!("prefix cache disk tier: {e}")))
    }

    /// Attach an SSD-backed spillover & persistence tier using a bounded
    /// background utility-QoS writer thread.
    pub fn enable_prefix_cache_disk_async(
        &self,
        dir: PathBuf,
        max_bytes: usize,
        max_inflight: usize,
    ) -> ServeResult<()> {
        let mut pc = self.prefix_cache.lock().map_err(|_| ServeError::Busy)?;
        pc.enable_disk_tier_async(dir, max_bytes, max_inflight)
            .map_err(|e| ServeError::Internal(format!("prefix cache disk tier: {e}")))
    }

    /// Wait for any queued background SSD prefix spills to finish.
    pub fn flush_prefix_cache_disk(&self) {
        if let Ok(mut pc) = self.prefix_cache.lock() {
            pc.flush_disk_tier();
        }
    }

    /// Clear every entry from both RAM and SSD prefix caches, returning
    /// `(ram_entries_cleared, disk_entries_cleared)`.
    pub fn flush_prefix_cache(&self) -> (usize, usize) {
        match self.prefix_cache.lock() {
            Ok(mut pc) => pc.flush(),
            Err(_) => (0, 0),
        }
    }

    /// Requests waiting for the model: queued behind the one it is running,
    /// and, under continuous batching, waiting for a slot.
    pub fn queue_depth(&self) -> usize {
        self.model.pending() + self.continuous_batching_depth().1
    }

    /// Snapshot of prefix-cache stats: `(entries, bytes, hits, misses, hit_rate)`.
    pub fn prefix_cache_stats(&self) -> (usize, usize, u64, u64, f64) {
        match self.prefix_cache.lock() {
            Ok(pc) => (pc.len(), pc.bytes(), pc.hits(), pc.misses(), pc.hit_rate()),
            Err(_) => (0, 0, 0, 0, 0.0),
        }
    }

    /// Snapshot of SSD prefix-cache tier stats: `(disk_entries, disk_bytes)`.
    pub fn prefix_cache_disk_stats(&self) -> (usize, usize) {
        match self.prefix_cache.lock() {
            Ok(pc) => (pc.disk_len(), pc.disk_bytes()),
            Err(_) => (0, 0),
        }
    }

    /// Speed single-request decoding up with a drafter: a Qwen 3.5-family
    /// model's MTP head, a Gemma 4 assistant or a DFlash draft model (see
    /// [`SpeculatorSpec`]). The model thread loads it and checks it fits the
    /// model; from then on every request that can run on it does, and gets the
    /// tokens plain decoding would give (greedy), or draws from the same
    /// distribution (sampled), only sooner. A request that wants log-probabilities
    /// or carries an image decodes plainly.
    ///
    /// Continuous batching serves many requests at once, which a drafter
    /// does not: asking for both is an error, whichever came first. So is the
    /// ANE backend, which has its own drafter.
    ///
    /// # Errors
    ///
    /// The drafter cannot be loaded, does not fit the model, or the engine is
    /// already drafting, batching or on the ANE.
    pub fn enable_speculation(&self, spec: SpeculatorSpec) -> ServeResult<SpeculationInfo> {
        self.enable_speculation_with(move |model, max_seq_len| {
            Speculator::load(model, &spec, max_seq_len)
        })
    }

    /// [`enable_speculation`](Self::enable_speculation) with a drafter the
    /// caller builds: `load` runs on the model thread, given the model and
    /// the longest sequence a request holds.
    pub fn enable_speculation_with(
        &self,
        load: impl FnOnce(&DynamicModel, usize) -> Result<Speculator, pmetal_runtime::compat::Exception>
        + Send
        + 'static,
    ) -> ServeResult<SpeculationInfo> {
        let refuse = |why: &str| ServeError::Internal(why.to_string());
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(refuse(
                "speculative decoding on the GPU is not for --ane, which drafts with its own DFlash draft model",
            ));
        }
        let mut current = self.speculation.lock().map_err(|_| ServeError::Busy)?;
        if current.is_some() {
            return Err(refuse("speculative decoding is already enabled"));
        }
        let max_seq_len = self.max_seq_len;
        let info = self
            .model
            .call(
                move |state| -> Result<SpeculationInfo, pmetal_runtime::compat::Exception> {
                    let speculator = load(&state.model, max_seq_len)?;
                    let info = SpeculationInfo {
                        kind: speculator.kind(),
                        draft_tokens: speculator.draft_tokens(),
                    };
                    state.speculator = Some(speculator);
                    Ok(info)
                },
            )
            .map_err(|_| ServeError::ModelNotLoaded)?
            .map_err(ServeError::Model)?;
        *current = Some(info.clone());
        Ok(info)
    }

    /// How the engine drafts, when speculative decoding is enabled.
    pub fn speculation(&self) -> Option<SpeculationInfo> {
        self.speculation.lock().ok().and_then(|info| info.clone())
    }

    /// Configure the maximum number of dynamically loaded LoRA adapters
    /// held simultaneously in unified memory.
    pub fn set_max_adapters(&self, max_loaded: usize) -> ServeResult<()> {
        self.model
            .call(move |state| state.adapters.set_max_loaded(max_loaded))
            .map_err(|_| ServeError::ModelNotLoaded)
    }

    /// Load and validate a LoRA adapter's `.safetensors` weights on the model
    /// thread so requests can activate it on the data plane.
    pub fn load_adapter(
        &self,
        name: &str,
        path: &Path,
    ) -> ServeResult<crate::adapters::LoadedAdapterMeta> {
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(ServeError::unsupported(
                "adapter",
                "dynamic LoRA adapters are not supported on the ANE backend",
            ));
        }
        let name = name.to_owned();
        let path = path.to_path_buf();
        self.model
            .call(move |state| state.adapters.load_adapter(&name, &path, &mut state.model))
            .map_err(|_| ServeError::ModelNotLoaded)?
    }

    /// Unload a LoRA adapter from the model thread. If it was currently fused
    /// into the model, bit-exact base weights are restored immediately.
    pub fn unload_adapter(&self, name: &str) -> ServeResult<()> {
        let name = name.to_owned();
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        self.model
            .call(move |state| {
                let has_active_slots = state.has_continuous_work(true);
                state.adapters.unload_adapter(
                    &name,
                    &mut state.model,
                    &prefix_cache,
                    has_active_slots,
                )?;
                state.sync_active_adapter(&active_mirror);
                Ok(())
            })
            .map_err(|_| ServeError::ModelNotLoaded)?
    }

    /// Currently active LoRA adapter fused into the model (`None` = unmodified
    /// base weights).
    pub fn active_adapter(&self) -> Option<String> {
        self.active_adapter
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Whether both speculative decoding and continuous batching are enabled,
    /// allowing lone requests to speculate while concurrent bursts batch.
    pub fn adaptive_speculation_active(&self) -> bool {
        self.speculation().is_some() && self.continuous_batching_enabled()
    }

    /// Enable continuous batching with the given capacity. The model thread
    /// then runs one scheduler step (a prefill chunk or a decode step across
    /// the decoding slots) whenever no other request is queued, and sleeps
    /// when nothing is in flight.
    ///
    /// While enabled, callers dispatch requests through
    /// [`generate_batched`](Self::generate_batched). The single-request
    /// `generate` / `generate_streaming` paths continue to work; each runs
    /// to completion between two scheduler steps.
    ///
    /// Calling this twice is a no-op that returns `Ok` — the first
    /// configuration wins. Use
    /// [`disable_continuous_batching`](Self::disable_continuous_batching)
    /// first if you need to reconfigure.
    ///
    /// `cache_config` must match the model (num_layers, n_kv_heads,
    /// head_dim, max_seq_len). A mismatch will surface as a shape
    /// error on the first forward pass. Blocks until the model thread is
    /// free to set the pump up.
    pub fn enable_continuous_batching(
        &self,
        batcher_config: crate::continuous_batch::BatcherConfig,
        cache_config: KVCacheConfig,
    ) -> ServeResult<()> {
        let mut guard = self.continuous.lock().map_err(|_| ServeError::Busy)?;
        if guard.is_some() {
            return Ok(());
        }
        let tokenizer = Arc::clone(&self.tokenizer);
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let per_slot_decode = batcher_config.per_slot_decode;
        let pump = self
            .model
            .call(move |state| {
                let mut pump = ContinuousPump::new_with_prefix_cache(
                    batcher_config,
                    cache_config,
                    Some(tokenizer),
                    Some(prefix_cache),
                );
                // A hybrid model's slots each carry their own recurrent
                // state, and share no prefix cache. Otherwise a model with a
                // fused decode forward decodes its requests together, when
                // its cache is a plain dense one.
                if let Some(template) = state.model.create_mamba_cache() {
                    pump = pump.with_recurrent_state(&template);
                } else if !per_slot_decode && state.model.supports_fused_batched() {
                    if let Err(e) = pump.enable_fused_decode() {
                        tracing::info!("continuous batching decodes one request at a time: {e}");
                    }
                }
                let max_slots = pump.max_slots();
                let pump = Arc::new(Mutex::new(pump));
                state.continuous = Some(Arc::clone(&pump));
                state.continuous_depth.set_capacity(max_slots);
                state.continuous_depth.update(0, 0);
                pump
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        *guard = Some(pump);
        Ok(())
    }

    /// Stop continuous batching and drop the pump. Requests still in it see
    /// their receivers close.
    pub fn disable_continuous_batching(&self) {
        if let Ok(mut guard) = self.continuous.lock() {
            if guard.take().is_some() {
                self.continuous_depth.clear();
                let _ = self.model.submit(|state| {
                    state.continuous = None;
                    state.continuous_depth.clear();
                });
            }
        }
    }

    /// Dispatch a request through the continuous-batching pump.
    ///
    /// Returns an mpsc receiver that emits one `TokenEvent::Token` per
    /// generated token and exactly one `TokenEvent::Done` /
    /// `TokenEvent::Error` terminator — mirroring the streaming
    /// contract of `generate_streaming`. A request the pump's queue has
    /// no room for runs on the single-request path instead, into the
    /// same receiver.
    ///
    /// Errors if continuous batching is not enabled (call
    /// [`enable_continuous_batching`](Self::enable_continuous_batching)
    /// first) or the model thread has exited.
    pub fn generate_batched(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
    ) -> ServeResult<tokio::sync::mpsc::Receiver<TokenEvent>> {
        Self::validate_params(&params, self.max_seq_len)?;
        if input_ids.is_empty() {
            return Err(ServeError::BadRequest("the prompt is empty".into()));
        }
        if params.prompt_logprobs_top_n.is_some() {
            return Err(ServeError::BadRequest(
                "prompt log-probabilities are scored in a request of their own, not in a batch"
                    .into(),
            ));
        }
        if !self.continuous_batching_enabled() {
            return Err(ServeError::Internal(
                "continuous batching not enabled; call enable_continuous_batching first".into(),
            ));
        }

        let gen_config = self.build_generation_config(&params);
        let slot_params = crate::continuous_batch::SlotParams {
            max_new_tokens: gen_config.max_new_tokens,
            stop_tokens: gen_config.stop_tokens.clone(),
            stop_sequences: params.stop_sequences.clone(),
            prefill_step_size: gen_config.prefill_step_size,
            logprobs_top_n: params.logprobs_top_n,
        };
        let request = GpuRequest {
            input_ids: input_ids.to_vec(),
            gen_config,
            stop_sequences: params.stop_sequences,
            logprobs_top_n: params.logprobs_top_n,
            prompt_logprobs_top_n: None,
            constraint: params.constraint,
            thinking_budget: params.thinking_budget,
            media: None,
            adapter: params.adapter,
            cache_salt: 0,
            cache_why: None,
        };
        let slot_budget = params.thinking_budget.map(|budget| {
            crate::structured::ThinkingBudget::new(&self.tokenizer, input_ids, budget)
        });
        let ctx = self.gpu_request_context();
        // Room for every event the request can produce: the scheduler never
        // waits on one slow reader, and a full channel would drop tokens.
        let (tx, rx) =
            tokio::sync::mpsc::channel::<TokenEvent>(ContinuousPump::events_capacity(&slot_params));

        // Enqueueing touches the prefix cache's KV snapshots, so it runs on
        // the model thread too; queueing the job also wakes the scheduler.
        self.model
            .submit(move |state| {
                // Continuous batching serves the base model only. If a prior
                // single-request LoRA job fused an adapter between route check
                // and execution, either restore base weights cleanly (when no
                // slots are active) or execute this request on the single path.
                if request.adapter.is_some() {
                    Self::stream_on_model(state, &ctx, request, &tx);
                    return;
                }
                if state.adapters.active_name().is_some()
                    && let Err(err) =
                        state.activate_adapter(None, &ctx.prefix_cache, &ctx.active_adapter, true)
                {
                    let _ = send_bounded(&tx, TokenEvent::Error(err.to_string()));
                    return;
                }
                let enqueued = match state.continuous.as_ref().map(|pump| pump.lock()) {
                    Some(Ok(mut pump)) => {
                        let res = pump.enqueue_with_sender(
                            request.input_ids.clone(),
                            slot_params,
                            request.gen_config.clone(),
                            request.constraint.clone(),
                            tx.clone(),
                        );
                        if let (Ok(slot), Some(budget)) = (&res, slot_budget) {
                            pump.set_thinking_budget(*slot, budget);
                        }
                        state
                            .continuous_depth
                            .update(pump.active_slots(), pump.pending_depth());
                        res
                    }
                    Some(Err(_)) => {
                        let _ = tx.try_send(TokenEvent::Error(
                            "continuous-batching pump poisoned".into(),
                        ));
                        return;
                    }
                    None => {
                        let _ = tx
                            .try_send(TokenEvent::Error("continuous batching was disabled".into()));
                        return;
                    }
                };
                if let Err(e) = enqueued {
                    tracing::warn!(
                        "continuous-batching enqueue failed ({e}); running the request on the \
                         single-request path"
                    );
                    Self::stream_on_model(state, &ctx, request, &tx);
                }
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        Ok(rx)
    }

    /// Whether continuous batching has been enabled on this engine.
    pub fn continuous_batching_enabled(&self) -> bool {
        self.continuous.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    fn create_continuous_cache_config(&self) -> ServeResult<KVCacheConfig> {
        let model_path = self.model_path.clone();
        let max_seq_len = self.max_seq_len;
        let cache_request = self.cache_request;
        self.model
            .call(move |state| {
                let (cache, _) = Self::create_request_caches(
                    &state.model,
                    &model_path,
                    max_seq_len,
                    cache_request,
                );
                cache.config().clone()
            })
            .map_err(|_| ServeError::ModelNotLoaded)
    }

    /// Convenience wrapper that derives the KV-cache config from the
    /// loaded model and calls
    /// [`enable_continuous_batching`](Self::enable_continuous_batching).
    ///
    /// The cache config comes from `DynamicModel::create_cache(max_seq_len)`
    /// so it matches exactly what `create_request_caches` hands out for
    /// single-request generation.
    pub fn enable_continuous_batching_auto(
        &self,
        mut batcher_config: crate::continuous_batch::BatcherConfig,
    ) -> ServeResult<()> {
        let cache_config = self.create_continuous_cache_config()?;
        if batcher_config.max_blocks == 0 {
            // As many blocks as the device can hold beside the model, though
            // never more than every slot could fill.
            let block_size = batcher_config.effective_block_size();
            let per_position = cache_config.memory_footprint() / cache_config.max_seq_len.max(1);
            // The prefix cache may fill its byte budget beside the model.
            let prefix_bytes = self
                .prefix_cache
                .lock()
                .map_or(0, |cache| cache.max_bytes());
            batcher_config.max_blocks = crate::continuous_batch::kv_block_budget(
                pmetal_runtime::inline_array::get_max_recommended_size(),
                pmetal_runtime::inline_array::get_active_memory() + prefix_bytes,
                per_position * block_size,
                batcher_config.max_slots.max(1) * self.max_seq_len.div_ceil(block_size),
            );
            tracing::info!(
                blocks = batcher_config.max_blocks,
                block_size,
                "continuous batching KV budget"
            );
        }
        self.enable_continuous_batching(batcher_config, cache_config)
    }

    /// Inspect pump depth: `(active_slots, pending_depth)`. Returns
    /// `(0, 0)` when continuous batching is not enabled.
    pub fn continuous_batching_depth(&self) -> (usize, usize) {
        self.continuous_depth.depth()
    }

    /// Configured maximum number of concurrent continuous-batching slots, or
    /// `0` when continuous batching is disabled.
    pub fn continuous_batching_capacity(&self) -> usize {
        self.continuous_depth.capacity()
    }

    /// Model ID for API responses.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Detected model metadata (architecture, family, parameter count,
    /// quantization, vision/thinking capabilities, load duration).
    pub fn model_metadata(&self) -> &ModelMetadata {
        &self.model_meta
    }

    /// Configure a remote disaggregated prefill server (`--disaggregated-role decode`).
    ///
    /// Text-only requests that miss the local prefix cache fetch the first
    /// `prompt.len() - 1` tokens' KV cache from `prefill_addr`, seed the local
    /// prefix cache, and run only the final prompt token + decode loop locally.
    #[cfg(feature = "distributed")]
    pub fn set_disaggregated_prefill(
        &self,
        prefill_addr: std::net::SocketAddr,
        kv_codec: pmetal_distributed::KvWireCodec,
    ) {
        if let Ok(mut guard) = self.disaggregated_prefill.lock() {
            *guard = Some((prefill_addr, kv_codec));
        }
    }

    /// Generate two tokens of a short prompt and wait for them, so the GPU
    /// kernels the first request would compile are compiled now. Blocks: call
    /// it from a thread that is not running async tasks.
    pub fn warm_up(&self) -> anyhow::Result<()> {
        let prompt = self
            .tokenizer
            .encode("Hello")
            .map_err(|e| anyhow::anyhow!("warming up: {e}"))?;
        let mut tokens = self.generate_streaming(
            &prompt,
            SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
        );
        while let Some(event) = tokens.blocking_recv() {
            match event {
                TokenEvent::Done { .. } => break,
                TokenEvent::Error(e) => anyhow::bail!("warming up: {e}"),
                _ => {}
            }
        }
        Ok(())
    }

    /// `Ok` when `requested` names the model this server serves; the 404 of
    /// the OpenAI and Anthropic APIs otherwise. A request for another model
    /// answered by this one would hand back text the client believes came
    /// from the model it asked for.
    pub fn check_model(&self, requested: &str) -> ServeResult<()> {
        if requested == self.model_id {
            Ok(())
        } else {
            Err(ServeError::ModelNotFound(requested.to_string()))
        }
    }

    /// Creation timestamp.
    pub fn created_at(&self) -> i64 {
        self.created_at
    }

    /// Shared reference to the tokenizer.
    ///
    /// Returns a cloned `Arc` so that route handlers can hold onto the
    /// tokenizer independently of the engine reference, which is needed
    /// for decoding tokens inside async streaming closures.
    pub fn tokenizer_arc(&self) -> Arc<pmetal_data::Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// The bytes each token stands for; `None` for a tokenizer that does not
    /// spell bytes (a word-level vocabulary).
    pub fn byte_vocab(&self) -> Option<Arc<crate::vocab::ByteVocab>> {
        self.vocab
            .get_or_init(|| crate::vocab::ByteVocab::from_tokenizer(&self.tokenizer).map(Arc::new))
            .clone()
    }

    /// Compile `spec` into a constraint for a generation that continues
    /// `prompt`. `thinks` says the model reasons before it answers.
    ///
    /// Compiling a grammar is CPU work (the first call also builds the
    /// compiler for the tokenizer: a few hundred milliseconds for a large
    /// vocabulary), so it runs off the async threads.
    ///
    /// # Errors
    ///
    /// A 400 naming the compiler's complaint when the grammar is not
    /// supported; a 500 if the tokenizer cannot be put in grammar form.
    pub async fn compile_constraint(
        &self,
        spec: crate::structured::ConstraintSpec,
        prompt: &[u32],
        thinks: bool,
    ) -> ServeResult<crate::structured::Constraint> {
        let grammar_cell = Arc::clone(&self.grammar);
        let vocab_cell = Arc::clone(&self.vocab);
        let tokenizer = Arc::clone(&self.tokenizer);
        let model_vocab = self.model_vocab;
        let stop_token_ids = self.stop_token_ids.clone();
        let prompt = prompt.to_vec();
        tokio::task::spawn_blocking(move || {
            let factory = grammar_cell
                .get_or_init(|| {
                    let vocab = vocab_cell
                        .get_or_init(|| {
                            crate::vocab::ByteVocab::from_tokenizer(&tokenizer).map(Arc::new)
                        })
                        .clone()
                        .ok_or_else(|| {
                            "the tokenizer's vocabulary has no byte spelling to build a grammar on"
                                .to_string()
                        })?;
                    crate::structured::GrammarFactory::new(
                        Arc::clone(&tokenizer),
                        &vocab,
                        model_vocab,
                        &stop_token_ids,
                    )
                    .map(Arc::new)
                })
                .clone()
                .map_err(ServeError::Internal)?;
            factory
                .compile(&spec, &tokenizer, &prompt, thinks)
                .map_err(|why| {
                    ServeError::invalid_with_code(
                        "response_format",
                        "invalid_json_schema",
                        format!("the grammar could not be compiled: {why}"),
                    )
                })
        })
        .await
        .map_err(|e| ServeError::Internal(e.to_string()))?
    }

    /// The control token whose text is `text`, if the vocabulary has one.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.tokenizer.inner().token_to_id(text)
    }

    /// The tool-call family the model's chat template writes, if it knows
    /// tools. A model whose template does not still gets Hermes-style
    /// `<tool_call>` parsing, the convention most tool-trained models share.
    pub fn tool_format(&self) -> crate::tools::ToolFormat {
        crate::tools::ToolFormat::detect(&self.chat_template)
            .unwrap_or(crate::tools::ToolFormat::Hermes)
    }

    /// Format chat messages using the detected template.
    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        self.format_chat_with_tools(messages, None)
    }

    /// Format chat messages with optional tool definitions. The chat template
    /// injects tool definitions into the system prompt using the model-specific
    /// format — Qwen, Llama 3.1+, Mistral v3+, and ChatML support this natively;
    /// other templates fall through to a generic ChatML-style injection.
    pub fn format_chat_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
    ) -> String {
        let msgs = Self::template_messages(messages);
        // apply_inference prefers the upstream Jinja template when present, so
        // tool definitions land in the exact shape the model was trained on.
        let formatted = self.chat_template.apply_inference(&msgs, false, tools);
        formatted.text
    }

    /// Format chat messages with tool definitions and chat template kwargs
    /// (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, …), as
    /// `apply_chat_template(messages, tools=tools, add_generation_prompt=True,
    /// **kwargs)` renders them.
    ///
    /// A kwarg the template does not read is ignored, as it is there. A
    /// value the template refuses (its own `raise_exception`), or a
    /// `reasoning_effort` outside the levels a model documents, is a bad
    /// request.
    pub fn format_chat_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
        kwargs: &pmetal_data::chat_templates::ChatTemplateKwargs,
    ) -> ServeResult<String> {
        self.chat_template
            .check_reasoning_effort_level(kwargs)
            .map_err(|e| ServeError::BadRequest(e.to_string()))?;
        let msgs = Self::template_messages(messages);
        self.chat_template
            .apply_inference_with_kwargs(&msgs, tools, kwargs)
            .map(|formatted| formatted.text)
            .map_err(|e| ServeError::BadRequest(e.to_string()))
    }

    /// Whether the model thinks under these chat template kwargs: its
    /// template has a thinking control or block and `enable_thinking` is not
    /// `false`.
    pub fn thinks_with(&self, kwargs: &pmetal_data::chat_templates::ChatTemplateKwargs) -> bool {
        self.chat_template.thinks_with(kwargs)
    }

    /// The output budget for a request that sets none: the model's
    /// recommendation ([`pmetal_data::inference_config::default_max_tokens`]:
    /// `generation_config.json`, else 32768 tokens for a thinking model,
    /// else 256), within the context window and this server's
    /// `--max-seq-len` once the prompt's `prompt_len` tokens are in.
    pub fn default_max_tokens(&self, thinking: bool, prompt_len: usize) -> usize {
        pmetal_data::inference_config::default_max_tokens(&self.model_path, thinking)
            .for_prompt(prompt_len, Some(self.context_tokens))
    }

    /// How many tokens can be generated after a `prompt_len`-token prompt:
    /// the context that is left.
    ///
    /// # Errors
    ///
    /// `context_length_exceeded` when the prompt alone fills the context.
    pub fn room_after(&self, prompt_len: usize) -> ServeResult<usize> {
        // The ANE engine is compiled for a context of at most
        // `--ane-max-seq-len` tokens.
        let context = match self.backend {
            PreferredGenerationBackend::Ane => self.context_tokens.min(self.ane_max_seq_len),
            PreferredGenerationBackend::Gpu => self.context_tokens,
        };
        if prompt_len >= context {
            return Err(ServeError::ContextLength(format!(
                "This model's maximum context length is {context} tokens. However, your messages \
                 resulted in {prompt_len} tokens. Please reduce the length of the messages."
            )));
        }
        Ok(context - prompt_len)
    }

    /// The sampling a request gets for every parameter it leaves out: the
    /// model maker's recommendation for `thinking` or non-thinking mode,
    /// else `generation_config.json` with transformers' defaults (see
    /// [`pmetal_data::inference_config::load_sampling_defaults`]).
    pub fn sampling_defaults(
        &self,
        thinking: bool,
    ) -> pmetal_data::inference_config::SamplingDefaults {
        pmetal_data::inference_config::load_sampling_defaults(
            &self.model_path,
            pmetal_data::inference_config::SamplingMode::Auto,
            thinking,
        )
    }

    fn template_messages(messages: &[ChatMessage]) -> Vec<pmetal_data::chat_templates::Message> {
        messages
            .iter()
            .map(|m| crate::media::template_message(m, None))
            .collect()
    }

    /// Whether the model reads images and videos.
    pub fn accepts_media(&self) -> bool {
        !matches!(self.vision, Vision::Unsupported(_))
    }

    /// Turn a chat request into a prompt to generate from.
    ///
    /// A text-only conversation is formatted with the chat template and
    /// tokenized. One whose messages carry images or videos (see
    /// [`crate::media`]) is checked against the model, rendered by the
    /// model's own chat template with each image and video an item of its
    /// message, and preprocessed by the checkpoint's processor, which also
    /// expands each placeholder to the media's token run.
    ///
    /// `kwargs` are the request's chat template kwargs, as
    /// [`format_chat_with_kwargs`](Self::format_chat_with_kwargs) takes them.
    ///
    /// Errors with a 400 when the model reads no images, when a part is
    /// unusable, when the template refuses a kwarg, or when the expanded
    /// prompt does not fit in the context.
    pub async fn prepare_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
        kwargs: &pmetal_data::chat_templates::ChatTemplateKwargs,
    ) -> ServeResult<PreparedPrompt> {
        if !crate::media::has_media(messages) {
            let prompt = self.format_chat_with_kwargs(messages, tools, kwargs)?;
            return Ok(PreparedPrompt::from_tokens(self.tokenize(&prompt)?));
        }
        self.chat_template
            .check_reasoning_effort_level(kwargs)
            .map_err(|e| ServeError::BadRequest(e.to_string()))?;
        if let Vision::Unsupported(why) = &self.vision {
            return Err(ServeError::BadRequest(format!(
                "model '{}' does not accept images or videos: {why}",
                self.model_id
            )));
        }
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(ServeError::unsupported(
                "messages",
                "the ANE engine (--ane) reads text only",
            ));
        }
        let chat = crate::media::split_messages(messages)?;
        let text = self
            .chat_template
            .render_inference_jinja_with_kwargs(&chat.messages, tools, kwargs)
            .map_err(|e| {
                ServeError::BadRequest(format!(
                    "the model's chat template could not place the images and videos: {e}"
                ))
            })?;
        let sources = chat.media;
        let (input_ids, media) = match &self.vision {
            Vision::Qwen3_5 { processor, config } => {
                let processor = processor.clone();
                let merge_size = config.vision.spatial_merge_size;
                let (text, images, videos) = tokio::task::spawn_blocking(move || {
                    let mut images = Vec::new();
                    let mut videos = Vec::new();
                    for media in crate::media::decode_media(&sources)? {
                        match media {
                            crate::media::DecodedMedia::Image(image) => images.push(
                                processor
                                    .preprocess_image(&image)
                                    .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?,
                            ),
                            crate::media::DecodedMedia::Video(video) => videos.push(
                                processor
                                    .preprocess_video(&video)
                                    .map_err(|e| ServeError::BadRequest(format!("video: {e}")))?,
                            ),
                        }
                    }
                    let text = pmetal_data::qwen_vl_processing::expand_placeholders(
                        &text, &images, &videos, merge_size,
                    )
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((text, images, videos))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::Qwen3_5 { images, videos },
                )
            }
            Vision::Mllama {
                processor,
                image_token_id,
            } => {
                if sources
                    .iter()
                    .any(|s| matches!(s, crate::media::MediaSource::Video { .. }))
                {
                    return Err(ServeError::BadRequest(format!(
                        "model '{}' reads images, not videos",
                        self.model_id
                    )));
                }
                let input_ids = self.tokenize(&text)?;
                let processor = processor.clone();
                let image_token_id = *image_token_id;
                tokio::task::spawn_blocking(move || {
                    let images: Vec<RgbImage> = crate::media::decode_media(&sources)?
                        .into_iter()
                        .filter_map(|media| match media {
                            crate::media::DecodedMedia::Image(image) => Some(image),
                            crate::media::DecodedMedia::Video(_) => None,
                        })
                        .collect();
                    let num_tiles = images
                        .iter()
                        .map(|image| processor.num_tiles(image.height(), image.width()))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?;
                    let cross_attention_mask = mllama_cross_attention_mask(
                        &input_ids,
                        image_token_id,
                        &num_tiles,
                        processor.config().max_image_tiles,
                    )
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((
                        input_ids,
                        PromptMedia::Mllama {
                            processor,
                            images,
                            cross_attention_mask,
                        },
                    ))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??
            }
            Vision::Inkling2 { processor } => {
                if sources
                    .iter()
                    .any(|s| matches!(s, crate::media::MediaSource::Video { .. }))
                {
                    return Err(ServeError::BadRequest(format!(
                        "model '{}' reads images, not videos",
                        self.model_id
                    )));
                }
                let processor = processor.clone();
                let (text, images, image_token_id) = tokio::task::spawn_blocking(move || {
                    let mut processed = Vec::new();
                    for media in crate::media::decode_media(&sources)? {
                        if let crate::media::DecodedMedia::Image(image) = media {
                            let item = processor
                                .process_rgb(
                                    image.width() as usize,
                                    image.height() as usize,
                                    image.as_raw(),
                                )
                                .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?;
                            processed.push(item);
                        }
                    }
                    let counts: Vec<usize> = processed.iter().map(|i| i.num_tokens).collect();
                    let expanded =
                        expand_image_placeholders(&text, &processor.image_token, &counts)
                            .map_err(ServeError::BadRequest)?;
                    Ok::<_, ServeError>((expanded, processed, processor.image_token_id))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::Inkling2 {
                        images,
                        image_token_id,
                    },
                )
            }
            Vision::Gemma4 { processor, config } => {
                if sources
                    .iter()
                    .any(|s| matches!(s, crate::media::MediaSource::Video { .. }))
                {
                    return Err(ServeError::BadRequest(format!(
                        "model '{}' reads images, not videos",
                        self.model_id
                    )));
                }
                let processor = processor.clone();
                let image_token_id = config.image_token_id;
                let config = config.clone();
                let (text, images, processor) = tokio::task::spawn_blocking(move || {
                    let images: Vec<RgbImage> = crate::media::decode_media(&sources)?
                        .into_iter()
                        .filter_map(|media| match media {
                            crate::media::DecodedMedia::Image(image) => Some(image),
                            crate::media::DecodedMedia::Video(_) => None,
                        })
                        .collect();
                    let counts = images
                        .iter()
                        .map(|image| processor.soft_token_count(image.height(), image.width()))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?;
                    let expanded = expand_gemma4_image_placeholders(
                        &text,
                        &counts,
                        &config.boi_token,
                        &config.image_token,
                        &config.eoi_token,
                    )
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((expanded, images, processor))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::Gemma4 {
                        processor,
                        images,
                        image_token_id,
                    },
                )
            }
            Vision::Unsupported(_) => unreachable!("refused above"),
        };
        if input_ids.len() >= self.max_seq_len {
            return Err(ServeError::BadRequest(format!(
                "the prompt is {} tokens with its images and videos, which leaves no room to \
                 generate in this server's {}-token context (--max-seq-len)",
                input_ids.len(),
                self.max_seq_len
            )));
        }
        Ok(PreparedPrompt {
            input_ids,
            media: Some(Arc::new(media)),
            cache_salt: 0,
            cache_why: None,
        })
    }

    /// Tokenize a prompt string.
    pub fn tokenize(&self, text: &str) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode(text)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Tokenize text that may name control tokens (`<|im_end|>`) as the
    /// tokens they are.
    pub fn tokenize_with_special_tokens(&self, text: &str) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode_with_special_tokens(text)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Decode token IDs back to text.
    pub fn decode(&self, tokens: &[u32]) -> ServeResult<String> {
        self.tokenizer
            .decode(tokens)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Decode token IDs back to text while preserving special tokens.
    pub fn decode_with_special_tokens(&self, tokens: &[u32]) -> ServeResult<String> {
        self.tokenizer
            .decode_with_special_tokens(tokens)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Validate sampling parameters, returning an error for any out-of-range value.
    ///
    /// Deliberately does not error on `max_tokens > max_seq_len` — the engine
    /// clamps silently, matching OpenAI behaviour.
    fn validate_params(params: &SamplingParams, _max_seq_len: usize) -> ServeResult<()> {
        if params.max_tokens == 0 && params.prompt_logprobs_top_n.is_none() {
            return Err(ServeError::BadRequest("max_tokens must be >= 1".into()));
        }
        if params.temperature < 0.0 || !params.temperature.is_finite() {
            return Err(ServeError::BadRequest(
                "temperature must be >= 0.0 and finite".into(),
            ));
        }
        if let Some(top_p) = params.top_p {
            if top_p <= 0.0 || top_p > 1.0 || !top_p.is_finite() {
                return Err(ServeError::BadRequest("top_p must be in (0.0, 1.0]".into()));
            }
        }
        if let Some(min_p) = params.min_p {
            if !(0.0..1.0).contains(&min_p) || !min_p.is_finite() {
                return Err(ServeError::BadRequest("min_p must be in [0.0, 1.0)".into()));
            }
        }
        if let Some(rp) = params.repetition_penalty {
            if rp <= 0.0 || !rp.is_finite() {
                return Err(ServeError::BadRequest(
                    "repetition_penalty must be > 0.0".into(),
                ));
            }
        }
        if let Some(fp) = params.frequency_penalty {
            if !fp.is_finite() {
                return Err(ServeError::BadRequest(
                    "frequency_penalty must be finite".into(),
                ));
            }
        }
        if let Some(pp) = params.presence_penalty {
            if !pp.is_finite() {
                return Err(ServeError::BadRequest(
                    "presence_penalty must be finite".into(),
                ));
            }
        }
        if let Some((token, bias)) = params
            .logit_bias
            .iter()
            .find(|(_, bias)| !(-100.0..=100.0).contains(bias))
        {
            return Err(ServeError::BadRequest(format!(
                "logit_bias for token {token} must be in [-100, 100], got {bias}"
            )));
        }
        Ok(())
    }

    /// Whether this engine supports grammar-constrained decoding (`false` on ANE).
    pub fn supports_constraints(&self) -> bool {
        self.backend != PreferredGenerationBackend::Ane
    }

    /// Validate sampling parameters against this engine's serving limits and
    /// its backend: the ANE cannot report log-probabilities or apply a
    /// grammar, so a request that needs either is refused, not run on the GPU
    /// behind the operator's back.
    pub fn validate_sampling_params(&self, params: &SamplingParams) -> ServeResult<()> {
        Self::validate_params(params, self.max_seq_len)?;
        if self.backend == PreferredGenerationBackend::Ane {
            if params.logprobs_top_n.is_some() || params.prompt_logprobs_top_n.is_some() {
                return Err(ServeError::unsupported(
                    "logprobs",
                    "the ANE engine (--ane) does not report log-probabilities",
                ));
            }
            if params.constraint.is_some() {
                return Err(ServeError::unsupported(
                    "response_format",
                    "the ANE engine (--ane) cannot constrain its output to a grammar",
                ));
            }
        }
        Ok(())
    }

    /// Build a `GenerationConfig` from API request sampling parameters.
    ///
    /// Temperature == 0.0 or unset maps to greedy decoding (`do_sample = false`).
    /// All stop tokens (engine-level + per-request) are merged into the config.
    /// `max_tokens` is silently clamped to `max_seq_len` (matches OpenAI behaviour).
    pub fn build_generation_config(&self, params: &SamplingParams) -> GenerationConfig {
        build_generation_config_from_parts(&self.stop_token_ids, self.max_seq_len, params)
    }

    /// OpenAI's `finish_reason` for a finished generation: `length` when the
    /// length limit ended it, and `stop` for every other end. OpenAI's set
    /// (`stop`, `length`, `tool_calls`, `content_filter`, `function_call`)
    /// has nothing closer for a stop token or a deliberate stop.
    fn finish_reason(output: &GenerationOutput) -> String {
        if output.stop_reason.ends_at_length_limit() {
            "length".to_string()
        } else {
            "stop".to_string()
        }
    }

    fn build_metrics(
        start: Instant,
        prompt_tokens: usize,
        completion_tokens: usize,
        first_token_time_ms: Option<f64>,
    ) -> RequestMetrics {
        let total_latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        let tokens_per_second = if total_latency_ms > 0.0 {
            completion_tokens as f64 / (total_latency_ms / 1000.0)
        } else {
            0.0
        };

        RequestMetrics {
            first_token_latency_ms: first_token_time_ms.unwrap_or(total_latency_ms),
            total_latency_ms,
            tokens_per_second,
            prompt_tokens,
            cached_prompt_tokens: 0,
            completion_tokens,
            speculative: None,
        }
    }

    /// Run a request on the ANE, streaming its tokens into `tx`, on a
    /// blocking thread. A failure is the request's error (`TokenEvent::Error`):
    /// the GPU does not take over, so no token is ever sent twice and a broken
    /// ANE engine is visible instead of quietly slower.
    fn stream_on_ane(
        model_path: &Path,
        draft_path: Option<&Path>,
        input_ids: &[u32],
        gen_config: &GenerationConfig,
        ane_max_seq_len: usize,
        tx: &tokio::sync::mpsc::Sender<TokenEvent>,
    ) {
        pump_accelerated(input_ids.len(), tx, |on_token| {
            generate_cached_ane_streaming(
                model_path,
                draft_path,
                input_ids,
                gen_config,
                ane_max_seq_len,
                on_token,
            )
            .map_err(|e| e.to_string())
        });
    }

    /// Encode a prompt's media on the model thread: run the vision tower
    /// (loading it on first use) and build what the prefill feeds the model.
    fn media_forward(
        state: &mut EngineState,
        model_path: &Path,
        input_ids: &[u32],
        media: &PromptMedia,
    ) -> ServeResult<MediaForward> {
        match media {
            PromptMedia::Qwen3_5 { images, videos } => {
                if state.qwen_vision.is_none() {
                    let started = Instant::now();
                    state.qwen_vision = Some(Qwen3_5Vision::load(model_path)?);
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "Vision tower loaded"
                    );
                }
                let EngineState {
                    model, qwen_vision, ..
                } = state;
                let vision = qwen_vision.as_ref().expect("loaded above");
                let encoded = vision.encode(input_ids, images, videos)?;
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let text = if let Some(qwen) = model.as_qwen3_next_mut() {
                    pmetal_runtime::compat::Module::forward(&mut qwen.model.embed_tokens, &ids)?
                } else if let Some(qwen4) = model.as_qwen4_exp_mut() {
                    pmetal_runtime::compat::Module::forward(&mut qwen4.model.embed_tokens, &ids)?
                } else if let Some(qwen2) = model.as_qwen2_mut() {
                    qwen2.embed_tokens(&ids)?
                } else if let Some(qwen3) = model.as_qwen3_mut() {
                    qwen3.embed_tokens(&ids)?
                } else if let Some(qwen3_moe) = model.as_qwen3_moe_mut() {
                    qwen3_moe.embed_tokens(&ids)?
                } else {
                    return Err(ServeError::Internal(
                        "a Qwen VL / Qwen 3.5 / Qwen 4 vision checkpoint loaded another model"
                            .into(),
                    ));
                };
                let deepstack = encoded
                    .scatter_deepstack(input_ids, &vision.config, text.dtype())?
                    .map(Box::new);
                Ok(MediaForward::Qwen3_5 {
                    embeddings: encoded.merge(&text, input_ids, &vision.config)?,
                    input_ids: ids,
                    positions: encoded.positions.array(),
                    deepstack,
                    next_position: encoded.positions.next_position,
                })
            }
            PromptMedia::Mllama {
                processor,
                images,
                cross_attention_mask,
            } => {
                use pmetal_runtime::compat::ops::slice_axis;

                let images: Vec<image::DynamicImage> = images
                    .iter()
                    .map(|image| image::DynamicImage::ImageRgb8(image.clone()))
                    .collect();
                let batch = processor.preprocess(&[images])?;
                let mllama = state.model.as_mllama_mut().ok_or_else(|| {
                    ServeError::Internal(
                        "a Llama 3.2 Vision checkpoint loaded another model".into(),
                    )
                })?;
                let (len, count) = (input_ids.len() as i32, batch.num_tiles[0].len() as i32);
                let max_tiles = processor.config().max_image_tiles as i32;
                let mask = Array::from_f32_slice(cross_attention_mask, &[1, len, count, max_tiles]);
                let prefill = mllama.prepare_cross_attention(
                    MllamaVisionInputs {
                        pixel_values: &batch.pixel_values,
                        aspect_ratio_ids: &batch.aspect_ratio_ids,
                        aspect_ratio_mask: &batch.aspect_ratio_mask,
                    },
                    Some(&mask),
                )?;
                // The tower runs once, here; every step reuses its output.
                prefill
                    .states
                    .try_eval()
                    .map_err(|e| ServeError::Internal(format!("vision tower: {e}")))?;
                pmetal_runtime::check_unobserved_error()
                    .map_err(|e| ServeError::Internal(format!("vision tower: {e}")))?;
                let last_row = |array: &Option<Array>, axis: i32| {
                    array.as_ref().map(|a| slice_axis(a, axis, len - 1, len))
                };
                let decode = CrossAttentionInputs {
                    states: prefill.states.clone(),
                    mask: last_row(&prefill.mask, 2),
                    full_text_row_mask: last_row(&prefill.full_text_row_mask, 1),
                };
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                Ok(MediaForward::Mllama {
                    input_ids: Array::from_i32_slice_shaped(&ids, &[1, len]),
                    prefill: Box::new(prefill),
                    decode: Box::new(decode),
                })
            }
            PromptMedia::Inkling2 {
                images,
                image_token_id,
            } => {
                if state.inkling_vision.is_none() {
                    let started = Instant::now();
                    state.inkling_vision = Some(
                        Inkling2VisionModel::load(model_path)
                            .map_err(|e| ServeError::Internal(e.to_string()))?,
                    );
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "Inkling 2 vision tower loaded"
                    );
                }
                let EngineState {
                    model,
                    inkling_vision,
                    ..
                } = state;
                let vision = inkling_vision.as_mut().expect("loaded above");
                let feats = vision.encode_images(images)?;
                let inkling = model.as_inkling2_mut().ok_or_else(|| {
                    ServeError::Internal(
                        "an Inkling 2 vision checkpoint loaded another model".into(),
                    )
                })?;
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids_arr = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let text = inkling.embed_tokens(&ids_arr)?;
                let embeddings =
                    merge_inkling2_image_features(&text, input_ids, &feats, *image_token_id)?;
                Ok(MediaForward::Inkling2 { embeddings })
            }
            PromptMedia::Gemma4 {
                processor,
                images,
                image_token_id,
            } => {
                if state.gemma4_vision.is_none() {
                    let started = Instant::now();
                    state.gemma4_vision = Some(Gemma4Vision::load(model_path)?);
                    tracing::info!(
                        elapsed_s = format!("{:.1}", started.elapsed().as_secs_f64()),
                        "Gemma 4 vision tower loaded"
                    );
                }
                let dyn_images: Vec<image::DynamicImage> = images
                    .iter()
                    .map(|image| image::DynamicImage::ImageRgb8(image.clone()))
                    .collect();
                let batch = processor.preprocess(&dyn_images)?;
                let EngineState {
                    model,
                    gemma4_vision,
                    ..
                } = state;
                let vision = gemma4_vision.as_mut().expect("loaded above");
                let feats = vision.encode(&batch)?;
                let gemma4 = model.as_gemma4_mut().ok_or_else(|| {
                    ServeError::Internal("a Gemma 4 vision checkpoint loaded another model".into())
                })?;
                let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
                let ids_arr = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
                let image_mask = pmetal_runtime::compat::ops::equal(
                    &ids_arr,
                    &Array::from_i32(*image_token_id as i32),
                );
                let safe_ids = pmetal_runtime::compat::ops::where_fn(
                    &image_mask,
                    &pmetal_runtime::compat::ops::zeros_like(&ids_arr),
                    &ids_arr,
                );
                let text = gemma4.model.embed_scaled(&safe_ids);
                let embeddings =
                    merge_gemma4_image_features(&text, input_ids, &feats, *image_token_id)?;
                Ok(MediaForward::Gemma4 {
                    input_ids: ids_arr,
                    embeddings,
                    image_token_id: *image_token_id,
                })
            }
        }
    }

    /// The prefill of a prompt with media, from its merged embeddings.
    /// Returns the prompt's logits.
    fn prefill_media(
        model: &mut DynamicModel,
        media: &MediaForward,
        cache: &mut KVCache,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        match media {
            MediaForward::Qwen3_5 {
                input_ids,
                embeddings,
                positions,
                deepstack,
                ..
            } => {
                let ds = deepstack.as_deref().map(|(m, f)| (m, f.as_slice()));
                if let Some(qwen) = model.as_qwen3_next_mut() {
                    let (_hidden, logits) =
                        qwen.forward_embeddings(embeddings, positions, Some(cache), mamba_cache)?;
                    Ok(logits)
                } else if let Some(qwen4) = model.as_qwen4_exp_mut() {
                    let (_hidden, logits) = qwen4.forward_embeddings(
                        input_ids,
                        embeddings,
                        positions,
                        Some(cache),
                        mamba_cache,
                    )?;
                    Ok(logits)
                } else if let Some(qwen2) = model.as_qwen2_mut() {
                    qwen2.forward_embeddings_last(embeddings, Some(positions), Some(cache), ds)
                } else if let Some(qwen3) = model.as_qwen3_mut() {
                    qwen3.forward_embeddings_last(embeddings, Some(positions), Some(cache), ds)
                } else if let Some(qwen3_moe) = model.as_qwen3_moe_mut() {
                    qwen3_moe.forward_embeddings_last(embeddings, Some(positions), Some(cache), ds)
                } else {
                    Err(pmetal_runtime::compat::Exception::custom(
                        "not a Qwen VL / Qwen 3.5 / Qwen 4 model",
                    ))
                }
            }
            MediaForward::Mllama {
                input_ids, prefill, ..
            } => mllama(model)?.forward_full(input_ids, Some(prefill.as_ref()), None, Some(cache)),
            MediaForward::Inkling2 { embeddings } => {
                let inkling = model.as_inkling2_mut().ok_or_else(|| {
                    pmetal_runtime::compat::Exception::custom("not an Inkling 2 model")
                })?;
                inkling.forward_embeddings_with_cache(
                    embeddings.clone(),
                    None,
                    Some(cache),
                    mamba_cache,
                )
            }
            MediaForward::Gemma4 {
                input_ids,
                embeddings,
                image_token_id,
            } => {
                let gemma4 = model.as_gemma4_mut().ok_or_else(|| {
                    pmetal_runtime::compat::Exception::custom("not a Gemma 4 model")
                })?;
                gemma4.forward_embeddings_with_cache_last(
                    input_ids,
                    embeddings,
                    *image_token_id,
                    None,
                    Some(cache),
                )
            }
        }
    }

    /// Decode step `step` (0 for the first generated token): `input` is that
    /// token, `[1, 1]`. After a prompt with media, positions run from one
    /// past the prompt's largest position rather than from its length.
    fn decode_step(
        model: &mut DynamicModel,
        media: Option<&MediaForward>,
        input: &Array,
        step: usize,
        cache: &mut KVCache,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        match media {
            None | Some(MediaForward::Inkling2 { .. } | MediaForward::Gemma4 { .. }) => {
                model.forward_with_hybrid_cache_last(input, None, Some(cache), mamba_cache)
            }
            Some(MediaForward::Qwen3_5 { next_position, .. }) => {
                let at = Array::from_i32_slice(&[next_position + step as i32]);
                if let Some(qwen) = model.as_qwen3_next_mut() {
                    qwen.forward_with_cache_at(input, &at, Some(cache), mamba_cache)
                } else if let Some(qwen4) = model.as_qwen4_exp_mut() {
                    qwen4.forward_with_cache_at_last(input, &at, Some(cache), mamba_cache)
                } else if let Some(qwen2) = model.as_qwen2_mut() {
                    let emb = qwen2.embed_tokens(input)?;
                    qwen2.forward_embeddings_last(&emb, Some(&at), Some(cache), None)
                } else if let Some(qwen3) = model.as_qwen3_mut() {
                    let emb = qwen3.embed_tokens(input)?;
                    qwen3.forward_embeddings_last(&emb, Some(&at), Some(cache), None)
                } else if let Some(qwen3_moe) = model.as_qwen3_moe_mut() {
                    let emb = qwen3_moe.embed_tokens(input)?;
                    qwen3_moe.forward_embeddings_last(&emb, Some(&at), Some(cache), None)
                } else {
                    Err(pmetal_runtime::compat::Exception::custom(
                        "not a Qwen VL / Qwen 3.5 / Qwen 4 model",
                    ))
                }
            }
            Some(MediaForward::Mllama { decode, .. }) => {
                mllama(model)?.forward_full(input, Some(decode.as_ref()), None, Some(cache))
            }
        }
    }

    /// Prefill `input_ids` and score them: for every prompt token after the
    /// first, its log-probability given the tokens before it and the top
    /// `top_n` alternatives, appended to `scored`. Returns the last chunk's
    /// logits, as a prefill does.
    ///
    /// The prompt goes through in chunks small enough that a chunk's logits
    /// (`chunk * vocab` floats) stay modest, each chunk's rows reduced to
    /// their log-probabilities on the device before the next runs.
    fn prefill_scoring(
        model: &mut DynamicModel,
        cache: &mut KVCache,
        mut mamba_cache: Option<&mut MambaCache>,
        input_ids: &[u32],
        prefill_step_size: usize,
        top_n: usize,
        scored: &mut Vec<TokenLogprobEntry>,
    ) -> Result<Array, pmetal_runtime::compat::Exception> {
        use pmetal_models::generation::{row_logprobs, run_cached_prefill_chunks_at};
        use pmetal_runtime::compat::ops::slice_axis;

        /// Positions scored per forward: 512 rows of a 152k vocabulary are
        /// 150 MB of bf16 logits.
        const SCORING_CHUNK: usize = 512;
        let step = match prefill_step_size {
            0 => SCORING_CHUNK,
            size => size.min(SCORING_CHUNK),
        };
        let mut position = 0usize;
        run_cached_prefill_chunks_at(input_ids, 0, step, |chunk| {
            let logits = model.forward_with_hybrid_cache(
                chunk,
                None,
                Some(cache),
                mamba_cache.as_deref_mut(),
            )?;
            let rows = chunk.dim(1) as usize;
            // Row `i` predicts prompt token `position + i + 1`; the last
            // prompt position predicts the first token to generate.
            let scorable = rows.min(input_ids.len() - 1 - position);
            if scorable > 0 {
                let targets = &input_ids[position + 1..position + 1 + scorable];
                let logits = slice_axis(&logits, 1, 0, scorable as i32);
                // One more than asked, so the chosen token can be left out
                // of its own alternatives as chat logprobs do.
                for (target, (logprob, mut top)) in
                    targets
                        .iter()
                        .zip(row_logprobs(&logits, targets, top_n + 1)?)
                {
                    top.retain(|(token, _)| token != target);
                    top.truncate(top_n);
                    scored.push(TokenLogprobEntry {
                        token: *target,
                        logprob,
                        top_logprobs: top,
                    });
                }
            }
            position += rows;
            Ok(logits)
        })
    }

    /// Run a single GPU decode request with 1-step look-ahead async
    /// pipelining, chunked prefill, and wired-memory management.
    ///
    /// Shared between [`generate`](Self::generate) and
    /// [`generate_streaming`](Self::generate_streaming). `on_token` is
    /// invoked once per generated token (after the stop-token check, before
    /// the stop-sequence check). For non-streaming the callback is a no-op;
    /// for streaming it pushes a `TokenEvent::Token` into the mpsc channel.
    ///
    /// # Pipelining contract
    ///
    /// - `forward(N+1)` is scheduled under a generation-stream context
    ///   before the host extracts `token(N)`.
    /// - `async_eval` is called outside the stream context so the GPU is
    ///   free to advance while the host samples / extracts.
    /// - The loop is driven by `.item::<u32>()` on the current token
    ///   array — this is the ONLY synchronous host sync per step.
    /// - Wired-memory limit and generation stream are installed once per
    ///   request via RAII guards.
    ///
    /// # Penalties
    ///
    /// The next forward is scheduled before `token(N)` is extracted, but
    /// its repetition / frequency / presence penalties still see
    /// `token(N)`: the request's `DecodePenalties` take every sampled
    /// token in on the GPU, so no step's history lags the host.
    /// Compute sorted token boundaries in `(prefix_hit_len..total_len]` at
    /// which a hybrid model snapshots its recurrent state for prefix reuse.
    fn hybrid_prefill_boundaries(
        prefix_hit_len: usize,
        total_len: usize,
        max_seq_len: usize,
    ) -> Vec<usize> {
        let mut boundaries = Vec::new();
        let interval = (max_seq_len / 16).max(4096);
        let first_periodic = (prefix_hit_len / interval + 1) * interval;
        let mut pos = first_periodic;
        while pos < total_len {
            boundaries.push(pos);
            pos = pos.saturating_add(interval);
        }
        let tail = total_len.saturating_sub(256);
        if total_len > 512 && tail > prefix_hit_len {
            boundaries.push(tail);
        }
        let retry = total_len.saturating_sub(1);
        if total_len >= 2 && retry > prefix_hit_len {
            boundaries.push(retry);
        }
        if total_len > prefix_hit_len {
            boundaries.push(total_len);
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }

    fn record_cache_why(
        slot: Option<&Arc<std::sync::atomic::AtomicU8>>,
        why: pmetal_cache::prefix_cache::CacheWhy,
    ) {
        if let Some(slot) = slot {
            slot.store(why.to_u8(), Ordering::Release);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_async_decode<E>(
        model: &mut DynamicModel,
        cache: &mut KVCache,
        mamba_cache: &mut Option<MambaCache>,
        sampler: &mut DecodeSampler,
        tokenizer: &pmetal_data::Tokenizer,
        input_ids: &[u32],
        max_tokens: usize,
        stop_tokens: &[u32],
        stop_sequences: &[String],
        logprobs_top_n: Option<usize>,
        prompt_logprobs_top_n: Option<usize>,
        prefill_step_size: usize,
        prefix_cache: Option<&Arc<Mutex<pmetal_cache::prefix_cache::PrefixCache>>>,
        cache_salt: u64,
        cache_why: Option<&Arc<std::sync::atomic::AtomicU8>>,
        media: Option<&MediaForward>,
        start: Instant,
        on_prompt_logprobs: impl FnOnce(Vec<TokenLogprobEntry>),
        mut on_token: E,
    ) -> ServeResult<DecodeRun>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        use pmetal_cache::prefix_cache::CacheWhy;
        use pmetal_models::generation::{
            decode_pipelined, run_cached_prefill_chunks_at, token_logprobs,
        };
        use pmetal_runtime::inline_array::{GenerationStream, WiredLimit};

        let _wired = WiredLimit::max();
        let _stream = GenerationStream::enter();

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut first_token_time_ms: Option<f64> = None;
        let mut finish_reason: &'static str = "length";
        let mut cancelled = false;

        // === Prefix-cache lookup ===
        //
        // If the incoming prompt is a strict extension of a cached
        // prefix (under the matching model/adapter namespace and tenant
        // `cache_salt`), restore the KV state and prefill only the suffix.
        // A prompt with media skips it: the cache is keyed by token ids,
        // and an image's tokens are the same placeholder id whatever it shows.
        //
        // Scoring the prompt needs the logits of every prompt position, so it
        // is prefilled in full and takes no hit.
        if prompt_logprobs_top_n.is_some() && media.is_some() {
            return Err(ServeError::BadRequest(
                "prompt log-probabilities are not available for a prompt with images or videos"
                    .into(),
            ));
        }
        let prefix_cache =
            prefix_cache.filter(|_| media.is_none() && prompt_logprobs_top_n.is_none());
        let prefix_cache_enabled = prefix_cache
            .as_ref()
            .is_some_and(|pc| pc.lock().is_ok_and(|g| g.is_enabled()));
        let is_hybrid = mamba_cache.is_some();
        let expected_mamba_layers = mamba_cache.as_ref().map(|mc| mc.num_layers());
        let mut preserved_marks: Vec<(usize, pmetal_cache::kv_cache::MambaCache)> = Vec::new();
        let prefix_hit_len: usize = if prefix_cache_enabled && let Some(pc) = prefix_cache.as_ref()
        {
            let mut guard = match pc.lock() {
                Ok(g) => g,
                Err(_) => return Err(ServeError::Busy),
            };
            match guard.lookup_with_diagnostics(
                input_ids,
                cache.config(),
                expected_mamba_layers,
                cache_salt,
            ) {
                Ok(outcome) => match outcome.hit {
                    Some(hit) => {
                        if is_hybrid && hit.restored_state.is_none() {
                            Self::record_cache_why(cache_why, CacheWhy::NoPrefix);
                            0
                        } else {
                            // Replace the freshly-allocated caches with the restored snapshot.
                            *cache = hit.restored_cache;
                            if let Some(state) = hit.restored_state {
                                *mamba_cache = Some(state);
                            }
                            preserved_marks = hit.preserved_marks;
                            Self::record_cache_why(cache_why, CacheWhy::Hit);
                            tracing::debug!(
                                target: "pmetal_serve::prefix_cache",
                                "prefix cache hit: {}/{} tokens restored (hybrid={}, salt={:#x})",
                                hit.prefix_len,
                                input_ids.len(),
                                is_hybrid,
                                cache_salt,
                            );
                            hit.prefix_len
                        }
                    }
                    None => {
                        Self::record_cache_why(cache_why, outcome.why);
                        0
                    }
                },
                Err(e) => {
                    // Dynamic KV cache policy can switch CacheMode (e.g.
                    // Standard -> Quantized) as prompt length crosses a
                    // memory threshold; treat a mode mismatch as a cache
                    // miss rather than failing the request with 500.
                    tracing::debug!(
                        target: "pmetal_serve::prefix_cache",
                        "prefix cache miss due to cache mode shift: {e}"
                    );
                    Self::record_cache_why(cache_why, CacheWhy::AdapterMismatch);
                    0
                }
            }
        } else {
            Self::record_cache_why(cache_why, CacheWhy::Disabled);
            0
        };

        let prefill_slice: &[u32] = &input_ids[prefix_hit_len..];

        // === Prefill (chunked, on possibly shortened suffix) ===
        //
        // `run_cached_prefill_chunks_at` calls `forward` once per chunk, on
        // the generation stream this decode holds. Chunks shrink as the
        // cache deepens (counting a restored prefix), so none runs past the
        // GPU watchdog near the end of a long context. For hybrid models with
        // prefix caching active, we pause at periodic/tail/retry boundaries to
        // snapshot `MambaCache` marks so later diverged or retried requests
        // still reuse most of the prefill.
        let mut hybrid_marks: Vec<(usize, pmetal_cache::kv_cache::MambaCache)> = preserved_marks;
        let prefill_logits = match (media, prompt_logprobs_top_n) {
            (None, None) if is_hybrid && prefix_cache_enabled && !prefill_slice.is_empty() => {
                let boundaries = Self::hybrid_prefill_boundaries(
                    prefix_hit_len,
                    input_ids.len(),
                    cache.config().max_seq_len,
                );
                let mut cursor = prefix_hit_len;
                let mut final_logits = None;
                for (b_idx, &boundary) in boundaries.iter().enumerate() {
                    let seg = &input_ids[cursor..boundary];
                    let logits =
                        run_cached_prefill_chunks_at(seg, cursor, prefill_step_size, |chunk| {
                            model.forward_with_hybrid_cache_last(
                                chunk,
                                None,
                                Some(cache),
                                mamba_cache.as_mut(),
                            )
                        });
                    match logits {
                        Ok(l) => {
                            let is_last = b_idx + 1 == boundaries.len();
                            if !is_last {
                                l.eval();
                                cache.eval();
                                if let Some(mc) = mamba_cache.as_ref() {
                                    mc.eval();
                                    hybrid_marks.push((boundary, mc.clone()));
                                }
                                pmetal_runtime::inline_array::clear_cache();
                            } else {
                                final_logits = Some(l);
                            }
                        }
                        Err(e) => {
                            return Err(ServeError::Model(e));
                        }
                    }
                    cursor = boundary;
                }
                Ok(final_logits.expect("at least one boundary for non-empty prefill"))
            }
            (None, None) => run_cached_prefill_chunks_at(
                prefill_slice,
                prefix_hit_len,
                prefill_step_size,
                |chunk| {
                    // Only the last chunk's last position is sampled from.
                    model.forward_with_hybrid_cache_last(
                        chunk,
                        None,
                        Some(cache),
                        mamba_cache.as_mut(),
                    )
                },
            ),
            (None, Some(top_n)) => {
                let mut scored = Vec::with_capacity(input_ids.len().saturating_sub(1));
                let logits = Self::prefill_scoring(
                    model,
                    cache,
                    mamba_cache.as_mut(),
                    input_ids,
                    prefill_step_size,
                    top_n,
                    &mut scored,
                );
                if logits.is_ok() {
                    on_prompt_logprobs(scored);
                }
                logits
            }
            (Some(media), _) => Self::prefill_media(model, media, cache, mamba_cache.as_mut()),
        }
        .map_err(ServeError::Model)?;

        // === Cache the full-prompt KV state for future hits ===
        if prefix_cache_enabled
            && !prefill_slice.is_empty()
            && let Some(pc) = prefix_cache.as_ref()
            && let Ok(mut guard) = pc.lock()
        {
            prefill_logits.eval();
            cache.eval();
            if let Some(mc) = mamba_cache.as_ref() {
                mc.eval();
                hybrid_marks.push((input_ids.len(), mc.clone()));
                guard.insert_with_marks_and_salt(input_ids, cache, hybrid_marks, cache_salt);
            } else {
                guard.insert_with_salt(input_ids, cache, cache_salt);
            }
        }

        let first_logits = crate::continuous_driver::extract_last_logits(&prefill_logits)?;
        let mut decode_error: Option<ServeError> = None;

        // === Decode loop with 1-step look-ahead ===
        //
        // `decode_pipelined` queues token(i+1)'s forward before token(i) is
        // read back, and the sampler's penalties take each sampled token in
        // on the GPU, so no step's history lags the host.
        let outcome = decode_pipelined(
            &first_logits,
            sampler,
            max_tokens,
            |next_input, i| {
                let next_full =
                    Self::decode_step(model, media, next_input, i, cache, mamba_cache.as_mut())
                        .map_err(ServeError::Model)
                        .map_err(|e| {
                            let message = e.to_string();
                            decode_error = Some(e);
                            pmetal_runtime::compat::Exception::custom(message)
                        })?;
                crate::continuous_driver::extract_last_logits(&next_full).inspect_err(|e| {
                    decode_error = Some(ServeError::Model(
                        pmetal_runtime::compat::Exception::custom(e.to_string()),
                    ));
                })
            },
            |token, logits| {
                if first_token_time_ms.is_none() {
                    first_token_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }

                // Stop-token check (before any side-effects).
                if stop_tokens.contains(&token) {
                    finish_reason = "stop";
                    return std::ops::ControlFlow::Break(());
                }

                // Optional logprobs: compute from the RAW last-position
                // logits (the sampler's filtered log-probs aren't suitable
                // for OpenAI-style reporting). Cheap when top_n is small.
                let logprob_entry = match logprobs_top_n {
                    Some(top_n) => match token_logprobs(logits, token, top_n + 1) {
                        Ok((lp, mut top)) => {
                            top.retain(|(tok, _)| *tok != token);
                            top.truncate(top_n);
                            Some(TokenLogprobEntry {
                                token,
                                logprob: lp,
                                top_logprobs: top,
                            })
                        }
                        Err(_) => None,
                    },
                    None => None,
                };

                generated.push(token);

                // Emit to the caller, logprob entry and all.
                match on_token(token, logprob_entry) {
                    StepOutcome::Continue => {}
                    StepOutcome::Cancel => {
                        cancelled = true;
                        return std::ops::ControlFlow::Break(());
                    }
                }

                // Stop-sequence detection on decoded text (multi-token
                // suffix match via tokenizer). The tokens that complete the
                // match are kept: where the text is cut is the reply's
                // business (see `crate::stop`), and a token can hold text
                // before the stop sequence.
                if detect_stop_sequence_suffix(tokenizer, &generated, stop_sequences).is_some() {
                    finish_reason = "stop";
                    return std::ops::ControlFlow::Break(());
                }
                std::ops::ControlFlow::Continue(())
            },
        );
        if let Err(e) = outcome {
            return Err(decode_error.take().unwrap_or(ServeError::Model(e)));
        }

        if cancelled {
            finish_reason = "cancelled";
        }

        let completion_tokens = generated.len();
        Ok(DecodeRun {
            speculative: None,
            cached_prompt_tokens: prefix_hit_len,
            finish_reason,
            first_token_time_ms,
            completion_tokens,
        })
    }
    /// What a GPU request needs on the model thread, besides the model.
    fn gpu_request_context(&self) -> GpuRequestContext {
        GpuRequestContext {
            model_path: self.model_path.clone(),
            max_seq_len: self.max_seq_len,
            cache_request: self.cache_request,
            tokenizer: Arc::clone(&self.tokenizer),
            prefix_cache: Arc::clone(&self.prefix_cache),
            active_adapter: Arc::clone(&self.active_adapter),
        }
    }

    /// Run one request on the GPU, on the model thread. `on_token` sees each
    /// token as it is generated. Returns the run and when it started.
    fn generate_on_model<E>(
        state: &mut EngineState,
        ctx: &GpuRequestContext,
        request: GpuRequest,
        on_prompt_logprobs: impl FnOnce(Vec<TokenLogprobEntry>),
        on_token: E,
    ) -> ServeResult<(DecodeRun, Instant)>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        if request.input_ids.is_empty() {
            return Err(ServeError::BadRequest("the prompt is empty".into()));
        }
        state.activate_adapter(
            request.adapter.as_deref(),
            &ctx.prefix_cache,
            &ctx.active_adapter,
            true,
        )?;
        let start = Instant::now();
        let media = match request.media.as_deref() {
            Some(media) => Some(Self::media_forward(
                state,
                &ctx.model_path,
                &request.input_ids,
                media,
            )?),
            None => None,
        };
        // A request the drafter can serve runs on it: the target's own tokens,
        // sooner. What it cannot (the target's per-token log-probabilities,
        // the prompt's, an image) takes the plain path below: the reply is the
        // same either way.
        if state.speculator.is_some()
            && request.media.is_none()
            && request.logprobs_top_n.is_none()
            && request.prompt_logprobs_top_n.is_none()
        {
            return Self::generate_speculatively(state, ctx, request, start, on_token);
        }
        let model = &mut state.model;
        let (mut cache, mut mamba_cache) =
            Self::create_request_caches(model, &ctx.model_path, ctx.max_seq_len, ctx.cache_request);
        let max_tokens = request.gen_config.max_new_tokens;
        let stop_tokens = request.gen_config.stop_tokens.clone();
        let prefill_step_size = request.gen_config.prefill_step_size;
        let mut sampler = request.gen_config.sampler(&request.input_ids);
        if let Some(budget) = request.thinking_budget {
            sampler = sampler.with_processor(
                crate::structured::ThinkingBudget::new(
                    ctx.tokenizer.as_ref(),
                    &request.input_ids,
                    budget,
                )
                .processor(),
            );
        }
        if let Some(constraint) = &request.constraint {
            sampler = sampler.with_processor(constraint.processor());
        }
        let run = Self::run_async_decode(
            model,
            &mut cache,
            &mut mamba_cache,
            &mut sampler,
            ctx.tokenizer.as_ref(),
            &request.input_ids,
            max_tokens,
            &stop_tokens,
            &request.stop_sequences,
            request.logprobs_top_n,
            request.prompt_logprobs_top_n,
            prefill_step_size,
            Some(&ctx.prefix_cache),
            request.cache_salt,
            request.cache_why.as_ref(),
            media.as_ref(),
            start,
            on_prompt_logprobs,
            on_token,
        )?;
        Ok((run, start))
    }

    /// Decode `request` with the engine's drafter: the same sampler, stop
    /// tokens, stop sequences and cancellation as [`run_async_decode`]
    /// (the tokens come a round at a time, not one at a time), and the same
    /// tokens.
    ///
    /// [`run_async_decode`]: Self::run_async_decode
    fn generate_speculatively<E>(
        state: &mut EngineState,
        ctx: &GpuRequestContext,
        request: GpuRequest,
        start: Instant,
        mut on_token: E,
    ) -> ServeResult<(DecodeRun, Instant)>
    where
        E: FnMut(u32, Option<TokenLogprobEntry>) -> StepOutcome,
    {
        use pmetal_runtime::inline_array::{GenerationStream, WiredLimit};

        let EngineState {
            model, speculator, ..
        } = state;
        let speculator = speculator
            .as_mut()
            .ok_or_else(|| ServeError::Internal("no drafter is loaded".into()))?;
        let _wired = WiredLimit::max();
        let _stream = GenerationStream::enter();

        let mut sampler = request.gen_config.sampler(&request.input_ids);
        if let Some(budget) = request.thinking_budget {
            sampler = sampler.with_processor(
                crate::structured::ThinkingBudget::new(
                    ctx.tokenizer.as_ref(),
                    &request.input_ids,
                    budget,
                )
                .processor(),
            );
        }
        if let Some(constraint) = &request.constraint {
            sampler = sampler.with_processor(constraint.processor());
        }
        let mut generated: Vec<u32> = Vec::with_capacity(request.gen_config.max_new_tokens);
        let mut first_token_time_ms: Option<f64> = None;
        let mut finish_reason: &'static str = "length";
        let mut cancelled = false;
        let tokenizer = ctx.tokenizer.as_ref();

        let base_cache = model.create_cache(ctx.max_seq_len);
        let selection = select_cache_mode_for_model(
            base_cache.config(),
            &ctx.model_path,
            model.num_parameters(),
            ctx.cache_request,
        );
        // Speculator's internal prefix cache helper does not carry per-tenant
        // salts; bypass prefix cache on salted requests so tenants stay isolated.
        let spec_prefix_cache = (request.cache_salt == 0).then_some(&*ctx.prefix_cache);
        let run = speculator
            .generate_with_options(
                model,
                &request.input_ids,
                &request.gen_config,
                sampler,
                selection.mode,
                spec_prefix_cache,
                |token| {
                    if first_token_time_ms.is_none() {
                        first_token_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    // A stop token never arrives here: the drafter ends the
                    // generation at it, and says so in the run.
                    generated.push(token);
                    if let StepOutcome::Cancel = on_token(token, None) {
                        cancelled = true;
                        return false;
                    }
                    // As in the plain path, the tokens that complete a stop
                    // sequence are kept: where the text is cut is the
                    // reply's business (see `crate::stop`).
                    if detect_stop_sequence_suffix(tokenizer, &generated, &request.stop_sequences)
                        .is_some()
                    {
                        finish_reason = "stop";
                        return false;
                    }
                    if generated.len() % 256 == 0 {
                        pmetal_runtime::inline_array::clear_cache();
                    }
                    true
                },
            )
            .map_err(ServeError::Model)?;
        pmetal_runtime::check_unobserved_error()
            .map_err(|e| ServeError::Internal(format!("speculative decoding: {e}")))?;

        let spec_why = if spec_prefix_cache.is_none() {
            pmetal_cache::prefix_cache::CacheWhy::Disabled
        } else if run.cached_prompt_tokens > 0 {
            pmetal_cache::prefix_cache::CacheWhy::Hit
        } else {
            pmetal_cache::prefix_cache::CacheWhy::NoPrefix
        };
        Self::record_cache_why(request.cache_why.as_ref(), spec_why);

        if run.stopped_by_token {
            finish_reason = "stop";
        }
        if cancelled {
            finish_reason = "cancelled";
        }
        Ok((
            DecodeRun {
                speculative: Some(SpeculativeUsage {
                    drafted_tokens: run.drafted_tokens,
                    accepted_tokens: run.accepted_tokens,
                }),
                cached_prompt_tokens: run.cached_prompt_tokens,
                finish_reason,
                first_token_time_ms,
                completion_tokens: generated.len(),
            },
            start,
        ))
    }

    /// Run one request on the GPU, on the model thread, streaming its tokens
    /// into `tx` and finishing with `Done` or `Error`. Stops early, without
    /// `Done`, when the receiver has gone.
    fn stream_on_model(
        state: &mut EngineState,
        ctx: &GpuRequestContext,
        request: GpuRequest,
        tx: &tokio::sync::mpsc::Sender<TokenEvent>,
    ) {
        let prompt_tokens = request.input_ids.len();

        let run = Self::generate_on_model(
            state,
            ctx,
            request,
            |scored| {
                // A client that has gone shows at the first token.
                let _ = send_bounded(tx, TokenEvent::PromptLogprobs(scored));
            },
            |token, logprob| {
                if !send_bounded(tx, TokenEvent::Token { id: token, logprob }) {
                    StepOutcome::Cancel
                } else {
                    StepOutcome::Continue
                }
            },
        );
        let (run, start) = match run {
            Ok(r) => r,
            Err(e) => {
                let _ = send_bounded(tx, TokenEvent::Error(e.to_string()));
                return;
            }
        };
        // If the client dropped mid-stream, nothing is listening for Done.
        if run.finish_reason == "cancelled" {
            return;
        }
        let metrics = RequestMetrics {
            cached_prompt_tokens: run.cached_prompt_tokens,
            speculative: run.speculative,
            ..Self::build_metrics(
                start,
                prompt_tokens,
                run.completion_tokens,
                run.first_token_time_ms,
            )
        };
        let _ = send_bounded(
            tx,
            TokenEvent::Done {
                finish_reason: run.finish_reason.to_string(),
                metrics,
                stripped_tokens: 0,
            },
        );
    }

    /// Generate tokens from input IDs (non-streaming).
    ///
    /// Returns `(generated_tokens, logprobs, finish_reason, metrics)`.
    ///
    /// `logprobs` is `Some(vec_with_one_entry_per_token)` when the caller
    /// set `params.logprobs_top_n` to `Some(n)` — the accelerated ANE/CPU
    /// paths cannot collect logprobs, and they only understand token-ID stop
    /// conditions, so they are bypassed whenever logprobs or raw text stop
    /// sequences are requested.
    pub async fn generate(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
    ) -> ServeResult<(
        Vec<u32>,
        Option<Vec<TokenLogprobEntry>>,
        String,
        RequestMetrics,
    )> {
        self.generate_prompt(&PreparedPrompt::from_tokens(input_ids.to_vec()), params)
            .await
    }

    /// [`generate`](Self::generate) for a prepared prompt, which may carry
    /// images or videos (see [`prepare_chat`](Self::prepare_chat)).
    ///
    /// Runs through [`generate_streaming_prompt`](Self::generate_streaming_prompt)
    /// and collects its tokens, so the two cannot disagree; the stop
    /// sequences end the generation but the tokens that complete one are
    /// kept (see [`crate::stop`] for cutting the text).
    pub async fn generate_prompt(
        &self,
        prompt: &PreparedPrompt,
        params: SamplingParams,
    ) -> ServeResult<(
        Vec<u32>,
        Option<Vec<TokenLogprobEntry>>,
        String,
        RequestMetrics,
    )> {
        Self::validate_params(&params, self.max_seq_len)?;
        let wants_logprobs = params.logprobs_top_n.is_some();
        let mut rx = self.generate_streaming_prompt(prompt, params);
        let mut tokens = Vec::new();
        let mut logprobs = wants_logprobs.then(Vec::new);
        while let Some(event) = rx.recv().await {
            match event {
                TokenEvent::Token { id, logprob } => {
                    tokens.push(id);
                    if let (Some(all), Some(entry)) = (logprobs.as_mut(), logprob) {
                        all.push(entry);
                    }
                }
                TokenEvent::Done {
                    finish_reason,
                    metrics,
                    ..
                } => return Ok((tokens, logprobs, finish_reason, metrics)),
                TokenEvent::Error(message) => return Err(ServeError::Internal(message)),
                // Not reported here; a caller that wants them reads the stream.
                TokenEvent::PromptLogprobs(_) => {}
            }
        }
        Err(ServeError::Internal(
            "generation ended without a result".into(),
        ))
    }

    /// How this model embeds, as its sentence-transformers files say (or the
    /// defaults when it ships none): the pooling it was trained with, whether
    /// its vectors are unit length, and the longest input it takes.
    pub fn embedding_defaults(&self) -> EmbeddingDefaults {
        self.embedding
    }

    /// Tokenize `text` for embedding as the model's tokenizer does: its own
    /// post-processor adds the special tokens the model was trained with
    /// (`[CLS]`/`[SEP]` for BERT, the end-of-text token Qwen3-Embedding pools
    /// its last-token vector at, a BOS for models that take one).
    pub fn tokenize_for_embedding(&self, text: &str) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode_with_special_tokens(text)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Compute pooled sentence embeddings for token sequences.
    ///
    /// Forwards the sequences through the model's pre-lm-head trunk
    /// ([`DynamicModel::forward_hidden`]) and applies the pooling `mode`.
    /// Sequences are padded to the longest of their batch with a mask the
    /// pooler respects; a long list is cut into batches of at most
    /// `EMBED_BATCH_TOKENS` padded tokens, each a job on the model thread of
    /// its own, so a large request does not hold up generation. The vectors
    /// come back as the pooler made them (f32, not normalized).
    ///
    /// # Errors
    ///
    /// Returns `ServeError::Model` when the architecture doesn't support
    /// pre-lm-head hidden states — see `DynamicModel::forward_hidden` for
    /// the supported set.
    pub async fn embed(
        &self,
        inputs: &[Vec<u32>],
        mode: pmetal_models::pooling::PoolingMode,
    ) -> ServeResult<Vec<Vec<f32>>> {
        self.embed_for_adapter(inputs, mode, None).await
    }

    /// Compute embeddings after activating an optional registered LoRA adapter.
    pub async fn embed_for_adapter(
        &self,
        inputs: &[Vec<u32>],
        mode: pmetal_models::pooling::PoolingMode,
        adapter: Option<String>,
    ) -> ServeResult<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(inputs.len());
        let mut start = 0;
        while start < inputs.len() {
            // As many sequences as fit the padded-token budget (at least one).
            let mut end = start;
            let mut longest = 0;
            while end < inputs.len() {
                let next = longest.max(inputs[end].len());
                if end > start && next * (end - start + 1) > EMBED_BATCH_TOKENS {
                    break;
                }
                longest = next;
                end += 1;
            }
            vectors.extend(
                self.embed_batch(inputs[start..end].to_vec(), mode, adapter.clone())
                    .await?,
            );
            start = end;
        }
        Ok(vectors)
    }

    async fn embed_batch(
        &self,
        tokenized: Vec<Vec<u32>>,
        mode: pmetal_models::pooling::PoolingMode,
        adapter: Option<String>,
    ) -> ServeResult<Vec<Vec<f32>>> {
        let batch = tokenized.len();
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let mut embed = || -> ServeResult<Vec<Vec<f32>>> {
                    state.activate_adapter(
                        adapter.as_deref(),
                        &prefix_cache,
                        &active_mirror,
                        false,
                    )?;
                    let encoder = state.model.takes_padding_mask();
                    let seq_max = tokenized.iter().map(Vec::len).max().unwrap_or(0).max(1);
                    // Padded [batch, seq_max] token ids and mask.
                    let mut ids_flat: Vec<i32> = vec![0; batch * seq_max];
                    let mut mask_flat: Vec<f32> = vec![0.0; batch * seq_max];
                    for (b, row) in tokenized.iter().enumerate() {
                        for (j, &tok) in row.iter().enumerate() {
                            ids_flat[b * seq_max + j] = tok as i32;
                            mask_flat[b * seq_max + j] = 1.0;
                        }
                    }
                    let ids = Array::from_slice(&ids_flat, &[batch as i32, seq_max as i32]);
                    let mask = Array::from_slice(&mask_flat, &[batch as i32, seq_max as i32]);
                    // An encoder attends both ways, so the padding must be
                    // hidden or every row's embedding depends on which other
                    // rows share its batch; a causal model's right-padding is
                    // out of its real tokens' reach.
                    let padding_mask = encoder.then_some(&mask);
                    let hidden = state
                        .model
                        .forward_hidden(&ids, padding_mask)
                        .map_err(ServeError::Model)?;
                    // CLS and last-token pooling keep the hidden states' dtype.
                    let pooled = pmetal_models::pooling::pool(&hidden, &mask, mode)
                        .map_err(ServeError::Model)?
                        .as_type::<f32>();
                    pooled.try_eval().map_err(|e| {
                        ServeError::Model(pmetal_runtime::compat::Exception::custom(e.to_string()))
                    })?;
                    pmetal_runtime::check_unobserved_error()
                        .map_err(|e| ServeError::Internal(format!("embedding: {e}")))?;
                    let hidden_dim = pooled.dim(1) as usize;
                    let flat: Vec<f32> = pooled.as_slice::<f32>().to_vec();
                    Ok((0..batch)
                        .map(|b| flat[b * hidden_dim..(b + 1) * hidden_dim].to_vec())
                        .collect())
                };
                let _ = reply.send(embed());
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer
            .await
            .map_err(|_| ServeError::Internal("embedding panicked".into()))?
    }

    /// Run a real prompt prefill on the model thread and serialize each
    /// layer's KV cache into disaggregated [`pmetal_distributed::KvLayerChunk`]s
    /// (in either `Raw` f32 or per-group `SymmetricInt8` wire encoding).
    #[cfg(feature = "distributed")]
    pub async fn prefill_kv_chunks(
        &self,
        request_id: &str,
        input_ids: &[u32],
        start_pos: u32,
        codec: pmetal_distributed::KvWireCodec,
    ) -> ServeResult<(
        pmetal_distributed::KvStreamHeader,
        Vec<pmetal_distributed::KvLayerChunk>,
        u64,
    )> {
        if input_ids.is_empty() {
            return Err(ServeError::BadRequest(
                "disaggregated prefill requires at least one token".into(),
            ));
        }
        if input_ids.len() > self.max_seq_len {
            return Err(ServeError::ContextLength(format!(
                "disaggregated prefill prompt length ({}) exceeds model context window ({})",
                input_ids.len(),
                self.max_seq_len
            )));
        }
        if start_pos != 0 {
            return Err(ServeError::unsupported(
                "start_pos",
                "incremental non-zero start_pos disaggregated prefill is not yet supported",
            ));
        }
        let request_id = request_id.to_owned();
        let model_id = self.model_id.clone();
        let tokens = input_ids.to_vec();
        let max_seq = (tokens.len() + 1).max(16);
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active_mirror = Arc::clone(&self.active_adapter);
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                let run = || -> ServeResult<(
                    pmetal_distributed::KvStreamHeader,
                    Vec<pmetal_distributed::KvLayerChunk>,
                    u64,
                )> {
                    state.activate_adapter(None, &prefix_cache, &active_mirror, true)?;
                    let started = Instant::now();
                    let mut cache = state.model.create_cache(max_seq);
                    let mut mamba = state.model.create_mamba_cache();
                    if mamba.is_some() {
                        return Err(ServeError::unsupported(
                            "model",
                            "disaggregated KV prefill does not yet serialize hybrid recurrent/Mamba state",
                        ));
                    }
                    let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
                    let ids = Array::from_slice(&ids_i32, &[1, ids_i32.len() as i32]);
                    let logits = state
                        .model
                        .forward_with_hybrid_cache(
                            &ids,
                            None,
                            Some(&mut cache),
                            mamba.as_mut(),
                        )
                        .map_err(ServeError::Model)?;
                    logits.try_eval().map_err(|e| {
                        ServeError::Model(pmetal_runtime::compat::Exception::custom(e.to_string()))
                    })?;

                    let num_layers = cache.config().num_layers;
                    let mut chunks = Vec::with_capacity(num_layers);
                    for layer_idx in 0..num_layers {
                        let Some((k, v)) = cache.get(layer_idx) else {
                            continue;
                        };
                        let k_f32 = k.as_dtype(Dtype::Float32.as_i32());
                        let v_f32 = v.as_dtype(Dtype::Float32.as_i32());
                        k_f32.try_eval().map_err(|e| {
                            ServeError::Internal(format!("eval K layer {layer_idx}: {e}"))
                        })?;
                        v_f32.try_eval().map_err(|e| {
                            ServeError::Internal(format!("eval V layer {layer_idx}: {e}"))
                        })?;
                        let shape = k_f32.shape();
                        let (n_kv_heads, num_tokens, head_dim) = if shape.len() == 4 {
                            (shape[1] as u32, shape[2] as u32, shape[3] as u32)
                        } else {
                            (1, tokens.len() as u32, (k_f32.size() / tokens.len().max(1)) as u32)
                        };
                        let k_slice = k_f32.as_slice::<f32>();
                        let v_slice = v_f32.as_slice::<f32>();
                        let (keys, values, k_scales, v_scales) = match codec {
                            pmetal_distributed::KvWireCodec::Raw => (
                                k_slice
                                    .iter()
                                    .flat_map(|x| x.to_le_bytes())
                                    .collect::<Vec<u8>>(),
                                v_slice
                                    .iter()
                                    .flat_map(|x| x.to_le_bytes())
                                    .collect::<Vec<u8>>(),
                                Vec::new(),
                                Vec::new(),
                            ),
                            pmetal_distributed::KvWireCodec::SymmetricInt8 { group_size } => {
                                let gs = (group_size as usize).max(1);
                                let (kq, ks) =
                                    pmetal_distributed::disaggregated::quantize_symmetric_i8(
                                        k_slice, gs,
                                    );
                                let (vq, vs) =
                                    pmetal_distributed::disaggregated::quantize_symmetric_i8(
                                        v_slice, gs,
                                    );
                                (kq, vq, ks, vs)
                            }
                            other => {
                                return Err(ServeError::BadRequest(format!(
                                    "unsupported KV wire codec: {other:?}"
                                )));
                            }
                        };
                        chunks.push(pmetal_distributed::KvLayerChunk {
                            layer_idx: layer_idx as u32,
                            num_tokens,
                            n_kv_heads,
                            head_dim,
                            keys,
                            values,
                            k_scales,
                            v_scales,
                        });
                    }
                    let header = pmetal_distributed::KvStreamHeader {
                        request_id,
                        model_id,
                        num_layers: chunks.len() as u32,
                        dtype: pmetal_distributed::KvDtype::F32,
                        codec,
                        layout: pmetal_distributed::KvLayout::StandardKv,
                        start_pos,
                    };
                    Ok((header, chunks, started.elapsed().as_micros() as u64))
                };
                let _ = reply.send(run());
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer
            .await
            .map_err(|_| ServeError::Internal("disaggregated prefill panicked".into()))?
    }

    /// Begin token-by-token streaming generation.
    ///
    /// Validates `params` before dispatching. If validation fails, sends a
    /// single `TokenEvent::Error` through the channel and returns immediately.
    ///
    /// Queues the request on the model thread (or, for the ANE backend, runs
    /// it on the blocking pool) and returns the
    /// receiver end immediately so the route handler can start consuming
    /// events while generation proceeds in parallel.
    ///
    /// The channel will receive:
    /// - Zero or more `TokenEvent::Token(id)` — one per generated token.
    /// - Exactly one `TokenEvent::Done { .. }` on success.
    /// - Exactly one `TokenEvent::Error(msg)` if generation fails (no `[DONE]`).
    pub fn generate_streaming(
        &self,
        input_ids: &[u32],
        params: SamplingParams,
    ) -> tokio::sync::mpsc::Receiver<TokenEvent> {
        self.generate_streaming_prompt(&PreparedPrompt::from_tokens(input_ids.to_vec()), params)
    }

    /// [`generate_streaming`](Self::generate_streaming) for a prepared
    /// prompt, which may carry images or videos (see
    /// [`prepare_chat`](Self::prepare_chat)). A prompt with media always runs
    /// on the GPU, on the single-request path.
    pub fn generate_streaming_prompt(
        &self,
        prompt: &PreparedPrompt,
        params: SamplingParams,
    ) -> tokio::sync::mpsc::Receiver<TokenEvent> {
        // Channel capacity: buffer enough events so normal streaming never
        // stalls the generation thread waiting for HTTP consumption.
        let (tx, rx) = tokio::sync::mpsc::channel::<TokenEvent>(256);

        // Validate before dispatching — send error through channel if invalid.
        if let Err(e) = Self::validate_params(&params, self.max_seq_len) {
            let _ = tx.try_send(TokenEvent::Error(e.to_string()));
            return rx;
        }

        let request = GpuRequest {
            input_ids: prompt.input_ids.clone(),
            gen_config: self.build_generation_config(&params),
            stop_sequences: params.stop_sequences,
            logprobs_top_n: params.logprobs_top_n,
            prompt_logprobs_top_n: params.prompt_logprobs_top_n,
            constraint: params.constraint.clone(),
            thinking_budget: params.thinking_budget,
            media: prompt.media.clone(),
            adapter: params.adapter,
            cache_salt: prompt.cache_salt,
            cache_why: prompt.cache_why.clone(),
        };
        let ctx = self.gpu_request_context();
        let model = self.model.clone();

        if self.backend == PreferredGenerationBackend::Ane {
            Self::record_cache_why(
                request.cache_why.as_ref(),
                pmetal_cache::prefix_cache::CacheWhy::Disabled,
            );
            if request.adapter.is_some() {
                let _ = tx.try_send(TokenEvent::Error(
                    "dynamic LoRA adapters are not supported on the ANE backend".to_string(),
                ));
                return rx;
            }
            // The ANE engine keeps its own models on its own thread, so the
            // request runs on the blocking pool. What it cannot do
            // (logprobs, a grammar, media) was refused before it got here.
            let model_path = self.model_path.clone();
            let draft_path = self.ane_draft_path.clone();
            let ane_max_seq_len = self.ane_max_seq_len;
            let (input_ids, gen_config) = (request.input_ids, request.gen_config);
            tokio::task::spawn_blocking(move || {
                Self::stream_on_ane(
                    &model_path,
                    draft_path.as_deref(),
                    &input_ids,
                    &gen_config,
                    ane_max_seq_len,
                    &tx,
                );
            });
            return rx;
        }

        #[cfg(feature = "distributed")]
        if let Some((prefill_addr, kv_codec)) =
            self.disaggregated_prefill.lock().ok().and_then(|g| *g)
            && request.media.is_none()
            && request.prompt_logprobs_top_n.is_none()
            && request.adapter.is_none()
            && request.input_ids.len() > 1
        {
            let model_id = self.model_id.clone();
            let prefix_tokens = request.input_ids[..request.input_ids.len() - 1].to_vec();
            tokio::spawn(async move {
                let req = pmetal_distributed::PrefillJobRequest {
                    request_id: uuid::Uuid::new_v4().to_string(),
                    model_id,
                    token_ids: prefix_tokens.clone(),
                    start_pos: 0,
                    preferred_codec: kv_codec,
                    sparse_warmup: None,
                };
                let mut stream =
                    match pmetal_distributed::DisaggregatedDecodeClient::request_prefill(
                        prefill_addr,
                        &req,
                    )
                    .await
                    {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = tx
                                .send(TokenEvent::Error(format!(
                                    "disaggregated prefill connect failed ({prefill_addr}): {e}"
                                )))
                                .await;
                            return;
                        }
                    };
                let header = stream.header.clone();
                let mut chunks: Vec<pmetal_distributed::KvLayerChunk> =
                    Vec::with_capacity(header.num_layers as usize);
                loop {
                    match stream.next_message().await {
                        Ok(Some(pmetal_distributed::KvStreamMessage::KvLayer(chunk))) => {
                            chunks.push(chunk);
                        }
                        Ok(Some(pmetal_distributed::KvStreamMessage::Done(_))) | Ok(None) => break,
                        Ok(Some(pmetal_distributed::KvStreamMessage::Error(err))) => {
                            let _ = tx
                                .send(TokenEvent::Error(format!(
                                    "disaggregated prefill worker error ({}): {}",
                                    err.code, err.message
                                )))
                                .await;
                            return;
                        }
                        Ok(Some(_)) => {}
                        Err(e) => {
                            let _ = tx
                                .send(TokenEvent::Error(format!(
                                    "disaggregated prefill stream error: {e}"
                                )))
                                .await;
                            return;
                        }
                    }
                }
                let queued = model.submit(move |state| {
                    let mut cache = state.model.create_cache(ctx.max_seq_len);
                    let mut seed_ok = true;
                    for chunk in &chunks {
                        let mut decode_floats = |raw: &[u8], scales: &[f32]| -> Vec<f32> {
                            match header.codec {
                                pmetal_distributed::KvWireCodec::Raw => raw
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|b| f32::from_le_bytes(*b))
                                    .collect(),
                                pmetal_distributed::KvWireCodec::SymmetricInt8 { group_size } => {
                                    pmetal_distributed::disaggregated::dequantize_symmetric_i8(
                                        raw,
                                        scales,
                                        (group_size as usize).max(1),
                                    )
                                }
                                other => {
                                    tracing::error!(?other, "unsupported KV wire codec");
                                    seed_ok = false;
                                    Vec::new()
                                }
                            }
                        };
                        let k_f32 = decode_floats(&chunk.keys, &chunk.k_scales);
                        let v_f32 = decode_floats(&chunk.values, &chunk.v_scales);
                        let shape = [
                            1,
                            chunk.n_kv_heads as i32,
                            chunk.num_tokens as i32,
                            chunk.head_dim as i32,
                        ];
                        let k_arr = Array::from_f32_slice(&k_f32, &shape)
                            .as_dtype(cache.config().dtype.as_i32());
                        let v_arr = Array::from_f32_slice(&v_f32, &shape)
                            .as_dtype(cache.config().dtype.as_i32());
                        if let Err(e) =
                            cache.update_and_fetch(chunk.layer_idx as usize, &k_arr, &v_arr)
                        {
                            tracing::error!(
                                layer = chunk.layer_idx,
                                "failed to seed disaggregated KV layer: {e}"
                            );
                            seed_ok = false;
                            break;
                        }
                    }
                    if seed_ok {
                        cache.eval();
                        if let Ok(mut pc) = ctx.prefix_cache.lock() {
                            pc.insert_with_salt(&prefix_tokens, &cache, request.cache_salt);
                        }
                    }
                    Self::stream_on_model(state, &ctx, request, &tx);
                });
                if queued.is_err() {
                    tracing::error!("the model thread has exited");
                }
            });
            return rx;
        }

        let queued = model.submit(move |state| {
            Self::stream_on_model(state, &ctx, request, &tx);
        });
        if queued.is_err() {
            // `tx` moved into the job; the receiver sees the channel close.
            tracing::error!("the model thread has exited");
        }
        rx
    }
}

#[cfg(test)]
mod tests;
