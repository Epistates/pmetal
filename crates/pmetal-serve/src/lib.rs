//! OpenAI, Anthropic, and Ollama-compatible inference server for PMetal.
//!
//! Provides a drop-in local inference backend compatible with the OpenAI API,
//! the Anthropic Messages API, and the native Ollama API, plus hot-swappable
//! multi-LoRA adapters and multi-Mac cluster introspection / disaggregated
//! prefill streaming.
//!
//! # Supported Endpoints
//!
//! - `POST /v1/chat/completions` — non-streaming and SSE streaming chat completions;
//!   Qwen3.5-family vision models also read images and videos, Llama 3.2
//!   Vision images (see [`media`])
//! - `POST /v1/completions` — raw text completions
//! - `POST /v1/responses` — the OpenAI Responses API
//! - `POST /v1/embeddings` — embeddings
//! - `POST /v1/rerank`, `POST /rerank` — cross-encoder and generative reranking
//! - `POST /v1/messages` — Anthropic-compatible message generation
//! - `POST /v1/messages/count_tokens` — the input tokens a messages request would use
//! - `POST /v1/audio/speech` — text-to-speech synthesis (`speech` feature)
//! - `POST /v1/audio/transcriptions` — speech-to-text transcription (`speech` feature)
//! - `POST /v1/images/upscale` — image super-resolution (`image` feature, see [`image_upscale`])
//! - `POST /v1/audio/music` — text-to-song synthesis (`music` feature, see [`music`])
//! - `POST /v1/videos/generations` — video generation (`video` feature, see [`video`])
//! - `GET /v1/models`, `GET /v1/models/{id}` — list and inspect loaded models & adapters
//! - `GET /v1/adapters`, `POST /v1/adapters`, `DELETE /v1/adapters/{name}` — live multi-LoRA adapter management
//! - `GET /api/*` & `/ollama/api/*` (`version`, `tags`, `ps`, `show`, `chat`, `generate`) — Ollama-compatible API
//! - `GET /v1/cluster/rdma`, `POST /v1/cluster/previews`, `GET /v1/cluster/incompatible-peers`,
//!   `GET /v1/cluster/election` — cluster RDMA & placement introspection (`distributed` feature)
//! - `GET /v1/metrics` — rolling serving metrics (tok/s, latencies, memory, prefix cache, batcher, adapters)
//! - `GET /metrics` — Prometheus / OpenMetrics text exposition (see [`telemetry`])
//! - `GET /admin`, `GET /admin/api/overview` — embedded zero-dependency admin control plane (see [`admin_ui`])
//! - `GET /health` — liveness check
//!
//! A decision model (a Clef release) is served by its own router instead, with
//! `POST /v1/systemone`, `GET /v1/models` and `GET /health`; see [`decision`].

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod adapters;
pub mod admin_ui;
pub mod admission;
pub mod anthropic;
pub mod assemble;
pub mod auth_scope;
mod batch_plan;
#[cfg(feature = "distributed")]
pub mod cluster;
pub mod continuous_batch;
pub mod continuous_driver;
pub mod continuous_pump;
pub mod contracts;
pub mod decision;
pub mod dynamic_tools;
pub mod engine;
pub mod enterprise_routes;
pub mod error;
pub mod extract;
pub(crate) mod generate;
pub mod health_telemetry;
#[cfg(feature = "image")]
pub mod image_gen;
#[cfg(feature = "image")]
pub mod image_upscale;
pub mod lan;
pub mod media;
pub mod models;
#[cfg(feature = "music")]
pub mod music;
pub mod ollama;
pub mod realtime;
pub mod recall;
pub mod request;
pub mod rerank;
pub mod responses;
pub mod router;
pub mod routes;
pub mod server;
#[cfg(feature = "speech")]
pub mod speech;
pub(crate) mod sse;
pub mod stop;
pub mod structured;
pub mod telemetry;
pub mod tool_loop_guard;
mod tool_stream;
pub mod tools;
#[cfg(feature = "speech")]
pub mod transcription;
pub mod types;
#[cfg(feature = "video")]
pub mod video;
pub mod vocab;
pub mod websocket;

pub use adapters::{
    AdapterInfo, AdapterRegistry, LoadedAdapterMeta, ModelResolution, RegisterAdapterRequest,
    ResolvedModel,
};
pub use admission::AdmissionConfig;
pub use auth_scope::{ApiKeyScope, ApiKeyStore, AuthenticatedKey};
pub use continuous_batch::{
    BatcherConfig, ContinuousBatcher, EnqueueError, FinishReason, PreemptedSlot, PrefillChunk,
    SlotId, SlotParams, SlotState, Step,
};
pub use continuous_driver::{
    ContinuousEngineState, SlotDraftProposal, SlotForward, SlotIdxMap, SlotSpecVerifyOutcome,
    SlotStepOutput, drive_batched_spec_verify_step, drive_batched_spec_verify_step_streaming,
    drive_decode_replay_step, drive_decode_step, drive_prefill_step,
};
pub use continuous_pump::{
    ContinuousPump, DEFAULT_COALESCE_MIN_PREFIX, PreemptedSlotRecord, PrefixBurstStats,
    SpecPumpStats, Tick,
};
pub use contracts::{
    ExactnessCertificate, ExactnessClass, ExactnessFloorRequest, ProvenanceTaint,
    SamplingModeClass, ServingContractMetadata, ServingEngineKind, X_PMETAL_ALLOW_APPROXIMATE,
    X_PMETAL_CONTRACT, X_PMETAL_ENGINE, X_PMETAL_EXACTNESS, X_PMETAL_MIN_EXACTNESS, X_PMETAL_TAINT,
    attach_contract_headers, should_include_contract_metadata,
};
pub use decision::DecisionEngine;
pub use dynamic_tools::{DeclaredToolGuard, is_inside_tool_name_span};
pub use engine::{
    InferenceEngine, PreparedPrompt, RequestMetrics, SpeculationInfo, SpeculativeUsage,
    SpeculatorSpec,
};
pub use health_telemetry::{
    HealthTelemetry, HealthThroughputSnapshot, ResolvedSamplingDefaults, SamplingOverrides,
    resolve_sampling_defaults,
};
#[cfg(feature = "image")]
pub use image_gen::{FluxImageGenerator, ImageGenEngine, ImageGenModel};
#[cfg(feature = "image")]
pub use image_upscale::{ImageUpscaleEngine, ImageUpscaler, KandinskyUpscaler};
pub use models::{LlmLoader, LlmPool, ModelSlot, PooledEngineLease, ServedModels};
#[cfg(feature = "music")]
pub use music::{AceMusicGenerator, MusicEngine, MusicGenerator};
pub use pmetal_hub::web_search;
pub use recall::{
    RecallConfig, RecallEntry, RecallError, RecallStore, tokenizer_hash_from_bytes,
    tokenizer_hash_from_identity, tokenizer_hash_from_model_dir,
};
pub use router::{
    MockRouterBackend, ModelRouter, RouterBackend, RouterConfig, RouterError, RouterLease,
    SubprocessBackend, SubprocessConfig, WorkerEndpoint, WorkerHealth, WorkerStatus,
    build_model_router_app, run_router_server,
};
pub use routes::ServingMetrics;
pub use server::ServeConfig;
#[cfg(feature = "speech")]
pub use speech::{DESIGNED_VOICE, Qwen3Voices, SpeechEngine, SpokenLine, Synthesizer};
#[cfg(feature = "speech")]
pub use transcription::{CohereTranscriber, Qwen3Transcriber, Transcriber, TranscriptionEngine};
#[cfg(feature = "video")]
pub use video::{LtxVideoGenerator, VideoEngine, VideoGenerator, WanVideoGenerator};

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
