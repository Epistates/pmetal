//! PMetal MCP server: the PMetal toolkit over the Model Context Protocol.
//!
//! The server speaks MCP on stdio. Its tools come from three places, and none is
//! written twice:
//!
//! - **Job specs** (`pmetal-core`): training, inference, quantization and the rest
//!   are generated from the spec of the `pmetal` subcommand they run, so a tool's
//!   parameters, ranges, options and defaults are the CLI's ([`spec_tools`]).
//! - **CLI tables**: the dataset and Ollama commands, which have no spec
//!   ([`cli_tools`]).
//! - **Native tools**: the Hub, the model cache, job tracking and control, and a
//!   running `pmetal serve` ([`native`]).
//!
//! Anything that writes or reads a path goes through [`policy::PathPolicy`]; jobs
//! run under [`jobs::JobManager`], which bounds their memory and cleans them up.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod catalog;
pub mod cli_tools;
pub mod client;
pub mod jobs;
pub mod native;
pub mod path_check;
pub mod policy;
pub mod results;
pub mod schema_check;
pub mod serve_client;
pub mod spec_tools;
pub mod staging;
pub mod tooldef;
pub mod util;

use std::collections::HashMap;
use std::sync::Arc;

use pmetal_core::jobs::{
    BenchCorpusSpec, BenchGenSpec, ComposeSpec, DflashSpec, DistillSpec, EmbedTrainSpec, EvalSpec,
    FuseSpec, GrpoSpec, ImageSpec, ImatrixSpec, InferSpec, MergeSpec, PackExpertsSpec,
    PreferenceSpec, PretrainSpec, QuantizeSpec, RlkdSpec, ServeSpec, SpeakSpec, TokenizeSpec,
    TrainAsrSpec, TrainDiffusionSpec, TrainDraftSpec, TrainMtpSpec, TrainSpec, TrainTtsSpec,
    TranscribeSpec, UpscaleSpec, VideoSpec, VocodeSpec,
};
use serde_json::Value;
use turbomcp::prelude::*;

use crate::jobs::JobManager;
use crate::native::Core;
use crate::policy::PathPolicy;
use crate::results::{JobStarted, structured, text};
use crate::spec_tools::{Mode, SpecEntry, SpecTool, SpecToolConfig};
use crate::tooldef::Hints;

/// What a client is told about the server on `initialize`.
const INSTRUCTIONS: &str = "\
PMetal trains, runs and manages language models on this Mac (Apple Silicon) through 68 tools.

Start with device_info and model_fit to see what fits. Long work (train, pretrain, distill, grpo, \
rlkd, preference, embed_train, train_diffusion, train_draft, train_mtp, train_tts, train_asr, quantize, imatrix, fuse_lora, \
merge_models, pack_experts, tokenize, dflash, image, compose, video, start_serve) runs as a background job: the tool \
returns a job_id at once. Follow it with job_status (state, step, loss), job_logs (output; pass \
`since` for only what is new) and stop_job. Steer a running training job with job_set_lr, \
job_reduce_lr, job_reset_lr, job_save_checkpoint and job_graceful_stop. When it finishes, \
inspect_output shows what it wrote.\n\n\
generate, speak, upscale, transcribe, vocode, eval_perplexity, bench_train, bench_gen, bench_corpus, decide and chat run to \
completion and return the result. The dataset_* tools prepare training data; ollama_* export Modelfiles. \
sandbox_run runs isolated Python or Bash inside macOS Seatbelt. mcp_external_tools and mcp_external_call \
connect to configured servers in ~/.pmetal/mcp.json when PMETAL_MCP_ALLOW_EXTERNAL_MCP=1.\n\n\
Every tool's parameters are those of the matching `pmetal` command, with the same defaults: \
leave a parameter out to get the CLI's default. Paths must lie under the server's working \
directory, the temporary directory, the model cache, or a directory listed in PMETAL_MCP_ROOTS.";

/// Environment variable carrying the server API key for `pmetal serve`.
const SERVE_API_KEY_ENV: &str = "PMETAL_API_KEY";

/// Environment variable disabling all non-read-only tools when set to `"1"`.
pub const READ_ONLY_ENV: &str = "PMETAL_MCP_READ_ONLY";

#[derive(Default)]
struct RootsCache {
    generation: u64,
    roots: Option<Vec<std::path::PathBuf>>,
}

/// Everything the server shares across requests.
struct Inner {
    core: Core,
    spec_tools: Vec<Box<dyn SpecTool>>,
    cli_tools: &'static [cli_tools::CliTool],
    native_tools: Vec<neutral::Tool>,
    all_tools: HashMap<String, Arc<neutral::Tool>>,
    /// Tool name → where it is defined, for dispatch.
    index: HashMap<String, Kind>,
    /// Cached client roots from MCP `roots/list`, invalidated on
    /// `notifications/roots/list_changed`.
    roots_cache: Arc<std::sync::Mutex<RootsCache>>,
    /// When true (`PMETAL_MCP_READ_ONLY=1`), refuse all non-read-only tools.
    read_only: bool,
}

#[derive(Clone, Copy)]
enum Kind {
    Spec(usize),
    Cli(usize),
    Native,
}

/// MCP server exposing all PMetal functionality.
#[derive(Clone)]
pub struct PmetalMcpServer {
    inner: Arc<Inner>,
}

macro_rules! spec_tool {
    ($spec:ty, $name:literal, $desc:literal, $mode:expr, $hints:expr) => {
        spec_tool!($spec, $name, $desc, $mode, $hints, docs: &[], paths: &[], check: None)
    };
    ($spec:ty, $name:literal, $desc:literal, $mode:expr, $hints:expr,
     docs: $docs:expr, paths: $paths:expr, check: $check:expr) => {
        Box::new(SpecEntry::<$spec>::new(SpecToolConfig {
            name: $name,
            description: $desc,
            mode: $mode,
            hints: $hints,
            extra_docs: $docs,
            extra_path_fields: $paths,
            check: $check,
        })) as Box<dyn SpecTool>
    };
}

/// Mint a cryptographically random API key (244 bits of OS CSPRNG entropy via
/// two UUID v4 values) for local `pmetal serve` instances launched without an
/// explicit key.
pub(crate) fn mint_serve_api_key() -> String {
    format!(
        "pmetal_{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

fn has_explicit_serve_api_key(argv: &[String], env_api_key: Option<&str>) -> bool {
    let in_argv = argv
        .iter()
        .any(|arg| arg == "--api-key" || arg.starts_with("--api-key="));
    let in_env = env_api_key.is_some_and(|raw| raw.split(',').any(|k| !k.trim().is_empty()));
    in_argv || in_env
}

/// Convert a [`pmetal_supervisor::LaunchPlan`] into a [`pmetal_supervisor::JobRequest`].
///
/// For `pmetal serve` launches without an explicit `--api-key` flag or
/// `PMETAL_API_KEY` environment variable, auto-mints a random key and injects
/// it exclusively through the child process's `PMETAL_API_KEY` environment
/// variable (never CLI `argv`) so credentials do not leak into `ps` or job args.
fn prepare_serve_job_request_with(
    plan: pmetal_supervisor::LaunchPlan,
    env_api_key: Option<&str>,
) -> (pmetal_supervisor::JobRequest, Option<String>) {
    if plan.subcommand == "serve" && !has_explicit_serve_api_key(&plan.argv, env_api_key) {
        let minted = mint_serve_api_key();
        let req = plan.into_request_with_env(vec![(SERVE_API_KEY_ENV.to_owned(), minted.clone())]);
        (req, Some(minted))
    } else {
        (plan.into(), None)
    }
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_matches(['[', ']']);
    trimmed.eq_ignore_ascii_case("localhost")
        || trimmed
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Extract the hostname/IP from a `host`, `host:port`, `[::1]:port`, or
/// `http(s)://host[:port][/...]` endpoint string. Returns `None` if empty or
/// malformed (including userinfo smuggling with `@`).
fn extract_host_from_endpoint(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = if let Some(rest) = trimmed.strip_prefix("http://") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("https://") {
        rest
    } else if trimmed.contains("://") {
        return None;
    } else {
        trimmed
    };
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        let after = &rest[end + 1..];
        if !after.is_empty() && !after.starts_with(':') {
            return None;
        }
        return (!host.is_empty()).then_some(host);
    }
    if authority.matches(':').count() > 1 {
        // Bare IPv6 address without brackets (e.g. `::1`).
        return Some(authority);
    }
    let host = authority.split(':').next().unwrap_or("");
    (!host.is_empty()).then_some(host)
}

/// A server may bind only to this machine and may not enable remote peers, LAN
/// multicast discovery, or live web retrieval unless `PMETAL_MCP_ALLOW_REMOTE_BIND=1`
/// is set.
fn serve_host_check(
    fields: &mut serde_json::Map<String, Value>,
    _policy: &PathPolicy,
) -> Result<(), String> {
    let allowed = std::env::var("PMETAL_MCP_ALLOW_REMOTE_BIND").is_ok_and(|v| v == "1");
    serve_host_check_with(fields, allowed)
}

fn serve_host_check_with(
    fields: &serde_json::Map<String, Value>,
    allow_remote: bool,
) -> Result<(), String> {
    if allow_remote {
        return Ok(());
    }
    let host = fields
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1");
    if !is_loopback_host(host) {
        return Err(format!(
            "host: {host} would expose an unauthenticated inference server to the network. \
             Use 127.0.0.1, or set PMETAL_MCP_ALLOW_REMOTE_BIND=1 in the server's environment"
        ));
    }
    for field in ["prefill_bind", "prefill_peer"] {
        if let Some(raw) = fields
            .get(field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !extract_host_from_endpoint(raw).is_some_and(is_loopback_host)
        {
            return Err(format!(
                "{field}: {raw} points to a non-loopback address. \
                 Use 127.0.0.1/localhost, or set PMETAL_MCP_ALLOW_REMOTE_BIND=1 in the server's environment"
            ));
        }
    }
    if let Some(peers) = fields.get("peer").and_then(Value::as_array) {
        for entry in peers {
            let Some(raw) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let endpoint = raw.split_once('=').map_or(raw, |(_, url)| url.trim());
            if !extract_host_from_endpoint(endpoint).is_some_and(is_loopback_host) {
                return Err(format!(
                    "peer: {raw} points to a non-loopback address. \
                     Use 127.0.0.1/localhost, or set PMETAL_MCP_ALLOW_REMOTE_BIND=1 in the server's environment"
                ));
            }
        }
    }
    if fields.get("lan").and_then(Value::as_bool) == Some(true) {
        return Err(
            "lan: LAN multicast discovery exposes the server on the network. \
             Set PMETAL_MCP_ALLOW_REMOTE_BIND=1 in the server's environment to enable it"
                .to_string(),
        );
    }
    if fields.get("web_search").and_then(Value::as_bool) == Some(true) {
        return Err(
            "web_search: live web retrieval makes outbound network requests. \
             Set PMETAL_MCP_ALLOW_REMOTE_BIND=1 in the server's environment to enable it"
                .to_string(),
        );
    }
    Ok(())
}

/// Validate `compose.score`: when it names a path (or resolves to an existing
/// file), enforce [`PathPolicy`] and normalize it; reject NUL bytes.
fn compose_score_check(
    fields: &mut serde_json::Map<String, Value>,
    policy: &PathPolicy,
) -> Result<(), String> {
    let Some(raw) = fields
        .get("score")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Ok(());
    };
    if raw.trim().is_empty() {
        return Ok(());
    }
    if raw.contains('\0') {
        return Err("score: contains a NUL byte".to_string());
    }
    let expanded = pmetal_core::paths::expand_home(&raw);
    let is_existing = std::fs::symlink_metadata(&expanded).is_ok()
        || (!raw.contains('\n') && std::path::Path::new(&raw).exists());
    if path_check::looks_like_path(&raw) || is_existing {
        let checked = policy.check_path("score", &raw)?;
        fields.insert("score".into(), Value::String(checked.display().to_string()));
    }
    Ok(())
}

/// Validate inner paths inside a `train.config_path` YAML file.
fn train_config_check(
    fields: &mut serde_json::Map<String, Value>,
    policy: &PathPolicy,
) -> Result<(), String> {
    const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
    let Some(path_str) = fields
        .get("config_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    else {
        return Ok(());
    };
    let path = policy.check_path("config_path", &path_str)?;
    let meta = std::fs::metadata(&path)
        .map_err(|e| format!("config_path: cannot read {}: {e}", path.display()))?;
    if meta.len() > MAX_CONFIG_BYTES {
        return Err("config_path: YAML file exceeds 1 MiB limit".to_string());
    }
    let loaded = pmetal_core::FullTrainingConfig::from_yaml_file(&path)
        .map_err(|e| format!("config_path: invalid training config YAML: {e}"))?;
    let cfg = loaded.config;
    if !cfg.model.model_id.trim().is_empty() {
        policy.check_reference("config_path.model.model_id", &cfg.model.model_id)?;
    }
    if !cfg.dataset.dataset_id.trim().is_empty() {
        policy.check_reference("config_path.dataset.dataset_id", &cfg.dataset.dataset_id)?;
    }
    if !cfg.training.output_dir.trim().is_empty() {
        policy.check_path("config_path.training.output_dir", &cfg.training.output_dir)?;
    }
    Ok(())
}

/// Refuse `merge.config` YAML files over MCP so inner paths cannot bypass
/// [`PathPolicy`]; callers should pass `model_a`, `model_b`, `base` and
/// `output` directly.
fn merge_config_check(
    fields: &mut serde_json::Map<String, Value>,
    _policy: &PathPolicy,
) -> Result<(), String> {
    if fields
        .get("config")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(
            "config: YAML merge config files are disabled over MCP because their inner paths \
             cannot be validated against PMETAL_MCP_ROOTS; pass model_a, model_b, base, and output directly"
                .to_string(),
        );
    }
    Ok(())
}

/// External reward and environment commands execute arbitrary processes on the host.
/// Refuse them over MCP unless `PMETAL_MCP_ALLOW_REWARD_CMD=1` is explicitly set.
fn grpo_reward_cmd_check(
    fields: &mut serde_json::Map<String, Value>,
    _policy: &PathPolicy,
) -> Result<(), String> {
    let is_set = |key: &str| -> bool {
        match fields.get(key) {
            None | Some(Value::Null) => false,
            Some(Value::Array(items)) => items
                .iter()
                .any(|v| v.as_str().is_some_and(|s| !s.trim().is_empty())),
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(_) => true,
        }
    };
    let mut blocked = Vec::new();
    if is_set("reward_cmd") {
        blocked.push("reward_cmd");
    }
    if is_set("env_cmd") {
        blocked.push("env_cmd");
    }
    if blocked.is_empty() {
        return Ok(());
    }
    let allowed = std::env::var("PMETAL_MCP_ALLOW_REWARD_CMD").is_ok_and(|v| v == "1");
    if allowed {
        Ok(())
    } else {
        Err(format!(
            "{} executes external host commands and is disabled over MCP by default. \
             Remove {} or set PMETAL_MCP_ALLOW_REWARD_CMD=1 in the server's environment",
            blocked.join(" / "),
            blocked.join(" / ")
        ))
    }
}

/// The tool generated from each job spec.
pub fn spec_tool_list() -> Vec<Box<dyn SpecTool>> {
    const JOB: Mode = Mode::Job;
    const NOW: Mode = Mode::Blocking;
    vec![
        // Training.
        // `pmetal train` writes step metrics to `--log-metrics`, which its spec
        // does not model, so the server adds the flag.
        Box::new(SpecEntry::<TrainSpec>::new(
            SpecToolConfig::new(
                "train",
                "Start LoRA/QLoRA fine-tuning of a model (pmetal train). Returns a job ID: follow it with job_status and job_logs, steer it with job_set_lr and friends.",
                JOB,
                Hints::CREATE,
            )
            .docs(&[
                ("config_path", "YAML config file to load defaults from"),
                ("resume", "Resume from the latest checkpoint in the output directory"),
            ])
            .paths(&["config_path"])
            .check(train_config_check),
        )) as Box<dyn SpecTool>,
        spec_tool!(
            PretrainSpec, "pretrain",
            "Start full-parameter pretraining from tokenized binary shards (pmetal pretrain). Returns a job ID.",
            JOB, Hints::CREATE,
            docs: &[], paths: &["shards", "eval_shards"], check: None
        ),
        spec_tool!(
            DistillSpec, "distill",
            "Start knowledge distillation from a teacher to a student model (pmetal distill). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            GrpoSpec, "grpo",
            "Start Group Relative Policy Optimization for reasoning models (pmetal grpo). Returns a job ID.",
            JOB, Hints::CREATE,
            docs: &[], paths: &[], check: Some(grpo_reward_cmd_check)
        ),
        spec_tool!(
            RlkdSpec, "rlkd",
            "Start Reinforcement Learning from Knowledge Distillation, GRPO combined with distillation from a teacher (pmetal rlkd). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            PreferenceSpec, "preference",
            "Start preference optimization with LoRA: DPO (Robust DPO with label smoothing), IPO, hinge, SimPO or ORPO on prompt/chosen/rejected pairs, or KTO on labelled completions (pmetal preference). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            EmbedTrainSpec, "embed_train",
            "Train a sentence-embedding model (BERT or other encoder) with contrastive losses (pmetal embed-train). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            TrainDiffusionSpec, "train_diffusion",
            "Start block-diffusion LoRA fine-tuning of DiffusionGemma (pmetal train-diffusion). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            TrainTtsSpec, "train_tts",
            "Start fine-tuning a Qwen3-TTS Base model on one speaker's recordings (a JSONL of audio and text), saved as a CustomVoice model that speaks as them by name (pmetal train-tts). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            TrainAsrSpec, "train_asr",
            "Start fine-tuning a Qwen3-ASR model on recordings and their transcripts (a JSONL of audio and text) (pmetal train-asr). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        spec_tool!(
            TrainDraftSpec, "train_draft",
            "Start training a DFlash block-diffusion draft model for a target model (pmetal train-draft). Returns a job ID.",
            JOB, Hints::CREATE,
            docs: &[], paths: &["shards"], check: None
        ),
        spec_tool!(
            TrainMtpSpec, "train_mtp",
            "Start training a multi-token-prediction head or assistant for a model (pmetal train-mtp). Returns a job ID.",
            JOB, Hints::CREATE,
            docs: &[], paths: &["shards"], check: None
        ),
        spec_tool!(
            DflashSpec, "dflash",
            "Run block-diffusion speculative decoding with a target and a draft model (pmetal dflash). Returns a job ID.",
            JOB, Hints::CREATE
        ),
        // Model operations.
        spec_tool!(
            QuantizeSpec, "quantize",
            "Quantize a model to GGUF, from Q2_K to Q8_0 and dynamic quantization with importance matrices (pmetal quantize). Returns a job ID.",
            JOB, Hints::OVERWRITE
        ),
        spec_tool!(
            ImatrixSpec, "imatrix",
            "Measure an importance matrix: run a model over calibration data and record how large the activations at each weight matrix are, writing a GGUF (or legacy .dat) file that quantize takes as imatrix (pmetal imatrix). Returns a job ID.",
            JOB, Hints::OVERWRITE
        ),
        spec_tool!(
            FuseSpec, "fuse_lora",
            "Fuse a LoRA adapter into its base model, writing a standalone model (pmetal fuse). Returns a job ID.",
            JOB, Hints::OVERWRITE
        ),
        spec_tool!(
            MergeSpec, "merge_models",
            "Merge two models with SLERP, TIES, DARE, DELLA, linear, task arithmetic and the other methods of the `method` parameter (pmetal merge). Returns a job ID.",
            JOB, Hints::OVERWRITE,
            docs: &[], paths: &[], check: Some(merge_config_check)
        ),
        spec_tool!(
            PackExpertsSpec, "pack_experts",
            "Pack a mixture-of-experts model's expert weights for SSD-offloaded inference, to run models larger than memory (pmetal pack-experts). Returns a job ID.",
            JOB, Hints::OVERWRITE
        ),
        spec_tool!(
            TokenizeSpec, "tokenize",
            "Tokenize a JSONL text corpus into binary shards for pretraining (pmetal tokenize). Returns a job ID.",
            JOB, Hints::OVERWRITE
        ),
        spec_tool!(
            ServeSpec, "start_serve",
            "Start an OpenAI- and Anthropic-compatible inference server as a background job (pmetal serve). Returns a job ID; talk to it with chat. Binds to 127.0.0.1 by default.",
            JOB, Hints::CREATE,
            docs: &[], paths: &["lora", "adapter", "draft_model", "mtp_model", "experts_dir", "tts_model", "stt_model", "stt_aligner", "tts_voice", "image_model", "music_model", "video_model"], check: Some(serve_host_check)
        ),
        // Run to completion.
        spec_tool!(
            InferSpec, "generate",
            "Generate text with a model and return it (pmetal infer). Blocks until generation completes; best for short outputs. For longer sessions use start_serve and chat.",
            NOW, Hints::CREATE.idempotent(false),
            docs: &[], paths: &["image", "video", "lora", "draft_model", "mtp_model", "experts_dir"], check: None
        ),
        spec_tool!(
            SpeakSpec, "speak",
            "Speak a line with a Qwen3-TTS model and write it as a 16-bit 24 kHz WAV: a CustomVoice model's named speaker (voice), a VoiceDesign model's described voice (instructions), or a Base model's voice cloned from a recording (reference) (pmetal speak). Blocks until done.",
            NOW, Hints::OVERWRITE
        ),
        spec_tool!(
            ImageSpec, "image",
            "Generate or edit images (PNG/JPEG/WebP) with FLUX.1-schnell or FLUX.1-dev on Metal (pmetal image), supporting img2img editing, GGUF transformers, LoRA adapters, and q4/q8/mxfp4/nvfp4 quantization. Returns a job ID.",
            JOB, Hints::OVERWRITE,
            docs: &[], paths: &["input", "transformer_gguf", "lora"], check: None
        ),
        spec_tool!(
            UpscaleSpec, "upscale",
            "Upscale and enhance an image, animated GIF, video file (MP4/MOV/MKV/WebM/AVI via ffmpeg), or directory of media files with Kandinsky ImageSR 2.0 on Metal (pmetal upscale), supporting recursive multi-pass scaling, quantization, LoRA adapters, GGUF transformers, RGBA/audio preservation, and color-fix post-processing. Blocks until done.",
            NOW, Hints::OVERWRITE,
            docs: &[], paths: &["lora"], check: None
        ),
        spec_tool!(
            ComposeSpec, "compose",
            "Compose 48 kHz stereo music from text captions, lyrics, and optional ABC notation with ACE-Music-V1-Flash on Metal (pmetal compose). Supports looped Qwen3.5 LM planning, DSpark speculative decoding, bidirectional GDN DiT (midpoint/ab3/euler), streaming windows or full-song synthesis, and low-memory staged mode. Returns a job ID.",
            JOB, Hints::OVERWRITE,
            docs: &[], paths: &[], check: Some(compose_score_check)
        ),
        spec_tool!(
            VideoSpec, "video",
            "Generate video clips (.mp4/.mov/.mkv/.webm or .gif) from text prompts and optional first/last conditioning frames with Wan2.2 / Wan2.1 pipelines on Metal (pmetal video). Supports TI2V-5B dense, T2V-A14B / I2V-A14B dual-expert MoE, quantized UMT5/DiT, UniPC/Euler flow schedulers, and staged low-memory execution. Returns a job ID.",
            JOB, Hints::OVERWRITE,
            docs: &[], paths: &["image", "last_image"], check: None
        ),
        spec_tool!(
            TranscribeSpec, "transcribe",
            "Transcribe a recording (WAV, FLAC, MP3, M4A, Ogg Opus, AIFF, CAF) with a Qwen3-ASR model, with likely words as a prompt, and with an aligner each word's start and end (pmetal transcribe). Returns the transcript, or writes it to output. Blocks until done.",
            NOW, Hints::OVERWRITE
        ),
        spec_tool!(
            VocodeSpec, "vocode",
            "Synthesize a waveform from a mel spectrogram or a WAV file with a BigVGAN neural vocoder, writing a 16-bit WAV (pmetal vocode). Blocks until done.",
            NOW, Hints::OVERWRITE
        ),
        spec_tool!(
            EvalSpec, "eval_perplexity",
            "Evaluate a model's perplexity on a dataset, or with `task` a benchmark (gsm8k, mmlu, arc_challenge, hellaswag, ifeval-lite, custom), optionally with a LoRA adapter (pmetal eval). Blocks until done.",
            NOW, Hints::OVERWRITE
        ),
        spec_tool!(
            pmetal_core::jobs::BenchSpec, "bench_train",
            "Benchmark training throughput: tokens per second, memory, MFU (pmetal bench). Blocks until done.",
            NOW, Hints::READ.idempotent(false)
        ),
        spec_tool!(
            BenchGenSpec, "bench_gen",
            "Benchmark the generation loop of a model: where the time goes in prefill and decode (pmetal bench-gen). Blocks until done.",
            NOW, Hints::READ.idempotent(false)
        ),
        spec_tool!(
            BenchCorpusSpec, "bench_corpus",
            "Run the kernel benchmark corpus for this device tier and report the results (pmetal bench-corpus). Blocks until done.",
            NOW, Hints::OVERWRITE.idempotent(false)
        ),
    ]
}

impl PmetalMcpServer {
    fn new() -> Self {
        let read_only = std::env::var(READ_ONLY_ENV).is_ok_and(|v| v == "1");
        Self::with_read_only(JobManager::new(), PathPolicy::from_env(), read_only)
    }

    /// A server whose jobs run under `jobs` and whose paths are checked by
    /// `policy`.
    pub fn with(jobs: JobManager, policy: PathPolicy) -> Self {
        let read_only = std::env::var(READ_ONLY_ENV).is_ok_and(|v| v == "1");
        Self::with_read_only(jobs, policy, read_only)
    }

    /// A server with explicit read-only enforcement (`PMETAL_MCP_READ_ONLY=1`).
    pub fn with_read_only(jobs: JobManager, policy: PathPolicy, read_only: bool) -> Self {
        let spec_tools = spec_tool_list();
        let cli = cli_tools::CLI_TOOLS;
        let native_tools = native::definitions();
        let mut index = HashMap::new();
        let mut all_tools = HashMap::new();
        for (i, tool) in spec_tools.iter().enumerate() {
            let def = Arc::new(tool.definition());
            index.insert(tool.name().to_string(), Kind::Spec(i));
            all_tools.insert(def.name.clone(), def);
        }
        for (i, tool) in cli.iter().enumerate() {
            let def = Arc::new(tool.definition());
            index.insert(tool.name.to_string(), Kind::Cli(i));
            all_tools.insert(def.name.clone(), def);
        }
        for tool in &native_tools {
            index.insert(tool.name.clone(), Kind::Native);
            all_tools.insert(tool.name.clone(), Arc::new(tool.clone()));
        }
        Self {
            inner: Arc::new(Inner {
                core: Core::new(jobs, policy),
                spec_tools,
                cli_tools: cli,
                native_tools,
                all_tools,
                index,
                roots_cache: Arc::new(std::sync::Mutex::new(RootsCache::default())),
                read_only,
            }),
        }
    }

    /// Retrieve the auto-minted API key (if any) assigned when `start_serve`
    /// launched a local server on `port`.
    pub fn serve_api_key_for_port(&self, port: u16) -> Option<String> {
        self.inner.core.serve_api_key_for_port(port)
    }

    /// Clear cached client roots so the next path-checking tool call re-queries
    /// `roots/list`.
    pub fn invalidate_roots_cache(&self) {
        if let Ok(mut cache) = self.inner.roots_cache.lock() {
            cache.generation = cache.generation.wrapping_add(1);
            cache.roots = None;
        }
    }

    /// Build a [`turbomcp::ServerBuilder`] wired with `notifications/roots/list_changed`
    /// invalidation for this server's `roots/list` cache.
    pub fn into_server_with_roots_cache(&self) -> turbomcp::ServerBuilder<Self> {
        let cache = self.inner.roots_cache.clone();
        self.clone()
            .into_server()
            .with_roots_changed_handler(move |_ctx| {
                let mut guard = cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.generation = guard.generation.wrapping_add(1);
                guard.roots = None;
            })
    }

    /// Stop the jobs still running.
    pub async fn shutdown(&self) {
        self.inner.core.jobs.shutdown().await;
    }

    /// The policy for one request: the server's own, plus the directories the
    /// client lists as its roots (MCP `roots/list`), when it has any. Results
    /// are cached until `notifications/roots/list_changed` invalidates them.
    async fn policy_for(&self, ctx: &CallToolContext) -> PathPolicy {
        let base = &self.inner.core.policy;
        // On 2026-07-28 `roots/list` is deprecated and `ClientHandle::list_roots`
        // raises an MRTR abort; only query inline on earlier stateful revisions.
        if ctx.base.protocol_version == turbomcp::ProtocolVersion::V2026_07_28 {
            return base.clone();
        }
        let gen_before = {
            let guard = self
                .inner
                .roots_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(ref cached) = guard.roots {
                return base.with_extra_roots(cached.iter().cloned());
            }
            guard.generation
        };
        let roots = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            ctx.client.list_roots("roots"),
        )
        .await;
        match roots {
            Ok(Ok(result)) => {
                let paths: Vec<std::path::PathBuf> = result
                    .roots
                    .iter()
                    .filter_map(|root| policy::root_uri_to_path(&root.uri))
                    .collect();
                let mut guard = self
                    .inner
                    .roots_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.generation == gen_before {
                    guard.roots = Some(paths.clone());
                }
                base.with_extra_roots(paths)
            }
            Ok(Err(_)) => {
                let mut guard = self
                    .inner
                    .roots_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.generation == gen_before {
                    guard.roots = Some(Vec::new());
                }
                base.clone()
            }
            Err(_) => base.clone(),
        }
    }

    async fn dispatch(
        &self,
        kind: Kind,
        name: &str,
        args: Value,
        ctx: &CallToolContext,
    ) -> McpResult<neutral::CallToolResult> {
        let inner = &*self.inner;
        let takes_paths = match kind {
            Kind::Spec(_) | Kind::Cli(_) => true,
            Kind::Native => native::takes_paths(name),
        };
        let policy = if takes_paths {
            self.policy_for(ctx).await
        } else {
            inner.core.policy.clone()
        };
        match kind {
            Kind::Spec(i) => {
                let tool = &inner.spec_tools[i];
                let prepared = tool.prepare(args, &policy)?;
                let plan = prepared.plan;
                match tool.mode() {
                    Mode::Job => {
                        let output = plan.output.as_ref().map(|p| p.display().to_string());
                        let subcommand = plan.subcommand.clone();
                        let port = prepared
                            .spec
                            .get("port")
                            .and_then(Value::as_u64)
                            .and_then(|p| u16::try_from(p).ok())
                            .unwrap_or(8080);
                        let env_api_key = std::env::var(SERVE_API_KEY_ENV).ok();
                        let (request, minted_api_key) =
                            prepare_serve_job_request_with(plan, env_api_key.as_deref());
                        // Subscribe before spawning so a fast exit cannot race key cleanup.
                        let mut exit_events =
                            minted_api_key.as_ref().map(|_| inner.core.jobs.subscribe());
                        let id = inner.core.jobs.spawn(request).await?;
                        let mut started = JobStarted::new(&id, &subcommand, output);
                        if let Some(ref key) = minted_api_key {
                            inner
                                .core
                                .insert_serve_api_key(port, id.clone(), key.clone());
                            if let Some(mut events) = exit_events.take() {
                                let inner_weak = Arc::downgrade(&self.inner);
                                let job_id = id.clone();
                                tokio::spawn(async move {
                                    loop {
                                        match events.recv().await {
                                            Ok(ev)
                                                if ev.job == job_id
                                                    && matches!(
                                                        ev.kind,
                                                        pmetal_supervisor::EventKind::Exited(_)
                                                    ) =>
                                            {
                                                break;
                                            }
                                            Ok(_) => {}
                                            Err(
                                                tokio::sync::broadcast::error::RecvError::Lagged(_),
                                            ) => {
                                                let active = inner_weak
                                                    .upgrade()
                                                    .and_then(|i| {
                                                        i.core.jobs.get_summary(&job_id).ok()
                                                    })
                                                    .is_some_and(|s| s.status.is_active());
                                                if !active {
                                                    break;
                                                }
                                            }
                                            Err(
                                                tokio::sync::broadcast::error::RecvError::Closed,
                                            ) => {
                                                break;
                                            }
                                        }
                                    }
                                    if let Some(inner) = inner_weak.upgrade() {
                                        inner.core.remove_serve_api_key(port, &job_id);
                                    }
                                });
                            }
                            started.message.push_str(
                                " A random API key was auto-generated and passed via \
                                 PMETAL_API_KEY; send it as `Authorization: Bearer <api_key>`.",
                            );
                        }
                        started.api_key = minted_api_key;
                        structured(&started)
                    }
                    Mode::Blocking => {
                        let mut argv = vec![plan.subcommand];
                        argv.extend(plan.argv);
                        inner.core.run(&argv, ctx).await.map(text)
                    }
                }
            }
            Kind::Cli(i) => {
                let tool = &inner.cli_tools[i];
                let argv = tool.argv(args, &policy)?;
                inner.core.run(&argv, ctx).await.map(text)
            }
            Kind::Native => {
                // Hold the call to the schema the tool advertised.
                if let Some(tool) = inner.native_tools.iter().find(|t| t.name == name) {
                    let schema = serde_json::to_value(&tool.input_schema)
                        .map_err(|e| McpError::internal(e.to_string()))?;
                    schema_check::check_arguments(name, &schema, &args)
                        .map_err(McpError::invalid_params)?;
                }
                native::call(&inner.core, &policy, name, args, ctx)
                    .await
                    .unwrap_or_else(|| Err(McpError::tool_not_found(name)))
            }
        }
    }
}

/// Start the MCP server on stdio. Returns when the client disconnects or the
/// process is asked to stop, after stopping the jobs it started.
pub async fn run_stdio() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server = PmetalMcpServer::new();
    let result = tokio::select! {
        result = server.into_server_with_roots_cache().serve(stdio()) => result.map_err(|e| e.to_string()),
        () = termination() => Ok(()),
    };
    // Whichever way it ended, no job outlives the server.
    server.shutdown().await;
    result.map_err(Into::into)
}

/// Resolves when the process is sent SIGTERM or SIGINT.
async fn termination() {
    use tokio::signal::unix::{SignalKind, signal};
    let (Ok(mut term), Ok(mut int)) = (
        signal(SignalKind::terminate()),
        signal(SignalKind::interrupt()),
    ) else {
        // Without handlers the default action ends the process, as before.
        std::future::pending::<()>().await;
        return;
    };
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
}

impl McpServerCore for PmetalMcpServer {
    fn server_info(&self) -> Implementation {
        Implementation::new("pmetal", env!("CARGO_PKG_VERSION"))
            .with_title("PMetal")
            .with_description(
                "PMetal ML toolkit for Apple Silicon: training, inference, quantization and model management",
            )
    }

    fn instructions(&self) -> Option<String> {
        Some(INSTRUCTIONS.to_string())
    }

    fn register(&self, router: turbomcp::MethodRouter<Self>) -> turbomcp::MethodRouter<Self> {
        router
            .with_tools()
            .with_resources()
            .with_prompts()
            .with_logging()
    }
}

impl WithTools for PmetalMcpServer {
    fn tools_list_changed(&self) -> bool {
        false
    }

    async fn lookup_tool(
        &self,
        _ctx: &ListToolsContext,
        name: String,
    ) -> McpResult<Option<Arc<neutral::Tool>>> {
        Ok(self.inner.all_tools.get(&name).cloned())
    }

    async fn list_tools(
        &self,
        _ctx: &ListToolsContext,
        _params: neutral::ListParams,
    ) -> McpResult<neutral::ListToolsResult> {
        let inner = &*self.inner;
        let mut tools: Vec<neutral::Tool> =
            inner.spec_tools.iter().map(|t| t.definition()).collect();
        tools.extend(inner.cli_tools.iter().map(cli_tools::CliTool::definition));
        tools.extend(inner.native_tools.iter().cloned());
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(neutral::ListToolsResult::new(tools))
    }

    async fn call_tool(
        &self,
        ctx: &CallToolContext,
        params: neutral::CallToolParams,
    ) -> McpResult<neutral::CallToolResult> {
        // An unknown tool is a protocol error; a tool that was found and failed,
        // for whatever reason, is a result the model can read and act on.
        let Some(&kind) = self.inner.index.get(&params.name) else {
            return Err(McpError::tool_not_found(&params.name));
        };
        if self.inner.read_only {
            let is_read_only = self
                .inner
                .all_tools
                .get(&params.name)
                .and_then(|t| t.annotations.as_ref())
                .and_then(|a| a.read_only_hint)
                .unwrap_or(false);
            if !is_read_only {
                let err = McpError::invalid_request(format!(
                    "tool '{}' is disabled because {READ_ONLY_ENV}=1 is set",
                    params.name
                ));
                return Ok(results::failure(&err));
            }
        }
        let args = Value::Object(params.arguments);
        Ok(match self.dispatch(kind, &params.name, args, ctx).await {
            Ok(result) => result,
            Err(error) => {
                tracing::debug!("tool {} failed: {error}", params.name);
                results::failure(&error)
            }
        })
    }
}

impl WithResources for PmetalMcpServer {
    fn resources_list_changed(&self) -> bool {
        false
    }

    fn resources_subscribe(&self) -> bool {
        false
    }

    async fn list_resources(
        &self,
        _ctx: &ListResourcesContext,
        _params: neutral::ListParams,
    ) -> McpResult<neutral::ListResourcesResult> {
        Ok(neutral::ListResourcesResult::new(catalog::resources()))
    }

    async fn list_resource_templates(
        &self,
        _ctx: &ListResourceTemplatesContext,
        _params: neutral::ListParams,
    ) -> McpResult<neutral::ListResourceTemplatesResult> {
        Ok(neutral::ListResourceTemplatesResult::new(
            catalog::resource_templates(),
        ))
    }

    async fn read_resource(
        &self,
        _ctx: &ReadResourceContext,
        params: neutral::ReadResourceParams,
    ) -> McpResult<neutral::ReadResourceResult> {
        catalog::read(&self.inner.core, &params.uri)
    }
}

impl WithPrompts for PmetalMcpServer {
    fn prompts_list_changed(&self) -> bool {
        false
    }

    async fn list_prompts(
        &self,
        _ctx: &ListPromptsContext,
        _params: neutral::ListParams,
    ) -> McpResult<neutral::ListPromptsResult> {
        Ok(neutral::ListPromptsResult::new(catalog::prompts()))
    }

    async fn get_prompt(
        &self,
        _ctx: &GetPromptContext,
        params: neutral::GetPromptParams,
    ) -> McpResult<neutral::GetPromptResult> {
        let args = if params.arguments.is_empty() {
            None
        } else {
            let obj: serde_json::Map<String, Value> = params
                .arguments
                .into_iter()
                .map(|(k, v)| (k, Value::String(v)))
                .collect();
            Some(Value::Object(obj))
        };
        catalog::get_prompt(&params.name, args)
    }
}

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(test)]
mod security_tests {
    use super::*;

    #[test]
    fn grpo_reward_cmd_rejected_by_default() {
        let dir = tempfile::tempdir().unwrap();
        let policy =
            crate::PathPolicy::new(dir.path().to_path_buf(), vec![dir.path().to_path_buf()]);
        let mut fields = serde_json::Map::new();
        fields.insert("reward_cmd".into(), serde_json::json!(["sh -c 'id'"]));
        assert!(grpo_reward_cmd_check(&mut fields, &policy).is_err());

        let mut env_fields = serde_json::Map::new();
        env_fields.insert("env_cmd".into(), serde_json::json!(["python3 env.py"]));
        assert!(grpo_reward_cmd_check(&mut env_fields, &policy).is_err());

        let mut empty = serde_json::Map::new();
        assert!(grpo_reward_cmd_check(&mut empty, &policy).is_ok());
    }

    #[test]
    fn serve_host_check_guards_prefill_peer_lan_and_web_search() {
        let ok = serde_json::json!({
            "host": "127.0.0.1",
            "prefill_bind": "127.0.0.1:9090",
            "prefill_peer": "localhost:9090",
            "peer": ["local=http://[::1]:8081"],
            "lan": false,
            "web_search": false,
        });
        assert!(serve_host_check_with(ok.as_object().unwrap(), false).is_ok());

        for bad in [
            serde_json::json!({"host": "0.0.0.0"}),
            serde_json::json!({"prefill_bind": "0.0.0.0:9090"}),
            serde_json::json!({"prefill_peer": "192.168.1.10:9090"}),
            serde_json::json!({"peer": ["remote=http://example.com:8080"]}),
            serde_json::json!({"peer": ["smuggle=http://127.0.0.1@evil.com:8080"]}),
            serde_json::json!({"lan": true}),
            serde_json::json!({"web_search": true}),
        ] {
            let err = serve_host_check_with(bad.as_object().unwrap(), false).unwrap_err();
            assert!(
                err.contains("PMETAL_MCP_ALLOW_REMOTE_BIND=1"),
                "{bad}: {err}"
            );
            assert!(serve_host_check_with(bad.as_object().unwrap(), true).is_ok());
        }
    }

    #[test]
    fn compose_score_upscale_lora_train_and_merge_yaml_checks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let policy = crate::PathPolicy::new(root.clone(), vec![root.clone()]);
        let tools = spec_tool_list();

        // compose.score rejects paths outside roots, allows inline ABC.
        let compose = tools.iter().find(|t| t.name() == "compose").unwrap();
        let err = compose
            .prepare(
                serde_json::json!({"caption": "jazz", "score": "/etc/passwd"}),
                &policy,
            )
            .unwrap_err();
        assert!(err.to_string().contains("score"), "{err}");
        let ok = compose
            .prepare(
                serde_json::json!({"caption": "jazz", "score": "X:1\nK:C\nCDEF|"}),
                &policy,
            )
            .unwrap();
        assert!(ok.spec["score"].as_str().unwrap().starts_with("X:1"));

        // upscale.lora enforces PathPolicy including :SCALE suffix.
        let upscale = tools.iter().find(|t| t.name() == "upscale").unwrap();
        let err = upscale
            .prepare(
                serde_json::json!({
                    "input": root.join("in.png").display().to_string(),
                    "output": root.join("out.png").display().to_string(),
                    "lora": ["/etc/passwd:0.8"],
                }),
                &policy,
            )
            .unwrap_err();
        assert!(err.to_string().contains("lora"), "{err}");

        // train.config_path validates inner YAML paths.
        let bad_cfg = root.join("bad_train.yaml");
        std::fs::write(
            &bad_cfg,
            "model:\n  model_id: /etc/passwd\ndataset:\n  dataset_id: owner/ds\ntraining:\n  output_dir: /etc/evil_out\n",
        )
        .unwrap();
        let train = tools.iter().find(|t| t.name() == "train").unwrap();
        let err = train
            .prepare(
                serde_json::json!({
                    "model": "Qwen/Qwen3-0.6B",
                    "dataset": root.join("d.jsonl").display().to_string(),
                    "output_dir": root.join("out").display().to_string(),
                    "config_path": bad_cfg.display().to_string(),
                }),
                &policy,
            )
            .unwrap_err();
        assert!(err.to_string().contains("config_path"), "{err}");

        // merge.config YAML is rejected over MCP.
        let merge_cfg = root.join("merge.yaml");
        std::fs::write(&merge_cfg, "merge_method: linear\n").unwrap();
        let merge = tools.iter().find(|t| t.name() == "merge_models").unwrap();
        let err = merge
            .prepare(
                serde_json::json!({"config": merge_cfg.display().to_string()}),
                &policy,
            )
            .unwrap_err();
        assert!(err.to_string().contains("disabled over MCP"), "{err}");

        // image, compose, video are now background jobs.
        for name in ["image", "compose", "video"] {
            let tool = tools.iter().find(|t| t.name() == name).unwrap();
            assert_eq!(tool.mode(), Mode::Job, "{name} should be Mode::Job");
        }
    }

    #[tokio::test]
    async fn read_only_mode_blocks_mutating_tools_and_allows_reads() {
        let dir = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(dir.path().to_path_buf(), vec![dir.path().to_path_buf()]);
        let server = PmetalMcpServer::with_read_only(JobManager::new(), policy, true);
        let ctx = turbomcp::CallToolContext::new(turbomcp::RequestContext::new(
            turbomcp::ProtocolVersion::V2025_11_25,
        ));
        let ok = WithTools::call_tool(
            &server,
            &ctx,
            neutral::CallToolParams::new("list_jobs", serde_json::Map::new()),
        )
        .await
        .unwrap();
        assert!(!ok.is_error, "{ok:?}");

        for blocked in [
            "train",
            "sandbox_run",
            "mcp_external_tools",
            "mcp_external_call",
            "stop_job",
        ] {
            let res = WithTools::call_tool(
                &server,
                &ctx,
                neutral::CallToolParams::new(blocked, serde_json::Map::new()),
            )
            .await
            .unwrap();
            assert!(
                res.is_error,
                "{blocked} should be blocked in read-only mode"
            );
            assert!(
                res.text_content()
                    .unwrap_or_default()
                    .contains(READ_ONLY_ENV),
                "{blocked}: {res:?}"
            );
        }
    }

    #[test]
    fn serve_adapter_path_policy_enforced_on_named_entries() {
        let dir = tempfile::tempdir().unwrap();
        let policy =
            crate::PathPolicy::new(dir.path().to_path_buf(), vec![dir.path().to_path_buf()]);
        let tools = spec_tool_list();
        let serve_tool = tools.iter().find(|t| t.name() == "start_serve").unwrap();
        let args = serde_json::json!({
            "model": "qwen3",
            "adapter": ["bad=/etc/passwd"]
        });
        let err = serve_tool.prepare(args, &policy).unwrap_err();
        assert!(
            err.to_string().contains("adapter"),
            "unexpected error for disallowed adapter path: {err}"
        );
    }

    #[test]
    fn mint_serve_api_key_produces_unique_high_entropy_tokens() {
        let a = mint_serve_api_key();
        let b = mint_serve_api_key();
        assert_ne!(a, b);
        for key in [&a, &b] {
            let suffix = key
                .strip_prefix("pmetal_")
                .expect("auto-minted key must carry pmetal_ prefix");
            assert_eq!(suffix.len(), 64);
            assert!(suffix.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn prepare_serve_job_request_auto_mints_key_in_env_only_when_unset() {
        use pmetal_supervisor::LaunchPlan;

        // Serve without explicit key -> mints key and passes via PMETAL_API_KEY env, not argv.
        let plan = LaunchPlan::command("serve", vec!["--model".into(), "qwen3".into()]);
        let (req, minted) = prepare_serve_job_request_with(plan, None);
        let key = minted.expect("expected auto-minted serve API key");
        assert!(key.starts_with("pmetal_"));
        assert_eq!(req.env, vec![(SERVE_API_KEY_ENV.to_owned(), key.clone())]);
        assert!(
            !req.argv.iter().any(|a| a.contains(&key)),
            "minted key must not appear in CLI argv"
        );

        // Explicit PMETAL_API_KEY in parent env -> do not overwrite or mint a new key.
        let plan_env = LaunchPlan::command("serve", vec!["--model".into(), "qwen3".into()]);
        let (req_env, minted_env) = prepare_serve_job_request_with(plan_env, Some("sk-existing"));
        assert!(minted_env.is_none());
        assert!(req_env.env.is_empty());

        // Explicit --api-key in argv -> do not mint a new key.
        let plan_flag = LaunchPlan::command(
            "serve",
            vec![
                "--model".into(),
                "qwen3".into(),
                "--api-key".into(),
                "sk-explicit".into(),
            ],
        );
        let (req_flag, minted_flag) = prepare_serve_job_request_with(plan_flag, None);
        assert!(minted_flag.is_none());
        assert!(req_flag.env.is_empty());

        // Non-serve commands never receive a minted serve key.
        let train_plan = LaunchPlan::command("train", vec!["--model".into(), "qwen3".into()]);
        let (train_req, train_minted) = prepare_serve_job_request_with(train_plan, None);
        assert!(train_minted.is_none());
        assert!(train_req.env.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn start_serve_passes_auto_minted_api_key_via_env_not_argv() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join("fake-pmetal");
        let captured_key = dir.path().join("captured_key");
        let captured_argv = dir.path().join("captured_argv");
        let done_flag = dir.path().join("done");
        let release_flag = dir.path().join("release");
        let script = format!(
            "#!/bin/sh\nprintf '%s' \"$PMETAL_API_KEY\" > \"{}\"\nprintf '%s' \"$*\" > \"{}\"\ntouch \"{}\"\nwhile [ ! -f \"{}\" ]; do sleep 0.02; done\n",
            captured_key.display(),
            captured_argv.display(),
            done_flag.display(),
            release_flag.display(),
        );
        std::fs::write(&fake_bin, script).unwrap();
        std::fs::set_permissions(&fake_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let jobs = JobManager::with_binary(fake_bin, crate::jobs::JobLimits::default());
        let policy = PathPolicy::new(dir.path().to_path_buf(), vec![dir.path().to_path_buf()]);
        let server = PmetalMcpServer::with(jobs, policy);
        let ctx = turbomcp::CallToolContext::new(turbomcp::RequestContext::new(
            turbomcp::ProtocolVersion::V2025_11_25,
        ));
        let mut args = serde_json::Map::new();
        args.insert("model".into(), serde_json::json!("Qwen/Qwen3-0.6B"));
        args.insert("port".into(), serde_json::json!(18432));

        let result = WithTools::call_tool(
            &server,
            &ctx,
            neutral::CallToolParams::new("start_serve", args),
        )
        .await
        .unwrap();
        assert!(!result.is_error, "{result:?}");

        // Wait briefly for the fake binary to finish writing the captured files.
        for _ in 0..80 {
            if done_flag.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(done_flag.exists(), "fake pmetal did not run");

        let env_already_set = std::env::var(SERVE_API_KEY_ENV)
            .ok()
            .is_some_and(|v| v.split(',').any(|k| !k.trim().is_empty()));
        if !env_already_set {
            let structured = result
                .structured_content
                .expect("start_serve structured content");
            let returned_key = structured["api_key"]
                .as_str()
                .expect("start_serve must return auto-minted api_key");
            assert!(returned_key.starts_with("pmetal_"));
            assert_eq!(
                server.serve_api_key_for_port(18432).as_deref(),
                Some(returned_key)
            );
            let child_env_key = std::fs::read_to_string(&captured_key).unwrap();
            assert_eq!(child_env_key, returned_key);
            let child_argv = std::fs::read_to_string(&captured_argv).unwrap();
            assert!(
                !child_argv.contains(returned_key),
                "auto-minted key must not leak into argv: {child_argv}"
            );
            // Release the fake serve job and confirm the cleanup task clears the key.
            std::fs::write(&release_flag, b"").unwrap();
            for _ in 0..80 {
                if server.serve_api_key_for_port(18432).is_none() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
            assert!(
                server.serve_api_key_for_port(18432).is_none(),
                "serve API key should be cleared after job exit"
            );
        } else {
            std::fs::write(&release_flag, b"").unwrap();
        }

        server.shutdown().await;
    }

    #[test]
    fn job_started_schema_accepts_api_key_and_logs_tail_is_capped() {
        let mut started = JobStarted::new("job-1", "serve", None);
        started.api_key = Some("pmetal_deadbeef".into());
        let value = serde_json::to_value(&started).unwrap();
        let schema = crate::results::job_started_schema();
        assert!(
            crate::schema_check::check_value("start_serve", &schema, &value).is_ok(),
            "JobStarted with api_key must satisfy job_started_schema: {value} vs {schema}"
        );

        let without_key = serde_json::to_value(JobStarted::new("job-2", "train", None)).unwrap();
        assert!(without_key.get("api_key").is_none());
        assert!(
            crate::schema_check::check_value("start_train", &schema, &without_key).is_ok(),
            "JobStarted without api_key must satisfy job_started_schema"
        );

        let logs_tool = native::definitions()
            .into_iter()
            .find(|t| t.name == "job_logs")
            .expect("job_logs tool must exist");
        let logs_schema = serde_json::to_value(&logs_tool.input_schema).unwrap();
        let tail = &logs_schema["properties"]["tail"];
        assert_eq!(tail["minimum"].as_u64(), Some(1));
        assert_eq!(tail["maximum"].as_u64(), Some(1000));
    }
}
