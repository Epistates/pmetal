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
PMetal trains, runs and manages language models on this Mac (Apple Silicon).

Start with device_info and model_fit to see what fits. Long work (train, pretrain, distill, grpo, \
rlkd, preference, embed_train, train_diffusion, train_draft, train_mtp, train_tts, train_asr, quantize, imatrix, fuse_lora, \
merge_models, pack_experts, tokenize, dflash, start_serve) runs as a background job: the tool \
returns a job_id at once. Follow it with job_status (state, step, loss), job_logs (output; pass \
`since` for only what is new) and stop_job. Steer a running training job with job_set_lr, \
job_reduce_lr, job_reset_lr, job_save_checkpoint and job_graceful_stop. When it finishes, \
inspect_output shows what it wrote.\n\n\
generate, speak, upscale, transcribe, vocode, eval_perplexity, bench_train, bench_gen, bench_corpus, decide and chat run to \
completion and return the result. The dataset_* tools prepare training data.\n\n\
Every tool's parameters are those of the matching `pmetal` command, with the same defaults: \
leave a parameter out to get the CLI's default. Paths must lie under the server's working \
directory, the temporary directory, the model cache, or a directory listed in PMETAL_MCP_ROOTS.";

/// Environment variable carrying the server API key for `pmetal serve`.
const SERVE_API_KEY_ENV: &str = "PMETAL_API_KEY";

/// Everything the server shares across requests.
struct Inner {
    core: Core,
    spec_tools: Vec<Box<dyn SpecTool>>,
    cli_tools: &'static [cli_tools::CliTool],
    native_tools: Vec<neutral::Tool>,
    all_tools: HashMap<String, Arc<neutral::Tool>>,
    /// Tool name → where it is defined, for dispatch.
    index: HashMap<String, Kind>,
    /// Auto-minted API keys passed via `PMETAL_API_KEY` to `start_serve` jobs,
    /// keyed by the configured listen port.
    serve_api_keys: std::sync::Mutex<HashMap<u16, String>>,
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

/// A server may bind only to this machine unless `PMETAL_MCP_ALLOW_REMOTE_BIND`
/// is set: the inference server it starts has no authentication.
fn serve_host_check(fields: &serde_json::Map<String, Value>) -> Result<(), String> {
    let host = fields
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1");
    let loopback = host == "localhost"
        || host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    let allowed = std::env::var("PMETAL_MCP_ALLOW_REMOTE_BIND").is_ok_and(|v| v == "1");
    if loopback || allowed {
        Ok(())
    } else {
        Err(format!(
            "host: {host} would expose an unauthenticated inference server to the network. \
             Use 127.0.0.1, or set PMETAL_MCP_ALLOW_REMOTE_BIND=1 in the server's environment"
        ))
    }
}

/// External reward and environment commands execute arbitrary processes on the host.
/// Refuse them over MCP unless `PMETAL_MCP_ALLOW_REWARD_CMD=1` is explicitly set.
fn grpo_reward_cmd_check(fields: &serde_json::Map<String, Value>) -> Result<(), String> {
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
            .paths(&["config_path"]),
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
            JOB, Hints::OVERWRITE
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
            "Generate or edit images (PNG/JPEG/WebP) with FLUX.1-schnell or FLUX.1-dev on Metal (pmetal image), supporting img2img editing, GGUF transformers, LoRA adapters, and q4/q8/mxfp4/nvfp4 quantization. Blocks until done.",
            NOW, Hints::OVERWRITE,
            docs: &[], paths: &["input", "transformer_gguf", "lora"], check: None
        ),
        spec_tool!(
            UpscaleSpec, "upscale",
            "Upscale and enhance an image, animated GIF, video file (MP4/MOV/MKV/WebM/AVI via ffmpeg), or directory of media files with Kandinsky ImageSR 2.0 on Metal (pmetal upscale), supporting recursive multi-pass scaling, quantization, LoRA adapters, GGUF transformers, RGBA/audio preservation, and color-fix post-processing. Blocks until done.",
            NOW, Hints::OVERWRITE
        ),
        spec_tool!(
            ComposeSpec, "compose",
            "Compose 48 kHz stereo music from text captions, lyrics, and optional ABC notation with ACE-Music-V1-Flash on Metal (pmetal compose). Supports looped Qwen3.5 LM planning, DSpark speculative decoding, bidirectional GDN DiT (midpoint/ab3/euler), streaming windows or full-song synthesis, and low-memory staged mode. Blocks until done.",
            NOW, Hints::OVERWRITE
        ),
        spec_tool!(
            VideoSpec, "video",
            "Generate video clips (.mp4/.mov/.mkv/.webm or .gif) from text prompts and optional first/last conditioning frames with Wan2.2 / Wan2.1 pipelines on Metal (pmetal video). Supports TI2V-5B dense, T2V-A14B / I2V-A14B dual-expert MoE, quantized UMT5/DiT, UniPC/Euler flow schedulers, and staged low-memory execution. Blocks until done.",
            NOW, Hints::OVERWRITE,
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
        Self::with(JobManager::new(), PathPolicy::from_env())
    }

    /// A server whose jobs run under `jobs` and whose paths are checked by
    /// `policy`.
    pub fn with(jobs: JobManager, policy: PathPolicy) -> Self {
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
                serve_api_keys: std::sync::Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Retrieve the auto-minted API key (if any) assigned when `start_serve`
    /// launched a local server on `port`.
    pub fn serve_api_key_for_port(&self, port: u16) -> Option<String> {
        self.inner
            .serve_api_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&port)
            .cloned()
    }

    /// Stop the jobs still running.
    pub async fn shutdown(&self) {
        self.inner.core.jobs.shutdown().await;
    }

    /// The policy for one request: the server's own, plus the directories the
    /// client lists as its roots (MCP `roots/list`), when it has any. A client
    /// that does not support roots, or does not answer in a couple of seconds,
    /// adds none.
    async fn policy_for(&self, ctx: &CallToolContext) -> PathPolicy {
        let base = &self.inner.core.policy;
        // On 2026-07-28 `roots/list` is deprecated and `ClientHandle::list_roots`
        // raises an MRTR abort; only query inline on earlier stateful revisions.
        if ctx.base.protocol_version == turbomcp::ProtocolVersion::V2026_07_28 {
            return base.clone();
        }
        let roots = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            ctx.client.list_roots("roots"),
        )
        .await;
        match roots {
            Ok(Ok(result)) => base.with_extra_roots(
                result
                    .roots
                    .iter()
                    .filter_map(|root| policy::root_uri_to_path(&root.uri)),
            ),
            _ => base.clone(),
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
                            .and_then(|p| u16::try_from(p).ok());
                        let env_api_key = std::env::var(SERVE_API_KEY_ENV).ok();
                        let (request, minted_api_key) =
                            prepare_serve_job_request_with(plan, env_api_key.as_deref());
                        let id = inner.core.jobs.spawn(request).await?;
                        let mut started = JobStarted::new(&id, &subcommand, output);
                        if let Some(ref key) = minted_api_key {
                            if let Some(port) = port {
                                inner
                                    .serve_api_keys
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .insert(port, key.clone());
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
        result = server.clone().into_server().serve(stdio()) => result.map_err(|e| e.to_string()),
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
        let mut fields = serde_json::Map::new();
        fields.insert("reward_cmd".into(), serde_json::json!(["sh -c 'id'"]));
        assert!(grpo_reward_cmd_check(&fields).is_err());

        let mut env_fields = serde_json::Map::new();
        env_fields.insert("env_cmd".into(), serde_json::json!(["python3 env.py"]));
        assert!(grpo_reward_cmd_check(&env_fields).is_err());

        let empty = serde_json::Map::new();
        assert!(grpo_reward_cmd_check(&empty).is_ok());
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
        let script = format!(
            "#!/bin/sh\nprintf '%s' \"$PMETAL_API_KEY\" > \"{}\"\nprintf '%s' \"$*\" > \"{}\"\ntouch \"{}\"\n",
            captured_key.display(),
            captured_argv.display(),
            done_flag.display(),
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
