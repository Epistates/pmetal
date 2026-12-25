//! The jobs the app can start, and how a form's text becomes a command.
//!
//! Each job is a `pmetal-core` spec. A form sends the text entered for the
//! spec's fields; [`spec_from_text`] builds the spec the command line would
//! build from the same values, the spec's own `normalize` checks it, and
//! `to_argv` writes the command. This module adds only what the app decides:
//! where the job writes and whether a path is one it may write to. The command
//! itself, with the files the job is asked to write and the supervisor follows
//! for progress, is the supervisor's `LaunchPlan`, the same one every surface
//! starts its jobs from.

use std::collections::{BTreeMap, HashSet};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::OnceLock;

use pmetal::core::jobs::{
    BenchCorpusSpec, BenchGdnSpec, BenchGenSpec, BenchSpec, BenchWorkloadSpec, ClusterUpSpec,
    ComposeSpec, DecideSpec, DflashSpec, DistillSpec, EmbedTrainSpec, EvalSpec, FuseSpec, GrpoSpec,
    ImageSpec, ImatrixSpec, MergeSpec, OllamaModelfileSpec, PackExpertsSpec, PreferenceSpec,
    PretrainSpec, QuantizeSpec, RlkdSpec, ServeSpec, SpeakSpec, Spec, TokenizeSpec, TrainAsrSpec,
    TrainDiffusionSpec, TrainDraftSpec, TrainMtpSpec, TrainSpec, TrainTtsSpec, TranscribeSpec,
    UploadSpec, UpscaleSpec, VerifySpec, VideoSpec, VocodeSpec,
};
use pmetal::core::{FieldKind, JobFields, default_text, spec_from_text};
use pmetal_supervisor::{LaunchOptions, LaunchPlan};
use serde::Serialize;
use serde_json::{Map, Value};

use super::form::{FormInfo, form_of};
use crate::paths;

/// Something wrong with one field of a form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FieldIssue {
    /// The field's name, or empty for a problem with the form as a whole.
    pub field: String,
    pub message: String,
}

impl FieldIssue {
    pub fn new(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
        }
    }
}

/// What the app decides about where and when a job runs.
pub struct LaunchContext {
    /// Where relative and generated output locations go.
    pub output_root: PathBuf,
    /// For naming generated output locations.
    pub now: chrono::DateTime<chrono::Local>,
}

/// A command ready to hand to the supervisor.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    /// The command, where it writes and what the supervisor follows.
    pub plan: LaunchPlan,
    /// What to call the run: the model it works on.
    pub title: String,
    /// Two jobs with the same key would collide (a port both would bind).
    pub exclusive: Option<String>,
}

/// A kind of job.
pub trait Kind: Send + Sync {
    fn key(&self) -> &str;
    fn form(&self) -> FormInfo;
    /// Check `values` (the text entered for fields, by field name) and build
    /// the command.
    fn prepare(
        &self,
        values: &BTreeMap<String, String>,
        ctx: &LaunchContext,
    ) -> Result<Launch, Vec<FieldIssue>>;
}

struct SpecKind<S> {
    key: &'static str,
    label: &'static str,
    description: &'static str,
    /// A spec field whose value two running jobs must not share.
    exclusive: Option<&'static str>,
    _spec: PhantomData<fn() -> S>,
}

fn spec_kind<S: Spec>(
    key: &'static str,
    label: &'static str,
    description: &'static str,
) -> Box<dyn Kind> {
    Box::new(SpecKind::<S> {
        key,
        label,
        description,
        exclusive: None,
        _spec: PhantomData,
    })
}

fn exclusive_kind<S: Spec>(
    key: &'static str,
    label: &'static str,
    description: &'static str,
    field: &'static str,
) -> Box<dyn Kind> {
    Box::new(SpecKind::<S> {
        key,
        label,
        description,
        exclusive: Some(field),
        _spec: PhantomData,
    })
}

/// The name a run goes by: the first model the spec names.
fn title_of<S: JobFields>(json: &Map<String, Value>) -> String {
    S::field_descriptors()
        .iter()
        .filter(|d| matches!(d.kind, FieldKind::ModelPicker))
        .filter_map(|d| json.get(d.name)?.as_str())
        .map(str::trim)
        .find(|v| !v.is_empty())
        .unwrap_or_default()
        .to_string()
}

/// The last part of a model reference, as a folder name.
fn short_name(title: &str) -> String {
    let last = title
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(title);
    let cleaned: String = last
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    cleaned.trim_matches(['-', '.']).to_string()
}

/// A new folder name under the output root: `<model>-<job>-<date>`, with a
/// number added if that is taken.
fn generated_output(ctx: &LaunchContext, key: &str, title: &str) -> PathBuf {
    let stamp = ctx.now.format("%Y%m%d-%H%M%S");
    let short = short_name(title);
    let base = if short.is_empty() {
        format!("{key}-{stamp}")
    } else {
        format!("{short}-{key}-{stamp}")
    };
    let mut candidate = ctx.output_root.join(&base);
    let mut n = 2;
    while candidate.exists() {
        candidate = ctx.output_root.join(format!("{base}-{n}"));
        n += 1;
    }
    candidate
}

fn generated_output_with_default(
    ctx: &LaunchContext,
    key: &str,
    title: &str,
    default_value: &str,
) -> PathBuf {
    let mut base = generated_output(ctx, key, title);
    if !default_value.ends_with('/')
        && let Some(ext) = std::path::Path::new(default_value)
            .extension()
            .and_then(|e| e.to_str())
        && matches!(
            ext.to_ascii_lowercase().as_str(),
            "wav"
                | "mp3"
                | "flac"
                | "mp4"
                | "mov"
                | "mkv"
                | "webm"
                | "gif"
                | "png"
                | "jpg"
                | "jpeg"
                | "webp"
                | "gguf"
                | "jsonl"
                | "json"
                | "bin"
                | "safetensors"
        )
    {
        base.set_extension(ext);
        let mut n = 2;
        while base.exists() {
            let stem = generated_output(ctx, key, title);
            let numbered = stem.with_file_name(format!(
                "{}-{n}.{ext}",
                stem.file_name().and_then(|s| s.to_str()).unwrap_or(key)
            ));
            base = numbered;
            n += 1;
        }
    }
    base
}

impl<S: Spec> Kind for SpecKind<S> {
    fn key(&self) -> &str {
        self.key
    }

    fn form(&self) -> FormInfo {
        let mut form = form_of::<S>(self.label, self.description);
        form.key = self.key.to_string();
        form
    }

    fn prepare(
        &self,
        values: &BTreeMap<String, String>,
        ctx: &LaunchContext,
    ) -> Result<Launch, Vec<FieldIssue>> {
        let descriptors = S::field_descriptors();

        // A name the spec does not have is a control the spec cannot drive.
        // It is refused, not dropped, so a form that is out of date says so.
        let known: HashSet<&str> = descriptors.iter().map(|d| d.name).collect();
        let unknown: Vec<FieldIssue> = values
            .keys()
            .filter(|name| !known.contains(name.as_str()))
            .map(|name| {
                FieldIssue::new(
                    name,
                    format!("'{name}' is not an option of `pmetal {}`", S::subcommand()),
                )
            })
            .collect();
        if !unknown.is_empty() {
            return Err(unknown);
        }

        let spec: S = spec_from_text(|d| values.get(d.name).cloned()).map_err(|errors| {
            errors
                .into_iter()
                .map(|e| FieldIssue::new(e.field, e.message))
                .collect::<Vec<_>>()
        })?;

        let mut json = match serde_json::to_value(&spec) {
            Ok(Value::Object(map)) => map,
            _ => {
                return Err(vec![FieldIssue::new(
                    "",
                    "the job's settings could not be read back (this is a bug in PMetal)",
                )]);
            }
        };
        let title = title_of::<S>(&json);
        let defaults = default_text::<S>();
        let default_of = |name: &str| {
            defaults
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, text)| text.as_str())
                .unwrap_or("")
        };
        let mut issues = Vec::new();

        // Where the job writes. Not typed, or still the command line's
        // placeholder: a new folder of its own. Typed: that place, if it is one
        // the app lets a job write to.
        let mut output: Option<PathBuf> = None;
        let mut output_field_name: &'static str = "output";
        if let Some(d) = descriptors.iter().find(|d| d.argv == Some("--output")) {
            output_field_name = d.name;
            let given = json
                .get(d.name)
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let default = default_of(d.name);
            let resolved = if given.is_empty() && default.is_empty() {
                if d.required {
                    Err("needs a location".to_string())
                } else {
                    Ok(None)
                }
            } else if given.is_empty() || given == default {
                Ok(Some(generated_output_with_default(
                    ctx, self.key, &title, default,
                )))
            } else {
                paths::resolve_output(&given, &ctx.output_root).map(Some)
            };
            match resolved {
                Ok(Some(path)) => {
                    json.insert(d.name.into(), Value::String(path.display().to_string()));
                    output = Some(path);
                }
                Ok(None) => {}
                Err(message) => issues.push(FieldIssue::new(d.name, message)),
            }
        }

        // Reject arbitrary shell/process execution via GRPO `reward_cmd` or
        // `env_cmd` from the webview so IPC stays within the Tauri capability
        // sandbox. `reward_cmd` serializes as a JSON array (`Vec<String>`) or
        // string; check both shapes so neither can bypass the guard.
        let has_reward_cmd = match json.get("reward_cmd") {
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(Value::Array(items)) => items
                .iter()
                .any(|v| v.as_str().is_some_and(|s| !s.trim().is_empty())),
            _ => false,
        };
        if has_reward_cmd {
            issues.push(FieldIssue::new(
                "reward_cmd",
                "External reward commands cannot be launched from the desktop GUI for sandbox \
                 safety; run `pmetal grpo --reward-cmd` from a terminal instead.",
            ));
        }
        if let Some(cmd) = json.get("env_cmd").and_then(Value::as_str)
            && !cmd.trim().is_empty()
        {
            issues.push(FieldIssue::new(
                "env_cmd",
                "External environment commands cannot be launched from the desktop GUI for \
                 sandbox safety; run `pmetal grpo --env-cmd` from a terminal instead.",
            ));
        }

        // Validate auxiliary write-target paths (`offline_cache`,
        // `save_quantized`, `prefix_cache_disk`) through the same output
        // sandbox checks.
        for aux_field in ["offline_cache", "save_quantized", "prefix_cache_disk"] {
            if let Some(given) = json.get(aux_field).and_then(Value::as_str)
                && !given.trim().is_empty()
            {
                match paths::resolve_output(given, &ctx.output_root) {
                    Ok(path) => {
                        json.insert(aux_field.into(), Value::String(path.display().to_string()));
                    }
                    Err(message) => issues.push(FieldIssue::new(aux_field, message)),
                }
            }
        }

        // The job must not write over, into or around something it reads.
        if let Some(out) = &output {
            for d in descriptors.iter().filter(|d| d.argv != Some("--output")) {
                if !matches!(
                    d.kind,
                    FieldKind::Path | FieldKind::ModelPicker | FieldKind::DatasetPicker
                ) {
                    continue;
                }
                let Some(text) = json.get(d.name).and_then(Value::as_str) else {
                    continue;
                };
                let input = pmetal::core::paths::expand_home(text.trim());
                // Only a full path can be a place on disk; "Qwen/Qwen3-0.6B" is
                // a Hub id, whatever the working directory holds.
                if input.is_absolute() && input.exists() && paths::overlaps(out, &input) {
                    issues.push(FieldIssue::new(
                        output_field_name,
                        format!(
                            "{} is {}. Choose a different output location, so the original is not overwritten.",
                            out.display(),
                            if input.starts_with(out) {
                                format!("a folder that contains the {}", d.label.to_lowercase())
                            } else {
                                format!("the {} or inside it", d.label.to_lowercase())
                            }
                        ),
                    ));
                }
            }
        }

        // The file the job logs its steps to, if it names one: relative to the
        // job's results, as the command reads it, and a place the app lets a job
        // write to. Left empty, it is beside the results (the plan's default).
        if let Some(name) = S::LOG_METRICS_FIELD {
            let given = json
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if !given.is_empty() {
                let placed = match &output {
                    Some(out) => pmetal::core::paths::resolve_in(out, &given),
                    None => PathBuf::from(&given),
                };
                match paths::resolve_output(&placed.display().to_string(), &ctx.output_root) {
                    Ok(path) => {
                        json.insert(name.into(), Value::String(path.display().to_string()));
                    }
                    Err(message) => issues.push(FieldIssue::new(name, message)),
                }
            }
        }

        if !issues.is_empty() {
            return Err(issues);
        }

        let mut spec: S = serde_json::from_value(Value::Object(json.clone())).map_err(|e| {
            vec![FieldIssue::new(
                "",
                format!("the job's settings are not valid: {e}"),
            )]
        })?;
        spec.normalize_spec().map_err(|errors| {
            errors
                .into_iter()
                .map(|e| FieldIssue::new(e.field, e.message))
                .collect::<Vec<_>>()
        })?;

        let plan = LaunchPlan::for_spec(&spec, &LaunchOptions::default())
            .map_err(|e| vec![FieldIssue::new("", e.to_string())])?;

        let exclusive = self.exclusive.and_then(|field| {
            let value = json.get(field)?;
            Some(format!(
                "{field}:{}",
                value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_string)
            ))
        });

        Ok(Launch {
            plan,
            title,
            exclusive,
        })
    }
}

/// Every job the app can start, in the order its forms are listed.
pub fn all() -> &'static [Box<dyn Kind>] {
    static KINDS: OnceLock<Vec<Box<dyn Kind>>> = OnceLock::new();
    KINDS.get_or_init(|| {
        vec![
            spec_kind::<TrainSpec>(
                "train",
                "Fine-tune",
                "LoRA, QLoRA or full-parameter fine-tuning on the GPU or Neural Engine",
            ),
            spec_kind::<DistillSpec>(
                "distill",
                "Distillation",
                "Train a small student model to match a larger teacher",
            ),
            spec_kind::<GrpoSpec>(
                "grpo",
                "GRPO",
                "Reinforcement learning with group-relative rewards",
            ),
            spec_kind::<RlkdSpec>(
                "rlkd",
                "RLKD",
                "Reinforcement learning with a teacher's distillation signal",
            ),
            spec_kind::<PreferenceSpec>(
                "preference",
                "Preference tuning",
                "DPO, IPO, hinge, SimPO, ORPO and KTO on preference data",
            ),
            spec_kind::<EmbedTrainSpec>(
                "embed_train",
                "Embedding training",
                "Contrastive training of a sentence-embedding model",
            ),
            spec_kind::<PretrainSpec>(
                "pretrain",
                "Pretraining",
                "Train a model from scratch on tokenized shards",
            ),
            spec_kind::<TrainMtpSpec>(
                "train_mtp",
                "MTP predictor",
                "Train a multi-token-prediction head or assistant",
            ),
            spec_kind::<TrainDraftSpec>(
                "train_draft",
                "DFlash draft",
                "Train a block-diffusion draft model for speculative decoding",
            ),
            spec_kind::<TrainDiffusionSpec>(
                "train_diffusion",
                "Diffusion LoRA",
                "Fine-tune a block-diffusion language model with LoRA",
            ),
            spec_kind::<DflashSpec>(
                "dflash",
                "DFlash decoding",
                "Generate with block-diffusion speculative decoding",
            ),
            exclusive_kind::<ServeSpec>(
                "serve",
                "Serve",
                "An OpenAI-compatible HTTP server for a model",
                "port",
            ),
            spec_kind::<BenchSpec>("bench", "Benchmark", "Measure training throughput"),
            spec_kind::<BenchWorkloadSpec>(
                "bench_workload",
                "Workload benchmark",
                "Inference and a short LoRA training run on a real model and dataset",
            ),
            spec_kind::<EvalSpec>("eval", "Evaluate", "Perplexity of a model on a dataset"),
            spec_kind::<MergeSpec>("merge", "Merge models", "Combine the weights of two models"),
            spec_kind::<FuseSpec>(
                "fuse",
                "Fuse adapter",
                "Fold a LoRA adapter into its base model's weights",
            ),
            spec_kind::<QuantizeSpec>(
                "quantize",
                "Quantize",
                "Convert a model to GGUF or MLX quantized weights",
            ),
            spec_kind::<ImatrixSpec>(
                "imatrix",
                "Importance matrix",
                "Measure which weights a model's activations lean on, to guide quantization",
            ),
            spec_kind::<PackExpertsSpec>(
                "pack_experts",
                "Pack experts",
                "Pack a mixture-of-experts model's routed experts into one file",
            ),
            spec_kind::<TokenizeSpec>("tokenize", "Tokenize", "Tokenize text into training shards"),
            spec_kind::<VocodeSpec>(
                "vocode",
                "Vocode",
                "Synthesize audio from a mel spectrogram",
            ),
            spec_kind::<SpeakSpec>("speak", "Speak", "Speak a line with a text-to-speech model"),
            spec_kind::<TranscribeSpec>(
                "transcribe",
                "Transcribe",
                "Transcribe a recording, optionally timing each word",
            ),
            spec_kind::<UpscaleSpec>(
                "upscale",
                "Upscale",
                "Super-resolve and enhance images with Kandinsky ImageSR 2.0",
            ),
            spec_kind::<ImageSpec>(
                "image",
                "Image generation",
                "Generate or edit images (PNG/JPEG/WebP) with FLUX.1 on Metal",
            ),
            spec_kind::<ComposeSpec>(
                "compose",
                "Compose",
                "Compose 48 kHz stereo music from captions and lyrics with ACE-Music-V1-Flash",
            ),
            spec_kind::<VideoSpec>(
                "video",
                "Video",
                "Generate video clips from text and images with Wan2.2 / Wan2.1 on Metal",
            ),
            spec_kind::<TrainTtsSpec>(
                "train_tts",
                "Voice",
                "Fine-tune a text-to-speech model on one speaker's recordings",
            ),
            spec_kind::<TrainAsrSpec>(
                "train_asr",
                "Transcription",
                "Fine-tune a speech-to-text model on recordings and their transcripts",
            ),
            spec_kind::<DecideSpec>("decide", "Decide", "Typed decisions from a decision model"),
            spec_kind::<OllamaModelfileSpec>(
                "ollama_modelfile",
                "Ollama Modelfile",
                "Write a Modelfile to register a model with Ollama",
            ),
            spec_kind::<BenchCorpusSpec>(
                "bench_corpus",
                "Kernel Benchmark Corpus",
                "Run structured Metal / MLX kernel benchmarks calibrated for this Apple Silicon GPU tier",
            ),
            spec_kind::<BenchGenSpec>(
                "bench_gen",
                "Generation Profiler",
                "Profile token-by-token generation timing and bandwidth utilization",
            ),
            spec_kind::<BenchGdnSpec>(
                "bench_gdn",
                "GDN Layer Benchmark",
                "Benchmark Qwen3.5 / Qwen3Next Gated DeltaNet backends on model layer shapes",
            ),
            spec_kind::<VerifySpec>(
                "verify",
                "Verify Checkpoint",
                "Verify that a local or cached model directory has complete, readable weights and config",
            ),
            spec_kind::<UploadSpec>(
                "upload",
                "Upload to Hub",
                "Publish a fused model, LoRA adapter, or quantized export directory to Hugging Face Hub",
            ),
            spec_kind::<ClusterUpSpec>(
                "cluster_up",
                "Cluster Node (Up)",
                "Join the distributed cluster over Thunderbolt 5 RDMA / mDNS and wait for peers",
            ),
        ]
    })
}

/// The job whose key is `key`.
pub fn find(key: &str) -> Option<&'static dyn Kind> {
    all().iter().find(|k| k.key() == key).map(Box::as_ref)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal::core::JobKind;

    fn ctx(root: &std::path::Path) -> LaunchContext {
        LaunchContext {
            output_root: root.to_path_buf(),
            now: chrono::TimeZone::with_ymd_and_hms(&chrono::Local, 2026, 3, 18, 21, 45, 7)
                .unwrap(),
        }
    }

    fn values(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn arg_after<'a>(argv: &'a [String], flag: &str) -> Option<&'a str> {
        let at = argv.iter().position(|a| a == flag)?;
        argv.get(at + 1).map(String::as_str)
    }

    #[test]
    fn every_spec_has_exactly_one_job_under_its_own_key() {
        let keys: Vec<&str> = all().iter().map(|k| k.key()).collect();
        let unique: HashSet<&str> = keys.iter().copied().collect();
        assert_eq!(keys.len(), unique.len(), "{keys:?}");

        // A spec added to pmetal-core without a job here is a form the app
        // cannot show: say so.
        for kind in [
            JobKind::Train,
            JobKind::TrainMtp,
            JobKind::TrainDraft,
            JobKind::TrainDiffusion,
            JobKind::Distill,
            JobKind::Grpo,
            JobKind::Rlkd,
            JobKind::Preference,
            JobKind::EmbedTrain,
            JobKind::Pretrain,
            JobKind::Serve,
            JobKind::Decide,
            JobKind::Bench,
            JobKind::BenchWorkload,
            JobKind::BenchCorpus,
            JobKind::BenchGen,
            JobKind::BenchGdn,
            JobKind::Eval,
            JobKind::Quantize,
            JobKind::Imatrix,
            JobKind::Merge,
            JobKind::Fuse,
            JobKind::Dflash,
            JobKind::PackExperts,
            JobKind::Tokenize,
            JobKind::Verify,
            JobKind::Upload,
            JobKind::OllamaModelfile,
            JobKind::ClusterUp,
            JobKind::Vocode,
            JobKind::Speak,
            JobKind::Transcribe,
            JobKind::Image,
            JobKind::Upscale,
            JobKind::Compose,
            JobKind::Video,
            JobKind::TrainTts,
            JobKind::TrainAsr,
        ] {
            let key = serde_json::to_value(kind).unwrap();
            assert!(
                keys.contains(&key.as_str().unwrap()),
                "no job for the {key} spec"
            );
        }
    }

    #[test]
    fn the_app_asks_for_an_event_log_where_the_spec_says_its_command_writes_one() {
        // The same table the command line, the terminal UI and the MCP server
        // are held to: the spec states it (`REPORTS_EVENTS`).
        fn writes<S: Spec>() -> (&'static str, bool) {
            (S::subcommand(), S::REPORTS_EVENTS)
        }
        let table = [
            writes::<TrainSpec>(),
            writes::<DistillSpec>(),
            writes::<GrpoSpec>(),
            writes::<RlkdSpec>(),
            writes::<PreferenceSpec>(),
            writes::<EmbedTrainSpec>(),
            writes::<PretrainSpec>(),
            writes::<TrainMtpSpec>(),
            writes::<TrainDraftSpec>(),
            writes::<TrainDiffusionSpec>(),
            writes::<DflashSpec>(),
            writes::<ServeSpec>(),
            writes::<BenchSpec>(),
            writes::<EvalSpec>(),
            writes::<MergeSpec>(),
            writes::<FuseSpec>(),
            writes::<ImatrixSpec>(),
            writes::<QuantizeSpec>(),
            writes::<PackExpertsSpec>(),
            writes::<TokenizeSpec>(),
            writes::<VocodeSpec>(),
            writes::<SpeakSpec>(),
            writes::<TranscribeSpec>(),
            writes::<UpscaleSpec>(),
            writes::<ImageSpec>(),
            writes::<ComposeSpec>(),
            writes::<VideoSpec>(),
            writes::<TrainTtsSpec>(),
            writes::<TrainAsrSpec>(),
            writes::<DecideSpec>(),
            writes::<BenchWorkloadSpec>(),
            writes::<OllamaModelfileSpec>(),
            writes::<BenchCorpusSpec>(),
            writes::<BenchGenSpec>(),
            writes::<BenchGdnSpec>(),
            writes::<VerifySpec>(),
            writes::<UploadSpec>(),
            writes::<ClusterUpSpec>(),
        ];
        let root = tempfile::tempdir().unwrap();
        let mut checked = 0;
        for kind in all() {
            let values: BTreeMap<String, String> = kind
                .form()
                .fields
                .iter()
                .filter(|f| f.required)
                .map(|f| (f.name.clone(), "owner/name".to_string()))
                .collect();
            let Ok(launch) = kind.prepare(&values, &ctx(root.path())) else {
                continue;
            };
            let Some((_, writes_events)) = table
                .iter()
                .find(|(subcommand, _)| *subcommand == launch.plan.subcommand)
            else {
                panic!(
                    "subcommand '{}' (job '{}') is missing from the REPORTS_EVENTS table",
                    launch.plan.subcommand,
                    kind.key()
                );
            };
            assert_eq!(
                launch.plan.events_file.is_some(),
                *writes_events,
                "{}",
                kind.key()
            );
            checked += 1;
        }
        assert!(checked >= 15, "only {checked} jobs were checked");
    }

    #[test]
    fn a_form_is_listed_under_the_key_a_job_is_started_by() {
        for kind in all() {
            assert_eq!(kind.form().key, kind.key());
        }
    }

    #[test]
    fn a_training_form_becomes_the_command_the_cli_would_run() {
        let root = tempfile::tempdir().unwrap();
        let launch = find("train")
            .unwrap()
            .prepare(
                &values(&[
                    ("model", "Qwen/Qwen3-0.6B"),
                    ("dataset", "/data/train.jsonl"),
                    ("epochs", "2"),
                    ("lora_r", "8"),
                ]),
                &ctx(root.path()),
            )
            .unwrap();

        assert_eq!(launch.plan.subcommand, "train");
        assert_eq!(
            arg_after(&launch.plan.argv, "--model"),
            Some("Qwen/Qwen3-0.6B")
        );
        assert_eq!(arg_after(&launch.plan.argv, "--epochs"), Some("2"));
        assert_eq!(arg_after(&launch.plan.argv, "--lora-r"), Some("8"));
        // Not entered, so not passed: the command's own default applies (and a
        // config file's value would, which a flag at the default's value would
        // have overridden).
        assert_eq!(arg_after(&launch.plan.argv, "--batch-size"), None);
        assert_eq!(arg_after(&launch.plan.argv, "--learning-rate"), None);
        // A folder of its own, named for the model, the job and the time.
        let out = launch.plan.output.unwrap();
        assert_eq!(out, root.path().join("Qwen3-0.6B-train-20260318-214507"));
        assert_eq!(
            arg_after(&launch.plan.argv, "--output"),
            Some(out.to_str().unwrap())
        );
        // Progress comes from the events file, and the steps are not counted twice.
        let events = launch.plan.events_file.unwrap();
        assert_eq!(events, out.join("events.jsonl"));
        assert_eq!(
            arg_after(&launch.plan.argv, "--log-events"),
            Some(events.to_str().unwrap())
        );
        assert!(launch.plan.metrics_file.is_none());
        assert_eq!(launch.title, "Qwen/Qwen3-0.6B");
    }

    #[test]
    fn a_name_the_spec_does_not_have_is_refused_not_dropped() {
        let root = tempfile::tempdir().unwrap();
        let issues = find("train")
            .unwrap()
            .prepare(
                &values(&[("model", "m"), ("dataset", "d"), ("load_in_4bit", "true")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].field, "load_in_4bit");
        assert!(issues[0].message.contains("pmetal train"));
    }

    #[test]
    fn problems_are_reported_against_the_field_that_has_them() {
        let root = tempfile::tempdir().unwrap();
        let issues = find("train")
            .unwrap()
            .prepare(
                &values(&[("model", ""), ("dataset", "d"), ("epochs", "many")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(issues.iter().any(|i| i.field == "epochs"), "{issues:?}");
    }

    #[test]
    fn an_output_that_climbs_out_or_names_a_system_folder_is_refused() {
        let root = tempfile::tempdir().unwrap();
        for bad in ["../elsewhere", "/System/Library/x", "/"] {
            let issues = find("train")
                .unwrap()
                .prepare(
                    &values(&[("model", "m"), ("dataset", "d"), ("output_dir", bad)]),
                    &ctx(root.path()),
                )
                .unwrap_err();
            assert!(
                issues.iter().any(|i| i.field == "output_dir"),
                "{bad}: {issues:?}"
            );
        }
    }

    #[test]
    fn a_relative_output_is_placed_under_the_output_root() {
        let root = tempfile::tempdir().unwrap();
        let launch = find("train")
            .unwrap()
            .prepare(
                &values(&[("model", "m"), ("dataset", "d"), ("output_dir", "my-run")]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(launch.plan.output.unwrap(), root.path().join("my-run"));
    }

    #[test]
    fn fusing_into_the_model_folder_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("base");
        std::fs::create_dir_all(&model).unwrap();
        let issues = find("fuse")
            .unwrap()
            .prepare(
                &values(&[
                    ("model", model.to_str().unwrap()),
                    ("lora", "/adapters/a"),
                    ("output", model.to_str().unwrap()),
                ]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(
            issues
                .iter()
                .any(|i| i.field == "output" && i.message.contains("overwritten")),
            "{issues:?}"
        );
        // A folder beside it is fine.
        assert!(
            find("fuse")
                .unwrap()
                .prepare(
                    &values(&[
                        ("model", model.to_str().unwrap()),
                        ("lora", "/adapters/a"),
                        ("output", root.path().join("fused").to_str().unwrap()),
                    ]),
                    &ctx(root.path()),
                )
                .is_ok()
        );
    }

    #[test]
    fn a_job_that_names_no_output_still_needs_one_when_the_spec_requires_it() {
        let root = tempfile::tempdir().unwrap();
        let issues = find("merge")
            .unwrap()
            .prepare(&values(&[]), &ctx(root.path()))
            .unwrap_err();
        assert!(issues.iter().any(|i| i.field == "output"), "{issues:?}");
    }

    #[test]
    fn a_server_is_exclusive_on_its_port() {
        let root = tempfile::tempdir().unwrap();
        let launch = find("serve")
            .unwrap()
            .prepare(
                &values(&[("model", "m"), ("port", "9001")]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(launch.exclusive.as_deref(), Some("port:9001"));
        assert!(launch.plan.output.is_none());
        assert!(launch.plan.events_file.is_none());
    }

    #[test]
    fn short_names_are_safe_folder_names() {
        assert_eq!(short_name("Qwen/Qwen3-0.6B"), "Qwen3-0.6B");
        assert_eq!(short_name("/models/my model/"), "my-model");
        assert_eq!(short_name("a b/../c d"), "c-d");
        assert_eq!(short_name(""), "");
    }

    #[test]
    fn grpo_shell_command_hooks_are_refused_in_gui_sandbox() {
        let root = tempfile::tempdir().unwrap();
        let issues = find("grpo")
            .unwrap()
            .prepare(
                &values(&[("model", "m"), ("dataset", "d"), ("reward_cmd", "echo ok")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(issues.iter().any(|i| i.field == "reward_cmd"), "{issues:?}");

        let issues = find("grpo")
            .unwrap()
            .prepare(
                &values(&[("model", "m"), ("dataset", "d"), ("env_cmd", "echo env")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(issues.iter().any(|i| i.field == "env_cmd"), "{issues:?}");
    }

    #[test]
    fn speech_forms_forward_epichord_to_the_supervised_cli() {
        let root = tempfile::tempdir().unwrap();
        for (key, model, field, input) in [
            ("speak", "hexgrad/Kokoro-82M", "text", "Hello"),
            (
                "transcribe",
                "CohereLabs/cohere-transcribe-2.0-nano",
                "input",
                "speech.wav",
            ),
        ] {
            let launch = find(key)
                .unwrap()
                .prepare(
                    &values(&[
                        ("model", model),
                        (field, input),
                        ("epichord", "true"),
                        (
                            "output",
                            if key == "speak" {
                                "voice.wav"
                            } else {
                                "words.txt"
                            },
                        ),
                    ]),
                    &ctx(root.path()),
                )
                .unwrap();
            assert!(launch.plan.argv.iter().any(|arg| arg == "--epichord"));
        }
    }

    #[test]
    fn default_file_outputs_preserve_their_extensions() {
        let root = tempfile::tempdir().unwrap();
        let speak = find("speak")
            .unwrap()
            .prepare(
                &values(&[
                    ("model", "hexgrad/Kokoro-82M"),
                    ("text", "Hello world"),
                    ("output", "speech.wav"),
                ]),
                &ctx(root.path()),
            )
            .unwrap();
        let out = speak.plan.output.unwrap();
        assert_eq!(out.extension().and_then(|e| e.to_str()), Some("wav"));

        let compose = find("compose")
            .unwrap()
            .prepare(&values(&[("caption", "calm synth")]), &ctx(root.path()))
            .unwrap();
        assert_eq!(
            compose
                .plan
                .output
                .unwrap()
                .extension()
                .and_then(|e| e.to_str()),
            Some("wav")
        );

        let video = find("video")
            .unwrap()
            .prepare(&values(&[("prompt", "ocean waves")]), &ctx(root.path()))
            .unwrap();
        assert_eq!(
            video
                .plan
                .output
                .unwrap()
                .extension()
                .and_then(|e| e.to_str()),
            Some("mp4")
        );

        let image = find("image")
            .unwrap()
            .prepare(&values(&[("prompt", "a lighthouse")]), &ctx(root.path()))
            .unwrap();
        assert_eq!(
            image
                .plan
                .output
                .unwrap()
                .extension()
                .and_then(|e| e.to_str()),
            Some("png")
        );

        let train = find("train")
            .unwrap()
            .prepare(
                &values(&[("model", "Qwen/Qwen3-8B"), ("dataset", "d.jsonl")]),
                &ctx(root.path()),
            )
            .unwrap();
        assert!(train.plan.output.unwrap().extension().is_none());
    }

    #[test]
    fn secondary_output_paths_cannot_escape_sandbox() {
        let root = tempfile::tempdir().unwrap();
        let issues = find("serve")
            .unwrap()
            .prepare(
                &values(&[("model", "m"), ("prefix_cache_disk", "../outside")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(
            issues.iter().any(|i| i.field == "prefix_cache_disk"),
            "{issues:?}"
        );
    }

    #[test]
    fn migrated_verb_and_positional_specs_build_expected_commands() {
        let root = tempfile::tempdir().unwrap();

        let ollama = find("ollama_modelfile")
            .unwrap()
            .prepare(
                &values(&[
                    ("base", "/models/m.gguf"),
                    ("temperature", "0.7"),
                    ("template", "qwen3"),
                ]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(ollama.plan.subcommand, "ollama");
        assert_eq!(
            &ollama.plan.argv[..3],
            ["modelfile", "--base", "/models/m.gguf"]
        );
        assert_eq!(arg_after(&ollama.plan.argv, "--temperature"), Some("0.7"));
        assert_eq!(arg_after(&ollama.plan.argv, "--template"), Some("qwen3"));
        assert!(ollama.plan.output.is_some());
        assert_eq!(arg_after(&ollama.plan.argv, "--top-k"), None);

        let verify = find("verify")
            .unwrap()
            .prepare(
                &values(&[("model", "/models/qwen"), ("json", "true")]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(verify.plan.subcommand, "verify");
        assert_eq!(verify.plan.argv, ["/models/qwen", "--json"]);
        assert_eq!(verify.title, "/models/qwen");

        let upload = find("upload")
            .unwrap()
            .prepare(
                &values(&[
                    ("path", "/out/fused"),
                    ("repo", "org/model"),
                    ("private", "true"),
                    ("exclude", "*.tmp, checkpoints/**"),
                ]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(upload.plan.subcommand, "upload");
        assert_eq!(
            upload.plan.argv,
            [
                "/out/fused",
                "org/model",
                "--private",
                "--exclude",
                "*.tmp",
                "--exclude",
                "checkpoints/**",
            ]
        );

        let cluster = find("cluster_up")
            .unwrap()
            .prepare(
                &values(&[("min_peers", "2"), ("status_interval", "30")]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(cluster.plan.subcommand, "cluster");
        assert_eq!(cluster.plan.argv[0], "up");
        assert_eq!(arg_after(&cluster.plan.argv, "--min-peers"), Some("2"));
        assert_eq!(
            arg_after(&cluster.plan.argv, "--status-interval"),
            Some("30")
        );
    }

    #[test]
    fn migrated_bench_specs_validate_against_real_cli_options() {
        let root = tempfile::tempdir().unwrap();
        let workload = find("bench_workload")
            .unwrap()
            .prepare(&values(&[]), &ctx(root.path()))
            .unwrap();
        assert_eq!(workload.plan.subcommand, "bench-workload");
        assert!(workload.plan.argv.is_empty());
        assert!(workload.plan.output.is_none());

        let unknown_issues = find("bench_workload")
            .unwrap()
            .prepare(&values(&[("nope", "1")]), &ctx(root.path()))
            .unwrap_err();
        let unknown_fields: Vec<&str> = unknown_issues.iter().map(|i| i.field.as_str()).collect();
        assert_eq!(unknown_fields, ["nope"]);

        let parse_issues = find("bench_workload")
            .unwrap()
            .prepare(&values(&[("train_steps", "lots")]), &ctx(root.path()))
            .unwrap_err();
        assert!(
            parse_issues.iter().any(|i| i.field == "train_steps"),
            "{parse_issues:?}"
        );

        let enum_issues = find("bench_workload")
            .unwrap()
            .prepare(
                &values(&[("inference_context", "sideways")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(
            enum_issues.iter().any(|i| i.field == "inference_context"),
            "{enum_issues:?}"
        );

        let gdn = find("bench_gdn")
            .unwrap()
            .prepare(
                &values(&[("stage", "out-proj"), ("json", "true")]),
                &ctx(root.path()),
            )
            .unwrap();
        assert_eq!(gdn.plan.subcommand, "bench-gdn");
        assert_eq!(arg_after(&gdn.plan.argv, "--stage"), Some("out-proj"));
        assert!(gdn.plan.argv.iter().any(|a| a == "--json"));

        let bad_gdn = find("bench_gdn")
            .unwrap()
            .prepare(&values(&[("stage", "recurrence")]), &ctx(root.path()))
            .unwrap_err();
        assert!(bad_gdn.iter().any(|i| i.field == "stage"), "{bad_gdn:?}");
    }

    #[test]
    fn leading_dash_positional_arguments_are_rejected() {
        let root = tempfile::tempdir().unwrap();

        let verify_issues = find("verify")
            .unwrap()
            .prepare(&values(&[("model", "--json")]), &ctx(root.path()))
            .unwrap_err();
        assert!(
            verify_issues.iter().any(|i| i.field == "model"),
            "{verify_issues:?}"
        );

        let upload_path_issues = find("upload")
            .unwrap()
            .prepare(
                &values(&[("path", "--create-pr"), ("repo", "org/model")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(
            upload_path_issues.iter().any(|i| i.field == "path"),
            "{upload_path_issues:?}"
        );

        let upload_repo_issues = find("upload")
            .unwrap()
            .prepare(
                &values(&[("path", "/out/fused"), ("repo", "--private")]),
                &ctx(root.path()),
            )
            .unwrap_err();
        assert!(
            upload_repo_issues.iter().any(|i| i.field == "repo"),
            "{upload_repo_issues:?}"
        );
    }
}
