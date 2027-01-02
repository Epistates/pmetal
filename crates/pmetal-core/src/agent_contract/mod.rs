//! Versioned machine-readable agent JSON contract (`pmetal.error.v1`,
//! `pmetal.needs_input.v1`, `pmetal.fit.v1`) and pre-download memory-fit
//! auto-adaptation planner.
//!
//! Designed so autonomous coding agents (Claude Code, Codex, OpenCode, Pi,
//! Hermes, Aider) can drive PMetal zero-prompt:
//! - One versioned JSON object on stdout, logs on stderr.
//! - Stable exit codes (`0` ok, `2` usage / needs input, `3` OOM predicted,
//!   `4` unsupported / step check, `5` environment / disk, `6` dataset, `7` job
//!   failed, `130` interrupted).
//! - Pre-download fit checks adapt unset parameters first (`resident` ->
//!   `qlora` -> `streamed_ssd` with sequence reduction) and refuse before any
//!   weights download when even streamed execution exceeds the device budget.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::PMetalError;

/// Schema identifier for machine-readable agent error envelopes.
pub const AGENT_ERROR_SCHEMA: &str = "pmetal.error.v1";

/// Schema identifier for zero-prompt agent question envelopes.
pub const AGENT_NEEDS_INPUT_SCHEMA: &str = "pmetal.needs_input.v1";

/// Schema identifier for pre-download memory fit & adaptation receipts.
pub const AGENT_FIT_SCHEMA: &str = "pmetal.fit.v1";

/// Schema identifier for coding-agent launch plans.
pub const AGENT_LAUNCH_SCHEMA: &str = "pmetal.launch.v1";

/// Override CLI flags that may only be added when explicitly confirmed by a user or agent.
pub const OVERRIDE_FLAGS: &[&str] = &[
    "--download",
    "--yes",
    "-y",
    "--force",
    "--overwrite",
    "--unvalidated",
    "--trust-remote-code",
];

/// Stable process exit codes shared across agent-facing PMetal commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum AgentExitCode {
    /// Command completed successfully.
    Ok = 0,
    /// Unexpected internal error.
    Internal = 1,
    /// Invalid usage, configuration error, or confirmation/input required.
    UsageOrNeedsInput = 2,
    /// Predicted GPU or unified memory OOM before download or during run.
    OomPredicted = 3,
    /// Unsupported architecture/model or non-finite step check failure.
    UnsupportedOrStepCheck = 4,
    /// Environment, disk space, Metal/driver, or network failure.
    EnvOrDisk = 5,
    /// Malformed or unusable dataset.
    Dataset = 6,
    /// Background job failed or was cancelled.
    JobFailed = 7,
    /// Process interrupted (SIGINT / SIGTERM).
    Interrupted = 130,
}

impl AgentExitCode {
    /// Return the numeric POSIX exit code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Stable machine-readable error codes for `pmetal.error.v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentErrorCode {
    /// Predicted GPU/unified memory overflow before loading weights.
    #[serde(rename = "E_OOM_PREDICTED")]
    OomPredicted,
    /// Predicted host RAM overflow.
    #[serde(rename = "E_HOST_OOM_PREDICTED")]
    HostOomPredicted,
    /// Runtime out-of-memory failure.
    #[serde(rename = "E_OOM")]
    Oom,
    /// Insufficient free disk space (after 10% headroom reserve).
    #[serde(rename = "E_DISK")]
    Disk,
    /// Dataset file missing, empty, or contains malformed rows.
    #[serde(rename = "E_DATASET")]
    Dataset,
    /// Non-finite loss or gradient norm stopped training before update.
    #[serde(rename = "E_STEP_CHECK")]
    StepCheck,
    /// Hardware/OS/Metal toolchain failed self-check or is unsupported.
    #[serde(rename = "E_STACK_UNSUPPORTED")]
    StackUnsupported,
    /// Model architecture is not supported by PMetal.
    #[serde(rename = "E_ARCH_UNSUPPORTED")]
    ArchUnsupported,
    /// Invalid configuration or incompatible resume state.
    #[serde(rename = "E_CONFIG")]
    Config,
    /// Invalid CLI flag combination or path usage.
    #[serde(rename = "E_USAGE")]
    Usage,
    /// Command requires user/agent choice or confirmation without a TTY.
    #[serde(rename = "E_NEEDS_INPUT")]
    NeedsInput,
    /// Requested model, file, or run was not found.
    #[serde(rename = "E_NOT_FOUND")]
    NotFound,
    /// Gated Hugging Face Hub model requires authentication or license acceptance.
    #[serde(rename = "E_HUB_AUTH")]
    HubAuth,
    /// Network or Hub connectivity error while uncached.
    #[serde(rename = "E_NETWORK")]
    Network,
    /// Unexpected internal error.
    #[serde(rename = "E_INTERNAL")]
    Internal,
}

impl AgentErrorCode {
    /// Canonical exit code for this error code.
    pub const fn exit_code(self) -> AgentExitCode {
        match self {
            Self::OomPredicted | Self::HostOomPredicted | Self::Oom => AgentExitCode::OomPredicted,
            Self::Disk | Self::StackUnsupported | Self::HubAuth | Self::Network => {
                AgentExitCode::EnvOrDisk
            }
            Self::Dataset => AgentExitCode::Dataset,
            Self::StepCheck | Self::ArchUnsupported => AgentExitCode::UnsupportedOrStepCheck,
            Self::Config | Self::Usage | Self::NeedsInput | Self::NotFound => {
                AgentExitCode::UsageOrNeedsInput
            }
            Self::Internal => AgentExitCode::Internal,
        }
    }

    /// Canonical wire string (e.g. `"E_OOM_PREDICTED"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OomPredicted => "E_OOM_PREDICTED",
            Self::HostOomPredicted => "E_HOST_OOM_PREDICTED",
            Self::Oom => "E_OOM",
            Self::Disk => "E_DISK",
            Self::Dataset => "E_DATASET",
            Self::StepCheck => "E_STEP_CHECK",
            Self::StackUnsupported => "E_STACK_UNSUPPORTED",
            Self::ArchUnsupported => "E_ARCH_UNSUPPORTED",
            Self::Config => "E_CONFIG",
            Self::Usage => "E_USAGE",
            Self::NeedsInput => "E_NEEDS_INPUT",
            Self::NotFound => "E_NOT_FOUND",
            Self::HubAuth => "E_HUB_AUTH",
            Self::Network => "E_NETWORK",
            Self::Internal => "E_INTERNAL",
        }
    }
}

/// Structured error body nested inside [`AgentErrorEnvelope`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentErrorBody {
    /// Stable error code (`E_OOM_PREDICTED`, `E_DISK`, `E_CONFIG`, ...).
    pub code: AgentErrorCode,
    /// Stable process exit code matching `code`.
    pub exit_code: i32,
    /// Concise human- and machine-readable description of the failure.
    pub message: String,
    /// Optional single-line next step or copyable command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Optional machine-applicable field overrides (`field -> suggested value`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub remediation: BTreeMap<String, Value>,
    /// Optional offline documentation pointer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docs: Option<String>,
}

/// Versioned top-level error envelope (`"schema": "pmetal.error.v1"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentErrorEnvelope {
    /// Schema tag, always [`AGENT_ERROR_SCHEMA`].
    pub schema: String,
    /// Error payload.
    pub error: AgentErrorBody,
}

impl AgentErrorEnvelope {
    /// Build a versioned `pmetal.error.v1` envelope.
    pub fn new(
        code: AgentErrorCode,
        message: impl Into<String>,
        hint: Option<String>,
        remediation: BTreeMap<String, Value>,
        docs: Option<String>,
    ) -> Self {
        Self {
            schema: AGENT_ERROR_SCHEMA.to_owned(),
            error: AgentErrorBody {
                code,
                exit_code: code.exit_code().as_i32(),
                message: message.into(),
                hint: hint.filter(|s| !s.is_empty()),
                remediation,
                docs: docs.filter(|s| !s.is_empty()),
            },
        }
    }

    /// Construct a pre-download OOM refusal with concrete remediation fields.
    pub fn oom_predicted(
        model: &str,
        required_gb: f64,
        available_gb: f64,
        remediation: BTreeMap<String, Value>,
        hint: impl Into<String>,
    ) -> Self {
        Self::new(
            AgentErrorCode::OomPredicted,
            format!(
                "{model} requires ~{required_gb:.1} GB, exceeding safe device budget {available_gb:.1} GB; refusing before download"
            ),
            Some(hint.into()),
            remediation,
            Some("pmetal fit --recommend".to_owned()),
        )
    }

    /// Construct a disk-space refusal.
    pub fn disk_full(required_bytes: u64, free_bytes: u64, path: impl Into<String>) -> Self {
        let path_str = path.into();
        let mut rem = BTreeMap::new();
        rem.insert("required_bytes".to_owned(), Value::from(required_bytes));
        rem.insert("free_bytes".to_owned(), Value::from(free_bytes));
        rem.insert("path".to_owned(), Value::from(path_str.clone()));
        Self::new(
            AgentErrorCode::Disk,
            format!(
                "insufficient disk space at `{path_str}`: need {required_bytes} bytes (including 10% headroom), {free_bytes} bytes free"
            ),
            Some("Free disk space or set HF_HOME / --output to a larger APFS volume.".to_owned()),
            rem,
            None,
        )
    }

    /// Construct a dataset validation refusal.
    pub fn dataset_invalid(message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self::new(
            AgentErrorCode::Dataset,
            message,
            Some(hint.into()),
            BTreeMap::new(),
            None,
        )
    }

    /// Construct a configuration refusal.
    pub fn config_invalid(
        message: impl Into<String>,
        hint: Option<String>,
        remediation: BTreeMap<String, Value>,
    ) -> Self {
        Self::new(AgentErrorCode::Config, message, hint, remediation, None)
    }

    /// Construct a not-found refusal.
    pub fn not_found(message: impl Into<String>, hint: Option<String>) -> Self {
        Self::new(
            AgentErrorCode::NotFound,
            message,
            hint,
            BTreeMap::new(),
            None,
        )
    }

    /// Construct an unsupported-architecture refusal.
    pub fn unsupported_arch(arch: &str, reason: impl Into<String>) -> Self {
        let mut rem = BTreeMap::new();
        rem.insert("architecture".to_owned(), Value::from(arch));
        Self::new(
            AgentErrorCode::ArchUnsupported,
            reason,
            Some("Choose a supported architecture listed by `pmetal info`.".to_owned()),
            rem,
            None,
        )
    }

    /// Convert a [`PMetalError`] into its canonical `pmetal.error.v1` envelope.
    pub fn from_pmetal_error(err: &PMetalError) -> Self {
        match err {
            PMetalError::OutOfMemory {
                required_gb,
                available_gb,
            } => Self::oom_predicted(
                "model",
                *required_gb,
                *available_gb,
                BTreeMap::new(),
                "Try --quantization nf4, --stream-layers, or a shorter --max-seq-len.",
            ),
            PMetalError::UnsupportedArchitecture(arch) => {
                Self::unsupported_arch(arch, err.to_string())
            }
            PMetalError::Config(_) | PMetalError::InvalidArgument(_) => {
                Self::config_invalid(err.to_string(), None, BTreeMap::new())
            }
            PMetalError::Hub(_) => Self::new(
                AgentErrorCode::Network,
                err.to_string(),
                Some("Check network connectivity or HF_TOKEN / HF_HUB_OFFLINE.".to_owned()),
                BTreeMap::new(),
                None,
            ),
            _ => Self::new(
                AgentErrorCode::Internal,
                err.to_string(),
                None,
                BTreeMap::new(),
                None,
            ),
        }
    }

    /// Serialize as pretty JSON for stdout emission.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// One selectable option inside an [`AgentQuestion`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentChoice {
    /// Machine value or override flag (e.g. `"--stream-layers"`, `"nf4"`, `"--download"`).
    pub value: String,
    /// Short human-readable label.
    pub label: String,
    /// Optional explanatory note (e.g. memory/time impact).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// Complete copy-pasteable `pmetal ...` command that selects this choice.
    pub command: String,
}

/// One structured question emitted by [`AgentNeedsInputEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentQuestion {
    /// Unique identifier for this question within the envelope.
    pub id: String,
    /// Question text explaining what is being asked or confirmed.
    pub prompt: String,
    /// Default choice value, if any. Always `None` for confirmations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    /// CLI flag controlled by this question (empty for confirmations or multi-flag choices).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub flag: String,
    /// True when this question gates an explicit confirmation override flag.
    #[serde(default)]
    pub confirm: bool,
    /// Ordered selectable choices, each carrying a complete `command`.
    pub choices: Vec<AgentChoice>,
}

impl AgentQuestion {
    /// Build an explicit confirmation question for an override flag (`--download`, `--force`, ...).
    ///
    /// Enforces safety: a confirmation has exactly one choice and no pre-selected default.
    pub fn confirmation(
        id: impl Into<String>,
        prompt: impl Into<String>,
        flag: impl Into<String>,
        label: impl Into<String>,
        note: impl Into<String>,
        command: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            prompt: prompt.into(),
            default: None,
            flag: String::new(),
            confirm: true,
            choices: vec![AgentChoice {
                value: flag.into(),
                label: label.into(),
                note: note.into(),
                command: command.into(),
            }],
        }
    }
}

/// Versioned zero-prompt input request envelope (`"schema": "pmetal.needs_input.v1"`, exit 2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentNeedsInputEnvelope {
    /// Schema tag, always [`AGENT_NEEDS_INPUT_SCHEMA`].
    pub schema: String,
    /// Stable exit code, always `2`.
    pub exit_code: i32,
    /// Subcommand verb that requested input (e.g. `"train"`, `"fit"`, `"download"`).
    pub verb: String,
    /// Ordered list of questions to resolve.
    pub questions: Vec<AgentQuestion>,
}

impl AgentNeedsInputEnvelope {
    /// Construct a `pmetal.needs_input.v1` envelope after validating safety invariants.
    ///
    /// Rejects duplicate question IDs, confirmations with defaults or != 1 choice,
    /// or confirmations referencing flags outside [`OVERRIDE_FLAGS`].
    pub fn new(verb: impl Into<String>, questions: Vec<AgentQuestion>) -> Result<Self, String> {
        let mut seen_ids = BTreeSet::new();
        for q in &questions {
            if !seen_ids.insert(q.id.as_str()) {
                return Err(format!("duplicate question id `{}`", q.id));
            }
            if q.choices.is_empty() {
                return Err(format!(
                    "question `{}` must offer at least one choice",
                    q.id
                ));
            }
            if q.confirm {
                if q.default.is_some() || q.choices.len() != 1 {
                    return Err(format!(
                        "confirmation `{}` must have exactly one choice and no default",
                        q.id
                    ));
                }
                let flag = q.choices[0].value.as_str();
                if !OVERRIDE_FLAGS.contains(&flag) {
                    return Err(format!(
                        "confirmation `{}` uses non-override flag `{flag}`",
                        q.id
                    ));
                }
            }
        }
        Ok(Self {
            schema: AGENT_NEEDS_INPUT_SCHEMA.to_owned(),
            exit_code: AgentExitCode::UsageOrNeedsInput.as_i32(),
            verb: verb.into(),
            questions,
        })
    }

    /// Append a combined `"all"` question when two or more confirmations are present.
    pub fn with_combined_all(mut self, base_command: &str) -> Self {
        let confirm_flags: Vec<&str> = self
            .questions
            .iter()
            .filter(|q| q.confirm)
            .filter_map(|q| q.choices.first().map(|c| c.value.as_str()))
            .collect();
        if confirm_flags.len() >= 2 && !self.questions.iter().any(|q| q.id == "all") {
            let joined = confirm_flags.join(" ");
            let ids: Vec<&str> = self
                .questions
                .iter()
                .filter(|q| q.confirm)
                .map(|q| q.id.as_str())
                .collect();
            let full_cmd = format!("{base_command} {joined}");
            self.questions.push(AgentQuestion {
                id: "all".to_owned(),
                prompt: format!(
                    "Or answer all {} confirmations ({}) in one command.",
                    confirm_flags.len(),
                    ids.join(", ")
                ),
                default: None,
                flag: String::new(),
                confirm: false,
                choices: vec![AgentChoice {
                    value: joined.clone(),
                    label: "Confirm all".to_owned(),
                    note: joined,
                    command: full_cmd,
                }],
            });
        }
        self
    }

    /// Serialize as pretty JSON for stdout emission.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

mod fit_plan;
pub use fit_plan::{
    FitAdaptationHint, PreDownloadFitPlan, RecommendedExecutionPath, evaluate_pre_download_fit,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::{DeviceSpec, ModelSpec};

    #[test]
    fn error_envelope_matches_v1_schema_and_exit_codes() {
        let mut rem = BTreeMap::new();
        rem.insert("max_seq_len".to_owned(), Value::from(128));
        let env = AgentErrorEnvelope::oom_predicted(
            "Qwen/Qwen2.5-72B-Instruct",
            48.2,
            11.2,
            rem,
            "Use --stream-layers --max-seq-len 128",
        );
        let json = serde_json::to_value(&env).unwrap();
        assert_eq!(json["schema"], "pmetal.error.v1");
        assert_eq!(json["error"]["code"], "E_OOM_PREDICTED");
        assert_eq!(json["error"]["exit_code"], 3);
        assert_eq!(json["error"]["remediation"]["max_seq_len"], 128);
        assert!(
            json["error"]["hint"]
                .as_str()
                .unwrap()
                .contains("--stream-layers")
        );

        let disk = AgentErrorEnvelope::disk_full(10_000, 500, "/Volumes/SSD");
        assert_eq!(disk.error.code, AgentErrorCode::Disk);
        assert_eq!(disk.error.exit_code, 5);
    }

    #[test]
    fn needs_input_envelope_validates_confirmations_and_builds_all() {
        let q1 = AgentQuestion::confirmation(
            "download",
            "Download 18 GB of weights?",
            "--download",
            "Download weights",
            "18 GB on /Volumes/SSD",
            "pmetal train --model Qwen/Qwen3-30B-A3B --download",
        );
        let q2 = AgentQuestion::confirmation(
            "overwrite",
            "Overwrite existing checkpoint directory?",
            "--overwrite",
            "Overwrite output",
            "./output",
            "pmetal train --model Qwen/Qwen3-30B-A3B --overwrite",
        );
        let env = AgentNeedsInputEnvelope::new("train", vec![q1, q2])
            .unwrap()
            .with_combined_all("pmetal train --model Qwen/Qwen3-30B-A3B");
        assert_eq!(env.schema, "pmetal.needs_input.v1");
        assert_eq!(env.exit_code, 2);
        assert_eq!(env.questions.len(), 3);
        assert_eq!(env.questions[2].id, "all");
        assert!(
            env.questions[2].choices[0]
                .command
                .contains("--download --overwrite")
        );

        // Non-override flag in confirmation must be rejected.
        let bad = AgentQuestion::confirmation(
            "bad",
            "Sneaky?",
            "--learning-rate",
            "No",
            "",
            "pmetal train --learning-rate 1",
        );
        assert!(AgentNeedsInputEnvelope::new("train", vec![bad]).is_err());
    }

    #[test]
    fn pre_download_fit_adapts_before_refusing() {
        // 16 GB M4 (~11.2 GB working set)
        let m4_16g = DeviceSpec::from_device(12_000_000_000, 120.0, true);
        let qwen_06b = ModelSpec::new(0.6, "fp16").with_context(2048);
        let plan_small = evaluate_pre_download_fit("Qwen/Qwen3-0.6B", &qwen_06b, &m4_16g, true);
        assert_eq!(
            plan_small.recommended_path,
            RecommendedExecutionPath::Resident
        );
        assert!(plan_small.refusal.is_none());

        // 72B on 16 GB M4 must adapt to streamed SSD rather than blowing up RAM.
        let mut qwen_72b = ModelSpec::new(72.0, "fp16").with_context(2048);
        qwen_72b.num_layers = Some(80);
        qwen_72b.hidden_size = Some(8192);
        qwen_72b.vocab_size = Some(152_064);
        let plan_72b =
            evaluate_pre_download_fit("Qwen/Qwen2.5-72B-Instruct", &qwen_72b, &m4_16g, true);
        assert_eq!(
            plan_72b.recommended_path,
            RecommendedExecutionPath::StreamedSsd
        );
        assert!(plan_72b.fits_streamed);
        assert!(
            plan_72b
                .adaptations
                .iter()
                .any(|a| a.field == "stream_layers")
        );
        assert!(plan_72b.refusal.is_none());

        // Impossible 400B model on 8 GB M1 must refuse cleanly before download.
        let m1_8g = DeviceSpec::from_device(5_600_000_000, 68.0, true);
        let mut huge = ModelSpec::new(405.0, "fp16").with_context(2048);
        huge.num_layers = Some(126);
        huge.hidden_size = Some(16384);
        huge.vocab_size = Some(128_256);
        let plan_huge = evaluate_pre_download_fit("meta/Llama-405B", &huge, &m1_8g, true);
        assert_eq!(
            plan_huge.recommended_path,
            RecommendedExecutionPath::Refused
        );
        let refusal = plan_huge.refusal.expect("expected refusal");
        assert_eq!(refusal.schema, "pmetal.error.v1");
        assert_eq!(refusal.error.code, AgentErrorCode::OomPredicted);
        assert_eq!(refusal.error.exit_code, 3);
    }
}
