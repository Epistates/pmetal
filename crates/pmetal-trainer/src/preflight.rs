//! Pre-download dataset & fit preflight checks, versioned error/exit-code
//! contract (`"pmetal.error.v1"`), and looped-decoder prefetch scheduling.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Versioned schema identifier for machine-readable preflight errors.
pub const PREFLIGHT_ERROR_SCHEMA: &str = "pmetal.error.v1";

/// Versioned schema identifier for dataset preflight reports.
pub const DATASET_PREFLIGHT_SCHEMA: &str = "pmetal.dataset_preflight.v1";

/// Maximum rows scanned during preflight to keep checks bounded on huge corpora.
pub const MAX_PREFLIGHT_ROWS: usize = 200_000;

/// Approximate characters per token used for fast pre-download length checks.
pub const CHARS_PER_TOKEN: usize = 4;

const MAX_REPORTED_ISSUES: usize = 50;

/// Stable process exit codes for preflight diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum PreflightExitCode {
    Ok = 0,
    Internal = 1,
    Config = 2,
    OomPredicted = 3,
    UnsupportedOrStepCheck = 4,
    EnvOrDisk = 5,
    Dataset = 6,
}

impl PreflightExitCode {
    #[inline]
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Stable machine-readable preflight error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PreflightErrorCode {
    #[serde(rename = "E_OOM_PREDICTED")]
    OomPredicted,
    #[serde(rename = "E_HOST_OOM_PREDICTED")]
    HostOomPredicted,
    #[serde(rename = "E_DISK")]
    Disk,
    #[serde(rename = "E_DATASET")]
    Dataset,
    #[serde(rename = "E_STEP_CHECK")]
    StepCheck,
    #[serde(rename = "E_STACK_UNSUPPORTED")]
    StackUnsupported,
    #[serde(rename = "E_CONFIG")]
    Config,
}

impl PreflightErrorCode {
    /// Canonical [`PreflightExitCode`] mapped 1:1 from each error code.
    pub fn exit_code(self) -> PreflightExitCode {
        match self {
            Self::OomPredicted | Self::HostOomPredicted => PreflightExitCode::OomPredicted,
            Self::Disk | Self::StackUnsupported => PreflightExitCode::EnvOrDisk,
            Self::Dataset => PreflightExitCode::Dataset,
            Self::StepCheck => PreflightExitCode::UnsupportedOrStepCheck,
            Self::Config => PreflightExitCode::Config,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OomPredicted => "E_OOM_PREDICTED",
            Self::HostOomPredicted => "E_HOST_OOM_PREDICTED",
            Self::Disk => "E_DISK",
            Self::Dataset => "E_DATASET",
            Self::StepCheck => "E_STEP_CHECK",
            Self::StackUnsupported => "E_STACK_UNSUPPORTED",
            Self::Config => "E_CONFIG",
        }
    }
}

/// Versioned machine-readable diagnostic (`"pmetal.error.v1"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightDiagnostic {
    pub schema: String,
    pub code: PreflightErrorCode,
    pub exit_code: i32,
    pub message: String,
    pub hint: String,
    pub remediation: BTreeMap<String, Value>,
}

impl PreflightDiagnostic {
    /// Construct a new versioned preflight diagnostic.
    pub fn new(
        code: PreflightErrorCode,
        message: impl Into<String>,
        hint: impl Into<String>,
        remediation: BTreeMap<String, Value>,
    ) -> Self {
        Self {
            schema: PREFLIGHT_ERROR_SCHEMA.to_owned(),
            code,
            exit_code: code.exit_code().as_i32(),
            message: message.into(),
            hint: hint.into(),
            remediation,
        }
    }

    pub fn insufficient_disk(
        required_bytes: u64,
        best_free_bytes: u64,
        checked_volumes: usize,
    ) -> Self {
        let mut rem = BTreeMap::new();
        rem.insert("required_bytes".to_owned(), Value::from(required_bytes));
        rem.insert("best_free_bytes".to_owned(), Value::from(best_free_bytes));
        rem.insert("checked_volumes".to_owned(), Value::from(checked_volumes));
        Self::new(
            PreflightErrorCode::Disk,
            format!(
                "insufficient disk space: need {required_bytes} bytes with 10% headroom, best writable volume has {best_free_bytes} free ({checked_volumes} checked)"
            ),
            "Free disk space or choose another writable local APFS volume.",
            rem,
        )
    }

    pub fn dataset(message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self::new(PreflightErrorCode::Dataset, message, hint, BTreeMap::new())
    }

    /// Convert this diagnostic into the canonical `pmetal-core` [`pmetal_core::AgentErrorEnvelope`].
    pub fn to_agent_envelope(&self) -> pmetal_core::AgentErrorEnvelope {
        let code = match self.code {
            PreflightErrorCode::OomPredicted => pmetal_core::AgentErrorCode::OomPredicted,
            PreflightErrorCode::HostOomPredicted => pmetal_core::AgentErrorCode::HostOomPredicted,
            PreflightErrorCode::Disk => pmetal_core::AgentErrorCode::Disk,
            PreflightErrorCode::Dataset => pmetal_core::AgentErrorCode::Dataset,
            PreflightErrorCode::StepCheck => pmetal_core::AgentErrorCode::StepCheck,
            PreflightErrorCode::StackUnsupported => pmetal_core::AgentErrorCode::StackUnsupported,
            PreflightErrorCode::Config => pmetal_core::AgentErrorCode::Config,
        };
        pmetal_core::AgentErrorEnvelope::new(
            code,
            self.message.clone(),
            (!self.hint.is_empty()).then(|| self.hint.clone()),
            self.remediation.clone(),
            None,
        )
    }
}

/// Errors returned by preflight checks and volume selection.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PreflightError {
    #[error(
        "insufficient disk space: need {required_bytes} bytes (+10% headroom), best volume has {best_free_bytes} free across {checked_volumes} volume(s)"
    )]
    InsufficientDisk {
        required_bytes: u64,
        best_free_bytes: u64,
        checked_volumes: usize,
    },

    #[error("{}: {}", .0.code.as_str(), .0.message)]
    Diagnostic(Box<PreflightDiagnostic>),
}

impl PreflightError {
    /// Convert any [`PreflightError`] into its versioned [`PreflightDiagnostic`].
    pub fn to_diagnostic(&self) -> PreflightDiagnostic {
        match self {
            Self::InsufficientDisk {
                required_bytes,
                best_free_bytes,
                checked_volumes,
            } => PreflightDiagnostic::insufficient_disk(
                *required_bytes,
                *best_free_bytes,
                *checked_volumes,
            ),
            Self::Diagnostic(diag) => (**diag).clone(),
        }
    }

    pub fn exit_code(&self) -> PreflightExitCode {
        self.to_diagnostic().code.exit_code()
    }
}

/// Detected JSONL dataset schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetShape {
    Chats,
    Pairs,
    Text,
    Unknown,
}

/// Individual row issue recorded by [`validate_dataset_preflight`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetIssue {
    pub line: usize,
    pub kind: String,
    pub message: String,
}

/// Pre-download JSONL dataset validation and length-statistics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetPreflightReport {
    pub schema: String,
    pub path: String,
    pub shape: DatasetShape,
    pub total_lines: usize,
    pub valid_rows: usize,
    pub empty_rows: usize,
    pub malformed_rows: usize,
    pub missing_field_rows: usize,
    pub over_length_rows: usize,
    pub min_est_tokens: usize,
    pub max_est_tokens: usize,
    pub mean_est_tokens: f64,
    pub p95_est_tokens: usize,
    pub truncated: bool,
    pub issues: Vec<DatasetIssue>,
    pub diagnostics: Vec<PreflightDiagnostic>,
}

impl DatasetPreflightReport {
    /// True when the dataset has at least one valid row and no structural errors.
    pub fn is_ok(&self) -> bool {
        self.valid_rows > 0 && self.malformed_rows == 0 && self.missing_field_rows == 0
    }
}

/// Scan a JSONL chat, text, or preference-pair dataset before downloading any
/// model weights, flagging malformed JSON, empty rows, missing required fields,
/// and estimated token-length statistics relative to `max_seq_len`.
pub fn validate_dataset_preflight(
    path: &Path,
    max_seq_len: usize,
) -> Result<DatasetPreflightReport, PreflightError> {
    let meta = std::fs::metadata(path).map_err(|e| {
        PreflightError::Diagnostic(Box::new(PreflightDiagnostic::dataset(
            format!("cannot read dataset `{}`: {e}", path.display()),
            "Check that the dataset path exists and is readable.",
        )))
    })?;
    if !meta.is_file() {
        return Err(PreflightError::Diagnostic(Box::new(
            PreflightDiagnostic::dataset(
                format!("dataset `{}` is not a regular file", path.display()),
                "Provide a path to a JSONL file.",
            ),
        )));
    }

    let file = File::open(path).map_err(|e| {
        PreflightError::Diagnostic(Box::new(PreflightDiagnostic::dataset(
            format!("failed to open dataset `{}`: {e}", path.display()),
            "Check file permissions and retry.",
        )))
    })?;
    let reader = BufReader::new(file);

    let mut total_lines = 0usize;
    let mut valid_rows = 0usize;
    let mut empty_rows = 0usize;
    let mut malformed_rows = 0usize;
    let mut missing_field_rows = 0usize;
    let mut over_length_rows = 0usize;
    let mut truncated = false;
    let mut issues = Vec::new();
    let mut shape_counts = [0usize; 3]; // [chats, pairs, text]
    let mut lengths: Vec<usize> = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.map_err(|e| {
            PreflightError::Diagnostic(Box::new(PreflightDiagnostic::dataset(
                format!("failed reading line {line_no} of `{}`: {e}", path.display()),
                "Ensure the dataset is valid UTF-8 JSONL.",
            )))
        })?;
        total_lines += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            empty_rows += 1;
            continue;
        }
        if valid_rows + malformed_rows + missing_field_rows >= MAX_PREFLIGHT_ROWS {
            truncated = true;
            break;
        }

        let val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                malformed_rows += 1;
                push_issue(
                    &mut issues,
                    line_no,
                    "malformed_json",
                    format!("invalid JSON: {e}"),
                );
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            malformed_rows += 1;
            push_issue(
                &mut issues,
                line_no,
                "not_object",
                "JSONL row must be a JSON object".to_owned(),
            );
            continue;
        };
        if obj.is_empty() {
            missing_field_rows += 1;
            push_issue(
                &mut issues,
                line_no,
                "empty_object",
                "JSONL row object has no fields".to_owned(),
            );
            continue;
        }

        let row_shape = detect_row_shape(obj);
        match row_shape {
            DatasetShape::Chats => {
                shape_counts[0] += 1;
                match validate_chat_row(obj) {
                    Ok(chars) => {
                        record_length(chars, max_seq_len, &mut lengths, &mut over_length_rows);
                        valid_rows += 1;
                    }
                    Err(msg) => {
                        missing_field_rows += 1;
                        push_issue(&mut issues, line_no, "missing_field", msg);
                    }
                }
            }
            DatasetShape::Pairs => {
                shape_counts[1] += 1;
                match validate_pair_row(obj) {
                    Ok(chars) => {
                        record_length(chars, max_seq_len, &mut lengths, &mut over_length_rows);
                        valid_rows += 1;
                    }
                    Err(msg) => {
                        missing_field_rows += 1;
                        push_issue(&mut issues, line_no, "missing_field", msg);
                    }
                }
            }
            DatasetShape::Text => {
                shape_counts[2] += 1;
                match obj.get("text").and_then(Value::as_str) {
                    Some(s) if !s.trim().is_empty() => {
                        record_length(
                            s.chars().count(),
                            max_seq_len,
                            &mut lengths,
                            &mut over_length_rows,
                        );
                        valid_rows += 1;
                    }
                    _ => {
                        missing_field_rows += 1;
                        push_issue(
                            &mut issues,
                            line_no,
                            "missing_field",
                            "field `text` must be a non-empty string".to_owned(),
                        );
                    }
                }
            }
            DatasetShape::Unknown => {
                missing_field_rows += 1;
                push_issue(
                    &mut issues,
                    line_no,
                    "unknown_shape",
                    "row missing recognized fields (`messages`, `prompt`+`chosen`+`rejected`, or `text`)"
                        .to_owned(),
                );
            }
        }
    }

    let shape = if shape_counts == [0, 0, 0] {
        DatasetShape::Unknown
    } else if shape_counts[0] >= shape_counts[1] && shape_counts[0] >= shape_counts[2] {
        DatasetShape::Chats
    } else if shape_counts[1] >= shape_counts[2] {
        DatasetShape::Pairs
    } else {
        DatasetShape::Text
    };

    let (min_est_tokens, max_est_tokens, mean_est_tokens, p95_est_tokens) =
        summarize_lengths(&mut lengths);

    let mut diagnostics = Vec::new();
    if valid_rows == 0 {
        diagnostics.push(PreflightDiagnostic::dataset(
            "dataset contains no valid training rows",
            "Provide non-empty chat, text, or preference-pair JSONL rows.",
        ));
    }
    if malformed_rows > 0 || missing_field_rows > 0 {
        diagnostics.push(PreflightDiagnostic::dataset(
            format!(
                "dataset has {malformed_rows} malformed row(s) and {missing_field_rows} row(s) with missing/invalid fields"
            ),
            "Fix or filter flagged lines before starting training.",
        ));
    }

    Ok(DatasetPreflightReport {
        schema: DATASET_PREFLIGHT_SCHEMA.to_owned(),
        path: path.display().to_string(),
        shape,
        total_lines,
        valid_rows,
        empty_rows,
        malformed_rows,
        missing_field_rows,
        over_length_rows,
        min_est_tokens,
        max_est_tokens,
        mean_est_tokens,
        p95_est_tokens,
        truncated,
        issues,
        diagnostics,
    })
}

fn push_issue(issues: &mut Vec<DatasetIssue>, line: usize, kind: &str, message: String) {
    if issues.len() < MAX_REPORTED_ISSUES {
        issues.push(DatasetIssue {
            line,
            kind: kind.to_owned(),
            message,
        });
    }
}

fn detect_row_shape(obj: &serde_json::Map<String, Value>) -> DatasetShape {
    if obj.contains_key("chosen") || obj.contains_key("rejected") {
        DatasetShape::Pairs
    } else if obj.contains_key("messages")
        || obj.contains_key("conversations")
        || obj.contains_key("conversation")
    {
        DatasetShape::Chats
    } else if obj.contains_key("text") {
        DatasetShape::Text
    } else {
        DatasetShape::Unknown
    }
}

fn validate_chat_row(obj: &serde_json::Map<String, Value>) -> Result<usize, String> {
    let field = obj
        .get("messages")
        .or_else(|| obj.get("conversations"))
        .or_else(|| obj.get("conversation"))
        .and_then(Value::as_array)
        .ok_or_else(|| "chat row field must be a JSON array of turns".to_owned())?;
    if field.is_empty() {
        return Err("chat row contains an empty messages array".to_owned());
    }
    let mut chars = 0usize;
    for (idx, turn) in field.iter().enumerate() {
        let Some(turn_obj) = turn.as_object() else {
            return Err(format!("turn {idx} is not an object"));
        };
        let role_ok = turn_obj
            .get("role")
            .or_else(|| turn_obj.get("from"))
            .and_then(Value::as_str)
            .is_some_and(|r| !r.trim().is_empty());
        let content = turn_obj
            .get("content")
            .or_else(|| turn_obj.get("value"))
            .and_then(Value::as_str);
        if !role_ok {
            return Err(format!("turn {idx} missing non-empty `role`"));
        }
        match content {
            Some(c) if !c.trim().is_empty() => chars = chars.saturating_add(c.chars().count()),
            _ => return Err(format!("turn {idx} missing non-empty `content`")),
        }
    }
    Ok(chars)
}

fn validate_pair_row(obj: &serde_json::Map<String, Value>) -> Result<usize, String> {
    let mut total_chars = 0usize;
    for key in ["prompt", "chosen", "rejected"] {
        let val = obj
            .get(key)
            .ok_or_else(|| format!("preference pair missing required field `{key}`"))?;
        let chars = field_text_chars(val)
            .ok_or_else(|| format!("preference pair field `{key}` is empty or invalid"))?;
        total_chars = total_chars.saturating_add(chars);
    }
    if obj.get("chosen") == obj.get("rejected") {
        return Err("preference pair `chosen` and `rejected` are identical".to_owned());
    }
    Ok(total_chars)
}

fn field_text_chars(val: &Value) -> Option<usize> {
    match val {
        Value::String(s) if !s.trim().is_empty() => Some(s.chars().count()),
        Value::Array(items) if !items.is_empty() => {
            let mut sum = 0usize;
            for item in items {
                let s = item
                    .as_object()
                    .and_then(|m| m.get("content").or_else(|| m.get("value")))
                    .and_then(Value::as_str)?;
                if s.trim().is_empty() {
                    return None;
                }
                sum = sum.saturating_add(s.chars().count());
            }
            Some(sum)
        }
        _ => None,
    }
}

fn record_length(chars: usize, max_seq_len: usize, lengths: &mut Vec<usize>, over: &mut usize) {
    let est = chars.div_ceil(CHARS_PER_TOKEN);
    lengths.push(est);
    if max_seq_len > 0 && est > max_seq_len {
        *over += 1;
    }
}

fn summarize_lengths(lengths: &mut [usize]) -> (usize, usize, f64, usize) {
    if lengths.is_empty() {
        return (0, 0, 0.0, 0);
    }
    lengths.sort_unstable();
    let min = lengths[0];
    let max = lengths[lengths.len() - 1];
    let sum: u128 = lengths.iter().map(|&x| x as u128).sum();
    let mean = (sum as f64) / (lengths.len() as f64);
    let p95_idx = ((lengths.len() - 1) * 95) / 100;
    (min, max, mean, lengths[p95_idx])
}

/// Compute lookahead prefetch targets over a forward+reverse layer visit
/// schedule (`[visits..., rev(visits)...]`), skipping layers already kept in
/// `resident_layers`).
///
/// For each position `i` in the full forward+backward schedule, returns the
/// next layer in cyclic order not contained in `resident_layers`, or `None` if
/// `visits` is empty or all visited layers are resident.
pub fn follow_schedule(visits: &[usize], resident_layers: &HashSet<usize>) -> Vec<Option<usize>> {
    if visits.is_empty() {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(visits.len() * 2);
    order.extend_from_slice(visits);
    order.extend(visits.iter().rev().copied());
    let len = order.len();
    (0..len)
        .map(|i| {
            (1..len)
                .map(|ahead| order[(i + ahead) % len])
                .find(|layer| !resident_layers.contains(layer))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_and_error_schema_match_contract() {
        assert_eq!(
            PreflightErrorCode::OomPredicted.exit_code(),
            PreflightExitCode::OomPredicted
        );
        assert_eq!(
            PreflightErrorCode::HostOomPredicted.exit_code(),
            PreflightExitCode::OomPredicted
        );
        assert_eq!(
            PreflightErrorCode::Disk.exit_code(),
            PreflightExitCode::EnvOrDisk
        );
        assert_eq!(
            PreflightErrorCode::StackUnsupported.exit_code(),
            PreflightExitCode::EnvOrDisk
        );
        assert_eq!(
            PreflightErrorCode::Dataset.exit_code(),
            PreflightExitCode::Dataset
        );
        assert_eq!(
            PreflightErrorCode::StepCheck.exit_code(),
            PreflightExitCode::UnsupportedOrStepCheck
        );
        assert_eq!(
            PreflightErrorCode::Config.exit_code(),
            PreflightExitCode::Config
        );

        let diag = PreflightDiagnostic::insufficient_disk(1000, 200, 2);
        let json = serde_json::to_value(&diag).unwrap();
        assert_eq!(json["schema"], "pmetal.error.v1");
        assert_eq!(json["code"], "E_DISK");
        assert_eq!(json["exit_code"], 5);
    }

    #[test]
    fn dataset_preflight_validates_chats_pairs_text_and_flags_errors() {
        let dir = tempfile::tempdir().unwrap();

        let chats = dir.path().join("chats.jsonl");
        std::fs::write(
            &chats,
            concat!(
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"},{\"role\":\"assistant\",\"content\":\"world!\"}]}\n",
                "\n",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"longer prompt text here\"},{\"role\":\"assistant\",\"content\":\"ok\"}]}\n",
            ),
        )
        .unwrap();
        let report = validate_dataset_preflight(&chats, 4).unwrap();
        assert!(report.is_ok());
        assert_eq!(report.shape, DatasetShape::Chats);
        assert_eq!(report.valid_rows, 2);
        assert_eq!(report.empty_rows, 1);
        assert_eq!(report.over_length_rows, 1);

        let mixed = dir.path().join("mixed.jsonl");
        std::fs::write(
            &mixed,
            concat!(
                "{not json\n",
                "{}\n",
                "{\"prompt\":\"q\",\"chosen\":\"same\",\"rejected\":\"same\"}\n",
                "{\"prompt\":\"q\",\"chosen\":\"good\",\"rejected\":\"bad\"}\n",
            ),
        )
        .unwrap();
        let bad = validate_dataset_preflight(&mixed, 64).unwrap();
        assert!(!bad.is_ok());
        assert_eq!(bad.shape, DatasetShape::Pairs);
        assert_eq!(bad.valid_rows, 1);
        assert_eq!(bad.malformed_rows, 1);
        assert_eq!(bad.missing_field_rows, 2);
        assert!(!bad.diagnostics.is_empty());

        let text = dir.path().join("text.jsonl");
        std::fs::write(
            &text,
            "{\"text\":\"plain corpus row\"}\n{\"text\":\"   \"}\n",
        )
        .unwrap();
        let tr = validate_dataset_preflight(&text, 100).unwrap();
        assert_eq!(tr.shape, DatasetShape::Text);
        assert_eq!(tr.valid_rows, 1);
        assert_eq!(tr.missing_field_rows, 1);
    }

    #[test]
    fn follow_schedule_skips_resident_layers_across_forward_and_backward() {
        let visits = [0usize, 1, 2, 1];
        let resident: HashSet<usize> = [1].into_iter().collect();
        // Full order: [0, 1, 2, 1, 1, 2, 1, 0]
        let nexts = follow_schedule(&visits, &resident);
        assert_eq!(
            nexts,
            vec![
                Some(2),
                Some(2),
                Some(2),
                Some(2),
                Some(2),
                Some(0),
                Some(0),
                Some(0)
            ]
        );
        let all_res: HashSet<usize> = [0, 1, 2].into_iter().collect();
        assert_eq!(follow_schedule(&visits, &all_res), vec![None; 8]);
        assert!(follow_schedule(&[], &resident).is_empty());
    }
}
