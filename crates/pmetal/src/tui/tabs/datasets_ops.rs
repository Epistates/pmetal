//! Spec-aligned interactive forms for `pmetal dataset` operations:
//! `preview`, `filter`, `split`, and `template`.

use std::path::Path;

use crate::tui::jobs::LaunchPlan;
use crate::tui::widgets::input_field::ENABLED;
use crate::tui::widgets::{FieldKind, FormField, FormIssue, FormTabState};

/// Built-in chat template names accepted by `pmetal dataset template`.
const TEMPLATE_OPTIONS: &[&str] = &[
    "auto", "chatml", "llama3", "llama2", "mistral", "qwen", "phi", "gemma", "raw",
];

/// Interactive dataset command form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetOp {
    Preview,
    Filter,
    Split,
    Template,
}

impl DatasetOp {
    pub const fn title(self) -> &'static str {
        match self {
            DatasetOp::Preview => "Dataset Preview",
            DatasetOp::Filter => "Dataset Filter",
            DatasetOp::Split => "Dataset Split",
            DatasetOp::Template => "Dataset Template",
        }
    }

    pub const fn report_label(self) -> &'static str {
        match self {
            DatasetOp::Preview => "Preview",
            DatasetOp::Filter => "Filter",
            DatasetOp::Split => "Split",
            DatasetOp::Template => "Template",
        }
    }
}

fn opt_field(label: &str, value: &str, kind: FieldKind, section: &str) -> FormField {
    let mut f = FormField::new(label, value, kind, section);
    f.optional = true;
    f
}

fn req_field(label: &str, value: &str, kind: FieldKind, section: &str) -> FormField {
    let mut f = FormField::new(label, value, kind, section);
    f.required = true;
    f
}

fn toggle(label: &str, section: &str) -> FormField {
    FormField::new(label, "Disabled", FieldKind::Toggle, section)
}

/// Build a prefilled [`FormTabState`] for `op` targeting `dataset_path`.
pub fn build_op_form(op: DatasetOp, dataset_path: &Path) -> FormTabState {
    let input = dataset_path.display().to_string();
    let stem = dataset_path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    let fields = match op {
        DatasetOp::Preview => vec![
            req_field("Dataset", &input, FieldKind::Path, "Preview"),
            opt_field("Split", "train", FieldKind::Text, "Preview"),
            req_field(
                "Samples",
                "5",
                FieldKind::Integer { min: 1, max: 100 },
                "Preview",
            ),
        ],
        DatasetOp::Filter => vec![
            req_field("Input", &input, FieldKind::Path, "IO"),
            req_field(
                "Output",
                &format!("./data/{stem}_filtered.jsonl"),
                FieldKind::Path,
                "IO",
            ),
            opt_field("Model", "", FieldKind::ModelPicker, "Tokens"),
            opt_field(
                "Min Tokens",
                "",
                FieldKind::Integer {
                    min: 0,
                    max: 1_000_000,
                },
                "Tokens",
            ),
            opt_field(
                "Max Tokens",
                "",
                FieldKind::Integer {
                    min: 1,
                    max: 1_000_000,
                },
                "Tokens",
            ),
            toggle("Dedup", "Rules"),
            opt_field("Pattern", "", FieldKind::Text, "Rules"),
            toggle("Invert", "Rules"),
            toggle("Complete Only", "Rules"),
        ],
        DatasetOp::Split => vec![
            req_field("Input", &input, FieldKind::Path, "IO"),
            req_field(
                "Output Dir",
                &format!("./data/{stem}_splits"),
                FieldKind::Path,
                "IO",
            ),
            req_field(
                "Val Ratio",
                "0.1",
                FieldKind::Number { min: 0.0, max: 1.0 },
                "Ratios",
            ),
            req_field(
                "Test Ratio",
                "0.0",
                FieldKind::Number { min: 0.0, max: 1.0 },
                "Ratios",
            ),
            req_field(
                "Seed",
                "42",
                FieldKind::Integer {
                    min: 0,
                    max: i64::MAX,
                },
                "Options",
            ),
            opt_field("Stratify", "", FieldKind::Text, "Options"),
        ],
        DatasetOp::Template => vec![
            req_field("Input", &input, FieldKind::Path, "IO"),
            req_field(
                "Output",
                &format!("./data/{stem}_templated.jsonl"),
                FieldKind::Path,
                "IO",
            ),
            opt_field(
                "Template",
                "chatml",
                FieldKind::Enum {
                    options: TEMPLATE_OPTIONS.iter().map(|s| (*s).to_string()).collect(),
                },
                "Template",
            ),
            opt_field("System", "", FieldKind::Text, "Template"),
            opt_field("Model", "", FieldKind::ModelPicker, "Template"),
            toggle("Generation Prompt", "Formatting"),
            toggle("Mask Prompt", "Formatting"),
        ],
    };
    FormTabState::new(fields)
}

fn push_opt(argv: &mut Vec<String>, flag: &str, value: &str) {
    let trimmed = value.trim();
    if !trimmed.is_empty() {
        argv.push(flag.to_string());
        argv.push(trimmed.to_string());
    }
}

/// Convert an operation form into a validated `pmetal dataset <op>` [`LaunchPlan`].
pub fn build_op_plan(op: DatasetOp, form: &FormTabState) -> Result<LaunchPlan, Vec<FormIssue>> {
    let mut issues = Vec::new();
    let val = |label: &str| form.value(label);
    let on = |label: &str| val(label) == ENABLED;
    let require = |label: &str, issues: &mut Vec<FormIssue>| {
        let v = val(label);
        if v.trim().is_empty() {
            issues.push(FormIssue {
                field: label.to_string(),
                message: "required".to_string(),
            });
        }
        v
    };

    let argv = match op {
        DatasetOp::Preview => {
            let dataset = require("Dataset", &mut issues);
            let mut a = vec!["preview".to_string(), dataset];
            push_opt(&mut a, "--split", &val("Split"));
            push_opt(&mut a, "--num", &val("Samples"));
            a
        }
        DatasetOp::Filter => {
            let input = require("Input", &mut issues);
            let output = require("Output", &mut issues);
            let model = val("Model");
            let min_tok = val("Min Tokens");
            let max_tok = val("Max Tokens");
            if (!min_tok.trim().is_empty() || !max_tok.trim().is_empty()) && model.trim().is_empty()
            {
                issues.push(FormIssue {
                    field: "Model".to_string(),
                    message: "required when Min/Max Tokens is set".to_string(),
                });
            }
            let mut a = vec![
                "filter".into(),
                "--input".into(),
                input,
                "--output".into(),
                output,
            ];
            push_opt(&mut a, "--model", &model);
            push_opt(&mut a, "--min-tokens", &min_tok);
            push_opt(&mut a, "--max-tokens", &max_tok);
            if on("Dedup") {
                a.push("--dedup".into());
            }
            push_opt(&mut a, "--pattern", &val("Pattern"));
            if on("Invert") {
                a.push("--invert".into());
            }
            if on("Complete Only") {
                a.push("--complete-only".into());
            }
            a
        }
        DatasetOp::Split => {
            let input = require("Input", &mut issues);
            let output_dir = require("Output Dir", &mut issues);
            let mut a = vec![
                "split".into(),
                "--input".into(),
                input,
                "--output-dir".into(),
                output_dir,
            ];
            push_opt(&mut a, "--val-ratio", &val("Val Ratio"));
            push_opt(&mut a, "--test-ratio", &val("Test Ratio"));
            push_opt(&mut a, "--seed", &val("Seed"));
            push_opt(&mut a, "--stratify", &val("Stratify"));
            a
        }
        DatasetOp::Template => {
            let input = require("Input", &mut issues);
            let output = require("Output", &mut issues);
            let mut a = vec![
                "template".into(),
                "--input".into(),
                input,
                "--output".into(),
                output,
            ];
            push_opt(&mut a, "--template", &val("Template"));
            push_opt(&mut a, "--system", &val("System"));
            push_opt(&mut a, "--model", &val("Model"));
            if on("Generation Prompt") {
                a.push("--add-generation-prompt".into());
            }
            if on("Mask Prompt") {
                a.push("--mask-prompt".into());
            }
            a
        }
    };

    if !issues.is_empty() {
        return Err(issues);
    }
    Ok(LaunchPlan {
        subcommand: "dataset".to_string(),
        argv,
        ..LaunchPlan::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::cli_check::assert_parses;

    #[test]
    fn every_dataset_op_form_parses_against_real_cli() {
        let path = Path::new("/tmp/sample.jsonl");
        let preview = build_op_form(DatasetOp::Preview, path);
        assert_parses(&build_op_plan(DatasetOp::Preview, &preview).unwrap());

        let mut filter = build_op_form(DatasetOp::Filter, path);
        filter.set_value("Model", "Qwen/Qwen3-0.6B");
        filter.set_value("Min Tokens", "16");
        filter.set_value("Max Tokens", "2048");
        filter.set_value("Dedup", ENABLED);
        filter.set_value("Pattern", "hello");
        filter.set_value("Invert", ENABLED);
        filter.set_value("Complete Only", ENABLED);
        assert_parses(&build_op_plan(DatasetOp::Filter, &filter).unwrap());

        let mut split = build_op_form(DatasetOp::Split, path);
        split.set_value("Test Ratio", "0.1");
        split.set_value("Stratify", "category");
        assert_parses(&build_op_plan(DatasetOp::Split, &split).unwrap());

        let mut tpl = build_op_form(DatasetOp::Template, path);
        tpl.set_value("Template", "qwen");
        tpl.set_value("System", "Be concise");
        tpl.set_value("Generation Prompt", ENABLED);
        tpl.set_value("Mask Prompt", ENABLED);
        assert_parses(&build_op_plan(DatasetOp::Template, &tpl).unwrap());
    }
}
