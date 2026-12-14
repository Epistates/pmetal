//! The server's resources and prompts.
//!
//! Resources let a client read state without a tool call: the device, and every
//! job's summary and output. Prompts are workflows a user can start from the
//! client's menu; each one tells the model which tools to use, in what order,
//! for a job the server can do.

use serde_json::Value;
use turbomcp::prelude::*;

use crate::native::Core;
use crate::util;

pub const DEVICE_URI: &str = "pmetal://device";
pub const JOBS_URI: &str = "pmetal://jobs";
const JOB_TEMPLATE: &str = "pmetal://jobs/{job_id}";
const JOB_LOGS_TEMPLATE: &str = "pmetal://jobs/{job_id}/logs";

/// Lines of a job's output a resource read returns.
const LOG_LINES: usize = 200;

pub fn resources() -> Vec<neutral::Resource> {
    vec![
        neutral::Resource::new(DEVICE_URI, "device")
            .with_description(
                "This Mac's GPU, Neural Engine, memory and bandwidth, as device_info reports them.",
            )
            .with_mime_type("application/json"),
        neutral::Resource::new(JOBS_URI, "jobs")
            .with_description("Every background job with its status and metrics, newest first.")
            .with_mime_type("application/json"),
    ]
}

pub fn resource_templates() -> Vec<neutral::ResourceTemplate> {
    vec![
        neutral::ResourceTemplate::new(JOB_TEMPLATE, "job")
            .with_description("One background job: status, exit code, timing and metrics."),
        neutral::ResourceTemplate::new(JOB_LOGS_TEMPLATE, "job-logs").with_description(
            "The most recent output of a background job, stdout and stderr in order.",
        ),
    ]
}

/// Read the resource at `uri`.
pub fn read(core: &Core, uri: &str) -> McpResult<neutral::ReadResourceResult> {
    if uri == DEVICE_URI {
        return json_resource(uri, &util::build_device_info_json()?);
    }
    if uri == JOBS_URI {
        return json_resource(
            uri,
            &serde_json::json!({ "jobs": core.jobs.list_summaries() }),
        );
    }
    let rest = uri
        .strip_prefix("pmetal://jobs/")
        .ok_or_else(|| McpError::resource_not_found(uri))?;
    match rest.split_once('/') {
        None => {
            let summary = core
                .jobs
                .get_summary(rest)
                .map_err(|_| McpError::resource_not_found(uri))?;
            json_resource(uri, &summary)
        }
        Some((id, "logs")) => {
            let page = core
                .jobs
                .get_logs(id, LOG_LINES, None)
                .map_err(|_| McpError::resource_not_found(uri))?;
            Ok(neutral::ReadResourceResult::text(
                uri,
                page.lines.join("\n"),
            ))
        }
        Some(_) => Err(McpError::resource_not_found(uri)),
    }
}

fn json_resource<T: serde::Serialize>(
    uri: &str,
    value: &T,
) -> McpResult<neutral::ReadResourceResult> {
    let text =
        serde_json::to_string_pretty(value).map_err(|e| McpError::internal(e.to_string()))?;
    Ok(neutral::ReadResourceResult::text(uri, text).with_default_mime_type("application/json"))
}

pub fn prompts() -> Vec<neutral::Prompt> {
    vec![
        neutral::Prompt::new("finetune")
            .with_description(
                "Fine-tune a model on a dataset with LoRA: check it fits, prepare the data, train, watch the run, evaluate.",
            )
            .with_argument(
                neutral::PromptArgument::new("model")
                    .with_description("Model ID or local path to fine-tune")
                    .with_required(true),
            )
            .with_argument(
                neutral::PromptArgument::new("dataset")
                    .with_description("Path to the training data (JSONL) or a Hugging Face dataset ID")
                    .with_required(true),
            )
            .with_argument(
                neutral::PromptArgument::new("goal")
                    .with_description("What the tuned model should do better")
                    .with_required(false),
            ),
        neutral::Prompt::new("evaluate_adapter")
            .with_description(
                "Compare a LoRA adapter with its base model: perplexity on a held-out set, then a few generations.",
            )
            .with_argument(
                neutral::PromptArgument::new("model")
                    .with_description("Base model ID or local path")
                    .with_required(true),
            )
            .with_argument(
                neutral::PromptArgument::new("adapter")
                    .with_description("Path to the trained adapter")
                    .with_required(true),
            )
            .with_argument(
                neutral::PromptArgument::new("dataset")
                    .with_description("Held-out evaluation dataset (JSONL)")
                    .with_required(true),
            ),
        neutral::Prompt::new("export_for_ollama")
            .with_description(
                "Fuse an adapter into its base model, quantize it to GGUF, and write the Ollama Modelfile.",
            )
            .with_argument(
                neutral::PromptArgument::new("model")
                    .with_description("Base model ID or local path")
                    .with_required(true),
            )
            .with_argument(
                neutral::PromptArgument::new("adapter")
                    .with_description("Path to the trained adapter")
                    .with_required(true),
            )
            .with_argument(
                neutral::PromptArgument::new("output")
                    .with_description("Directory to put the result in")
                    .with_required(true),
            ),
    ]
}

pub fn get_prompt(name: &str, args: Option<Value>) -> McpResult<neutral::GetPromptResult> {
    let arg = |key: &str| -> McpResult<String> {
        args.as_ref()
            .and_then(|a| a.get(key))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| McpError::invalid_params(format!("the prompt needs `{key}`")))
    };
    let optional = |key: &str| {
        args.as_ref()
            .and_then(|a| a.get(key))
            .and_then(Value::as_str)
            .map(str::to_owned)
    };
    let text = match name {
        "finetune" => {
            let (model, dataset) = (arg("model")?, arg("dataset")?);
            let goal = optional("goal")
                .map(|g| format!(" The goal: {g}."))
                .unwrap_or_default();
            format!(
                "Fine-tune {model} on {dataset} with LoRA on this Mac.{goal}\n\n\
                 1. Call model_fit for {model} to see that training fits in memory, and note the recommended batch size.\n\
                 2. Call dataset_validate on the data, and dataset_analyze for its length statistics. Fix what they report with the dataset tools.\n\
                 3. Call train with the model and dataset. It returns a job_id.\n\
                 4. Poll job_status for the loss and step, and job_logs for output. If the loss spikes or stalls, adjust with job_reduce_lr or job_set_lr; use job_save_checkpoint before risky changes.\n\
                 5. When the job completes, call inspect_output on its output directory, then eval_perplexity with the adapter on a held-out set.\n\
                 Report the final loss, the perplexity before and after, and where the adapter is."
            )
        }
        "evaluate_adapter" => {
            let (model, adapter, dataset) = (arg("model")?, arg("adapter")?, arg("dataset")?);
            format!(
                "Evaluate the adapter at {adapter} against its base model {model} on {dataset}.\n\n\
                 1. Call eval_perplexity on {model} and {dataset} for the base figure.\n\
                 2. Call eval_perplexity again with lora set to {adapter}.\n\
                 3. Call generate with and without the adapter on two or three prompts from the dataset and compare the answers.\n\
                 Report both perplexities and say whether the adapter helps."
            )
        }
        "export_for_ollama" => {
            let (model, adapter, output) = (arg("model")?, arg("adapter")?, arg("output")?);
            format!(
                "Export {model} with the adapter {adapter} for Ollama into {output}.\n\n\
                 1. Call quantize with model {model}, lora {adapter} and an output GGUF path in {output}.\n\
                 2. Call ollama_create with the GGUF as base to write the Modelfile.\n\
                 3. Tell the user the `ollama create` command to run."
            )
        }
        other => {
            return Err(McpError::invalid_params(format!(
                "unknown prompt `{other}`"
            )));
        }
    };
    Ok(neutral::GetPromptResult::new(vec![
        neutral::PromptMessage::user_text(text),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::JobManager;
    use crate::policy::PathPolicy;

    fn test_core(dir: &std::path::Path) -> Core {
        Core::new(
            JobManager::new(),
            PathPolicy::new(dir.to_path_buf(), vec![dir.to_path_buf()]),
        )
    }

    #[test]
    fn resources_cover_device_jobs_and_reject_invalid_subpaths() {
        let tmp = tempfile::tempdir().unwrap();
        let core = test_core(tmp.path());

        let dev = read(&core, DEVICE_URI).expect("pmetal://device");
        assert!(!dev.contents.is_empty());

        let jobs = read(&core, JOBS_URI).expect("pmetal://jobs");
        assert!(!jobs.contents.is_empty());

        assert!(read(&core, "pmetal://jobs/nonexistent").is_err());
        assert!(read(&core, "pmetal://jobs/nonexistent/other").is_err());
        assert!(read(&core, "pmetal://unknown").is_err());
    }

    #[test]
    fn prompts_render_and_validate_arguments() {
        let names: Vec<String> = prompts().into_iter().map(|p| p.name).collect();
        assert_eq!(names, ["finetune", "evaluate_adapter", "export_for_ollama"]);

        let eval_res = get_prompt(
            "evaluate_adapter",
            Some(serde_json::json!({
                "model": "Qwen/Qwen3-0.6B",
                "adapter": "/tmp/adapter",
                "dataset": "/tmp/eval.jsonl"
            })),
        )
        .unwrap();
        assert!(!eval_res.messages.is_empty());

        let ollama_res = get_prompt(
            "export_for_ollama",
            Some(serde_json::json!({
                "model": "Qwen/Qwen3-0.6B",
                "adapter": "/tmp/adapter",
                "output": "/tmp/out"
            })),
        )
        .unwrap();
        assert!(!ollama_res.messages.is_empty());

        assert!(get_prompt("finetune", Some(serde_json::json!({"model": "a"}))).is_err());
        assert!(get_prompt("no_such_prompt", None).is_err());
    }
}
