//! `pmetal ollama modelfile` — write a Modelfile for registering a model with Ollama.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal ollama modelfile`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "OllamaModelfile", subcommand = "ollama", verb = "modelfile")]
#[serde(rename_all = "snake_case")]
pub struct OllamaModelfileSpec {
    #[job(
        label = "Base Model",
        group = "Model",
        help = "A GGUF file or an Ollama model name",
        argv = "--base",
        kind = "model_picker",
        required
    )]
    #[serde(default)]
    pub base: String,

    #[job(
        label = "LoRA Adapter",
        group = "Model",
        argv = "--lora",
        kind = "path"
    )]
    #[serde(default)]
    pub lora: Option<String>,

    #[job(
        label = "Modelfile",
        group = "Output",
        argv = "--output",
        kind = "path",
        default = "Modelfile"
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Template",
        group = "Prompt",
        help = "Chosen from the model's architecture when empty",
        argv = "--template",
        kind = "enum",
        enum_options = ["llama3", "qwen3", "gemma", "mistral", "phi3", "deepseek"]
    )]
    #[serde(default)]
    pub template: Option<String>,

    #[job(label = "System Prompt", group = "Prompt", argv = "--system")]
    #[serde(default)]
    pub system: Option<String>,

    #[job(
        label = "Temperature",
        group = "Sampling",
        argv = "--temperature",
        min = 0.0,
        max = 2.0
    )]
    #[serde(default)]
    pub temperature: Option<f32>,

    #[job(
        label = "Context Window",
        group = "Sampling",
        argv = "--num-ctx",
        min = 1,
        max = 4_194_304
    )]
    #[serde(default)]
    pub num_ctx: Option<i32>,

    #[job(
        label = "Top-k",
        group = "Sampling",
        argv = "--top-k",
        min = 0,
        max = 1_000_000
    )]
    #[serde(default)]
    pub top_k: Option<i32>,

    #[job(
        label = "Top-p",
        group = "Sampling",
        argv = "--top-p",
        min = 0.0,
        max = 1.0
    )]
    #[serde(default)]
    pub top_p: Option<f32>,

    #[job(label = "License Text", group = "Prompt", argv = "--license")]
    #[serde(default)]
    pub license: Option<String>,
}

impl Default for OllamaModelfileSpec {
    fn default() -> Self {
        Self {
            base: String::new(),
            lora: None,
            output: default_output(),
            template: None,
            system: None,
            temperature: None,
            num_ctx: None,
            top_k: None,
            top_p: None,
            license: None,
        }
    }
}

impl OllamaModelfileSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_output() -> String {
    "Modelfile".to_string()
}
