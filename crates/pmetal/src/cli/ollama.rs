//! Clap types for `pmetal ollama`.

use clap::{Args, Subcommand, ValueEnum};

/// Shared Modelfile options for `pmetal ollama modelfile` and `pmetal ollama create`.
#[derive(Args, Debug)]
pub struct OllamaCommonArgs {
    /// Base model (GGUF path or Ollama model name)
    #[arg(short, long)]
    pub base: String,

    /// LoRA adapter path (optional)
    #[arg(long)]
    pub lora: Option<String>,

    /// Output Modelfile path
    #[arg(short, long, default_value = "Modelfile")]
    pub output: String,

    /// System prompt
    #[arg(long)]
    pub system: Option<String>,

    /// Temperature (0.0-2.0)
    #[arg(long)]
    pub temperature: Option<f32>,

    /// Context window size
    #[arg(long)]
    pub num_ctx: Option<i32>,

    /// Model template (auto-detected from architecture if not specified)
    #[arg(long, value_enum)]
    pub template: Option<OllamaTemplate>,
}

/// Modelfile export helpers for external Ollama registration.
#[derive(Subcommand, Debug)]
pub enum OllamaAction {
    /// Generate a Modelfile for a trained model
    Modelfile {
        #[command(flatten)]
        common: OllamaCommonArgs,

        /// Top-k sampling
        #[arg(long)]
        top_k: Option<i32>,

        /// Top-p nucleus sampling
        #[arg(long)]
        top_p: Option<f32>,

        /// License text for the model
        #[arg(long)]
        license: Option<String>,
    },

    /// Generate a Modelfile for later registration with Ollama
    Create {
        /// Model name for Ollama (e.g., "my-finetuned-model")
        #[arg(short, long)]
        name: String,

        #[command(flatten)]
        common: OllamaCommonArgs,
    },

    /// List available templates
    Templates,
}

/// Ollama template presets.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum OllamaTemplate {
    /// Llama 3 chat format
    Llama3,
    /// Qwen3/ChatML format
    Qwen3,
    /// Gemma instruct format
    Gemma,
    /// Mistral instruct format
    Mistral,
    /// Phi-3 instruct format
    Phi3,
    /// DeepSeek chat format
    #[value(name = "deepseek", alias = "deep-seek")]
    DeepSeek,
}
