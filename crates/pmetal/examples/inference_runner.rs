//! Run streaming chat inference through `InferenceRunner`, the unified
//! pipeline shared by `pmetal infer`, the TUI, and the GUI.
//!
//! ```sh
//! cargo run -p pmetal --example inference_runner -- \
//!     --model Qwen/Qwen3-0.6B --prompt "Explain Apple Silicon unified memory."
//! ```

use std::env;
use std::io::{self, Write};

use pmetal::hub::resolve_model_path;
use pmetal::inference_runner::{InferenceRunner, InferenceRunnerConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_id = args
        .iter()
        .position(|a| a == "--model")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("Qwen/Qwen3-0.6B");
    let prompt = args
        .iter()
        .position(|a| a == "--prompt")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("Explain Apple Silicon unified memory in two sentences.");

    let model_path = resolve_model_path(model_id, None, None).await?;
    let cfg = InferenceRunnerConfig {
        model_path,
        prompt: prompt.to_string(),
        chat: true,
        max_tokens: Some(256),
        temperature: Some(0.7),
        ..Default::default()
    };

    let mut runner = InferenceRunner::prepare(cfg)?;
    let tokenizer = &runner.tokenizer;
    let output = runner.state.generate_streaming(|token_id| {
        if let Ok(piece) = tokenizer.decode(&[token_id]) {
            print!("{piece}");
            let _ = io::stdout().flush();
        }
        true
    })?;

    println!(
        "\n\n[{} tokens, stop_reason: {}]",
        output.num_generated, output.stop_reason
    );
    Ok(())
}
