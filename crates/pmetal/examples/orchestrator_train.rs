//! Run high-level supervised fine-tuning via `orchestrator::run_training`,
//! the single entry point behind `pmetal train`.
//!
//! ```sh
//! cargo run -p pmetal --example orchestrator_train -- \
//!     --model Qwen/Qwen3-0.6B --dataset examples/sample_dataset.jsonl --output ./output/demo
//! ```

use std::env;

use pmetal::core::{LoraConfig, TrainingConfig};
use pmetal::trainer::LoggingCallback;
use pmetal::trainer::orchestrator::{TrainingJobConfig, run_training};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let arg_value = |flag: &str, default: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or(default)
            .to_string()
    };

    let config = TrainingJobConfig::builder()
        .model_id(arg_value("--model", "Qwen/Qwen3-0.6B"))
        .dataset(arg_value("--dataset", "examples/sample_dataset.jsonl"))
        .output_dir(arg_value("--output", "./output/orchestrator-demo"))
        .lora(
            LoraConfig::builder()
                .r(16)
                .alpha(32.0)
                .use_rslora(true)
                .build(),
        )
        .training(
            TrainingConfig::builder()
                .learning_rate(2e-4)
                .batch_size(1)
                .num_epochs(1)
                .max_seq_len(1024)
                .build(),
        )
        .build();

    let result = run_training(config, None, vec![Box::new(LoggingCallback::new(10))]).await?;
    println!(
        "Trained {} steps (final loss {:.4}), adapter saved to {}",
        result.total_steps,
        result.final_loss,
        result.lora_weights_path.display()
    );
    Ok(())
}
