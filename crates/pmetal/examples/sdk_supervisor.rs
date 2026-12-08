//! Validate a PMetal job spec and construct a supervised `LaunchPlan`.
//!
//! Downstream library consumers can enable just `core` and `supervisor`
//! (`default-features = false, features = ["core", "supervisor"]`) to build
//! and supervise job specs without linking MLX or running a model in-process.
//!
//! ```sh
//! cargo run -p pmetal --no-default-features --features core,supervisor --example sdk_supervisor
//! ```

use pmetal::core::jobs::TrainSpec;
use pmetal::supervisor::{LaunchOptions, LaunchPlan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut spec = TrainSpec {
        model: "Qwen/Qwen3-0.6B".into(),
        dataset: "train.jsonl".into(),
        output_dir: "./output/sdk-demo".into(),
        lora_r: 16,
        lora_init: "pissa".into(),
        loraplus_lr_ratio: Some(16.0),
        optimizer: "muon".into(),
        lr_schedule: "wsd".into(),
        ..TrainSpec::default()
    };

    spec.normalize()
        .map_err(|errs| format!("invalid TrainSpec: {errs:?}"))?;

    let plan = LaunchPlan::for_spec(&spec, &LaunchOptions::default())?;
    println!("Subcommand : {}", plan.subcommand);
    println!("Events file: {:?}", plan.events_file);
    println!(
        "Command    : pmetal {} {}",
        plan.subcommand,
        plan.argv.join(" ")
    );
    Ok(())
}
