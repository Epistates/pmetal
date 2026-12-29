# Training & Adaptation SDK

Programmatic fine-tuning, RL post-training, preference optimization, knowledge distillation, and custom callbacks in Rust.

## 1. High-Level Orchestrator (`orchestrator::run_training`)

For most applications, `pmetal::trainer::orchestrator::run_training` gives you the complete `pmetal train` pipeline (LoRA, QLoRA, DoRA, rsLoRA, PiSSA/OLoRA/LoftQ initialization, LoRA+, full-parameter fine-tuning, sequence packing, gradient checkpointing, Cut Cross-Entropy, fused AdamW/Muon/Lion/Adafactor/8-bit AdamW, distributed all-reduce, and PEFT adapter saving):

```rust,no_run
use pmetal::core::{LoraConfig, TrainingConfig};
use pmetal::trainer::{
    LoggingCallback,
    orchestrator::{TrainingJobConfig, run_training},
};

async fn run_sft() -> anyhow::Result<()> {
    let config = TrainingJobConfig {
        model_id: "Qwen/Qwen3-0.6B".into(),
        dataset: "train.jsonl".into(),
        output_dir: "./output/sft".into(),
        lora: LoraConfig {
            r: 16,
            alpha: 32.0,
            use_rslora: true,
            use_dora: false,
            loraplus_lr_ratio: Some(16.0),
            ..LoraConfig::default()
        },
        training: TrainingConfig {
            learning_rate: 2e-4,
            batch_size: 2,
            num_epochs: 3,
            max_seq_len: 2048,
            ..TrainingConfig::default()
        },
        ..TrainingJobConfig::default()
    };

    let result = run_training(config, None, vec![Box::new(LoggingCallback::new(10))]).await?;
    println!(
        "Finished {} steps, final loss {:.4}, saved to {}",
        result.total_steps,
        result.final_loss,
        result.lora_weights_path.display()
    );
    Ok(())
}
```

You can also derive `LoraConfig` and `TrainingConfig` directly from a validated `pmetal_core::jobs::TrainSpec` via `spec.lora_config()` and `spec.training_config()`.

## 2. Step-by-Step Control (`DynamicLoraModel` + `TrainingLoop`)

When you need custom dataloading, custom loss schedules, or direct access to model parameters between epochs, compose `DynamicLoraModel` (`pmetal-lora`) and `TrainingLoop` (`pmetal-trainer`). See [Advanced SDK Usage](/sdk/advanced/) and [`crates/pmetal/examples/finetune_manual.rs`](https://github.com/Epistates/pmetal/blob/main/crates/pmetal/examples/finetune_manual.rs) for the complete walkthrough.

Key adapter & loop capabilities in `pmetal-lora` / `pmetal-trainer`:
- **Unified architecture coverage**: `DynamicLoraModel::from_pretrained` attaches adapters directly to `DynamicModel`'s `Linear` layers and routed experts on `visit_experts_mut` MoE families (`Lfm2` and `MuseGlimmer` are inference-only), with VLM selective toggles (`LoraConfig { tune_vision, tune_projector, tune_language }`).
- **QLoRA & QAT**: Pack dense projections and stacked routed MoE experts on-GPU (`NF4`, `FP4`, `Mxfp4`, `Int8`; native `NVFP4`/`FP8` stay packed), plus STE fake quantization via `pmetal_lora::qat`.
- **Varlen packed SDPA & compiled steps**: `TrainableModel::supports_varlen_packed_sdpa` (delegated through `AdaptedModel` -> `DynamicModel`) enables mask-free packed SDPA; `TrainingLoop` runs Level 1 `CompiledStepOps` by default and optional Level 2 fixed-shape fusion via `TrainingLoopConfig::compile_step`.
- **Initialization & PEFT interop**: Standard, `PiSSA`, `OLoRA`, and `LoftQ` (`LoraInit`); `AdapterOptions` supports `rank_pattern`, `alpha_pattern`, `modules_to_save`, `bias`, and `compute_dtype`; `orchestrator::save_adapter` writes standard PEFT directories.

## 3. Reinforcement Learning (`GrpoConfig` / `run_grpo_job`)

Run GRPO, DAPO, Dr. GRPO, or GSPO programmatically from a `GrpoSpec` (including custom Rust `RewardFunction` implementations, regex/JSON verifiers, reward models, or external scoring commands):

```rust,no_run
use pmetal_core::jobs::GrpoSpec;
use pmetal_trainer::grpo::{GrpoJobOptions, run_grpo_job};

async fn train_reasoning() -> anyhow::Result<()> {
    let spec = GrpoSpec {
        model: "Qwen/Qwen3-0.6B".into(),
        dataset: "prompts.jsonl".into(),
        output_dir: "./output/grpo".into(),
        num_generations: 8,
        loss_type: "gspo".into(),
        kl_estimator: "k3".into(),
        temperature: 0.9,
        top_p: 0.95,
        lr_schedule: "cosine".into(),
        reasoning_rewards: true,
        ..GrpoSpec::default()
    };

    let result = run_grpo_job(spec, GrpoJobOptions::default()).await?;
    println!("GRPO complete: {} steps (stopped={})", result.steps, result.stopped);
    Ok(())
}
```

## 4. Preference Tuning, Distillation & RLKD

Each post-training method has a dedicated trainer struct in `pmetal-trainer` (and `pmetal-distill`):

| Method | Primary Types | Notes |
|--------|---------------|-------|
| **DPO / IPO / Hinge / SimPO / ORPO** | `PreferenceTrainer`, `PreferenceLoss` | Supports LoRA (`dora`, `rslora`, `lora_dropout`) and `--full` fine-tuning |
| **KTO** | `KtoTrainer`, `KtoConfig` | Unpaired binary feedback (`desirable` / `undesirable`) |
| **Knowledge Distillation** | `DistillationTrainer`, `pmetal_distill::Distiller`, `TaidDistiller` | Online, offline compressed logit cache, progressive, on-policy sampling, KL / reverse KL / JS / skew KL / ULD |
| **RLKD** | `RlkdTrainer`, `RlkdConfig` | Combines GRPO/DAPO policy updates with teacher logit distillation |
| **Sentence Embeddings** | `EmbeddingTrainer`, `EmbeddingTrainerConfig` | InfoNCE, Triplet, CoSENT over encoder and decoder backbones |
| **Speculative Drafters** | `pmetal_trainer::mtp_training`, `dflash_training` | Train Qwen3Next/3.6 MTP heads, Gemma 4 assistants, and DFlash block-diffusion drafts |
| **Streamed LoRA** | `pmetal_trainer::streamed_lora` | Boundary-checkpointed LoRA training streamed layer-by-layer from disk |
| **ANE Training** | `AneTrainingLoop`, `AneTrainingLoopConfig` | Dynamic Apple Neural Engine training (see [`examples/finetune_ane.rs`](https://github.com/Epistates/pmetal/blob/main/crates/pmetal/examples/finetune_ane.rs)) |

## 5. Custom Callbacks & Live Steering

Implement `pmetal_core::TrainingCallback` to stream metrics to your UI, push to Weights & Biases / OpenTelemetry, or trigger early stopping:

```rust,no_run
use pmetal_core::{EvalMetrics, StepMetrics, TrainingCallback};

struct EarlyStopCallback {
    target_loss: f64,
    reached: bool,
}

impl TrainingCallback for EarlyStopCallback {
    fn on_step_end_with_metrics(&mut self, metrics: &StepMetrics) {
        if metrics.loss <= self.target_loss {
            self.reached = true;
        }
    }

    fn on_eval_end(&mut self, eval: &EvalMetrics) {
        println!("eval loss: {:.4}", eval.loss);
    }

    fn should_stop(&self) -> bool {
        self.reached
    }
}
```

To steer an already-running training process from another process (as the TUI, GUI, and MCP server do), write an atomic control command to the run's output directory with `pmetal_core::write_lr_control`:

```rust,no_run
use std::path::Path;
use pmetal_core::{LrControlCommand, write_lr_control};

fn steer_running_job(output_dir: &Path) -> std::io::Result<()> {
    write_lr_control(output_dir, &LrControlCommand::SetLr { value: 5e-5 })?;
    // Also available: ReduceLr { factor: 0.5 }, ResetLr, SaveCheckpoint, GracefulStop
    Ok(())
}
```
