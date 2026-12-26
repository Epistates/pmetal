# pmetal-trainer

Training loops and optimization strategies for LLM fine-tuning.

## Overview

This crate provides the training infrastructure for PMetal, including various training methods, learning rate scheduling, checkpointing, and callback systems.

It sits near the top of the workspace: it trains the models `pmetal-lora` builds on the batches `pmetal-data` produces, and the `pmetal` CLI, the Python bindings and (through `pmetal-supervisor`) the TUI, GUI and MCP server all run their jobs through it. `orchestrator::run_training` is the one pipeline behind them: model and dataset resolution, tokenization and chat template detection, the ANE or GPU path, LoRA or QLoRA, checkpointing, metrics.

## Installation

```toml
[dependencies]
pmetal-trainer = "0.10"
```

## Training Methods

| Method | Description | Use Case |
|--------|-------------|----------|
| **SFT** | Supervised Fine-Tuning | General instruction tuning |
| **LoRA / QLoRA / DoRA / rsLoRA** | Low-Rank Adaptation (`NF4`, `FP4`/`NVFP4`, `MXFP4`, `Int8` QLoRA) | Parameter-efficient fine-tuning |
| **QAT** | Quantization-Aware Training (`QatOrchConfig`, `pmetal_lora::qat`) | STE fake-quantized LoRA, QLoRA, and full fine-tuning |
| **Streamed LoRA** | Layer-streamed LoRA (`StreamedLoraTrainer`) | Fine-tuning models larger than unified memory |
| **Full fine-tune** | Every weight trains; saves a whole model | Memory-checked up front (`full_finetune`) |
| **DPO / Robust DPO / IPO / hinge** | Preference optimization against a reference | Pairwise preference data |
| **GRPO** | Group Relative Policy Optimization | Efficient PPO alternative |
| **DAPO** | Decoupled Clip and Dynamic Sampling PO | GRPO mode (`GrpoConfig::for_dapo`) |
| **Dr. GRPO** | GRPO without length or difficulty bias | GRPO mode (`GrpoConfig::for_dr_grpo`) |
| **GSPO** | Group Sequence Policy Optimization | GRPO mode (`GrpoConfig::for_gspo`), sequence-level ratio |
| **ORPO** | Odds Ratio Preference Optimization | Reference-free, SFT and alignment in one stage |
| **SimPO** | Simple Preference Optimization | Reference-free, length-normalized |
| **KTO** | Kahneman-Tversky Optimization | Unpaired good/bad feedback |
| **Distillation** | Online, offline, progressive, TAID (`TaidDistiller`), and on-policy GKD | Teacher→student transfer |
| **ANE** | Apple Neural Engine training | Power-efficient on-device training |
| **RLKD** | RL with Knowledge Distillation | GRPO + teacher distillation |
| **Embedding** | Sentence-transformer training | InfoNCE, MNRL, Triplet, CoSENT, CosineSimilarity |
| **Pretraining** | Full-parameter pretraining over streamed shards | Document-masked packed rows, resumable |
| **Draft training** | DFlash block-diffusion drafters and MTP heads | Speculative decoding drafters for a frozen target |
| **DiffusionGemma** | Block-diffusion objective, LoRA and QLoRA | Denoising and encoder losses for DiffusionGemma |

## Usage

### From a job spec

Every `pmetal train` option is a field of `pmetal_core::jobs::TrainSpec`; the spec becomes a
`TrainingJobConfig` with the conversion the command line, the TUI, the GUI and the Python bindings
all use. `orchestrator::run_training` then runs the whole pipeline.

```rust
use pmetal_core::jobs::TrainSpec;
use pmetal_trainer::orchestrator::TrainingJobConfig;

let spec = TrainSpec {
    model: "Qwen/Qwen3-0.6B".into(),
    dataset: "data/train.jsonl".into(),
    learning_rate: 1e-4,
    ..Default::default()
};
let job = TrainingJobConfig::from_spec(&spec).unwrap();
assert_eq!(job.model_id, "Qwen/Qwen3-0.6B");
assert_eq!(job.training.learning_rate, 1e-4);

// Then, in an async context:
//   let result = pmetal_trainer::orchestrator::run_training(job, None, vec![]).await?;
//   println!("loss {} after {} steps", result.final_loss, result.total_steps);
```

### Basic Training Loop

`TrainingLoop::new` takes a single `TrainingLoopConfig` and checks it: a configuration that cannot
work (a zero batch size, a label smoothing outside `[0, 1)`) is an error here, not a failure
partway through a run. The model and dataset go to `run`, which trains the model in place.

```rust,no_run
use pmetal_core::TrainingConfig;
use pmetal_data::{DataLoaderConfig, TrainingDataset};
use pmetal_lora::DynamicLoraModel;
use pmetal_trainer::{ProgressCallback, TrainingLoop, TrainingLoopConfig};

fn train(
    mut model: DynamicLoraModel,
    train_dataset: TrainingDataset,
) -> anyhow::Result<DynamicLoraModel> {
    let loop_config = TrainingLoopConfig::builder()
        .training(
            TrainingConfig::builder()
                .batch_size(4)
                .gradient_accumulation_steps(4)
                .learning_rate(2e-4)
                .num_epochs(1)
                .max_grad_norm(1.0)
                .build(),
        )
        .dataloader(DataLoaderConfig::builder().batch_size(4).build())
        .use_sequence_packing(true)
        .build();

    let mut training_loop = TrainingLoop::new(loop_config)?;
    training_loop.add_callback(Box::new(ProgressCallback::new(1_000)));

    training_loop.run(&mut model, train_dataset, None, None)?;
    Ok(model)
}
```

`run` packs short sequences when `use_sequence_packing` is set and the model allows it, trains on
this rank's share of the data under data parallelism, takes an optimizer step every
`gradient_accumulation_steps` micro-batches (the mean gradient over all their tokens), and
evaluates once per micro-batch. Drive the iteration yourself with
`train_step(&mut model, &batch, &mut optimizer)` if you need control over batching.

A configuration that cannot work is refused when the loop is built, not partway through a run:

```rust
use pmetal_core::TrainingConfig;
use pmetal_trainer::{TrainingLoop, TrainingLoopConfig};

let zero_batch = TrainingLoopConfig::builder()
    .training(TrainingConfig::builder().batch_size(0).build())
    .build();
assert!(TrainingLoop::new(zero_batch).is_err());
assert!(TrainingLoop::new(TrainingLoopConfig::default()).is_ok());
```

### Preference, GRPO presets, and optimizers

```rust
use pmetal_core::{OptimizerType, TrainingConfig};
use pmetal_trainer::{
    GrpoConfig, ImportanceSampling, PreferenceLoss, PreferenceTrainer, TrainOptimizer,
};

// DPO / SimPO / ORPO / KTO preference trainer construction.
let pref = PreferenceTrainer::new(
    PreferenceLoss::Dpo { beta: 0.1, label_smoothing: 0.0 },
    TrainingConfig::default(),
).unwrap();
drop(pref);

// DAPO and GSPO presets over `GrpoConfig`.
let gspo = GrpoConfig::default().for_gspo();
assert_eq!(gspo.importance_sampling, ImportanceSampling::Sequence);

// Any optimizer family (`AdamW`, `Muon`, `AdamW8bit`, `ScheduleFree`, ...).
let opt = TrainOptimizer::new(OptimizerType::Muon, 2e-4, 0.01);
assert!(matches!(opt, TrainOptimizer::Muon(_)));
```

### With Checkpointing

```rust,no_run
use pmetal_data::TrainingDataset;
use pmetal_lora::DynamicLoraModel;
use pmetal_trainer::{CheckpointManager, TrainingLoop};

fn train_with_checkpoints(
    mut model: DynamicLoraModel,
    train_dataset: TrainingDataset,
    training_loop: &mut TrainingLoop,
) -> anyhow::Result<DynamicLoraModel> {
    let checkpoints = CheckpointManager::new("output/checkpoints")?
        .with_max_checkpoints(3)
        .with_save_best(true);

    // Resume from the newest checkpoint if there is one: its weights, the optimizer's
    // state and the data loader's position, so the run takes the steps the interrupted
    // one would have.
    if training_loop.resume_from(&mut model, &checkpoints)? {
        println!("resumed at step {}", training_loop.current_step());
    }

    // Hand the manager to `run` and it saves on the configured cadence.
    training_loop.run(&mut model, train_dataset, None, Some(&checkpoints))?;
    Ok(model)
}
```

### Full-Parameter Fine-Tuning

`DynamicLoraModel::from_pretrained_full` is the inference path's own model with no adapters and every
parameter trainable, so it runs through the same `TrainingLoop` (optimizers, gradient checkpointing,
packing). `full_finetune` estimates the memory a run needs, so it can be refused before anything
loads, and saves the result as a whole Hugging Face-layout model.

```rust,no_run
use std::path::Path;

use pmetal_data::TrainingDataset;
use pmetal_lora::{DynamicLoraModel, FullFineTune};
use pmetal_runtime::compat::ModuleParametersExt;
use pmetal_trainer::TrainingLoop;
use pmetal_trainer::full_finetune::{plan_for_model, save_full_model};

fn full_finetune(
    source: &Path,
    output: &Path,
    dataset: TrainingDataset,
    mut training_loop: TrainingLoop,
) -> anyhow::Result<()> {
    let mut model = DynamicLoraModel::from_pretrained_full(
        source,
        FullFineTune { freeze_embeddings: false },
    )?;
    // Every parameter must land under a tensor name the source checkpoint has;
    // find out now, not after the run.
    let plan = plan_for_model(source, &model.flatten_params())?;

    training_loop.run(&mut model, dataset, None, None)?;

    // Sharded safetensors under the checkpoint's own names, with its config,
    // tokenizer and chat template.
    save_full_model(&model.flatten_params(), &plan, source, output)?;
    Ok(())
}
```

### GRPO Rewards

A `CombinedReward` is a weighted sum of `RewardFunction`s. Besides the built-in ones, an
`ExternalCommandReward` keeps one process of yours for the run and scores each batch over JSON lines
(prompts, completions and the dataset row's other columns in; `{"rewards": [...]}` out), with a
timeout, a process-group kill when it is dropped, and an error, never a zero, for a completion it
cannot score. `RegexReward` and `JsonReward` (optionally against a JSON Schema) check the text. The
whole job a `GrpoSpec` describes is `grpo::run_grpo_job`, which takes rewards of the caller's own in
`GrpoJobOptions::extra_rewards`.

```rust,no_run
use std::time::Duration;

use pmetal_trainer::{
    CombinedReward, ExternalCommandReward, ExternalRewardConfig, GrpoError, JsonReward, RegexReward,
};

fn rewards() -> Result<CombinedReward, GrpoError> {
    let judge = ExternalCommandReward::spawn(
        ExternalRewardConfig::from_command_line("python3 judge.py --strict")?
            .with_timeout(Duration::from_secs(60)),
    )?;
    Ok(CombinedReward::new()
        .add(Box::new(judge), 2.0)
        .add(Box::new(RegexReward::new(r"^\d+$")?), 0.1)
        .add(Box::new(JsonReward::any()), 0.5))
}
```

### Task Evaluation

`eval::evaluate` scores a benchmark task (GSM8K, MMLU, ARC-Challenge, HellaSwag, a subset of IFEval,
or your own JSONL) against anything that implements `EvalModel` (the log-likelihood of a
continuation, and a greedy generation); `LoadedModel` is the inference path's own model. A
`TaskReport` holds each metric with its standard error.

```rust,no_run
use pmetal_data::Tokenizer;
use pmetal_models::DynamicModel;
use pmetal_trainer::eval::{EvalError, LoadedModel, Task, TaskData, TaskOptions, evaluate};

fn score(model: DynamicModel, tokenizer: &Tokenizer, data: &TaskData) -> Result<(), EvalError> {
    let mut model = LoadedModel::base(model).with_batch_size(16);
    let options = TaskOptions { limit: 50, ..TaskOptions::default() };
    let report = evaluate(&mut model, tokenizer, Task::Gsm8k, data, &options, &mut |_, _| {})?;
    println!("{:?}", report.metrics["exact_match,strict-match"]);
    Ok(())
}
```

## Optimizers

| Optimizer | Description |
|-----------|-------------|
| **AdamW Groups** | AdamW with per-parameter-group learning rates |
| **SGD, Lion, Adafactor** | Momentum SGD, sign-momentum Lion, factored-moment Adafactor |
| **Muon** | Newton-Schulz-orthogonalized momentum on hidden matrices, AdamW on the rest |
| **Schedule-free AdamW** | Iterate averaging instead of a decaying schedule |
| **8-bit AdamW** | Blockwise-quantized moments, a quarter of the optimizer memory |

## Learning Rate Schedulers

| Scheduler | Description |
|-----------|-------------|
| Constant | Fixed learning rate |
| Linear | Linear warmup and decay |
| Cosine | Cosine annealing |
| Cosine with Restarts | Cosine with periodic warm restarts |
| Polynomial | Polynomial decay |
| WSD | Warmup-Stable-Decay schedule |

## Modules

| Module | Description |
|--------|-------------|
| `training_loop` | Main training orchestration |
| `full_finetune` | Full-parameter fine-tuning save/load and weight plans |
| `streamed_lora` | Layer-streamed LoRA memory budgeting, boundary checkpoints, and exact VJP |
| `sft` | Shared `SftError` and `Result` types used across trainers (the SFT training loop is `training_loop::TrainingLoop`) |
| `preference` | DPO, Robust DPO, IPO, hinge, SimPO, ORPO (`PreferenceTrainer`) and KTO (`KtoTrainer`) |
| `grpo` | Group Relative Policy Optimization |
| `ane_training` | ANE training loop (feature-gated: `ane`) |
| `distillation` | Knowledge distillation orchestration |
| `rlkd` | Reinforcement Learning with Knowledge Distillation |
| `embedding_trainer` | Sentence-transformer fine-tuning |
| `contrastive_loss` | InfoNCE, MNRL, Triplet, CoSENT, and CosineSimilarity loss functions |
| `eval` | Perplexity and benchmark harnesses (GSM8K, MMLU, ARC, HellaSwag, IFEval) |
| `orchestrator` | `run_training`, the one pipeline behind the CLI, TUI, GUI, MCP server and Python bindings |
| `pretrain` | Full-parameter pretraining |
| `dflash_training`, `mtp_training` | Draft-model training for speculative decoding |
| `diffusion_gemma_train` | DiffusionGemma objective and trainer |
| `logprob_utils`, `step_check` | Selective f32 log-softmax helpers and NaN/Inf step guards |
| `rollout`, `reward_model`, `ane_reward` | Batched completion sampling for RL and distillation; reward-model scoring, pipelined with the next step |
| `tensorboard` | TensorBoard event files for scalar metrics (always built) |
| `optimizer` | AdamW, SGD with momentum, Lion, Adafactor, Muon, schedule-free AdamW and 8-bit AdamW, in parameter groups |
| `adaptive_lr` | EMA-based adaptive learning rate control |
| `checkpoint` | Checkpoint save/load |
| `callbacks` | Training callbacks (`ProgressCallback`, `LoggingCallback`, `MetricsJsonCallback`, `TensorBoardCallback`, `CompositeCallback`) |
| `planner` | Hardware-aware Apple Silicon training planner (`--auto`) |
| `run_manifest` | Schema-versioned `run_manifest.json` training ledger |
| `param_groups` | Per-layer learning rates |
| `distributed_bridge` | Distributed training sync (feature-gated: `distributed`) |
| *(re-exported)* | `LearningRateScheduler` (from `pmetal-core`) |

## Configuration

`pmetal_core::TrainingConfig` holds the hyperparameters. `TrainingConfig::default()` is:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `batch_size` | Micro-batch size | 1 |
| `gradient_accumulation_steps` | Accumulation steps | 4 |
| `learning_rate` | Initial learning rate | 2e-4 |
| `num_epochs` | Epochs | 1 |
| `max_grad_norm` | Gradient clipping | 1.0 |
| `warmup_steps` | LR warmup steps | 0 |
| `weight_decay` | Decoupled weight decay | 0.01 |

`pmetal train` starts from the `TrainSpec` defaults instead (a sequence length
taken from the data, among others), which `TrainingJobConfig::from_spec` applies.

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `ane` | yes | Apple Neural Engine training (`AneTrainingLoop`, `DynamicAneTrainer`); turns on `pmetal-metal/ane` |
| `hub` | yes | Resolve Hugging Face model and dataset ids through `pmetal-hub` |
| `distributed` | no | Data-parallel gradient synchronisation (`DistributedGradientSync`), DiLoCo (`DiLoCoSync`), and ZeRO-1/2 sharding (`ZeroShardedSync`, `ZeROStage`) over `pmetal-distributed`, with optional compression. A process launched into an MLX distributed group averages gradients on the device instead |
| `tensorboard` | no | A no-op, kept so manifests that name it still resolve |

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon

## License

MIT OR Apache-2.0


## Projected sentence embeddings

`EmbeddingTrainer::with_pipeline` prepares ordered pooling branches and Dense
projections once. Gradients pass through frozen projections by default.
Set `EmbeddingTrainerConfig::builder().train_projections(true)` or pass
`pmetal embed-train --train-projections` to optimize all existing Dense layers
alongside the encoder or LoRA adapters. The trainer rejects this option for
pipelines without a Dense layer. Training examples should include any task
instructions the model expects.

For a full fine-tune, load the output directory as a sentence-transformers
model. With `--lora --train-projections`, the output contains both a PEFT
adapter and the trained sentence-transformers head. The adapter weights alone
omit the Dense updates. Pass the whole bundle to `pmetal serve --lora` or
`--adapter NAME=PATH`. Both paths require matching pooling modes, prompt
inclusion, normalization and projection dimensions. For a merged model,
merge the PEFT adapter into a
separate copy of the encoder, with encoder weights, configuration and tokenizer
at its root. Copy `modules.json`, `sentence_bert_config.json`, `1_Pooling/`
and every numbered `*_Dense/` directory from the adapter output into that
root, replacing the previous head. Use this merged layout if the base model
and trained head use different pooling, prompt inclusion or normalization.

SDK callers can export the fitted head with
`trainer.pipeline().unwrap().write_head(output, hidden_size, normalize)?`.
The accessor returns the prepared pipeline, which holds the updated tensors.

## Distillation checkpoints

`pmetal distill --resume` restores the optimizer state and the loader's
position and epoch seed together with the student weights. Use the same
training data, teacher, optimizer, seed, batch size and schedule. The SDK
equivalent is `DistillationTrainer::resume_from`. A legacy checkpoint
without optimizer state starts with fresh moments. `set_progress` sets
only the counters and discards pending resume state.
