# pmetal-core

Configuration, job specs, events and shared types for the PMetal framework.

## Overview

Every other crate in the workspace speaks this one's types: the sections of a
training config file, the job specs the CLI, TUI, GUI, MCP server and Python
bindings all build jobs from, the events a job streams back, and the learning
rate schedules, model-fit estimation, and restricted PyTorch checkpoint
reading. It depends on no other workspace crate except its derive macro crate,
`pmetal-core-derive`, re-exporting both `#[derive(JobSpec)]` and
`#[derive(ConfigBuilder)]`.

## Features

- **Configuration**: `ModelConfig`, `LoraConfig`, `TrainingConfig`,
  `DatasetConfig`, and `FullTrainingConfig`, the strict loader for a config
  file (unknown keys are errors; files from earlier releases still load).
- **Validation**: `ConfigValidator` is implemented for every config type and
  reports every problem with its dotted key, instead of clamping or ignoring.
- **Schedules**: `LearningRateScheduler` for constant, linear, cosine, cosine
  with restarts, polynomial and WSD (linear, cosine or `1 - sqrt` cooldown)
  schedules, checked against the reference formulas.
- **Job specs**: `jobs::*Spec`, one struct per `pmetal` subcommand, each
  derived with `#[derive(JobSpec)]`. A spec carries the field descriptors a
  form is drawn from (label, group, kind, default, range), the `argv` that
  reproduces it on the command line, and its validation, so a front end never
  holds a default or a flag name of its own. `default_text` and
  `spec_from_text` turn a spec into form text and back. `to_argv` leaves out a
  setting that is at its default: the command's own default applies, and so does
  a `--config` file's value, which a flag at the default's value would override.
- **Job events**: `JobEvent` (started, phase, metric, token, log, progress,
  completed, failed, cancelled) with a JSONL codec, `JobEventSink` and its
  sinks, and `JobStatus` to fold a stream into a state.
- **Training callbacks and metrics**: `TrainingCallback`, `StepMetrics`,
  `EvalMetrics`.
- **Steering a run**: `write_lr_control` hands a running job a new learning
  rate through a control file in its output directory.
- **Secret handling**: `SecretString` for tokens and credentials.

## Installation

```toml
[dependencies]
pmetal-core = "0.14"
```

## Usage

```rust
use pmetal_core::jobs::ServeSpec;
use pmetal_core::prelude::*;

// Configuration, checked: every problem is reported with its key.
let lora_config = LoraConfig::builder()
    .r(16)
    .alpha(16.0)
    .dropout(0.0)
    .target_modules(vec!["q_proj".to_string(), "v_proj".to_string()])
    .build();
let training_config = TrainingConfig::builder()
    .batch_size(4)
    .learning_rate(2e-4)
    .num_epochs(1)
    .build();
lora_config.validate().unwrap();
training_config.validate().unwrap();

let loaded = FullTrainingConfig::from_yaml("training:\n  learning_rate: 1e-4\n").unwrap();
assert_eq!(loaded.config.training.learning_rate, 1e-4);

// A job spec: validated, and turned back into the command line it stands for.
let mut spec = ServeSpec {
    model: "Qwen/Qwen3-4B".into(),
    port: 9000,
    ..Default::default()
};
spec.normalize().unwrap();
let argv = spec.to_argv();
assert_eq!(&argv[..2], ["--model", "Qwen/Qwen3-4B"]);
// Only what differs from the default is passed, so a config file's value can
// apply, except the bind address, which is always stated.
let has = |flag: &str| argv.iter().any(|a| a == flag);
assert!(has("--port") && has("--host") && !has("--request-timeout"));
assert_eq!(ServeSpec::subcommand(), "serve");

// A job's events, one JSON object per line.
let mut line = Vec::new();
pmetal_core::write_event(&mut line, &JobEvent::started("job-1", JobKind::Serve)).unwrap();
let event = pmetal_core::parse_event(std::str::from_utf8(&line).unwrap()).unwrap();
assert_eq!(event.job_id(), "job-1");
```

### Schedules, secrets, and size formatting

```rust
use pmetal_core::{
    LearningRateScheduler, LrSchedulerType, SecretString, TrainingConfig, WsdDecayStyle,
    format::{human_memory, human_size},
    total_training_steps, warmup_steps_for,
};

let cfg = TrainingConfig::builder()
    .learning_rate(3e-4)
    .lr_scheduler(LrSchedulerType::Wsd)
    .wsd_stable_ratio(0.6)
    .wsd_decay_style(WsdDecayStyle::OneMinusSqrt)
    .warmup_ratio(0.1)
    .build();
let total = total_training_steps(&cfg, 400, 4, false);
let warmup = warmup_steps_for(&cfg, total);
let sched = LearningRateScheduler::for_training(&cfg, total);
assert!(sched.get_lr(warmup) > sched.get_lr(total - 1));

let token = SecretString::new("hf_example_token");
assert_eq!(format!("{token}"), "[REDACTED]");
assert_eq!(token.expose_secret(), "hf_example_token");

assert_eq!(human_size(1_500_000_000), "1.5 GB");
assert_eq!(human_memory(16 << 30), "16.0 GB");
```

## Modules

| Module | Description |
|--------|-------------|
| `jobs` | The job spec (`JobFields`) for each `pmetal` subcommand |
| `fields` | `JobFields`, `FieldDescriptor` and form-text parsing helpers |
| `events` | `JobEvent`, sinks (`JsonlSink`, `BroadcastSink`, `NullSink`), and JSONL codec |
| `control` | Atomic learning-rate / checkpoint control file polled by running jobs |
| `paths` | Home expansion, lexical path normalisation, Hub cache folder naming, `CacheLocation`/`locate_in_cache`, and adapter discovery |
| `constants` | Shared numeric tables (quantisation bytes per param, KV bytes per element) |
| `fit` | Device memory and decode-speed estimation (`DeviceSpec`, `ModelSpec`, `FitLevel`, `estimate_fit`) |
| `capabilities` | Unified `ModelProfile` checkpoint capability and compatibility inspection across surfaces |
| `tensor_parallel` | Runtime-agnostic tensor-parallel `ShardingDirective` and `ShardingPlan` |
| `torch` | Restricted memory-mapped PyTorch `.pt`/`.bin` pickle/ZIP reader (`TorchArchive`, `TorchDtype`, `TorchTensor`; feature `torch`) |
| `scheduler`, `lr_math` | `LearningRateScheduler` and stateless schedule math (constant, linear, cosine, restarts, polynomial, WSD) |
| `adamw` | Host-side AdamW optimizer primitives |
| `format`, `util` | Size/memory formatters (`human_size`, `human_memory`), JSON helpers, `max_abs_diff`, `default_true` |
| `logging` | Unified `tracing` subscriber initialisation and private owner-only log rotation |
| `model_type` | 36-entry `ARCHITECTURE_REGISTRY` and explicit `declined_family` / `unsupported_family` refusal table |
| `safetensors_index` | Safe, atomic `model.safetensors.index.json` parsing and writing |
| `sync` | Poison-safe mutex helpers |
| *(re-exported configs)* | `ModelConfig`, `LoraConfig`, `LoraBias`, `LoraInit`, `TrainingConfig`, `DatasetConfig`, `DistributedCompression`, `DistributedTrainingConfig`, `FullTrainingConfig`, `LoadedConfig`, `ConfigValidator`, `ConfigBuilder`, `Dtype`, `Quantization`, `OptimizerType` |
| *(re-exported schedules & jobs)* | `LrSchedulerType`, `WsdDecayStyle`, `LearningRateScheduler`, `total_training_steps`, `warmup_steps_for`, `JobSpec`, `JobFields`, `FieldDescriptor`, `FieldKind`, `FieldShape`, `FieldError`, `DefaultValue`, `default_text`, `spec_from_text`, `JobEvent`, `JobKind`, `JobStatus`, `Phase`, `Progress`, `JobEventSink`, `JsonlSink`, `BroadcastSink`, `NullSink`, `write_event`, `parse_event` |
| *(re-exported callbacks & misc)* | `TrainingCallback`, `TrainingInfo`, `TrainingState`, `CheckpointMetadata`, `TRAINING_INFO_FILE`, `StepMetrics`, `EvalMetrics`, `LrControlCommand`, `LR_CONTROL_FILE`, `lr_control_path`, `write_lr_control`, `PMetalError`, `SecretString`, `ModelProfile` |

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `ane` | yes | Enables the `PMetalError::Ane` variant for Apple Neural Engine crates |
| `torch` | no | Enables `pub mod torch` (restricted memory-mapped PyTorch pickle/ZIP reader via `memmap2`) |
| `torch-testing` | no | Enables `torch` plus `torch::testing` synthetic checkpoint builders (tests only) |

## Requirements

- Rust 1.95 or later
- No platform requirement: the crate is plain Rust and builds anywhere

## License

MIT OR Apache-2.0
