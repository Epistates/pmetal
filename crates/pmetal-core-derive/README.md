# pmetal-core-derive

Derive job metadata and validation with `#[derive(JobSpec)]` and generate builders for `#[non_exhaustive]` configuration types with `#[derive(ConfigBuilder)]`.

## Overview

Every `pmetal` subcommand has a spec struct in `pmetal-core` (`TrainSpec`,
`ServeSpec`, `MergeSpec`, ...). `#[derive(JobSpec)]` turns field attributes
into an implementation of `pmetal_core::JobFields`, so the CLI, TUI, GUI, MCP
server, and Python bindings read one description of a job: its form fields,
`argv` generation, and validation. `#[derive(ConfigBuilder)]` generates fluent
`<Struct>Builder` types for PMetal's `#[non_exhaustive]` config structs.

You do not depend on this crate directly. `pmetal-core` re-exports both macros
as `pmetal_core::JobSpec` and `pmetal_core::ConfigBuilder`, and generated code
paths everything through `::pmetal_core` and `::std`.

## Features

- **One description per field**: `#[job(label, group, help, default, min, max, kind, argv, ...)]` produces the
  `FieldDescriptor` a form is drawn from, the flag `to_argv` emits and the checks
  `validate_descriptors` runs.
- **Defaults stay out of the argv**: a setting equal to the struct's `Default`
  is not passed (the struct must implement `Default`).
- **Typed argv**: switches (`flag`, `invert`), valued booleans (`valued`),
  comma-joined lists (`csv`) and repeated flags (`repeat`).
- **Compile-time checking**: a key that would silently do nothing (an `invert`
  without `flag`, a `min` on a string, a duplicate key) is a compile error that
  points at the key, and every problem in a struct is reported in one pass.
- **Lint-clean output**: the generated impl carries the struct's generics and
  `where` clause and is marked `#[automatically_derived]`.

## Usage

```rust
use pmetal_core::{JobFields, JobKind, JobSpec};

#[derive(JobSpec)]
#[spec(kind = "Train", subcommand = "train")]
struct MySpec {
    #[job(label = "Model", group = "Model", argv = "--model", kind = "model_picker", required)]
    model: String,

    #[job(
        label = "Learning Rate",
        group = "Training",
        argv = "--learning-rate",
        default_float = 2e-4,
        min = 0.0,
        max = 1.0
    )]
    learning_rate: f64,

    #[job(label = "Tags", group = "Training", argv = "--tag", repeat)]
    tags: Vec<String>,

    #[job(label = "Resume", group = "Training", argv = "--resume", flag)]
    resume: bool,
}

// `to_argv` leaves out a setting that is at its default, so the command's own
// default (or a config file's value) applies; the struct must be `Default`.
impl Default for MySpec {
    fn default() -> Self {
        Self { model: String::new(), learning_rate: 2e-4, tags: Vec::new(), resume: false }
    }
}

let spec = MySpec {
    model: "Qwen/Qwen3-4B".into(),
    learning_rate: 1e-3,
    tags: vec!["a".into(), "b".into()],
    resume: true,
};

assert!(spec.validate_descriptors().is_empty());
assert_eq!(
    spec.to_argv(),
    ["--model", "Qwen/Qwen3-4B", "--learning-rate", "0.001", "--tag", "a", "--tag", "b", "--resume"],
);
assert_eq!(MySpec::subcommand(), "train");
assert!(matches!(MySpec::job_kind(), JobKind::Train));
assert_eq!(MySpec::field_descriptors().len(), 4);

// Out of range: reported against the field, not clamped.
let bad = MySpec { learning_rate: 5.0, ..spec };
assert_eq!(bad.validate_descriptors()[0].field, "learning_rate");
```

### Enums, inverted flags, valued booleans, CSV lists, and `--log-events`

```rust
use pmetal_core::{JobFields, JobSpec};

#[derive(JobSpec)]
#[spec(kind = "Infer", subcommand = "infer", events)]
struct AdvancedSpec {
    #[job(label = "Model", group = "Model", argv = "--model", required)]
    model: String,

    #[job(
        label = "Backend",
        group = "Runtime",
        argv = "--backend",
        kind = "enum",
        enum_options = ["auto", "mlx", "ane"]
    )]
    backend: String,

    #[job(label = "KV Quant", group = "Runtime", argv = "--no-kv-quant", flag, invert)]
    kv_quant: bool,

    #[job(label = "Thinking", group = "Runtime", argv = "--thinking", valued)]
    thinking: bool,

    #[job(label = "Stop Sequences", group = "Sampling", argv = "--stop", csv)]
    stop: Vec<String>,
}

impl Default for AdvancedSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            backend: "auto".into(),
            kv_quant: true,
            thinking: true,
            stop: Vec::new(),
        }
    }
}

let spec = AdvancedSpec {
    model: "Qwen/Qwen3-0.6B".into(),
    backend: "ane".into(),
    kv_quant: false,
    thinking: false,
    stop: vec!["<|end|>".into(), "DONE".into()],
};

assert!(AdvancedSpec::REPORTS_EVENTS);
assert_eq!(
    spec.to_argv(),
    ["--model", "Qwen/Qwen3-0.6B", "--backend", "ane", "--no-kv-quant", "--thinking", "false", "--stop", "<|end|>,DONE"]
);
```

### Fluent config builders (`#[derive(ConfigBuilder)]`)

Generates `<Struct>Builder` with setters for every `pub` field (`impl Into<_>`
for `String`/`PathBuf`, `<field>_opt(Option<T>)` alongside `<field>(T)` for
`Option<T>` fields), `Default`, `build()`, and `From<Builder>` — without
requiring `Clone` or `Debug` on the target struct (and rejecting a field named
`build`).

```rust
use pmetal_core::ConfigBuilder;

#[derive(ConfigBuilder)]
#[non_exhaustive]
pub struct EngineOptions {
    pub model: String,
    pub layers: usize,
    pub seed: Option<u64>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { model: String::new(), layers: 32, seed: None }
    }
}

let opts = EngineOptions::builder().model("Qwen/Qwen3-0.6B").seed(42).build();
assert_eq!(opts.model, "Qwen/Qwen3-0.6B");
assert_eq!(opts.layers, 32);
assert_eq!(opts.seed, Some(42));
```

## Attributes

- **`#[spec(...)]`**: `kind` (`JobKind` variant), `subcommand` (CLI name), optional `verb` (human-readable action), and optional `events` (sets `JobFields::REPORTS_EVENTS` for `--log-events`; also emits `OUTPUT_FIELD` / `LOG_METRICS_FIELD` constants where applicable).
- **`#[job(...)]`**: `label`, `group`, `help`, `argv`, `default` / `default_int` / `default_float` / `default_bool`, `kind`, `widget`, `enum_options`, `accepts`, `visible_when`, `positional`, `min`, `max`, `flag`, `invert`, `valued`, `always`, `csv`, `repeat`, `required`, `skip_descriptor`, `skip_argv`.
- **Compile-time checks**: validates `visible_when` sibling references, propagates `#[cfg(...)]` attributes, and rejects NaN/Inf float defaults or bounds. Full details live in this crate's rustdoc.

## Requirements

- Rust 1.95 or later

## License

MIT OR Apache-2.0
