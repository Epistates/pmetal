# pmetal-supervisor

Runs `pmetal` subcommands as supervised child processes: the one place PMetal
jobs are spawned, watched and stopped.

## Overview

The terminal UI, the MCP server and the desktop app all start long jobs
(training, quantization, a server) as `pmetal <subcommand> <argv...>` children.
They used to do it each their own way, and only one of them killed a job's whole
process group. This crate does it once, so all of them behave the same:

- **Process groups.** A job leads its own group. Stopping it signals the group
  (SIGTERM, then SIGKILL after a grace period), so the helpers it spawned go
  with it, and dropping the last `Supervisor` handle kills what is left. No
  child outlives the program that started it.
- **Bounded, ordered output.** Both streams share one ring bounded by lines
  (10,000), bytes (4 MiB) and line length. Lines have tokens and credential
  flags redacted and terminal escape sequences, bidirectional marks and invalid
  UTF-8 cleaned, so they are safe to draw in a terminal and to show to a model.
- **Progress from the job itself.** The files a trainer writes (`--log-events`,
  `--log-metrics`) and `JobEvent` lines on standard output are followed while
  the job runs and folded into `JobMetrics`.
- **Events on a bounded channel.** `Supervisor::subscribe` publishes what
  happens to every job. A subscriber that falls behind is told so and catches
  up from the supervisor's state; a job never waits for a reader.
- **Limits.** `Limits` caps the jobs running at once and the finished jobs kept
  for inspection.
- **Seatbelt sandboxing (`sandbox`).** On macOS, `SandboxPolicy`, `build_sbpl_profile`,
  `run_python`, `run_bash`, `wrap_command_args`, `SandboxOutput`, and `SandboxError`
  execute model-generated Python/Bash tool calls or RLVR verifiers under
  `/usr/bin/sandbox-exec` with filesystem write confinement, scrubbed
  environments, and optional network denial.

Among workspace crates it depends only on `pmetal-core` (for `JobEvent`,
`pmetal_core::jobs::Spec` derived via `JobSpec`, and related types). `pmetal-mcp`,
the `pmetal` CLI's terminal UI (its `dashboard` feature), the Python bindings'
job API and the desktop app run their jobs through it.

## Installation

```toml
[dependencies]
pmetal-supervisor = "0.13"
```

## Usage

The supervisor runs whatever executable it is given as `pmetal` (by default,
`resolve_pmetal_binary()`: `PMETAL_BIN`, a `pmetal` beside the running program,
then `PATH`; `locate_pmetal_binary()` is the same search that reports why it
found nothing). `echo` stands in for it here:

```rust
use std::time::Duration;

use pmetal_supervisor::{JobRequest, Limits, ProcessStatus, Supervisor};

#[tokio::main]
async fn main() -> Result<(), pmetal_supervisor::Error> {
    let supervisor = Supervisor::new("/bin/echo", Limits::default());
    let id = supervisor.spawn(JobRequest {
        subcommand: "train".into(),
        argv: vec!["--epochs".into(), "1".into()],
        ..JobRequest::default()
    })?;

    let status = supervisor.wait(&id, Duration::from_secs(10)).await?;
    assert!(matches!(status, ProcessStatus::Completed { exit_code: 0 }));

    // The last lines of output, oldest first; `next_since` resumes from here.
    let page = supervisor.logs(&id, 10, None)?;
    assert_eq!(page.lines, ["train --epochs 1"]);

    supervisor.shutdown().await;
    Ok(())
}
```

Building an Apple Seatbelt profile for sandboxed tool execution:

```rust
use pmetal_supervisor::{SandboxPolicy, build_sbpl_profile};

let scratch = tempfile::tempdir().unwrap();
let policy = SandboxPolicy::default();
let profile = build_sbpl_profile(&policy, scratch.path()).unwrap();
assert!(profile.contains("(deny default)"));
assert!(!policy.allow_network);
```

## Public API

| Surface | Key Exports |
|---------|-------------|
| Process supervisor | `Supervisor` (`with_history`, `spawn`, `spawn_async`, `recover_orphans`, `wait`, `stop`, `forget`, `list`, `summary`, `logs`, `steps`, `completion`, `running`, `running_output`, `subscribe`, `shutdown`, `kill_all_now`, `stop_deadline`, `binary`, `limits`), `Limits`, `JobRequest`, `JobSummary`, `JobId`, `ProcessStatus`, `StepPage`, `Event`, `EventKind`, `Error` |
| Launch plans | `LaunchPlan::for_spec`, `into_request_with_env`, `LaunchOptions`, `EventsFile`, `EVENTS_FILE`, `METRICS_FILE` |
| Log & metrics | `LogPage`, `LogLine`, `Stream`, `Tail`, `JobMetrics`, `parse_record`, `MAX_LINE_BYTES`, `MAX_LOG_BYTES`, `MAX_LOG_LINES` |
| Text & process groups | `Redactor`, `is_secret_flag`, `redact_secrets`, `redact_argv`, `sanitize_line`, `kill_group`, `kill_group_only` |
| Binary discovery | `BINARY_ENV`, `BinaryInfo`, `BinarySource`, `resolve_pmetal_binary`, `locate_pmetal_binary`, `locate_pmetal_binary_with_source`, `inspect_pmetal_binary`, `inspect_binary` |
| Seatbelt sandbox (`sandbox`) | `SandboxPolicy`, `ResourceLimits`, `SandboxOutput`, `SandboxError`, `build_sbpl_profile`, `attach_rlimits`, `collect_rlimits`, `apply_rlimits`, `run_python`, `run_bash`, `wrap_command_args`, `DEFAULT_TIMEOUT`, `MAX_TIMEOUT`, `DEFAULT_MAX_OUTPUT_BYTES` |

From a job spec, the way every surface does it: a `LaunchPlan` is the command the
spec stands for, the files the job is asked to write (`--log-events` for a
command that reports events, else its metrics file) and where its results go.
The plan's fields are what the supervisor follows for progress.

```rust
use pmetal_core::jobs::TrainSpec;
use pmetal_supervisor::{LaunchOptions, LaunchPlan};

let spec = TrainSpec {
    model: "Qwen/Qwen3-0.6B".into(),
    dataset: "data.jsonl".into(),
    output_dir: "/tmp/run-a".into(),
    ..TrainSpec::default()
};
let plan = LaunchPlan::for_spec(&spec, &LaunchOptions::default()).unwrap();
assert_eq!(plan.subcommand, "train");
assert_eq!(plan.events_file.as_deref(), Some(std::path::Path::new("/tmp/run-a/events.jsonl")));
// Hand it to `Supervisor::spawn`, with credentials in the environment, not the arguments.
let request = plan.into_request_with_env(vec![("HF_TOKEN".into(), "hf_...".into())]);
assert_eq!(request.subcommand, "train");
```

`JobRequest::deltas` also publishes standard output as it arrives, in pieces
(`EventKind::Delta`), for a job whose output is a reply being typed out
(`pmetal infer`, which the desktop app's chat and the terminal UI's run this way).

Following a job as it runs:

```rust,no_run
use pmetal_supervisor::{JobRequest, Limits, Supervisor, resolve_pmetal_binary};

async fn follow() -> Result<(), pmetal_supervisor::Error> {
    let supervisor = Supervisor::new(resolve_pmetal_binary(), Limits::default());
    let mut events = supervisor.subscribe();
    let id = supervisor.spawn(JobRequest {
        subcommand: "info".into(),
        ..JobRequest::default()
    })?;
    while let Ok(event) = events.recv().await {
        if event.job == id {
            println!("{:?}", event.kind);
        }
    }
    supervisor.shutdown().await;
    Ok(())
}
```

## Optional job history

Set `PMETAL_JOB_HISTORY` to a private directory before starting a client, or
use `Supervisor::with_history(binary, limits, Some(directory))`. The default
without the variable keeps history in memory; passing `None` disables disk
records.

The supervisor writes a `pmetal.job.v1` JSON file per job ID before launch
(an initial write failure prevents launch). Once spawned, records persist
`pid`, `pgid`, `started_at`, and `command` (subcommand name) with state
`running` so `Supervisor::recover_orphans()` can verify UTC start times via
`ps -o lstart=` (within 10 s), terminate orphaned process groups with
`kill_group_only(pgid)`, and mark them `recovered_orphan`. Final states include
`completed`, `failed`, `stopped`, `spawn_failed`, and `recovered_orphan`.
Arguments, environment variables, log text, and output paths are always omitted.
In-memory pruning and `forget` leave disk records intact.

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `schemars` | no | `schemars::JsonSchema` on the summary types, for the MCP server's tool schemas |

## Requirements

- Rust 1.95 or later
- Unix (macOS): process groups and signals

## License

MIT OR Apache-2.0
