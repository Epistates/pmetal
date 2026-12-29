# pmetal-mcp

PMetal as a Model Context Protocol server: Claude Desktop, Claude Code or any
other MCP client can train, run and manage models on a Mac through it.

## Overview

The server speaks MCP over stdio and exposes the PMetal toolkit as tools:
training and the other job types, inference, model and dataset management,
quantization, merging, evaluation and benchmarks. Long work starts as a
background job and returns a job id; the client follows it with `job_status`
and `job_logs` and steers it with `stop_job` and the adaptive-learning-rate
tools.

It is the `mcp` feature of the `pmetal` CLI (`pmetal mcp`; the release binary
and the Homebrew formula include it) and also builds as its own binary,
`pmetal-mcp`. It depends on `pmetal-core` (the job specs its tools are built
from), `pmetal-supervisor` (which runs the jobs), `pmetal-hub` and
`pmetal-metal`, and launches the `pmetal` binary for the work itself.

The user-facing tool list, limits and environment variables are in the
[MCP guide](https://github.com/epistates/pmetal/blob/main/docs/cli/mcp.md).
This file covers setup and how the server is put together.

If Metal is unavailable, `device_info` and `model_fit` report
`metal_available: false`. You can still estimate memory requirements.
Capacity, fit and throughput estimates that require device data are `null`.

## Installation

```bash
cargo install pmetal --features mcp     # as `pmetal mcp`
cargo install pmetal-mcp                # as the standalone `pmetal-mcp` binary
```

The standalone binary runs the `pmetal` it finds next to itself, else on
`PATH`; `PMETAL_BIN` names another.

## Usage

An MCP client starts the server, so there is nothing to run by hand. For
Claude Desktop, add it to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "pmetal": { "command": "pmetal", "args": ["mcp"] }
  }
}
```

For Claude Code:

```bash
claude mcp add pmetal -- pmetal mcp
```

As a library, the server is one call; it returns when the client disconnects
or the process is asked to stop, after stopping the jobs it started. Logging
goes to stderr, because stdout is the protocol:

```rust,no_run
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    pmetal_mcp::run_stdio().await
}
```

## Safety & Environment

Every path a client supplies is resolved and checked against an allow-list
(working directory, temp directory, model cache, `PMETAL_MCP_ROOTS`, and client
`roots/list`), blocking symlinks outside allowed roots and sensitive credential
dotfiles (`.ssh`, `.aws`, `.gnupg`, `.kube`, `.docker`, `.netrc`). Jobs run in
isolated process groups terminated on exit, with bounded, redacted output.
`start_serve` auto-mints an ephemeral `PMETAL_API_KEY` (passed via env, never
argv) when unset and reuses it for `chat`/`decide`.

| Variable | Effect |
|----------|--------|
| `PMETAL_MCP_ROOTS` | Extra allowed directory roots |
| `PMETAL_MCP_READ_ONLY=1` | Refuse all mutating / non-read-only tools |
| `PMETAL_MCP_ALLOW_REMOTE_BIND=1` | Permit non-loopback `host`, `prefill_bind`/`prefill_peer`/`peer`, `lan`, and `web_search` |
| `PMETAL_MCP_ALLOW_REWARD_CMD=1` | Permit `grpo` external `reward_cmd` / `env_cmd` execution |
| `PMETAL_MCP_ALLOW_EXTERNAL_MCP=1` | Enable `mcp_external_tools` / `mcp_external_call` bridge (`~/.pmetal/mcp.json`) |
| `PMETAL_MCP_MAX_JOBS`, `PMETAL_MCP_MAX_BLOCKING` | Concurrency caps for background jobs and blocking calls |
| `PMETAL_MCP_TIMEOUT_SECS`, `PMETAL_MCP_CHAT_TIMEOUT_SECS` | Per-call blocking timeout and `chat` timeout |

Config-file arguments (`train` `config_path`, `merge_models` `config`, `compose` `score`)
validate embedded paths against `PathPolicy` (`merge_models` refuses YAML `config` over MCP).

MCP resources and prompts exposed alongside the 68 tools:
- **Resources**: `pmetal://device`, `pmetal://jobs`, `pmetal://jobs/{job_id}`, `pmetal://jobs/{job_id}/logs`
- **Prompts**: `finetune`, `evaluate_adapter`, `export_for_ollama`

## Feature flags

None.

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon, with a `pmetal` binary for the tools that run jobs

## Implementation notes

### Where a tool comes from

There is one definition of each tool, and it is the one nearest the thing it
runs:

| Source | Module | Tools |
|--------|--------|-------|
| A job spec in `pmetal-core` | `spec_tools` | 32 tools: training, inference, quantize, merge, serve, `bench_gen`, `bench_corpus`, ... |
| A table row for a CLI command with no spec | `cli_tools` | 13 tools: `dataset_*` (11), `ollama_create`, `ollama_modelfile` |
| Code in this crate | `native` | 23 tools: Hub, cache, jobs, `chat`, `decide`, `sandbox_run`, `mcp_external_*` |

`spec_tools` builds a tool's input schema from the spec's `FieldDescriptor`s and
its defaults from `Spec::default()`, deserializes the call into the spec, runs
the spec's `normalize` and runs `to_argv()`. Nothing about a spec is repeated
here, apart from the list of specs, so a field added to or removed from a spec
appears in or leaves the tool. `native` tools declare their arguments as a
struct that is both the schema (`schemars`) and the parse (`serde`, unknown
fields refused).

`schema_check` holds every call to the schema the tool advertised, whichever of
the three it came from.

### Paths and references

`policy::PathPolicy` is the only place a path is judged. A spec field is a path
if its descriptor says so (`Path`, `ModelPicker`, `DatasetPicker`) or the tool
lists it in `extra_path_fields`; a `cli_tools` parameter says so in its type.
Defaults are checked as well as what the caller gave, so `./output` cannot
escape the roots either.

### Jobs

`jobs::JobManager` is the MCP face of `pmetal_supervisor::Supervisor`, the
supervisor the terminal UI and the GUI run their jobs under as well. It starts a
`pmetal` subcommand in its own process group and owns it until it ends. Output
is one ordered sequence, bounded by lines, bytes and line length, with tokens
redacted and terminal escape sequences removed. Metrics come from the
`--log-events` (`events.jsonl`) or `--log-metrics` file the server asks the command to write and from `JobEvent`
lines on standard output. The manager caps running jobs and kept finished jobs,
`stop_job` returns once the job is gone, and `shutdown` stops what is left;
`run_stdio` calls it however the server ends.

Commands that run to completion go through `native::Core::run` (a semaphore, so
a few at a time) and `util::run_command` (time limit, bounded output,
cancellation, progress heartbeat).

### Tests

`tests/` drives the server through `turbomcp::testing::serve`, the same
JSON-RPC entry point a transport uses, against a shell script standing in for
`pmetal`. The flags the `cli_tools` rows spell, and the argv the spec tools
build, are checked against the CLI's real parser by the `cli::mcp_tools` tests
in the `pmetal` crate (`cargo test -p pmetal --features mcp cli::mcp_tools`).

## License

MIT OR Apache-2.0
