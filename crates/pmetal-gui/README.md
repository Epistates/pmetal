# pmetal-gui

Manage model checkpoints and datasets, configure training jobs, monitor execution, and operate local inference servers from the PMetal desktop application.

## Overview

The Tauri and Svelte application builds job forms from the same `pmetal-core` specifications as the CLI, terminal UI, MCP server, and Python bindings. Field names, defaults, and accepted ranges stay consistent when moving from interactive configuration to scripted execution.

## Pages

The sidebar keeps Jobs, Chat, Servers, Models and Datasets visible. Expand a group to
browse its tools or use ⌘K to find a page or local model.

| Page | Description |
|------|-------------|
| **Dashboard** | Models on this Mac, what is running, the device |
| **Jobs** | Every job since the app was opened, with progress, output and the result |
| **Train** | Fine-tune (LoRA, QLoRA, full), GRPO, RLKD, preference tuning, distillation, embedding training, pretraining, Voice (`train-tts`), Transcription (`train-asr`) |
| **Run** | Chat, the OpenAI/Anthropic/Ollama-compatible server, DFlash decoding, Image (`image`, FLUX.1), Video (`video`, Wan2.1/2.2 & LTX-Video), Compose (`compose`, ACE-Music), Speak (`speak`), Transcribe (`transcribe`), Upscale (`upscale`) |
| **Models**, **Datasets** | What is on this Mac, search and download from the Hub, fit estimates |
| **Tools** | Merge, fuse an adapter, quantize, importance matrix (`imatrix`), write an Ollama Modelfile, pack experts, verify checkpoint (`verify`), upload to Hub (`upload`) |
| **Measure** | Perplexity, training throughput, corpus (`bench_corpus`), decode speed (`bench_gen`), GDN kernel (`bench_gdn`), real workload |
| **Advanced** | MTP and draft training, diffusion LoRA, tokenize, vocode, decide |
| **Infrastructure** | Cluster topology, placement, node startup, native plugins and MCP servers |
| **Settings** | Theme, Hugging Face token (Keychain), model folders |

A job page is `/run/<job>` (`/run/train`, `/run/serve`, ...), one component for all of them.

The app is not published to crates.io (`publish = false`); it ships as the `PMetal.app` bundle,
built from this crate's own Cargo workspace.

## Requirements

- macOS 14 or later on Apple Silicon
- To build: Rust 1.95 or later, [bun](https://bun.sh), and the Tauri prerequisites

## Tech Stack

- **Tauri 2**: native desktop framework (Rust backend)
- **Svelte 5**: reactive UI framework
- **TailwindCSS**: utility-first styling
- **Vite**: build tooling
- **bun**: JavaScript runtime, package manager and test runner

## Development

```bash
cd crates/pmetal-gui

# Install frontend dependencies
bun install

# Start development server with hot reload
bun tauri dev

# Checks
bun run check      # svelte-check, strict TypeScript
bun test           # form helpers, chart, sidebar, component renders
bun run build
bun run playwright-core install webkit
node test/navigation.mjs  # built routes in WebKit with simulated native IPC
cargo test --manifest-path src-tauri/Cargo.toml

# Build production binary
bun tauri build
```

`just check-gui lint-gui test-gui` runs the same checks the release does.

## Architecture

```text
pmetal-gui/
├── src/                    # Svelte frontend
│   ├── routes/             # Dashboard, Jobs, Models, Datasets, Chat (/inference), Serve, Cluster, Plugins, Settings, /run/<job>
│   ├── lib/                # api.ts (command contract), stores, forms, nav, components (incl. chat/, WorkflowWizard, MemoryTelemetry)
│   │   └── specs.generated.ts  # field names of every job, generated from the specs
│   └── app.html
├── src-tauri/              # Rust backend (its own Cargo workspace)
│   ├── src/
│   │   ├── lib.rs          # Builder, start-up, orderly exit
│   │   ├── commands/       # Tauri command modules (chat, downloads, jobs, models, ops, system, tests)
│   │   ├── error.rs        # Typed GUI error responses
│   │   ├── state.rs        # AppState: settings, token, models, jobs, downloads
│   │   ├── jobs/           # kinds (spec to LaunchPlan), JobHub over the supervisor
│   │   ├── models.rs       # Hub cache + trained + added folders
│   │   ├── adapters.rs     # LoRA adapters trained on this Mac
│   │   ├── datasets.rs     # a look inside a dataset file before a job uses it
│   │   ├── hub.rs          # search, downloads
│   │   ├── system.rs       # the chip, memory, and whether a model fits
│   │   ├── secrets.rs      # the Hugging Face token, in the Keychain
│   │   ├── settings.rs     # the settings file
│   │   ├── paths.rs        # which locations a job may write to
│   │   ├── path_guard.rs   # pure-std APFS case-insensitive & symlink-aware protected path guard
│   │   ├── logging.rs      # the app's log file, and what a crash leaves behind
│   │   └── inference.rs    # warm loopback `pmetal serve` chat + one-shot `infer` fallback for media
│   ├── build.rs            # declares the commands, so capabilities can name them
│   ├── capabilities/       # what the window may call
│   └── tauri.conf.json     # CSP and window
└── package.json
```

### Jobs

Every job is a `pmetal` process run by `pmetal-supervisor` (process groups, bounded and redacted
output, progress read from the job's own event stream, SIGTERM then SIGKILL on stop). `list_job_forms`
sends the spec descriptors; `start_job` takes the text entered for fields, builds the spec with
`spec_from_text`, runs its `normalize` and turns it into the supervisor's `LaunchPlan`, the same
plan the terminal UI, the MCP server and the Python bindings start their jobs from (the command,
the event log or metrics file it asks for, where it writes). A field left at its default is not
passed, so a command's own default applies. The app decides only where a job writes
(a new folder under `~/pmetal-output` unless you choose one), refuses locations that are system
folders or that would overwrite a model the job reads, and tells the window what changed at most
five times a second. Quitting asks first if jobs run, then stops them; a training run saves its
adapter on the way.

The `pmetal` binary is found by `pmetal_supervisor::locate_pmetal_binary`: `PMETAL_BIN`, else the
one beside the app (the release bundle carries it as a sidecar), a workspace debug or release build,
`~/.cargo/bin`, `/Applications/PMetal.app/Contents/MacOS/pmetal`,
`/opt/homebrew/bin`, `/usr/local/bin` or `PATH`. `just build-gui-bundle` reproduces the release
bundle locally. Run `PMetal.app/Contents/MacOS/pmetal-gui --check-bundle` with
`PMETAL_BIN` unset to check the desktop Metal library, CLI version and commands,
and Epichord worker without opening a window. The Models and Datasets pages read the Hub cache and search the Hub through
`pmetal-hub` (`pmetal_hub::local`, `search_models`, `search_datasets`), as the other surfaces do.

For development, run `cargo build --locked -p pmetal --features product` before starting
the GUI. This keeps the job commands, including ACE Music Compose, in sync with the forms.
For Epichord speech, also run [the staging script](../../docs/models/speech.md#epichord-local-inference)
before using speech. The workspace debug CLI finds the staged worker under `target/`.

### Chat

By default, Chat runs against a **persistent warm supervised `pmetal serve` process**
bound to loopback with an ephemeral bearer token, keeping weights and KV prefix cache
loaded across turns (restarting automatically when model or load settings change; Stop
drops the active SSE stream while keeping the model warm). Turns with local image or
video frame directories fall back transparently to one-shot `pmetal infer --messages-file`.
Chats use modular components (`ChatHeaderBar`, `ChatMessageList`, `ChatComposer`,
`ChatParamsPanel`) with TTFT/tok/s metrics and parsed tool calls, under a supervisor
separate from background jobs.

### Security

- The Hugging Face token lives in the macOS Keychain. It is never written to the settings file,
  never sent to the window after it is entered, never logged, and given to jobs through their
  environment (`HF_TOKEN`), not their arguments. A token an earlier version wrote to the settings
  file is moved to the Keychain at first start.
- Each `#[tauri::command]` under `src/commands/` is parsed by `build.rs` into generated permissions,
  and the window's capability allows it by name. The window has no file system, shell, opener, or
  updater access; `run_sandboxed_tool` executes tools under Seatbelt confinement and requires a
  single-use backend approval token (`ToolApprovals` / `ParsedToolCall::approval_token` bound to
  `(tool, arguments)`). Tests (`src-tauri/src/tests.rs`) tie capabilities, handlers, CSP, and
  updater state to the code.
- The CSP is `default-src 'none'`, scripts from the app only, connections to the app's IPC only.
- Paths are checked by `path_guard.rs` (APFS case-insensitive + symlink-aware blocking of system
  folders and private dotfiles like `~/.ssh`, `~/.aws`); outputs cannot climb out with `..`, and
  deleting a model is limited to folders the app manages.

### Updates

There is no in-app updater yet. It needs a signing key: generate one with
`bunx tauri signer generate`, put the private key in the release workflow's secrets, then add
`tauri-plugin-updater`, `plugins.updater` (`pubkey`, `https` endpoints) and
`bundle.createUpdaterArtifacts` to the configuration, grant `updater:default` to the window, and
restore a screen for it. The test `the_updater_is_off_everywhere_or_on_with_a_key` fails if the
plugin is added without a key.

## License

MIT OR Apache-2.0
