# pmetal tui

Open PMetal’s terminal UI to configure jobs, monitor training, and chat with a model. Its 46 tabs are grouped under Workspace, Train, Run, Tools, Measure, and Infra.

## Usage

```bash
pmetal tui [OPTIONS]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--metrics-file` | none | Training metrics JSONL file to follow on the Monitor tab |

```bash
pmetal tui
pmetal tui --metrics-file metrics.jsonl
```

Every job tab is a form built from the same job spec the CLI, the MCP server and the desktop app use, so a field's name, default, range and the command it launches are the spec's. Starting a job shows the exact `pmetal` command first. Jobs run as child processes under the shared job supervisor, each in its own process group, with a bounded, scrollable, secret-redacted log. Leaving the TUI, by `q`, a closed terminal or a signal, stops every job it started.

## Tabs

The top row shows the active group. The second row shows its tabs. Click a label or press `Ctrl+P` from System to search tabs, models, recipes, and actions.

### Workspace

| Tab | Description |
| --- | --- |
| **System** | GPU/ANE info, Metal 4 / MPP & NAX detection, TB5 RDMA / JACCL status, memory in use against the device's working-set limit, kernel tuning, UltraFusion topology |
| **Models** | Models in the Hugging Face cache and your own directories, with parameters and whether each fits the device; Hub search (`S`), download, fuse |
| **Datasets** | Local datasets (JSONL, Parquet, CSV, Arrow) with line counts, format readiness and a column preview; convert to pmetal JSONL |
| **Jobs** | Jobs started in this session, and finished runs found on disk, each with its log |
| **Monitor** | Live loss curves, learning-rate schedule, throughput and timing of a running or recorded training run (`pmetal dashboard` opens here) |

### Train

| Tab | Description |
| --- | --- |
| **Training** | SFT/LoRA/QLoRA/DoRA/rsLoRA/PiSSA/LoRA+ training |
| **EmbedTrain** | Train a sentence-embedding (encoder-only) model with contrastive losses |
| **Pretrain** | Full-parameter pretraining from scratch |
| **Distill** | Knowledge distillation (online, offline, progressive, on-policy) |
| **RLKD** | Reinforcement learning with knowledge distillation |
| **GRPO** | GRPO/DAPO/GSPO reasoning training with reward functions and sampling parameters |
| **Preference** | DPO, Robust DPO, IPO, hinge, SimPO, ORPO and KTO with LoRA or full fine-tuning |
| **TrainMTP** | Train a Gemma 4 assistant or Qwen3Next/3.6 MTP speculative predictor |
| **TrainDraft** | Train a DFlash block-diffusion draft checkpoint |
| **Diffusion** | LoRA/QLoRA fine-tune a DiffusionGemma block-diffusion model |
| **TrainTTS** | Fine-tune a Qwen3-TTS Base model on one speaker into a CustomVoice model |
| **TrainASR** | Fine-tune a Qwen3-ASR model on recordings and transcripts |

### Run

| Tab | Description |
| --- | --- |
| **Inference** | Chat over a persistent warm `pmetal serve` backend with generation settings in a sidebar (sampling, KV cache, thinking, backend, ANE weights, MTP, repetition guard); settings left alone are not passed to the CLI |
| **DFlash** | Block-diffusion speculative decoding |
| **Decide** | Typed decisions from a Clef decision model |
| **Serve** | OpenAI-, Anthropic-, Ollama-, and Audio-compatible server with multi-LoRA and cluster diagnostics; shows active routes once reachable and warns before binding a non-loopback address |
| **Speak** | Text-to-speech synthesis with Qwen3-TTS or Kokoro-82M |
| **Transcribe** | Speech-to-text transcription and word alignment with Qwen3-ASR, Cohere Transcribe 2.0, or Whisper |
| **Image** | Image generation and editing with FLUX.1 |
| **Upscale** | Image, GIF, and video super-resolution with Kandinsky ImageSR 2.0 |
| **Compose** | Text-to-song music synthesis with ACE-Music-V1-Flash |
| **Video** | Text-to-video and image-to-video generation with Wan2.2 / Wan2.1 / LTX-Video |
| **Vocode** | Mel-to-waveform synthesis with BigVGAN |

### Tools

| Tab | Description |
| --- | --- |
| **Tokenize** | Tokenize a text corpus into binary shards for pretraining |
| **Fuse** | Fold a LoRA adapter into its base model's weights |
| **Quantize** | GGUF and MLX quantization with optional KL calibration and imatrix |
| **IMatrix** | Measure an importance matrix on calibration data |
| **PackExp** | Pack MoE routed experts for SSD-offloaded inference |
| **Merge** | Model merging across all 17 CLI strategies or a YAML `--config` recipe |
| **Verify** | Check that a local model checkpoint is complete and intact |
| **Upload** | Publish a model or adapter to the Hugging Face Hub |
| **Modelfile** | Modelfile generation for Ollama |

### Measure

| Tab | Description |
| --- | --- |
| **Bench** | Benchmark training throughput |
| **Workload** | Benchmark inference and LoRA training on a cached model |
| **Corpus** | Run a collection of device-specific kernel benchmarks |
| **BenchGen** | Measure the generation loop and decode speed |
| **BenchGDN** | Benchmark Gated DeltaNet kernels using real model layer shapes |
| **Eval** | Perplexity and benchmark task (`gsm8k`, `mmlu`, `arc_challenge`, `hellaswag`, `ifeval-lite`, `custom`) evaluation |

### Infra

| Tab | Description |
| --- | --- |
| **Cluster** | Inspect local RDMA capabilities, peer status, and placement options |
| **ClusterUp** | Advertise a node and keep its cluster connection open |
| **Plugins** | Inspect native capabilities and MCP settings, or run environment checks |

## Working with the mouse

On **System**, select **Train your models**, **Inference**, **Serve**, or **Monitor** to open that workflow. These shortcuts open a view. You still choose the inputs and review the command before launching a job.

| Where | Interaction |
| --- | --- |
| Navigation | Click a group or tab. Scroll over the first row to change groups or the second to switch tabs. Click the arrows to reach hidden tabs. |
| Actions | Click a footer shortcut or right-click to open the current tab’s actions. Click an action to use it. For paired shortcuts, click the direction you want. |
| Models and datasets | Click a row to inspect it. Double-click a model to open chat or a dataset to open its preview form. Scroll the detail pane independently of the selection. |
| Job forms | Choose a section in the setup panel to jump to its first missing required input or its first field. A dot marks a changed value. Click **Pick**, **Edit**, or the arrows on the selected field. Apply or cancel an edit before moving to another field. |
| Inference | Click the model or system prompt in the sidebar. Select a setting and use the footer controls. Click a message to browse it or double-click to copy it. |
| Logs and reports | Scroll the pane under the pointer or drag its scrollbar. Click **Follow** on a log to return to the newest output. Drag a divider to resize adjacent panes. |
| Dialogs | Click to select an item and double-click to activate it, or use the buttons. Scroll to inspect long commands before confirming. |
| Monitor | Hover for the values at a sample, click to pin it, or drag across a plot. Scroll to zoom. Double-click a plot or press `End` to follow the latest sample. See [Monitor controls](dashboard.md#inspect-a-training-run). |

Press `F2` to release the mouse for terminal text selection. Press it again to restore mouse controls.

## Keybindings

`?` opens the help overlay, which lists the keys of the tab you are on; the footer shows the most useful ones. While a text field, the model filter or the chat prompt has the keyboard, letters are typed and only the keys below marked "always" act.

| Key | Action |
|-----|--------|
| `Tab` / `Shift+Tab`, `Shift+Left` / `Shift+Right` | Next / previous tab |
| `Ctrl+P` | Search the command palette. On Inference, open the model picker. |
| `[` / `]` | Jump to the first tab in the previous or next group |
| `T` | Preview and select a theme |
| `Alt+1`-`Alt+9`, `Ctrl+1`-`Ctrl+9` | Jump to one of the first nine tabs |
| `?` | Show / hide help |
| `q` | Quit; asks first when jobs are running, and stops them |
| `Ctrl+C` (always) | Cancel an edit, else stop this tab's running job (on Monitor, the job being followed), else ask to quit |
| `Esc` (always) | Close a dialog or cancel an edit |
| `F2` | Toggle mouse capture; off lets you select text with the terminal |
| `j` / `k`, arrows | Move between fields or list rows |
| `Enter` | Edit, cycle or pick a field's value |
| `Left` / `Right` | Cycle an option backwards / forwards |
| `S` | Review the command and start the job |
| `x` | Stop the running job |
| `L` | Open learning-rate controls on a training tab |
| `PgUp` / `PgDn`, `End` | Scroll a log; `End` follows it again |
| `Ctrl+U`, `Ctrl+A`, `Ctrl+E` | While editing: clear, start of line, end of line |

On Inference, `Enter` sends, `Ctrl+P` picks a model, `Ctrl+S` focuses the settings, `Ctrl+H` hides them, `Ctrl+B` browses messages (`y` copies one), `Esc` stops a generation and `Ctrl+Q` quits. The Models, Datasets and Jobs tabs add `/` (filter; `Esc` clears the Models filter), `R` (rescan), `t`/`s`/`i`/`f` (train, distill, chat, fuse with the selected model), `d` (download model on Models), `a` (add a directory) and `c` (convert a dataset). Set `PMETAL_LOG_FILE` to override the TUI's log file path.

## Terminal behaviour

The terminal is restored on exit, on a panic and on SIGTERM/SIGHUP. Below 60x14 the TUI asks for a larger window instead of drawing. Colour follows `NO_COLOR`, `COLORTERM` and `TERM`: truecolor, 256 colours, or 16 colours, with text and borders that meet WCAG contrast at each depth. Child output that is not UTF-8 is shown with replacement characters; control sequences in it are removed.

## See Also

- [pmetal dashboard](dashboard.md) opens the Monitor tab.
- [pmetal train](train.md) runs training from the command line.
- [pmetal mcp](mcp.md) exposes the same jobs as MCP tools.
