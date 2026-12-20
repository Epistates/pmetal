# pmetal start

Run a non-interactive readiness preflight (`--check`) or launch a cached-model summary helper.

When stdin is not a TTY, interactive prompting is skipped cleanly and a ready-to-run command summary is printed instead.

## Usage

```bash
pmetal start [--check] [--model <MODEL>] [--host <HOST>] [--port <PORT>] [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--check` | `false` | Run non-interactive readiness checks and exit non-zero on failure |
| `--model <MODEL>` | none | Local model directory or cached Hugging Face ID to preflight |
| `--host <HOST>` | `127.0.0.1` | Target host for serve port preflight |
| `--port <PORT>` | `8080` | Target port for serve port preflight |
| `--json` | `false` | Emit JSON output (used with `--check`) |

## Examples

```bash
pmetal start
pmetal start --check
pmetal start --check --model Qwen/Qwen3-0.6B --port 8080 --json
```

## See Also

- [pmetal doctor](/cli/doctor/): Full environment diagnostics
- [pmetal serve](/cli/serve/): Start the OpenAI/Anthropic/Ollama server
- [pmetal run](/cli/run/): Run a model interactively
