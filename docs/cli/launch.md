# pmetal launch

Configure or launch coding-agent harnesses against a local `pmetal serve` instance. Wires `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL`, API credentials, and optional model overrides automatically.

## Usage

```bash
pmetal launch <TARGET> [OPTIONS] [-- EXTRA_ARGS...]
```

Supported targets:

- `claude` — Claude Code (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, clears `ANTHROPIC_API_KEY=""` so local requests never fall through to the cloud API, optional `ANTHROPIC_MODEL`)
- `codex` — OpenAI Codex CLI (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, optional `OPENAI_MODEL`)
- `opencode` — OpenCode (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, JSON provider config)
- `hermes` — Hermes agent (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, YAML provider snippet)

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `127.0.0.1` | Local `pmetal serve` host |
| `-p`, `--port` | `8080` | Local `pmetal serve` port |
| `-m`, `--model` | none | Model identifier exposed by `pmetal serve` |
| `--api-key` | `pmetal-local` | API key/token passed to the target harness |
| `--config-only` | `false` | Print environment exports or provider configuration without executing the external binary |
| `EXTRA_ARGS...` | none | Trailing arguments forwarded verbatim to the launched agent CLI |

## Examples

```bash
# Print Claude Code environment exports
pmetal launch claude --port 8080 --model Qwen3-30B --config-only

# Print OpenAI Codex CLI environment exports
pmetal launch codex --port 8080 --config-only

# Print OpenCode JSON provider configuration
pmetal launch opencode --port 8080 --config-only

# Print Hermes YAML provider snippet
pmetal launch hermes --port 8080 --config-only
```
