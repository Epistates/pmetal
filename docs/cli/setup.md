# pmetal setup

Configure external coding agents to talk to a local PMetal server.

Supports seven agents with ownership-preserving, atomic `0600` config merges and clean `--uninstall` removal: `claude-code`, `codex`, `cursor`, `opencode`, `continue`, `aider`, and `cline`. Secrets are always redacted in `--dry-run` output.

## Usage

```bash
pmetal setup --list
pmetal setup <AGENT> [--apply | --dry-run | --check | --uninstall] [--no-mcp] [--url <URL>] [--model <MODEL>] [--api-key-env <VAR>]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--list` | `false` | List all supported agents and their configuration status |
| `--apply` | `false` | Write changes atomically with mode `0600` |
| `--dry-run` | `false` | Preview planned changes without writing files (secrets redacted) |
| `--check` | `false` | Verify PMetal is configured (exit `1` if missing) |
| `--uninstall` | `false` | Remove only PMetal-owned entries, preserving unrelated settings |
| `--no-mcp` | `false` | Skip configuring the PMetal MCP server entry |
| `--url <URL>` | `http://127.0.0.1:8080` | Base URL of the PMetal server |
| `--model <MODEL>` | `default` | Default model name advertised to the agent |
| `--api-key-env <VAR>` | `PMETAL_API_KEY` | Environment variable holding the optional API key |

## Examples

```bash
pmetal setup --list
pmetal setup claude-code --dry-run
pmetal setup codex --apply --url http://127.0.0.1:8080 --model Qwen/Qwen3-0.6B
pmetal setup cursor --check
pmetal setup aider --uninstall
```

## See Also

- [pmetal doctor](/cli/doctor/): Verify environment and MCP configuration
- [pmetal serve](/cli/serve/): Start the local inference server
