# pmetal doctor

Run structured environment, hardware, Metal library, memory, disk, proxy, port, and MCP config diagnostics.

Exits `0` when all checks pass, `2` when warnings are present with no failures, and `1` when any check fails.

## Usage

```bash
pmetal doctor [--json] [--port <PORT>]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--json` | `false` | Emit diagnostic report as JSON |
| `--port <PORT>` | `8080` | Local serving port to check for conflicts |

## Checks

- **platform**: macOS on Apple Silicon (`aarch64`)
- **metal**: Metal GPU availability and recommended working set
- **metallib**: `mlx.metallib` location and validation
- **memory**: Unified memory total and headroom
- **disk**: Free disk space on the Hub cache directory
- **hf_token**: Hugging Face token presence (never echoed)
- **proxy_loopback**: `NO_PROXY` covers `127.0.0.1` and `localhost` when an HTTP proxy is set
- **port**: Loopback bind availability on the target serve port
- **mcp_config**: Syntax and structure of `~/.pmetal/mcp.json`

## Examples

```bash
pmetal doctor
pmetal doctor --json
pmetal doctor --port 8080
```

## See Also

- [pmetal info](/cli/info/): Detailed hardware capabilities
- [pmetal start](/cli/start/): Preflight readiness check and launcher
