# pmetal top

Lightweight HTTP HUD polling `/health`, `/v1/models`, and `/metrics` on a running `pmetal serve` instance.

## Usage

```bash
pmetal top [--url <URL>] [--interval <MS>] [--once] [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--url <URL>` | `http://127.0.0.1:8080` | Base URL of the serving instance |
| `--interval <MS>` | `1000` | Polling interval in milliseconds |
| `--once` | `false` | Print one snapshot and exit |
| `--json` | `false` | Emit structured JSON snapshots |

## Examples

```bash
pmetal top --once
pmetal top --url http://127.0.0.1:8080 --once --json
pmetal top --interval 500
```

## See Also

- [pmetal serve](/cli/serve/): Start the HTTP inference server
- [pmetal log](/cli/log/): Inspect redacted request journals
