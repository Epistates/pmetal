# pmetal log

Inspect `pmetal serve` request journals with automatic redaction of API keys, bearer tokens, and secret fields.

## Usage

```bash
pmetal log [--path <PATH>] [--tail <N>] [--follow] [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--path <PATH>` | auto-detected | Path to the JSONL request journal or log file |
| `--tail <N>` | `50` | Number of trailing lines to print |
| `--follow` | `false` | Stream appended lines until interrupted |
| `--json` | `false` | Emit each entry as JSON |

## Examples

```bash
pmetal log --tail 20
pmetal log --path serve-journal.jsonl --json
pmetal log --tail 50 --follow
```

## See Also

- [pmetal top](/cli/top/): Live serving metrics HUD
- [pmetal doctor](/cli/doctor/): Environment diagnostics
