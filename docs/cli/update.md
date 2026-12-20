# pmetal update

Check whether a newer PMetal release is available on GitHub and print safe, non-destructive upgrade instructions.

Never overwrites the running binary or executes remote scripts automatically.

## Usage

```bash
pmetal update [--check] [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--check` | `false` | Check version status without modifying anything |
| `--json` | `false` | Emit version-check report as JSON |

## Examples

```bash
pmetal update --check
pmetal update --check --json
```

## See Also

- [pmetal info](/cli/info/): Current build and hardware info
- [pmetal doctor](/cli/doctor/): Verify installation health
