# pmetal info

Show device information: GPU, ANE, bandwidth and NAX capabilities.

Displays detailed information about your Apple Silicon hardware and about this build of PMetal.

## Usage

```bash
pmetal info [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--json` | `false` | Print the report as JSON |

## Output

Shows:

- **GPU family** (Apple7 to Apple10)
- **Device tier** (Base/Pro/Max/Ultra)
- **GPU core count**
- **ANE core count** and availability
- **NAX and Metal 4 / 4.1 readiness** (M5 / Apple10 and later, including MLX 0.33 NAX JIT alignment)
- **Memory bandwidth** (GB/s, with measured-vs-fallback source)
- **Metal features** (dynamic caching, mesh shaders)
- **UltraFusion topology** (Ultra chips)
- **UltraFusion local executor scaffold** (Ultra chips): per-die slices, local stage count, and heuristic interconnect bandwidth
- **Environment**: the Hub cache directory, whether Hub offline mode is on (`HF_HUB_OFFLINE`), the log directory, and the optional features this build was compiled with (`--json` carries them under `environment`)

## Examples

```bash
pmetal info
pmetal info --json
```

## See Also

- [pmetal memory](/cli/memory/): Memory usage details
- [Hardware Support](/hardware/apple-silicon/): Full hardware matrix
