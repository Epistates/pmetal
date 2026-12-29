# pmetal fit

Estimate whether a model fits on this Apple Silicon device using `pmetal-core::fit` (re-exported by `pmetal-hub`), with optional quantization and context recommendations.

Reads `config.json` and measured tensor sizes for local directories and cached Hub models, or falls back to heuristic sizing from a Hub model ID without downloading weights.

## Usage

```bash
pmetal fit <MODEL> [--recommend] [--intent <INTENT>] [--context <TOKENS>] [--kv-bits <BITS>] [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--recommend` | `false` | Recommend quantization and context recipes for this device |
| `--intent <INTENT>` | none | Workload intent (`chat`, `coding`, `reasoning`, `train`) |
| `--context <TOKENS>` | intent default | Context length in tokens |
| `--kv-bits <BITS>` | none | KV cache quantization bits (`8`, `4`, `2`) |
| `--json` | `false` | Emit structured JSON receipt |

## Examples

```bash
pmetal fit Qwen/Qwen3-8B-4bit
pmetal fit Qwen/Qwen3-8B-4bit --recommend --intent coding
pmetal fit Qwen/Qwen3-8B-4bit --context 16384 --kv-bits 8 --json
```

## See Also

- [pmetal search](/cli/search/): Search Hugging Face Hub with device fit
- [pmetal memory](/cli/memory/): Memory usage statistics
