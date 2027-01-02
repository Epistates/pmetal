# pmetal verify

Check checkpoint structure before loading weights.

`pmetal verify` checks metadata, shard presence, and file sizes without reading every tensor. To validate downloaded weights against Hub digests, use [`pmetal download --verify-sha256`](download.md).

## Usage

```bash
pmetal verify <MODEL> [--json]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `<MODEL>` | required | A model directory, or a Hub model ID with a copy in the Hub cache |
| `--json` | `false` | Print the report as JSON |

## What is checked

- Weights of one format (safetensors, GGUF or PyTorch) are present, and every shard the weight
  index names exists.
- Each safetensors file is exactly as long as its header says; each GGUF set is complete, with every
  tensor inside its file.
- `config.json` is readable JSON (GGUF carries its own configuration, so it needs none).

## Output

A summary of the format, the files, their size and the tensor count, then each problem and warning,
and a verdict. With `--json`, the same as a JSON object (`complete`, `loadable`, `format`,
`weight_files`, `weight_bytes`, `tensors`, `problems`, `warnings`).

The exit status is `0` for a complete model and `1` for an incomplete or damaged one, so
`pmetal verify ./model && pmetal infer ...` works in a script.

## Examples

```bash
# A directory
pmetal verify ./output/fused

# A cached Hub model, as JSON
pmetal verify Qwen/Qwen3-0.6B --json
```

## See Also

- [pmetal download](/cli/download/): Fetch a model (it verifies what it downloads)
- [pmetal info](/cli/info/): The device and the build
