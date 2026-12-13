# pmetal merge

Merge models with one of 16 CLI merge methods or a YAML merge recipe (`--config`).

Pass `--model-a`, `--model-b`, and `--output` for two-model merges (task-vector methods take a base model with `--base`), or pass `--config recipe.yaml` for N-way merges, Fisher/RegMean, and slice-based frankenmerging. Merging is GPU-accelerated, FP8-aware, and streams large models. The merged model keeps the first model's tokenizer.

## Usage

```bash
pmetal merge \
  --model-a <MODEL_A> \
  --model-b <MODEL_B> \
  --output <OUTPUT> \
  [OPTIONS]

# Or load a full YAML merge recipe (N-way merges, layer slices, custom parameters)
pmetal merge --config recipe.yaml [--output <OUTPUT>] [--dry-run]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--config` | none | YAML merge recipe file (`MergeConfig` format) for N-way merges and layer slices |
| `-a`, `--model-a` | required without `--config` | First model: a path or Hub ID |
| `-b`, `--model-b` | required without `--config` | Second model: a path or Hub ID |
| `-o`, `--output` | required without `--config` | Output directory for the merged model |
| `--method` | `slerp` | Merge method (see Methods) |
| `--base` | none | Base model of the task-vector methods; required by every method but `linear`, `slerp`, `multislerp` and `passthrough` |
| `--t` | `0.5` | Interpolation parameter of `slerp`: `0` is model A, `1` is model B |
| `--weight-a` | `0.5` | Weight of model A in the `linear` and `ties` methods |
| `--weight-b` | `0.5` | Weight of model B in the `linear` and `ties` methods |
| `--density` | `0.5` | Fraction of parameters kept by the sparsifying methods (TIES, DARE, DELLA) |
| `--lambda` | none | Scaling factor for task-arithmetic / TIES / DARE / RAM task vectors |
| `--epsilon` | none | Adaptive pruning window for DELLA (`della`, `della_linear`) |
| `--gamma` | none | Extreme-outlier pruning fraction for `breadcrumbs` |
| `--tall-lambda` | none | TALL-mask threshold multiplier for `consensus` |
| `--min-tasks` | none | Minimum agreeing task vectors for `consensus` |
| `--seed` | none | Random seed for reproducible stochastic masks (DARE, DELLA) |
| `--align-moe-experts` | `false` | Align routed MoE expert permutations before merging |
| `--vocab-mismatch` | `error` | Handling when model vocabularies differ: `error`, `truncate`, or `extend` |
| `--allow-mixed-dtype` | `false` | Allow merging checkpoints with differing parameter dtypes |
| `--dry-run` | `false` | Validate configuration and print merge plan without writing tensors |
| `--dtype` | `bfloat16` | Output dtype: `float32`, `float16` or `bfloat16` |

## Methods

| Method | Description |
|--------|-------------|
| `linear` | Simple weighted averaging |
| `slerp` | Spherical linear interpolation |
| `ties` | Task arithmetic with sparsification and sign consensus |
| `dare_ties` | Random pruning with rescaling (TIES variant) |
| `dare_linear` | Random pruning with rescaling (linear variant) |
| `task_arithmetic` | Task vector arithmetic |
| `della` | Adaptive magnitude-based pruning |
| `della_linear` | Adaptive magnitude pruning (linear variant) |
| `breadcrumbs` | Breadcrumbs merge strategy |
| `breadcrumbs_ties` | Breadcrumbs with TIES sign consensus |
| `model_stock` | Interpolation toward the pre-trained weights by task-vector angle |
| `consensus` | TALL-mask consensus merging |
| `multislerp` | Weighted spherical mean of the models |
| `nearswap` | Per-parameter selection of the value nearest the base |
| `ram` | RAM (Reinforced Agent Merging) |
| `ram_plus` | RAM+ variant |
| `passthrough` | Layer passthrough composition |

A method is spelled with underscores or hyphens, in any case (`dare-ties`). More (`fisher`, `regmean`, layer `slices`) are reachable by setting `MergeConfig.merge_method` or a YAML config directly.

## Examples

```bash
# SLERP merge
pmetal merge \
  --model-a Qwen/Qwen3-0.6B --model-b Qwen/Qwen3-0.6B-Base \
  --output ./merged \
  --method slerp --t 0.5

# TIES merge with sparsification
pmetal merge \
  --model-a ./ft-model-1 --model-b ./ft-model-2 \
  --base Qwen/Qwen3-0.6B-Base --output ./merged \
  --method ties --density 0.5

# DARE-TIES with random pruning
pmetal merge \
  --model-a ./ft-model-1 --model-b ./ft-model-2 \
  --base Qwen/Qwen3-0.6B-Base --output ./merged \
  --method dare_ties --density 0.7
```

## See Also

- [Model Merging](/models/merging/): Detailed merge documentation
- [pmetal fuse](/cli/fuse/): Fold a LoRA adapter into its base model
