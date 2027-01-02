# pmetal-lora

Train low-rank adapters against frozen or quantized model weights on Apple Silicon. Configure the target projections, rank, scaling, and initialization for each run.

## Overview

Low-Rank Adaptation (LoRA) attaches trainable parameters to selected projections of a supported base model. Quantized LoRA (QLoRA) keeps the frozen weights quantized. Check the architecture and checkpoint format before selecting an adapter configuration.

`pmetal-trainer` trains the models built here, and the `pmetal` CLI and the Python bindings reach it through the trainer. It builds on `pmetal-models` (the `DynamicModel` it adapts), `pmetal-cache` and `pmetal-runtime`, where the adapter itself lives as a property of `Linear`.

## Features

- **LoRA, rsLoRA and DoRA**: configurable rank, alpha and target modules; the default adapts every linear layer (attention and MLP)
- **Initializations**: standard, PiSSA, OLoRA and LoftQ, each tested against its paper's definition
- **Routed experts**: one adapter per expert (rank `r / top_k`) on MoE architectures exposing `visit_experts_mut` (Qwen3-MoE, Qwen3Next, DeepSeek, Nemotron-H, MiniCPM5-MoE, MiniMax-M3, Step-5, Kimi-Linear, Mistral 4, and `moe_common` families), persisting effective per-expert `alpha_pattern` into `adapter_config.json`
- **QLoRA**: packs dense linear projections and stacked routed MoE expert projections (`visit_experts_mut`) into NF4, NVFP4, MXFP4, or 8-bit MLX affine gather-quantized weights; already-packed ModelOpt NVFP4/FP8 weights train with no dense copy
- **QAT (Quantization-Aware Training)**: STE fake quantization during training (`QatConfig`, `attach_qat_to_model`, `detach_qat_from_model`, `set_model_qat_enabled`) with optional warmup delay
- **Nearly every dispatched architecture** (encoders included; `Lfm2` and `MuseGlimmer` are inference-only with `supports_lora: false`)
- **PEFT layout**: full round-trip `adapter_config.json` + `adapter_model.safetensors`, including `rank_pattern`, `alpha_pattern`, `modules_to_save`, `bias`, and `compute_dtype` via `AdapterOptions` / `AdapterHandle`
- **Packed sequences & varlen SDPA**: `forward_with_positions` keeps packed documents separate, and `TrainableModel::supports_varlen_packed_sdpa` (delegated through `AdaptedModel` to `DynamicModel`) omits $O(T^2)$ dense block-diagonal masks via `with_packed_cu_seqlens`
- **Merge and unmerge** of the adapter into the base weights

## Installation

```toml
[dependencies]
pmetal-lora = "0.14"
```

## Usage

The adapter's configuration round-trips through the PEFT layout without any weights:

```rust
use pmetal_core::LoraConfig;
use pmetal_lora::peft::{adapter_base_model, lora_config_from_peft, peft_config};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = LoraConfig::builder()
        .r(8)
        .alpha(16.0)
        .use_rslora(true)
        .target_modules(vec!["q_proj".into(), "v_proj".into()])
        .build();

    // What goes in `adapter_config.json`...
    let json = peft_config(&config, &config.target_modules, Some("Qwen/Qwen3-0.6B"));
    assert_eq!(json["peft_type"], "LORA");
    assert_eq!(adapter_base_model(&json).as_deref(), Some("Qwen/Qwen3-0.6B"));

    // ...and what reading it back gives.
    let back = lora_config_from_peft(&json)?;
    assert_eq!((back.r, back.alpha, back.use_rslora), (8, 16.0, true));
    Ok(())
}
```

### Configuring Quantization-Aware Training (QAT)

`QatConfig::from_name` wires any built-in `QuantScheme` (`int4`, `int4-sym`, `int8`, `nf4`, `nf4-dq`, `nvfp4`, `mxfp4`) for STE fake quantization during fine-tuning:

```rust
use pmetal_lora::qat::QatConfig;

let qat = QatConfig::from_name("mxfp4", 32, 0.5).unwrap();
assert_eq!(qat.scheme.name(), "mxfp4");
assert_eq!(qat.scheme.group_size(), 32);
assert_eq!(qat.delay_fraction, 0.5);
```

### Basic LoRA Training

`from_pretrained` takes a **local directory**; resolve HuggingFace ids with
`pmetal_hub::download_model` first.

```rust,no_run
use pmetal_runtime::compat::Array;
use pmetal_core::LoraConfig;
use pmetal_lora::{DynamicLoraModel, TrainableModel};

fn train(model_dir: &str, batches: &[Array]) -> Result<(), Box<dyn std::error::Error>> {
    let config = LoraConfig::builder()
        .r(16)
        .alpha(16.0)
        .dropout(0.0)
        .build();

    let mut model = DynamicLoraModel::from_pretrained(model_dir, config)?;

    for input_ids in batches {
        let _logits = model.forward(input_ids, None)?;
        // Compute loss and backprop...
    }

    // A PEFT adapter directory: adapter_model.safetensors + adapter_config.json.
    model.save_adapter("output", Some(model_dir))?;
    Ok(())
}
```

### QLoRA

Pack the base before the adapters go on. NF4 is the QLoRA paper's data type; `Fp4` (NVFP4),
`Mxfp4` (OCP MXFP4) and `Int8` run MLX's fused quantized matmul.

```rust,no_run
use pmetal_core::LoraConfig;
use pmetal_lora::{DynamicLoraModel, QLoraConfig, QLoraScheme, TrainableModel};

fn qlora(model_dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    let qlora = QLoraConfig {
        scheme: QLoraScheme::Nf4,
        group_size: 64,
        double_quant: true,
    };
    let (model, packed) =
        DynamicLoraModel::from_pretrained_quantized(model_dir, LoraConfig::default(), &qlora)?;
    println!(
        "{} projections packed, {} -> {} bytes",
        packed.packed, packed.dense_bytes, packed.packed_bytes
    );
    model.save_adapter("output", Some(model_dir))?;
    Ok(())
}
```

### Loading Trained Adapters

```rust,no_run
use pmetal_runtime::compat::Array;
use pmetal_lora::{DynamicLoraModel, TrainableModel};

fn infer(model_dir: &str, input_ids: &Array) -> Result<Array, Box<dyn std::error::Error>> {
    // Build the model from the adapter's own config, then fill the adapters.
    let config = pmetal_lora::peft::lora_config_from_peft(&serde_json::from_str(
        &std::fs::read_to_string("output/adapter_config.json")?,
    )?)?;
    let mut model = DynamicLoraModel::from_pretrained(model_dir, config)?;
    model.load_lora_weights("output")?;

    Ok(model.forward(input_ids, None)?)
}
```

Adapters are saved and read in the layout `peft` uses: `PeftModel.from_pretrained(base, "output")`
loads one trained here, and `peft_spec_from_json`, `AdapterHandle::from_dir`, and
`AdaptedModel::attach_with_options` / `attach_quantized_with_options` load PEFT adapters including
`rank_pattern`, `alpha_pattern`, `modules_to_save`, `bias` (`none`/`all`/`lora_only`), and
`compute_dtype` (only the legacy uniform helper `lora_config_from_peft` refuses per-module maps).
Earlier `lora_weights.safetensors` files still load.

## Architecture Support

`DynamicLoraModel` wraps an `AdaptedModel` around `DynamicModel`, so fine-tuning trains the same
forward pass `pmetal infer` and `pmetal serve` run (`Lfm2` and `MuseGlimmer` are inference-only).
`quantize_base` packs both dense projections and stacked routed MoE experts (`visit_experts_mut`)
into MLX affine gather-quantized weights (4-bit for `nf4`/`fp4`/`mxfp4`, 8-bit for `int8`), leaving
only `lm_head`, MoE routers, non-divisible widths, and already-packed FP8/ModelOpt weights as loaded.

## Configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| `r` | LoRA rank | 16 |
| `alpha` | Scaling factor | 32.0 |
| `dropout` | Dropout rate | 0.0 |
| `target_modules` | Projections to adapt; empty (or `all-linear`) adapts every linear layer and supported routed experts except `lm_head` and MoE routers | empty |
| `use_rslora` | Scale by `alpha / sqrt(r)` | false |
| `use_dora` | Weight-decomposed LoRA (dense projections; `dora_row_norms`, `dora_scale_factor`, `DORA_EPS`) | false |
| `init_lora_weights` | `true` (A random, B zero), `pissa`, `olora`, `loftq` | `true` |
| `bias` | `none`, `all`, or `lora_only` | `none` |
| `loraplus_lr_ratio` | Optional LoRA+ learning-rate multiplier on matrix `B` | none |
| `tune_vision`, `tune_projector`, `tune_language` | VLM component LoRA scope toggles | `true` |

## Modules

| Module | Description |
|--------|-------------|
| `adapted` | `AdaptedModel` (`attach_with_options`, `attach_quantized_with_options`, `into_inner`, `supports_varlen_packed_sdpa`) |
| `peft` | PEFT layout: `adapter_config.json`, `peft_spec_from_json`, `lora_config_from_peft`, `parse_lora_tensor_name`, `resolve_peft_param_key` |
| `qat` | Quantization-Aware Training (`QatConfig`, `QatReport`, `attach_qat_to_model`, `detach_qat_from_model`, `set_model_qat_enabled`) |
| *(re-exported)* | `DynamicLoraModel`, `FullFineTune`, `TrainableModel`, `AdapterOptions`, `AdapterHandle`, `LoraSide`, `LoraError`, `QLoraConfig`, `QLoraScheme`, `PackedBase`, `NF4_CODEBOOK`, `quantize_base`, `QatConfig`, `QatReport`, `QuantScheme`, `Nf4QuantScheme`, `Nvfp4QuantScheme`, `Mxfp4QuantScheme`, `AffineQuantScheme`, `CodebookQuantScheme`, `Int4SymmetricScheme`, `QatState`, `builtin_quant_scheme` |

## Feature flags

None.

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon

## License

MIT OR Apache-2.0
