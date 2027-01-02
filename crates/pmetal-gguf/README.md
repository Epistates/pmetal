# pmetal-gguf

Read, write, quantize, and dequantize GGUF checkpoints in Rust. The crate implements GGUF versions 1 through 3 and the ggml block formats used by GGML-family inference runtimes.

It is plain Rust with no GPU or runtime dependency. `pmetal-models` loads GGUF checkpoints through
it, `pmetal-data` builds a tokenizer from the one a file carries, `pmetal-hub` verifies GGUF
downloads and writes the `config.json` they lack, `pmetal-image` and `pmetal-trainer` read quantized
weights through it, and the `pmetal` CLI writes quantized models with it.

## Features

- **Reading**: a parser that checks every count and length against the bytes the file has left and
  every tensor against the file size and alignment, so a hostile or truncated file is an error, not
  an allocation or a panic. `GgufModel` memory-maps a model, including **split** sets
  (`name-00001-of-00003.gguf`), and serves tensor bytes as slices of the mapping.
- **Dequantization**: every tensor type a file can carry (F32/F16/BF16, the integer types,
  Q4_0 to Q8_1, Q2_K to Q8_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, TQ1_0/TQ2_0, MXFP4,
  NVFP4, Q1_0), bit-exact against the reference decoder, parallel over blocks, with AArch64 NEON
  SIMD fast paths (`neon` on `aarch64`).
- **Quantization**: the legacy, K-quant, **IQ1–IQ3** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`,
  `IQ2_S`, `IQ3_XXS`, `IQ3_S` via split-table grid search), IQ4_NL/IQ4_XS, ternary, 1-bit, and
  4-bit float formats, all supporting optional per-channel importance (`imatrix`) weighting.
- **Calibration & path resolution**: `dynamic::KlCalibrationConfig::with_iq_candidates()`,
  `LogitKldMetrics` / `compute_logit_kld_metrics`, and `resolve_gguf_path` (single or split GGUF
  sets, skipping `._*` and `mmproj*` sidecars).
- **Writing**: `GgufBuilder` for small files, `GgufStreamWriter` / `GgufFileWriter` to stream a
  multi-gigabyte model tensor by tensor, atomically.
- **Importance matrices**: `imatrix::IMatrix` reads and writes both formats (the GGUF imatrix
  format of current tools, and the legacy `.dat`); the quantizers take its per-channel weights.
- **Metadata**: tokenizer and `config.json` extraction from `tokenizer.ggml.*` and
  `<arch>.*` keys; `config::GgufArchConfig` reads the architecture parameters, including RoPE
  scaling (from `rope.scaling.*` and the `rope_freqs` / `rope_factors_*` tensors), the sliding
  window, the local rope base and soft caps of Gemma, and the per-layer arrays of Gemma 4, and
  writes the `config.json` for a GGUF-only download.

## Installation

```toml
[dependencies]
pmetal-gguf = "0.14"
```

## Usage

### Round trip in memory

Quantize a tensor, write a GGUF file to bytes, read it back and decode it. `TensorInfo::dimensions`
are row-major, outermost first, as `dequant` takes them.

```rust
use std::io::Cursor;

use pmetal_gguf::{GgmlType, GgufBuilder, GgufContent, dequant, quantize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Two rows of 64 weights, quantized to Q8_0 (blocks of 32).
    let (rows, cols) = (2usize, 64usize);
    let weights: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.05).sin()).collect();
    let packed = quantize::quantize_tensor(&weights, GgmlType::Q8_0, cols, None)?;

    let mut builder = GgufBuilder::with_model("llama", "quantization-fixture");
    builder.add_raw_tensor(
        "blk.0.ffn_up.weight",
        vec![rows as u64, cols as u64],
        GgmlType::Q8_0,
        packed,
    );
    let mut file = Cursor::new(builder.build_to_bytes()?);

    let gguf = GgufContent::read(&mut file)?;
    assert_eq!(gguf.architecture(), Some("llama"));
    let info = gguf.get_tensor_info("blk.0.ffn_up.weight").unwrap();
    let raw = gguf.read_tensor_data(&mut file, "blk.0.ffn_up.weight")?;
    let shape: Vec<i32> = info.dimensions.iter().map(|&d| d as i32).collect();
    let decoded = dequant::dequantize(&raw, info.dtype, &shape)?;

    let worst = weights.iter().zip(&decoded).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst < 0.01);
    Ok(())
}
```

### Reading GGUF Files

```rust,no_run
use pmetal_gguf::GgufContent;

fn inspect(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let gguf = GgufContent::from_file(path)?;

    println!("Architecture: {:?}", gguf.architecture());
    println!("Context length: {:?}", gguf.get_u64("llama.context_length"));

    for name in gguf.tensor_names() {
        if let Some(info) = gguf.get_tensor_info(name) {
            println!("{name}: {:?}", info.dimensions);
        }
    }
    Ok(())
}
```

### Loading a model, split or not

`GgufModel` opens any shard of a split set, presents one tensor namespace and borrows tensor bytes
from the mapping; `dequantize_into` decodes straight into your buffer.

```rust,no_run
use pmetal_gguf::{GgufModel, dequant};

fn load(path: &str, name: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let model = GgufModel::open(path)?;
    let info = model.tensor_info(name).ok_or("tensor not present in this model")?;
    let shape: Vec<i32> = info.dimensions.iter().map(|&d| d as i32).collect();

    let mut weights = vec![0.0f32; info.n_elements()];
    dequant::dequantize_into(model.tensor_data(name)?, info.dtype, &shape, &mut weights)?;
    Ok(weights)
}
```

### Writing a quantized model

Declare the tensors, then supply them one at a time; the file appears atomically when finished.

```rust,no_run
use std::collections::BTreeMap;

use pmetal_gguf::{GgmlType, GgufFileWriter, MetadataValue, TensorInfo, quantize};

fn write(path: &str, weights: &[f32], rows: usize, cols: usize) -> Result<(), Box<dyn std::error::Error>> {
    let mut metadata = BTreeMap::new();
    metadata.insert("general.architecture".to_string(), MetadataValue::String("llama".into()));

    // `importance` is optional: one weight per input channel (column).
    let quantized = quantize::quantize_tensor(weights, GgmlType::Q4K, cols, None)?;

    let tensors = vec![TensorInfo::new("blk.0.ffn_up.weight", vec![rows as u64, cols as u64], GgmlType::Q4K)];
    let mut file = GgufFileWriter::create(path, &metadata, tensors, 32)?;
    file.write_tensor("blk.0.ffn_up.weight", &quantized)?;
    file.finish()?;
    Ok(())
}
```

For small files `GgufBuilder::with_model(..)` collects everything in memory and writes it with
`write_file` (atomic) or `build_to_bytes`.

### Weighting the quantization by an importance matrix

An importance matrix holds, per weight matrix, the mean squared activation of each input channel
over calibration text. `quantize_tensor` takes it as `importance` (one weight per input channel,
or one run of them per slice for a stack of experts) and minimises the importance-weighted error
instead of the plain one. `IMatrix::save_gguf` writes the GGUF imatrix format (the sums and token
counts, per expert), `IMatrix::load` reads it back or the legacy format.

```rust
use pmetal_gguf::{GgmlType, imatrix::IMatrix, quantize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (rows, cols) = (4usize, 64usize);
    let weights: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.37).sin()).collect();

    // Measured elsewhere: 512 tokens, the last 16 channels twice as loud as the rest.
    let mean_sq: Vec<f32> = (0..cols).map(|j| if j >= 48 { 2.0 } else { 1.0 }).collect();
    let mut measured = IMatrix::new();
    measured.insert_measured("blk.0.ffn_up.weight".into(), mean_sq, vec![512.0]);

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("imatrix.gguf");
    measured.save_gguf(&path)?;
    let loaded = IMatrix::load(&path)?;

    let importance = loaded.importance("blk.0.ffn_up.weight").unwrap();
    let packed = quantize::quantize_tensor(&weights, GgmlType::Iq4Nl, cols, Some(&importance))?;
    assert_eq!(packed.len(), rows * cols / 32 * 18);
    Ok(())
}
```

### KL-calibrated dynamic quantization and architecture config extraction

```rust
use pmetal_gguf::{
    GgmlType, GgufBuilder, GgufContent, MetadataValue,
    config::GgufArchConfig,
    dynamic::{DynamicQuantizationConfig, DynamicQuantizer, KlCalibrationConfig},
};
use std::io::Cursor;

let quantizer = DynamicQuantizer::new(DynamicQuantizationConfig::default(), None);
let weights: Vec<f32> = (0..128).map(|i| (i as f32 * 0.03).sin()).collect();
let cal = quantizer.calibrate_tensor(
    "blk.0.attn_q.weight",
    &weights,
    &[4, 32],
    &KlCalibrationConfig::default(),
);
assert!(matches!(cal.quant_type, GgmlType::Q8K | GgmlType::Q6K | GgmlType::Q5K | GgmlType::Q4K | GgmlType::Q3K | GgmlType::Q2K));

let mut builder = GgufBuilder::with_model("llama", "quantization-fixture");
builder.add_metadata("llama.context_length", MetadataValue::Uint32(4096));
let mut cursor = Cursor::new(builder.build_to_bytes().unwrap());
let content = GgufContent::read(&mut cursor).unwrap();
let arch = GgufArchConfig::from_gguf(&content).unwrap();
assert_eq!(arch.max_position_embeddings, Some(4096));
```

## Tensor types

All standard types decode. `quantize::quantize_tensor` encodes every float, legacy, K-quant,
IQ1–IQ4, ternary, 1-bit, and 4-bit float format listed below (with `imatrix` weighting).

| Family | Types | Bits/weight | Encode |
|--------|-------|-------------|--------|
| Float / integer | F32, F16, BF16, F64, I8..I64 | 8 to 64 | F32, F16, BF16 |
| Legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 | 4.5 to 9 | all |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K | 2.6 to 9.1 | all |
| IQ | IQ1_S, IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL, IQ4_XS | 1.6 to 4.5 | all |
| Ternary / 1-bit | TQ1_0, TQ2_0, Q1_0 | 1.1 to 2.1 | all |
| 4-bit float | MXFP4, NVFP4 | 4.25, 4.5 | both |

The repacked layouts (`Q4_0_4_4` and friends) interleave rows for a particular kernel and are not
decoded.

## Modules

| Module | Description |
|--------|-------------|
| `reader` | GGUF header parsing and validation (`GgufContent`) |
| `dequant`, `neon` | Tensor dequantization and AArch64 NEON SIMD block fast paths |
| `quantize`, `iq_encode` | Quantization (incl. IQ1–IQ3 split-table grid encoders), importance weighting, row-length fallbacks |
| `dynamic` | Per-tensor type selection, bit-budget allocation, and KL calibration (`KlCalibrationConfig::with_iq_candidates`) |
| `imatrix` | Importance matrix: read and write, legacy `.dat` and GGUF |
| `k_quants`, `iq_quants` | Block formats |
| `tokenizer` | Tokenizer metadata extraction |
| `config` | `GgufArchConfig`: architecture parameters, RoPE scaling and per-layer facts, as a typed value or a `config.json` |
| *(re-exported)* | `GgufModel`, `first_shard_path`, `resolve_gguf_path`, `GgufPathResolution`, `LogitKldMetrics`, `compute_logit_kld_metrics`, `GgufContent`, `GgufReadError`, `GgufVersion`, `MAX_*` format limits, `types::*` (`GgmlType`, `MetadataValue`, `MetadataValueType`, `TensorInfo`, `TensorSizeError`, `FileType`, `keys`), and GGUF writers (`GgufBuilder`, `GgufFileWriter`, `GgufStreamWriter`) |

## Feature flags

None.

## Requirements

- Rust 1.95 or later; any platform

## License

MIT OR Apache-2.0
