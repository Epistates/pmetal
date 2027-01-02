# pmetal-data

Read training datasets, apply model-specific chat templates, and prepare token batches for PMetal training and evaluation.

## Overview

The data pipeline normalizes input records, renders conversations with the checkpoint’s chat template, and tokenizes the resulting text. Sequence packing combines examples into batches to reduce padding.

`pmetal-trainer`, `pmetal-models`, `pmetal-serve`, `pmetal-speech`, `pmetal-ffi`, the `pmetal` CLI, and the Python bindings use it for datasets, tokenizers, chat templates, and image preprocessing. Inference-only crates enable `runtime` without `datasets` to drop Arrow, Parquet, CSV, `flate2`, and `memmap2`. It depends on `pmetal-core`, `pmetal-gguf`, and (with `runtime`) `pmetal-runtime`.

## Tokenizer compatibility

| Checkpoint | Encoding and decoding | Source spans for training |
| --- | --- | --- |
| Canonical `tokenizer.json` v2.0 | `tokenizers 1.0` | Verified byte-level reconstruction or matching v1.0 companion at `tokenizer-compat/tokenizer.json` |
| Version 1.0 & reconstructed GGUF | `tokenizers-legacy` (`0.23.2`) | Native offsets |

`pmetal-data` is the sole workspace crate retaining `tokenizers-legacy`, isolated behind
`TokenizerEngine` (`Tokenizer::inner().canonical()` / `.legacy()`) for SentencePiece/WordPiece/BERT
training byte offsets that `tokenizers 1.0` omits. Use `Tokenizer::from_model_dir` to apply the
checkpoint's special tokens and BOS policy, `encode_with_special_tokens_bounded` /
`encode_pairs_bounded` to cap token lengths cleanly without leaking prior padding state, and
`IncrementalDecoder` for UTF-8-safe streaming token decoding without split-codepoint `U+FFFD`.

## Supported Formats

The format is detected from a row's columns (structured layouts first) or
named explicitly; custom columns override both.

| Format | Description | Example |
|--------|-------------|---------|
| **Messages** | Chat format (content parts, tool calls, `tools`, per-message `weight`) | `{"messages": [...]}` |
| **ShareGPT** | Conversation format | `{"conversations": [...]}` |
| **Alpaca** | Instruction format | `{"instruction": ..., "input": ..., "output": ...}` |
| **Prompt/completion** | Strings or message lists (`prompt`/`question`/`query`/`input` + `completion`/`response`/`output`/`answer`); only the completion trains | `{"prompt": ..., "completion": ...}` |
| **Reasoning** | Problem, thinking, solution | `{"problem": ..., "thinking": ..., "solution": ...}` |
| **Text** | Raw text (`text` or `content`), trained whole | `{"text": "..."}` |
| **Custom** | Explicit column mapping (`DatasetFormat::Custom`) | `text_column`, `text_columns`, `prompt_column`, `response_column` |
| **Embedding** | Contrastive pairs or triplets (`EmbeddingDataset`) | `{"text_a": ..., "text_b": ..., "label": 0.9}` or `{"anchor": ..., "positive": ..., "negative": ...}` |

Rows come from JSONL, JSON, Parquet, Arrow (IPC file or stream) and CSV/TSV
files, or from a directory: a Hugging Face dataset repository's `train` split,
every shard in order (`rows::RowReader`).

For JSON, use a top-level array of examples, a single example, or a wrapper
named `data`, `rows`, `train`, `examples`, `items`, `instances`, `records`,
`samples` or `dataset`. Other array-valued fields stay inside their example.
For instance, a single object with two `messages` is one training example.
For large JSON datasets use JSONL to read one line at a time. Parquet, Arrow
and CSV readers keep a columnar batch and convert each requested row on demand.

## Features

- **Sequence Packing**: First-fit / best-fit decreasing, block-diagonal masks, per-document positions, padding
- **Response Masking**: The loss covers the assistant's turns (or the completion) only, cut from token offsets
- **Resumable Loading**: Epoch order is a function of the seed; `state()` / `restore()` resume mid-epoch; ranks shard equally
- **Length-Grouped Batching, Mixing, Deduplication**: `DataLoader::with_length_grouping`, `TrainingDataset::mix`, `dedup`
- **Embedding Datasets**: `EmbeddingDataset` auto-detects pair (`text_a`/`text_b`, `sentence1`/`sentence2`, `query`/`positive`) and triplet (`anchor`/`positive`/`negative`) JSONL files for `EmbeddingTrainer`
- **Streaming Corpora**: `streaming::tokenize_corpus` and a resumable shard reader for pretraining
- **Tokenizer Integration**: HuggingFace tokenizers, including the tokenizer a GGUF-only checkpoint carries in its metadata (`gguf_tokenizer::build_tokenizer`)
- **Chat templates**: a model's own Jinja template, executed as shipped (`jinja_chat`), with built-in renderings for base models; `ReasoningSplitter` and `StreamFormatter` separate a thinking model's reasoning from its answer in a token stream
- **Image and video preprocessing**: fixed-size and SigLIP, Gemma 4 patch-budget, Llama 3.2 Vision tiled, `Llama4ImageProcessor`, Qwen 3.5 image/video, and `GlimmerVideoProcessor` on a Pillow-exact resampler (`pillow_resample`)
- **Sampling presets**: stop tokens and the sampling defaults a model family's card recommends (`inference_config`)

## Installation

```toml
[dependencies]
pmetal-data = "0.14"
```

## Usage

### Packing and batching, no tokenizer needed

A dataset is a list of token-id samples; the packer first-fit packs them into fixed-length rows
with block-diagonal masks, and the loader batches them.

```rust
use pmetal_data::{DataLoader, DataLoaderConfig, PackerConfig, Sample, SequencePacker, TrainingDataset};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Eight samples of 100, 200, ... 800 tokens.
    let samples: Vec<Sample> = (1..=8u32).map(|n| Sample::new((0..n * 100).collect())).collect();
    let dataset = TrainingDataset::from_samples(samples);

    let packer = SequencePacker::new(PackerConfig::with_max_length(1024));
    let (rows, stats) = packer.pack_with_stats(dataset.samples())?;
    assert!(rows.len() < dataset.len());
    assert_eq!(stats.num_sequences, 8);

    let config = DataLoaderConfig::builder()
        .batch_size(4)
        .max_seq_len(1024)
        .shuffle(false)
        .build();
    let mut loader = DataLoader::new(dataset, config, None);
    let mut batches = 0;
    while let Some(batch) = loader.next_batch() {
        assert_eq!(batch.input_ids.shape(), [batch.batch_size as i32, batch.seq_len as i32]);
        batches += 1;
    }
    assert_eq!(batches, 2);
    Ok(())
}
```

### Basic Dataset Loading

```rust,no_run
use pmetal_data::{DataLoader, DataLoaderConfig, DatasetFormat, Tokenizer, TrainingDataset};

fn load(model_dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tokenizer = Tokenizer::from_model_dir(model_dir)?;

    let dataset = TrainingDataset::from_jsonl_tokenized(
        "train.jsonl",
        &tokenizer,
        DatasetFormat::Auto,
        2048,
        None, // chat template
        None, // custom column config
    )?;

    let config = DataLoaderConfig::builder()
        .batch_size(4)
        .max_seq_len(2048)
        .shuffle(true)
        .pad_token_id(tokenizer.pad_token_id().unwrap_or(0))
        .build();

    let mut loader = DataLoader::new(dataset, config, None);
    while let Some(batch) = loader.next_batch() {
        // batch.input_ids, batch.attention_mask, batch.labels
        let _ = batch.seq_len;
    }
    Ok(())
}
```

### Loading With Options

```rust,no_run
use pmetal_data::chat_templates::detect_chat_template;
use pmetal_data::{AssistantLoss, DatasetLoadOptions, Tokenizer, TrainingDataset};

fn load(model_dir: &str) -> Result<TrainingDataset, Box<dyn std::error::Error>> {
    let tokenizer = Tokenizer::from_model_dir(model_dir)?;
    let template = detect_chat_template(std::path::Path::new(model_dir), "Qwen/Qwen3-0.6B");

    // A file, or a directory of shards; any container; format detected.
    Ok(TrainingDataset::load(
        "data/",
        &tokenizer,
        &DatasetLoadOptions::new(2048)
            .template(Some(&template))
            .assistant_loss(AssistantLoss::AllTurns),
    )?)
}
```

### With Sequence Packing

```rust,no_run
use pmetal_data::{PackerConfig, SequencePacker, TrainingDataset};

fn pack(dataset: &TrainingDataset) -> Result<(), Box<dyn std::error::Error>> {
    let packer = SequencePacker::new(PackerConfig::with_max_length(2048));
    let (rows, stats) = packer.pack_with_stats(dataset.samples())?;
    println!(
        "{} sequences -> {} packed rows, {:.1}% efficiency",
        stats.num_sequences,
        rows.len(),
        stats.efficiency * 100.0
    );
    Ok(())
}
```

### Embedding Pair & Triplet Datasets

```rust
use pmetal_data::EmbeddingDataset;
use std::io::Write;

let dir = tempfile::tempdir().unwrap();
let path = dir.path().join("pairs.jsonl");
let mut f = std::fs::File::create(&path).unwrap();
writeln!(f, r#"{{"text_a": "rust metal gpu", "text_b": "apple silicon metal compute", "label": 0.9}}"#).unwrap();

match EmbeddingDataset::from_jsonl(&path).unwrap() {
    EmbeddingDataset::Pairs(pairs) => {
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].label, Some(0.9));
    }
    EmbeddingDataset::Triplets(_) => unreachable!(),
}
```

### Chat Template Application

`detect_chat_template` reads the model's own Jinja template (`chat_template.jinja`,
`tokenizer_config.json`, or a GGUF's `tokenizer.chat_template`) and renders every conversation
with it, as `apply_chat_template` does, so a model is trained on the text it is served. A
checkpoint with no template (a base model) is rendered in the conventional format of its family.

```rust,no_run
use std::path::Path;

use pmetal_data::Tokenizer;
use pmetal_data::chat_templates::{Message, TrainingSampleBuilder, detect_chat_template};

fn format(model_dir: &Path) -> pmetal_core::Result<(Vec<u32>, Vec<i64>)> {
    let template = detect_chat_template(model_dir, "Qwen/Qwen3-0.6B");
    let tokenizer = Tokenizer::from_model_dir(model_dir)?;

    // Every assistant turn is a response span; the labels are -100 everywhere else.
    TrainingSampleBuilder::new(template).build_tokenized(
        &[Message::user("Route: My invoice is incorrect."), Message::assistant("BILLING")],
        &tokenizer,
        2048,
    )
}
```

A tokenizer also reports the span of the text each token covers
(`Tokenizer::encode_with_offsets`) and encodes a dataset in parallel (`encode_batch`).

## Modules

| Module | Features | Description |
|--------|----------|-------------|
| `dataset`, `rows` | `datasets` | `TrainingDataset`, `EmbeddingDataset`, loading/mixing/dedup, and columnar container readers (JSONL, JSON, Parquet, Arrow, CSV, shard dirs) |
| `doc_ingest`, `calibration`, `streaming` | `datasets` | Raw document ingestion, imatrix calibration token chunks, and resumable pretraining shards |
| `dataloader`, `packing` | `runtime` + `datasets` | Batching, sharding, resumable epochs, and runtime sequence packing |
| `pack_plan` | *(always)* | Pure-`std` sequence packing planner (`PackPlan`, `OverlongPolicy`, `plan_bins`, `cu_seqlens`) |
| `chat_templates`, `jinja_chat` | *(always)* | Conversation formatting, response masks, and upstream Jinja execution |
| `tokenizer`, `gguf_tokenizer` | *(always)* | `Tokenizer`, `TokenizerEngine`, `IncrementalDecoder`, and GGUF tokenizer reconstruction |
| `stream_format`, `infer_stream`, `inference_config` | *(always)* | Reasoning/answer stream splitting, `pmetal infer` output parsing, and per-family sampling presets |
| `image_processing`, `qwen_vl_processing`, `glimmer_image`, `pillow_resample` | `runtime` | Vision and video preprocessing (`Llama4ImageProcessor`, `GlimmerVideoProcessor`, Pillow-exact resampling) |

## Feature flags

`default = ["runtime", "datasets"]`. Inference-only crates use `default-features = false, features = ["runtime"]` to omit Arrow, Parquet, CSV, `flate2`, and `memmap2`.

| Feature | Default | Description |
|---------|---------|-------------|
| `runtime` | yes | Enables `pmetal-runtime` batching, packing, and vision/video preprocessing (`dataloader`, `packing`, `image_processing`, `qwen_vl_processing`, `glimmer_image`) |
| `datasets` | yes | Enables Arrow, Parquet, CSV, `flate2`, and `memmap2` readers (`dataset`, `rows`, `doc_ingest`, `calibration`, `streaming`) |

## Requirements

- Rust 1.95 or later
- With `default-features = false`: builds on any platform (no `pmetal-runtime` or Arrow dependency)
- With `runtime`: Apple Silicon Mac (batches are `pmetal-runtime` arrays)

## License

MIT OR Apache-2.0
