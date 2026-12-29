# pmetal-data

Dataset loading and preprocessing for LLM training.

## Overview

This crate provides data loading, preprocessing, and batching utilities optimized for LLM fine-tuning. It supports multiple dataset formats and includes advanced features like sequence packing and chat template application.

`pmetal-trainer`, `pmetal-models`, `pmetal-serve`, the `pmetal` CLI and the Python bindings use it for datasets, tokenizers, chat templates and image preprocessing. It depends on `pmetal-core`, `pmetal-gguf` (GGUF tokenizers) and `pmetal-runtime` (batches are runtime arrays).

## Tokenizer compatibility

| Checkpoint | Encoding and decoding | Source spans for training |
| --- | --- | --- |
| Canonical `tokenizer.json` version 2.0 | Tokenizers 1.x | Verified byte-level reconstruction or a matching version 1.0 companion at `tokenizer-compat/tokenizer.json` |
| Version 1.0 and reconstructed GGUF | Tokenizers 0.23 | Native offsets |

Use `Tokenizer::from_model_dir` to apply the checkpoint's special tokens and BOS
policy. Use `Tokenizer::chat_template` for its default and tool-use templates.
The offset API rejects rows when reconstruction cannot account for the original
text or the companion produces different token IDs. Plain inference does not
require an offset companion.

Serialized legacy tokenizers can retain a previous batch's padding and
truncation settings. Loading a snapshot clears those settings for encoding,
offset calculation and pair processing. Apply limits with
`encode_with_special_tokens_bounded` or `encode_pairs_bounded`. The latter
tokenizes a shared query once and clips each document within the pair
template. Construct padding and attention masks together after tokenization.

For Rust callers, `Tokenizer::inner()` now returns a `TokenizerEngine`.
Use `.canonical()` or `.legacy()` for backend-specific operations. Corpus
tokenization accepts the engine and the original 0.23 tokenizer. When constructing
a `ChatTemplate` with a struct literal, initialize `tool_use_jinja_source` and
`special_tokens` or use the defaults from `ChatTemplate::new`.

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
- **Image preprocessing for vision models**: fixed-size and SigLIP, Gemma 4 patch-budget, Llama 3.2 Vision tiled and Qwen 3.5 image and video processors, on a Pillow-exact resampler (`pillow_resample`) so a model sees the pixels its reference processor produces
- **Sampling presets**: stop tokens and the sampling defaults a model family's card recommends (`inference_config`)

## Installation

```toml
[dependencies]
pmetal-data = "0.11"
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
        &[Message::user("Hello!"), Message::assistant("Hi there!")],
        &tokenizer,
        2048,
    )
}
```

A tokenizer also reports the span of the text each token covers
(`Tokenizer::encode_with_offsets`) and encodes a dataset in parallel (`encode_batch`).

## Dataset Format Examples

### ShareGPT
```json
{
  "conversations": [
    {"from": "human", "value": "What is 2+2?"},
    {"from": "gpt", "value": "2+2 equals 4."}
  ]
}
```

### Alpaca
```json
{
  "instruction": "Summarize the following text.",
  "input": "Lorem ipsum...",
  "output": "A summary of the text."
}
```

### Messages
```json
{
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi!"}
  ]
}
```

## Modules

| Module | Description |
|--------|-------------|
| `dataset` | Dataset abstractions (`TrainingDataset`, `EmbeddingDataset`), loading, mixing and deduplication |
| `rows` | Rows of any dataset container (JSONL, JSON, Parquet, Arrow, CSV, shard directories) |
| `dataloader` | Batching, sharding, resumable epochs |
| `doc_ingest` | Raw document ingestion (`.txt`, `.md`, `.pdf`, `.html`, `.csv`, `.json`, `.yaml`, `.docx`/`.rtf`) into fine-tuning/pretraining JSONL |
| `packing` | Sequence packing utilities |
| `calibration` | Fixed-length token chunks for importance-matrix calibration runs |
| `streaming` | Pretraining shards: tokenize a corpus, read it back resumably |
| `chat_templates`, `jinja_chat` | Conversation formatting: template detection, response masks, upstream Jinja execution |
| `tokenizer`, `gguf_tokenizer` | Tokenizer integration, and rebuilding one from GGUF metadata |
| `stream_format`, `infer_stream` | Splitting a reasoning channel from the answer in a token stream, and parsing `pmetal infer` stream output/stats |
| `inference_config` | Stop tokens and per-family sampling presets |
| `image_processing`, `qwen_vl_processing`, `pillow_resample` | Image and video preprocessing for vision models |

## Feature flags

None.

## Requirements

- Rust 1.95 or later
- Apple Silicon Mac: batches are `pmetal-runtime` arrays

## License

MIT OR Apache-2.0
