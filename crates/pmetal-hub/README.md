# pmetal-hub

Resolve Hugging Face Hub revisions, estimate device memory requirements, download and verify checkpoint files, and publish model artifacts.

## Overview

`pmetal-merge`, `pmetal-vocoder`, `pmetal-music`, `pmetal-serve`, `pmetal-mcp`, `pmetal-trainer` (optional `hub` feature), the `pmetal` CLI, and the Python bindings resolve model references through it, so a repository id works wherever a path does. It depends on `pmetal-core` (with `torch` enabled) and `pmetal-gguf`, and needs no GPU or runtime (`pmetal-models` does not depend on `pmetal-hub`).

- **Downloads from one commit.** A revision is resolved to a commit, that commit's file list is read
  once, and exactly the files the model needs are fetched concurrently into the standard Hub cache
  (`models--owner--name/{blobs,refs,snapshots}`), shared with the Hub's own tools.
- **Only what the model needs.** Configs and tokenizer files plus one set of weights: safetensors
  (exactly the shards the index names), or one GGUF quantization (split models come whole), or, as
  a last resort, PyTorch pickles. Pickles are read with a restricted unpickler that cannot run
  code (`torch`) and written as safetensors next to them, so what comes back always loads.
- **Verified.** Every file is checked against the size the Hub lists (optionally its SHA-256), and
  the result must pass `verify_model_dir`, which reads headers only: safetensors files exactly as
  long as their headers say, GGUF sets complete.
- **Offline and flaky networks.** `HF_HUB_OFFLINE` (or `HubOptions { offline: Some(true), .. }`, queried via `is_offline()`) never touches the
  network; a named branch falls back to the copy last cached for it when the Hub is unreachable.
  Requests have connect and stall timeouts and a bounded retry count.
- **Search that knows your Mac.** Results carry the real weight size (from tensor dtypes) and can be
  sized against the device's recommended working set: weights, KV cache at a stated context, and a
  decode speed estimate from memory bandwidth.
- **Publishing.** `upload_model` creates the repository if needed and commits the directory
  atomically, with progress; credential files, `.git` and Finder droppings are never sent.

## Installation

```toml
[dependencies]
pmetal-hub = "0.14"
```

## Usage

### Download a Model (With Optional Auth)

Without a revision, a complete cached copy is returned without contacting the Hub. Pass a
`SecretString` token for private or gated repos; otherwise `HF_TOKEN`, `HF_TOKEN_PATH`, and the
token stored by `hf auth login` are tried in order (`SecretString` keeps tokens out of `Debug`
output, and errors are scrubbed).

```rust,no_run
use pmetal_core::SecretString;
use pmetal_hub::download_model;

async fn fetch() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = download_model("meta-llama/Llama-3.2-1B", None, None).await?;
    println!("Model at: {}", model_path.display());

    let token = SecretString::new(std::env::var("HF_TOKEN")?);
    let gated = download_model("meta-llama/Llama-3.2-1B", None, Some(&token)).await?;
    println!("Gated model at: {}", gated.display());
    Ok(())
}
```

### Options, Quantizations and Progress

`DownloadOptions` chooses the weight format, a GGUF quantization, verification, and a progress
callback with rate and ETA. `org/repo:Q4_K_M` selects a quantization wherever a model reference is
accepted (`resolve_model_path`).

```rust,no_run
use std::sync::Arc;
use pmetal_hub::{DownloadOptions, WeightFormat, download_model_with, plan_model_download};

async fn pull_one_quant() -> Result<(), Box<dyn std::error::Error>> {
    let options = DownloadOptions {
        weights: WeightFormat::Gguf,
        gguf_quant: Some("Q4_K_M".into()),
        progress: Some(Arc::new(|p| {
            if let (Some(rate), Some(eta)) = (p.bytes_per_sec, p.eta) {
                eprintln!("{}/{} bytes, {rate:.0} B/s, {eta:?} left", p.bytes_done, p.total_bytes);
            }
        })),
        ..Default::default()
    };
    // What would be fetched, and how big is it?
    let plan = plan_model_download("Qwen/Qwen3-0.6B-GGUF", &options).await?;
    println!("{} files, {} bytes", plan.model.files.len(), plan.model.total_bytes());
    let dir = download_model_with("Qwen/Qwen3-0.6B-GGUF", &options).await?;
    println!("{}", dir.display());
    Ok(())
}
```

### Will It Fit?

Search results can be sized for a device. Ask the device for its recommended working set; do not
derive it from installed RAM.

```rust,no_run
use pmetal_hub::search::{SearchOptions, search_models_with};
use pmetal_hub::{DeviceSpec, FitLevel};

async fn search() -> Result<(), Box<dyn std::error::Error>> {
    // 48 GB working set, 546 GB/s memory bandwidth (from the Metal device).
    let device = DeviceSpec::from_device(48_000_000_000, 546.0, true);
    let mut options = SearchOptions::new("qwen3");
    options.tags = vec!["mlx".into()];
    for result in search_models_with(&options).await? {
        if let Some(fit) = result.fit(&device, 4096) {
            if fit.fit_level != FitLevel::TooLarge {
                println!("{}: {:.1} GB, ~{:.0} tok/s (estimate)", result.model_id, fit.total_required_gb, fit.estimated_tps);
            }
        }
    }
    Ok(())
}
```

The same estimate works without the network, from a parameter count and a quantization:

```rust
use pmetal_hub::{DeviceSpec, FitLevel, ModelSpec, estimate_fit, split_quant_selector};

// An 8B model at 4 bits on a Mac with a 48 GB working set and 546 GB/s.
let device = DeviceSpec::from_device(48_000_000_000, 546.0, true);
let fit = estimate_fit(&ModelSpec::new(8.0, "q4_k_m").with_context(8192), &device);
assert_ne!(fit.fit_level, FitLevel::TooLarge);

// `org/repo:QUANT` names one quantization of a GGUF repository.
assert_eq!(
    split_quant_selector("Qwen/Qwen3-8B-GGUF:Q4_K_M"),
    ("Qwen/Qwen3-8B-GGUF", Some("Q4_K_M")),
);
```

### Search Datasets

`search_datasets` lists datasets most downloaded first, or the trending ones for an empty query.
A result's id can be given to a trainer as it is.

```rust,no_run
use pmetal_hub::search::search_datasets;

async fn find_data() -> Result<(), Box<dyn std::error::Error>> {
    for dataset in search_datasets("alpaca", 10, None).await? {
        println!("{} ({} downloads)", dataset.dataset_id, dataset.downloads);
    }
    Ok(())
}
```

### Models on This Mac

`local::scan` finds every model a plan reaches: the Hub cache, trained outputs (adapters with the
model they were trained from, read from `training_info.json`), the folders you added and other
apps' model folders. The desktop app, the terminal UI and the other surfaces list models through it,
so they agree on what is there and what to call it.

```rust,no_run
use pmetal_hub::local::{ScanPlan, scan};

fn list() {
    let plan = ScanPlan {
        hub_cache: pmetal_hub::cache_dir(),
        output_root: "./output".into(),
        custom_dirs: vec![],
        well_known: ScanPlan::well_known_dirs(),
    };
    for model in scan(&plan) {
        println!("{} ({:?}, {} bytes)", model.reference, model.source, model.size_bytes);
    }
}
```

### Check a Local Model Directory

```rust
use pmetal_hub::verify_model_dir;

// A directory that is not there is a report with a problem, not a panic.
let report = verify_model_dir(std::path::Path::new("./no-such-model"));
assert!(!report.is_complete());
for problem in &report.problems {
    eprintln!("{problem}");
}
```

Inspecting safetensors headers and offline `HubOptions`:

```rust
use pmetal_hub::{HubOptions, tensors::summarize_safetensors};
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};

let opts = HubOptions { offline: Some(true), ..Default::default() };
assert!(opts.is_offline());

let dir = tempfile::tempdir().unwrap();
let path = dir.path().join("model.safetensors");
let data = [0u8; 8];
let view = TensorView::new(Dtype::F32, vec![2], &data).unwrap();
serialize_to_file([("weight", view)], None, &path).unwrap();

let summary = summarize_safetensors(&path).unwrap();
assert_eq!(summary.tensors, 1);
assert_eq!(summary.elements(), 2);
```

### Publish a Model

`upload_model` creates the repository if it is missing and writes the directory in one commit.
Large files go to the Hub's large-file storage; `.git`, `.DS_Store`, AppleDouble `._*` files and
`.env` files are never sent. With no token it uses `HF_TOKEN` or the token stored by `hf auth login`.

```rust,no_run
use pmetal_hub::{UploadOptions, upload_model};

async fn publish() -> Result<(), Box<dyn std::error::Error>> {
    let options = UploadOptions {
        private: true,
        ignore: vec!["checkpoints/**".into()],
        ..Default::default()
    };
    let report = upload_model("./output/fused", "me/my-model", None, &options).await?;
    println!("{}", report.repo_url);
    Ok(())
}
```

### Cache Management

```rust,no_run
use pmetal_hub::{cache_dir, cache_size, clear_cache, evict_model, find_cached_model};

fn manage() -> Result<(), Box<dyn std::error::Error>> {
    println!("cache at {}", cache_dir().display());
    println!("{} bytes on disk", cache_size()?);

    if let Some(path) = find_cached_model("meta-llama/Llama-3.2-1B") {
        println!("already downloaded to {}", path.display());
    }

    evict_model("meta-llama/Llama-3.2-1B")?; // one model
    clear_cache()?; // everything the cache holds, nothing else in that directory
    Ok(())
}
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | Access token |
| `HF_TOKEN_PATH` | File to read the token from |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | Ignore every token source but an explicit one |
| `HF_ENDPOINT` | Hub base URL (a mirror, a private deployment) |
| `HF_HOME` | Hugging Face home (default: `~/.cache/huggingface`) |
| `XDG_CACHE_HOME` | Fallback cache base when `HF_HOME` is unset |
| `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` | Hub cache directory (default: `$HF_HOME/hub`) |
| `HF_DATASETS_CACHE` | Datasets cache directory |
| `HF_HUB_OFFLINE` | `1` to use only the local cache |
| `HF_HUB_USER_AGENT_ORIGIN` | Optional origin tag appended to Hub HTTP `User-Agent` headers |

## Modules

| Module | Description |
|--------|-------------|
| `fit` | Memory and decode-speed estimates (re-exported from `pmetal_core::fit`) |
| `local` | Discovering and inspecting locally cached and on-disk models |
| `resolve` | `resolve_model_path`, `is_hf_id` and the `org/repo:QUANT` selector: a repository id or a local path to a directory on disk |
| `search` | Model search, metadata, model cards, GGUF variants |
| `select` | Which files a model needs (weight formats, GGUF quantizations, shards) |
| `tensors` | Safetensors header summaries (`summarize_safetensors`, `SafetensorsSummary`) |
| `torch` | Restricted memory-mapped PyTorch reader (re-exported from `pmetal_core::torch`) plus `convert_pytorch_dir` / `write_safetensors` |
| `transaction` | Atomic multi-artifact staging, SHA-256 verification, commit, and backup-restoring rollback (`ArtifactTransaction`, `ArtifactEntry`, `sha256_file`) |
| `web_search` | Private web search and SSRF-guarded page reader |
| *(re-exported)* | Model downloads (`download_model`, `download_file`, `DownloadPlan`), dataset downloads (`download_dataset`), directory verification (`verify_model_dir`, `ModelDirReport`), local cache management (`list_cached_models`, `clear_cache`, `CacheLocation`, `locate_in_cache` from `pmetal_core::paths`), auth (`resolve_token`), client/progress (`HubOptions`, `ProgressCallback`, `TransferProgress`), index helpers (`safetensors_index`), and publishing (`upload_model`) |

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `testing` | no | Forwards `pmetal-core/torch-testing` synthetic PyTorch checkpoint builders for tests. Not part of the supported API |

## Requirements

- Rust 1.95 or later
- Network access to the Hub for downloads, search and uploads (or `HF_HUB_OFFLINE=1` and a populated cache)

## License

MIT OR Apache-2.0
