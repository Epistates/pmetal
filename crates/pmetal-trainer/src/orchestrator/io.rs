//! Dataset loading, model/dataset resolution, and adapter persistence helpers.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Helper: dataset loading
// ---------------------------------------------------------------------------

pub(super) fn load_dataset(
    path: &Path,
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    chat_template: &pmetal_data::chat_templates::ChatTemplate,
    columns: Option<&DatasetColumnConfig>,
) -> anyhow::Result<TrainingDataset> {
    // One loader for every container (JSONL, JSON, Parquet, Arrow, CSV) and
    // for a directory of shards.
    Ok(TrainingDataset::from_jsonl_tokenized(
        path,
        tokenizer,
        DatasetFormat::Auto,
        max_seq_len,
        Some(chat_template),
        columns,
    )?)
}

// ---------------------------------------------------------------------------
// Helper: resolve model path (async, may download from HF)
// ---------------------------------------------------------------------------

pub(crate) async fn resolve_model_path(model_id: &str) -> anyhow::Result<PathBuf> {
    #[cfg(feature = "hub")]
    {
        pmetal_hub::resolve_model_path(model_id, None, None)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    #[cfg(not(feature = "hub"))]
    {
        if model_id.contains('/') && !PathBuf::from(model_id).exists() {
            anyhow::bail!(
                "Model '{}' looks like a HuggingFace ID but the 'hub' feature is not enabled",
                model_id
            );
        }
        Ok(PathBuf::from(model_id))
    }
}

// ---------------------------------------------------------------------------
// Helper: resolve dataset path (async, may download from HF)
// ---------------------------------------------------------------------------

/// Resolve a dataset identifier to a local file path, downloading from
/// HuggingFace Hub if it looks like a dataset ID.
pub async fn resolve_dataset_path(dataset_id: &str) -> anyhow::Result<PathBuf> {
    match resolve_dataset_source(dataset_id) {
        DatasetSource::Local(p) => Ok(TrainingDataset::resolve_dataset_path_pub(&p)?),
        DatasetSource::HuggingFace(id) => {
            #[cfg(feature = "hub")]
            {
                tracing::info!("Downloading dataset from HuggingFace: {}", id);
                let dir = pmetal_hub::download_dataset(&id, None, None, None).await?;
                // The cached repository: its train split, whatever the
                // container (JSONL, JSON, Parquet, Arrow, CSV), every shard.
                if let Ok(p) = TrainingDataset::resolve_dataset_path_pub(&dir) {
                    return Ok(p);
                }

                // Last resort: download parquet from HF API (network call)
                let parquet_paths =
                    pmetal_hub::download_dataset_parquet(&id, "train", None, None).await?;
                match parquet_paths.as_slice() {
                    [] => anyhow::bail!("No JSONL or Parquet files found for dataset {}", id),
                    [only] => Ok(only.clone()),
                    [first, rest @ ..] => {
                        // Shards of one split: read together, from their directory.
                        match first.parent() {
                            Some(parent) if rest.iter().all(|p| p.parent() == Some(parent)) => {
                                Ok(parent.to_path_buf())
                            }
                            _ => Ok(first.clone()),
                        }
                    }
                }
            }
            #[cfg(not(feature = "hub"))]
            {
                anyhow::bail!(
                    "Dataset '{}' looks like a HuggingFace ID but the 'hub' feature is not enabled",
                    id
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: save adapter config
// ---------------------------------------------------------------------------

/// Write a trained adapter into `dir` as PEFT reads it: `adapter_model.safetensors`
/// and an `adapter_config.json` that names the base model it was trained on when
/// known and lists the modules that actually carry an adapter (an empty
/// `target_modules` in a training config means every linear layer, which a
/// PEFT config can only say by listing them). Returns the weights file.
pub fn save_adapter<M: pmetal_lora::TrainableModel>(
    model: &M,
    dir: &Path,
    lora: &LoraConfig,
    base_model: Option<&str>,
) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let weights = dir.join(pmetal_lora::peft::ADAPTER_WEIGHTS);
    model.save_lora_weights(&weights)?;
    pmetal_lora::peft::write_adapter_config(
        dir,
        lora,
        &model.adapter_target_modules(),
        base_model,
    )?;
    tracing::info!("Saved adapter to {:?}", dir);
    Ok(weights)
}

// ---------------------------------------------------------------------------
// Helper: format param count
// ---------------------------------------------------------------------------

pub fn format_param_count(count: usize) -> String {
    if count >= 1_000_000_000 {
        format!("{:.2}B", count as f64 / 1_000_000_000.0)
    } else if count >= 1_000_000 {
        format!("{:.2}M", count as f64 / 1_000_000.0)
    } else if count >= 1_000 {
        format!("{:.2}K", count as f64 / 1_000.0)
    } else {
        format!("{}", count)
    }
}
