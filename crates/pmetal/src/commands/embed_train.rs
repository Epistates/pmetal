use std::path::{Path, PathBuf};

fn parse_loss(loss: &str) -> anyhow::Result<pmetal_trainer::embedding_trainer::EmbeddingLossType> {
    use pmetal_trainer::embedding_trainer::EmbeddingLossType;
    Ok(match loss {
        "info_nce" | "infonce" => EmbeddingLossType::InfoNce,
        "mnrl" | "multiple_negatives" => EmbeddingLossType::Mnrl,
        "triplet" => EmbeddingLossType::Triplet,
        "cosent" => EmbeddingLossType::CoSent,
        "cosine" | "cosine_similarity" => EmbeddingLossType::CosineSimilarity,
        other => anyhow::bail!(
            "Unknown loss type '{other}'. Choose one of: info_nce, mnrl, triplet, cosent, cosine_similarity"
        ),
    })
}

/// A pooling mode by name; `auto` is the model's own (or mean without one).
fn parse_pooling(
    pooling: &str,
    model: Option<pmetal_models::pooling::PoolingMode>,
) -> anyhow::Result<pmetal_models::pooling::PoolingMode> {
    if pooling.trim().eq_ignore_ascii_case("auto") {
        return Ok(model.unwrap_or_default());
    }
    pooling.parse().map_err(anyhow::Error::msg)
}

/// Fine-tune an encoder or its LoRA adapters and optionally the Dense head.
pub(crate) async fn run_embed_train(
    spec: pmetal_core::jobs::EmbedTrainSpec,
    ctx: super::RunContext,
) -> anyhow::Result<()> {
    use pmetal_data::EmbeddingDataset;
    use pmetal_models::architectures::encoder::EncoderModel;
    use pmetal_models::pooling::{SentenceTransformerConfig, SentenceTransformerPipeline};
    use pmetal_trainer::embedding_trainer::{EmbeddingTrainer, EmbeddingTrainerConfig};

    let pmetal_core::jobs::EmbedTrainSpec {
        model,
        dataset,
        output_dir,
        loss,
        pooling,
        train_projections,
        temperature,
        margin,
        learning_rate,
        batch_size,
        epochs,
        max_seq_len,
        weight_decay,
        no_normalize,
        log_every,
        seed,
        lora,
        lora_r,
        lora_alpha,
    } = spec;
    let model_id = model.as_str();
    let dataset_path = dataset.as_str();
    let output_dir = output_dir.as_str();
    let normalize = !no_normalize;
    let lora = lora.then_some((lora_r, lora_alpha));

    // `seed` also orders the batches; this covers MLX's own key (the LoRA
    // initialisation).
    pmetal_runtime::compat::random::seed(seed);

    // A Hub id is downloaded, with the sentence-transformers files that say
    // how the encoder is pooled (`modules.json`, `1_Pooling/config.json`); a
    // path is used as it is.
    let resolved = pmetal_hub::resolve_model_path(model_id, None, None).await?;
    let model_path = resolved
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 model path: {}", resolved.display()))?;

    let loss_type = parse_loss(&loss)?;
    let model_dir = Path::new(model_path);
    let pipeline = SentenceTransformerPipeline::from_dir(model_dir)
        .map_err(|e| anyhow::anyhow!("Failed to read the sentence-transformers config: {e}"))?;
    let st = pipeline.as_ref().map(SentenceTransformerPipeline::config);
    let pooling_mode = parse_pooling(&pooling, st.map(|c| c.pooling))?;
    let encoder_dir: PathBuf = match st {
        Some(c) if !c.transformer_path.is_empty() => model_dir.join(&c.transformer_path),
        _ => model_dir.to_path_buf(),
    };
    let max_seq_len = match st.and_then(|c| c.max_seq_length) {
        Some(model_max) if model_max < max_seq_len => {
            tracing::info!(
                "Capping --max-seq-len {max_seq_len} at the model's max_seq_length {model_max}"
            );
            model_max
        }
        _ => max_seq_len,
    };

    tracing::info!("Loading tokenizer from '{}'", model_path);
    let (tokenizer, tokenizer_dir) = match pmetal_data::Tokenizer::from_model_dir(model_dir) {
        Ok(tokenizer) => (tokenizer, model_dir),
        Err(root_error) if encoder_dir != model_dir => (
            pmetal_data::Tokenizer::from_model_dir(&encoder_dir).map_err(|e| {
                anyhow::anyhow!(
                    "Failed to load tokenizer at root ({root_error}) or in encoder ({e})"
                )
            })?,
            encoder_dir.as_path(),
        ),
        Err(e) => anyhow::bail!("Failed to load tokenizer: {e}"),
    };

    tracing::info!("Loading dataset from '{}'", dataset_path);
    let dataset = EmbeddingDataset::from_jsonl(dataset_path)
        .map_err(|e| anyhow::anyhow!("Failed to load dataset: {}", e))?;
    tracing::info!(
        "Loaded {} examples ({})",
        dataset.len(),
        match &dataset {
            EmbeddingDataset::Pairs(_) => "pairs",
            EmbeddingDataset::Triplets(_) => "triplets",
        }
    );

    let config = EmbeddingTrainerConfig::builder()
        .training(
            pmetal_core::TrainingConfig::builder()
                .learning_rate(learning_rate)
                .weight_decay(weight_decay)
                .batch_size(batch_size)
                .num_epochs(epochs)
                .max_seq_len(max_seq_len)
                .output_dir(output_dir.to_string())
                .build(),
        )
        .loss_type(loss_type)
        .temperature(temperature)
        .margin(margin)
        .pooling_mode(pooling_mode)
        .train_projections(train_projections)
        .normalize(normalize)
        .max_seq_len(max_seq_len)
        .log_every(log_every)
        .seed(seed)
        .shuffle(true)
        .build();
    let pipeline = pipeline.unwrap_or_else(|| {
        SentenceTransformerPipeline::new(SentenceTransformerConfig {
            transformer_path: String::new(),
            pooling: pooling_mode,
            normalize,
            max_seq_length: Some(max_seq_len),
        })
    });
    let mut trainer = EmbeddingTrainer::new(config)?.with_pipeline(pipeline)?;
    // The run's callbacks carry its events out and include the request to stop
    // (Ctrl-C, SIGTERM), which ends it after the step in flight; what is
    // trained so far is saved below, and the command exits as interrupted.
    for callback in ctx.callbacks {
        trainer.add_callback(callback);
    }
    tracing::info!(
        "Starting embedding training: loss={loss}, train_projections={train_projections}, pooling={pooling_mode:?}, T={temperature}, \
         batch={batch_size}, epochs={epochs}, {}",
        if lora.is_some() {
            "LoRA"
        } else {
            "full fine-tune"
        }
    );

    let destination = crate::validate_output_path(output_dir, "embedding training output")?;
    let output = destination.as_path();
    std::fs::create_dir_all(output)
        .map_err(|e| anyhow::anyhow!("Failed to create output dir: {}", e))?;
    {
        let destination = output.canonicalize()?;
        anyhow::ensure!(
            destination != model_dir.canonicalize()?
                && destination != encoder_dir.canonicalize()?,
            "choose an output directory distinct from the source model"
        );
    }
    super::record_training(
        output,
        model_id,
        &resolved,
        dataset_path,
        if lora.is_some() { "lora" } else { "full" },
    );

    let export_head = |trainer: &EmbeddingTrainer,
                       hidden_size: usize,
                       max_seq_len: usize|
     -> anyhow::Result<()> {
        // Export the actual trained pipeline even for a bare BERT checkpoint.
        // Copying the original files would silently discard --pooling overrides.
        trainer
            .pipeline()
            .expect("configured above")
            .write_head(output, hidden_size, normalize)?;
        let limits = [
            encoder_dir.join("sentence_bert_config.json"),
            model_dir.join("sentence_bert_config.json"),
        ]
        .into_iter()
        .find(|path| path.is_file());
        let mut limits = match limits {
            Some(path) => serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(
                &std::fs::read(path)?,
            )?,
            None => serde_json::Map::new(),
        };
        limits.insert("max_seq_length".into(), max_seq_len.into());
        std::fs::write(
            output.join("sentence_bert_config.json"),
            serde_json::to_vec_pretty(&limits)?,
        )?;

        Ok(())
    };

    if let Some((rank, alpha)) = lora {
        let lora_config = pmetal_core::LoraConfig::builder()
            .r(rank)
            .alpha(alpha)
            .build();
        let base = pmetal_models::DynamicModel::load(&encoder_dir)
            .map_err(|e| anyhow::anyhow!("Failed to load the encoder: {}", e))?;
        let mut model = pmetal_lora::AdaptedModel::attach(base, lora_config)?;
        trainer.run(&mut model, &tokenizer, &dataset)?;
        tracing::info!("Saving the trained adapters to '{}'", output_dir);
        model.save_adapter(output, Some(model_id))?;
        if train_projections {
            let (positions, _) =
                pmetal_trainer::embedding_trainer::EmbeddingModel::input_limits(&model);
            export_head(
                &trainer,
                usize::try_from(model.model().hidden_size())?,
                max_seq_len.min(positions),
            )?;
            tracing::info!(
                "Saved the trained sentence-transformers head beside the adapter. Apply both to the base model."
            );
        }
        return Ok(());
    }

    tracing::info!("Loading the encoder from '{}'", encoder_dir.display());
    let config_str = std::fs::read_to_string(encoder_dir.join("config.json"))
        .map_err(|e| anyhow::anyhow!("Failed to read config.json: {}", e))?;
    let mut model = EncoderModel::from_config_str(&config_str)
        .map_err(|e| anyhow::anyhow!("Failed to build the encoder: {}", e))?;
    let weights = pmetal_models::loader::load_weights(&encoder_dir)
        .map_err(|e| anyhow::anyhow!("Failed to read weights: {}", e))?;
    pmetal_models::loader::load_encoder_weights(&mut model, weights)
        .map_err(|e| anyhow::anyhow!("Failed to load weights: {}", e))?;

    trainer.run(&mut model, &tokenizer, &dataset)?;

    // The encoder under the checkpoint's own tensor names, so
    // sentence-transformers and `pmetal` load what this writes.
    tracing::info!("Saving trained model to '{}'", output_dir);
    // Keep config and weights at the root so the same directory can be
    // loaded as a standalone encoder or a sentence-transformers pipeline.
    let weights_path = output.join("model.safetensors");
    let weights_str = weights_path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 output path: {}", weights_path.display()))?;
    let tensors = pmetal_models::loader::encoder_checkpoint_tensors(&model)?;
    let entries: Vec<(&str, &pmetal_runtime::compat::Array)> = tensors
        .iter()
        .map(|(name, value)| (name.as_str(), value))
        .collect();
    pmetal_runtime::compat::Array::save_safetensors(weights_str, &entries)?;

    std::fs::copy(encoder_dir.join("config.json"), output.join("config.json"))?;
    let st_config = "config_sentence_transformers.json";
    if let Some(src) = [model_dir, encoder_dir.as_path()]
        .into_iter()
        .map(|dir| dir.join(st_config))
        .find(|file| file.is_file())
    {
        std::fs::copy(src, output.join(st_config))?;
    }
    export_tokenizer(tokenizer_dir, output)?;
    export_head(
        &trainer,
        model.hidden_size(),
        max_seq_len.min(model.max_sequence_length()),
    )?;

    tracing::info!(
        "Embedding training complete. Model saved to '{}'",
        output_dir
    );
    Ok(())
}

/// Keep the exact tokenizer used for training, including its optional offset
/// companion. Restrict the copy to known files in the selected directory.
fn export_tokenizer(source: &Path, output: &Path) -> std::io::Result<()> {
    for subdir in ["", "tokenizer-compat"] {
        for file in pmetal_hub::TOKENIZER_FILES.into_iter().chain([
            "vocab.txt",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            "tokenizer.model",
            "sentencepiece.bpe.model",
        ]) {
            let src = source.join(subdir).join(file);
            if src.is_file() {
                let dest = output.join(subdir).join(file);
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(src, dest)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_preserves_compat_only_tokenizers_and_named_templates() {
        let source = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let compat = source.path().join("tokenizer-compat");
        std::fs::create_dir_all(compat.join("chat_templates")).unwrap();
        let tokenizer = pmetal_data::tokenizer::testing::word_level(&["[UNK]", "query"], &[]);
        tokenizer
            .inner()
            .save(compat.join("tokenizer.json"), false)
            .unwrap();
        std::fs::write(compat.join("chat_templates/tool_use.jinja"), "tool").unwrap();
        std::fs::write(compat.join("unrelated"), "skip").unwrap();
        export_tokenizer(source.path(), output.path()).unwrap();
        let loaded = pmetal_data::Tokenizer::from_model_dir(output.path()).unwrap();
        assert_eq!(loaded.encode("query").unwrap(), [1]);
        let compat = output.path().join("tokenizer-compat");
        assert_eq!(
            std::fs::read_to_string(compat.join("chat_templates/tool_use.jinja")).unwrap(),
            "tool"
        );
        assert!(!compat.join("unrelated").exists());
    }
}
