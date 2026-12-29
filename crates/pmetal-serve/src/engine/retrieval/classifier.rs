//! Joint query/document scoring for BERT-family cross-encoders.
use super::{InferenceEngine, ServeError, ServeResult};
use crate::engine::EMBED_BATCH_TOKENS;
use pmetal_models::DynamicModel;
use pmetal_models::architectures::encoder::{ClassificationProblem, EncoderModel};
use pmetal_runtime::compat::Array;
use std::sync::Arc;

struct Pair {
    index: usize,
    ids: Vec<u32>,
    types: Vec<u32>,
}

/// Preserve the ordering of extreme logits until after ranking. Computing
/// sigmoid first would tie distinct positive logits above about 37 in f64.
/// For exclusive classes use the log odds against all other labels.
fn relevance_logit(scores: &[f32], positive: usize, problem: ClassificationProblem) -> f64 {
    let selected = f64::from(scores[positive]);
    if scores.len() == 1 || problem != ClassificationProblem::SingleLabelClassification {
        return selected;
    }
    if scores.len() == 2 {
        return selected - f64::from(scores[1 - positive]);
    }
    let others = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| (i != positive).then_some(f64::from(s)));
    let max = others.clone().fold(f64::NEG_INFINITY, f64::max);
    let total = others.map(|s| (s - max).exp()).sum::<f64>();
    (selected - max) - total.ln()
}

fn score_batch(
    model: &mut EncoderModel,
    rows: &[Pair],
    positive: usize,
) -> ServeResult<Vec<(usize, f64)>> {
    let metadata = model
        .classifier_metadata()
        .ok_or_else(|| ServeError::unsupported("model", "no sequence classification head"))?;
    let (expected, problem) = (metadata.num_labels, metadata.problem_type);
    let width = rows.iter().map(|r| r.ids.len()).max().unwrap_or_default();
    if width == 0 || width > model.max_sequence_length() {
        return Err(ServeError::invalid("query", "invalid sequence pair length"));
    }
    let shape = [rows.len() as i32, width as i32];
    let mut ids = vec![model.padding_idx() as i32; rows.len() * width];
    let mut mask = vec![0i32; ids.len()];
    let mut types = vec![0i32; ids.len()];
    for (i, row) in rows.iter().enumerate() {
        if row.ids.is_empty() || row.ids.len() != row.types.len() {
            return Err(ServeError::invalid("documents", "malformed sequence pair"));
        }
        for (j, (&id, &segment)) in row.ids.iter().zip(&row.types).enumerate() {
            if id as usize >= model.vocab_size()
                || (model.token_types() > 1 && segment as usize >= model.token_types())
            {
                return Err(ServeError::invalid(
                    "documents",
                    "token or segment ID outside the encoder vocabulary",
                ));
            }
            let index = i * width + j;
            ids[index] = id as i32;
            mask[index] = 1;
            types[index] = segment as i32;
        }
    }
    let logits = model
        .classify(
            &Array::from_slice(&ids, &shape),
            Some(&Array::from_slice(&mask, &shape)),
            Some(&Array::from_slice(&types, &shape)),
        )
        .map_err(ServeError::Model)?
        .as_type::<f32>();
    logits
        .try_eval()
        .map_err(|e| ServeError::Internal(format!("classifier: {e}")))?;
    pmetal_runtime::check_unobserved_error()
        .map_err(|e| ServeError::Internal(format!("classifier: {e}")))?;
    let data = logits.as_slice::<f32>();
    let labels = logits.dim(1) as usize;
    if labels != expected
        || positive >= labels
        || data.len() != rows.len() * labels
        || data.iter().any(|n| !n.is_finite())
    {
        return Err(ServeError::Internal("invalid classification logits".into()));
    }
    Ok(rows
        .iter()
        .zip(data.chunks_exact(labels))
        .map(|(row, scores)| (row.index, relevance_logit(scores, positive, problem)))
        .collect())
}

impl InferenceEngine {
    async fn with_classifier<T: Send + 'static>(
        &self,
        adapter: Option<String>,
        work: impl FnOnce(&mut EncoderModel) -> ServeResult<T> + Send + 'static,
    ) -> ServeResult<T> {
        let prefix_cache = Arc::clone(&self.prefix_cache);
        let active = Arc::clone(&self.active_adapter);
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.model
            .submit(move |state| {
                if reply.is_closed() {
                    return;
                }
                let result = (|| {
                    state.flush_pending_decode();
                    let (adapter_id, _) = state.activate_adapter_with_binding(
                        adapter.as_deref(),
                        &prefix_cache,
                        &active,
                    )?;
                    let multi_lora = state.adapters.is_multi_lora_active();
                    let DynamicModel::Bert(model) = &mut state.model else {
                        return Err(ServeError::unsupported(
                            "model",
                            "sequence reranking requires a supported BERT-family encoder",
                        ));
                    };
                    if multi_lora {
                        let batch = if adapter_id == 0 {
                            pmetal_runtime::compat::multi_lora::ActiveLoraBatch::all_base(1)
                        } else {
                            pmetal_runtime::compat::multi_lora::ActiveLoraBatch::homogeneous(
                                1, adapter_id,
                            )
                        };
                        pmetal_runtime::compat::multi_lora::with_lora_batch(&batch, || {
                            work(model).map_err(|e| {
                                pmetal_runtime::compat::Exception::custom(e.to_string())
                            })
                        })
                        .map_err(|e| ServeError::Internal(e.to_string()))
                    } else {
                        work(model)
                    }
                })();
                let _ = reply.send(result);
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        answer
            .await
            .map_err(|_| ServeError::Internal("sequence classification panicked".into()))?
    }

    /// Unbounded relevance logits and count of actually attended tokens, including pair framing.
    pub(crate) async fn classify_pairs(
        &self,
        query: String,
        documents: Vec<String>,
        max_doc: usize,
        adapter: Option<String>,
        positive: usize,
    ) -> ServeResult<(Vec<f64>, usize)> {
        // The engine has already deducted any encoder position-table offset.
        let limit = self.room_after(0)?;
        let tokenizer = Arc::clone(&self.tokenizer);
        let rows = tokio::task::spawn_blocking(move || {
            let mut rows = tokenizer
                .encode_pairs_bounded(&query, &documents, max_doc, limit)
                .map_err(|e| ServeError::invalid("query", e.to_string()))?
                .into_iter()
                .enumerate()
                .map(|(index, (ids, types))| Pair { index, ids, types })
                .collect::<Vec<_>>();
            rows.sort_unstable_by_key(|row| std::cmp::Reverse(row.ids.len()));
            Ok::<_, ServeError>(rows)
        })
        .await
        .map_err(|e| ServeError::Internal(e.to_string()))??;
        let count = rows.iter().map(|r| r.ids.len()).sum();
        let mut scores = vec![0.0; rows.len()];
        let mut rows = rows.into_iter().peekable();
        while let Some(first) = rows.peek() {
            let n = (EMBED_BATCH_TOKENS / first.ids.len().max(1)).max(1);
            let batch: Vec<_> = rows.by_ref().take(n).collect();
            let values = self
                .with_classifier(adapter.clone(), move |m| score_batch(m, &batch, positive))
                .await?;
            for (index, value) in values {
                scores[index] = value;
            }
        }
        Ok((scores, count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rerank::sigmoid_yes_no;
    use pmetal_models::loader::{encoder_checkpoint_tensors, load_encoder_weights};

    #[test]
    fn class_probability_is_stable_and_multi_label_is_independent() {
        use ClassificationProblem::*;
        let class_probability = |scores: &[f32], positive, problem| {
            sigmoid_yes_no(relevance_logit(scores, positive, problem), 0.)
        };
        assert!(relevance_logit(&[100.], 0, Regression) > relevance_logit(&[99.], 0, Regression));
        assert!(
            (class_probability(&[10_000.0; 3], 1, SingleLabelClassification) - 1.0 / 3.0).abs()
                < 1e-12
        );
        assert_eq!(
            class_probability(&[-10_000.0, 0.0], 1, MultiLabelClassification),
            0.5
        );
        assert_eq!(
            class_probability(&[10_000.0, 0.0], 1, MultiLabelClassification),
            0.5
        );
    }

    #[test]
    fn modernbert_binary_scores_respect_label_order_and_padding() {
        let config = serde_json::json!({
            "architectures":["ModernBertForSequenceClassification"], "model_type":"modernbert",
            "vocab_size":20, "hidden_size":32, "intermediate_size":48,
            "num_hidden_layers":1, "num_attention_heads":2, "max_position_embeddings":32,
            "id2label":{"0":"relevant","1":"irrelevant"}
        })
        .to_string();
        let make = || EncoderModel::from_config_str(&config).unwrap();
        let mut model = make();
        let mut tensors = encoder_checkpoint_tensors(&make()).unwrap();
        for (name, array) in &mut tensors {
            match name.as_str() {
                "classifier.weight" => *array = Array::zeros_f32(&[2, 32]),
                "classifier.bias" => *array = Array::from_slice(&[0.5f32, -0.75], &[2]),
                _ => {}
            }
        }
        load_encoder_weights(&mut model, tensors.into_iter().collect()).unwrap();
        let rows = [
            Pair {
                index: 1,
                ids: vec![1, 2, 3, 4, 5, 6],
                types: vec![0, 0, 0, 1, 1, 1],
            },
            Pair {
                index: 0,
                ids: vec![1, 2, 3, 4, 5],
                types: vec![0, 0, 0, 1, 1],
            },
        ];
        let positive = model.relevance_index().unwrap();
        let scores = score_batch(&mut model, &rows, positive).unwrap();
        for ((index, score), row) in scores.iter().zip(&rows) {
            assert_eq!(*index, row.index);
            assert!((*score - 1.25).abs() < 1e-6);
        }
    }
}
