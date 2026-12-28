//! The language model a decision head reads.
//!
//! The head needs two things from it: the final normalized hidden state of
//! every prompt token, and the LM-head matrix. Qwen3 and Qwen3.5 backbones (both
//! Clef releases) run on the fused native engine, the same forward `pmetal
//! infer` and `pmetal serve` use for those models, which prefills about twice as
//! fast as the general path. Any other architecture falls back to
//! [`DynamicModel::forward_hidden`].

use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, Exception, Module};
use pmetal_runtime::qwen3_native::{self, LayerWeight, NativeCache, NativeWeights, Qwen3Config};
use pmetal_runtime::native_weight::EmbeddingWeight;

use super::DecisionError;
use crate::architectures::qwen3_5_vision::{EncodedMedia, Qwen3_5MultimodalConfig};
use crate::dispatcher::{DynamicModel, ModelArchitecture};

pub(crate) enum Backbone {
    Native {
        weights: Box<NativeWeights>,
        config: Box<Qwen3Config>,
    },
    Dynamic(Box<DynamicModel>),
}

impl Backbone {
    pub(crate) fn load(dir: &Path) -> Result<Self, DecisionError> {
        let load_error = |e: &dyn std::fmt::Display| DecisionError::Load(format!("backbone: {e}"));
        if runs_natively(dir) {
            let config = qwen3_native::load_config(dir).map_err(|e| load_error(&e))?;
            let weights = qwen3_native::load_model(dir, &config).map_err(|e| load_error(&e))?;
            return Ok(Self::Native {
                weights: Box::new(weights),
                config: Box::new(config),
            });
        }
        let model = DynamicModel::load(dir).map_err(|e| load_error(&e))?;
        Ok(Self::Dynamic(Box::new(model)))
    }

    /// Gather and (when quantized) dequantize only the requested rows `[N]`
    /// from the backbone's LM-head / tied output embedding matrix, returning
    /// `[N, hidden]` in a dense floating-point dtype.
    ///
    /// Avoids materializing a full dense `[vocab, hidden]` table for quantized
    /// checkpoints.
    pub(crate) fn gather_output_embedding_rows(&self, ids: &Array) -> Result<Array, Exception> {
        let ids_1d = ids.reshape(&[-1]).as_dtype(Dtype::Int32.as_i32());
        match self {
            Self::Native { weights, .. } => {
                if weights.tie_word_embeddings {
                    match &weights.embed_w {
                        EmbeddingWeight::Dense(w) => Ok(w.take_axis(&ids_1d, 0)),
                        EmbeddingWeight::Quantized { .. } => Ok(weights.embed_w.lookup(&ids_1d)),
                        EmbeddingWeight::Disk(table) => table
                            .gather_array(&ids_1d)
                            .map_err(|e| Exception::custom(e.to_string())),
                    }
                } else {
                    let head = weights.lm_head_w.as_ref().ok_or_else(|| {
                        Exception::custom("untied native backbone is missing lm_head_w")
                    })?;
                    match head {
                        // Stored pre-transposed, `[hidden, vocab]`.
                        LayerWeight::Dense(w) => Ok(w.t().take_axis(&ids_1d, 0)),
                        LayerWeight::Quantized {
                            weight,
                            scales,
                            biases,
                            tensor_scale,
                            params,
                        } => {
                            let rows = weight.take_axis(&ids_1d, 0);
                            let row_scales = scales.take_axis(&ids_1d, 0);
                            let row_biases = biases.as_ref().map(|b| b.take_axis(&ids_1d, 0));
                            let mut deq = rows.dequantize_mode(
                                &row_scales,
                                row_biases.as_ref(),
                                params.group_size,
                                params.bits,
                                params.mode,
                            );
                            if let Some(scale) = tensor_scale {
                                let dtype = deq.dtype_raw();
                                deq = deq
                                    .as_dtype(Dtype::Float32.as_i32())
                                    .multiply(scale)
                                    .as_dtype(dtype);
                            }
                            Ok(deq)
                        }
                    }
                }
            }
            Self::Dynamic(model) => model.gather_lm_head_rows(&ids_1d),
        }
    }

    /// Output embedding hidden dimension, verifying the head matches the
    /// backbone without forcing dense `[vocab, hidden]` materialization.
    pub(crate) fn output_embedding_hidden_size(&self) -> Option<i32> {
        match self {
            Self::Native { config, .. } => Some(config.hidden_size),
            Self::Dynamic(model) => Some(model.hidden_size()),
        }
    }

    /// Final normalized hidden states for one prompt, `[1, len, hidden]`.
    pub(crate) fn forward_hidden(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        match self {
            Self::Native { weights, .. } => {
                // A fresh cache per prompt: nothing is carried between records.
                let mut cache = NativeCache::new_empty(weights);
                // The logits are never evaluated, so the LM-head matmul over
                // every position is never run.
                let (hidden, _logits) =
                    qwen3_native::forward_step_hidden(weights, input_ids, &mut cache);
                Ok(hidden)
            }
            Self::Dynamic(model) => model.forward_hidden(input_ids, None),
        }
    }

    /// Final normalized hidden states for a prompt carrying images or videos:
    /// the media tokens' embeddings replaced by vision features, at the
    /// prompt's 3-D positions. `input_ids` is the expanded prompt.
    pub(crate) fn forward_hidden_media(
        &mut self,
        input_ids: &[u32],
        media: &EncodedMedia,
        multimodal: &Qwen3_5MultimodalConfig,
    ) -> Result<Array, Exception> {
        let ids: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
        let ids = Array::from_i32_slice_shaped(&ids, &[1, ids.len() as i32]);
        let positions = media.positions.array();
        match self {
            Self::Native { weights, config } => {
                let text = qwen3_native::embed_tokens(weights, &ids);
                let embeddings = media.merge(&text, input_ids, multimodal)?;
                let tables = config.mrope_tables(&positions);
                let mut cache = NativeCache::new_empty(weights);
                let (hidden, _logits) = qwen3_native::forward_embeddings_hidden(
                    weights,
                    &embeddings,
                    &tables,
                    media.positions.next_position,
                    &mut cache,
                );
                Ok(hidden)
            }
            Self::Dynamic(model) => match model.as_mut() {
                DynamicModel::Qwen3Next(qwen) => {
                    let text = Module::forward(&mut qwen.model.embed_tokens, &ids)?;
                    let embeddings = media.merge(&text, input_ids, multimodal)?;
                    let (hidden, _logits) =
                        qwen.forward_embeddings(&embeddings, &positions, None, None)?;
                    Ok(hidden)
                }
                DynamicModel::Qwen4Exp(qwen4) => {
                    let text = Module::forward(&mut qwen4.model.embed_tokens, &ids)?;
                    let embeddings = media.merge(&text, input_ids, multimodal)?;
                    let (hidden, _logits) =
                        qwen4.forward_embeddings(&ids, &embeddings, &positions, None, None)?;
                    Ok(hidden)
                }
                _ => Err(Exception::custom(
                    "images and videos need a Qwen3.5- or Qwen4-family backbone",
                )),
            },
        }
    }
}

/// Whether `dir`'s `config.json` names a Qwen3 or Qwen3.5 model.
fn runs_natively(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    matches!(
        config["model_type"]
            .as_str()
            .and_then(ModelArchitecture::from_model_type),
        Some(ModelArchitecture::Qwen3 | ModelArchitecture::Qwen3Next)
    )
}

/// Whether a matrix is one the head can read rows of.
#[cfg(test)]
pub(crate) fn is_dense_float(array: &Array) -> bool {
    matches!(
        array.dtype(),
        Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::llama::{LlamaConfig, LlamaForCausalLM};
    use crate::decision::encode::{EncodedQuestion, EncodedRecord, QuestionType};
    use crate::decision::head::{JointHeadConfig, JointSchemaHead};
    use pmetal_runtime::QuantizedMode;
    use pmetal_runtime::native_weight::QuantParams;

    #[test]
    fn quantized_backbone_gather_matches_dense_clef_head_parity() {
        let cfg = LlamaConfig {
            model_type: "llama".to_string(),
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            rope_parameters: None,
            hidden_act: "silu".to_string(),
            tie_word_embeddings: false,
        };
        let mut lm = LlamaForCausalLM::new(cfg).unwrap();
        let params = QuantParams {
            group_size: 64,
            bits: 8,
            mode: QuantizedMode::Affine,
        };
        // Quantize the untied LM head and compare against its dequantized dense matrix.
        let head_linear = lm.lm_head.as_mut().unwrap();
        head_linear.quantize(params).unwrap();
        let deq_head = head_linear.dense_weight();
        deq_head.eval();
        assert!(is_dense_float(&deq_head));

        let backbone = Backbone::Dynamic(Box::new(DynamicModel::Llama(lm)));
        let ids = Array::from_i32_slice(&[3, 17, 42, 99]);
        let gathered = backbone.gather_output_embedding_rows(&ids).unwrap();
        let expected = deq_head.take_axis(&ids, 0);
        gathered.eval();
        expected.eval();
        let row_diff = gathered.subtract(&expected).abs().max(None).item_f32();
        assert!(row_diff <= 1e-5, "row gather mismatch: {row_diff}");

        let head = JointSchemaHead::new(JointHeadConfig {
            hidden_size: 64,
            width: 32,
            routing_layers: 1,
            layers: 1,
            heads: 4,
            feedforward: 64,
        })
        .unwrap();
        let hidden = pmetal_runtime::compat::random::uniform_range(
            -1.0,
            1.0,
            &[1, 6, 64],
            Dtype::Float32,
        );
        let record = EncodedRecord {
            record_id: "test".to_string(),
            input_ids: vec![1, 2, 3, 17, 42, 99],
            questions: vec![EncodedQuestion {
                question_id: "q".to_string(),
                question_type: QuestionType::Choice,
                question_span: (0, 2),
                option_spans: vec![(2, 4), (4, 6)],
                option_ids: vec!["a".to_string(), "b".to_string()],
            }],
        };
        let dense_logits = head.forward(&hidden, &record, &deq_head).unwrap();
        let quant_logits = head
            .forward_with_gather(&hidden, &record, |lex| {
                backbone.gather_output_embedding_rows(lex)
            })
            .unwrap();
        assert_eq!(dense_logits.len(), quant_logits.len());
        dense_logits[0].eval();
        quant_logits[0].eval();
        let logit_diff = dense_logits[0]
            .subtract(&quant_logits[0])
            .abs()
            .max(None)
            .item_f32();
        assert!(
            logit_diff <= 1e-5,
            "quantized Clef head parity mismatch: {logit_diff}"
        );
    }
}
