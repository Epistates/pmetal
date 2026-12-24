//! Bidirectional UMT5 text encoder (`UMT5EncoderModel`) for Wan2.1 / Wan2.2.
//!
//! Delegates to the shared [`pmetal_image::T5EncoderModel`] configured with
//! `model_type = Some("umt5")` so per-block relative attention biases are loaded
//! and Wan's tail zero-masking is applied.

use std::collections::HashMap;
use std::path::Path;

use pmetal_image::weights::{cast_if_needed, load_component_tensors};
use pmetal_image::{QuantizationMode, T5Config, T5EncoderModel, clean_t5_prompt};
use pmetal_runtime::compat::{Array, Dtype};
use tokenizers::Tokenizer;

use crate::config::Umt5Config;
use crate::error::{Result, VideoError};

/// Clean repeated/irregular whitespace like `diffusers.pipelines.wan.pipeline_wan.prompt_clean`.
pub fn clean_prompt(raw: &str) -> String {
    clean_t5_prompt(raw)
}

fn to_shared_t5_config(cfg: &Umt5Config) -> T5Config {
    T5Config {
        model_type: Some("umt5".to_string()),
        vocab_size: cfg.vocab_size,
        d_model: cfg.d_model,
        d_kv: cfg.d_kv,
        d_ff: cfg.d_ff,
        num_layers: cfg.num_layers,
        num_heads: cfg.num_heads,
        relative_attention_num_buckets: cfg.relative_attention_num_buckets,
        relative_attention_max_distance: cfg.relative_attention_max_distance,
        layer_norm_epsilon: cfg.layer_norm_epsilon,
        dense_act_fn: cfg.dense_act_fn.clone(),
        feed_forward_proj: None,
        is_gated_act: cfg.is_gated_act,
        pad_token_id: cfg.pad_token_id,
        eos_token_id: cfg.eos_token_id,
    }
}

/// Loaded `UMT5EncoderModel` + `tokenizer.json`.
pub struct Umt5Encoder {
    inner: T5EncoderModel,
    dtype: Dtype,
}

impl Umt5Encoder {
    /// Load UMT5 encoder weights from `text_encoder_dir` and optional tokenizer JSON.
    pub fn from_dir(
        text_encoder_dir: &Path,
        tokenizer_json: Option<&Path>,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let cfg: Umt5Config = crate::config::read_json(&text_encoder_dir.join("config.json"))?;
        let dtype = Dtype::Bfloat16;
        let mut tensors = load_component_tensors(text_encoder_dir, dtype)?;
        let tokenizer = tokenizer_json
            .map(|path| {
                tokenizers::from_file(path).map_err(|e| {
                    VideoError::Tokenizer(format!("failed to load {}: {e}", path.display()))
                })
            })
            .transpose()?;
        Self::from_tensors(cfg, &mut tensors, tokenizer, dtype, quant)
    }

    pub(crate) fn from_tensors(
        cfg: Umt5Config,
        tensors: &mut HashMap<String, Array>,
        tokenizer: Option<Tokenizer>,
        dtype: Dtype,
        quant: QuantizationMode,
    ) -> Result<Self> {
        let t5_cfg = to_shared_t5_config(&cfg);
        let inner = T5EncoderModel::from_tensors(t5_cfg, tensors, tokenizer, dtype, quant)?;
        Ok(Self { inner, dtype })
    }

    /// Run UMT5 encoder forward pass on token IDs `[B, S]` and attention mask `[B, S]` (`1` valid, `0` pad).
    pub fn forward_ids(&self, input_ids: &Array, attention_mask: Option<&Array>) -> Result<Array> {
        let out = self.inner.forward_ids(input_ids, attention_mask)?;
        Ok(cast_if_needed(out, self.dtype))
    }

    /// Encode a text prompt into Wan-formatted fixed-length embeddings `[1, max_seq_len, d_model]`,
    /// slicing valid tokens and zero-padding the tail to `max_seq_len`.
    pub fn encode_prompt(&self, prompt: &str, max_sequence_length: usize) -> Result<Array> {
        let (hidden, mask) = self
            .inner
            .encode_prompt_with_length(prompt, max_sequence_length)
            .map_err(|error| match error {
                pmetal_image::ImageError::Tokenizer(message) => VideoError::Tokenizer(message),
                other => VideoError::from(other),
            })?;
        // Reuse the device attention mask to zero the Wan padding tail.
        let keep_mask =
            mask.as_dtype(Dtype::Float32.as_i32())
                .reshape(&[1, max_sequence_length as i32, 1]);
        let out = cast_if_needed(hidden, Dtype::Float32)
            .multiply(&keep_mask)
            .as_dtype(self.dtype.as_i32());
        out.eval();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_position_buckets_match_bidirectional_t5() {
        let buckets = pmetal_image::compute_t5_relative_position_buckets(4, 4, 32, 128);
        assert_eq!(buckets.len(), 16);
        assert_eq!(buckets[0], 0);
        assert_eq!(buckets[1], 17);
        assert_eq!(buckets[4], 1);
    }

    #[test]
    fn synthetic_umt5_forward_runs_end_to_end() {
        let cfg = Umt5Config {
            vocab_size: 16,
            d_model: 8,
            d_kv: 4,
            d_ff: 16,
            num_layers: 1,
            num_heads: 2,
            relative_attention_num_buckets: 8,
            relative_attention_max_distance: 16,
            ..Default::default()
        };
        let mut tensors = HashMap::new();
        tensors.insert(
            "shared.weight".into(),
            Array::ones(&[16, 8], Dtype::Bfloat16.as_i32()),
        );
        for k in ["q", "k", "v", "o"] {
            tensors.insert(
                format!("encoder.block.0.layer.0.SelfAttention.{k}.weight"),
                Array::ones(&[8, 8], Dtype::Bfloat16.as_i32()),
            );
        }
        tensors.insert(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight".into(),
            Array::zeros(&[8, 2], Dtype::Float32.as_i32()),
        );
        tensors.insert(
            "encoder.block.0.layer.0.layer_norm.weight".into(),
            Array::ones(&[8], Dtype::Bfloat16.as_i32()),
        );
        tensors.insert(
            "encoder.block.0.layer.1.layer_norm.weight".into(),
            Array::ones(&[8], Dtype::Bfloat16.as_i32()),
        );
        tensors.insert(
            "encoder.block.0.layer.1.DenseReluDense.wi_0.weight".into(),
            Array::ones(&[16, 8], Dtype::Bfloat16.as_i32()),
        );
        tensors.insert(
            "encoder.block.0.layer.1.DenseReluDense.wi_1.weight".into(),
            Array::ones(&[16, 8], Dtype::Bfloat16.as_i32()),
        );
        tensors.insert(
            "encoder.block.0.layer.1.DenseReluDense.wo.weight".into(),
            Array::ones(&[8, 16], Dtype::Bfloat16.as_i32()),
        );
        tensors.insert(
            "encoder.final_layer_norm.weight".into(),
            Array::ones(&[8], Dtype::Bfloat16.as_i32()),
        );

        let enc = Umt5Encoder::from_tensors(
            cfg,
            &mut tensors,
            None,
            Dtype::Bfloat16,
            QuantizationMode::None,
        )
        .unwrap();
        let ids = Array::from_slice(&[1i32, 2, 0, 0], &[1, 4]);
        let mask = Array::from_slice(&[1i32, 1, 0, 0], &[1, 4]);
        let out = enc.forward_ids(&ids, Some(&mask)).unwrap();
        out.eval();
        assert_eq!(out.shape(), &[1, 4, 8]);
    }
}
