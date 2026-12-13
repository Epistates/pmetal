//! Top-level Cohere Transcribe 2.0 model and strict checkpoint weight loader.

use super::alignment_head::CohereAlignmentHead;
use super::config::CohereAsrConfig;
use super::decoder::CohereDecoder;
use super::encoder::CohereEncoder;
use crate::error::{Result, SpeechError};
use pmetal_models::loader::{LoadPolicy, assign_weights};
use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::impl_module_params;
use std::collections::HashMap;

/// Full `CohereAsrV2ForConditionalGeneration` model.
#[derive(Debug)]
pub(crate) struct CohereAsrV2Model {
    pub(crate) encoder: CohereEncoder,
    pub(crate) decoder: CohereDecoder,
    pub(crate) alignment_head: Option<CohereAlignmentHead>,
    pub(crate) config: CohereAsrConfig,
}
impl_module_params!(CohereAsrV2Model; encoder, decoder, alignment_head);

impl CohereAsrV2Model {
    pub(crate) fn new(config: &CohereAsrConfig) -> Result<Self> {
        let alignment_head = config
            .alignment_head_config
            .as_ref()
            .map(|head_cfg| CohereAlignmentHead::new(config, head_cfg))
            .transpose()?;
        Ok(Self {
            encoder: CohereEncoder::new(&config.encoder_config)?,
            decoder: CohereDecoder::new(config)?,
            alignment_head,
            config: config.clone(),
        })
    }

    pub(crate) fn from_tensors(
        config: &CohereAsrConfig,
        tensors: HashMap<String, Array>,
        dtype: Option<Dtype>,
    ) -> Result<Self> {
        let mut model = Self::new(config)?;
        let remapped = remap_checkpoint_tensors(config, tensors, dtype)?;
        assign_weights(&mut model, remapped, &LoadPolicy::strict())?;
        Ok(model)
    }

    pub(crate) fn encoder_capture_layers(&self, want_ctc: bool, want_boundary: bool) -> Vec<usize> {
        let Some(head) = &self.alignment_head else {
            return Vec::new();
        };
        let mut layers = Vec::new();
        if want_ctc {
            layers.push(head.word_timestamp_layer);
        }
        if want_boundary && !layers.contains(&head.word_boundary_layer) {
            layers.push(head.word_boundary_layer);
        }
        layers
    }
}

fn remap_checkpoint_tensors(
    config: &CohereAsrConfig,
    tensors: HashMap<String, Array>,
    dtype: Option<Dtype>,
) -> Result<HashMap<String, Array>> {
    let mut out = HashMap::with_capacity(tensors.len());
    let num_stages = config.encoder_config.subsampling_stages();
    let ts_layer = config
        .alignment_head_config
        .as_ref()
        .map(|h| h.word_timestamp_layer);

    for (raw_key, value) in tensors {
        if raw_key.starts_with("preprocessor.featurizer.")
            || raw_key.ends_with(".num_batches_tracked")
        {
            continue;
        }
        // Optional tied output copy in HF exports.
        if config.tie_word_embeddings && raw_key == "proj_out.weight" {
            continue;
        }

        let mapped_key = map_key(&raw_key, num_stages, ts_layer)?;
        let is_alignment = mapped_key.starts_with("alignment_head.");

        let mut tensor = convert_conv_layout(&mapped_key, value);
        if mapped_key == "alignment_head.ctc.weight" && tensor.ndim() == 3 {
            tensor = tensor.squeeze_axes(&[2]);
        }

        // Alignment heads always execute in Float32 (`_keep_in_fp32_modules_strict`).
        if is_alignment {
            tensor = tensor.as_dtype(Dtype::Float32);
        } else if let Some(target_dtype) = dtype {
            tensor = tensor.as_dtype(target_dtype);
        }

        out.insert(mapped_key, tensor);
    }
    Ok(out)
}

fn map_key(key: &str, num_stages: usize, ts_layer: Option<usize>) -> Result<String> {
    // 1. NeMo layout (official CohereLabs/cohere-transcribe-2.0[-nano] checkpoints)
    if let Some(rest) = key.strip_prefix("encoder.pre_encode.conv.") {
        if let Some(tail) = rest.strip_prefix("0.") {
            return Ok(format!("encoder.pre_encode.conv0.{tail}"));
        }
        if let Some((idx_str, tail)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            for s in 0..num_stages.saturating_sub(1) {
                let dw_idx = 3 * s + 2;
                let pw_idx = 3 * s + 3;
                if idx == dw_idx {
                    return Ok(format!("encoder.pre_encode.stages.{s}.dw.{tail}"));
                }
                if idx == pw_idx {
                    return Ok(format!("encoder.pre_encode.stages.{s}.pw.{tail}"));
                }
            }
        }
        return Err(SpeechError::Load(format!(
            "unrecognized pre_encode conv key `{key}`"
        )));
    }
    if key.starts_with("encoder.") {
        return Ok(key.to_owned());
    }
    if let Some(rest) = key.strip_prefix("transf_decoder._decoder.") {
        if let Some(tail) = rest.strip_prefix("embedding.token_embedding.") {
            return Ok(format!("decoder.token_embedding.{tail}"));
        }
        return Ok(format!("decoder.{rest}"));
    }
    if let Some(rest) = key.strip_prefix("aux_ctc.boundary_head.") {
        return Ok(format!("alignment_head.boundary.{rest}"));
    }
    if let Some(rest) = key.strip_prefix("aux_ctc.heads.")
        && let Some(layer) = ts_layer
    {
        let prefix = format!("{layer}.net.1.");
        if let Some(tail) = rest.strip_prefix(&prefix) {
            return Ok(format!("alignment_head.ctc.{tail}"));
        }
    }

    // 2. HF `CohereAsrV2ForConditionalGeneration` layout fallback
    if let Some(rest) = key.strip_prefix("model.encoder.") {
        if let Some(sub_rest) = rest.strip_prefix("subsampler.") {
            if let Some(tail) = sub_rest.strip_prefix("linear.") {
                return Ok(format!("encoder.pre_encode.out.{tail}"));
            }
            if let Some(conv_rest) = sub_rest.strip_prefix("layers.") {
                return map_key(
                    &format!("encoder.pre_encode.conv.{conv_rest}"),
                    num_stages,
                    ts_layer,
                );
            }
        }
        if let Some(tail) = rest.strip_prefix("out_norm.") {
            return Ok(format!("encoder.final_norm.{tail}"));
        }
        if let Some(layer_rest) = rest.strip_prefix("layers.") {
            let mapped = layer_rest
                .replace(".self_attn.q_proj.", ".self_attn.linear_q.")
                .replace(".self_attn.k_proj.", ".self_attn.linear_k.")
                .replace(".self_attn.v_proj.", ".self_attn.linear_v.")
                .replace(".self_attn.o_proj.", ".self_attn.linear_out.")
                .replace(".conv.norm.", ".conv.batch_norm.");
            return Ok(format!("encoder.layers.{mapped}"));
        }
        return Ok(format!("encoder.{rest}"));
    }
    if let Some(rest) = key.strip_prefix("model.multi_modal_projector.linear.") {
        return Ok(format!("decoder.encoder_bridge.{rest}"));
    }
    if let Some(rest) = key.strip_prefix("model.decoder.") {
        if let Some(tail) = rest.strip_prefix("embed_tokens.") {
            return Ok(format!("decoder.token_embedding.{tail}"));
        }
        if let Some(tail) = rest.strip_prefix("norm.") {
            return Ok(format!("decoder.final_norm.{tail}"));
        }
        if let Some(layer_rest) = rest.strip_prefix("layers.") {
            let mapped = layer_rest
                .replace(".input_layernorm.", ".self_norm.")
                .replace(".self_attn.", ".self_attention.")
                .replace(".post_attention_layernorm.", ".cross_norm.")
                .replace(".encoder_attn.", ".cross_attention.")
                .replace(".final_layernorm.", ".ffn_norm.")
                .replace(".mlp.", ".ffn.");
            return Ok(format!("decoder.layers.{mapped}"));
        }
        return Ok(format!("decoder.{rest}"));
    }
    if let Some(rest) = key.strip_prefix("alignment_head.") {
        if let Some(ctc_rest) = rest.strip_prefix("word_timestamp_head.")
            && let Some(layer) = ts_layer
        {
            let prefix = format!("{layer}.");
            if let Some(tail) = ctc_rest.strip_prefix(&prefix) {
                return Ok(format!("alignment_head.ctc.{tail}"));
            }
        }
        if let Some(proj_rest) = rest.strip_prefix("projector.") {
            if let Some(tail) = proj_rest.strip_prefix("encoder_projection.") {
                return Ok(format!("alignment_head.boundary.enc_proj.{tail}"));
            }
            if proj_rest == "subframe_embeddings" {
                return Ok("alignment_head.boundary.sub".to_owned());
            }
            if let Some(tail) = proj_rest.strip_prefix("mel_projection.") {
                return Ok(format!("alignment_head.boundary.mel_proj.{tail}"));
            }
        }
        if let Some(wb_rest) = rest.strip_prefix("word_boundary_head.") {
            if let Some(tail) = wb_rest.strip_prefix("classifier.") {
                return Ok(format!("alignment_head.boundary.out.{tail}"));
            }
            if let Some(blk_rest) = wb_rest.strip_prefix("blocks.") {
                let mapped = blk_rest.replace(".pointwise_conv.", ".pw.");
                return Ok(format!("alignment_head.boundary.blocks.{mapped}"));
            }
        }
    }

    Ok(key.to_owned())
}

fn convert_conv_layout(mapped_key: &str, value: Array) -> Array {
    if !mapped_key.ends_with(".weight") {
        return value;
    }
    if mapped_key.starts_with("encoder.pre_encode.conv0.") || mapped_key.contains(".stages.") {
        // Conv2d PyTorch [O, I, KH, KW] -> MLX [O, KH, KW, I].
        if value.ndim() == 4 {
            let s = value.shape();
            let is_torch_1x1 =
                mapped_key.contains(".pw.weight") && s[2] == 1 && s[3] == 1 && s[1] > 1;
            let is_torch_spatial = s[1] == 1 && s[2] > 1 && s[3] > 1;
            if is_torch_1x1 || is_torch_spatial || (s[2] == s[3] && s[2] > 1 && s[3] > 1) {
                return value.transpose_axes(&[0, 2, 3, 1]);
            }
        }
    } else if (mapped_key.contains(".conv.") && !mapped_key.contains(".batch_norm."))
        || mapped_key.starts_with("alignment_head.boundary.mel_proj.")
        || (mapped_key.starts_with("alignment_head.boundary.blocks.")
            && (mapped_key.ends_with(".conv.weight") || mapped_key.ends_with(".pw.weight")))
        || mapped_key == "alignment_head.boundary.out.weight"
    {
        // Conv1d PyTorch [O, I, K] -> MLX [O, K, I].
        if value.ndim() == 3 {
            return value.transpose_axes(&[0, 2, 1]);
        }
    }
    value
}
