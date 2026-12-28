//! Qwen3Next bundled multi-token prediction model.
//!
//! Qwen3.6-style checkpoints store a small MTP predictor under `mtp.*` in the
//! same safetensors as the target model. The predictor is not a standalone
//! draft LM: it consumes the current token embedding plus a hidden state from
//! the target/draft stream, runs a full-attention decoder layer, and projects
//! through the shared LM head.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_native_models::qwen3_native::family::canonical_checkpoint_key;
use pmetal_runtime::compat::{Array, Exception, Module, ModuleParametersExt, nn, ops, transforms};
use pmetal_runtime::impl_module_params;

use super::qwen3_next::{Qwen3NextConfig, Qwen3NextDecoderLayer, Qwen3NextRoutedExpertMode};

#[derive(Debug)]
pub struct Qwen3NextMtpModel {
    pub embed_tokens: nn::Embedding,
    pub fc: nn::Linear,
    pub layers: Vec<Qwen3NextDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub pre_fc_norm_embedding: nn::RmsNorm,
    pub pre_fc_norm_hidden: nn::RmsNorm,
    pub config: Qwen3NextConfig,
}
impl_module_params!(
    Qwen3NextMtpModel;
    embed_tokens,
    fc,
    layers,
    norm,
    pre_fc_norm_embedding,
    pre_fc_norm_hidden
);

impl Qwen3NextMtpModel {
    pub fn new(
        config: Qwen3NextConfig,
        routed_expert_mode: Qwen3NextRoutedExpertMode,
    ) -> Result<Self, Exception> {
        let num_mtp_layers = config.mtp_num_hidden_layers();
        if num_mtp_layers == 0 {
            return Err(Exception::custom(
                "Qwen MTP requested but config has no mtp_num_hidden_layers/num_nextn_predict_layers",
            ));
        }

        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let fc = nn::LinearBuilder::new(config.hidden_size * 2, config.hidden_size)
            .bias(false)
            .build()?;
        let layers = (0..num_mtp_layers)
            .map(|idx| Qwen3NextDecoderLayer::new_mtp(&config, idx, routed_expert_mode))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let pre_fc_norm_embedding = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;
        let pre_fc_norm_hidden = nn::RmsNormBuilder::new(config.hidden_size)
            .eps(config.rms_norm_eps)
            .build()?;

        Ok(Self {
            embed_tokens,
            fc,
            layers,
            norm,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            config,
        })
    }

    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        hidden_states: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        step_idx: usize,
    ) -> Result<Array, Exception> {
        let token_embeds = self.embed_tokens.forward(input_ids);
        let token_embeds = self.pre_fc_norm_embedding.forward(&token_embeds);
        let hidden_states = self.pre_fc_norm_hidden.forward(hidden_states);
        let fused = ops::concatenate_axis(&[&token_embeds, &hidden_states], -1);
        let mut h = self.fc.forward(&fused);

        let layer_idx = step_idx % self.layers.len();
        let layer = &mut self.layers[layer_idx];
        let kv = cache.map(|cache| (cache, layer_idx));
        h = layer.forward(&h, mask, kv, None, None)?;
        Ok(self.norm.forward(&h))
    }
}

#[derive(Debug)]
pub struct Qwen3NextMtpForCausalLM {
    pub model: Qwen3NextMtpModel,
    pub lm_head: Option<nn::Linear>,
    pub config: Qwen3NextConfig,
}
impl_module_params!(Qwen3NextMtpForCausalLM; model, lm_head);

impl Qwen3NextMtpForCausalLM {
    pub fn new(config: Qwen3NextConfig) -> Result<Self, Exception> {
        let model = Qwen3NextMtpModel::new(config.clone(), Qwen3NextRoutedExpertMode::Resident)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                nn::LinearBuilder::new(config.hidden_size, config.vocab_size)
                    .bias(false)
                    .build()?,
            )
        };
        Ok(Self {
            model,
            lm_head,
            config,
        })
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(KVCacheConfig::new(
            self.config.mtp_num_hidden_layers(),
            max_seq_len,
            self.config.get_num_kv_heads() as usize,
            self.config.get_head_dim() as usize,
        ))
    }

    fn lm_head_forward(&mut self, hidden: &Array) -> Result<Array, Exception> {
        if let Some(ref mut lm_head) = self.lm_head {
            lm_head.forward(hidden)
        } else {
            Ok(self.model.embed_tokens.as_linear(hidden))
        }
    }

    pub fn forward_logits(
        &mut self,
        input_ids: &Array,
        hidden_states: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        step_idx: usize,
    ) -> Result<(Array, Array), Exception> {
        let hidden = self
            .model
            .forward_hidden(input_ids, hidden_states, mask, cache, step_idx)?;
        let logits = self.lm_head_forward(&hidden)?;
        Ok((hidden, logits))
    }

    pub fn quantize_fp8_weights(&mut self) -> Result<(), Exception> {
        crate::fp8_utils::quantize_model_linears(self)
    }
}

/// Check the checkpoint inventory for the Qwen predictor's fusion matrix.
/// An MLX conversion may retain `mtp_num_hidden_layers` after removing the
/// predictor. For safetensors this reads only the header or the shard index.
/// Full tensor validation happens in [load_qwen3_next_mtp_from_dir].
pub fn has_qwen3_next_mtp_weights(model_dir: impl AsRef<Path>) -> Result<bool, Exception> {
    let dir = model_dir.as_ref();
    let is_predictor = |key: &str| {
        matches!(
            canonical_checkpoint_key(key).as_str(),
            "mtp.fc.weight" | "model.mtp.fc.weight"
        )
    };
    let inspect = || -> std::io::Result<bool> {
        use std::io::Error;
        let single = dir.join("model.safetensors");
        if single.try_exists()? {
            let (_, metadata) =
                pmetal_runtime::safetensors_header::read(&mut std::fs::File::open(single)?)?;
            return Ok(metadata.tensors().keys().any(|k| is_predictor(k)));
        }
        let mut index = dir.join("model.safetensors.index.json");
        if !index.try_exists()? {
            let torch = dir.join("pytorch_model.bin");
            if torch.try_exists()? {
                let archive =
                    pmetal_core::torch::TorchArchive::open(&torch).map_err(Error::other)?;
                return Ok(archive
                    .tensors(None)
                    .map_err(Error::other)?
                    .iter()
                    .any(|t| is_predictor(&t.name)));
            }
            index = dir.join("pytorch_model.bin.index.json");
            if !index.try_exists()? {
                return Ok(false);
            }
        }
        let index = crate::loader::WeightIndex::read(&index).map_err(Error::other)?;
        Ok(index.weight_map.keys().any(|k| is_predictor(k)))
    };
    inspect().map_err(|e| {
        Exception::custom(format!(
            "checking Qwen MTP weights in {}: {e}",
            dir.display()
        ))
    })
}

pub fn load_qwen3_next_mtp_from_dir(
    model_dir: impl AsRef<Path>,
    target_config: &Qwen3NextConfig,
) -> Result<Qwen3NextMtpForCausalLM, Exception> {
    let model_dir = model_dir.as_ref();
    if !has_qwen3_next_mtp_weights(model_dir)? {
        return Err(Exception::custom(format!(
            "{} contains no Qwen MTP predictor (missing mtp.fc.weight). Use a checkpoint with bundled MTP weights, supply a compatible --mtp-model, or disable --mtp.",
            model_dir.display()
        )));
    }
    let mut config = target_config.clone();
    if config.mtp_num_hidden_layers() == 0 {
        config.mtp_num_hidden_layers = Some(1);
    }
    // A separately trained head can differ in depth from the predictor
    // advertised by its target. It also stores actual RMSNorm multipliers
    // instead of the deltas in original Hugging Face checkpoints.
    let mut norm_deltas = None;
    let path = model_dir.join("config.json");
    if path.exists() {
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| Exception::custom(format!("{}: {e}", path.display())))?;
        let own = crate::dispatcher::config_value(&raw)
            .map_err(|e| Exception::custom(format!("{}: {e}", path.display())))?;
        let own = own.get("text_config").unwrap_or(&own);
        if let Some(dedicated) = own["mtp_use_dedicated_embeddings"].as_bool() {
            config.mtp_use_dedicated_embeddings = Some(dedicated);
        }
        if let Some(depth) = own["mtp_num_hidden_layers"]
            .as_u64()
            .or_else(|| own["num_nextn_predict_layers"].as_u64())
            .filter(|&n| n > 0)
        {
            config.mtp_num_hidden_layers = Some(
                i32::try_from(depth).map_err(|_| Exception::custom("invalid Qwen MTP depth"))?,
            );
        }
        norm_deltas = own["mtp_norm_deltas"].as_bool();
    }
    let should_shift_norms = norm_deltas.unwrap_or_else(|| {
        // Older PMetal exports identify their format only in metadata.json.
        !std::fs::read(model_dir.join("metadata.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|meta| meta["checkpoint_type"] == "qwen3_next_mtp")
    });

    let mut weights = crate::loader::load_weights_filtered(model_dir, keep_qwen3_next_mtp_weight)
        .map_err(|e| Exception::custom(format!("{e:?}")))?;
    // Check the advertised depth before it controls layer allocation.
    let layers: HashSet<_> = weights
        .keys()
        .filter_map(|key| {
            let key = canonical_checkpoint_key(key);
            let suffix = key
                .strip_prefix("model.mtp.layers.")
                .or_else(|| key.strip_prefix("mtp.layers."))?;
            suffix.split_once('.')?.0.parse::<usize>().ok()
        })
        .collect();
    if layers.len() != config.mtp_num_hidden_layers() || layers.iter().any(|&n| n >= layers.len()) {
        return Err(Exception::custom(format!(
            "Qwen MTP expected {} consecutive predictor layers starting at 0, found {layers:?}",
            config.mtp_num_hidden_layers()
        )));
    }
    sanitize_qwen3_next_mtp_weights(&mut weights, &config, should_shift_norms)?;
    let mut model = Qwen3NextMtpForCausalLM::new(config)?;
    load_qwen3_next_mtp_weights(&mut model, &weights)?;
    eval_mtp_parameters(&model)?;
    Ok(model)
}

/// The predictor's own tensors plus the two it shares with the target: the
/// embedding table and the head. Keys are matched in canonical form, so the
/// released `model.language_model.embed_tokens.weight` is kept like an
/// MLX-style `model.embed_tokens.weight`.
fn keep_qwen3_next_mtp_weight(key: &str) -> bool {
    let key = canonical_checkpoint_key(key);
    key.starts_with("mtp.")
        || key.starts_with("model.mtp.")
        || key == "model.embed_tokens.weight"
        || key == "lm_head.weight"
}

fn sanitize_qwen3_next_mtp_weights(
    weights: &mut HashMap<String, Array>,
    config: &Qwen3NextConfig,
    should_shift_norms: bool,
) -> Result<(), Exception> {
    // Canonicalize, then decide which embedding table the predictor reads.
    let mut canonical: HashMap<String, Array> = weights
        .drain()
        .map(|(key, value)| (canonical_checkpoint_key(&key), value))
        .collect();
    let dedicated = config.mtp_use_dedicated_embeddings.unwrap_or(false);
    let own_embed = ["mtp.embed_tokens.weight", "model.mtp.embed_tokens.weight"]
        .into_iter()
        .find_map(|key| canonical.remove(key));
    match (dedicated, own_embed) {
        (true, Some(embed)) => {
            canonical.insert("model.embed_tokens.weight".into(), embed);
        }
        (true, None) => {
            return Err(Exception::custom(
                "mtp_use_dedicated_embeddings is set but the checkpoint has no \
                 mtp.embed_tokens.weight",
            ));
        }
        (false, Some(_)) => {
            return Err(Exception::custom(
                "the checkpoint ships mtp.embed_tokens.weight but mtp_use_dedicated_embeddings \
                 is not set; refusing to guess which table the predictor reads",
            ));
        }
        (false, None) => {}
    }

    for (key, value) in canonical {
        let key = if let Some(rest) = key.strip_prefix("model.mtp.") {
            format!("model.{rest}")
        } else if let Some(rest) = key.strip_prefix("mtp.") {
            format!("model.{rest}")
        } else {
            key
        };
        weights.insert(key, value);
    }

    stack_mtp_expert_weights(weights, config)?;

    if should_shift_norms {
        let norm_suffixes = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
            "model.pre_fc_norm_embedding.weight",
            "model.pre_fc_norm_hidden.weight",
        ];
        let keys: Vec<String> = weights.keys().cloned().collect();
        for key in keys {
            if norm_suffixes.iter().any(|suffix| key.ends_with(suffix))
                && let Some(value) = weights.get(&key)
                && value.ndim() == 1
            {
                weights.insert(
                    key,
                    value.add(&Array::from_f32(1.0)).as_dtype(value.dtype()),
                );
            }
        }
    }

    if config.tie_word_embeddings {
        weights.remove("lm_head.weight");
    }
    Ok(())
}

fn stack_mtp_expert_weights(
    weights: &mut HashMap<String, Array>,
    config: &Qwen3NextConfig,
) -> Result<(), Exception> {
    let num_layers = config.mtp_num_hidden_layers();
    for layer_idx in 0..num_layers {
        let prefix = format!("model.layers.{layer_idx}.mlp");
        let fused_gate_up = format!("{prefix}.experts.gate_up_proj");
        let fused_down = format!("{prefix}.experts.down_proj");
        if let Some(gate_up) = weights.remove(&fused_gate_up) {
            let inter = config.moe_intermediate_size;
            let gate = ops::slice_axis(&gate_up, 1, 0, inter);
            let up = ops::slice_axis(&gate_up, 1, inter, inter * 2);
            weights.insert(format!("{prefix}.switch_mlp.gate_proj.weight"), gate);
            weights.insert(format!("{prefix}.switch_mlp.up_proj.weight"), up);
        }
        if let Some(down) = weights.remove(&fused_down) {
            weights.insert(format!("{prefix}.switch_mlp.down_proj.weight"), down);
        }

        for name in ["gate_proj", "up_proj", "down_proj"] {
            let mut expert_weights = Vec::new();
            for expert_idx in 0..config.num_experts {
                let key = format!("{prefix}.experts.{expert_idx}.{name}.weight");
                if let Some(weight) = weights.remove(&key) {
                    expert_weights.push(weight);
                }
            }
            if !expert_weights.is_empty() {
                let stacked = ops::stack_axis(&expert_weights, 0);
                let dest = match name {
                    "gate_proj" => format!("{prefix}.switch_mlp.gate_proj.weight"),
                    "up_proj" => format!("{prefix}.switch_mlp.up_proj.weight"),
                    "down_proj" => format!("{prefix}.switch_mlp.down_proj.weight"),
                    _ => unreachable!(),
                };
                weights.insert(dest, stacked);
            }
        }
    }
    Ok(())
}

fn load_qwen3_next_mtp_weights(
    model: &mut Qwen3NextMtpForCausalLM,
    weights: &HashMap<String, Array>,
) -> Result<(), Exception> {
    let mut params = model.flatten_params_mut();
    let expected_keys: HashSet<String> = params.keys().map(|key| key.to_string()).collect();
    let mut loaded = HashSet::new();
    let mut unmatched = Vec::new();

    for (key, value) in weights {
        if let Some(param) = params.get_mut(&**key) {
            if param.shape() != value.shape() || !value.dtype().is_float() {
                return Err(Exception::custom(format!(
                    "Qwen MTP {key} expected floating {:?}, found {:?} {:?}",
                    param.shape(),
                    value.dtype(),
                    value.shape()
                )));
            }
            **param = value.clone();
            loaded.insert(key.clone());
        } else {
            unmatched.push(key.clone());
        }
    }
    if !unmatched.is_empty() {
        unmatched.sort();
        return Err(Exception::custom(format!(
            "Qwen MTP weight loading found {} predictor tensor(s) no parameter consumes: {:?}",
            unmatched.len(),
            &unmatched[..unmatched.len().min(10)]
        )));
    }

    let missing: Vec<String> = expected_keys
        .difference(&loaded)
        .take(20)
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(Exception::custom(format!(
            "Qwen MTP weight loading is missing model parameters: {:?}",
            missing
        )));
    }
    Ok(())
}

fn eval_mtp_parameters(model: &Qwen3NextMtpForCausalLM) -> Result<(), Exception> {
    const PARAM_EVAL_BATCH_SIZE: usize = 128;
    let params = model.flatten_params();
    let arrays: Vec<Array> = params.into_values().collect();
    for chunk in arrays.chunks(PARAM_EVAL_BATCH_SIZE) {
        transforms::eval(chunk.iter())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> Qwen3NextConfig {
        Qwen3NextConfig {
            hidden_size: 4,
            intermediate_size: 8,
            num_hidden_layers: 4,
            num_attention_heads: 1,
            num_key_value_heads: Some(1),
            head_dim: Some(4),
            vocab_size: 16,
            num_experts: 0,
            mtp_num_hidden_layers: Some(1),
            ..Default::default()
        }
    }

    #[test]
    fn mtp_inventory_uses_tensor_names_instead_of_advertised_depth() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"mtp_num_hidden_layers":1}}"#,
        )
        .unwrap();
        let index = dir.join("model.safetensors.index.json");
        std::fs::write(&index,r#"{"weight_map":{"language_model.model.embed_tokens.weight":"not-opened.safetensors","language_model.lm_head.weight":"not-opened.safetensors"}}"#).unwrap();
        assert!(!has_qwen3_next_mtp_weights(dir).unwrap());
        let err = load_qwen3_next_mtp_from_dir(dir, &tiny_config()).unwrap_err();
        assert!(err.to_string().contains("--mtp-model"), "{err}");
        for key in [
            "mtp.fc.weight",
            "language_model.mtp.fc.weight",
            "model.language_model.mtp.fc.weight",
        ] {
            let data = serde_json::json!({"weight_map":{(key):"not-opened.safetensors"}});
            std::fs::write(&index, data.to_string()).unwrap();
            assert!(has_qwen3_next_mtp_weights(dir).unwrap());
        }
        // A single-file checkpoint has precedence over a stale shard index.
        use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
        let tensor = TensorView::new(Dtype::F32, vec![1], &[0; 4]).unwrap();
        serialize_to_file(
            [("lm_head.weight", tensor)],
            None,
            &dir.join("model.safetensors"),
        )
        .unwrap();
        assert!(!has_qwen3_next_mtp_weights(dir).unwrap());
    }

    #[test]
    fn qwen_mtp_sanitize_remaps_and_shifts_norms() {
        let config = tiny_config();
        let mut weights = HashMap::from([
            (
                "mtp.pre_fc_norm_hidden.weight".to_string(),
                Array::from_f32_slice(&[0.0, 0.5, 1.0, 1.5], &[4]),
            ),
            (
                "model.language_model.mtp.layers.0.self_attn.q_norm.weight".to_string(),
                Array::from_f32_slice(&[0.0, 0.0, 0.0, 0.0], &[4]),
            ),
        ]);

        sanitize_qwen3_next_mtp_weights(&mut weights, &config, true).unwrap();
        assert!(weights.contains_key("model.pre_fc_norm_hidden.weight"));
        assert!(weights.contains_key("model.layers.0.self_attn.q_norm.weight"));
        let shifted = weights
            .get("model.pre_fc_norm_hidden.weight")
            .unwrap()
            .clone();
        shifted.eval();
        let values: &[f32] = shifted.as_slice();
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[3] - 2.5).abs() < 1e-6);
    }
}
