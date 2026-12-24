//! Loading and saving the BERT-family encoders (BERT, RoBERTa, DistilBERT).
//!
//! The model's parameter tree is its own (`layers.0.attention.query`,
//! `layers.0.attention_output.layer_norm`); the checkpoints are
//! `transformers`' (`encoder.layer.0.attention.self.query`,
//! `encoder.layer.0.attention.output.LayerNorm`; DistilBERT:
//! `transformer.layer.0.attention.q_lin`). One table per family names the
//! pairs, and both directions read it, so what [`bert_checkpoint_tensors`]
//! writes is what [`load_bert_weights`] reads and what `transformers` reads.

use pmetal_runtime::compat::{Array, ModuleParametersExt};
use std::collections::HashMap;

use super::assign::assign_renamed;
use super::{Exemption, LoadError, LoadPolicy};
use crate::architectures::bert::{BertModel, EncoderFamily};
use crate::architectures::encoder::EncoderModel;
use crate::architectures::modernbert::ModernBertModel;

/// `(model tail, checkpoint tail)` of each tensor group in an encoder layer,
/// after `layers.{i}.` and the family's layer prefix respectively.
fn layer_table(family: EncoderFamily) -> &'static [(&'static str, &'static str)] {
    match family {
        EncoderFamily::Bert | EncoderFamily::Roberta => &[
            ("attention.query", "attention.self.query"),
            ("attention.key", "attention.self.key"),
            ("attention.value", "attention.self.value"),
            ("attention_output.dense", "attention.output.dense"),
            ("attention_output.layer_norm", "attention.output.LayerNorm"),
            ("intermediate.dense", "intermediate.dense"),
            ("output.dense", "output.dense"),
            ("output.layer_norm", "output.LayerNorm"),
        ],
        EncoderFamily::DistilBert => &[
            ("attention.query", "attention.q_lin"),
            ("attention.key", "attention.k_lin"),
            ("attention.value", "attention.v_lin"),
            ("attention_output.dense", "attention.out_lin"),
            ("attention_output.layer_norm", "sa_layer_norm"),
            ("intermediate.dense", "ffn.lin1"),
            ("output.dense", "ffn.lin2"),
            ("output.layer_norm", "output_layer_norm"),
        ],
    }
}

/// Where the layers sit in a checkpoint.
fn layer_prefix(family: EncoderFamily) -> &'static str {
    match family {
        EncoderFamily::Bert | EncoderFamily::Roberta => "encoder.layer.",
        EncoderFamily::DistilBert => "transformer.layer.",
    }
}

/// The model parameter a checkpoint tensor names, or the key itself when it
/// names none (a task head, the pooler, a buffer), so that the load reports it.
///
/// A task model (`BertForMaskedLM`, `RobertaForSequenceClassification`) puts
/// the encoder under the family's prefix; a bare `*Model` does not. TensorFlow-era
/// checkpoints name LayerNorm's tensors `gamma` and `beta`.
pub fn bert_param_name(family: EncoderFamily, key: &str) -> String {
    let name = key.strip_prefix(family.prefix()).unwrap_or(key);
    let name = if name.contains("LayerNorm") || name.contains("layer_norm") {
        name.strip_suffix(".gamma")
            .map(|n| format!("{n}.weight"))
            .or_else(|| name.strip_suffix(".beta").map(|n| format!("{n}.bias")))
            .unwrap_or_else(|| name.to_string())
    } else {
        name.to_string()
    };

    if let Some(rest) = name.strip_prefix("embeddings.") {
        return match rest.strip_prefix("LayerNorm.") {
            Some(param) => format!("embeddings.layer_norm.{param}"),
            None if rest.ends_with("_embeddings.weight") => name,
            None => return key.to_string(),
        };
    }
    if let Some(rest) = name.strip_prefix(layer_prefix(family))
        && let Some((index, tail)) = rest.split_once('.')
        && index.bytes().all(|b| b.is_ascii_digit())
    {
        for (model, checkpoint) in layer_table(family) {
            if let Some(param) = tail
                .strip_prefix(checkpoint)
                .and_then(|p| p.strip_prefix('.'))
                .filter(|p| matches!(*p, "weight" | "bias"))
            {
                return format!("layers.{index}.{model}.{param}");
            }
        }
    }
    key.to_string()
}

/// The checkpoint name (the bare `*Model` layout, no family prefix) of a model
/// parameter: the inverse of [`bert_param_name`].
pub fn bert_checkpoint_name(family: EncoderFamily, parameter: &str) -> String {
    if let Some(param) = parameter.strip_prefix("embeddings.layer_norm.") {
        return format!("embeddings.LayerNorm.{param}");
    }
    if let Some(rest) = parameter.strip_prefix("layers.")
        && let Some((index, tail)) = rest.split_once('.')
    {
        for (model, checkpoint) in layer_table(family) {
            if let Some(param) = tail.strip_prefix(model).and_then(|p| p.strip_prefix('.')) {
                return format!("{}{index}.{checkpoint}.{param}", layer_prefix(family));
            }
        }
    }
    parameter.to_string()
}

/// Prefixes for the two linear projections of the inference head.
fn classifier_names(family: EncoderFamily) -> [(&'static str, &'static str); 2] {
    let (dense, output) = match family {
        EncoderFamily::Bert => ("bert.pooler.dense.", "classifier."),
        EncoderFamily::Roberta => ("classifier.dense.", "classifier.out_proj."),
        EncoderFamily::DistilBert => ("pre_classifier.", "classifier."),
    };
    [
        ("classifier.dense.", dense),
        ("classifier.out_proj.", output),
    ]
}

fn task_parameter(family: EncoderFamily, key: &str) -> String {
    for (name, source) in classifier_names(family) {
        if let Some(suffix @ ("weight" | "bias")) = key.strip_prefix(source) {
            return format!("{name}{suffix}");
        }
    }
    bert_param_name(family, key)
}

fn task_checkpoint(family: EncoderFamily, key: &str) -> String {
    for (name, target) in classifier_names(family) {
        if let Some(suffix) = key.strip_prefix(name) {
            return format!("{target}{suffix}");
        }
    }
    format!("{}{}", family.prefix(), bert_checkpoint_name(family, key))
}

/// Translate encoder adapter module names using the same layer names as
/// the checkpoint loader. Retains only the layout, never model weights.
#[derive(Clone, Copy)]
pub struct EncoderModuleNames {
    family: Option<EncoderFamily>,
    classifier: bool,
}

impl EncoderModuleNames {
    /// Resolve the module layout for a loaded encoder.
    pub fn new(model: &EncoderModel) -> Self {
        Self {
            family: match model {
                EncoderModel::Bert(m) => m.config.family().ok(),
                EncoderModel::ModernBert(_) => None,
            },
            classifier: model.classifier_metadata().is_some(),
        }
    }

    /// Translate a module path without its LoRA factor suffix.
    pub fn checkpoint(self, module: &str) -> String {
        let key = format!("{module}.weight");
        let name = match self.family {
            Some(f) if self.classifier => task_checkpoint(f, &key),
            Some(f) => bert_checkpoint_name(f, &key),
            None if self.classifier && module.starts_with("layers.") => format!("model.{key}"),
            None => key,
        };
        name.trim_end_matches(".weight").to_string()
    }

    /// Translate a PEFT target back to the model's linear module path.
    pub fn native(self, module: &str) -> String {
        let key = format!("{module}.weight");
        let name = match self.family {
            Some(f) if self.classifier => task_parameter(f, &key),
            Some(f) => bert_param_name(f, &key),
            None => key.strip_prefix("model.").unwrap_or(&key).to_string(),
        };
        name.trim_end_matches(".weight").to_string()
    }
}

/// Load a BERT, RoBERTa or DistilBERT encoder from a `transformers`
/// checkpoint: a bare `*Model` (as sentence-transformers saves it) or a task
/// model whose encoder sits under the family prefix.
///
/// Fails, naming the difference, unless every encoder tensor is consumed,
/// every parameter filled and every shape matches. A declared sequence
/// classification head is required and checked just like the encoder.
pub fn load_bert_weights(
    model: &mut BertModel,
    weights: HashMap<String, Array>,
) -> Result<(), LoadError> {
    let family = model
        .config
        .family()
        .map_err(|e| LoadError::SafeTensors(e.to_string()))?;
    let head = |pattern: &'static str| {
        Exemption::new(
            pattern,
            "a pooler or task head, which is not part of the encoder",
        )
    };
    let classifier = model.classifier.is_some();
    let mut policy = LoadPolicy::strict().allowing_unused_tensors(&[
        // Fixed position and segment buffers in older transformers exports.
        Exemption::new(
            "*embeddings.position_ids",
            "positions computed from the input",
        ),
        Exemption::new("*embeddings.token_type_ids", "provided by the tokenizer"),
    ]);
    if !classifier {
        policy = policy.allowing_unused_tensors(&[
            head("*pooler.*"),
            head("cls.*"),
            head("lm_head.*"),
            head("classifier.*"),
            head("qa_outputs.*"),
            head("vocab_transform.*"),
            head("vocab_layer_norm.*"),
            head("vocab_projector.*"),
            head("pre_classifier.*"),
            head("*predictions.*"),
        ]);
    }
    if model.config.sinusoidal_pos_embds {
        policy = policy.allowing_unloaded_params(&[Exemption::new(
            "embeddings.position_embeddings.weight",
            "sinusoidal position embeddings are initialized deterministically from config when omitted",
        )]);
    }
    assign_renamed(
        model,
        weights,
        |key, value| {
            let parameter = if classifier {
                task_parameter(family, key)
            } else {
                bert_param_name(family, key)
            };
            (parameter, value)
        },
        &policy,
    )
}

/// Load a ModernBERT encoder from a `transformers` checkpoint: a bare
/// `ModernBertModel` (as sentence-transformers saves it) or a task model whose
/// encoder sits under `model.`. The model's parameter names are the
/// checkpoint's, so the only rename is that prefix.
///
/// Fails unless every encoder tensor is consumed, every parameter filled and
/// every shape matches. A declared sequence classifier requires both the
/// prediction head and the output projection.
pub fn load_modernbert_weights(
    model: &mut ModernBertModel,
    weights: HashMap<String, Array>,
) -> Result<(), LoadError> {
    let head = |pattern: &'static str| {
        Exemption::new(pattern, "a task head, which is not part of the encoder")
    };
    let mut policy = LoadPolicy::strict();
    if model.head.is_none() {
        policy = policy.allowing_unused_tensors(&[
            head("head.*"),
            head("decoder.*"),
            head("classifier.*"),
            head("*pooler.*"),
        ]);
    }
    assign_renamed(
        model,
        weights,
        |key, value| (key.strip_prefix("model.").unwrap_or(key).to_string(), value),
        &policy,
    )
}

/// Load whichever encoder `model` is.
pub fn load_encoder_weights(
    model: &mut EncoderModel,
    weights: HashMap<String, Array>,
) -> Result<(), LoadError> {
    match model {
        EncoderModel::Bert(model) => load_bert_weights(model, weights),
        EncoderModel::ModernBert(model) => load_modernbert_weights(model, weights),
    }
}

/// The encoder's tensors under their `transformers` names, preserving
/// the task-model prefix and classification head when present, for
/// whichever encoder `model` is.
pub fn encoder_checkpoint_tensors(model: &EncoderModel) -> Result<Vec<(String, Array)>, LoadError> {
    match model {
        EncoderModel::Bert(model) => bert_checkpoint_tensors(model),
        EncoderModel::ModernBert(model) => {
            let mut tensors: Vec<(String, Array)> = model
                .flatten_params()
                .into_iter()
                .map(|(name, array)| {
                    let key = if model.head.is_some()
                        && !name.starts_with("classifier.")
                        && !name.starts_with("head.")
                    {
                        format!("model.{name}")
                    } else {
                        name.to_string()
                    };
                    (key, array)
                })
                .collect();
            tensors.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(tensors)
        }
    }
}

/// The encoder's tensors under their `transformers` names, preserving
/// the task-model prefix and classification head when present.
///
/// What a fine-tuned encoder is saved as.
pub fn bert_checkpoint_tensors(model: &BertModel) -> Result<Vec<(String, Array)>, LoadError> {
    let family = model
        .config
        .family()
        .map_err(|e| LoadError::SafeTensors(e.to_string()))?;
    let mut tensors: Vec<(String, Array)> = model
        .flatten_params()
        .into_iter()
        .map(|(name, array)| {
            let key = if model.classifier.is_some() {
                task_checkpoint(family, &name)
            } else {
                bert_checkpoint_name(family, &name)
            };
            (key, array)
        })
        .collect();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::bert::BertConfig;

    fn config(model_type: &str) -> BertConfig {
        BertConfig {
            vocab_size: 20,
            hidden_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 16,
            max_position_embeddings: 16,
            model_type: Some(model_type.to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn sequence_classification_uses_family_specific_layers_and_requires_every_weight() {
        for (family, architecture, dense, output, activate) in [
            (
                "bert",
                "BertForSequenceClassification",
                "bert.pooler.dense",
                "classifier",
                0.5_f32.tanh(),
            ),
            (
                "xlm-roberta",
                "XLMRobertaForSequenceClassification",
                "classifier.dense",
                "classifier.out_proj",
                0.5_f32.tanh(),
            ),
            (
                "distilbert",
                "DistilBertForSequenceClassification",
                "pre_classifier",
                "classifier",
                0.5,
            ),
        ] {
            let mut metadata = serde_json::to_value(config(family)).unwrap();
            metadata["architectures"] = serde_json::json!([architecture]);
            metadata["id2label"] = serde_json::json!({"0":"relevant","1":"irrelevant"});
            let build = || BertModel::from_config_str(&metadata.to_string()).unwrap();
            let model = build();
            assert_eq!(
                model
                    .classifier
                    .as_ref()
                    .unwrap()
                    .metadata
                    .default_positive_label,
                Some(0)
            );
            let mut weights: HashMap<_, _> = bert_checkpoint_tensors(&model)
                .unwrap()
                .into_iter()
                .collect();
            assert!(weights.contains_key(&format!(
                "{}embeddings.word_embeddings.weight",
                model.config.family().unwrap().prefix()
            )));
            let projection = format!("{output}.weight");
            assert!(weights.remove(&projection).is_some());
            let err = load_bert_weights(&mut build(), weights.clone()).unwrap_err();
            assert!(
                err.to_string().contains("classifier.out_proj.weight"),
                "{err}"
            );
            let mut output_weights = [0.0f32; 16];
            output_weights[0] = 2.0;
            output_weights[8] = -3.0;
            weights.insert(projection, Array::from_slice(&output_weights, &[2, 8]));
            weights.insert(
                format!("{output}.bias"),
                Array::from_slice(&[0.25f32, -0.25], &[2]),
            );
            weights.insert(format!("{dense}.weight"), Array::zeros_f32(&[8, 8]));
            weights.insert(
                format!("{dense}.bias"),
                Array::from_slice(&[0.5f32; 8], &[8]),
            );
            let mut model = build();
            load_bert_weights(&mut model, weights).unwrap();
            let ids = Array::from_slice(&[2i32, 3, 4, 5], &[1, 4]);
            let segments = Array::from_slice(&[0i32, 0, 1, 1], &[1, 4]);
            let logits = model.classify(&ids, None, Some(&segments)).unwrap();
            assert_eq!(logits.shape(), &[1, 2]);
            let data = logits.as_slice::<f32>();
            assert!((data[0] - (2.0 * activate + 0.25)).abs() < 1e-5, "{family}");
            assert!(
                (data[1] - (-3.0 * activate - 0.25)).abs() < 1e-5,
                "{family}"
            );
        }
    }

    #[test]
    fn modernbert_sequence_head_matches_masked_pooling_activation_and_layer_norm() {
        const H: usize = 32;
        for mean in [false, true] {
            let metadata = serde_json::json!({
                "model_type":"modernbert", "architectures":["ModernBertForSequenceClassification"],
                "vocab_size":20, "num_hidden_layers":1, "num_attention_heads":2,
                "hidden_size":H, "intermediate_size":48, "max_position_embeddings":32,
                "num_labels":1, "classifier_pooling": if mean {"mean"} else {"cls"},
                "classifier_activation":"relu", "classifier_bias":mean, "norm_bias":mean
            })
            .to_string();
            let build = || EncoderModel::from_config_str(&metadata).unwrap();
            let mut weights: HashMap<_, _> = encoder_checkpoint_tensors(&build())
                .unwrap()
                .into_iter()
                .collect();
            assert!(weights.contains_key("model.embeddings.tok_embeddings.weight"));
            assert_eq!(weights.contains_key("head.dense.bias"), mean);
            assert_eq!(weights.contains_key("head.norm.bias"), mean);
            assert!(weights.remove("head.norm.weight").is_some());
            let err = load_encoder_weights(&mut build(), weights.clone()).unwrap_err();
            assert!(err.to_string().contains("head.norm.weight"), "{err}");
            let mut eye = vec![0.0f32; H * H];
            for i in 0..H {
                eye[i * H + i] = 1.0;
            }
            weights.insert(
                "head.dense.weight".into(),
                Array::from_slice(&eye, &[H as i32, H as i32]),
            );
            weights.insert(
                "head.norm.weight".into(),
                Array::from_slice(&[1.0f32; H], &[H as i32]),
            );
            if mean {
                weights.insert("head.dense.bias".into(), Array::zeros_f32(&[H as i32]));
                weights.insert("head.norm.bias".into(), Array::zeros_f32(&[H as i32]));
            }
            weights.insert(
                "classifier.weight".into(),
                Array::from_slice(&eye[..H], &[1, H as i32]),
            );
            weights.insert(
                "classifier.bias".into(),
                Array::from_slice(&[0.125f32], &[1]),
            );
            let mut model = build();
            load_encoder_weights(&mut model, weights).unwrap();
            assert_eq!(model.relevance_index(), Some(0));
            let ids = Array::from_slice(&[1i32, 2, 3, 4, 0], &[1, 5]);
            let mask = Array::from_slice(&[1i32, 1, 1, 1, 0], &[1, 5]);
            let hidden = model.forward(&ids, Some(&mask)).unwrap();
            let values = hidden.as_slice::<f32>();
            let n = if mean { 4 } else { 1 };
            let activated = (0..H)
                .map(|j| {
                    let x = (0..n).map(|i| values[i * H + j]).sum::<f32>() / n as f32;
                    x.max(0.0)
                })
                .collect::<Vec<_>>();
            let mu = activated.iter().sum::<f32>() / H as f32;
            let variance = activated.iter().map(|v| (v - mu).powi(2)).sum::<f32>() / H as f32;
            let expected = (activated[0] - mu) / (variance + 1e-5).sqrt() + 0.125;
            let logits = model.classify(&ids, Some(&mask), None).unwrap();
            assert!((logits.item_f32() - expected).abs() < 1e-4, "mean={mean}");
        }
    }

    /// Every parameter of every family has a checkpoint name that maps back to
    /// it, under the bare layout and under the task-model prefix.
    #[test]
    fn checkpoint_names_and_parameter_names_are_inverses() {
        for model_type in ["bert", "roberta", "distilbert"] {
            let model = BertModel::new(config(model_type)).expect("builds");
            let family = model.config.family().unwrap();
            let names: Vec<String> = model
                .flatten_params()
                .keys()
                .map(|k| k.to_string())
                .collect();
            assert!(names.len() > 20, "{model_type}: {}", names.len());
            for name in names {
                let checkpoint = bert_checkpoint_name(family, &name);
                assert!(!checkpoint.starts_with("layers."), "{name} was not renamed");
                assert_eq!(bert_param_name(family, &checkpoint), name, "{model_type}");
                let prefixed = format!("{}{checkpoint}", family.prefix());
                assert_eq!(
                    bert_param_name(family, &prefixed),
                    name,
                    "{model_type} prefixed"
                );
            }
        }
    }

    #[test]
    fn tensorflow_era_layer_norm_names_and_unknown_keys() {
        let family = EncoderFamily::Bert;
        assert_eq!(
            bert_param_name(family, "bert.embeddings.LayerNorm.gamma"),
            "embeddings.layer_norm.weight"
        );
        assert_eq!(
            bert_param_name(family, "encoder.layer.1.output.LayerNorm.beta"),
            "layers.1.output.layer_norm.bias"
        );
        for unknown in [
            "cls.predictions.bias",
            "bert.pooler.dense.weight",
            "encoder.layer.0.attention.self.mystery.weight",
            "embeddings.position_ids",
        ] {
            assert_eq!(bert_param_name(family, unknown), unknown);
        }
    }
}
