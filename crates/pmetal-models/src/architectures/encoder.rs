//! The encoder-only models, behind one type.
//!
//! `ModelArchitecture::Bert` names every encoder this crate computes: BERT,
//! RoBERTa and DistilBERT (one [`BertModel`]) and ModernBERT (a different
//! block). [`EncoderModel`] is the model the dispatcher holds for it, so the
//! dispatcher, the server's embeddings endpoint and the embedding trainer need
//! not know which.

use pmetal_runtime::compat::{
    Array, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, VisitLinears,
};
use serde_json::Value;

use super::bert::BertModel;
use super::modernbert::ModernBertModel;

pub(super) fn is_sequence_classifier(config: &Value) -> bool {
    config["architectures"][0]
        .as_str()
        .is_some_and(|name| name.ends_with("ForSequenceClassification"))
}

/// How a sequence head's outputs relate to one another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationProblem {
    SingleLabelClassification,
    MultiLabelClassification,
    Regression,
}

/// Label metadata for the loaded projections. Label names can come from
/// either Transformers mapping, including a label2id-only checkpoint.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassifierMetadata {
    pub num_labels: usize,
    pub id2label: std::collections::BTreeMap<usize, String>,
    pub problem_type: ClassificationProblem,
    pub default_positive_label: Option<usize>,
}

impl ClassifierMetadata {
    pub(super) fn from_config(config: &Value) -> Result<Self, Exception> {
        use ClassificationProblem::*;
        use std::collections::BTreeMap;
        #[derive(serde::Deserialize)]
        struct Fields {
            num_labels: Option<usize>,
            id2label: Option<BTreeMap<usize, String>>,
            label2id: Option<BTreeMap<String, usize>>,
            problem_type: Option<ClassificationProblem>,
        }
        let fields: Fields = serde_json::from_value(config.clone())
            .map_err(|e| Exception::custom(format!("invalid classifier metadata: {e}")))?;
        let mut names = fields.id2label.unwrap_or_default();
        for (label, index) in fields.label2id.unwrap_or_default() {
            if let Some(original) = names.get(&index) {
                if original != &label {
                    return Err(Exception::custom(format!(
                        "conflicting classifier labels at index {index}"
                    )));
                }
            } else {
                names.insert(index, label);
            }
        }
        let count = fields
            .num_labels
            .unwrap_or(if names.is_empty() { 2 } else { names.len() });
        if !(1..=i32::MAX as usize).contains(&count)
            || (!names.is_empty() && (names.len() != count || names.keys().any(|&id| id >= count)))
        {
            return Err(Exception::custom(
                "expected contiguous classifier labels matching num_labels",
            ));
        }
        let problem_type = fields.problem_type.unwrap_or(if count == 1 {
            Regression
        } else {
            SingleLabelClassification
        });
        let default_positive_label = match (count, problem_type) {
            (1, _) => Some(0),
            (2, SingleLabelClassification) => {
                let label = |index| {
                    names
                        .get(&index)
                        .map(|s| s.to_ascii_lowercase())
                        .unwrap_or_default()
                };
                let reversed = matches!(
                    label(0).as_str(),
                    "relevant" | "positive" | "yes" | "true" | "1"
                ) || matches!(
                    label(1).as_str(),
                    "irrelevant" | "negative" | "no" | "false" | "0"
                );
                Some(usize::from(!reversed))
            }
            _ => None,
        };
        Ok(Self {
            num_labels: count,
            id2label: names,
            problem_type,
            default_positive_label,
        })
    }
}

/// A BERT-family or ModernBERT encoder.
#[derive(Debug)]
#[non_exhaustive]
pub enum EncoderModel {
    Bert(BertModel),
    ModernBert(ModernBertModel),
}

impl EncoderModel {
    /// Build from a `config.json` string, by its `model_type`: ModernBERT for
    /// `"modernbert"`, the BERT family for everything else it names.
    pub fn from_config_str(config_str: &str) -> Result<Self, Exception> {
        let config: Value =
            json5::from_str(config_str).map_err(|e| Exception::custom(e.to_string()))?;
        if config.get("model_type").and_then(Value::as_str) == Some("modernbert") {
            ModernBertModel::from_config_value(config).map(Self::ModernBert)
        } else {
            BertModel::from_config_value(config).map(Self::Bert)
        }
    }

    /// Encode `input_ids` (`[batch, length]`); `attention_mask` is `[batch,
    /// length]`, non-zero for real tokens. Returns `[batch, length, hidden]`.
    pub fn forward(
        &mut self,
        input_ids: &Array,
        attention_mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        match self {
            Self::Bert(model) => model.forward(input_ids, attention_mask),
            Self::ModernBert(model) => model.forward(input_ids, attention_mask),
        }
    }

    /// Raw logits for the trained sequence-classification head.
    pub fn classify(
        &mut self,
        ids: &Array,
        mask: Option<&Array>,
        segments: Option<&Array>,
    ) -> Result<Array, Exception> {
        match self {
            Self::Bert(m) => m.classify(ids, mask, segments),
            Self::ModernBert(m) => m.classify(ids, mask),
        }
    }

    /// Label names, output count and classification objective, when declared.
    pub fn classifier_metadata(&self) -> Option<&ClassifierMetadata> {
        match self {
            Self::Bert(m) => Some(&m.classifier.as_ref()?.metadata),
            Self::ModernBert(m) => Some(&m.head.as_ref()?.metadata),
        }
    }

    /// Default relevance column for a single-logit or binary classifier.
    pub fn relevance_index(&self) -> Option<usize> {
        self.classifier_metadata()?.default_positive_label
    }

    pub fn max_sequence_length(&self) -> usize {
        match self {
            Self::Bert(m) => m.config.max_sequence_length(),
            Self::ModernBert(m) => m.config.max_position_embeddings,
        }
    }

    pub fn padding_idx(&self) -> usize {
        match self {
            Self::Bert(m) => m.config.padding_idx(),
            Self::ModernBert(m) => m.config.pad_token_id.unwrap_or(0),
        }
    }

    pub fn token_types(&self) -> usize {
        match self {
            Self::Bert(m) => m.config.token_types(),
            Self::ModernBert(_) => 0,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Bert(model) => model.config.vocab_size,
            Self::ModernBert(model) => model.config.vocab_size,
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            Self::Bert(model) => model.config.hidden_size,
            Self::ModernBert(model) => model.config.hidden_size,
        }
    }
}

impl ModuleParameters for EncoderModel {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Bert(model) => model.num_parameters(),
            Self::ModernBert(model) => model.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Bert(model) => model.parameters(),
            Self::ModernBert(model) => model.parameters(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Bert(model) => model.trainable_parameters(),
            Self::ModernBert(model) => model.trainable_parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Bert(model) => model.parameters_mut(),
            Self::ModernBert(model) => model.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Bert(model) => model.freeze_parameters(recursive),
            Self::ModernBert(model) => model.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Bert(model) => model.unfreeze_parameters(recursive),
            Self::ModernBert(model) => model.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Bert(model) => model.all_frozen(),
            Self::ModernBert(model) => model.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Bert(model) => model.any_frozen(),
            Self::ModernBert(model) => model.any_frozen(),
        }
    }
}

impl VisitLinears for EncoderModel {
    fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::Linear),
    ) {
        match self {
            Self::Bert(model) => model.visit_linears_mut(prefix, f),
            Self::ModernBert(model) => model.visit_linears_mut(prefix, f),
        }
    }

    fn visit_embeddings_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::Embedding),
    ) {
        match self {
            Self::Bert(model) => model.visit_embeddings_mut(prefix, f),
            Self::ModernBert(model) => model.visit_embeddings_mut(prefix, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classifier_metadata_validates_both_label_maps_and_problem_type() {
        let input = json!({"label2id":{"yes": 0, "no": 1}});
        let meta = ClassifierMetadata::from_config(&input).unwrap();
        assert_eq!(meta.num_labels, 2);
        assert_eq!(meta.default_positive_label, Some(0));
        assert_eq!(meta.id2label[&0], "yes");
        for bad in [
            json!({"id2label":{"0":"no", "2":"yes"}}),
            json!({"num_labels":3, "id2label":{"0":"no","1":"yes"}}),
            json!({"label2id":{"yes":0}, "id2label":{"0":"no"}}),
            json!({"num_labels":0}),
            json!({"problem_type":"unknown"}),
        ] {
            assert!(ClassifierMetadata::from_config(&bad).is_err(), "{bad}");
        }
    }
}
