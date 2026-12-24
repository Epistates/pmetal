//! Sentence-transformers metadata used by embeddings and retrieval.
use super::{EmbeddingDefaults, InferenceEngine, ServeError, ServeResult};
use pmetal_models::pooling::{PoolingMode, SentenceTransformerPipeline};
use std::collections::HashMap;
use std::path::Path;

mod classifier;

pub(super) struct EmbeddingProfile {
    pub(super) defaults: EmbeddingDefaults,
    prompts: HashMap<String, String>,
    pub(super) pending_pipeline: Option<SentenceTransformerPipeline>,
    modes: Vec<PoolingMode>,
    include_prompt: bool,
    pub(super) allows_pooling_override: bool,
    qwen: bool,
    default_prompt: Option<String>,
    pub(super) invalid: Option<String>,
}

impl EmbeddingProfile {
    pub(super) fn read(path: &Path, id: &str) -> Self {
        // Qwen3-Embedding advertises Qwen3ForCausalLM too. Converted
        // checkpoints sometimes omit the sentence-transformers files.
        let qwen = id.to_ascii_lowercase().contains("qwen3-embedding");
        let mut profile = Self {
            defaults: EmbeddingDefaults {
                pooling: if qwen {
                    PoolingMode::LastToken
                } else {
                    PoolingMode::Mean
                },
                normalize: true,
                max_input_tokens: None,
            },
            prompts: HashMap::new(),
            pending_pipeline: None,
            modes: Vec::new(),
            include_prompt: true,
            allows_pooling_override: true,
            qwen,
            default_prompt: None,
            invalid: None,
        };
        if qwen {
            profile.prompts.insert("query".into(), "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:".into());
            profile.prompts.insert("document".into(), String::new());
        }
        if path.is_file() {
            return profile;
        }
        match SentenceTransformerPipeline::from_dir(path) {
            Ok(Some(pipeline)) => {
                let config = pipeline.config();
                profile.defaults = EmbeddingDefaults {
                    pooling: config.pooling,
                    normalize: config.normalize,
                    max_input_tokens: config.max_seq_length,
                };
                profile.modes = pipeline.modes().to_vec();
                profile.include_prompt = pipeline.include_prompt();
                profile.allows_pooling_override = pipeline.allows_pooling_override();
                profile.pending_pipeline = Some(pipeline);
            }
            Ok(None) => {}
            Err(e) => {
                // A causal model can still generate. Do not silently serve
                // a different embedding from its published pipeline.
                profile.invalid = Some(e.to_string());
            }
        }
        #[derive(serde::Deserialize)]
        struct Prompts {
            prompts: Option<HashMap<String, String>>,
            default_prompt_name: Option<String>,
        }
        let result =
            std::fs::read(path.join("config_sentence_transformers.json")).and_then(|bytes| {
                serde_json::from_slice::<Prompts>(&bytes).map_err(std::io::Error::other)
            });
        match result {
            Ok(config) => {
                profile.prompts.extend(config.prompts.unwrap_or_default());
                if let Some(name) = config.default_prompt_name {
                    if profile.prompts.contains_key(&name) {
                        profile.default_prompt = Some(name);
                    } else {
                        profile.invalid = Some(format!("unknown default_prompt_name {name:?}"));
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => profile.invalid = Some(format!("config_sentence_transformers.json: {e}")),
        }
        profile
    }
}

impl InferenceEngine {
    pub(crate) fn is_cross_encoder(&self) -> bool {
        self.model_metadata().classifier.is_some()
            || self
                .model_metadata()
                .architecture
                .to_ascii_lowercase()
                .ends_with("forsequenceclassification")
    }

    /// A sentence-transformers pipeline may use a causal language model.
    /// Encoder-only backbones and classification heads cannot decode tokens.
    pub(crate) fn supports_generation(&self) -> bool {
        !self.encoder_only && !self.is_cross_encoder()
    }

    pub(crate) fn is_embedding_model(&self) -> bool {
        self.encoder_only || !self.embedding.modes.is_empty() || self.embedding.qwen
    }

    pub(crate) fn default_embedding_prompt(&self) -> Option<&str> {
        self.embedding.default_prompt.as_deref()
    }

    /// Exclude the prompt and its initial special tokens from pooling.
    /// A trailing separator on the prefix alone is absent at the join.
    pub(crate) fn prompt_exclusion(&self, name: &str) -> ServeResult<usize> {
        let Some(prefix) = self.embedding_prompt(name) else {
            return Ok(0);
        };
        if prefix.is_empty() || self.embedding.include_prompt {
            return Ok(0);
        }
        let row = self
            .tokenizer
            .encode_with_offsets(prefix, true)
            .map_err(|e| ServeError::invalid("prompt_name", e.to_string()))?;
        Ok(row
            .offsets
            .iter()
            .rposition(|&(a, b)| b > a)
            .map_or(0, |i| i + 1))
    }

    /// Pooling branches in the order consumed by the projection layers.
    pub fn embedding_pooling_modes(&self) -> &[PoolingMode] {
        if self.embedding.modes.is_empty() {
            std::slice::from_ref(&self.embedding.defaults.pooling)
        } else {
            &self.embedding.modes
        }
    }

    /// A named prompt from the checkpoint, including any trailing whitespace.
    pub fn embedding_prompt(&self, name: &str) -> Option<&str> {
        self.embedding.prompts.get(name).map(String::as_str)
    }

    pub(crate) fn tokenize_embedding_bounded(
        &self,
        text: &str,
        cap: usize,
    ) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode_with_special_tokens_bounded(text, cap)
            .map_err(|e| ServeError::invalid("input", e.to_string()))
    }

    pub(crate) fn tokenize_retrieval(
        &self,
        role: &str,
        text: &str,
        cap: usize,
    ) -> ServeResult<Vec<u32>> {
        match self.embedding_prompt(role) {
            Some(prefix) if !prefix.is_empty() => {
                self.tokenize_embedding_bounded(&format!("{prefix}{text}"), cap)
            }
            _ => self.tokenize_embedding_bounded(text, cap),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_embedding_uses_last_token_and_only_instructs_queries() {
        let dir = tempfile::tempdir().unwrap();
        let id = "Qwen/Qwen3-Embedding-0.6B";
        let profile = EmbeddingProfile::read(dir.path(), id);
        assert!(profile.qwen);
        assert_eq!(profile.defaults.pooling, PoolingMode::LastToken);
        assert!(profile.defaults.normalize);
        assert!(profile.prompts["query"].ends_with("\nQuery:"));
        assert!(profile.prompts["document"].is_empty());
        std::fs::write(
            dir.path().join("config_sentence_transformers.json"),
            r#"{"prompts":{"query":"Search: ","document":"Text: "}}"#,
        )
        .unwrap();
        let custom = EmbeddingProfile::read(dir.path(), id);
        assert_eq!(custom.prompts["query"], "Search: ");
        assert_eq!(custom.prompts["document"], "Text: ");
    }

    #[test]
    fn unsupported_modules_do_not_fall_back_to_mean_pooling() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("modules.json"),
            r#"[{"type":"Dense","path":"1_Dense"}]"#,
        )
        .unwrap();
        let profile = EmbeddingProfile::read(dir.path(), "example");
        assert!(profile.invalid.is_some());
    }
}
