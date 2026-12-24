//! `Tokenizer`.

use std::path::PathBuf;
use std::sync::Arc;

use pmetal_data::Tokenizer;
use pmetal_data::chat_templates::ChatTemplate;
use pmetal_data::jinja_chat::{JinjaMessage, JinjaRenderOptions, render_chat_template};
use pyo3::prelude::*;

use crate::error::tokenizer_err;
use crate::hub::{HubArgs, resolve_model};

/// A model's tokenizer.
///
/// Immutable and shareable between threads; encoding and decoding release the
/// GIL.
#[pyclass(name = "Tokenizer", module = "pmetal", frozen)]
pub struct PyTokenizer {
    pub(crate) inner: Arc<Tokenizer>,
    /// Local tokenizer source.
    #[pyo3(get)]
    name_or_path: String,
    template: ChatTemplate,
    /// End-of-sequence text available to the chat template.
    #[pyo3(get)]
    eos_token: Option<String>,
    mapping: std::collections::HashMap<String, String>,
}

impl PyTokenizer {
    pub(crate) fn new(inner: Arc<Tokenizer>, path: &std::path::Path) -> Self {
        let name_or_path = path.to_string_lossy().into_owned();
        let dir = if path.is_file() && path.extension().is_some_and(|e| e == "json") {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        let mut template = inner.chat_template(dir, &name_or_path);
        let mut eos_token = inner.eos_token_str();
        let mut bos_token = inner
            .bos_token_id()
            .and_then(|id| inner.inner().id_to_token(id));
        if template.jinja_source.is_some() {
            bos_token = template.bos_token.take().or(bos_token);
            if !template.eos_token.is_empty() {
                eos_token = Some(template.eos_token.clone());
            }
        }
        template.bos_token = bos_token;
        Self {
            inner,
            name_or_path,
            template,
            eos_token,
            mapping: Default::default(),
        }
    }
}

/// The tokenizer of the model in `path` (directory with `tokenizer.json` or
/// `vocab.json`+`merges.txt`, or a GGUF file with an embedded tokenizer).
pub(crate) fn load_from_dir(path: &std::path::Path) -> PyResult<Tokenizer> {
    if !path.exists() {
        return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
            "{}: no such model path",
            path.display()
        )));
    }
    Tokenizer::from_model_path(path).map_err(|e| {
        if path.is_dir()
            && !path.join("tokenizer.json").is_file()
            && !path.join("vocab.json").is_file()
        {
            pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                "{}: no tokenizer.json ({e})",
                path.display()
            ))
        } else {
            tokenizer_err(format!("{}: {e}", path.display()))
        }
    })
}

#[pymethods]
impl PyTokenizer {
    /// Load a tokenizer from a `tokenizer.json` file.
    #[staticmethod]
    fn from_file(path: std::path::PathBuf) -> PyResult<Self> {
        if !path.is_file() {
            return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                "{}: no such tokenizer file",
                path.display()
            )));
        }
        let inner = Tokenizer::from_file(&path).map_err(tokenizer_err)?;
        Ok(Self::new(Arc::new(inner), &path))
    }

    /// Load the tokenizer of a model: a local directory, or a Hub id (its
    /// files are downloaded, and Ctrl-C interrupts the download).
    ///
    /// Special tokens (beginning, end, padding) are read from the model's own
    /// configuration, not guessed from their names.
    #[staticmethod]
    #[pyo3(signature = (model_id, *, revision=None, token=None))]
    fn from_pretrained(
        py: Python<'_>,
        model_id: PathBuf,
        revision: Option<String>,
        token: Option<String>,
    ) -> PyResult<Self> {
        let hub = HubArgs {
            revision,
            token,
            ..HubArgs::default()
        };
        let dir = resolve_model(py, &model_id.to_string_lossy(), &hub)?;
        let inner = load_from_dir(&dir)?;
        Ok(Self::new(Arc::new(inner), &dir))
    }

    /// Default Jinja source used to render conversations.
    #[getter]
    fn chat_template(&self) -> Option<&str> {
        self.template.jinja_source.as_deref()
    }

    /// Return a tokenizer sharing the vocabulary with a separate rendering configuration.
    #[pyo3(signature = (template, mapping=None, map_eos_token=true))]
    fn with_chat_template(
        &self,
        template: String,
        mapping: Option<std::collections::HashMap<String, String>>,
        map_eos_token: bool,
    ) -> Self {
        let mut mapping = mapping.unwrap_or_default();
        let mapped_eos = mapping.remove("eos_token");
        let mut configured = self.template.clone();
        // "auto" reapplies the checkpoint default to configure role mappings.
        // An explicitly different template replaces both checkpoint variants.
        if configured.jinja_source.as_deref() != Some(template.as_str()) {
            configured.tool_use_jinja_source = None;
        }
        configured.jinja_source = Some(template);
        Self {
            inner: self.inner.clone(),
            name_or_path: self.name_or_path.clone(),
            template: configured,
            eos_token: self
                .eos_token
                .clone()
                .or(if map_eos_token { mapped_eos } else { None }),
            mapping,
        }
    }

    /// Render text using the same Jinja engine as training and inference.
    #[pyo3(signature = (messages, *, add_generation_prompt=false, enable_thinking=None, tools=None, **kwargs))]
    fn apply_chat_template(
        &self,
        py: Python<'_>,
        messages: &Bound<'_, PyAny>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<String> {
        let source = self
            .template
            .jinja_source_for_tools(tools.is_some())
            .ok_or_else(|| {
                tokenizer_err("no chat template configured, select one with get_chat_template")
            })?;
        let mut messages: Vec<JinjaMessage> =
            serde_json::from_value(crate::json::to_value(messages)?).map_err(tokenizer_err)?;
        for message in &mut messages {
            if let Some(role) = self.mapping.get(&message.role) {
                message.role.clone_from(role);
            }
        }
        let tools = tools
            .map(|value| {
                serde_json::from_value(crate::json::to_value(value)?).map_err(tokenizer_err)
            })
            .transpose()?;
        let mut template_kwargs = self.template.special_tokens.clone();
        if let Some(kwargs) = kwargs {
            for (key, value) in kwargs.iter() {
                template_kwargs.insert(key.extract::<String>()?, crate::json::to_value(&value)?);
            }
        }
        let options = JinjaRenderOptions {
            template_kwargs,
            tools,
            add_generation_prompt,
            enable_thinking,
            bos_token: self.template.bos_token.clone(),
            eos_token: self.eos_token.clone(),
            ..Default::default()
        };
        py.detach(|| render_chat_template(source, &messages, &options))
            .map_err(tokenizer_err)
    }

    /// Token ids for `text`.
    fn encode(&self, py: Python<'_>, text: &str) -> PyResult<Vec<u32>> {
        let tokenizer = &self.inner;
        py.detach(|| tokenizer.encode(text)).map_err(tokenizer_err)
    }

    /// The text for token ids.
    fn decode(&self, py: Python<'_>, ids: Vec<u32>) -> PyResult<String> {
        let tokenizer = &self.inner;
        py.detach(|| tokenizer.decode(&ids)).map_err(tokenizer_err)
    }

    /// The vocabulary size.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// The padding token's id, if the tokenizer has one.
    #[getter]
    fn pad_token_id(&self) -> Option<u32> {
        self.inner.pad_token_id()
    }

    /// The end-of-sequence token's id, if the tokenizer has one.
    #[getter]
    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    /// The beginning-of-sequence token's id, if the tokenizer has one.
    #[getter]
    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }

    /// The unknown token's id, if the tokenizer has one.
    #[getter]
    fn unk_token_id(&self) -> Option<u32> {
        self.inner.unk_token_id()
    }

    fn __len__(&self) -> usize {
        self.inner.vocab_size()
    }

    fn __repr__(&self) -> String {
        format!("Tokenizer(vocab_size={})", self.inner.vocab_size())
    }
}
