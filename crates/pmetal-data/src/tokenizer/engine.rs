//! Keep format-specific APIs behind one tokenizer interface.
//!
//! `pmetal-data` is the sole crate in the workspace that still depends on
//! `tokenizers-legacy` (`tokenizers 0.23.2` with `onig`), because `tokenizers 1.0.1`
//! does not expose original-text byte offsets for SentencePiece, WordPiece, or
//! BERT SFT loss masking (nor arbitrary legacy Hub regexes).

mod pair;

use super::*;
use std::collections::HashMap;
use tokenizers::{DecodeOptions, EncodeOptions};
use tokenizers_legacy::Tokenizer as Legacy;

fn error(e: impl std::fmt::Display) -> PMetalError {
    PMetalError::Tokenizer(e.to_string())
}

/// Pre-validate any `Precompiled` normalizer entry before `tokenizers-legacy`
/// deserializes it, avoiding the upstream `.expect("Precompiled")` panic in
/// `tokenizers 0.23.2` (`src/normalizers/mod.rs:143`).
fn validate_precompiled_normalizers(value: &serde_json::Value) -> Result<()> {
    match value {
        serde_json::Value::Object(map) => {
            if map.get("type").and_then(serde_json::Value::as_str) == Some("Precompiled") {
                let raw = serde_json::to_string(value).map_err(error)?;
                let _: tokenizers_legacy::normalizers::Precompiled =
                    serde_json::from_str(&raw).map_err(error)?;
            }
            for child in map.values() {
                validate_precompiled_normalizers(child)?;
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                validate_precompiled_normalizers(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn legacy_batch(t: &Legacy, texts: Vec<&str>, add: bool) -> Result<Vec<Vec<u32>>> {
    t.encode_batch_fast(texts, add)
        .map(|es| es.into_iter().map(|e| e.get_ids().to_vec()).collect())
        .map_err(error)
}

/// A loaded tokenizer. Canonical files use Tokenizers 1.0. Older files and
/// GGUF retain their original normalization, Oniguruma patterns and offsets.
pub struct TokenizerEngine {
    backend: Backend,
    unbounded_legacy: std::sync::OnceLock<std::result::Result<Box<Legacy>, String>>,
    special_ids: std::sync::OnceLock<std::collections::HashSet<u32>>,
}

enum Backend {
    Legacy(Box<Legacy>),
    Canonical {
        tokenizer: tokenizers::Tokenizer,
        offsets: Option<Box<Legacy>>,
        prepend: Option<u32>,
    },
}

impl From<Legacy> for TokenizerEngine {
    fn from(value: Legacy) -> Self {
        Self {
            backend: Backend::Legacy(Box::new(value)),
            unbounded_legacy: Default::default(),
            special_ids: Default::default(),
        }
    }
}

// Some released tokenizers retain the last training batch's fixed padding
// and truncation (MiniLM uses 128 for both). Our API returns unpadded IDs,
// with context limits applied per request before constructing attention masks.
fn from_snapshot(mut tokenizer: Legacy) -> Result<Legacy> {
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).map_err(error)?;
    Ok(tokenizer)
}

impl TokenizerEngine {
    /// Load a tokenizer file without model-directory overrides.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| error(format!("{}: {e}", path.display())))?;
        let mut engine = Self::from_bytes(&bytes)?;
        if let Backend::Canonical { offsets, .. } = &mut engine.backend
            && let Some(dir) = path.parent().and_then(compat_tokenizer_dir)
        {
            let file = dir.join("tokenizer.json");
            if file.is_file() {
                match Legacy::from_file(&file) {
                    Ok(t) => *offsets = Some(Box::new(from_snapshot(t)?)),
                    Err(e) => {
                        tracing::warn!(path=%file.display(), "offset companion unavailable: {e}")
                    }
                }
            }
        }
        Ok(engine)
    }

    pub(super) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        // Validate UTF-8, full JSON syntax, `\uXXXX` escapes, numeric bounds,
        // trailing bytes, and nesting depth before calling `tokenizers-legacy`:
        // tokenizers 0.23.2 panics with `.expect("Helper")` in `decoders/mod.rs:90`
        // when `DecoderHelper::deserialize` fails, and `serde::de::IgnoredAny`
        // skips UTF-8 / surrogate validation inside ignored string literals.
        let raw = std::str::from_utf8(bytes).map_err(error)?;
        let mut value: serde_json::Value = serde_json::from_str(raw).map_err(error)?;
        if !value.is_object() {
            return Err(error("tokenizer JSON root must be an object"));
        }
        // Also pre-validate any `Precompiled` normalizer (even if JSON-escaped)
        // because tokenizers 0.23.2 panics with `.expect("Precompiled")` in
        // `normalizers/mod.rs:143`.
        if let Some(normalizer) = value.get("normalizer") {
            validate_precompiled_normalizers(normalizer)?;
        }
        // A single parse for existing files. Only try the new format when
        // the old reader refuses it. Never silently upgrade malformed v1.
        match Legacy::from_bytes(bytes) {
            Ok(t) => Ok(from_snapshot(t)?.into()),
            Err(legacy_error) => {
                if value.get("version").and_then(serde_json::Value::as_str) != Some("2.0") {
                    return Err(error(legacy_error));
                }
                // Strip any saved fixed padding/truncation on canonical 2.0
                // files, matching `from_snapshot` for legacy tokenizers.
                let mut stripped: Option<String> = None;
                if let Some(obj) = value.as_object_mut() {
                    let removed_pad = obj.remove("padding").is_some();
                    let removed_trunc = obj.remove("truncation").is_some();
                    if removed_pad || removed_trunc {
                        stripped = Some(serde_json::to_string(&value).map_err(error)?);
                    }
                }
                let json = stripped.as_deref().unwrap_or(raw);
                let tokenizer = tokenizers::from_json(json).map_err(error)?;
                Ok(Self {
                    backend: Backend::Canonical {
                        tokenizer,
                        offsets: None,
                        prepend: None,
                    },
                    unbounded_legacy: Default::default(),
                    special_ids: Default::default(),
                })
            }
        }
    }

    /// Access the canonical Tokenizers 1.x API for a 2.0 checkpoint.
    pub fn canonical(&self) -> Option<&tokenizers::Tokenizer> {
        match &self.backend {
            Backend::Canonical { tokenizer, .. } => Some(tokenizer),
            _ => None,
        }
    }

    /// Access the original 0.x API for a legacy or reconstructed tokenizer.
    pub fn legacy(&self) -> Option<&Legacy> {
        match &self.backend {
            Backend::Legacy(t) => Some(t),
            _ => None,
        }
    }

    pub(super) fn prepend_bos(&mut self, bos: String, id: u32) -> Result<()> {
        match &mut self.backend {
            Backend::Canonical { prepend, .. } => *prepend = Some(id),
            Backend::Legacy(t) => {
                let processor =
                    crate::gguf_tokenizer::special_tokens_processor(Some((bos, id)), None)?;
                let combined: tokenizers_legacy::processors::PostProcessorWrapper = match t
                    .get_post_processor()
                {
                    Some(existing) => tokenizers_legacy::processors::sequence::Sequence::new(vec![
                        existing.clone(),
                        processor.into(),
                    ])
                    .into(),
                    None => processor.into(),
                };
                t.with_post_processor(Some(combined));
            }
        }
        Ok(())
    }

    pub(super) fn adds_bos(&self, id: u32) -> bool {
        match &self.backend {
            Backend::Legacy(t) => t
                .encode_fast("", true)
                .is_ok_and(|e| e.get_ids().first() == Some(&id)),
            Backend::Canonical {
                tokenizer, prepend, ..
            } => match prepend {
                Some(bos) => *bos == id,
                None => tokenizer
                    .get_post_processor()
                    .single()
                    .prefix
                    .first()
                    .is_some_and(|&(token, _)| u32::from(token) == id),
            },
        }
    }

    /// Resolve a vocabulary entry, including added tokens.
    pub fn token_to_id(&self, text: &str) -> Option<u32> {
        match &self.backend {
            Backend::Legacy(t) => t.token_to_id(text),
            Backend::Canonical { tokenizer, .. } => tokenizer.token_to_id(text),
        }
    }

    /// Look up the token spelling for an id.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.backend {
            Backend::Legacy(t) => t.id_to_token(id),
            Backend::Canonical { tokenizer, .. } => tokenizer.id_to_token(id),
        }
    }

    /// Vocabulary size, optionally including added tokens.
    pub fn get_vocab_size(&self, added: bool) -> usize {
        match &self.backend {
            Backend::Legacy(t) => t.get_vocab_size(added),
            Backend::Canonical { tokenizer, .. } => tokenizer.get_vocab_size(added),
        }
    }

    /// Map token spellings to ids.
    pub fn get_vocab(&self, added: bool) -> HashMap<String, u32> {
        match &self.backend {
            Backend::Legacy(t) => t.get_vocab(added).into_iter().collect(),
            Backend::Canonical { tokenizer, .. } => tokenizer.get_vocab(added).collect(),
        }
    }

    /// Added token metadata. Control tokens are special for masking.
    pub fn get_added_tokens_decoder(&self) -> HashMap<u32, tokenizers_legacy::AddedToken> {
        match &self.backend {
            Backend::Legacy(t) => t.get_added_tokens_decoder().into_iter().collect(),
            Backend::Canonical { tokenizer, .. } => tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .map(|(id, t)| {
                    (
                        id,
                        tokenizers_legacy::AddedToken::from(t.content, t.special || t.control)
                            .normalized(t.normalized)
                            .single_word(t.single_word)
                            .lstrip(t.lstrip)
                            .rstrip(t.rstrip),
                    )
                })
                .collect(),
        }
    }

    /// Save in the original engine's format.
    pub fn save(&self, path: impl AsRef<Path>, pretty: bool) -> Result<()> {
        match &self.backend {
            Backend::Legacy(t) => t.save(path, pretty).map_err(error),
            Backend::Canonical {
                tokenizer, prepend, ..
            } => {
                let json = tokenizers::to_json(tokenizer).map_err(error)?;
                if pretty || prepend.is_some() {
                    let mut value: serde_json::Value =
                        serde_json::from_str(&json).map_err(error)?;
                    if let Some(bos_id) = *prepend {
                        inject_canonical_bos_prefix(&mut value, bos_id)?;
                    }
                    let bytes = if pretty {
                        serde_json::to_vec_pretty(&value).map_err(error)?
                    } else {
                        serde_json::to_vec(&value).map_err(error)?
                    };
                    std::fs::write(path, bytes)?;
                } else {
                    std::fs::write(path, json)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn bounded(&self, text: &str, add: bool, max_len: usize) -> Result<Vec<u32>> {
        if max_len == usize::MAX {
            return self.encode(text, add);
        }
        let legacy = match &self.backend {
            Backend::Legacy(t) => t,
            Backend::Canonical {
                tokenizer, prepend, ..
            } => {
                let mut ids = self.encode(text, add)?;
                if ids.len() <= max_len {
                    return Ok(ids);
                }
                let template = tokenizer.get_post_processor().single();
                let suffix = if add { template.suffix.len() } else { 0 };
                let framing = if add {
                    template.n_special() + usize::from(prepend.is_some())
                } else {
                    0
                };
                if max_len < framing {
                    return Err(error(format!(
                        "token limit {max_len} is smaller than the {framing} required special tokens"
                    )));
                }
                ids.drain(max_len - suffix..ids.len() - suffix);
                return Ok(ids);
            }
        };
        let encoding = legacy
            .encode_fast(text, add)
            .map_err(|e| pmetal_core::PMetalError::Tokenizer(e.to_string()))?;
        let ids = encoding.get_ids();
        if ids.len() <= max_len {
            return Ok(ids.to_vec());
        }
        let special = encoding.get_special_tokens_mask();
        let framing = special.iter().filter(|&&flag| flag != 0).count();
        let mut remaining = max_len.checked_sub(framing).ok_or_else(|| {
            pmetal_core::PMetalError::Tokenizer(format!(
                "token limit {max_len} is smaller than the {framing} required special tokens"
            ))
        })?;
        let mut trimmed = Vec::with_capacity(max_len);
        for (&id, &flag) in ids.iter().zip(special) {
            if flag == 0 {
                if remaining == 0 {
                    continue;
                }
                remaining -= 1;
            }
            trimmed.push(id);
        }
        Ok(trimmed)
    }

    pub(super) fn encode(&self, text: &str, add: bool) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Legacy(t) => t
                .encode_fast(text, add)
                .map(|e| e.get_ids().to_vec())
                .map_err(error),
            Backend::Canonical { .. } => self
                .batch(vec![text], add)?
                .pop()
                .ok_or_else(|| error("missing tokenizer result")),
        }
    }

    pub(crate) fn batch(&self, texts: Vec<&str>, add: bool) -> Result<Vec<Vec<u32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // Heavy-tail protection: when a batch has enough items and multiple
        // Rayon workers are active, probe cumulative byte lengths with the
        // 8-point CpuGrid skew check. Uniform batches take the zero-overhead
        // fast path; skewed batches (e.g. a 128k-char document mixed with
        // short prompts) are split into 4×workers byte-balanced slices and
        // dispatched largest-first so no worker tail-stalls.
        if texts.len() >= 16 && rayon::current_num_threads() > 1 {
            let prefix =
                crate::cpu_grid::CpuGrid::build_prefix_weights(&texts, |t| t.len() as u64 + 1);
            if crate::cpu_grid::CpuGrid::probe_skew(&prefix).is_skewed {
                return match &self.backend {
                    Backend::Legacy(t) => {
                        crate::cpu_grid::CpuGrid::par_try_map_from_prefix(&texts, &prefix, |text| {
                            t.encode_fast(*text, add)
                                .map(|e| e.get_ids().to_vec())
                                .map_err(error)
                        })
                    }
                    Backend::Canonical {
                        tokenizer, prepend, ..
                    } => crate::cpu_grid::CpuGrid::par_try_map_slices_from_prefix(
                        &texts,
                        &prefix,
                        |slice| {
                            let options = EncodeOptions::default()
                                .with_add_special_tokens(add)
                                .without_padding()
                                .without_truncation();
                            let encodings = tokenizer
                                .encode(slice.to_vec(), &options)
                                .wait()
                                .map_err(error)?;
                            Ok(encodings
                                .into_iter()
                                .map(|e| {
                                    let mut ids = e.ids().to_vec();
                                    if add && let Some(id) = prepend {
                                        ids.insert(0, *id);
                                    }
                                    ids
                                })
                                .collect())
                        },
                    ),
                };
            }
        }
        match &self.backend {
            Backend::Legacy(t) => legacy_batch(t, texts, add),
            Backend::Canonical {
                tokenizer, prepend, ..
            } => {
                let options = EncodeOptions::default()
                    .with_add_special_tokens(add)
                    .without_padding()
                    .without_truncation();
                let encodings = tokenizer.encode(texts, &options).wait().map_err(error)?;
                Ok(encodings
                    .into_iter()
                    .map(|e| {
                        let mut ids = e.ids().to_vec();
                        if add && let Some(id) = prepend {
                            ids.insert(0, *id);
                        }
                        ids
                    })
                    .collect())
            }
        }
    }

    pub(super) fn offsets(&self, texts: Vec<&str>, add: bool) -> Result<Vec<TokenizedText>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let (reader, reference) = match &self.backend {
            Backend::Legacy(t) => (t, None),
            Backend::Canonical {
                offsets: Some(t), ..
            } => (t, Some(self.batch(texts.clone(), add)?)),
            Backend::Canonical {
                offsets: None,
                prepend,
                ..
            } => return self.byte_offsets(texts, add, *prepend),
        };
        let special = self.special_ids.get_or_init(|| {
            self.get_added_tokens_decoder()
                .into_iter()
                .filter_map(|(id, t)| t.special.then_some(id))
                .collect()
        });
        reader
            .encode_batch(texts, add)
            .map_err(error)?
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut row = TokenizedText::from_encoding(e);
                if let Some(reference) = &reference
                    && reference.get(i) != Some(&row.ids)
                {
                    // A model-directory BOS override is applied outside the
                    // canonical file. A companion may already emit that BOS.
                    if add
                        && let Backend::Canonical {
                            prepend: Some(id), ..
                        } = &self.backend
                        && reference.get(i).and_then(|ids| ids.strip_prefix(&[*id]))
                            == Some(row.ids.as_slice())
                    {
                        row.ids.insert(0, *id);
                        row.tokens.insert(
                            0,
                            self.id_to_token(*id).ok_or_else(|| error("unknown BOS"))?,
                        );
                        row.offsets.insert(0, (0, 0));
                        row.special_tokens_mask.insert(0, true);
                    } else {
                        return Err(error(format!(
                            "offset companion disagrees with canonical token ids at row {i}"
                        )));
                    }
                }
                for (flag, id) in row.special_tokens_mask.iter_mut().zip(&row.ids) {
                    *flag |= special.contains(id);
                }
                Ok(row)
            })
            .collect()
    }

    pub(super) fn decode(&self, ids: &[u32], skip: bool) -> Result<String> {
        match &self.backend {
            Backend::Legacy(t) => t.decode(ids, skip).map_err(error),
            Backend::Canonical { tokenizer, .. } => tokenizer
                .decode(
                    ids,
                    &DecodeOptions::default().with_skip_special_tokens(skip),
                )
                .map_err(error),
        }
    }
}

fn inject_canonical_bos_prefix(value: &mut serde_json::Value, bos_id: u32) -> Result<()> {
    let root = value
        .as_object_mut()
        .ok_or_else(|| error("canonical tokenizer JSON must be an object"))?;
    let piece = serde_json::json!({ "ids": [bos_id] });
    match root.get_mut("post_processor") {
        Some(serde_json::Value::Object(pp))
            if pp.get("type").and_then(serde_json::Value::as_str) == Some("TemplateProcessing") =>
        {
            for key in ["single", "pair"] {
                if let Some(serde_json::Value::Array(arr)) = pp.get_mut(key) {
                    arr.insert(0, piece.clone());
                }
            }
        }
        Some(serde_json::Value::Null) | None => {
            root.insert(
                "post_processor".to_string(),
                serde_json::json!({
                    "type": "TemplateProcessing",
                    "single": [piece.clone(), { "seq": "A" }],
                    "pair": [piece, { "seq": "A" }, { "seq": "B" }],
                }),
            );
        }
        Some(other) => {
            return Err(error(format!(
                "cannot persist prepended BOS into unsupported post_processor: {other}"
            )));
        }
    }
    Ok(())
}

impl std::fmt::Debug for TokenizerEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenizerEngine")
            .field("canonical", &self.canonical().is_some())
            .field("vocab_size", &self.get_vocab_size(true))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::testing::{byte_level_bpe, word_level};

    fn canonical_json(legacy: &Tokenizer) -> String {
        tokenizers::canonicalize_str(&legacy.inner().legacy().unwrap().to_string(false).unwrap())
            .unwrap()
    }

    #[test]
    fn canonical_bpe_matches_legacy_ids_offsets_and_masks() {
        let legacy = byte_level_bpe(&["h i"], &["<s>", "<evt>"], Some("<s>"));
        let mut json: serde_json::Value = serde_json::from_str(&canonical_json(&legacy)).unwrap();
        json["role_to_token"] = serde_json::json!({"bos_token":"<s>","eos_token":"<evt>"});
        let current = Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap();
        assert!(current.inner().canonical().is_some());
        assert!(legacy.inner().decodes_raw_bytes());
        assert!(current.inner().decodes_raw_bytes());
        assert_eq!(current.eos_token_id(), legacy.inner().token_to_id("<evt>"));
        let texts = ["hi🌙", "<s>hi", "<evt>", "", "café"];
        for add in [true, false] {
            let ids = legacy.encode_batch(&texts, add).unwrap();
            assert_eq!(current.encode_batch(&texts, add).unwrap(), ids);
            let rows = current.encode_batch_with_offsets(&texts, add).unwrap();
            assert_eq!(rows, legacy.encode_batch_with_offsets(&texts, add).unwrap());
            assert_eq!(rows[2].special_tokens_mask.last(), Some(&true));
            for (text, ids) in texts.iter().zip(ids) {
                assert_eq!(
                    current.decode_with_special_tokens(&ids).unwrap(),
                    legacy.decode_with_special_tokens(&ids).unwrap(),
                    "{text}"
                );
            }
        }
        assert!(current.encode_batch::<&str>(&[], true).unwrap().is_empty());
    }

    #[test]
    fn canonical_strips_saved_padding_truncation_and_persists_prepended_bos() {
        let source = byte_level_bpe(&["h i"], &["<bos>"], None);
        let bos_id = source.inner().token_to_id("<bos>").unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&canonical_json(&source)).unwrap();
        json["padding"] = serde_json::json!({
            "strategy": { "Fixed": 16 },
            "direction": "Right",
            "pad_to_multiple_of": null,
            "pad_id": 0,
            "pad_type_id": 0,
            "pad_token": "<bos>"
        });
        json["truncation"] = serde_json::json!({
            "direction": "Right",
            "max_length": 1,
            "strategy": "LongestFirst",
            "stride": 0
        });
        let mut engine = TokenizerEngine::from_bytes(json.to_string().as_bytes()).unwrap();
        let canonical = engine.canonical().unwrap();
        assert!(canonical.get_padding().is_none());
        assert!(canonical.get_truncation().is_none());

        assert!(!engine.adds_bos(bos_id));
        engine.prepend_bos("<bos>".into(), bos_id).unwrap();
        assert!(engine.adds_bos(bos_id));
        // A different token ID must report false when prepend overrides the prefix.
        assert!(!engine.adds_bos(bos_id.wrapping_add(1)));

        let dir = tempfile::tempdir().unwrap();
        let saved = dir.path().join("tokenizer.json");
        engine.save(&saved, false).unwrap();
        let reloaded = TokenizerEngine::from_file(&saved).unwrap();
        assert!(reloaded.adds_bos(bos_id));
        assert_eq!(
            reloaded.encode("hi", true).unwrap(),
            engine.encode("hi", true).unwrap()
        );
    }

    #[test]
    fn canonical_companion_respects_directory_bos_override() {
        let source = byte_level_bpe(&["h i"], &["<bos>"], None);
        let dir = tempfile::tempdir().unwrap();
        let compat = dir.path().join("tokenizer-compat");
        std::fs::create_dir(&compat).unwrap();
        source
            .inner()
            .save(compat.join("tokenizer.json"), false)
            .unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), canonical_json(&source)).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"bos_token":"<bos>","add_bos_token":true}"#,
        )
        .unwrap();
        let tok = Tokenizer::from_model_dir(dir.path()).unwrap();
        let row = tok.encode_with_offsets("hi", true).unwrap();
        assert_eq!(row.ids, tok.encode_with_special_tokens("hi").unwrap());
        assert_eq!(row.tokens, ["<bos>", "hi"]);
        assert_eq!(row.special_tokens_mask, [true, false]);
        assert_eq!(row.offsets, [(0, 0), (0, 2)]);
    }

    #[test]
    fn canonical_training_rejects_different_companion_ids() {
        let legacy = word_level(&["[UNK]", "hello", "there"], &[]);
        let wrong = word_level(&["[UNK]", "there", "hello"], &[]);
        let dir = tempfile::tempdir().unwrap();
        let compat = dir.path().join("tokenizer-compat");
        std::fs::create_dir(&compat).unwrap();
        let path = compat.join("tokenizer.json");
        std::fs::write(dir.path().join("tokenizer.json"), canonical_json(&legacy)).unwrap();
        let load = || Tokenizer::from_model_dir(dir.path()).unwrap();
        assert!(load().encode_with_offsets("hello", false).is_err());
        legacy.inner().save(&path, false).unwrap();
        assert_eq!(
            load().encode_with_offsets("hello", false).unwrap().offsets,
            [(0, 5)]
        );
        wrong.inner().save(&path, false).unwrap();
        assert!(
            load()
                .encode_with_offsets("hello", false)
                .unwrap_err()
                .to_string()
                .contains("disagrees")
        );
    }

    #[test]
    #[ignore = "requires PMETAL_QWEN3_EMBEDDING_DIR with the original tokenizer"]
    fn qwen3_embedding_preserves_last_token_under_truncation() {
        let dir = std::env::var_os("PMETAL_QWEN3_EMBEDDING_DIR").unwrap();
        let legacy = Tokenizer::from_model_dir(&dir).unwrap();
        let json = tokenizers::canonicalize_file(Path::new(&dir).join("tokenizer.json")).unwrap();
        let current = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        for text in ["", "Instruct: Search\nQuery:résumé 🌙", "东京 to Zürich"] {
            let mut expected = legacy.encode(text).unwrap();
            assert_eq!(current.encode(text).unwrap(), expected);
            expected.push(151643);
            for tokenizer in [&current, &legacy] {
                assert_eq!(
                    tokenizer.encode_with_special_tokens(text).unwrap(),
                    expected
                );
                assert!(
                    tokenizer
                        .encode_with_special_tokens_bounded(text, 0)
                        .is_err()
                );
                for cap in 1..=expected.len() {
                    let ids = tokenizer
                        .encode_with_special_tokens_bounded(text, cap)
                        .unwrap();
                    assert_eq!(ids.len(), cap);
                    assert_eq!(ids.last(), Some(&151643));
                    assert_eq!(ids[..cap - 1], expected[..cap - 1]);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires PMETAL_QWEN3_RERANKER_DIR with the original tokenizer"]
    fn qwen3_reranker_canonical_parity() {
        let dir = std::env::var_os("PMETAL_QWEN3_RERANKER_DIR").unwrap();
        let legacy = Tokenizer::from_model_dir(&dir).unwrap();
        let json = tokenizers::canonicalize_file(Path::new(&dir).join("tokenizer.json")).unwrap();
        let current = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let inputs = [
            "yes",
            "no",
            "<|im_start|>system\nJudge the document.<|im_end|>\n",
            "Résumé 👩‍💻 中文 १२३",
            "  trailing spaces  ",
            "",
            "한글",
        ];
        let rows = current.encode_batch_with_offsets(&inputs, false).unwrap();
        assert_eq!(rows[0].ids, [9693]);
        assert_eq!(rows[1].ids, [2152]);
        for (row, text) in rows.iter().zip(inputs) {
            assert_eq!(row.ids, legacy.encode(text).unwrap(), "{text}");
            assert_eq!(current.decode_with_special_tokens(&row.ids).unwrap(), text);
            assert!(row.offsets.iter().all(|&(a, b)| text.get(a..b).is_some()));
        }
    }

    #[test]
    fn skewed_batch_tokenization_matches_single_doc_encoding_bit_for_bit() {
        let legacy = byte_level_bpe(&["h i"], &["<s>"], Some("<s>"));
        let canonical = Tokenizer::from_bytes(canonical_json(&legacy).as_bytes()).unwrap();

        let short = "hi";
        let long = "hi ".repeat(512);
        let mut texts: Vec<&str> = vec![short; 56];
        for _ in 0..8 {
            texts.push(long.as_str());
        }

        for tok in [&legacy, &canonical] {
            for add in [false, true] {
                let batch = tok.encode_batch(&texts, add).unwrap();
                assert_eq!(batch.len(), texts.len());
                for (text, got) in texts.iter().zip(&batch) {
                    let want = if add {
                        tok.encode_with_special_tokens(text).unwrap()
                    } else {
                        tok.encode(text).unwrap()
                    };
                    assert_eq!(got, &want);
                }
            }
        }
    }
}
