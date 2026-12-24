//! Tokenizers released as `vocab.json` + `merges.txt` instead of
//! `tokenizer.json`.
//!
//! Some checkpoints (Qwen3-TTS among them) ship only the files a "slow"
//! GPT-2-style tokenizer reads: the vocabulary, the ordered merges, and
//! `tokenizer_config.json` with the tokenizer class and the added tokens.
//! transformers converts those to a fast tokenizer when it loads them; this
//! builds the same tokenizer, from the same pieces: byte-pair encoding over
//! the merges, the class's pre-tokenizer patterns and normalisation, the
//! byte-level alphabet, and every added token at its configured id.
//!
//! Only the classes whose conversion is known here are accepted
//! (`Qwen2Tokenizer`); another is an error rather than a guess, since cutting
//! text differently changes the ids of ordinary text.

use crate::gguf_tokenizer::{assemble_bpe, parse_merges, usable_merges};
use pmetal_core::{PMetalError, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use tokenizers_legacy::{AddedToken, Tokenizer as HfTokenizer, models::bpe::Vocab};

/// Whether `dir` holds a tokenizer in this form.
pub(crate) fn present(dir: &Path) -> bool {
    dir.join("vocab.json").is_file() && dir.join("merges.txt").is_file()
}

#[derive(Deserialize)]
struct TokenizerConfig {
    tokenizer_class: Option<String>,
    #[serde(default)]
    added_tokens_decoder: BTreeMap<String, AddedTokenEntry>,
}

#[derive(Deserialize)]
struct AddedTokenEntry {
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
}

fn error(dir: &Path, what: impl std::fmt::Display) -> PMetalError {
    PMetalError::Tokenizer(format!("{}: {what}", dir.display()))
}

fn read(dir: &Path, name: &str) -> Result<String> {
    std::fs::read_to_string(dir.join(name)).map_err(|e| error(dir, format!("{name}: {e}")))
}

/// The pre-tokenizer (a [`crate::gguf_tokenizer`] pre-tokenizer name) that
/// transformers' converter gives a tokenizer class.
fn pre_tokenizer_of(class: &str) -> Option<&'static str> {
    match class.strip_suffix("Fast").unwrap_or(class) {
        "Qwen2Tokenizer" => Some("qwen2"),
        "GPT2Tokenizer" | "CLIPTokenizer" | "CodeGenTokenizer" | "BartTokenizer" => Some("gpt-2"),
        "RobertaTokenizer" | "LongformerTokenizer" => Some("roberta-bpe"),
        "LlamaTokenizer" | "PreTrainedTokenizer" => Some("llama3"),
        _ => None,
    }
}

/// Build the tokenizer stored in `dir` as `vocab.json`, `merges.txt` and
/// `tokenizer_config.json`.
pub(crate) fn build(dir: &Path) -> Result<HfTokenizer> {
    let config: TokenizerConfig = serde_json::from_str(&read(dir, "tokenizer_config.json")?)
        .map_err(|e| error(dir, format!("tokenizer_config.json: {e}")))?;
    let class = config
        .tokenizer_class
        .as_deref()
        .ok_or_else(|| error(dir, "tokenizer_config.json names no `tokenizer_class`"))?;
    let pre = pre_tokenizer_of(class).ok_or_else(|| {
        error(
            dir,
            format!(
                "a `{class}` stored as vocab.json and merges.txt can't be built here (its \
                 conversion isn't known); use a tokenizer.json"
            ),
        )
    })?;

    let vocab: HashMap<String, u32> = serde_json::from_str(&read(dir, "vocab.json")?)
        .map_err(|e| error(dir, format!("vocab.json: {e}")))?;
    let vocab: Vocab = vocab.into_iter().collect();
    let merges: Vec<String> = read(dir, "merges.txt")?
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .map(str::to_owned)
        .collect();
    let merges = usable_merges(parse_merges(&merges), &vocab);
    let mut tokenizer = assemble_bpe(vocab, merges, pre, None)?;

    // Added tokens in id order: each must land on its configured id.
    let mut added: Vec<(u32, AddedTokenEntry)> = config
        .added_tokens_decoder
        .into_iter()
        .map(|(id, entry)| {
            id.parse::<u32>()
                .map(|id| (id, entry))
                .map_err(|_| error(dir, format!("added token id `{id}` is not a number")))
        })
        .collect::<Result<_>>()?;
    added.sort_by_key(|(id, _)| *id);
    for (id, entry) in added {
        let token = AddedToken::from(entry.content.clone(), entry.special)
            .normalized(entry.normalized)
            .lstrip(entry.lstrip)
            .rstrip(entry.rstrip)
            .single_word(entry.single_word);
        let added = if entry.special {
            tokenizer.add_special_tokens([token])
        } else {
            tokenizer.add_tokens([token])
        };
        added.map_err(|e| error(dir, format!("added token `{}`: {e}", entry.content)))?;
        let got = tokenizer.token_to_id(&entry.content);
        if got != Some(id) {
            return Err(error(
                dir,
                format!(
                    "added token `{}` should have id {id} but got {got:?}: the added tokens \
                     don't continue the vocabulary",
                    entry.content
                ),
            ));
        }
    }
    Ok(tokenizer)
}
