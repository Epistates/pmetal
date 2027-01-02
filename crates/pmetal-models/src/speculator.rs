//! Speculative decoding of a loaded [`DynamicModel`]: the one place a target
//! model meets a drafter.
//!
//! Three kinds of drafter speed a decode up without changing what it says:
//!
//! * a Qwen 3.5-family model's own multi-token-prediction head
//!   ([`Qwen3NextMtpForCausalLM`], bundled in the checkpoint as `mtp.*` or
//!   shipped on its own), run by [`crate::mtp`];
//! * a Gemma 4 assistant, which drafts from the target's KV cache, also run by
//!   [`crate::mtp`];
//! * a DFlash draft model, which drafts a block in one pass from the target's
//!   hidden states, run by [`crate::dflash_decoder`].
//!
//! Whatever the drafter, the target checks every token, so the output is the
//! target's own: greedy decoding gives the tokens plain greedy decoding gives
//! and sampling draws from the target's distribution (rejection sampling for
//! the MTP heads, the target's own seeded draws for DFlash), through the same
//! [`DecodeSampler`] a plain decode uses: temperature, top-k, top-p, min-p,
//! the penalties, a logit bias and a grammar.
//!
//! A [`Speculator`] owns its drafter and is built once, beside the model, from
//! a [`SpeculatorSpec`]; each [`generate`](Speculator::generate) call decodes
//! one request on the model it is handed. The target runs on the plain
//! float KV cache a rewind needs, whatever cache mode the model's plain decode
//! would use.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use pmetal_cache::kv_cache::{CacheMode, KVCache};
use pmetal_cache::prefix_cache::PrefixCache;
use pmetal_runtime::compat::Exception;
use pmetal_runtime::decode::DecodeSampler;
use serde::{Deserialize, Serialize};

use crate::architectures::{
    Gemma4AssistantForCausalLM, Qwen3NextMtpForCausalLM, load_gemma4_assistant_from_dir,
    load_qwen3_next_mtp_from_dir,
};
use crate::dflash_decoder::{DFlashConfig, DFlashDecoder, DFlashTarget};
use crate::dflash_drafter::is_dflash_draft;
use crate::dflash_drafts::{DFlashDraft, DFlashDraftQuant, load_dflash_draft};
use crate::dispatcher::DynamicModel;
use crate::gemma4_mtp::{
    Gemma4MtpConfig, Gemma4MtpDrafter, Gemma4MtpVerifier, validate_gemma4_mtp_pair,
};
use crate::generation::{GenerationConfig, StopReason};
use crate::mtp::generate_mtp_streaming_with;
use crate::pld::{PldConfig, generate_pld_streaming_with_prefill_hook};
use crate::qwen3_next_mtp::{
    Qwen3NextMtpDrafter, Qwen3NextMtpVerifier, Qwen4ExpMtpVerifier, validate_qwen3_next_mtp_pair,
};

/// Filename for the versioned drafter compatibility manifest stored in a draft
/// checkpoint directory.
pub const DRAFTER_MANIFEST_FILENAME: &str = "drafter_manifest.json";

/// Current schema version for [`DrafterManifest`].
pub const DRAFTER_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Target-model identity and dimensions verified against a [`DrafterManifest`]
/// before speculative drafting begins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetFingerprint {
    /// Model architecture / `model_type` identifier (e.g. `"qwen3_next"`).
    pub model_type: String,
    /// Hidden dimension of the target model.
    pub hidden_size: usize,
    /// Number of transformer layers in the target model (if known).
    pub num_layers: Option<usize>,
    /// Vocabulary size of the target model.
    pub vocab_size: usize,
}

impl TargetFingerprint {
    /// Build a fingerprint from a loaded [`DynamicModel`] and optional layer count.
    pub fn from_model(target: &DynamicModel, num_layers: Option<usize>) -> Self {
        Self {
            model_type: target.architecture().identifier().to_string(),
            hidden_size: target.hidden_size().max(0) as usize,
            num_layers,
            vocab_size: target.vocab_size().max(0) as usize,
        }
    }
}

/// Versioned fail-closed manifest describing which target model a speculative
/// drafter checkpoint was trained for, plus SHA-256 digests of its artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterManifest {
    /// Manifest format version (must equal [`DRAFTER_MANIFEST_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Target model type/architecture identifier.
    pub model_type: String,
    /// Target hidden size.
    pub hidden_size: usize,
    /// Target layer count.
    pub num_layers: usize,
    /// Target vocabulary size.
    pub vocab_size: usize,
    /// Target layer indices tapped by the drafter (for DFlash/hidden-tap drafters).
    #[serde(default)]
    pub tap_layers: Vec<usize>,
    /// Map of relative artifact filenames to lowercase hex SHA-256 digests.
    #[serde(default)]
    pub sha256: BTreeMap<String, String>,
}

fn is_safe_relative_manifest_path(rel: &str) -> bool {
    let p = Path::new(rel);
    if rel.is_empty() || p.is_absolute() {
        return false;
    }
    p.components().all(|c| matches!(c, Component::Normal(_)))
}

impl DrafterManifest {
    /// Load and strictly validate schema version from `dir/drafter_manifest.json`.
    pub fn load_from_dir(dir: &Path) -> Result<Self, Exception> {
        let path = dir.join(DRAFTER_MANIFEST_FILENAME);
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            Exception::custom(format!(
                "failed to read drafter manifest {}: {e}",
                path.display()
            ))
        })?;
        let manifest: Self = serde_json::from_str(&raw).map_err(|e| {
            Exception::custom(format!("invalid drafter manifest {}: {e}", path.display()))
        })?;
        if manifest.schema_version != DRAFTER_MANIFEST_SCHEMA_VERSION {
            return Err(Exception::custom(format!(
                "unsupported drafter manifest schema_version {} (expected {DRAFTER_MANIFEST_SCHEMA_VERSION})",
                manifest.schema_version
            )));
        }
        Ok(manifest)
    }

    /// Fail-closed verification of schema, target geometry, tap layers, and
    /// artifact SHA-256 digests against `target` and files under `dir`.
    pub fn verify_against_target(
        &self,
        dir: &Path,
        target: &TargetFingerprint,
        required_tap_layers: &[usize],
    ) -> Result<(), Exception> {
        if self.schema_version != DRAFTER_MANIFEST_SCHEMA_VERSION {
            return Err(Exception::custom(format!(
                "unsupported drafter manifest schema_version {} (expected {DRAFTER_MANIFEST_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        let manifest_type = self.model_type.trim();
        let target_type = target.model_type.trim();
        if manifest_type.is_empty() || !manifest_type.eq_ignore_ascii_case(target_type) {
            return Err(Exception::custom(format!(
                "drafter manifest model_type {manifest_type:?} does not match target {target_type:?}"
            )));
        }
        if self.hidden_size != target.hidden_size {
            return Err(Exception::custom(format!(
                "drafter manifest hidden_size {} does not match target {}",
                self.hidden_size, target.hidden_size
            )));
        }
        if let Some(target_layers) = target.num_layers
            && self.num_layers != target_layers
        {
            return Err(Exception::custom(format!(
                "drafter manifest num_layers {} does not match target {target_layers}",
                self.num_layers
            )));
        }
        if self.vocab_size != target.vocab_size {
            return Err(Exception::custom(format!(
                "drafter manifest vocab_size {} does not match target {}",
                self.vocab_size, target.vocab_size
            )));
        }
        for &layer in &self.tap_layers {
            if layer >= self.num_layers {
                return Err(Exception::custom(format!(
                    "drafter manifest tap_layer {layer} out of range for num_layers {}",
                    self.num_layers
                )));
            }
        }
        if !required_tap_layers.is_empty() && self.tap_layers != required_tap_layers {
            return Err(Exception::custom(format!(
                "drafter manifest tap_layers {:?} do not match required {:?}",
                self.tap_layers, required_tap_layers
            )));
        }
        for (rel, expected_hex) in &self.sha256 {
            if !is_safe_relative_manifest_path(rel) {
                return Err(Exception::custom(format!(
                    "drafter manifest contains unsafe artifact path {rel:?}"
                )));
            }
            let expected = expected_hex.trim();
            if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(Exception::custom(format!(
                    "drafter manifest has malformed SHA-256 for {rel:?}"
                )));
            }
            let file_path = dir.join(rel);
            let actual = sha256_file(&file_path).map_err(|e| {
                Exception::custom(format!(
                    "drafter manifest failed to hash {}: {e}",
                    file_path.display()
                ))
            })?;
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(Exception::custom(format!(
                    "drafter manifest SHA-256 mismatch for {rel}: expected {expected}, got {actual}"
                )));
            }
        }
        Ok(())
    }
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    Ok(out)
}

/// Which drafter to load for a target.
#[derive(Debug, Clone)]
pub enum SpeculatorSpec {
    /// A Qwen 3.5-family model's MTP head, read from the checkpoint directory
    /// `checkpoint`: the target's own, whose `mtp.*` tensors are the head, or a
    /// head exported on its own. `draft_tokens` is how many tokens a round
    /// drafts.
    QwenMtp {
        checkpoint: PathBuf,
        draft_tokens: usize,
    },
    /// The draft model in `path`: a DFlash draft model, told by its
    /// `dflash_config`, or else a Gemma 4 assistant. `tokens` overrides how
    /// many tokens a round drafts (DFlash: the block size, within what the
    /// draft was trained for; the assistant: its own default otherwise).
    Draft {
        path: PathBuf,
        tokens: Option<usize>,
        /// Optional DDTree verification node budget for DFlash tree decoding.
        tree_budget: Option<usize>,
        /// Dynamically adjust draft verify width per round via [`AdaptiveDraftBudget`](crate::speculative::AdaptiveDraftBudget).
        adaptive_draft_width: bool,
    },
    /// Zero-config Prompt Lookup Decoding (n-gram matching over prompt + output).
    PromptLookup { max_draft_tokens: usize },
    /// Lightweight zero-weight folded INT8 Markov + suffix n-gram drafter
    /// gated by [`AdaptiveSpecGate`](crate::speculative_gate::AdaptiveSpecGate).
    DsparkMarkov {
        max_draft_tokens: usize,
        max_ngram: usize,
        markov_boost: f32,
    },
}

/// What a speculative generation did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpeculativeRun {
    /// Tokens emitted to the caller.
    pub num_generated: usize,
    /// Whether a stop token ended the generation.
    pub stopped_by_token: bool,
    /// Tokens the drafter proposed.
    pub drafted_tokens: usize,
    /// Proposed tokens the target accepted.
    pub accepted_tokens: usize,
    /// Prompt tokens restored from prefix cache before drafting began.
    pub cached_prompt_tokens: usize,
}

impl SpeculativeRun {
    /// Fraction of the drafted tokens the target accepted.
    pub fn acceptance_rate(&self) -> f32 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f32 / self.drafted_tokens as f32
        }
    }
}

enum Drafter {
    QwenMtp {
        head: Box<Qwen3NextMtpForCausalLM>,
        /// The head's own KV cache, reset by each generation.
        cache: Box<KVCache>,
        draft_tokens: usize,
    },
    Gemma4 {
        assistant: Box<Gemma4AssistantForCausalLM>,
        config: Gemma4MtpConfig,
    },
    /// `None` only while a generation has it lent to a decoder.
    DFlash {
        draft: Option<Box<DFlashDraft>>,
        block: Option<usize>,
        tree_budget: Option<usize>,
        adaptive_draft_width: bool,
        markov_fusion: bool,
    },
    /// Zero-config host-side n-gram prompt lookup drafter.
    PromptLookup(PldConfig),
    /// Zero-weight folded INT8 Markov + suffix n-gram drafter gated by AdaptiveSpecGate.
    DsparkMarkov {
        max_draft_tokens: usize,
        max_ngram: usize,
        markov_boost: f32,
    },
}

/// A drafter loaded for one target model. See the module docs.
pub struct Speculator {
    drafter: Drafter,
    /// Longest sequence (prompt and output) a generation holds.
    max_seq_len: usize,
}

fn mismatch(what: &str, target: &DynamicModel) -> Exception {
    Exception::custom(format!(
        "{what}, but this model is {:?}",
        target.architecture()
    ))
}

impl Speculator {
    /// Load the drafter `spec` names for `target`, checked against it. A
    /// generation holds at most `max_seq_len` tokens.
    ///
    /// # Errors
    ///
    /// The drafter is missing or unreadable, or does not fit `target`: an MTP
    /// head for another model family, a hidden or vocabulary size that
    /// differs.
    pub fn load(
        target: &DynamicModel,
        spec: &SpeculatorSpec,
        max_seq_len: usize,
    ) -> Result<Self, Exception> {
        let drafter = match spec {
            SpeculatorSpec::QwenMtp {
                checkpoint,
                draft_tokens,
            } => {
                let target_view = match target {
                    DynamicModel::Qwen3Next(model) => model.config.clone(),
                    DynamicModel::Qwen4Exp(model) => model.config.qwen3_next_view(),
                    _ => {
                        return Err(mismatch(
                            "MTP drafting is for Qwen 3.5-family and Qwen4-Exp models",
                            target,
                        ));
                    }
                };
                Self::verify_manifest_if_present(
                    checkpoint,
                    &TargetFingerprint::from_model(
                        target,
                        Some(target_view.num_hidden_layers as usize),
                    ),
                    &[],
                )?;
                let head = load_qwen3_next_mtp_from_dir(checkpoint, &target_view)?;
                validate_qwen3_next_mtp_pair(&target_view, &head)?;
                let cache = head.create_cache(max_seq_len);
                Drafter::QwenMtp {
                    head: Box::new(head),
                    cache: Box::new(cache),
                    draft_tokens: (*draft_tokens).max(1),
                }
            }
            SpeculatorSpec::Draft {
                path,
                tokens,
                tree_budget,
                adaptive_draft_width,
            } => {
                if is_dflash_draft(path) {
                    let draft = load_dflash_draft(path, DFlashDraftQuant::None)?;
                    Self::check_dflash_pair(target, &draft)?;
                    let taps = draft.target_layer_ids();
                    Self::verify_manifest_if_present(
                        path,
                        &TargetFingerprint::from_model(target, None),
                        &taps,
                    )?;
                    let markov_fusion = tree_budget.is_some_and(|b| b > 0)
                        && (draft.is_dflash2() || draft.is_dspark());
                    if tree_budget.is_some_and(|b| b > 0) && !target.supports_tree_verify() {
                        return Err(Exception::custom(format!(
                            "--draft-tree-budget is not supported for target architecture {:?}",
                            target.architecture()
                        )));
                    }
                    Drafter::DFlash {
                        draft: Some(Box::new(draft)),
                        block: *tokens,
                        tree_budget: *tree_budget,
                        adaptive_draft_width: *adaptive_draft_width,
                        markov_fusion,
                    }
                } else {
                    if tree_budget.is_some_and(|b| b > 0) {
                        return Err(Exception::custom(
                            "--draft-tree-budget is only supported with DFlash-1 draft models, not Gemma 4 assistants",
                        ));
                    }
                    let DynamicModel::Gemma4(model) = target else {
                        return Err(mismatch(
                            "a draft model is a DFlash draft or a Gemma 4 assistant; \
                             the one in this directory is no DFlash draft, and an assistant \
                             drafts for Gemma 4 models",
                            target,
                        ));
                    };
                    Self::verify_manifest_if_present(
                        path,
                        &TargetFingerprint::from_model(
                            target,
                            Some(model.config.num_hidden_layers as usize),
                        ),
                        &[],
                    )?;
                    let (assistant, generation) = load_gemma4_assistant_from_dir(path)?;
                    validate_gemma4_mtp_pair(model, &assistant)?;
                    let config = Gemma4MtpConfig {
                        num_assistant_tokens: tokens
                            .unwrap_or(generation.num_assistant_tokens)
                            .max(1),
                    };
                    Drafter::Gemma4 {
                        assistant: Box::new(assistant),
                        config,
                    }
                }
            }
            SpeculatorSpec::PromptLookup { max_draft_tokens } => Drafter::PromptLookup(PldConfig {
                max_draft_tokens: (*max_draft_tokens).max(1),
                ..PldConfig::default()
            }),
            SpeculatorSpec::DsparkMarkov {
                max_draft_tokens,
                max_ngram,
                markov_boost,
            } => Drafter::DsparkMarkov {
                max_draft_tokens: (*max_draft_tokens)
                    .clamp(1, crate::speculative_gate::SPEC_MAX_DRAFTS),
                max_ngram: (*max_ngram).clamp(2, 8),
                markov_boost: markov_boost.max(0.0),
            },
        };
        Ok(Self {
            drafter,
            max_seq_len,
        })
    }

    /// A Qwen 3.5-family MTP head the caller has loaded (see
    /// [`load_qwen3_next_mtp_from_dir`]), checked against `target`.
    pub fn from_qwen_mtp(
        target: &DynamicModel,
        head: Qwen3NextMtpForCausalLM,
        draft_tokens: usize,
        max_seq_len: usize,
    ) -> Result<Self, Exception> {
        let target_view = match target {
            DynamicModel::Qwen3Next(model) => model.config.clone(),
            DynamicModel::Qwen4Exp(model) => model.config.qwen3_next_view(),
            _ => {
                return Err(mismatch(
                    "MTP drafting is for Qwen 3.5-family and Qwen4-Exp models",
                    target,
                ));
            }
        };
        validate_qwen3_next_mtp_pair(&target_view, &head)?;
        let cache = head.create_cache(max_seq_len);
        Ok(Self {
            drafter: Drafter::QwenMtp {
                head: Box::new(head),
                cache: Box::new(cache),
                draft_tokens: draft_tokens.max(1),
            },
            max_seq_len,
        })
    }

    /// A Gemma 4 assistant the caller has loaded (see
    /// [`load_gemma4_assistant_from_dir`]), drafting `draft_tokens` a round,
    /// checked against `target`.
    pub fn from_gemma4_assistant(
        target: &DynamicModel,
        assistant: Gemma4AssistantForCausalLM,
        draft_tokens: usize,
        max_seq_len: usize,
    ) -> Result<Self, Exception> {
        let DynamicModel::Gemma4(model) = target else {
            return Err(mismatch(
                "a Gemma 4 assistant drafts for Gemma 4 models",
                target,
            ));
        };
        validate_gemma4_mtp_pair(model, &assistant)?;
        Ok(Self {
            drafter: Drafter::Gemma4 {
                assistant: Box::new(assistant),
                config: Gemma4MtpConfig {
                    num_assistant_tokens: draft_tokens.max(1),
                },
            },
            max_seq_len,
        })
    }

    /// A DFlash draft model the caller has loaded, checked against `target`.
    pub fn from_dflash(
        target: &DynamicModel,
        draft: DFlashDraft,
        block: Option<usize>,
        max_seq_len: usize,
    ) -> Result<Self, Exception> {
        Self::check_dflash_pair(target, &draft)?;
        Ok(Self {
            drafter: Drafter::DFlash {
                draft: Some(Box::new(draft)),
                block,
                tree_budget: None,
                adaptive_draft_width: false,
                markov_fusion: false,
            },
            max_seq_len,
        })
    }

    /// Enable or disable folded INT8 Markov fusion on a DFlash / DFlash2 / DSpark speculator.
    #[must_use]
    pub fn with_markov_fusion(mut self, enabled: bool) -> Self {
        if let Drafter::DFlash {
            ref mut markov_fusion,
            ..
        } = self.drafter
        {
            *markov_fusion = enabled;
        }
        self
    }

    /// A zero-config Prompt Lookup Decoding speculator.
    pub fn from_prompt_lookup(max_draft_tokens: usize, max_seq_len: usize) -> Self {
        Self {
            drafter: Drafter::PromptLookup(PldConfig {
                max_draft_tokens: max_draft_tokens.max(1),
                ..PldConfig::default()
            }),
            max_seq_len,
        }
    }

    /// A zero-weight folded INT8 Markov + n-gram speculator gated by
    /// [`crate::speculative_gate::AdaptiveSpecGate`].
    pub fn from_dspark_markov(
        max_draft_tokens: usize,
        max_ngram: usize,
        markov_boost: f32,
        max_seq_len: usize,
    ) -> Self {
        Self {
            drafter: Drafter::DsparkMarkov {
                max_draft_tokens: max_draft_tokens
                    .clamp(1, crate::speculative_gate::SPEC_MAX_DRAFTS),
                max_ngram: max_ngram.clamp(2, 8),
                markov_boost: markov_boost.max(0.0),
            },
            max_seq_len,
        }
    }

    /// Verify `dir/drafter_manifest.json` fail-closed when present.
    pub fn verify_manifest_if_present(
        dir: &Path,
        target: &TargetFingerprint,
        required_tap_layers: &[usize],
    ) -> Result<(), Exception> {
        if !dir.join(DRAFTER_MANIFEST_FILENAME).exists() {
            return Ok(());
        }
        Self::verify_manifest_required(dir, target, required_tap_layers)
    }

    /// Require and verify `dir/drafter_manifest.json` fail-closed.
    pub fn verify_manifest_required(
        dir: &Path,
        target: &TargetFingerprint,
        required_tap_layers: &[usize],
    ) -> Result<(), Exception> {
        let manifest = DrafterManifest::load_from_dir(dir)?;
        manifest.verify_against_target(dir, target, required_tap_layers)
    }

    fn check_dflash_pair(target: &DynamicModel, draft: &DFlashDraft) -> Result<(), Exception> {
        let config = draft.config();
        if config.hidden_size != target.hidden_size() {
            return Err(Exception::custom(format!(
                "the DFlash draft's hidden size ({}) is not the target's ({})",
                config.hidden_size,
                target.hidden_size()
            )));
        }
        if config.vocab_size != target.vocab_size() {
            return Err(Exception::custom(format!(
                "the DFlash draft's vocabulary ({}) is not the target's ({})",
                config.vocab_size,
                target.vocab_size()
            )));
        }
        // Every architecture the draft can tap is one the target implements
        // the hooks for; the rest say so on their first forward, too late.
        match target {
            DynamicModel::Llama4(_)
            | DynamicModel::Cohere(_)
            | DynamicModel::Granite(_)
            | DynamicModel::NemotronH(_)
            | DynamicModel::Inkling2(_)
            | DynamicModel::Mllama(_)
            | DynamicModel::Bert(_)
            | DynamicModel::DiffusionGemma(_) => Err(mismatch(
                "DFlash drafts for Qwen, Llama, Mistral, Gemma, Phi, DeepSeek and GPT-OSS targets",
                target,
            )),
            _ => Ok(()),
        }
    }

    /// The target layout used by this drafter. A Gemma assistant can
    /// require more history than the target's own local attention.
    pub fn target_cache_config(
        &self,
        target: &DynamicModel,
        max_seq_len: usize,
    ) -> pmetal_cache::kv_cache::KVCacheConfig {
        match &self.drafter {
            Drafter::Gemma4 { assistant, .. } => {
                Self::assistant_layout(target, assistant, max_seq_len)
            }
            _ => target.decode_cache_config(max_seq_len),
        }
    }

    fn assistant_layout(
        target: &DynamicModel,
        assistant: &Gemma4AssistantForCausalLM,
        max_seq_len: usize,
    ) -> pmetal_cache::kv_cache::KVCacheConfig {
        let layout = target.decode_cache_config(max_seq_len);
        if let DynamicModel::Gemma4(model) = target
            && assistant.config.text_config.sliding_window > model.config.sliding_window
        {
            return layout.with_layer_windows(|_| None);
        }
        layout
    }

    /// What drafts: `"qwen-mtp"`, `"gemma4-assistant"`, `"dflash"`, `"prompt-lookup"` or `"dspark-markov"`.
    pub fn kind(&self) -> &'static str {
        match self.drafter {
            Drafter::QwenMtp { .. } => "qwen-mtp",
            Drafter::Gemma4 { .. } => "gemma4-assistant",
            Drafter::DFlash { .. } => "dflash",
            Drafter::PromptLookup(_) => "prompt-lookup",
            Drafter::DsparkMarkov { .. } => "dspark-markov",
        }
    }

    /// Tokens a round drafts (DFlash: the block it verifies, its own and the
    /// drafts).
    pub fn draft_tokens(&self) -> usize {
        match &self.drafter {
            Drafter::QwenMtp { draft_tokens, .. } => *draft_tokens,
            Drafter::Gemma4 { config, .. } => config.num_assistant_tokens,
            Drafter::DFlash { draft, block, .. } => block
                .or_else(|| draft.as_ref().map(|draft| draft.block_size()))
                .unwrap_or(0),
            Drafter::PromptLookup(cfg) => cfg.max_draft_tokens,
            Drafter::DsparkMarkov {
                max_draft_tokens, ..
            } => *max_draft_tokens,
        }
    }

    /// Decode `input_ids` on `target`, drawing through `sampler` (which must
    /// continue `input_ids`; see [`GenerationConfig::sampler`]) and calling
    /// `on_token` with every token as it is decided, a round's together;
    /// `false` ends the generation. `gen_config` sets the length and the stop
    /// tokens, which are not emitted.
    ///
    /// # Errors
    ///
    /// `target` is not the model this was loaded for, or a forward failed.
    pub fn generate(
        &mut self,
        target: &mut DynamicModel,
        input_ids: &[u32],
        gen_config: &GenerationConfig,
        sampler: DecodeSampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<SpeculativeRun, Exception> {
        self.generate_with_options(
            target,
            input_ids,
            gen_config,
            sampler,
            CacheMode::Standard,
            None,
            on_token,
        )
    }

    /// [`Self::generate`] with an explicit target [`CacheMode`] (including
    /// quantized and TurboQuant KV caches) and an optional [`PrefixCache`] to
    /// skip redundant prefill when supported by the drafter.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_options(
        &mut self,
        target: &mut DynamicModel,
        input_ids: &[u32],
        gen_config: &GenerationConfig,
        sampler: DecodeSampler,
        cache_mode: CacheMode,
        prefix_cache: Option<&Mutex<PrefixCache>>,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<SpeculativeRun, Exception> {
        let max_seq_len = self.max_seq_len;
        match &mut self.drafter {
            Drafter::QwenMtp {
                head,
                cache,
                draft_tokens,
            } => {
                let mut kv = target.create_cache_with_mode(max_seq_len, cache_mode);
                let mut mamba = target.create_mamba_cache().ok_or_else(|| {
                    Exception::custom("Qwen MTP needs the target's GDN state; it has none")
                })?;
                let mut drafter = Qwen3NextMtpDrafter::new(head, cache);
                let out = match target {
                    DynamicModel::Qwen3Next(model) => {
                        let mut verifier = Qwen3NextMtpVerifier::new(model, &mut kv, &mut mamba);
                        generate_mtp_streaming_with(
                            &mut verifier,
                            &mut drafter,
                            input_ids,
                            gen_config,
                            sampler,
                            *draft_tokens,
                            &mut on_token,
                        )?
                    }
                    DynamicModel::Qwen4Exp(model) => {
                        let mut verifier = Qwen4ExpMtpVerifier::new(model, &mut kv, &mut mamba);
                        generate_mtp_streaming_with(
                            &mut verifier,
                            &mut drafter,
                            input_ids,
                            gen_config,
                            sampler,
                            *draft_tokens,
                            &mut on_token,
                        )?
                    }
                    _ => {
                        return Err(mismatch(
                            "this speculator drafts for Qwen 3.5 / Qwen4-Exp",
                            target,
                        ));
                    }
                };
                Ok(Self::mtp_run(&out))
            }
            Drafter::Gemma4 { assistant, config } => {
                let mut kv = DynamicModel::cache_from_config(
                    Self::assistant_layout(target, assistant, max_seq_len),
                    cache_mode,
                );
                let DynamicModel::Gemma4(model) = target else {
                    return Err(mismatch("this speculator drafts for Gemma 4", target));
                };
                let mut drafter = Gemma4MtpDrafter::new(model, assistant)?;
                let mut verifier = Gemma4MtpVerifier::new(model, &mut kv);
                let out = generate_mtp_streaming_with(
                    &mut verifier,
                    &mut drafter,
                    input_ids,
                    gen_config,
                    sampler,
                    config.num_assistant_tokens,
                    &mut on_token,
                )?;
                Ok(Self::mtp_run(&out))
            }
            Drafter::DFlash {
                draft,
                block,
                tree_budget,
                adaptive_draft_width,
                markov_fusion,
            } => {
                let lent = draft
                    .take()
                    .ok_or_else(|| Exception::custom("the DFlash draft is lent out"))?;
                let mut decoder = DFlashDecoder::new(&mut *target, *lent);
                let config = DFlashConfig {
                    speculative_tokens: *block,
                    adaptive_draft_width: *adaptive_draft_width,
                    cache_mode,
                    markov_fusion: *markov_fusion,
                    ..DFlashConfig::new(gen_config.clone())
                };
                let result = if let Some(budget) = (*tree_budget).filter(|&b| b > 0) {
                    decoder.generate_ddtree_with(input_ids, &config, budget, sampler, &mut on_token)
                } else {
                    decoder.generate_with(input_ids, &config, sampler, &mut on_token)
                };
                // The draft goes back whatever the decode did.
                *draft = Some(Box::new(decoder.into_draft()));
                let out = result?;
                Ok(SpeculativeRun {
                    num_generated: out.metrics.num_generated,
                    stopped_by_token: out.stopped_by_token,
                    drafted_tokens: out.metrics.total_drafted,
                    accepted_tokens: out.metrics.total_accepted,
                    cached_prompt_tokens: 0,
                })
            }
            Drafter::DsparkMarkov {
                max_draft_tokens,
                max_ngram,
                markov_boost,
            } => {
                use crate::speculative_gate::{
                    AdaptiveSpecGate, OnlineMarkovNgramDrafter, SpecSource,
                };
                use pmetal_runtime::compat::{Array, Dtype};
                use std::time::Instant;

                if input_ids.is_empty() {
                    return Err(Exception::custom("dspark-markov: empty prompt"));
                }
                let mut kv = target.create_decode_cache_with_mode(max_seq_len, cache_mode);
                let mut mamba = target.create_mamba_cache();
                let mut sampler = sampler;
                let mut drafter = OnlineMarkovNgramDrafter::new(*max_ngram, 4096);
                let mut gate = AdaptiveSpecGate::new(true);
                drafter.observe_tokens(input_ids);

                let mut tokens = input_ids.to_vec();
                let mut num_generated = 0usize;
                let mut drafted_total = 0usize;
                let mut accepted_total = 0usize;
                let mut stopped_by_token = false;

                // Prefill prompt in chunks.
                let last_logits = crate::generation::run_cached_prefill_chunks(
                    input_ids,
                    gen_config.prefill_step_size,
                    |chunk| {
                        target.forward_with_hybrid_cache_last(
                            chunk,
                            None,
                            Some(&mut kv),
                            mamba.as_mut(),
                        )
                    },
                )?;
                let first_row = last_logits.reshape(&[1, last_logits.dim(-1)]);
                let first_tok_arr = sampler.sample(&first_row);
                first_tok_arr
                    .try_eval()
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let first_tok = first_tok_arr.item_u32();

                if gen_config.max_new_tokens > 0 {
                    if gen_config.is_stop_token(first_tok) {
                        stopped_by_token = true;
                    } else {
                        tokens.push(first_tok);
                        drafter.observe_tokens(&[first_tok]);
                        num_generated += 1;
                        if !on_token(first_tok) {
                            return Ok(SpeculativeRun {
                                num_generated,
                                stopped_by_token,
                                drafted_tokens: 0,
                                accepted_tokens: 0,
                                cached_prompt_tokens: 0,
                            });
                        }
                    }
                }

                let mut cancelled = false;
                while !stopped_by_token && !cancelled && num_generated < gen_config.max_new_tokens {
                    let remaining = gen_config.max_new_tokens - num_generated;
                    let max_k = (*max_draft_tokens).min(remaining.saturating_sub(1));
                    let (raw_draft, mut raw_confs) = if max_k > 0 {
                        drafter.propose_chain(&tokens, max_k)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    if *markov_boost > 0.0 {
                        for conf in &mut raw_confs {
                            *conf = (*conf + *markov_boost).clamp(0.0, 1.0);
                        }
                    }
                    let (k, _) = if raw_draft.is_empty() {
                        (0, 1.0)
                    } else {
                        gate.pick_depth_with_confidence(
                            SpecSource::Lookup,
                            raw_draft.len(),
                            &raw_confs,
                        )
                    };
                    let draft_slice = &raw_draft[..k];
                    let anchor = *tokens.last().unwrap_or(&0);
                    let mut block_i32 = Vec::with_capacity(1 + k);
                    block_i32.push(anchor as i32);
                    for &t in draft_slice {
                        block_i32.push(t as i32);
                    }
                    let mamba_before = mamba.clone();
                    let step_start = Instant::now();
                    let inp =
                        Array::from_i32_slice_shaped(&block_i32, &[1, block_i32.len() as i32]);
                    let logits = target.forward_with_hybrid_cache(
                        &inp,
                        None,
                        Some(&mut kv),
                        mamba.as_mut(),
                    )?;
                    let rows = logits.reshape(&[block_i32.len() as i32, logits.dim(-1)]);
                    let mut fork = sampler.fork();
                    let drawn_arr = fork.sample_block(&rows).as_dtype(Dtype::Uint32.as_i32());
                    drawn_arr
                        .try_eval()
                        .map_err(|e| Exception::custom(e.to_string()))?;
                    gate.record_forward(block_i32.len(), step_start.elapsed().as_secs_f64());
                    let drawn = drawn_arr.as_slice::<u32>();

                    let mut accepted = 0usize;
                    while accepted < k && drawn[accepted] == draft_slice[accepted] {
                        accepted += 1;
                    }
                    if k > 0 {
                        gate.record_result_with_confidence(
                            SpecSource::Lookup,
                            k,
                            accepted,
                            &raw_confs[..k],
                        );
                        drafted_total += k;
                        accepted_total += accepted;
                    }

                    let rejected = k - accepted;
                    if rejected > 0 {
                        let _ = kv.rollback(rejected);
                        if let Some(prev_mc) = mamba_before {
                            mamba = Some(prev_mc);
                            let replay_ids: Vec<i32> = block_i32[..accepted + 1].to_vec();
                            let _ = kv.rollback(accepted + 1);
                            let replay_inp = Array::from_i32_slice_shaped(
                                &replay_ids,
                                &[1, replay_ids.len() as i32],
                            );
                            let _ = target.forward_with_hybrid_cache_last(
                                &replay_inp,
                                None,
                                Some(&mut kv),
                                mamba.as_mut(),
                            )?;
                        }
                    }

                    // Stream each verified token immediately (mid-tick partial emission).
                    let verified = &drawn[..accepted + 1];
                    let mut committed = Vec::with_capacity(verified.len());
                    for &tok in verified {
                        if gen_config.is_stop_token(tok) {
                            stopped_by_token = true;
                            break;
                        }
                        if num_generated >= gen_config.max_new_tokens {
                            break;
                        }
                        tokens.push(tok);
                        committed.push(tok);
                        num_generated += 1;
                        if !on_token(tok) {
                            cancelled = true;
                            break;
                        }
                    }
                    if !committed.is_empty() {
                        sampler.commit(&committed);
                        drafter.observe_tokens(&committed);
                    }
                }

                Ok(SpeculativeRun {
                    num_generated,
                    stopped_by_token,
                    drafted_tokens: drafted_total,
                    accepted_tokens: accepted_total,
                    cached_prompt_tokens: 0,
                })
            }
            Drafter::PromptLookup(pld_cfg) => {
                let mut kv = target.create_decode_cache_with_mode(max_seq_len, cache_mode);
                let mut mamba = target.create_mamba_cache();
                let is_hybrid = mamba.is_some();
                let expected_mamba_layers = mamba.as_ref().map(|m| m.num_layers());
                let mut cached_prompt_tokens = 0usize;
                let mut prefix_hit_ok = false;
                if let Some(pc_lock) = prefix_cache
                    && input_ids.len() > 1
                    && let Ok(mut pc) = pc_lock.lock()
                    && pc.is_enabled()
                    && let Ok(Some(hit)) =
                        pc.find_longest_prefix_for(input_ids, kv.config(), expected_mamba_layers)
                    && !(is_hybrid && hit.restored_state.is_none())
                {
                    cached_prompt_tokens = hit.prefix_len;
                    kv = hit.restored_cache;
                    if let Some(state) = hit.restored_state {
                        mamba = Some(state);
                    }
                    prefix_hit_ok = true;
                }
                let _ = prefix_hit_ok;
                let mut save_after_prefill = |prefill_kv: &KVCache,
                                              prefill_mamba: Option<
                    &pmetal_cache::kv_cache::MambaCache,
                >| {
                    if let Some(pc_lock) = prefix_cache
                        && input_ids.len() > cached_prompt_tokens
                        && let Ok(mut pc) = pc_lock.lock()
                        && pc.is_enabled()
                    {
                        prefill_kv.eval();
                        if let Some(mc) = prefill_mamba {
                            mc.eval();
                        }
                        pc.insert_with_state(input_ids, prefill_kv, prefill_mamba);
                    }
                };
                let out = generate_pld_streaming_with_prefill_hook(
                    target,
                    &mut kv,
                    mamba.as_mut(),
                    input_ids,
                    cached_prompt_tokens,
                    gen_config,
                    sampler,
                    pld_cfg,
                    prefix_cache.is_some().then_some(&mut save_after_prefill),
                    &mut on_token,
                )?;
                let mut run = Self::mtp_run(&out);
                run.cached_prompt_tokens = cached_prompt_tokens;
                Ok(run)
            }
        }
    }

    fn mtp_run(out: &crate::generation::GenerationOutput) -> SpeculativeRun {
        let metrics = out.speculative_metrics.clone().unwrap_or_default();
        SpeculativeRun {
            num_generated: out.num_generated,
            stopped_by_token: out.stop_reason == StopReason::StopToken,
            drafted_tokens: metrics.drafted_tokens,
            accepted_tokens: metrics.accepted_draft_tokens,
            cached_prompt_tokens: 0,
        }
    }
}

/// Fast-path eligibility check for [`crate::direct_metal_engine::DirectMetalDecoder`]
/// on a local checkpoint path (dense `llama`, `qwen2`, `qwen3`, `mistral` GGUF or
/// SafeTensors checkpoints).
#[must_use]
pub fn is_direct_metal_eligible_path(model_path: &Path) -> bool {
    if matches!(
        pmetal_gguf::resolve_gguf_path(model_path),
        Ok(pmetal_gguf::GgufPathResolution::Found(_))
    ) {
        return true;
    }
    let cfg_path = model_path.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let model_type = cfg
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(model_type.as_str(), "llama" | "qwen2" | "qwen3" | "mistral") {
        return false;
    }
    let has_experts = cfg
        .get("num_local_experts")
        .or_else(|| cfg.get("num_experts"))
        .and_then(serde_json::Value::as_u64)
        .is_some_and(|n| n > 0);
    if has_experts {
        return false;
    }
    model_path.join("model.safetensors").is_file()
        || model_path.join("model.safetensors.index.json").is_file()
}

/// Attempt to load [`crate::direct_metal_engine::DirectMetalDecoder`] for a local
/// GGUF or SafeTensors checkpoint using the shared global [`pmetal_metal::context::MetalContext`].
///
/// Returns `Ok((decoder, source_kind))` where `source_kind` is `"gguf"` or
/// `"safetensors"`, or `Err(reason)` so callers (such as `pmetal-serve`) can
/// seamlessly fall back to `DynamicModel`.
pub fn try_load_direct_metal_decoder(
    model_path: &Path,
    max_seq_len: usize,
    kv_bits: Option<u8>,
) -> std::result::Result<(crate::direct_metal_engine::DirectMetalDecoder, &'static str), String> {
    let kv_dtype = match kv_bits {
        Some(32) => pmetal_metal::kernels::direct_llm::KvCacheDtype::F32,
        Some(8) => pmetal_metal::kernels::direct_llm::KvCacheDtype::Q8_0,
        Some(4) => pmetal_metal::kernels::direct_llm::KvCacheDtype::Q4_0,
        _ => pmetal_metal::kernels::direct_llm::KvCacheDtype::F16,
    };
    let ctx = pmetal_metal::context::MetalContext::global()
        .map_err(|e| format!("MetalContext unavailable: {e}"))?;
    if let Ok(pmetal_gguf::GgufPathResolution::Found(gguf_path)) =
        pmetal_gguf::resolve_gguf_path(model_path)
    {
        let dec = crate::direct_metal_engine::DirectMetalDecoder::from_gguf_path(
            ctx,
            &gguf_path,
            max_seq_len,
            kv_dtype,
        )
        .map_err(|e| e.to_string())?;
        return Ok((dec, "gguf"));
    }
    if model_path.is_dir() {
        let dec = crate::direct_metal_engine::DirectMetalDecoder::from_safetensors_dir(
            ctx,
            model_path,
            max_seq_len,
            kv_dtype,
        )
        .map_err(|e| e.to_string())?;
        return Ok((dec, "safetensors"));
    }
    Err(format!(
        "{} is neither a GGUF file nor a SafeTensors directory",
        model_path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafter_manifest_v1_verifies_and_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let weights_path = tmp.path().join("draft.safetensors");
        let bytes = b"dummy-drafter-weights";
        std::fs::write(&weights_path, bytes).unwrap();
        let digest = sha256_file(&weights_path).unwrap();

        let mut sha256 = BTreeMap::new();
        sha256.insert("draft.safetensors".to_string(), digest.clone());
        let manifest = DrafterManifest {
            schema_version: DRAFTER_MANIFEST_SCHEMA_VERSION,
            model_type: "qwen3_next".to_string(),
            hidden_size: 2048,
            num_layers: 32,
            vocab_size: 151936,
            tap_layers: vec![4, 12, 20, 28],
            sha256,
        };
        std::fs::write(
            tmp.path().join(DRAFTER_MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let target = TargetFingerprint {
            model_type: "qwen3_next".to_string(),
            hidden_size: 2048,
            num_layers: Some(32),
            vocab_size: 151936,
        };
        Speculator::verify_manifest_required(tmp.path(), &target, &[4, 12, 20, 28]).unwrap();

        // Wrong schema version fails closed.
        let mut bad_ver = manifest.clone();
        bad_ver.schema_version = 99;
        assert!(
            bad_ver
                .verify_against_target(tmp.path(), &target, &[])
                .is_err()
        );

        // Mismatched hidden_size fails closed.
        let mut bad_target = target.clone();
        bad_target.hidden_size = 4096;
        assert!(
            manifest
                .verify_against_target(tmp.path(), &bad_target, &[])
                .is_err()
        );

        // Mismatched tap layers fail closed.
        assert!(
            manifest
                .verify_against_target(tmp.path(), &target, &[4, 12, 20, 30])
                .is_err()
        );

        // Path traversal fails closed.
        let mut bad_path = manifest.clone();
        bad_path.sha256.insert("../escape.bin".to_string(), digest);
        assert!(
            bad_path
                .verify_against_target(tmp.path(), &target, &[])
                .is_err()
        );

        // Tampered artifact fails SHA-256 check.
        std::fs::write(&weights_path, b"tampered-bytes").unwrap();
        assert!(
            Speculator::verify_manifest_required(tmp.path(), &target, &[4, 12, 20, 28]).is_err()
        );
    }
}
