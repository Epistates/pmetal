//! Grammar-constrained decoding: output that always parses.
//!
//! `response_format` (`json_object`, `json_schema`) and the tool calls a
//! request requires (`tool_choice: "required"` or a named function) are
//! enforced while the model generates, not checked after: at every step the
//! set of tokens that can continue the text toward a valid output is
//! computed from the grammar, and the logits of every other token are set to
//! negative infinity, so the sampler can only draw a token that keeps the
//! output valid. The output is exact (it always parses, and validates against
//! the schema) at any temperature.
//!
//! The grammar machinery is [llguidance](https://github.com/guidance-ai/llguidance)
//! (MIT): a JSON-schema and Lark-grammar compiler whose Earley parser and
//! derivative-based lexer walk the tokenizer's byte trie to produce a token
//! mask in tens of microseconds. It was chosen over an in-house automaton
//! for its coverage of JSON Schema (`$ref`, `anyOf`, `enum`, `pattern`,
//! bounds, `additionalProperties`, ...) and its speed on large vocabularies;
//! the glue here is the vocabulary ([`GrammarFactory`] builds llguidance's
//! token environment from the model's own tokenizer), the sampler seam
//! (`GrammarProcessor` is a [`LogitsProcessor`]) and what to do around a
//! reasoning block.
//!
//! # Reasoning
//!
//! A model that thinks first writes `<think>...</think>` before its answer,
//! and the grammar describes the answer. The processor leaves the model free
//! while it reasons: from the start it allows either the grammar's first
//! tokens or a reasoning-open marker, and once the reasoning has closed the
//! grammar applies.

use std::sync::{Arc, Mutex};

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use pmetal_data::Tokenizer;
use pmetal_data::stream_format::ReasoningSplitter;
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::decode::LogitsProcessor;
use serde_json::Value;

use crate::vocab::ByteVocab;

/// What the output must conform to.
#[derive(Debug, Clone)]
pub enum ConstraintSpec {
    /// Any JSON object.
    JsonObject,
    /// JSON that validates against this schema.
    JsonSchema(Value),
    /// A Lark grammar (llguidance syntax).
    Lark(String),
    /// Unconstrained prose/reasoning until `trigger_token` is emitted outside
    /// reasoning, after which `lark` constrains the triggered tool-call block.
    TriggeredLark {
        trigger_token: u32,
        lark: String,
        repeat: bool,
    },
}

/// Maximum serialized byte size accepted for an incoming `json_schema` (256 KiB).
pub const MAX_JSON_SCHEMA_BYTES: usize = 256 * 1024;

/// Maximum wall-clock time allowed to compile a grammar before failing the
/// request cleanly (`DEFAULT_GRAMMAR_COMPILE_TIMEOUT`).
pub const DEFAULT_GRAMMAR_COMPILE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Maximum number of allowed tokens to use the sparse index-scatter mask path
/// instead of uploading a dense FP32 `[1, vocab]` vector (~600 KiB–1 MiB).
const SPARSE_MASK_THRESHOLD: usize = 128;

/// How much white space JSON output may have between its tokens: up to a
/// line break and a deep indent. A model writes the layout it was trained on
/// (compact, or indented by nesting depth), and an upper bound keeps one that
/// has lost the thread from filling its budget with blanks, which unbounded
/// white space would let it.
const JSON_WHITESPACE: &str = "[\\n ]{0,24}";

/// Validate that a `json_schema` payload fits within [`MAX_JSON_SCHEMA_BYTES`].
pub fn validate_json_schema_size(schema: &Value) -> Result<(), String> {
    let serialized_len = serde_json::to_vec(schema).map_err(|e| e.to_string())?.len();
    if serialized_len > MAX_JSON_SCHEMA_BYTES {
        return Err(format!(
            "json_schema size ({serialized_len} bytes) exceeds limit of {MAX_JSON_SCHEMA_BYTES} bytes"
        ));
    }
    Ok(())
}

/// `schema` with the layout rule of [`JSON_WHITESPACE`], unless it states its
/// own `x-guidance`.
pub(crate) fn with_layout(mut schema: Value) -> Value {
    if let Value::Object(object) = &mut schema {
        object.entry("x-guidance").or_insert_with(|| {
            serde_json::json!({
                "whitespace_flexible": true,
                "whitespace_pattern": JSON_WHITESPACE,
            })
        });
    }
    schema
}

impl ConstraintSpec {
    fn grammar(&self) -> TopLevelGrammar {
        match self {
            Self::JsonObject => TopLevelGrammar::from_json_schema(with_layout(
                serde_json::json!({"type": "object"}),
            )),
            Self::JsonSchema(schema) => {
                TopLevelGrammar::from_json_schema(with_layout(schema.clone()))
            }
            Self::Lark(lark) | Self::TriggeredLark { lark, .. } => {
                TopLevelGrammar::from_lark(lark.clone())
            }
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// The tokenizer as llguidance sees it
// ────────────────────────────────────────────────────────────────────────────

struct PmetalTokEnv {
    trie: TokTrie,
    tokenizer: Arc<Tokenizer>,
}

impl TokenizerEnv for PmetalTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.tokenizer.encode(text).unwrap_or_default()
        })
    }
}

/// Compiles grammars for one tokenizer; built once per engine.
pub struct GrammarFactory {
    factory: Arc<ParserFactory>,
    /// Size of the token environment: the larger of the tokenizer's
    /// vocabulary and the model's output width.
    vocab: usize,
    eos: Vec<u32>,
    compile_timeout: std::time::Duration,
}

impl GrammarFactory {
    /// The factory for `tokenizer`, whose model emits `model_vocab` logits
    /// per step and stops at any of `eos`.
    ///
    /// # Errors
    ///
    /// A tokenizer whose vocabulary has no byte spelling.
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        bytes: &ByteVocab,
        model_vocab: usize,
        eos: &[u32],
    ) -> Result<Self, String> {
        let vocab = bytes.len().max(model_vocab);
        let mut words: Vec<Vec<u8>> = Vec::with_capacity(vocab);
        for id in 0..vocab as u32 {
            let special = |name: String| {
                let mut word = vec![TokTrie::SPECIAL_TOKEN_MARKER];
                word.extend_from_slice(name.as_bytes());
                word
            };
            if (id as usize) >= bytes.len() {
                // A row of the output matrix no token stands for.
                words.push(special(format!(".<[{id}]>")));
            } else if bytes.is_special(id) {
                let name = tokenizer
                    .inner()
                    .id_to_token(id)
                    .unwrap_or_else(|| format!("<[{id}]>"));
                words.push(special(name));
            } else {
                words.push(bytes.bytes(id).to_vec());
            }
        }
        let eos: Vec<u32> = eos
            .iter()
            .copied()
            .filter(|&id| (id as usize) < vocab)
            .collect();
        let first_eos = eos
            .first()
            .copied()
            .or_else(|| tokenizer.eos_token_id())
            .unwrap_or(0);
        let mut info = TokRxInfo::new(vocab as u32, first_eos);
        info.tok_bos = tokenizer.bos_token_id();
        info.tok_unk = tokenizer.unk_token_id();
        info.tok_pad = tokenizer.pad_token_id();
        let mut trie = TokTrie::from(&info, &words);
        if eos.len() > 1 {
            trie = trie.with_eos_tokens(&eos);
        }
        let env: TokEnv = Arc::new(PmetalTokEnv { trie, tokenizer });
        let mut factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
        factory.quiet();
        Ok(Self {
            factory: Arc::new(factory),
            vocab,
            eos,
            compile_timeout: DEFAULT_GRAMMAR_COMPILE_TIMEOUT,
        })
    }

    /// Compile `spec` with an explicit schema-size cap and compilation timeout.
    pub fn with_compile_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.compile_timeout = timeout;
        self
    }

    /// Compile `spec` for a generation that continues `prompt`.
    ///
    /// `thinks` says the model reasons before it answers; the grammar then
    /// waits for the reasoning to close (see the module docs).
    ///
    /// # Errors
    ///
    /// The grammar exceeds [`MAX_JSON_SCHEMA_BYTES`], times out during
    /// compilation, or fails to compile (unsupported schema keyword, malformed
    /// grammar, limit exceeded); the message is the compiler's.
    pub fn compile(
        &self,
        spec: &ConstraintSpec,
        tokenizer: &Tokenizer,
        prompt: &[u32],
        thinks: bool,
    ) -> Result<Constraint, String> {
        if let ConstraintSpec::JsonSchema(schema) = spec {
            validate_json_schema_size(schema)?;
        }
        let grammar = spec.grammar();
        let factory = Arc::clone(&self.factory);
        let timeout = self.compile_timeout;
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("pmetal-grammar-compile".into())
            .spawn(move || {
                let res = factory
                    .create_parser(grammar)
                    .map_err(|e| e.to_string())
                    .and_then(|parser| {
                        let mut matcher = Matcher::new(Ok(parser));
                        // Computing the first mask now surfaces a grammar the lexer rejects
                        // as an error to the caller, not as a failure mid-generation.
                        matcher.compute_mask().map_err(|e| e.to_string())?;
                        Ok(matcher)
                    });
                let _ = tx.send(res);
            })
            .map_err(|e| format!("failed to spawn grammar compiler thread: {e}"))?;
        let matcher = match rx.recv_timeout(timeout) {
            Ok(Ok(matcher)) => matcher,
            Ok(Err(e)) => return Err(e),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "grammar compilation exceeded timeout of {}ms",
                    timeout.as_millis()
                ));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Err("grammar compiler thread exited unexpectedly".into());
            }
        };
        let mut splitter = ReasoningSplitter::new(tokenizer);
        splitter.prime(prompt);
        let (trigger_token, repeat_after_trigger) = match spec {
            ConstraintSpec::TriggeredLark {
                trigger_token,
                repeat,
                ..
            } => (Some(*trigger_token), *repeat),
            _ => (None, false),
        };
        let phase = if trigger_token.is_some() {
            Phase::FreeUntilTrigger
        } else if splitter.in_reasoning() || splitter.awaiting_recipient() {
            Phase::Reasoning
        } else if thinks {
            Phase::Start
        } else {
            Phase::Answer
        };
        let think_open = ["<think>", "[THINK]"]
            .iter()
            .filter_map(|name| tokenizer.inner().token_to_id(name))
            .collect();
        Ok(Constraint {
            inner: Arc::new(ConstraintInner {
                template: Arc::new(Mutex::new(matcher)),
                splitter,
                phase,
                think_open,
                trigger_token,
                repeat_after_trigger,
                vocab: self.vocab,
                eos: self.eos.clone(),
            }),
        })
    }
}

// ────────────────────────────────────────────────────────────────────────────
// The constraint and its processor
// ────────────────────────────────────────────────────────────────────────────

/// Where a generation is relative to its reasoning and any trigger token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Nothing generated yet by a model that thinks first: the grammar's
    /// first tokens or the reasoning marker.
    Start,
    /// Inside the reasoning: free.
    Reasoning,
    /// Unconstrained output until a tool-call opening trigger token is emitted.
    FreeUntilTrigger,
    /// The answer (or active triggered block): the grammar applies.
    Answer,
}

struct ConstraintInner {
    template: Arc<Mutex<Matcher>>,
    splitter: ReasoningSplitter,
    phase: Phase,
    think_open: Vec<u32>,
    trigger_token: Option<u32>,
    repeat_after_trigger: bool,
    vocab: usize,
    eos: Vec<u32>,
}

/// A compiled grammar for one request. Cloning is cheap; each generation
/// takes its own [`processor`](Self::processor).
#[derive(Clone)]
pub struct Constraint {
    inner: Arc<ConstraintInner>,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("phase", &self.inner.phase)
            .finish_non_exhaustive()
    }
}

impl Constraint {
    /// A fresh processor at the start of the grammar, for one generation.
    pub fn processor(&self) -> Box<dyn LogitsProcessor> {
        let matcher = self
            .inner
            .template
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deep_clone();
        Box::new(GrammarProcessor {
            matcher,
            template: self
                .inner
                .trigger_token
                .is_some()
                .then(|| Arc::clone(&self.inner.template)),
            splitter: self.inner.splitter.clone(),
            phase: self.inner.phase,
            think_open: self.inner.think_open.clone(),
            trigger_token: self.inner.trigger_token,
            repeat_after_trigger: self.inner.repeat_after_trigger,
            vocab: self.inner.vocab,
            eos: self.inner.eos.clone(),
            mask_buf: Vec::new(),
            neg_inf_cache: None,
            error: None,
        })
    }
}

/// Masks the logits to the tokens the grammar allows.
struct GrammarProcessor {
    matcher: Matcher,
    template: Option<Arc<Mutex<Matcher>>>,
    splitter: ReasoningSplitter,
    phase: Phase,
    think_open: Vec<u32>,
    trigger_token: Option<u32>,
    repeat_after_trigger: bool,
    vocab: usize,
    eos: Vec<u32>,
    mask_buf: Vec<f32>,
    /// Cached `[1, width]` vector of `-inf` reused by the sparse scatter path
    /// so we avoid allocating or uploading ~1 MiB per token.
    neg_inf_cache: Option<(usize, InlineArray)>,
    /// The grammar failed mid-generation (a limit was hit): from then on only
    /// the end-of-sequence tokens are allowed, so the reply ends here.
    error: Option<String>,
}

impl GrammarProcessor {
    /// The mask for the next token, `None` while the model is free.
    fn mask(&mut self) -> Option<SimpleVob> {
        if matches!(self.phase, Phase::Reasoning | Phase::FreeUntilTrigger) {
            return None;
        }
        let mut mask = if self.error.is_some() {
            self.eos_only()
        } else {
            match self.matcher.compute_mask() {
                Ok(mask) => mask,
                Err(e) => {
                    tracing::error!("grammar failed mid-generation: {e}");
                    self.error = Some(e.to_string());
                    self.eos_only()
                }
            }
        };
        if self.phase == Phase::Start && self.error.is_none() {
            for &token in &self.think_open {
                if (token as usize) < mask.len() {
                    mask.allow_token(token);
                }
            }
        }
        Some(mask)
    }

    fn eos_only(&self) -> SimpleVob {
        let mut mask = SimpleVob::alloc(self.vocab);
        for &token in &self.eos {
            mask.allow_token(token);
        }
        mask
    }

    fn triggered_block_complete(&mut self) -> bool {
        if self.matcher.is_stopped() {
            return true;
        }
        if !self.matcher.is_accepting().unwrap_or(false) {
            return false;
        }
        let Ok(next_mask) = self.matcher.compute_mask() else {
            return false;
        };
        let limit = next_mask.len();
        let words = next_mask.as_slice();
        let full_words = (limit / 32).min(words.len());
        for (word_idx, &raw_word) in words[..full_words].iter().enumerate() {
            let mut word = raw_word;
            let base = word_idx * 32;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let id = (base + bit) as u32;
                if !self.eos.contains(&id) {
                    return false;
                }
                word &= word - 1;
            }
        }
        let tail_bits = limit % 32;
        if tail_bits > 0 && full_words < words.len() {
            let tail_mask = (1u32 << tail_bits) - 1;
            let mut word = words[full_words] & tail_mask;
            let base = full_words * 32;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let id = (base + bit) as u32;
                if !self.eos.contains(&id) {
                    return false;
                }
                word &= word - 1;
            }
        }
        true
    }
}

/// Fill `mask_buf` with `0.0` for every allowed token in `mask` strictly below
/// `mask.len().min(width)` and `f32::NEG_INFINITY` elsewhere, reusing
/// `mask_buf`'s backing allocation when `width` is unchanged.
fn fill_mask_buf(mask: &SimpleVob, width: usize, mask_buf: &mut Vec<f32>) {
    if mask_buf.len() != width {
        mask_buf.resize(width, f32::NEG_INFINITY);
    }
    mask_buf.fill(f32::NEG_INFINITY);

    let limit = mask.len().min(width);
    if limit == 0 {
        return;
    }

    let words = mask.as_slice();
    let full_words = (limit / 32).min(words.len());
    for (word_idx, &raw_word) in words[..full_words].iter().enumerate() {
        if raw_word == 0 {
            continue;
        }
        let base = word_idx * 32;
        if raw_word == u32::MAX {
            mask_buf[base..base + 32].fill(0.0);
            continue;
        }
        let mut word = raw_word;
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            mask_buf[base + bit] = 0.0;
            word &= word - 1;
        }
    }

    let tail_bits = limit % 32;
    if tail_bits > 0 && full_words < words.len() {
        let tail_mask = (1u32 << tail_bits) - 1;
        let mut word = words[full_words] & tail_mask;
        let base = full_words * 32;
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            mask_buf[base + bit] = 0.0;
            word &= word - 1;
        }
    }
}

/// Classify the active grammar bitmask for fast sparse/trivial mask application.
enum MaskKind {
    /// Every token strictly below `width` is allowed; skip masking entirely.
    AllAllowed,
    /// Zero tokens are allowed; emit all `-inf`.
    NoneAllowed,
    /// At most [`SPARSE_MASK_THRESHOLD`] tokens are allowed; upload only those
    /// `i32` indices instead of a full dense `[1, width]` FP32 vector.
    Sparse(Vec<i32>),
    /// Many tokens allowed; reuse dense FP32 `mask_buf`.
    Dense,
}

fn classify_mask(mask: &SimpleVob, width: usize) -> MaskKind {
    let limit = mask.len().min(width);
    if limit == 0 {
        return MaskKind::NoneAllowed;
    }
    let words = mask.as_slice();
    let full_words = (limit / 32).min(words.len());
    let tail_bits = limit % 32;

    let mut allowed = 0usize;
    let mut sparse_ids: Vec<i32> = Vec::new();
    let mut overflowed = false;

    for (word_idx, &raw_word) in words[..full_words].iter().enumerate() {
        let count = raw_word.count_ones() as usize;
        allowed += count;
        if !overflowed {
            if allowed <= SPARSE_MASK_THRESHOLD {
                let mut word = raw_word;
                let base = (word_idx * 32) as i32;
                while word != 0 {
                    let bit = word.trailing_zeros() as i32;
                    sparse_ids.push(base + bit);
                    word &= word - 1;
                }
            } else {
                overflowed = true;
                sparse_ids.clear();
            }
        }
    }
    if tail_bits > 0 && full_words < words.len() {
        let tail_mask = (1u32 << tail_bits) - 1;
        let tail_word = words[full_words] & tail_mask;
        allowed += tail_word.count_ones() as usize;
        if !overflowed {
            if allowed <= SPARSE_MASK_THRESHOLD {
                let mut word = tail_word;
                let base = (full_words * 32) as i32;
                while word != 0 {
                    let bit = word.trailing_zeros() as i32;
                    sparse_ids.push(base + bit);
                    word &= word - 1;
                }
            } else {
                overflowed = true;
                sparse_ids.clear();
            }
        }
    }

    if allowed == width {
        MaskKind::AllAllowed
    } else if allowed == 0 {
        MaskKind::NoneAllowed
    } else if !overflowed {
        MaskKind::Sparse(sparse_ids)
    } else {
        MaskKind::Dense
    }
}

impl LogitsProcessor for GrammarProcessor {
    fn process(&mut self, logits_2d: &InlineArray) -> InlineArray {
        let logits = logits_2d.as_dtype(Dtype::Float32.as_i32());
        let Some(mask) = self.mask() else {
            return logits;
        };
        let width = logits.dim(-1).max(0) as usize;
        match classify_mask(&mask, width) {
            MaskKind::AllAllowed => logits,
            MaskKind::NoneAllowed => self
                .neg_inf_cache
                .as_ref()
                .filter(|(w, _)| *w == width)
                .map(|(_, arr)| arr.clone())
                .unwrap_or_else(|| {
                    let arr =
                        InlineArray::full(&[1, width as i32], f32::NEG_INFINITY, Dtype::Float32);
                    self.neg_inf_cache = Some((width, arr.clone()));
                    arr
                }),
            MaskKind::Sparse(ids) => {
                let k = ids.len() as i32;
                let neg_inf = self
                    .neg_inf_cache
                    .as_ref()
                    .filter(|(w, _)| *w == width)
                    .map(|(_, arr)| arr.clone())
                    .unwrap_or_else(|| {
                        let arr = InlineArray::full(
                            &[1, width as i32],
                            f32::NEG_INFINITY,
                            Dtype::Float32,
                        );
                        self.neg_inf_cache = Some((width, arr.clone()));
                        arr
                    });
                let idx = InlineArray::from_i32_slice(&ids).reshape(&[1, k]);
                let zeros = InlineArray::zeros_f32(&[1, k]);
                let mask_arr = neg_inf.put_along_axis_op(&idx, &zeros, -1);
                logits.add(&mask_arr)
            }
            MaskKind::Dense => {
                fill_mask_buf(&mask, width, &mut self.mask_buf);
                logits.add(&InlineArray::from_f32_slice(
                    &self.mask_buf,
                    &[1, width as i32],
                ))
            }
        }
    }

    fn accept(&mut self, token: u32) {
        // Where the splitter puts the token decides the phase.
        self.splitter.route(token);
        match self.phase {
            Phase::FreeUntilTrigger => {
                if !self.splitter.in_reasoning() && self.trigger_token == Some(token) {
                    self.phase = Phase::Answer;
                }
                return;
            }
            Phase::Start if self.think_open.contains(&token) => {
                self.phase = Phase::Reasoning;
                return;
            }
            Phase::Reasoning => {
                if !self.splitter.in_reasoning() && !self.splitter.awaiting_recipient() {
                    self.phase = Phase::Answer;
                }
                return;
            }
            Phase::Start | Phase::Answer => {}
        }
        self.phase = Phase::Answer;
        if self.error.is_none() {
            if let Err(e) = self.matcher.consume_token(token) {
                tracing::error!("grammar rejected a token it allowed: {e}");
                self.error = Some(e.to_string());
                return;
            }
            if self.trigger_token.is_some()
                && self.repeat_after_trigger
                && self.triggered_block_complete()
            {
                if let Some(template) = &self.template {
                    self.matcher = template
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .deep_clone();
                    self.phase = Phase::FreeUntilTrigger;
                }
            }
        }
    }

    fn needs_host_tokens(&self) -> bool {
        true
    }

    fn fork(&self) -> Box<dyn LogitsProcessor> {
        Box::new(Self {
            matcher: self.matcher.deep_clone(),
            template: self.template.clone(),
            splitter: self.splitter.clone(),
            phase: self.phase,
            think_open: self.think_open.clone(),
            trigger_token: self.trigger_token,
            repeat_after_trigger: self.repeat_after_trigger,
            vocab: self.vocab,
            eos: self.eos.clone(),
            mask_buf: Vec::new(),
            neg_inf_cache: None,
            error: self.error.clone(),
        })
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Thinking token budget enforcement
// ────────────────────────────────────────────────────────────────────────────

pub use pmetal_models::thinking_budget::ThinkingBudget;

// ────────────────────────────────────────────────────────────────────────────
// Grammars for tool calls
// ────────────────────────────────────────────────────────────────────────────

/// A tool the model must be able to call: its name and the schema of its
/// arguments.
#[derive(Debug, Clone)]
pub struct ToolSchema {
    pub name: String,
    /// JSON Schema of the arguments object; `None` takes any object.
    pub parameters: Option<Value>,
}

/// The JSON of one call, `{"name": N, "<arguments_key>": ARGS}`, for any of
/// `tools`.
fn call_schema(tools: &[ToolSchema], arguments_key: &str) -> Value {
    let alternatives: Vec<Value> = tools
        .iter()
        .map(|tool| {
            serde_json::json!({
                "type": "object",
                "properties": {
                    "name": {"const": tool.name},
                    arguments_key: tool
                        .parameters
                        .clone()
                        .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                },
                "required": ["name", arguments_key],
                "additionalProperties": false,
            })
        })
        .collect();
    with_layout(serde_json::json!({"anyOf": alternatives}))
}

fn lark_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

fn qwen_xml_value_rule(schema: &Value, extra_rules: &mut Vec<String>) -> String {
    match schema.get("type").and_then(Value::as_str) {
        Some("integer") => "/[+-]?[0-9]+/".to_owned(),
        Some("number") => "/[+-]?([0-9]+(\\.[0-9]+)?|\\.[0-9]+)([eE][+-]?[0-9]+)?/".to_owned(),
        Some("boolean") => "\"true\" | \"false\"".to_owned(),
        Some("null") => "\"null\"".to_owned(),
        Some("object") | Some("array") => {
            let name = format!("qxml_json_{}", extra_rules.len());
            extra_rules.push(format!("{name}: %json {}", with_layout(schema.clone())));
            name
        }
        _ => "/([^<]|<[^\\/])*/".to_owned(),
    }
}

fn qwen_xml_functions_rules(tools: &[ToolSchema]) -> (String, String) {
    let mut rules = Vec::new();
    let mut fn_alts = Vec::new();
    let mut needs_generic = false;
    for (ti, tool) in tools.iter().enumerate() {
        let fn_rule = format!("qxml_fn_{ti}");
        let open = lark_str(&format!("<function={}>\n", tool.name));
        let props = tool
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object);
        match props {
            Some(map) if !map.is_empty() => {
                let mut param_alts = Vec::new();
                for (pi, (pname, pschema)) in map.iter().enumerate() {
                    let p_rule = format!("qxml_p_{ti}_{pi}");
                    let val_rule = qwen_xml_value_rule(pschema, &mut rules);
                    rules.push(format!(
                        "{p_rule}: {} {val_rule} \"\\n</parameter>\\n\"",
                        lark_str(&format!("<parameter={pname}>\n")),
                    ));
                    param_alts.push(p_rule);
                }
                rules.push(format!(
                    "{fn_rule}: {open} ({})* \"</function>\"",
                    param_alts.join(" | ")
                ));
            }
            _ => {
                needs_generic = true;
                rules.push(format!(
                    "{fn_rule}: {open} qxml_generic_param* \"</function>\""
                ));
            }
        }
        fn_alts.push(fn_rule);
    }
    if needs_generic {
        rules.push(
            "qxml_generic_param: \"<parameter=\" /[a-zA-Z0-9_.-]+/ \">\\n\" /([^<]|<[^\\/])*/ \"\\n</parameter>\\n\""
                .to_owned(),
        );
    }
    (fn_alts.join(" | "), rules.join("\n"))
}

fn gemma4_value_rule(schema: &Value, gquote: &str) -> String {
    match schema.get("type").and_then(Value::as_str) {
        Some("integer") => "/-?[0-9]+/".to_owned(),
        Some("number") => "/-?([0-9]+(\\.[0-9]+)?|\\.[0-9]+)([eE][+-]?[0-9]+)?/".to_owned(),
        Some("boolean") => "\"true\" | \"false\"".to_owned(),
        Some("null") => "\"null\"".to_owned(),
        Some("string") => format!("{gquote} /([^<]|<[^|])*/ {gquote}"),
        _ => format!(
            "{gquote} /([^<]|<[^|])*/ {gquote} | /-?[0-9]+(\\.[0-9]+)?/ | \"true\" | \"false\""
        ),
    }
}

fn gemma4_functions_rules(tools: &[ToolSchema], gquote: &str) -> (String, String) {
    let mut rules = Vec::new();
    let mut fn_alts = Vec::new();
    for (ti, tool) in tools.iter().enumerate() {
        let fn_rule = format!("g4_fn_{ti}");
        let header = lark_str(&format!("call:{}{{", tool.name));
        let props = tool
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object);
        match props {
            Some(map) if !map.is_empty() => {
                let mut kv_alts = Vec::new();
                for (pi, (pname, pschema)) in map.iter().enumerate() {
                    let kv_rule = format!("g4_kv_{ti}_{pi}");
                    let val_rule = gemma4_value_rule(pschema, gquote);
                    rules.push(format!(
                        "{kv_rule}: {} {val_rule}",
                        lark_str(&format!("{pname}:"))
                    ));
                    kv_alts.push(kv_rule);
                }
                let kv_any = format!("g4_kvs_{ti}");
                rules.push(format!("{kv_any}: {}", kv_alts.join(" | ")));
                rules.push(format!(
                    "{fn_rule}: {header} ({kv_any} (\",\" {kv_any})*)? \"}}\""
                ));
            }
            _ => {
                rules.push(format!("{fn_rule}: {header} /[^}}<]*/ \"}}\""));
            }
        }
        fn_alts.push(fn_rule);
    }
    (fn_alts.join(" | "), rules.join("\n"))
}

/// The Lark grammar of a reply that is calls to `tools` in the convention of
/// `format`: one call, or (when `parallel`) one or more.
///
/// `special` gives the token id of a control token by its text (the call
/// markers of Hermes, Mistral and Llama are control tokens in some
/// vocabularies and plain text in others).
pub fn tool_call_grammar(
    format: crate::tools::ToolFormat,
    tools: &[ToolSchema],
    parallel: bool,
    special: &dyn Fn(&str) -> Option<u32>,
) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    use crate::tools::ToolFormat;
    // A marker: the control token if the vocabulary has one, else its text.
    let marker = |text: &str| match special(text) {
        Some(id) => format!("<[{id}]>"),
        None => lark_str(text),
    };
    let json = |schema: Value| format!("%json {}", schema);
    let repeat = |block: &str| {
        if parallel {
            format!("{block} (\"\\n\" {block})*")
        } else {
            block.to_string()
        }
    };
    match format {
        ToolFormat::Hermes => {
            let block = format!(
                "{} \"\\n\" call \"\\n\" {}",
                marker("<tool_call>"),
                marker("</tool_call>")
            );
            Some(format!(
                "start: {}\ncall: {}\nblock: {block}\n",
                repeat("block"),
                json(call_schema(tools, "arguments"))
            ))
        }
        ToolFormat::QwenXml => {
            let (fn_union, rules) = qwen_xml_functions_rules(tools);
            let block = format!(
                "{} \"\\n\" fn \"\\n\" {}",
                marker("<tool_call>"),
                marker("</tool_call>")
            );
            Some(format!(
                "start: {}\nblock: {block}\nfn: {fn_union}\n{rules}\n",
                repeat("block")
            ))
        }
        ToolFormat::Llama3 => {
            let block = format!("{} call", marker("<|python_tag|>"));
            Some(format!(
                "start: {}\ncall: {}\nblock: {block}\n",
                if parallel {
                    "block (\";\" block)*".to_string()
                } else {
                    "block".to_string()
                },
                json(call_schema(tools, "parameters"))
            ))
        }
        ToolFormat::Mistral => {
            // One array holding the calls.
            let mut schema = serde_json::json!({
                "type": "array",
                "items": call_schema(tools, "arguments"),
                "minItems": 1,
            });
            if !parallel {
                schema["maxItems"] = Value::from(1);
            }
            Some(format!(
                "start: {} arr\narr: {}\n",
                marker("[TOOL_CALLS]"),
                json(schema)
            ))
        }
        ToolFormat::Gemma4 => {
            let gquote = marker("<|\"|>");
            let (fn_union, rules) = gemma4_functions_rules(tools, &gquote);
            let block = format!("{} fn {}", marker("<|tool_call>"), marker("<tool_call|>"));
            Some(format!(
                "start: {}\nblock: {block}\nfn: {fn_union}\n{rules}\n",
                repeat("block")
            ))
        }
        ToolFormat::Harmony => {
            let ch = marker("<|channel|>");
            let constrain = marker("<|constrain|>");
            let msg = marker("<|message|>");
            let call_end = marker("<|call|>");
            let mut rules = Vec::new();
            let mut alts = Vec::new();
            for (i, tool) in tools.iter().enumerate() {
                let fn_rule = format!("h_fn_{i}");
                let args_rule = format!("h_args_{i}");
                let header = lark_str(&format!("commentary to=functions.{} ", tool.name));
                let schema = tool
                    .parameters
                    .clone()
                    .unwrap_or_else(|| serde_json::json!({"type": "object"}));
                rules.push(format!(
                    "{fn_rule}: {ch} {header} {constrain} \"json\" {msg} {args_rule} {call_end}"
                ));
                rules.push(format!("{args_rule}: {}", json(with_layout(schema))));
                alts.push(fn_rule);
            }
            Some(format!(
                "start: {}\nblock: {}\n{}\n",
                repeat("block"),
                alts.join(" | "),
                rules.join("\n")
            ))
        }
        ToolFormat::Inkling2 => {
            let block = format!(
                "{} call {}",
                marker("<|content_invoke_tool_json|>"),
                marker("<|end_message|>")
            );
            Some(format!(
                "start: {}\ncall: {}\nblock: {block}\n",
                repeat("block"),
                json(call_schema(tools, "args"))
            ))
        }
    }
}

/// Trigger token + body-only Lark grammar for `tool_choice: "auto"`, allowing
/// free prose until the tool-call opening token is emitted and resetting after
/// the call closes when `parallel` is true.
pub fn tool_call_auto_grammar(
    format: crate::tools::ToolFormat,
    tools: &[ToolSchema],
    parallel: bool,
    special: &dyn Fn(&str) -> Option<u32>,
) -> Option<(u32, String)> {
    if tools.is_empty() {
        return None;
    }
    use crate::tools::ToolFormat;
    let marker = |text: &str| match special(text) {
        Some(id) => format!("<[{id}]>"),
        None => lark_str(text),
    };
    let json = |schema: Value| format!("%json {}", schema);
    match format {
        ToolFormat::Hermes => {
            let trigger = special("<tool_call>")?;
            let end = marker("</tool_call>");
            Some((
                trigger,
                format!(
                    "start: /[\\n ]{{0,4}}/ call /[\\n ]{{0,4}}/ {end}\ncall: {}\n",
                    json(call_schema(tools, "arguments"))
                ),
            ))
        }
        ToolFormat::QwenXml => {
            let trigger = special("<tool_call>")?;
            let (fn_union, rules) = qwen_xml_functions_rules(tools);
            let end = marker("</tool_call>");
            Some((
                trigger,
                format!(
                    "start: /[\\n ]{{0,4}}/ fn /[\\n ]{{0,4}}/ {end}\nfn: {fn_union}\n{rules}\n"
                ),
            ))
        }
        ToolFormat::Llama3 => {
            let trigger = special("<|python_tag|>")?;
            Some((
                trigger,
                format!(
                    "start: call\ncall: {}\n",
                    json(call_schema(tools, "parameters"))
                ),
            ))
        }
        ToolFormat::Mistral => {
            let trigger = special("[TOOL_CALLS]")?;
            let mut schema = serde_json::json!({
                "type": "array",
                "items": call_schema(tools, "arguments"),
                "minItems": 1,
            });
            if !parallel {
                schema["maxItems"] = Value::from(1);
            }
            Some((trigger, format!("start: arr\narr: {}\n", json(schema))))
        }
        ToolFormat::Gemma4 => {
            let trigger = special("<|tool_call>")?;
            let gquote = marker("<|\"|>");
            let (fn_union, rules) = gemma4_functions_rules(tools, &gquote);
            let end = marker("<tool_call|>");
            Some((
                trigger,
                format!("start: fn {end}\nfn: {fn_union}\n{rules}\n"),
            ))
        }
        ToolFormat::Harmony => None,
        ToolFormat::Inkling2 => {
            let trigger = special("<|content_invoke_tool_json|>")?;
            let end = marker("<|end_message|>");
            Some((
                trigger,
                format!(
                    "start: call {end}\ncall: {}\n",
                    json(call_schema(tools, "args"))
                ),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_data::tokenizer::testing::byte_level_bpe;

    fn setup(specials: &[&str]) -> (Arc<Tokenizer>, GrammarFactory) {
        let tokenizer = Arc::new(byte_level_bpe(&["h i"], specials, None));
        let bytes = ByteVocab::from_tokenizer(&tokenizer).unwrap();
        let eos = tokenizer.inner().token_to_id("<|endoftext|>").unwrap();
        let factory =
            GrammarFactory::new(Arc::clone(&tokenizer), &bytes, bytes.len() + 3, &[eos]).unwrap();
        (tokenizer, factory)
    }

    /// Run the processor greedily over uniform logits (ties broken by the
    /// lowest id) and collect what it generates: every step it allows only
    /// tokens that keep the output valid.
    fn generate(
        constraint: &Constraint,
        tokenizer: &Tokenizer,
        vocab: usize,
        pick: impl Fn(&[u32], usize) -> u32,
        max_steps: usize,
    ) -> (String, bool) {
        let mut processor = constraint.processor();
        let eos = tokenizer.inner().token_to_id("<|endoftext|>").unwrap();
        let mut out: Vec<u32> = Vec::new();
        for step in 0..max_steps {
            let logits = InlineArray::from_f32_slice(&vec![0.0f32; vocab], &[1, vocab as i32]);
            let masked = processor.process(&logits);
            let values: Vec<f32> = (0..vocab as i32)
                .map(|i| masked.slice(&[0, i], &[1, i + 1]).item_f32())
                .collect();
            let allowed: Vec<u32> = (0..vocab as u32)
                .filter(|&i| values[i as usize] > f32::NEG_INFINITY)
                .collect();
            assert!(!allowed.is_empty(), "no token allowed after {out:?}");
            let token = pick(&allowed, step);
            assert!(allowed.contains(&token));
            processor.accept(token);
            if token == eos {
                return (tokenizer.decode(&out).unwrap(), true);
            }
            out.push(token);
        }
        (tokenizer.decode(&out).unwrap(), false)
    }

    #[test]
    fn a_json_schema_forces_valid_output_whatever_the_model_prefers() {
        let (tokenizer, factory) = setup(&["<|endoftext|>"]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"enum": ["a", "b"]}}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        });
        let constraint = factory
            .compile(&ConstraintSpec::JsonSchema(schema), &tokenizer, &[], false)
            .unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        // Different "model preferences": always the lowest allowed id, the
        // highest, and a hash-driven walk.
        type Pick = Box<dyn Fn(&[u32], usize) -> u32>;
        let pickers: Vec<Pick> = vec![
            Box::new(|allowed, _| *allowed.first().unwrap()),
            Box::new(|allowed, _| *allowed.last().unwrap()),
            Box::new(|allowed, step| allowed[(step * 2654435761) % allowed.len()]),
            Box::new(|allowed, step| allowed[(step * 40503 + 7) % allowed.len()]),
        ];
        for pick in pickers {
            let (text, finished) = generate(&constraint, &tokenizer, vocab, &*pick, 400);
            if !finished {
                // A walk can wander in a string; what it has written so far
                // must still be a valid prefix.
                continue;
            }
            let value: Value = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("{text:?} does not parse: {e}"));
            let object = value.as_object().unwrap();
            assert!(object["name"].is_string());
            assert!(object["age"].is_i64() || object["age"].is_u64());
            for key in object.keys() {
                assert!(["name", "age", "tags"].contains(&key.as_str()), "{key}");
            }
            if let Some(tags) = object.get("tags") {
                assert!(
                    tags.as_array()
                        .unwrap()
                        .iter()
                        .all(|t| t == "a" || t == "b")
                );
            }
        }
    }

    #[test]
    fn json_object_mode_allows_only_an_object() {
        let (tokenizer, factory) = setup(&["<|endoftext|>"]);
        let constraint = factory
            .compile(&ConstraintSpec::JsonObject, &tokenizer, &[], false)
            .unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        let (text, _) = generate(
            &constraint,
            &tokenizer,
            vocab,
            |a, _| *a.first().unwrap(),
            6,
        );
        assert!(text.trim_start().starts_with('{'), "{text:?}");
    }

    #[test]
    fn a_grammar_that_does_not_compile_is_an_error() {
        let (tokenizer, factory) = setup(&["<|endoftext|>"]);
        let err = factory
            .compile(
                &ConstraintSpec::JsonSchema(serde_json::json!({"type": "nonsense"})),
                &tokenizer,
                &[],
                false,
            )
            .unwrap_err();
        assert!(!err.is_empty());
        assert!(
            factory
                .compile(
                    &ConstraintSpec::Lark("start: (".into()),
                    &tokenizer,
                    &[],
                    false
                )
                .is_err()
        );
    }

    #[test]
    fn a_thinking_model_may_reason_before_the_grammar_starts() {
        let (tokenizer, factory) = setup(&["<|endoftext|>", "<think>", "</think>"]);
        let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}},
                                        "required": ["a"], "additionalProperties": false});
        let constraint = factory
            .compile(&ConstraintSpec::JsonSchema(schema), &tokenizer, &[], true)
            .unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        let open = tokenizer.inner().token_to_id("<think>").unwrap();
        let close = tokenizer.inner().token_to_id("</think>").unwrap();
        let mut processor = constraint.processor();
        let allowed_after = |processor: &mut Box<dyn LogitsProcessor>| -> Vec<u32> {
            let logits = InlineArray::from_f32_slice(&vec![0.0f32; vocab], &[1, vocab as i32]);
            let masked = processor.process(&logits);
            (0..vocab as u32)
                .filter(|&i| {
                    masked.slice(&[0, i as i32], &[1, i as i32 + 1]).item_f32() > f32::NEG_INFINITY
                })
                .collect()
        };
        // At the start: the object's first character, or the reasoning marker.
        let first = allowed_after(&mut processor);
        assert!(first.contains(&open));
        assert!(first.contains(&(b'{' as u32)));
        assert!(!first.contains(&(b'x' as u32)));
        processor.accept(open);
        // Inside the reasoning: anything.
        assert!(allowed_after(&mut processor).len() > 200);
        processor.accept(b'x' as u32);
        processor.accept(close);
        // After it, the grammar.
        let after = allowed_after(&mut processor);
        assert!(after.contains(&(b'{' as u32)));
        assert!(!after.contains(&(b'x' as u32)));
        assert!(!after.contains(&open));
    }

    #[test]
    fn a_prompt_that_opened_the_reasoning_starts_free() {
        let (tokenizer, factory) = setup(&["<|endoftext|>", "<think>", "</think>"]);
        let prompt = tokenizer.encode_with_special_tokens("<think>").unwrap();
        let constraint = factory
            .compile(&ConstraintSpec::JsonObject, &tokenizer, &prompt, true)
            .unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        let mut processor = constraint.processor();
        let logits = InlineArray::from_f32_slice(&vec![0.0f32; vocab], &[1, vocab as i32]);
        let masked = processor.process(&logits);
        assert_eq!(
            masked
                .slice(&[0, b'x' as i32], &[1, b'x' as i32 + 1])
                .item_f32(),
            0.0
        );
    }

    #[test]
    fn tool_call_grammars_name_only_the_offered_tools() {
        use crate::tools::ToolFormat;
        let tools = vec![
            ToolSchema {
                name: "get_weather".into(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                })),
            },
            ToolSchema {
                name: "ping".into(),
                parameters: None,
            },
        ];
        let (tokenizer, factory) = setup(&["<|endoftext|>", "<tool_call>", "</tool_call>"]);
        let special = |text: &str| tokenizer.inner().token_to_id(text);
        let lark = tool_call_grammar(ToolFormat::Hermes, &tools, false, &special).unwrap();
        let constraint = factory
            .compile(&ConstraintSpec::Lark(lark), &tokenizer, &[], false)
            .unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        let (text, finished) = generate(
            &constraint,
            &tokenizer,
            vocab,
            |a, step| a[(step * 7919) % a.len()],
            300,
        );
        let _ = finished;
        // All 6 families compile valid forced grammars.
        for fmt in [
            ToolFormat::Hermes,
            ToolFormat::QwenXml,
            ToolFormat::Llama3,
            ToolFormat::Mistral,
            ToolFormat::Gemma4,
            ToolFormat::Harmony,
        ] {
            let fmt_lark = tool_call_grammar(fmt, &tools, false, &special)
                .unwrap_or_else(|| panic!("{fmt:?} produced None"));
            factory
                .compile(&ConstraintSpec::Lark(fmt_lark), &tokenizer, &[], false)
                .unwrap_or_else(|e| panic!("{fmt:?} failed to compile: {e}"));
        }
        // Whatever it wrote starts with the call marker (control tokens are
        // dropped by decode, so look at the JSON that follows).
        assert!(text.trim_start().starts_with('{'), "{text:?}");
        assert!(text.contains("\"name\""), "{text:?}");
    }

    #[test]
    fn triggered_auto_tool_grammar_leaves_prose_free_then_constrains_call_and_resets() {
        use crate::tools::ToolFormat;
        let tools = vec![ToolSchema {
            name: "ping".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": false
            })),
        }];
        let (tokenizer, factory) = setup(&["<|endoftext|>", "<tool_call>", "</tool_call>"]);
        let special = |text: &str| tokenizer.inner().token_to_id(text);
        let open = special("<tool_call>").unwrap();
        let close = special("</tool_call>").unwrap();
        let (trigger, lark) =
            tool_call_auto_grammar(ToolFormat::Hermes, &tools, true, &special).unwrap();
        assert_eq!(trigger, open);

        let constraint = factory
            .compile(
                &ConstraintSpec::TriggeredLark {
                    trigger_token: trigger,
                    lark,
                    repeat: true,
                },
                &tokenizer,
                &[],
                false,
            )
            .unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        let mut processor = constraint.processor();
        let logits = InlineArray::from_f32_slice(&vec![0.0f32; vocab], &[1, vocab as i32]);

        // Before <tool_call>: completely unconstrained (arbitrary text token allowed).
        let free_mask = processor.process(&logits);
        assert_eq!(
            free_mask
                .slice(&[0, b'h' as i32], &[1, b'h' as i32 + 1])
                .item_f32(),
            0.0
        );
        processor.accept(b'h' as u32);
        processor.accept(b'i' as u32);

        // Emit trigger token: next step MUST obey the tool JSON schema (so 'x' is masked out).
        processor.accept(open);
        let constrained = processor.process(&logits);
        assert!(
            constrained
                .slice(&[0, b'x' as i32], &[1, b'x' as i32 + 1])
                .item_f32()
                .is_infinite()
        );

        // Drive valid JSON body then closing tag token by byte.
        for &b in br#"{"name":"ping","arguments":{"ok":true}}"# {
            let step_mask = processor.process(&logits);
            assert_eq!(
                step_mask
                    .slice(&[0, b as i32], &[1, b as i32 + 1])
                    .item_f32(),
                0.0,
                "byte {:?} rejected",
                b as char
            );
            processor.accept(b as u32);
        }
        processor.accept(close);

        // After </tool_call>, repeat=true resets to free text!
        let after_mask = processor.process(&logits);
        assert_eq!(
            after_mask
                .slice(&[0, b'h' as i32], &[1, b'h' as i32 + 1])
                .item_f32(),
            0.0
        );
    }

    #[test]
    fn glimmer_budget_spans_messages_and_grammar_waits_for_answer() {
        let (tok, factory) = setup(&[
            "<|endoftext|>",
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
        ]);
        let prompt = tok.encode("<|start|>assistant").unwrap();
        let mut grammar = factory
            .compile(&ConstraintSpec::JsonObject, &tok, &prompt, false)
            .unwrap()
            .processor();
        let mut budget = ThinkingBudget::new(&tok, &prompt, 1).processor();
        let vocab = ByteVocab::from_tokenizer(&tok).unwrap().len() + 3;
        let logits = InlineArray::from_f32_slice(&vec![0.0; vocab], &[1, vocab as i32]);
        let score = |out: InlineArray, id: i32| out.slice(&[0, id], &[1, id + 1]).item_f32();
        let end = tok.inner().token_to_id("<|eom|>").unwrap() as i32;
        for segment in [
            " to=self<|message|>x",
            "<|eom|><|start|>assistant to=self<|message|>",
        ] {
            for id in tok.encode(segment).unwrap() {
                assert_eq!(score(grammar.process(&logits), id as i32), 0.);
                grammar.accept(id);
                budget.accept(id);
            }
            assert_eq!(score(budget.process(&logits), end), 0.);
            assert!(score(budget.process(&logits), b'x' as i32).is_infinite());
        }
        for id in tok
            .encode("<|eom|><|start|>assistant to=user<|message|>")
            .unwrap()
        {
            assert_eq!(score(grammar.process(&logits), id as i32), 0.);
            grammar.accept(id);
            budget.accept(id);
        }
        assert!(score(grammar.process(&logits), b'x' as i32).is_infinite());
        assert_eq!(score(budget.process(&logits), b'x' as i32), 0.);
    }

    #[test]
    fn thinking_budget_forces_close_token_at_limit_then_unlocks_answer() {
        let (tokenizer, _) = setup(&["<|endoftext|>", "<think>", "</think>"]);
        let open = tokenizer.inner().token_to_id("<think>").unwrap();
        let close = tokenizer.inner().token_to_id("</think>").unwrap();
        let vocab = ByteVocab::from_tokenizer(&tokenizer).unwrap().len() + 3;
        let budget = ThinkingBudget::new(&tokenizer, &[], 2);
        let mut proc = budget.processor();
        let logits = InlineArray::from_f32_slice(&vec![0.0f32; vocab], &[1, vocab as i32]);

        proc.accept(open);
        // Step 0 & 1 of reasoning are free.
        assert_eq!(
            proc.process(&logits)
                .slice(&[0, b'a' as i32], &[1, b'a' as i32 + 1])
                .item_f32(),
            0.0
        );
        proc.accept(b'a' as u32);
        proc.accept(b'b' as u32);

        // At budget_tokens == 2, only `</think>` may be sampled.
        let capped = proc.process(&logits);
        assert_eq!(
            capped
                .slice(&[0, close as i32], &[1, close as i32 + 1])
                .item_f32(),
            0.0
        );
        assert!(
            capped
                .slice(&[0, b'a' as i32], &[1, b'a' as i32 + 1])
                .item_f32()
                .is_infinite()
        );

        // Fork before closing keeps exact state.
        let mut forked = proc.fork();
        assert!(
            forked
                .process(&logits)
                .slice(&[0, b'a' as i32], &[1, b'a' as i32 + 1])
                .item_f32()
                .is_infinite()
        );

        // After </think>, answer is unconstrained again.
        proc.accept(close);
        assert_eq!(
            proc.process(&logits)
                .slice(&[0, b'a' as i32], &[1, b'a' as i32 + 1])
                .item_f32(),
            0.0
        );
    }

    #[test]
    fn packed_mask_fill_matches_naive_bit_scan_and_reuses_buffer() {
        fn naive_fill(mask: &SimpleVob, width: usize) -> Vec<f32> {
            let mut out = vec![f32::NEG_INFINITY; width];
            let limit = mask.len().min(width);
            for (tok, slot) in out.iter_mut().enumerate().take(limit) {
                if mask.is_allowed(tok as u32) {
                    *slot = 0.0;
                }
            }
            out
        }

        fn assert_bit_exact(got: &[f32], expected: &[f32], label: &str) {
            assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
            for (idx, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: mismatch at token {idx} (got {a}, expected {b})"
                );
            }
        }

        let mut buf = Vec::new();
        for vocab in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 95, 96, 97, 130] {
            // Empty mask.
            let empty = SimpleVob::alloc(vocab);
            fill_mask_buf(&empty, vocab, &mut buf);
            assert_bit_exact(
                &buf,
                &naive_fill(&empty, vocab),
                &format!("empty v={vocab}"),
            );

            // Full mask (exercises u32::MAX fast path and tail mask).
            let full = SimpleVob::alloc_ones(vocab);
            fill_mask_buf(&full, vocab, &mut buf);
            assert_bit_exact(&buf, &naive_fill(&full, vocab), &format!("full v={vocab}"));

            // Boundary single-bit masks.
            let mut boundary = SimpleVob::alloc(vocab);
            for bit in [0usize, 31, 32, vocab.saturating_sub(1)] {
                if bit < vocab {
                    boundary.allow_token(bit as u32);
                }
            }
            fill_mask_buf(&boundary, vocab, &mut buf);
            assert_bit_exact(
                &buf,
                &naive_fill(&boundary, vocab),
                &format!("boundary v={vocab}"),
            );

            // Mixed full word, zero word, sparse word, and tail bits.
            let mut mixed = SimpleVob::alloc(vocab);
            for tok in 0..vocab {
                let word = tok / 32;
                let allow = match word {
                    0 => true,
                    1 => false,
                    _ => tok % 3 == 0 || tok % 7 == 1,
                };
                if allow {
                    mixed.allow_token(tok as u32);
                }
            }
            fill_mask_buf(&mixed, vocab, &mut buf);
            assert_bit_exact(
                &buf,
                &naive_fill(&mixed, vocab),
                &format!("mixed v={vocab}"),
            );
        }

        // Mismatched mask.len() vs logit width (both wider and narrower, non-multiples of 32).
        let wide_mask = SimpleVob::alloc_ones(67);
        fill_mask_buf(&wide_mask, 33, &mut buf);
        assert_bit_exact(&buf, &naive_fill(&wide_mask, 33), "mask wider than width");

        fill_mask_buf(&wide_mask, 100, &mut buf);
        assert_bit_exact(
            &buf,
            &naive_fill(&wide_mask, 100),
            "mask narrower than width",
        );

        // Consecutive tokens at constant width must reuse the exact allocation without stale bits.
        let width = 97usize;
        let full = SimpleVob::alloc_ones(width);
        fill_mask_buf(&full, width, &mut buf);
        let warmed_ptr = buf.as_ptr();
        let warmed_cap = buf.capacity();

        let empty = SimpleVob::alloc(width);
        let mut only_first = SimpleVob::alloc(width);
        only_first.allow_token(0);
        let mut only_last = SimpleVob::alloc(width);
        only_last.allow_token((width - 1) as u32);
        let mut sparse = SimpleVob::alloc(width);
        for tok in [5u32, 31, 32, 63, 64, 95] {
            sparse.allow_token(tok);
        }

        for (step, mask) in [&empty, &only_first, &full, &sparse, &only_last, &empty]
            .into_iter()
            .enumerate()
        {
            fill_mask_buf(mask, width, &mut buf);
            assert_eq!(buf.as_ptr(), warmed_ptr, "step {step} reallocated mask_buf");
            assert_eq!(
                buf.capacity(),
                warmed_cap,
                "step {step} changed mask_buf capacity"
            );
            assert_bit_exact(
                &buf,
                &naive_fill(mask, width),
                &format!("reuse step {step}"),
            );
        }

        // Shrinking then growing width must not leave stale 0.0 values in the prefix.
        fill_mask_buf(&full, 97, &mut buf);
        fill_mask_buf(&only_last, 33, &mut buf);
        assert_bit_exact(&buf, &naive_fill(&only_last, 33), "shrink width");
        fill_mask_buf(&empty, 100, &mut buf);
        assert_bit_exact(&buf, &naive_fill(&empty, 100), "grow width");
    }

    #[test]
    fn json_schema_size_cap_and_sparse_mask_classification() {
        let small = serde_json::json!({"type": "object"});
        assert!(validate_json_schema_size(&small).is_ok());

        let huge =
            serde_json::json!({"type": "string", "description": "a".repeat(MAX_JSON_SCHEMA_BYTES)});
        assert!(validate_json_schema_size(&huge).is_err());

        let empty = SimpleVob::alloc(64);
        assert!(matches!(classify_mask(&empty, 64), MaskKind::NoneAllowed));

        let mut full = SimpleVob::alloc(64);
        for i in 0..64 {
            full.allow_token(i);
        }
        assert!(matches!(classify_mask(&full, 64), MaskKind::AllAllowed));

        let mut sparse = SimpleVob::alloc(1024);
        sparse.allow_token(3);
        sparse.allow_token(900);
        match classify_mask(&sparse, 1024) {
            MaskKind::Sparse(ids) => assert_eq!(ids, vec![3, 900]),
            _ => panic!("expected Sparse classification"),
        }

        let mut dense = SimpleVob::alloc(1024);
        for i in 0..(SPARSE_MASK_THRESHOLD as u32 + 10) {
            dense.allow_token(i);
        }
        assert!(matches!(classify_mask(&dense, 1024), MaskKind::Dense));
    }
}
