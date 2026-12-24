//! Cross-encoder, embedding and generative reranker engine with Cohere/Jina/vLLM/oMLX-compatible
//! `POST /v1/rerank` and `POST /rerank` endpoints.
//!
//! Three scoring paths share the same validated request/response contract and
//! existing [`InferenceEngine`] plumbing:
//!
//! - **Cross-encoder**: classify the jointly tokenized query and document.
//! - **Embedding (cosine) path**: used automatically for encoder-only embedding
//!   checkpoints that expose hidden states without a generative LM head.
//! - **Generative `yes`/`no` logprob path**: used for causal LLM rerankers such
//!   as Qwen3-Reranker. Formats each `(query, document)` pair with the fixed
//!   instruction and query prefix ahead of the document (maximizing KV prefix
//!   cache reuse across documents for the same query), then gathers the exact
//!   answer logits from prefill. No vocabulary sort or token generation is needed.

use crate::auth_scope::MaybeAuth;
use crate::engine::{InferenceEngine, PreparedPrompt};
use crate::error::ServeError;
use crate::extract::ApiJson;
use crate::routes::AppState;
use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::sync::Arc;
use tokio::time::timeout;

/// Maximum number of documents accepted in a single rerank request.
pub const MAX_RERANK_DOCUMENTS: usize = 256;

/// Maximum cumulative character count across `query` and all `documents`.
pub const MAX_RERANK_TOTAL_CHARS: usize = 256_000;

/// Default token budget applied to each document when `max_tokens_per_doc` is omitted.
pub const DEFAULT_MAX_TOKENS_PER_DOC: usize = 512;

/// Hard upper bound on `max_tokens_per_doc` to prevent oversized single-pair prefills.
pub const HARD_MAX_TOKENS_PER_DOC: usize = 4_096;

/// A single candidate document accepted by `/v1/rerank` and `/rerank`.
///
/// Accepts either a plain JSON string (`"passage text"`) or an object carrying
/// a `text` field (`{"text": "passage text"}`), matching Cohere, Jina, vLLM,
/// and oMLX request shapes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RerankDocument {
    /// Plain text document string.
    Text(String),
    /// Structured object document containing a `text` field.
    Object {
        /// Document text payload.
        text: String,
    },
}

impl RerankDocument {
    /// Borrow the underlying text content regardless of wire variant.
    pub fn as_text(&self) -> &str {
        match self {
            Self::Text(text) | Self::Object { text } => text.as_str(),
        }
    }

    /// Consume the document and return its text content.
    pub fn into_text(self) -> String {
        match self {
            Self::Text(text) | Self::Object { text } => text,
        }
    }
}

/// Select a classifier output by zero-based column or by checkpoint name.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum PositiveLabel {
    Index(usize),
    Name(String),
}

fn resolve_positive_label(
    metadata: &pmetal_models::architectures::encoder::ClassifierMetadata,
    selected: Option<&PositiveLabel>,
) -> Result<usize, ServeError> {
    let index = match selected {
        Some(PositiveLabel::Index(id)) => *id,
        Some(PositiveLabel::Name(label)) => {
            let mut matching = metadata
                .id2label
                .iter()
                .filter(|(_, name)| name.eq_ignore_ascii_case(label.trim()));
            let Some((&id, _)) = matching.next() else {
                return Err(ServeError::invalid(
                    "positive_label",
                    "unknown label name; see capabilities.classifier.id2label or use a numeric index",
                ));
            };
            if matching.next().is_some() {
                return Err(ServeError::invalid(
                    "positive_label",
                    "ambiguous label name; use a numeric index",
                ));
            }
            id
        }
        None => metadata.default_positive_label.ok_or_else(|| {
            ServeError::invalid(
                "positive_label",
                "select a label index or name for a multi-output head",
            )
        })?,
    };
    if index >= metadata.num_labels {
        return Err(ServeError::invalid(
            "positive_label",
            format!("expected a label index below {}", metadata.num_labels),
        ));
    }
    Ok(index)
}

/// Request body for `POST /v1/rerank` and `POST /rerank`.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    /// Optional target model or registered LoRA adapter name.
    /// When omitted or blank, the server's active loaded model is used.
    #[serde(default)]
    pub model: Option<String>,
    /// Query string to score candidate documents against.
    pub query: String,
    /// Candidate documents to rank (1 to [`MAX_RERANK_DOCUMENTS`]).
    pub documents: Vec<RerankDocument>,
    /// Optional maximum number of top-ranked results to return (must be >= 1).
    #[serde(default)]
    pub top_n: Option<usize>,
    /// Whether to include the original document in each returned result (default: `true`).
    #[serde(default)]
    pub return_documents: Option<bool>,
    /// Optional per-document token limit (clamped to [`HARD_MAX_TOKENS_PER_DOC`]).
    #[serde(default)]
    pub max_tokens_per_doc: Option<usize>,
    /// Required for multiclass, multi-label or multi-output regression heads. A JSON
    /// integer selects an output column and a string selects a label name.
    #[serde(default)]
    pub positive_label: Option<PositiveLabel>,
}

/// One ranked document entry in a [`RerankResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResult {
    /// Zero-based index of the document in the request's `documents` array.
    pub index: usize,
    /// Normalized relevance score in `0.0..=1.0` (higher is more relevant).
    pub relevance_score: f64,
    /// Original document payload when `return_documents` is enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocument>,
}

/// Token accounting reported in a [`RerankResponse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankUsage {
    /// Total tokens processed across the query and all candidate documents.
    pub total_tokens: usize,
}

/// Response body for `POST /v1/rerank` and `POST /rerank`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResponse {
    /// Unique request identifier (`rerank-<uuid>`).
    pub id: String,
    /// Model or adapter identifier that produced the rankings.
    pub model: String,
    /// Ranked results sorted descending by relevance score.
    pub results: Vec<RerankResult>,
    /// Token usage totals for the request.
    pub usage: RerankUsage,
}

/// Validate DoS bounds and invariants on a [`RerankRequest`].
///
/// Rejects empty/whitespace-only queries, zero or more than
/// [`MAX_RERANK_DOCUMENTS`] documents, total character counts above
/// [`MAX_RERANK_TOTAL_CHARS`], `top_n == Some(0)`, and
/// `max_tokens_per_doc == Some(0)`.
pub fn validate_rerank_request(req: &RerankRequest) -> Result<(), ServeError> {
    if matches!(&req.positive_label, Some(PositiveLabel::Name(name)) if name.trim().is_empty()) {
        return Err(ServeError::invalid(
            "positive_label",
            "label name must not be empty",
        ));
    }
    if req.query.trim().is_empty() {
        return Err(ServeError::BadRequest("`query` must not be empty".into()));
    }
    if req.documents.is_empty() {
        return Err(ServeError::BadRequest(
            "`documents` must contain at least 1 document".into(),
        ));
    }
    if req.documents.len() > MAX_RERANK_DOCUMENTS {
        return Err(ServeError::BadRequest(format!(
            "`documents` holds at most {MAX_RERANK_DOCUMENTS} documents (got {})",
            req.documents.len()
        )));
    }
    if req.top_n == Some(0) {
        return Err(ServeError::BadRequest(
            "`top_n` must be >= 1 when specified".into(),
        ));
    }
    if req.max_tokens_per_doc == Some(0) {
        return Err(ServeError::BadRequest(
            "`max_tokens_per_doc` must be >= 1 when specified".into(),
        ));
    }
    let mut total_chars = req.query.chars().count();
    for doc in &req.documents {
        total_chars = total_chars.saturating_add(doc.as_text().chars().count());
        if total_chars > MAX_RERANK_TOTAL_CHARS {
            return Err(ServeError::BadRequest(format!(
                "total characters across `query` and `documents` exceeds maximum of {MAX_RERANK_TOTAL_CHARS}"
            )));
        }
    }
    Ok(())
}

/// Compute `sigmoid(logit_yes - logit_no)` in a numerically stable way.
///
/// Always returns a finite value in `0.0..=1.0`: any `NaN` returns `0.0`,
/// matching infinities return `0.5`, and deltas beyond `±709` saturate cleanly.
pub fn sigmoid_yes_no(logit_yes: f64, logit_no: f64) -> f64 {
    if logit_yes.is_nan() || logit_no.is_nan() {
        return 0.0;
    }
    if logit_yes.is_infinite() && logit_no.is_infinite() {
        return match logit_yes.total_cmp(&logit_no) {
            Ordering::Greater => 1.0,
            Ordering::Less => 0.0,
            Ordering::Equal => 0.5,
        };
    }
    let diff = logit_yes - logit_no;
    if diff.is_nan() {
        return 0.0;
    }
    if diff >= 0.0 {
        if diff > 709.0 {
            1.0
        } else {
            (1.0 / (1.0 + (-diff).exp())).clamp(0.0, 1.0)
        }
    } else if diff < -709.0 {
        0.0
    } else {
        let e = diff.exp();
        (e / (1.0 + e)).clamp(0.0, 1.0)
    }
}

/// Compute cosine similarity between `query` and `doc` embeddings, mapped
/// linearly from `[-1, 1]` to `0.0..=1.0`.
///
/// Returns `0.0` for empty slices, mismatched lengths, zero-norm vectors, or
/// any non-finite (`NaN`/`inf`) element.
pub fn cosine_relevance(query: &[f32], doc: &[f32]) -> f64 {
    if query.is_empty() || query.len() != doc.len() {
        return 0.0;
    }
    let (mut dot, mut q_sq, mut d_sq) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&q, &d) in query.iter().zip(doc.iter()) {
        let (q, d) = (f64::from(q), f64::from(d));
        if !q.is_finite() || !d.is_finite() {
            return 0.0;
        }
        dot += q * d;
        q_sq += q * q;
        d_sq += d * d;
    }
    let denom = q_sq.sqrt() * d_sq.sqrt();
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    let score = 0.5 * ((dot / denom).clamp(-1.0, 1.0) + 1.0);
    if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

const QWEN_PREFIX: &str = "<|im_start|>system\n\
    Judge whether the Document meets the requirements based on the Query and the Instruct provided. \
    Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n\
    <|im_start|>user\n";
const QWEN_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn qwen_header(query: &str) -> String {
    format!(
        "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>:"
    )
}

/// Format a `(query, document)` pair into a reranking prompt.
///
/// When `qwen3_template` is `true`, emits the Qwen3-Reranker ChatML prompt
/// ending with `<think>\n\n</think>\n\n`; otherwise emits a concise generic
/// instruction template. Both layouts place the static instruction and query
/// ahead of the document to maximize KV prefix-cache reuse across candidates.
pub fn format_rerank_prompt(query: &str, doc: &str, qwen3_template: bool) -> String {
    if qwen3_template {
        format!("{QWEN_PREFIX}{} {doc}{QWEN_SUFFIX}", qwen_header(query))
    } else {
        format!(
            "Determine whether the document is relevant to the query. Answer only \"yes\" or \"no\".\n\n\
             Query: {query}\n\
             Document: {doc}\n\
             Relevant:"
        )
    }
}

/// Sort rerank results descending by `relevance_score` (`NaN`-safe, placing
/// `NaN` last behind finite values), break ties ascending by original `index`,
/// normalize any `NaN` scores to `0.0` for valid JSON output, optionally strip
/// `document`, and clamp/truncate to `top_n`.
pub fn sort_and_truncate_results(
    mut results: Vec<RerankResult>,
    top_n: Option<usize>,
    return_documents: bool,
) -> Vec<RerankResult> {
    results.sort_by(
        |a, b| match (a.relevance_score.is_nan(), b.relevance_score.is_nan()) {
            (true, true) => a.index.cmp(&b.index),
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => b
                .relevance_score
                .total_cmp(&a.relevance_score)
                .then_with(|| a.index.cmp(&b.index)),
        },
    );
    for result in &mut results {
        if result.relevance_score.is_nan() {
            result.relevance_score = 0.0;
        }
        if !return_documents {
            result.document = None;
        }
    }
    if let Some(n) = top_n {
        results.truncate(n.min(results.len()));
    }
    results
}

fn is_qwen3_reranker_model(engine: &InferenceEngine) -> bool {
    let meta = engine.model_metadata();
    let model_id = engine.model_id().to_ascii_lowercase();
    let arch = meta.architecture.to_ascii_lowercase();
    let family = meta.family.to_ascii_lowercase();
    (model_id.contains("qwen") || family.contains("qwen") || arch.contains("qwen"))
        && model_id.contains("rerank")
}

// The Qwen3 card specifies exactly the two lowercase vocabulary ids.
// Generic models can also give probability mass to other capitalizations.
struct Labels {
    ids: Vec<u32>,
    yes_count: usize,
    short: bool,
}

impl Labels {
    fn resolve(engine: &InferenceEngine, qwen: bool) -> Result<Self, ServeError> {
        let pairs: &[(&[&str], &[&str])] = if qwen {
            &[(&["yes"], &["no"])]
        } else {
            &[
                (
                    &["yes", "Yes", "YES", " yes", " Yes", " YES"],
                    &["no", "No", "NO", " no", " No", " NO"],
                ),
                (&["y", "Y"], &["n", "N"]),
            ]
        };
        for (i, &(positive, negative)) in pairs.iter().enumerate() {
            let collect = |words: &[&str]| {
                let mut ids = Vec::new();
                for &word in words {
                    let id = if qwen {
                        engine.token_id(word)
                    } else {
                        engine.tokenize(word).ok().and_then(|v| match v.as_slice() {
                            [id] => Some(*id),
                            _ => None,
                        })
                    };
                    if let Some(id) = id
                        && !ids.contains(&id)
                    {
                        ids.push(id);
                    }
                }
                ids
            };
            let mut yes = collect(positive);
            let no = collect(negative);
            // Tokenizers with [UNK] can map both strings to the same id.
            if !yes.is_empty() && !no.is_empty() && !yes.iter().any(|id| no.contains(id)) {
                let yes_count = yes.len();
                yes.extend(no);
                return Ok(Self {
                    ids: yes,
                    yes_count,
                    short: i > 0,
                });
            }
        }
        Err(ServeError::unsupported(
            "model",
            "reranking requires distinct single-token answer labels",
        ))
    }

    fn score(&self, logits: &[f32]) -> Result<f64, ServeError> {
        if logits.len() != self.ids.len() || logits.iter().any(|v| !v.is_finite()) {
            return Err(ServeError::Internal(
                "missing or non-finite reranking logits".into(),
            ));
        }
        let (yes, no) = logits.split_at(self.yes_count);
        let log_mass = |values: &[f32]| {
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            max + values
                .iter()
                .map(|&v| (f64::from(v) - max).exp())
                .sum::<f64>()
                .ln()
        };
        Ok(sigmoid_yes_no(log_mass(yes), log_mass(no)))
    }
}

fn truncate_doc_text(
    engine: &InferenceEngine,
    text: &str,
    max_tokens: usize,
) -> Result<String, ServeError> {
    if text.is_empty() {
        return Ok(String::new());
    }
    let ids = engine.tokenize(text)?;
    if ids.len() <= max_tokens {
        return Ok(text.to_owned());
    }
    engine.decode(&ids[..max_tokens])
}

async fn resolve_rerank_engine(
    state: &AppState,
    requested: Option<&str>,
) -> Result<(Arc<InferenceEngine>, crate::adapters::ResolvedModel), ServeError> {
    if let Some(model_name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return match state.resolve_llm_or_load(model_name).await {
            Ok(pair) => Ok(pair),
            Err(ServeError::NotServed(_)) => Err(ServeError::ModelNotLoaded),
            Err(err) => Err(err),
        };
    }
    let engine = if let Some(ref primary) = state.llm {
        Arc::clone(primary.get()?)
    } else if let Some(pooled) = state.llm_pool.latest_ready() {
        pooled
    } else {
        return Err(ServeError::ModelNotLoaded);
    };
    let model_id = engine.model_id().to_owned();
    Ok((
        engine,
        crate::adapters::ResolvedModel {
            model_id,
            adapter: None,
        },
    ))
}

async fn with_timeout<F, T>(state: &AppState, fut: F) -> Result<T, ServeError>
where
    F: std::future::Future<Output = Result<T, ServeError>>,
{
    match state.request_timeout {
        Some(limit) => timeout(limit, fut)
            .await
            .map_err(|_| ServeError::Timeout(limit.as_secs().max(1)))?,
        None => fut.await,
    }
}

async fn score_with_embeddings(
    state: &AppState,
    engine: &Arc<InferenceEngine>,
    adapter: Option<String>,
    req: &RerankRequest,
    max_tokens_per_doc: usize,
) -> Result<(Vec<RerankResult>, usize), ServeError> {
    let defaults = engine.embedding_defaults();
    let max_input = defaults
        .max_input_tokens
        .unwrap_or(usize::MAX)
        .min(engine.room_after(0).unwrap_or(usize::MAX));
    let doc_cap = max_tokens_per_doc.min(max_input);

    let query_ids = engine.tokenize_retrieval("query", &req.query, max_input)?;
    let mut total_tokens = query_ids.len();

    let mut inputs = Vec::with_capacity(req.documents.len() + 1);
    inputs.push(query_ids);
    let mut slots: Vec<Option<usize>> = Vec::with_capacity(req.documents.len());
    for doc in &req.documents {
        if doc.as_text().is_empty() {
            slots.push(None);
            continue;
        }
        let ids = engine.tokenize_retrieval("document", doc.as_text(), doc_cap)?;
        if ids.is_empty() {
            slots.push(None);
            continue;
        }
        total_tokens = total_tokens.saturating_add(ids.len());
        slots.push(Some(inputs.len()));
        inputs.push(ids);
    }

    let mut exclusions = vec![engine.prompt_exclusion("document")?; inputs.len()];
    exclusions[0] = engine.prompt_exclusion("query")?;
    let vectors = with_timeout(
        state,
        engine.embed_with_prompts(&inputs, defaults.pooling, adapter, &exclusions),
    )
    .await?;
    let query_vec = vectors
        .first()
        .ok_or_else(|| ServeError::Internal("embedding backend returned no query vector".into()))?;
    let results = req
        .documents
        .iter()
        .enumerate()
        .map(|(index, doc)| RerankResult {
            index,
            relevance_score: slots
                .get(index)
                .copied()
                .flatten()
                .and_then(|slot| vectors.get(slot))
                .map_or(0.0, |doc_vec| cosine_relevance(query_vec, doc_vec)),
            document: req.return_documents.unwrap_or(true).then(|| doc.clone()),
        })
        .collect();
    Ok((results, total_tokens))
}

// Qwen's reference pipeline truncates token IDs before adding the
// assistant suffix. Decoding a cut byte sequence would insert U+FFFD.
struct QwenPrompt {
    prefix: Vec<u32>,
    header: String,
    suffix: Vec<u32>,
    body_limit: usize,
}

impl QwenPrompt {
    fn new(
        query: &str,
        cap: usize,
        context: usize,
        encode: impl Fn(&str) -> Result<Vec<u32>, ServeError>,
    ) -> Result<Self, ServeError> {
        let header = qwen_header(query);
        let prefix = encode(QWEN_PREFIX)?;
        let suffix = encode(QWEN_SUFFIX)?;
        let header_len = encode(&header)?.len();
        // The prefill request reserves one position for the answer.
        let available = context.saturating_sub(prefix.len() + suffix.len() + 1);
        if available <= header_len {
            return Err(ServeError::ContextLength(
                "reranking query leaves no room for the document".into(),
            ));
        }
        Ok(Self {
            prefix,
            header,
            suffix,
            body_limit: available.min(header_len.saturating_add(cap)),
        })
    }

    fn tokens(
        &self,
        doc: &str,
        encode: impl Fn(&str) -> Result<Vec<u32>, ServeError>,
    ) -> Result<Vec<u32>, ServeError> {
        let mut body = encode(&format!("{} {doc}", self.header))?;
        body.truncate(self.body_limit);
        let mut ids = Vec::with_capacity(self.prefix.len() + body.len() + self.suffix.len());
        ids.extend_from_slice(&self.prefix);
        ids.extend_from_slice(&body);
        ids.extend_from_slice(&self.suffix);
        Ok(ids)
    }
}

async fn score_with_generative(
    engine: &Arc<InferenceEngine>,
    adapter: Option<String>,
    cache_salt: u64,
    req: &RerankRequest,
    max_tokens_per_doc: usize,
) -> Result<(Vec<RerankResult>, usize), ServeError> {
    let qwen3_template = is_qwen3_reranker_model(engine);
    let labels = Labels::resolve(engine, qwen3_template)?;
    let qwen = qwen3_template
        .then(|| {
            QwenPrompt::new(&req.query, max_tokens_per_doc, engine.room_after(0)?, |s| {
                engine.tokenize(s)
            })
        })
        .transpose()?;
    let mut total_tokens = 0usize;
    let mut results = Vec::with_capacity(req.documents.len());
    for (index, doc) in req.documents.iter().enumerate() {
        let prompt_ids = if let Some(qwen) = &qwen {
            qwen.tokens(doc.as_text(), |s| engine.tokenize(s))?
        } else {
            let truncated = truncate_doc_text(engine, doc.as_text(), max_tokens_per_doc)?;
            let mut prompt = format_rerank_prompt(&req.query, &truncated, false);
            if labels.short {
                prompt = prompt.replacen(r#""yes" or "no""#, r#""y" or "n""#, 1);
            }
            engine.tokenize(&prompt)?
        };
        total_tokens = total_tokens.saturating_add(prompt_ids.len());
        let prepared = PreparedPrompt::from_tokens(prompt_ids).with_cache_salt(cache_salt);
        let logits = engine
            .rerank_logits(&prepared, &labels.ids, adapter.clone())
            .await?;
        let relevance_score = labels.score(&logits)?;
        results.push(RerankResult {
            index,
            relevance_score,
            document: req.return_documents.unwrap_or(true).then(|| doc.clone()),
        });
    }
    Ok((results, total_tokens))
}

/// `POST /v1/rerank` and `POST /rerank` — Cohere/Jina/vLLM/oMLX-compatible reranking.
///
/// Validates request bounds before acquiring a concurrency permit or resolving
/// the target engine. Dispatches to the trained sequence classifier for
/// cross-encoders, cosine similarity for embedding models and answer logits for
/// generative LLMs, propagating the caller's multi-tenant prefix-cache salt.
pub async fn rerank(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    MaybeAuth(auth): MaybeAuth,
    ApiJson(req): ApiJson<RerankRequest>,
) -> Result<Json<RerankResponse>, ServeError> {
    validate_rerank_request(&req)?;
    let (engine, resolved) = resolve_rerank_engine(&state, req.model.as_deref()).await?;
    let _permit = state.try_acquire_request_permit()?;

    let max_tokens_per_doc = req
        .max_tokens_per_doc
        .unwrap_or(DEFAULT_MAX_TOKENS_PER_DOC)
        .min(HARD_MAX_TOKENS_PER_DOC);
    let return_documents = req.return_documents.unwrap_or(true);
    let cache_salt = state.derive_cache_salt(&headers, auth.as_ref());

    if req.positive_label.is_some() && !engine.is_cross_encoder() {
        return Err(ServeError::invalid(
            "positive_label",
            "positive_label requires a sequence classifier",
        ));
    }
    let cross_encoder = engine.is_cross_encoder();
    let (raw_results, total_tokens) = if cross_encoder {
        let metadata = engine.model_metadata().classifier.as_ref().ok_or_else(|| {
            ServeError::unsupported(
                "model",
                "sequence classifier unavailable for this architecture",
            )
        })?;
        let positive = resolve_positive_label(metadata, req.positive_label.as_ref())?;
        let docs = req
            .documents
            .iter()
            .map(|d| d.as_text().to_owned())
            .collect();
        let (scores, count) = with_timeout(
            &state,
            engine.classify_pairs(
                req.query,
                docs,
                max_tokens_per_doc,
                resolved.adapter,
                positive,
            ),
        )
        .await?;
        let results = scores
            .into_iter()
            .zip(req.documents)
            .enumerate()
            .map(|(index, (relevance_score, document))| RerankResult {
                index,
                relevance_score,
                document: return_documents.then_some(document),
            })
            .collect();
        (results, count)
    } else if engine.is_embedding_model() {
        score_with_embeddings(&state, &engine, resolved.adapter, &req, max_tokens_per_doc).await?
    } else {
        // One timeout covers the entire candidate set, not each document.
        with_timeout(
            &state,
            score_with_generative(
                &engine,
                resolved.adapter,
                cache_salt,
                &req,
                max_tokens_per_doc,
            ),
        )
        .await?
    };

    let mut results = sort_and_truncate_results(raw_results, req.top_n, return_documents);
    if cross_encoder {
        for row in &mut results {
            row.relevance_score = sigmoid_yes_no(row.relevance_score, 0.);
        }
    }
    Ok(Json(RerankResponse {
        id: format!("rerank-{}", uuid::Uuid::new_v4()),
        model: resolved.model_id,
        results,
        usage: RerankUsage { total_tokens },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_label_rejects_ambiguity_and_requires_regression_column() {
        use pmetal_models::architectures::encoder::{ClassificationProblem, ClassifierMetadata};
        let mut head = ClassifierMetadata {
            num_labels: 2,
            id2label: [(0, "Yes".into()), (1, "YES".into())].into(),
            problem_type: ClassificationProblem::MultiLabelClassification,
            default_positive_label: None,
        };
        assert!(resolve_positive_label(&head, Some(&PositiveLabel::Name("yes".into()))).is_err());
        assert_eq!(
            resolve_positive_label(&head, Some(&PositiveLabel::Index(1))).unwrap(),
            1
        );
        head.problem_type = ClassificationProblem::Regression;
        assert!(resolve_positive_label(&head, None).is_err());
        assert_eq!(
            resolve_positive_label(&head, Some(&PositiveLabel::Index(1))).unwrap(),
            1
        );
    }

    #[test]
    fn qwen_keeps_suffix_and_exact_bytes_when_context_cuts_a_scalar() {
        let bytes = |s: &str| Ok(s.bytes().map(u32::from).collect::<Vec<_>>());
        let full = format_rerank_prompt("q", "🌙", true);
        let prompt = QwenPrompt::new("q", usize::MAX, full.len() + 1, bytes).unwrap();
        assert_eq!(prompt.tokens("🌙", bytes).unwrap(), bytes(&full).unwrap());
        let short = QwenPrompt::new("q", usize::MAX, full.len() - 2, bytes).unwrap();
        let ids = short.tokens("🌙", bytes).unwrap();
        assert_eq!(ids.len(), full.len() - 3);
        assert!(ids.ends_with(&bytes(QWEN_SUFFIX).unwrap()));
        assert_eq!(ids[ids.len() - QWEN_SUFFIX.len() - 1], 0xf0);
        assert!(QwenPrompt::new("q", 10, 2, bytes).is_err());
    }

    #[test]
    fn pair_probability_uses_both_logits_even_when_neither_would_be_in_top_k() {
        let labels = Labels {
            ids: vec![42, 7],
            yes_count: 1,
            short: false,
        };
        let score = labels.score(&[-1010.0, -1012.0]).unwrap();
        assert!((score - sigmoid_yes_no(2.0, 0.0)).abs() < 1e-12);
        assert!(labels.score(&[0.0]).is_err());
        assert!(labels.score(&[f32::NAN, 1.0]).is_err());
    }

    #[test]
    fn generic_score_combines_variant_mass_once_per_token() {
        let labels = Labels {
            ids: vec![1, 3, 2],
            yes_count: 2,
            short: false,
        };
        assert!((labels.score(&[0.0; 3]).unwrap() - 2.0 / 3.0).abs() < 1e-12);
    }
}
