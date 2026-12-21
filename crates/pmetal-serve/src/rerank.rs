//! Cross-encoder and generative reranker engine with Cohere/Jina/vLLM/oMLX-compatible
//! `POST /v1/rerank` and `POST /rerank` endpoints.
//!
//! Two scoring paths share the same validated request/response contract and
//! existing [`InferenceEngine`] plumbing:
//!
//! - **Embedding (cosine) path**: used automatically for encoder-only embedding
//!   checkpoints that expose hidden states without a generative LM head.
//! - **Generative `yes`/`no` logprob path**: used for causal LLM rerankers such
//!   as Qwen3-Reranker. Formats each `(query, document)` pair with the fixed
//!   instruction and query prefix ahead of the document (maximizing KV prefix
//!   cache reuse across documents for the same query), runs a single greedy
//!   decode step with `logprobs_top_n`, and maps the `yes`/`no` logprob delta
//!   through a numerically stable sigmoid.

use crate::auth_scope::MaybeAuth;
use crate::engine::{InferenceEngine, PreparedPrompt, SamplingParams, TokenLogprobEntry};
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

/// Top-N logprobs requested during single-step generative `yes`/`no` scoring.
const RERANK_LOGPROB_TOP_N: usize = 256;

const YES_LABELS: &[&str] = &["yes", "Yes", "YES"];
const NO_LABELS: &[&str] = &["no", "No", "NO"];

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

/// Format a `(query, document)` pair into a reranking prompt.
///
/// When `qwen3_template` is `true`, emits the Qwen3-Reranker ChatML prompt
/// ending with `<think>\n\n</think>\n\n`; otherwise emits a concise generic
/// instruction template. Both layouts place the static instruction and query
/// ahead of the document to maximize KV prefix-cache reuse across candidates.
pub fn format_rerank_prompt(query: &str, doc: &str, qwen3_template: bool) -> String {
    if qwen3_template {
        format!(
            "<|im_start|>system\n\
             Judge whether the Document meets the requirements based on the Query and the Instruct provided. \
             Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n\
             <|im_start|>user\n\
             <Instruct>: Given a web search query, retrieve relevant passages that answer the query\n\
             <Query>: {query}\n\
             <Document>: {doc}<|im_end|>\n\
             <|im_start|>assistant\n\
             <think>\n\n</think>\n\n"
        )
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

fn is_encoder_embedding_model(engine: &InferenceEngine) -> bool {
    let meta = engine.model_metadata();
    let family = meta.family.to_ascii_lowercase();
    let arch = meta.architecture.to_ascii_lowercase();
    let model_id = engine.model_id().to_ascii_lowercase();
    const ENCODER_FAMILIES: &[&str] = &[
        "bert",
        "modernbert",
        "roberta",
        "xlm-roberta",
        "deberta",
        "deberta-v2",
        "albert",
        "electra",
        "mpnet",
        "distilbert",
        "nomic_bert",
        "qwen3_embedding",
        "bge",
    ];
    if ENCODER_FAMILIES.contains(&family.as_str())
        || arch.ends_with("forsequenceclassification")
        || arch.ends_with("formaskedlm")
        || [
            "bertmodel",
            "robertamodel",
            "debertamodel",
            "albertmodel",
            "mpnetmodel",
        ]
        .iter()
        .any(|s| arch.contains(s))
    {
        return true;
    }
    !arch.contains("causallm")
        && !model_id.contains("rerank")
        && (model_id.contains("embedding") || model_id.contains("bge-"))
}

fn is_qwen3_reranker_model(engine: &InferenceEngine) -> bool {
    let meta = engine.model_metadata();
    let model_id = engine.model_id().to_ascii_lowercase();
    let arch = meta.architecture.to_ascii_lowercase();
    let family = meta.family.to_ascii_lowercase();
    (model_id.contains("qwen") || family.contains("qwen") || arch.contains("qwen"))
        && model_id.contains("rerank")
}

fn collect_label_token_ids(engine: &InferenceEngine, labels: &[&str]) -> Vec<u32> {
    let mut ids = Vec::new();
    for &label in labels {
        if let Some(id) = engine.token_id(label)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
        if let Ok(encoded) = engine.tokenize(label)
            && encoded.len() == 1
            && !ids.contains(&encoded[0])
        {
            ids.push(encoded[0]);
        }
    }
    ids
}

fn log_sum_exp(values: &[f64]) -> Option<f64> {
    let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_val.is_finite() {
        return None;
    }
    let sum: f64 = values.iter().map(|v| (v - max_val).exp()).sum();
    (sum > 0.0 && sum.is_finite()).then(|| max_val + sum.ln())
}

fn score_from_logprobs(entry: &TokenLogprobEntry, yes_ids: &[u32], no_ids: &[u32]) -> f64 {
    let mut yes_lps = Vec::new();
    let mut no_lps = Vec::new();
    let mut min_lp = f64::INFINITY;
    let candidates =
        std::iter::once((entry.token, entry.logprob)).chain(entry.top_logprobs.iter().copied());
    for (tok, lp) in candidates {
        let lp = f64::from(lp);
        if !lp.is_finite() {
            continue;
        }
        min_lp = min_lp.min(lp);
        if yes_ids.contains(&tok) {
            yes_lps.push(lp);
        }
        if no_ids.contains(&tok) {
            no_lps.push(lp);
        }
    }
    let floor = if min_lp.is_finite() {
        min_lp - 1.0
    } else {
        -20.0
    };
    match (log_sum_exp(&yes_lps), log_sum_exp(&no_lps)) {
        (Some(lp_yes), Some(lp_no)) => sigmoid_yes_no(lp_yes, lp_no),
        (Some(lp_yes), None) => sigmoid_yes_no(lp_yes, floor),
        (None, Some(lp_no)) => sigmoid_yes_no(floor, lp_no),
        (None, None) => 0.0,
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

    let mut query_ids = engine.tokenize_for_embedding(&req.query)?;
    query_ids.truncate(max_input);
    let mut total_tokens = query_ids.len();

    let mut inputs = Vec::with_capacity(req.documents.len() + 1);
    inputs.push(query_ids);
    let mut slots: Vec<Option<usize>> = Vec::with_capacity(req.documents.len());
    for doc in &req.documents {
        if doc.as_text().is_empty() {
            slots.push(None);
            continue;
        }
        let mut ids = engine.tokenize_for_embedding(doc.as_text())?;
        if ids.is_empty() {
            slots.push(None);
            continue;
        }
        ids.truncate(doc_cap);
        total_tokens = total_tokens.saturating_add(ids.len());
        slots.push(Some(inputs.len()));
        inputs.push(ids);
    }

    let vectors = with_timeout(
        state,
        engine.embed_for_adapter(&inputs, defaults.pooling, adapter),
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
            document: Some(doc.clone()),
        })
        .collect();
    Ok((results, total_tokens))
}

async fn score_with_generative(
    state: &AppState,
    engine: &Arc<InferenceEngine>,
    adapter: Option<String>,
    cache_salt: u64,
    req: &RerankRequest,
    max_tokens_per_doc: usize,
) -> Result<(Vec<RerankResult>, usize), ServeError> {
    let qwen3_template = is_qwen3_reranker_model(engine);
    let yes_ids = collect_label_token_ids(engine, YES_LABELS);
    let no_ids = collect_label_token_ids(engine, NO_LABELS);
    let params = SamplingParams {
        max_tokens: 1,
        temperature: 0.0,
        logprobs_top_n: Some(RERANK_LOGPROB_TOP_N),
        adapter,
        ..SamplingParams::default()
    };

    let mut total_tokens = 0usize;
    let mut results = Vec::with_capacity(req.documents.len());
    for (index, doc) in req.documents.iter().enumerate() {
        let truncated = truncate_doc_text(engine, doc.as_text(), max_tokens_per_doc)?;
        let prompt_text = format_rerank_prompt(&req.query, &truncated, qwen3_template);
        let prompt_ids = if qwen3_template {
            engine.tokenize_with_special_tokens(&prompt_text)?
        } else {
            engine.tokenize(&prompt_text)?
        };
        engine.room_after(prompt_ids.len())?;
        let mut prepared = PreparedPrompt::from_tokens(prompt_ids);
        prepared.set_cache_salt(cache_salt);

        let (_tokens, logprobs, _finish, metrics) =
            with_timeout(state, engine.generate_prompt(&prepared, params.clone())).await?;
        total_tokens = total_tokens
            .saturating_add(metrics.prompt_tokens)
            .saturating_add(metrics.completion_tokens);

        let relevance_score = logprobs
            .as_deref()
            .and_then(|entries| entries.first())
            .map_or(0.0, |entry| score_from_logprobs(entry, &yes_ids, &no_ids));
        results.push(RerankResult {
            index,
            relevance_score,
            document: Some(doc.clone()),
        });
    }
    Ok((results, total_tokens))
}

/// `POST /v1/rerank` and `POST /rerank` — Cohere/Jina/vLLM/oMLX-compatible reranking.
///
/// Validates request bounds before acquiring a concurrency permit or resolving
/// the target engine. Dispatches to cosine similarity for encoder-only
/// embedding models and to single-step `yes`/`no` logprob scoring for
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

    let (raw_results, total_tokens) = if is_encoder_embedding_model(&engine) {
        score_with_embeddings(&state, &engine, resolved.adapter, &req, max_tokens_per_doc).await?
    } else {
        score_with_generative(
            &state,
            &engine,
            resolved.adapter,
            cache_salt,
            &req,
            max_tokens_per_doc,
        )
        .await?
    };

    let results = sort_and_truncate_results(raw_results, req.top_n, return_documents);
    Ok(Json(RerankResponse {
        id: format!("rerank-{}", uuid::Uuid::new_v4()),
        model: resolved.model_id,
        results,
        usage: RerankUsage { total_tokens },
    }))
}
