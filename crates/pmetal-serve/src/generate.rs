//! Running a request's choices.
//!
//! A request asks for `n` replies. Each is a generation of its own on the
//! engine, with its own seed, and each is read through an
//! [`Assembler`]; this module starts them, hands back their event streams
//! to be merged into SSE frames, or drains them into finished replies for a
//! JSON body.

use std::sync::Arc;
use std::time::Instant;

use futures::Stream;
use futures::future::join_all;
use futures::stream::StreamExt;

use crate::assemble::{Assembler, ChoiceDone, ChoiceEvent, Failure, Piece, run_choice};
use crate::engine::{InferenceEngine, PreparedPrompt, SamplingParams, TokenLogprobEntry};
use crate::error::{ServeError, ServeResult};
use crate::request::{ResolvedStops, SamplingRequest, sampling_params};
use crate::routes::{AppState, chat_constraint, stream_tokens};
use crate::tools::{ParsedCall, ToolPlan};
use crate::types::{ChatMessage, ResponseFormat};
use pmetal_data::chat_templates::ChatTemplateKwargs;

/// A chat request made ready to generate: its prompt, and the sampling it
/// asks for with the grammar it must follow.
pub(crate) struct Prepared {
    pub prompt: PreparedPrompt,
    pub params: SamplingParams,
}

/// Render `messages` (with the tools of `plan`) into a prompt, compile the
/// grammar the request demands (a forced tool call or a `response_format`),
/// attach any resolved LoRA `adapter`, and settle the sampling parameters
/// against the context that is left. All four chat-shaped endpoints share this.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare(
    engine: &InferenceEngine,
    messages: &[ChatMessage],
    plan: &ToolPlan,
    kwargs: &ChatTemplateKwargs,
    sampling: &SamplingRequest<'_>,
    stops: &ResolvedStops,
    response_format: Option<&ResponseFormat>,
    adapter: Option<String>,
) -> ServeResult<Prepared> {
    let prompt = engine
        .prepare_chat(messages, plan.prompt.as_deref(), kwargs)
        .await?;
    let thinking = engine.thinks_with(kwargs);
    let constraint =
        chat_constraint(engine, response_format, plan, &prompt.input_ids, thinking).await?;
    let mut params = sampling_params(engine, sampling, stops, thinking, prompt.input_ids.len())?;
    params.constraint = constraint;
    params.adapter = adapter;
    engine.validate_sampling_params(&params)?;
    Ok(Prepared { prompt, params })
}

/// Variant of [`prepare`] that renders `prompt_tools` in the initial system
/// block (preserving KV prefix cache) while validating/compiling constraints
/// against the full `plan` (including dynamically injected mid-chat tools).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_with_prompt_tools(
    engine: &InferenceEngine,
    messages: &[ChatMessage],
    prompt_tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
    plan: &ToolPlan,
    kwargs: &ChatTemplateKwargs,
    sampling: &SamplingRequest<'_>,
    stops: &ResolvedStops,
    response_format: Option<&ResponseFormat>,
    adapter: Option<String>,
) -> ServeResult<Prepared> {
    let prompt = engine.prepare_chat(messages, prompt_tools, kwargs).await?;
    let thinking = engine.thinks_with(kwargs);
    let constraint =
        chat_constraint(engine, response_format, plan, &prompt.input_ids, thinking).await?;
    let mut params = sampling_params(engine, sampling, stops, thinking, prompt.input_ids.len())?;
    params.constraint = constraint;
    params.adapter = adapter;
    engine.validate_sampling_params(&params)?;
    Ok(Prepared { prompt, params })
}

/// Prepare a raw-token completion request (no chat template or grammar): settle
/// sampling parameters, attach any LoRA `adapter`, validate, and wrap `ids`.
pub(crate) fn prepare_raw(
    engine: &InferenceEngine,
    ids: Vec<u32>,
    sampling: &SamplingRequest<'_>,
    stops: &ResolvedStops,
    adapter: Option<String>,
) -> ServeResult<Prepared> {
    let mut params = sampling_params(engine, sampling, stops, false, ids.len())?;
    params.adapter = adapter;
    engine.validate_sampling_params(&params)?;
    Ok(Prepared {
        prompt: PreparedPrompt::from_tokens(ids),
        params,
    })
}

/// Only the assembler sees the answer channel. A raw-token suffix match
/// could stop generation inside reasoning or across a channel boundary.
/// Control-token stops stay with the engine because decoding can hide them.
fn choice_sampling(params: &SamplingParams, index: usize) -> (SamplingParams, Vec<String>) {
    let mut choice = params.clone();
    choice.seed = choice.seed.map(|seed| seed.wrapping_add(index as u64));
    let stops = std::mem::take(&mut choice.stop_sequences);
    (choice, stops)
}

/// Start `n` generations of `prompt` on `engine`, each read through an
/// [`Assembler`] configured from `params.stop_sequences` and `plan`. Seeds
/// step by one per choice, so a seeded request is repeatable and its choices
/// differ.
pub(crate) fn start_choices(
    state: &Arc<AppState>,
    engine: &InferenceEngine,
    prompt: &PreparedPrompt,
    params: &SamplingParams,
    plan: Option<&ToolPlan>,
    n: usize,
    stream_tool_calls: bool,
) -> ServeResult<Vec<impl Stream<Item = ChoiceEvent> + Send + 'static>> {
    let deadline = state.deadline();
    (0..n)
        .map(|i| {
            let (choice_params, stops) = choice_sampling(params, i);
            let grammar_constrained = choice_params.constraint.is_some();
            let rx = stream_tokens(engine, prompt, choice_params)?;
            let metrics = Arc::clone(state);
            let mut in_flight =
                crate::health_telemetry::InFlightGuard::start(Arc::clone(&state.health_telemetry));
            let mut assembler = Assembler::from_prompt_with_streaming(
                engine.tokenizer_arc(),
                &prompt.input_ids,
                stops,
                plan.and_then(|p| p.parse.clone()),
                plan.is_some_and(|p| p.single_call),
                stream_tool_calls,
            )
            .with_grammar_constrained(grammar_constrained);
            if let Some(guard_cfg) = state.tool_loop_guard {
                assembler = assembler.with_tool_loop_guard(guard_cfg);
            }
            Ok(
                run_choice(rx, assembler, deadline).inspect(move |event| match event {
                    ChoiceEvent::Piece(
                        Piece::Content { .. }
                        | Piece::Reasoning(_)
                        | Piece::ToolCall(_)
                        | Piece::ToolCallArgDelta { .. },
                    ) => {
                        in_flight.record_token(1);
                    }
                    ChoiceEvent::Done(ChoiceDone {
                        metrics: Some(m), ..
                    }) => {
                        metrics.record_request(m, &mut in_flight);
                    }
                    _ => {}
                }),
            )
        })
        .collect()
}

/// Start a single choice generation (convenience wrapper over [`start_choices`]).
pub(crate) fn start_choice(
    state: &Arc<AppState>,
    engine: &InferenceEngine,
    prompt: &PreparedPrompt,
    params: &SamplingParams,
    plan: Option<&ToolPlan>,
    stream_tool_calls: bool,
) -> ServeResult<impl Stream<Item = ChoiceEvent> + Send + 'static> {
    Ok(
        start_choices(state, engine, prompt, params, plan, 1, stream_tool_calls)?
            .pop()
            .expect("requested 1 choice"),
    )
}

/// A finished reply.
#[derive(Debug, Default)]
pub(crate) struct Collected {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedCall>,
    pub logprobs: Vec<TokenLogprobEntry>,
    /// The prompt's own log-probabilities, when the request scored it.
    pub prompt_logprobs: Option<Vec<TokenLogprobEntry>>,
    pub done: Option<ChoiceDone>,
}

impl Collected {
    pub fn finish_reason(&self) -> &'static str {
        self.done.as_ref().map_or("stop", |d| d.finish.reason)
    }

    pub fn completion_tokens(&self) -> usize {
        self.done.as_ref().map_or(0, |d| d.finish.completion_tokens)
    }

    /// Prompt tokens the prefix cache supplied to this choice.
    pub fn cached_tokens(&self) -> usize {
        self.done
            .as_ref()
            .and_then(|d| d.metrics.as_ref())
            .map_or(0, |m| m.cached_prompt_tokens)
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.done.as_ref().map_or(0, |d| d.finish.reasoning_tokens)
    }

    /// Formal exactness certificate recorded by the engine for this choice.
    pub fn exactness(&self) -> Option<&crate::contracts::ExactnessCertificate> {
        self.done
            .as_ref()
            .and_then(|d| d.metrics.as_ref())
            .map(|m| &m.exactness)
    }
}

impl From<Failure> for ServeError {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Timeout(secs) => ServeError::Timeout(secs),
            Failure::Engine(message) => ServeError::Internal(message),
        }
    }
}

/// Drain a single choice stream, feeding every [`Piece`] to `on_piece` and
/// returning the terminal [`ChoiceDone`].
pub(crate) async fn drain_choice(
    events: impl Stream<Item = ChoiceEvent>,
    mut on_piece: impl FnMut(Piece),
) -> Result<ChoiceDone, ServeError> {
    futures::pin_mut!(events);
    let mut done = None;
    while let Some(event) = events.next().await {
        match event {
            ChoiceEvent::Piece(piece) => on_piece(piece),
            ChoiceEvent::PromptLogprobs(_) => {}
            ChoiceEvent::Done(d) => done = Some(d),
            ChoiceEvent::Failed(failure) => return Err(failure.into()),
        }
    }
    done.ok_or_else(|| ServeError::Internal("generation ended without a result".into()))
}

/// Drain one choice's events into its reply.
pub(crate) async fn collect(
    events: impl Stream<Item = ChoiceEvent>,
) -> Result<Collected, ServeError> {
    futures::pin_mut!(events);
    let mut reply = Collected::default();
    let mut in_flight: std::collections::HashMap<usize, (String, String)> =
        std::collections::HashMap::new();
    while let Some(event) = events.next().await {
        match event {
            ChoiceEvent::Piece(Piece::Reasoning(text)) => reply.reasoning.push_str(&text),
            ChoiceEvent::Piece(Piece::Content { text, logprobs }) => {
                reply.content.push_str(&text);
                reply.logprobs.extend(logprobs);
            }
            ChoiceEvent::Piece(Piece::ToolCall(call)) => reply.tool_calls.push(call),
            ChoiceEvent::Piece(Piece::ToolCallStart { index, name }) => {
                in_flight.insert(index, (name, String::new()));
            }
            ChoiceEvent::Piece(Piece::ToolCallArgDelta { index, delta }) => {
                if let Some((_, args)) = in_flight.get_mut(&index) {
                    args.push_str(&delta);
                }
            }
            ChoiceEvent::Piece(Piece::ToolCallEnd { index }) => {
                if let Some((name, arguments)) = in_flight.remove(&index) {
                    let arguments = if arguments.is_empty() {
                        "{}".to_string()
                    } else {
                        arguments
                    };
                    reply.tool_calls.push(ParsedCall { name, arguments });
                }
            }
            ChoiceEvent::PromptLogprobs(entries) => reply.prompt_logprobs = Some(entries),
            ChoiceEvent::Done(done) => reply.done = Some(done),
            ChoiceEvent::Failed(failure) => return Err(failure.into()),
        }
    }
    Ok(reply)
}

/// Drain every choice, concurrently, into replies in order.
pub(crate) async fn collect_all(
    streams: Vec<impl Stream<Item = ChoiceEvent> + Send + 'static>,
) -> Result<Vec<Collected>, ServeError> {
    join_all(streams.into_iter().map(collect))
        .await
        .into_iter()
        .collect()
}

/// A reply's usage, summed over its choices.
pub(crate) fn usage_of(
    prompt_tokens: usize,
    cached_tokens: usize,
    choices: impl IntoIterator<Item = (usize, usize)>,
) -> crate::types::Usage {
    let (completion, reasoning) = choices
        .into_iter()
        .fold((0, 0), |(c, r), (cc, rr)| (c + cc, r + rr));
    crate::types::Usage::new(prompt_tokens, completion, cached_tokens, reasoning)
}

/// How long a request has, from now.
pub(crate) fn deadline_after(timeout: Option<std::time::Duration>) -> Option<(Instant, u64)> {
    timeout.map(|t| (Instant::now() + t, t.as_secs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TokenEvent;
    use pmetal_data::tokenizer::testing::byte_level_bpe;

    #[tokio::test]
    async fn choice_stops_only_in_answer_and_closes_engine_channel() {
        let tokenizer = Arc::new(byte_level_bpe(
            &[],
            &["<|im_start|>", "<think>", "</think>", "<end>"],
            None,
        ));
        let control = tokenizer.inner().token_to_id("<end>").unwrap();
        let params = SamplingParams {
            seed: Some(u64::MAX),
            stop_sequences: vec!["END".into()],
            extra_stop_token_ids: vec![control],
            ..Default::default()
        };
        let (engine_params, stops) = choice_sampling(&params, 1);
        assert!(engine_params.stop_sequences.is_empty());
        assert_eq!(engine_params.extra_stop_token_ids, [control]);
        assert_eq!(engine_params.seed, Some(0));
        assert_eq!(params.stop_sequences, ["END"]);

        let prompt = tokenizer
            .encode_with_special_tokens("<|im_start|><think>")
            .unwrap();
        let assembler = Assembler::from_prompt(Arc::clone(&tokenizer), &prompt, stops, None, false);
        let ids = tokenizer
            .encode("internal END</think>answer ENDignored")
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::channel(ids.len());
        for id in ids {
            tx.try_send(TokenEvent::Token { id, logprob: None })
                .unwrap();
        }
        // Fail immediately if the assembler consumes beyond the answer stop.
        let events = run_choice(
            rx,
            assembler,
            deadline_after(Some(std::time::Duration::from_secs(5))),
        );
        let reply = collect(events).await.unwrap();
        assert_eq!(reply.reasoning, "internal END");
        assert_eq!(reply.content, "answer ");
        assert_eq!(reply.finish_reason(), "stop");
        assert_eq!(
            reply.done.unwrap().finish.stop_sequence.as_deref(),
            Some("END")
        );
        assert!(tx.is_closed());
    }
}
