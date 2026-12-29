//! Hard reasoning token budget enforcement (`</think>` / `[/THINK]` / `<channel|>`).
//!
//! Shared across `pmetal-serve` and `pmetal` (`--thinking-budget`).

use pmetal_data::Tokenizer;
use pmetal_data::stream_format::ReasoningSplitter;
use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::decode::LogitsProcessor;

/// Configured reasoning token budget for a single request.
#[derive(Debug, Clone)]
pub struct ThinkingBudget {
    splitter: ReasoningSplitter,
    close_tokens: Vec<u32>,
    think_close: Option<u32>,
    magistral_close: Option<u32>,
    gemma_close: Option<u32>,
    harmony_end: Option<u32>,
    think_open: Option<(u32, u32)>,
    budget_tokens: usize,
    entered_reasoning: bool,
}

impl ThinkingBudget {
    /// Create a thinking-budget enforcer for `prompt`, stopping reasoning once
    /// `budget_tokens` reasoning tokens have been emitted.
    pub fn new(tokenizer: &Tokenizer, prompt: &[u32], budget_tokens: usize) -> Self {
        let mut splitter = ReasoningSplitter::new(tokenizer);
        splitter.prime(prompt);
        let id = |name: &str| tokenizer.inner().token_to_id(name);
        let think_close = id("</think>");
        let magistral_close = id("[/THINK]");
        let gemma_close = id("<channel|>");
        let harmony_end = id("<|channel|>").and_then(|_| id("<|end|>"));
        let close_tokens: Vec<u32> = [
            splitter.recipient_message_end(),
            think_close,
            magistral_close,
            gemma_close,
            harmony_end,
        ]
        .into_iter()
        .flatten()
        .collect();
        let entered_reasoning = splitter.in_reasoning();
        let think_open = match (id("<think>"), id("[THINK]")) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };
        Self {
            splitter,
            close_tokens,
            think_close,
            magistral_close,
            gemma_close,
            harmony_end,
            think_open,
            budget_tokens,
            entered_reasoning,
        }
    }

    /// Build a fresh [`LogitsProcessor`] for one generation stream.
    pub fn processor(&self) -> Box<dyn LogitsProcessor> {
        Box::new(ThinkingBudgetProcessor {
            splitter: self.splitter.clone(),
            close_tokens: self.close_tokens.clone(),
            think_close: self.think_close,
            magistral_close: self.magistral_close,
            gemma_close: self.gemma_close,
            harmony_end: self.harmony_end,
            think_open: self.think_open,
            budget_tokens: self.budget_tokens,
            reasoning_tokens: 0,
            entered_reasoning: self.entered_reasoning,
            done: false,
            active_close: None,
            mask_buf: Vec::new(),
        })
    }
}

struct ThinkingBudgetProcessor {
    splitter: ReasoningSplitter,
    close_tokens: Vec<u32>,
    think_close: Option<u32>,
    magistral_close: Option<u32>,
    gemma_close: Option<u32>,
    harmony_end: Option<u32>,
    think_open: Option<(u32, u32)>,
    budget_tokens: usize,
    reasoning_tokens: usize,
    entered_reasoning: bool,
    done: bool,
    active_close: Option<u32>,
    mask_buf: Vec<f32>,
}

impl LogitsProcessor for ThinkingBudgetProcessor {
    fn process(&mut self, logits_2d: &InlineArray) -> InlineArray {
        if self.done || !self.splitter.in_reasoning() || self.reasoning_tokens < self.budget_tokens
        {
            return logits_2d.clone();
        }
        let logits = logits_2d.as_dtype(Dtype::Float32.as_i32());
        let width = logits.dim(-1).max(0) as usize;
        let forced: Vec<u32> = match self.active_close {
            Some(tok) if (tok as usize) < width => vec![tok],
            _ => self
                .close_tokens
                .iter()
                .copied()
                .filter(|&tok| (tok as usize) < width)
                .collect(),
        };
        if forced.is_empty() {
            return logits;
        }
        if self.mask_buf.len() != width {
            self.mask_buf.resize(width, f32::NEG_INFINITY);
        } else {
            self.mask_buf.fill(f32::NEG_INFINITY);
        }
        for tok in forced {
            self.mask_buf[tok as usize] = 0.0;
        }
        logits.add(&InlineArray::from_f32_slice(
            &self.mask_buf,
            &[1, width as i32],
        ))
    }

    fn accept(&mut self, token: u32) {
        if self.done {
            return;
        }
        let was_in = self.splitter.in_reasoning();
        let route = self.splitter.route(token);
        if !was_in && self.splitter.in_reasoning() {
            self.entered_reasoning = true;
            // Disambiguate close marker when a vocab has multiple styles.
            if let Some((qwen, mag)) = self.think_open {
                self.active_close = if token == qwen {
                    self.think_close
                } else if token == mag {
                    self.magistral_close
                } else {
                    self.active_close
                };
            } else if self.close_tokens.len() == 1 {
                self.active_close = self.close_tokens.first().copied();
            } else if self.gemma_close.is_some() {
                self.active_close = self.gemma_close.or(self.think_close);
            } else if self.harmony_end.is_some() {
                self.active_close = self.harmony_end.or(self.think_close);
            }
        }
        match route {
            pmetal_data::stream_format::Route::Reasoning => {
                self.entered_reasoning = true;
                self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
            }
            pmetal_data::stream_format::Route::Answer
            | pmetal_data::stream_format::Route::Markup => {
                if self.entered_reasoning
                    && !self.splitter.in_reasoning()
                    && self.splitter.recipient_message_end().is_none()
                {
                    self.done = true;
                }
            }
        }
    }

    fn needs_host_tokens(&self) -> bool {
        !self.done
    }

    fn fork(&self) -> Box<dyn LogitsProcessor> {
        Box::new(Self {
            splitter: self.splitter.clone(),
            close_tokens: self.close_tokens.clone(),
            think_close: self.think_close,
            magistral_close: self.magistral_close,
            gemma_close: self.gemma_close,
            harmony_end: self.harmony_end,
            think_open: self.think_open,
            budget_tokens: self.budget_tokens,
            reasoning_tokens: self.reasoning_tokens,
            entered_reasoning: self.entered_reasoning,
            done: self.done,
            active_close: self.active_close,
            mask_buf: Vec::new(),
        })
    }
}
