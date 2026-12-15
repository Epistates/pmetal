//! Zero-config Prompt Lookup Decoding (PLD, Saxena 2023).
//!
//! Drafts speculative continuations by matching the trailing n-gram of the
//! current context against earlier occurrences in the prompt and generated
//! tokens, then verifies them in a single batched forward pass on the target
//! model.
//!
//! Because prompt lookup uses pure host-side token matching (zero GPU memory,
//! zero draft model weights), its per-draft cost is negligible, and on
//! retrieval, coding, summarization, or repetitive continuations it often
//! yields 1.5x–3x throughput gains with bit-identical greedy and distribution-
//! exact sampled outputs.

use std::collections::HashSet;
use std::time::Duration;

use pmetal_cache::kv_cache::{KVCache, MambaCache};
use pmetal_runtime::compat::{Array, Dtype, Exception};
use pmetal_runtime::decode::{DecodeSampler, last_token_logits, prompt_tokens_to_input};
use pmetal_runtime::inline_array::{GenerationStream, WiredLimit};

use crate::dispatcher::DynamicModel;
use crate::generation::{
    GenerationConfig, GenerationOutput, StopReason, run_cached_prefill_chunks_at,
};
use crate::speculative::{AdaptiveDraftBudget, SpeculativeDecodeMetrics};

/// Tuning parameters for [`PromptLookupDrafter`] and [`generate_pld_streaming_with`].
#[derive(Debug, Clone, Copy)]
pub struct PldConfig {
    /// Longest suffix n-gram length to match first.
    pub max_ngram: usize,
    /// Shortest suffix n-gram length to consider.
    pub min_ngram: usize,
    /// Upper bound on draft tokens proposed per verification round.
    pub max_draft_tokens: usize,
    /// Relative draft cost fed into [`AdaptiveDraftBudget`]. Host lookup is
    /// effectively free (`0.05` vs `0.4` for neural drafters).
    pub draft_cost: f32,
    /// Enable automatic prompt-time repetition gating and runtime acceptance cutoff.
    pub auto_gate: bool,
    /// Minimum prompt length before the prompt-time 3-gram repetition gate can
    /// suppress lookup on novel prompts (short prompts may repeat during decode).
    pub min_prompt_len_for_gate: usize,
    /// Minimum 3-gram repetition fraction (`0.0..=1.0`) required on long prompts
    /// when `auto_gate` is enabled.
    pub min_prompt_repetition: f32,
    /// Minimum speculative rounds before runtime break-even cutoff evaluates.
    pub warmup_rounds: usize,
    /// Minimum cumulative `accepted / drafted` ratio to keep proposing drafts
    /// after `warmup_rounds`.
    pub min_acceptance_rate: f32,
}

impl Default for PldConfig {
    fn default() -> Self {
        Self {
            max_ngram: 4,
            min_ngram: 2,
            max_draft_tokens: 6,
            draft_cost: 0.05,
            auto_gate: true,
            min_prompt_len_for_gate: 32,
            min_prompt_repetition: 0.02,
            warmup_rounds: 4,
            min_acceptance_rate: 0.15,
        }
    }
}

impl PldConfig {
    /// Construct a PLD configuration with automatic gating disabled.
    pub fn ungated(max_draft_tokens: usize) -> Self {
        Self {
            max_draft_tokens: max_draft_tokens.max(1),
            auto_gate: false,
            ..Self::default()
        }
    }
}

/// Fraction of 3-grams in `tokens` that repeat at least once (`0.0..=1.0`).
///
/// Code editing, RAG, and multi-turn agent prompts exhibit strong n-gram reuse;
/// creative writing and one-off novel prompts sit near `0.0`.
pub fn prompt_3gram_repetition_score(tokens: &[u32]) -> f32 {
    if tokens.len() < 4 {
        return 0.0;
    }
    let total = tokens.len() - 2;
    let mut seen: HashSet<[u32; 3]> = HashSet::with_capacity(total);
    let mut repeated = 0usize;
    for win in tokens.windows(3) {
        let gram = [win[0], win[1], win[2]];
        if !seen.insert(gram) {
            repeated += 1;
        }
    }
    repeated as f32 / total as f32
}

/// Decide whether PLD should stay active for `prompt` under `config`.
pub fn should_enable_pld_for_prompt(prompt: &[u32], config: &PldConfig) -> bool {
    if !config.auto_gate || prompt.len() < config.min_prompt_len_for_gate {
        return true;
    }
    prompt_3gram_repetition_score(prompt) >= config.min_prompt_repetition
}

/// Host-side n-gram prompt lookup drafter.
///
/// Finds the most recent occurrence of the trailing `n`-gram in `context`
/// (trying `n` from `max_ngram` down to `min_ngram`) and proposes up to
/// `budget` following tokens.
#[derive(Debug, Clone, Copy)]
pub struct PromptLookupDrafter {
    min_ngram: usize,
    max_ngram: usize,
}

impl PromptLookupDrafter {
    /// Create a lookup drafter over n-gram sizes `min_ngram..=max_ngram`.
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        let min_n = min_ngram.max(1);
        let max_n = max_ngram.max(min_n);
        Self {
            min_ngram: min_n,
            max_ngram: max_n,
        }
    }

    /// Propose up to `budget` draft tokens continuing from the end of `context`.
    pub fn draft(&self, context: &[u32], budget: usize) -> Vec<u32> {
        if budget == 0 || context.len() <= self.min_ngram {
            return Vec::new();
        }
        let max_n = self.max_ngram.min(context.len() - 1);
        for n in (self.min_ngram..=max_n).rev() {
            let suffix = &context[context.len() - n..];
            // Search backwards so the most recent matching context wins.
            let last_start = context.len() - n;
            for start in (0..last_start).rev() {
                if &context[start..start + n] == suffix {
                    let match_end = start + n;
                    let avail = (context.len() - match_end).min(budget);
                    if avail > 0 {
                        return context[match_end..match_end + avail].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

fn read_token_u32(token: &Array) -> Result<u32, Exception> {
    token
        .try_eval()
        .map_err(|e| Exception::custom(format!("PLD sampling: {e}")))?;
    Ok(token.item_u32())
}

fn read_tokens_u32(tokens: &Array) -> Result<Vec<u32>, Exception> {
    let tokens = tokens.as_dtype(Dtype::Uint32.as_i32());
    tokens
        .try_eval()
        .map_err(|e| Exception::custom(format!("PLD block sampling: {e}")))?;
    Ok(tokens.as_slice::<u32>().to_vec())
}

/// Generate tokens using zero-config Prompt Lookup Decoding on `model`.
///
/// Supports `Standard`, `Quantized`, and `TurboQuant` [`KVCache`] modes via
/// [`KVCache::rollback`], optional prefix cache hits (`prefix_hit_len` tokens
/// already present in `cache` / `mamba_cache`), and both greedy and sampled
/// verification through [`DecodeSampler::sample_block`].
#[allow(clippy::too_many_arguments)]
pub fn generate_pld_streaming_with<F>(
    model: &mut DynamicModel,
    cache: &mut KVCache,
    mamba_cache: Option<&mut MambaCache>,
    input_ids: &[u32],
    prefix_hit_len: usize,
    gen_config: &GenerationConfig,
    sampler: DecodeSampler,
    pld_config: &PldConfig,
    on_token: F,
) -> Result<GenerationOutput, Exception>
where
    F: FnMut(u32) -> bool,
{
    generate_pld_streaming_with_prefill_hook(
        model,
        cache,
        mamba_cache,
        input_ids,
        prefix_hit_len,
        gen_config,
        sampler,
        pld_config,
        None,
        on_token,
    )
}

/// Variant of [`generate_pld_streaming_with`] invoking `on_prefill` immediately
/// after prompt prefill completes and before decode begins.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn generate_pld_streaming_with_prefill_hook<F>(
    model: &mut DynamicModel,
    cache: &mut KVCache,
    mut mamba_cache: Option<&mut MambaCache>,
    input_ids: &[u32],
    prefix_hit_len: usize,
    gen_config: &GenerationConfig,
    mut sampler: DecodeSampler,
    pld_config: &PldConfig,
    on_prefill: Option<&mut dyn FnMut(&KVCache, Option<&MambaCache>)>,
    mut on_token: F,
) -> Result<GenerationOutput, Exception>
where
    F: FnMut(u32) -> bool,
{
    if input_ids.is_empty() {
        return Err(Exception::custom("PLD: input prompt is empty"));
    }
    if gen_config.max_new_tokens == 0 {
        return Ok(GenerationOutput::new(
            input_ids.to_vec(),
            0,
            StopReason::Length,
        ));
    }

    let _wired = WiredLimit::max();
    let _stream = GenerationStream::enter();

    // Ensure at least the final prompt token runs through the model so we get
    // logits for predicting the first generated token.
    let mut effective_hit = prefix_hit_len.min(input_ids.len());
    if effective_hit == input_ids.len() {
        if mamba_cache.is_none() && cache.rollback(1) == 1 {
            effective_hit -= 1;
        } else {
            cache.reset();
            if let Some(ref mut mc) = mamba_cache {
                mc.reset();
            }
            effective_hit = 0;
        }
    }

    let prefill_logits = run_cached_prefill_chunks_at(
        &input_ids[effective_hit..],
        effective_hit,
        gen_config.prefill_step_size,
        |chunk_input| {
            model.forward_with_hybrid_cache_last(
                chunk_input,
                None,
                Some(cache),
                mamba_cache.as_deref_mut(),
            )
        },
    )?;

    if let Some(hook) = on_prefill {
        prefill_logits.eval();
        hook(cache, mamba_cache.as_deref());
    }

    let first = read_token_u32(&sampler.sample(&last_token_logits(&prefill_logits)))?;
    let mut tokens = input_ids.to_vec();
    let prompt_len = tokens.len();

    if gen_config.is_stop_token(first) {
        return Ok(GenerationOutput {
            token_ids: tokens,
            num_generated: 0,
            stop_reason: StopReason::StopToken,
            decode_metrics: None,
            speculative_metrics: Some(SpeculativeDecodeMetrics::default()),
            load_time: Duration::ZERO,
            first_step_logits: None,
        });
    }

    tokens.push(first);
    if !on_token(first) {
        return Ok(GenerationOutput {
            token_ids: tokens,
            num_generated: 1,
            stop_reason: StopReason::Interrupted,
            decode_metrics: None,
            speculative_metrics: Some(SpeculativeDecodeMetrics::default()),
            load_time: Duration::ZERO,
            first_step_logits: None,
        });
    }

    if gen_config.max_new_tokens == 1 {
        return Ok(GenerationOutput {
            token_ids: tokens,
            num_generated: 1,
            stop_reason: StopReason::Length,
            decode_metrics: None,
            speculative_metrics: Some(SpeculativeDecodeMetrics::default()),
            load_time: Duration::ZERO,
            first_step_logits: None,
        });
    }

    let drafter = PromptLookupDrafter::new(pld_config.min_ngram, pld_config.max_ngram);
    let mut adaptive = AdaptiveDraftBudget::new(pld_config.max_draft_tokens, pld_config.draft_cost);
    let mut pld_active = should_enable_pld_for_prompt(input_ids, pld_config);
    let mut metrics = SpeculativeDecodeMetrics::default();
    let mut stop_reason = StopReason::Length;
    let mut pending = first;

    loop {
        let generated_so_far = tokens.len() - prompt_len;
        if generated_so_far >= gen_config.max_new_tokens {
            break;
        }
        let remaining = gen_config.max_new_tokens - generated_so_far;
        // One verify pass always decides at least `next` beyond `pending`.
        let depth = if pld_active {
            adaptive.next_depth(remaining.saturating_sub(1))
        } else {
            0
        };
        let drafts = if depth > 0 {
            drafter.draft(&tokens, depth)
        } else {
            Vec::new()
        };

        let mamba_snapshot = mamba_cache.as_deref().map(MambaCache::snapshot);
        let mut block = Vec::with_capacity(drafts.len() + 1);
        block.push(pending);
        block.extend_from_slice(&drafts);

        let verify_logits = model.forward_with_hybrid_cache(
            &prompt_tokens_to_input(&block),
            None,
            Some(cache),
            mamba_cache.as_deref_mut(),
        )?;
        let vocab = verify_logits.dim(-1);
        let logits_2d = verify_logits.reshape(&[block.len() as i32, vocab]);

        let mut verify_sampler = sampler.fork();
        let sampled_arr = verify_sampler.sample_block(&logits_2d);
        let sampled = read_tokens_u32(&sampled_arr)?;

        let accepted = drafts
            .iter()
            .zip(sampled.iter())
            .take_while(|(d, s)| d == s)
            .count();
        let next = sampled[accepted];
        let kept = accepted + 1;
        let rejected = block.len() - kept;

        if !drafts.is_empty() {
            metrics.record_verify_step(drafts.len(), accepted);
            adaptive.observe(drafts.len(), accepted);
            if pld_config.auto_gate
                && metrics.verify_steps >= pld_config.warmup_rounds
                && metrics.acceptance_rate() < pld_config.min_acceptance_rate
            {
                pld_active = false;
            }
        } else if depth == 0 {
            adaptive.observe(0, 0);
        }

        if rejected > 0 {
            if let (Some(snap), Some(mc)) = (mamba_snapshot, mamba_cache.as_deref_mut()) {
                for (layer_idx, entry_snap) in snap.iter().enumerate() {
                    if let Some(entry) = mc.get_mut(layer_idx) {
                        entry.restore(entry_snap);
                    }
                }
                let removed = cache.rollback(block.len());
                if removed != block.len() {
                    return Err(Exception::custom(format!(
                        "PLD hybrid rollback expected {} tokens, got {removed}",
                        block.len()
                    )));
                }
                let _ = model.forward_with_hybrid_cache_last(
                    &prompt_tokens_to_input(&block[..kept]),
                    None,
                    Some(cache),
                    Some(mc),
                )?;
            } else {
                let removed = cache.rollback(rejected);
                if removed != rejected {
                    return Err(Exception::custom(format!(
                        "PLD rollback expected {rejected} tokens, got {removed}"
                    )));
                }
            }
        }

        // Advance the live sampler across every verified position kept.
        sampler.commit(&sampled[..=accepted]);

        let mut finished = false;
        for &tok in &drafts[..accepted] {
            if gen_config.is_stop_token(tok) {
                stop_reason = StopReason::StopToken;
                finished = true;
                break;
            }
            tokens.push(tok);
            metrics.emitted_draft_tokens += 1;
            if !on_token(tok) {
                stop_reason = StopReason::Interrupted;
                finished = true;
                break;
            }
            if tokens.len() - prompt_len >= gen_config.max_new_tokens {
                stop_reason = StopReason::Length;
                finished = true;
                break;
            }
        }
        if finished {
            break;
        }

        if gen_config.is_stop_token(next) {
            stop_reason = StopReason::StopToken;
            break;
        }
        if !drafts.is_empty() {
            if accepted == drafts.len() {
                metrics.bonus_tokens += 1;
            } else {
                metrics.correction_tokens += 1;
            }
        }
        tokens.push(next);
        if !on_token(next) {
            stop_reason = StopReason::Interrupted;
            break;
        }
        pending = next;
    }

    Ok(GenerationOutput {
        num_generated: tokens.len() - prompt_len,
        token_ids: tokens,
        stop_reason,
        decode_metrics: None,
        speculative_metrics: Some(metrics),
        load_time: Duration::ZERO,
        first_step_logits: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::llama::{LlamaConfig, LlamaForCausalLM};
    use crate::generation::generate_cached_async_streaming;
    use pmetal_cache::kv_cache::CacheMode;
    use serial_test::serial;

    fn tiny_llama() -> DynamicModel {
        DynamicModel::Llama(
            LlamaForCausalLM::new(LlamaConfig {
                vocab_size: 64,
                hidden_size: 32,
                intermediate_size: 64,
                num_hidden_layers: 2,
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                head_dim: Some(16),
                max_position_embeddings: 256,
                ..Default::default()
            })
            .unwrap(),
        )
    }

    #[test]
    fn prompt_lookup_drafter_prefers_longest_and_most_recent_ngram() {
        let drafter = PromptLookupDrafter::new(2, 4);
        // "10 20 30" appears twice with different continuations (1 -> 2 -> 3 vs 7 -> 8 -> 9);
        // most recent occurrence [10, 20, 30] -> [7, 8, 9] must win.
        let ctx = vec![10, 20, 30, 1, 2, 3, 5, 10, 20, 30, 7, 8, 9, 10, 20, 30];
        assert_eq!(drafter.draft(&ctx, 3), vec![7, 8, 9]);
        assert_eq!(drafter.draft(&ctx, 2), vec![7, 8]);
        assert!(drafter.draft(&ctx, 0).is_empty());
        assert!(drafter.draft(&[1, 2, 3, 4], 4).is_empty());
    }

    #[test]
    #[serial]
    fn pld_matches_plain_greedy_across_standard_and_quantized_caches() {
        let mut model = tiny_llama();
        let prompt = vec![1u32, 2, 3, 4, 5, 1, 2, 3, 4];
        let mut cfg = GenerationConfig::greedy(16);
        cfg.prefill_step_size = 0;

        let mut plain_cache = model.create_cache(64);
        let mut plain_tokens = Vec::new();
        let plain_out = generate_cached_async_streaming(
            |input, cache| model.forward_with_hybrid_cache_last(input, None, Some(cache), None),
            &prompt,
            cfg.clone(),
            &mut plain_cache,
            |tok| {
                plain_tokens.push(tok);
                true
            },
        )
        .unwrap();

        for mode in [
            CacheMode::Standard,
            CacheMode::Quantized {
                bits: 8,
                group_size: 16,
            },
        ] {
            let mut pld_cache = model.create_cache_with_mode(64, mode);
            let mut pld_tokens = Vec::new();
            let sampler = cfg.sampler(&prompt);
            let pld_out = generate_pld_streaming_with(
                &mut model,
                &mut pld_cache,
                None,
                &prompt,
                0,
                &cfg,
                sampler,
                &PldConfig::default(),
                |tok| {
                    pld_tokens.push(tok);
                    true
                },
            )
            .unwrap();
            assert_eq!(pld_tokens, plain_tokens, "mode={mode:?}");
            assert_eq!(pld_out.token_ids, plain_out.token_ids, "mode={mode:?}");
        }
    }

    #[test]
    #[serial]
    fn pld_supports_non_zero_prefix_cache_hit() {
        let mut model = tiny_llama();
        let prompt = vec![3u32, 7, 11, 13, 17, 19, 23];
        let mut cfg = GenerationConfig::greedy(8);
        cfg.prefill_step_size = 0;

        let mut ref_cache = model.create_cache(64);
        let mut ref_tokens = Vec::new();
        let ref_out = generate_cached_async_streaming(
            |input, cache| model.forward_with_hybrid_cache_last(input, None, Some(cache), None),
            &prompt,
            cfg.clone(),
            &mut ref_cache,
            |tok| {
                ref_tokens.push(tok);
                true
            },
        )
        .unwrap();
        assert_eq!(ref_out.token_ids[prompt.len()..], ref_tokens[..]);

        // Pre-populate KV cache with the first 4 tokens, then run PLD from offset 4.
        let mut hit_cache = model.create_cache(64);
        let prefix_arr = prompt_tokens_to_input(&prompt[..4]);
        let prefill_logits = model
            .forward_with_hybrid_cache_last(&prefix_arr, None, Some(&mut hit_cache), None)
            .unwrap();
        assert_eq!(prefill_logits.dim(0), 1);

        let mut pld_tokens = Vec::new();
        let sampler = cfg.sampler(&prompt);
        let pld_out = generate_pld_streaming_with(
            &mut model,
            &mut hit_cache,
            None,
            &prompt,
            4,
            &cfg,
            sampler,
            &PldConfig::default(),
            |tok| {
                pld_tokens.push(tok);
                true
            },
        )
        .unwrap();

        assert_eq!(pld_tokens, ref_tokens);
        assert_eq!(pld_out.token_ids, ref_out.token_ids);
        assert_eq!(pld_out.num_generated, ref_out.num_generated);
    }

    #[test]
    fn pld_3gram_gate_separates_repetitive_and_novel_prompts() {
        let novel: Vec<u32> = (0..64).collect();
        assert_eq!(prompt_3gram_repetition_score(&novel), 0.0);
        let cfg = PldConfig::default();
        assert!(!should_enable_pld_for_prompt(&novel, &cfg));

        let mut repetitive = Vec::with_capacity(64);
        for _ in 0..8 {
            repetitive.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        }
        assert!(prompt_3gram_repetition_score(&repetitive) > 0.7);
        assert!(should_enable_pld_for_prompt(&repetitive, &cfg));

        // Short novel prompts stay enabled to allow self-repetition during decode.
        assert!(should_enable_pld_for_prompt(&novel[..16], &cfg));
        // Ungated config always enables PLD.
        assert!(should_enable_pld_for_prompt(&novel, &PldConfig::ungated(6)));
    }
}
