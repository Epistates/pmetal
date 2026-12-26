//! Sampling completions from a policy being trained: the one rollout RL and
//! on-policy distillation share, plus multi-turn agentic/tool RLVR rollouts.
//!
//! Single-turn completions of a prompt are decoded together as one batch with
//! the prompt prefilled once (see [`BatchedRlGenerator`]), on the model's KV
//! cache (FP16, affine quantized, or TurboQuant 2–4 bit), through the runtime's
//! one decode sampler.
//!
//! Multi-turn agentic rollouts ([`sample_multiturn_trajectories`]) reuse the
//! same KV cache across assistant turns and tool/environment observations
//! ([`RolloutEnvironment`]), incrementally prefilling only new observation
//! tokens and recording an exact per-token `loss_mask` (`true` for assistant
//! tokens, `false` for environment observations) so GRPO policy gradients never
//! reinforce tool outputs.

use pmetal_cache::kv_cache::{CacheMode, KVCache, MambaCache, TurboQuantConfig};
use pmetal_lora::TrainableModel;
use pmetal_models::generation::{GenerationConfig, run_cached_prefill_chunks_at};
use pmetal_models::rl_generation::{BatchedGenerationOutput, BatchedRlConfig, BatchedRlGenerator};
use pmetal_runtime::compat::{Array, Exception, ops};
use pmetal_runtime::decode::DecodeSampler;

/// Parse a user-facing rollout KV cache mode name into a [`CacheMode`].
///
/// Supported values (case-insensitive, `-` and `_` normalized):
/// - `"fp16"` / `"standard"` / `"none"`: standard full-precision cache (`Ok(None)`)
/// - `"q8"`, `"q4"`, `"q2"`: affine quantized KV cache (`group_size = 64`)
/// - `"tq4"` / `"turboquant4"`: uniform 4-bit TurboQuant K/V cache
/// - `"tq3.5"` / `"tq3_5"` / `"turboquant3.5"`: mixed 3.5-bit TurboQuant preset
/// - `"tq2.5"` / `"tq2_5"` / `"turboquant2.5"`: mixed 2.5-bit TurboQuant preset
/// - `"tq2"` / `"turboquant2"`: uniform 2-bit TurboQuant K/V cache
pub fn parse_kv_cache_mode(spec: &str, head_dim: usize) -> Result<Option<CacheMode>, String> {
    let norm = spec.trim().to_ascii_lowercase().replace('-', "_");
    let dim = head_dim.max(8);
    match norm.as_str() {
        "" | "auto" | "fp16" | "standard" | "none" => Ok(None),
        "q8" => Ok(Some(CacheMode::Quantized {
            bits: 8,
            group_size: 64,
        })),
        "q4" => Ok(Some(CacheMode::Quantized {
            bits: 4,
            group_size: 64,
        })),
        "q2" => Ok(Some(CacheMode::Quantized {
            bits: 2,
            group_size: 64,
        })),
        "tq4" | "turboquant4" | "turboquant_4" => Ok(Some(CacheMode::TurboQuant {
            config: TurboQuantConfig::uniform(4, 4),
        })),
        "tq3.5" | "tq3_5" | "turboquant3.5" | "turboquant_3_5" => Ok(Some(CacheMode::TurboQuant {
            config: TurboQuantConfig::preset_q3_5(dim),
        })),
        "tq2.5" | "tq2_5" | "turboquant2.5" | "turboquant_2_5" => Ok(Some(CacheMode::TurboQuant {
            config: TurboQuantConfig::preset_q2_5(dim),
        })),
        "tq2" | "turboquant2" | "turboquant_2" => Ok(Some(CacheMode::TurboQuant {
            config: TurboQuantConfig::uniform(2, 2),
        })),
        other => Err(format!(
            "unknown rollout KV cache mode '{other}': expected one of \
             fp16, q8, q4, q2, tq4, tq3.5, tq2.5, tq2"
        )),
    }
}

/// How to sample completions.
#[derive(Debug, Clone)]
pub struct RolloutConfig {
    /// Completions per prompt, decoded as one batch.
    pub num_generations: usize,
    /// Longest completion, in tokens.
    pub max_new_tokens: usize,
    /// Sampling temperature (greater than 0).
    pub temperature: f32,
    /// Top-p; 1 disables it.
    pub top_p: f32,
    /// Top-k; 0 disables it.
    pub top_k: usize,
    /// Min-p; 0 disables it.
    pub min_p: f32,
    /// Tokens that end a completion (and stay in it).
    pub stop_tokens: Vec<u32>,
    /// Seed of this rollout's random stream.
    pub seed: Option<u64>,
    /// The KV cache's length: the prompt and the completion.
    pub max_len: usize,
    /// Quantize the KV cache to this many bits (2, 4 or 8).
    /// Superseded by `kv_cache_mode` when both are set.
    pub kv_cache_bits: Option<u8>,
    /// Explicit KV cache mode (e.g. `CacheMode::TurboQuant` or `CacheMode::Quantized`).
    /// Takes precedence over `kv_cache_bits` when `Some`.
    pub kv_cache_mode: Option<CacheMode>,
}

impl RolloutConfig {
    fn resolve_cache<M: TrainableModel>(&self, model: &M) -> Result<KVCache, Exception> {
        let cache = if let Some(mode) = self.kv_cache_mode {
            model.create_cache_with_mode(self.max_len, mode)
        } else if let Some(bits) = self.kv_cache_bits {
            let mode = CacheMode::Quantized {
                bits,
                group_size: 64,
            };
            model.create_cache_with_mode(self.max_len, mode)
        } else {
            model.create_cache(self.max_len)
        };
        cache.ok_or_else(|| Exception::custom("Model does not support KV cache"))
    }
}

/// Sample `config.num_generations` completions of `prompt` from `model`.
pub fn sample_completions<M: TrainableModel>(
    model: &mut M,
    prompt: &[u32],
    config: &RolloutConfig,
) -> Result<BatchedGenerationOutput, Exception> {
    let rl_config = BatchedRlConfig {
        num_generations: config.num_generations,
        max_new_tokens: config.max_new_tokens,
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: config.top_k,
        stop_tokens: config.stop_tokens.clone(),
        seed: config.seed,
        use_prefix_cache: true,
        min_p: config.min_p,
    };

    let cache = config.resolve_cache(model)?;
    let kv_config = cache.config();

    let mut generator = BatchedRlGenerator::new(rl_config, kv_config.clone());
    let state = model.rollout_state();
    generator.generate_with_state(
        |input, cache, state| {
            model
                .rollout_step(input, cache, state)
                .map_err(|e| Exception::custom(e.to_string()))
        },
        prompt,
        state,
    )
}

/// Outcome of one environment / tool execution step in a multi-turn RLVR rollout.
#[derive(Debug, Clone, PartialEq)]
pub enum EnvStep {
    /// Feed these tokenized observation / tool-output tokens back into the
    /// model and continue generating the next assistant turn. Observation tokens
    /// are masked out (`false`) in [`MultiTurnTrajectory::loss_mask`].
    Continue { observation_tokens: Vec<u32> },
    /// The episode ended with this terminal reward.
    Done { reward: f64 },
}

/// Interactive tool or verifier environment for multi-turn agentic RLVR.
pub trait RolloutEnvironment {
    /// Reset environment state for trajectory `trajectory_index` (0..`num_generations`).
    fn reset(&mut self, _trajectory_index: usize) -> Result<(), Exception> {
        Ok(())
    }

    /// Process one assistant turn (`assistant_tokens`, including its trailing
    /// stop token when emitted) and return either observation tokens or a
    /// terminal reward.
    fn step(&mut self, turn: usize, assistant_tokens: &[u32]) -> Result<EnvStep, Exception>;

    /// Reward assigned when a trajectory reaches `max_turns` or the total token
    /// budget without returning [`EnvStep::Done`]. Defaults to `0.0`.
    fn truncated_reward(&mut self, _turns: usize) -> f64 {
        0.0
    }
}

/// Configuration for multi-turn agentic RLVR rollouts.
#[derive(Debug, Clone)]
pub struct MultiTurnConfig {
    /// Underlying sampling and KV cache configuration (`max_new_tokens` acts as
    /// the total completion token budget across all turns + observations).
    pub rollout: RolloutConfig,
    /// Maximum assistant turns per trajectory (must be >= 1).
    pub max_turns: usize,
    /// Maximum assistant tokens generated in a single turn.
    pub max_tokens_per_turn: usize,
}

/// One multi-turn trajectory sampled against a [`RolloutEnvironment`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTurnTrajectory {
    /// Initial prompt token IDs.
    pub prompt_ids: Vec<u32>,
    /// All post-prompt token IDs (interleaved assistant turns and environment
    /// observations).
    pub completion_ids: Vec<u32>,
    /// Per-token training mask aligned 1:1 with `completion_ids`: `true` for
    /// policy-generated assistant tokens, `false` for environment observations.
    pub loss_mask: Vec<bool>,
    /// Terminal or truncated episode reward.
    pub reward: f64,
    /// Number of assistant turns executed.
    pub turns: usize,
    /// `true` if the trajectory ended by hitting `max_turns` or the total token
    /// budget rather than [`EnvStep::Done`].
    pub stopped_by_length: bool,
}

/// Sample `config.rollout.num_generations` multi-turn trajectories against
/// `env`, reusing a single KV cache across turns so prompt and earlier turns
/// are never re-prefilled.
///
/// Works seamlessly with FP16, affine quantized, and TurboQuant KV caches.
pub fn sample_multiturn_trajectories<M: TrainableModel, E: RolloutEnvironment>(
    model: &mut M,
    prompt: &[u32],
    env: &mut E,
    config: &MultiTurnConfig,
) -> Result<Vec<MultiTurnTrajectory>, Exception> {
    let prefill_cache = config.rollout.resolve_cache(model)?;
    let state = model.rollout_state();
    sample_multiturn_with_state(
        |input, cache, state| {
            model
                .rollout_step(input, cache, state)
                .map_err(|e| Exception::custom(e.to_string()))
        },
        prefill_cache,
        state,
        prompt,
        env,
        config,
    )
}

/// Core multi-turn rollout engine parameterized over `forward_fn` and an initial
/// empty [`KVCache`] (kept public for custom engines and deterministic tests).
pub fn sample_multiturn_with_forward<F, E>(
    mut forward_fn: F,
    prefilled: KVCache,
    prompt: &[u32],
    env: &mut E,
    config: &MultiTurnConfig,
) -> Result<Vec<MultiTurnTrajectory>, Exception>
where
    F: FnMut(&Array, &mut KVCache) -> Result<Array, Exception>,
    E: RolloutEnvironment,
{
    sample_multiturn_with_state(
        |input, kv, _| forward_fn(input, kv),
        prefilled,
        None,
        prompt,
        env,
        config,
    )
}

fn sample_multiturn_with_state<F, E>(
    mut forward_fn: F,
    mut prefilled: KVCache,
    mut state: Option<MambaCache>,
    prompt: &[u32],
    env: &mut E,
    config: &MultiTurnConfig,
) -> Result<Vec<MultiTurnTrajectory>, Exception>
where
    F: FnMut(&Array, &mut KVCache, Option<&mut MambaCache>) -> Result<Array, Exception>,
    E: RolloutEnvironment,
{
    if prompt.is_empty() {
        return Err(Exception::custom("cannot roll out from an empty prompt"));
    }
    if config.rollout.num_generations == 0 {
        return Err(Exception::custom("num_generations must be > 0"));
    }
    if config.max_turns == 0 {
        return Err(Exception::custom("max_turns must be > 0"));
    }

    let generation = GenerationConfig::builder()
        .max_new_tokens(config.max_tokens_per_turn)
        .temperature(config.rollout.temperature)
        .top_k(config.rollout.top_k)
        .top_p(config.rollout.top_p)
        .min_p(config.rollout.min_p)
        .repetition_penalty(1.0)
        .frequency_penalty(0.0)
        .presence_penalty(0.0)
        .stop_tokens(config.rollout.stop_tokens.clone())
        .seed_opt(config.rollout.seed)
        .logit_bias(Vec::new())
        .do_sample(config.rollout.temperature > 0.0)
        .prefill_step_size(2048)
        .build();

    // Prefill the shared prompt ONCE into `prefilled` and fork per trajectory.
    let prompt_logits =
        run_cached_prefill_chunks_at(prompt, 0, generation.prefill_step_size, |chunk| {
            forward_fn(chunk, &mut prefilled, state.as_mut())
        })?;
    let initial_last_logits = ops::select_axis(&prompt_logits, prompt_logits.dim(1) - 1, 1);

    let total_budget = config.rollout.max_new_tokens;
    let mut trajectories = Vec::with_capacity(config.rollout.num_generations);

    for traj_idx in 0..config.rollout.num_generations {
        env.reset(traj_idx)?;
        let mut cache = prefilled.fork();
        let mut state = state.clone();
        let mut last_logits = initial_last_logits.clone();

        let mut params = generation.sampling_params();
        if let Some(base_seed) = params.seed {
            params.seed =
                Some(base_seed.wrapping_add((traj_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        }
        let mut sampler = DecodeSampler::new(params, prompt);

        let mut completion_ids = Vec::new();
        let mut loss_mask = Vec::new();
        let mut turns = 0usize;
        let mut final_reward: Option<f64> = None;

        for turn in 0..config.max_turns {
            let remaining = total_budget.saturating_sub(completion_ids.len());
            if remaining == 0 {
                break;
            }
            let turn_budget = config.max_tokens_per_turn.min(remaining);
            let mut turn_tokens = Vec::with_capacity(turn_budget);

            let mut token_arr = sampler.sample(&last_logits);
            for step in 0..turn_budget {
                token_arr.eval();
                pmetal_runtime::check_unobserved_error()
                    .map_err(|e| Exception::custom(format!("multiturn sampling: {e}")))?;
                let token = token_arr.as_slice::<u32>()[0];
                turn_tokens.push(token);

                let hit_stop = generation.is_stop_token(token);
                let is_last_step = step + 1 == turn_budget;
                if hit_stop || is_last_step {
                    // Commit the final emitted token into the KV cache so a
                    // subsequent observation turn sees the full assistant turn.
                    let input = Array::from_slice(&[token as i32], &[1, 1]);
                    let logits = forward_fn(&input, &mut cache, state.as_mut())?;
                    last_logits = ops::select_axis(&logits, 0, 1);
                    break;
                }

                let input = Array::from_slice(&[token as i32], &[1, 1]);
                let logits = forward_fn(&input, &mut cache, state.as_mut())?;
                last_logits = ops::select_axis(&logits, 0, 1);
                token_arr = sampler.sample(&last_logits);
            }

            completion_ids.extend_from_slice(&turn_tokens);
            loss_mask.extend(std::iter::repeat_n(true, turn_tokens.len()));
            turns = turn + 1;

            match env.step(turn, &turn_tokens)? {
                EnvStep::Done { reward } => {
                    final_reward = Some(reward);
                    break;
                }
                EnvStep::Continue { observation_tokens } => {
                    if observation_tokens.is_empty() {
                        continue;
                    }
                    let obs_remaining = total_budget.saturating_sub(completion_ids.len());
                    if obs_remaining == 0 {
                        break;
                    }
                    let obs_slice =
                        &observation_tokens[..observation_tokens.len().min(obs_remaining)];
                    completion_ids.extend_from_slice(obs_slice);
                    loss_mask.extend(std::iter::repeat_n(false, obs_slice.len()));

                    // Incrementally prefill ONLY the observation tokens into the
                    // live KV cache — never re-prefilling prompt or prior turns.
                    let pos = prompt.len() + completion_ids.len() - obs_slice.len();
                    let obs_logits = run_cached_prefill_chunks_at(
                        obs_slice,
                        pos,
                        generation.prefill_step_size,
                        |chunk| forward_fn(chunk, &mut cache, state.as_mut()),
                    )?;
                    last_logits = ops::select_axis(&obs_logits, obs_logits.dim(1) - 1, 1);
                }
            }
        }

        let (reward, stopped_by_length) = match final_reward {
            Some(r) => (r, false),
            None => (env.truncated_reward(turns), true),
        };

        trajectories.push(MultiTurnTrajectory {
            prompt_ids: prompt.to_vec(),
            completion_ids,
            loss_mask,
            reward,
            turns,
            stopped_by_length,
        });
    }

    Ok(trajectories)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_cache::kv_cache::KVCacheConfig;

    #[test]
    fn parse_kv_cache_mode_variants() {
        assert!(parse_kv_cache_mode("fp16", 128).unwrap().is_none());
        assert!(parse_kv_cache_mode("auto", 128).unwrap().is_none());
        assert!(matches!(
            parse_kv_cache_mode("q4", 128).unwrap(),
            Some(CacheMode::Quantized {
                bits: 4,
                group_size: 64
            })
        ));
        assert!(matches!(
            parse_kv_cache_mode("tq4", 128).unwrap(),
            Some(CacheMode::TurboQuant { .. })
        ));
        assert!(matches!(
            parse_kv_cache_mode("tq2.5", 128).unwrap(),
            Some(CacheMode::TurboQuant { .. })
        ));
        assert!(matches!(
            parse_kv_cache_mode("tq3.5", 128).unwrap(),
            Some(CacheMode::TurboQuant { .. })
        ));
        assert!(parse_kv_cache_mode("bogus", 128).is_err());
    }

    /// Counting stub model: predicts `(token + 1) % 16` with logit 30.0.
    fn counting_model(input: &Array, cache: &mut KVCache) -> Result<Array, Exception> {
        const VOCAB: usize = 16;
        input.eval();
        let (rows, len) = (input.dim(0) as usize, input.dim(1) as usize);
        let ids: Vec<i32> = input.as_slice::<i32>().to_vec();
        let kv = Array::zeros_f32(&[rows as i32, 4, len as i32, 64]);
        for layer in 0..2 {
            cache.update_and_fetch(layer, &kv, &kv)?;
        }
        let mut logits = vec![0.0f32; ids.len() * VOCAB];
        for (pos, &id) in ids.iter().enumerate() {
            logits[pos * VOCAB + (id as usize + 1) % VOCAB] = 30.0;
        }
        Ok(Array::from_slice(
            &logits,
            &[rows as i32, len as i32, VOCAB as i32],
        ))
    }

    struct TwoTurnToolEnv {
        resets: usize,
    }

    impl RolloutEnvironment for TwoTurnToolEnv {
        fn reset(&mut self, _trajectory_index: usize) -> Result<(), Exception> {
            self.resets += 1;
            Ok(())
        }

        fn step(&mut self, turn: usize, _assistant_tokens: &[u32]) -> Result<EnvStep, Exception> {
            if turn == 0 {
                // Inject 2 observation tokens [10, 11] — next assistant turn
                // should continue from 11 -> 12, 13, ...
                Ok(EnvStep::Continue {
                    observation_tokens: vec![10, 11],
                })
            } else {
                Ok(EnvStep::Done { reward: 1.0 })
            }
        }
    }

    #[test]
    fn multiturn_rollout_reuses_kv_cache_and_masks_observations() {
        for mode in [
            CacheMode::Standard,
            CacheMode::TurboQuant {
                config: TurboQuantConfig::uniform(4, 4),
            },
        ] {
            let kv_cfg = KVCacheConfig::new(2, 128, 4, 64).with_mode(mode);
            let cache = KVCache::new(kv_cfg.clone());
            let mut env = TwoTurnToolEnv { resets: 0 };
            let config = MultiTurnConfig {
                rollout: RolloutConfig {
                    num_generations: 2,
                    max_new_tokens: 32,
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.0,
                    stop_tokens: vec![6, 13],
                    seed: Some(7),
                    max_len: 128,
                    kv_cache_bits: None,
                    kv_cache_mode: None,
                },
                max_turns: 4,
                max_tokens_per_turn: 8,
            };

            let chunk_lens = std::cell::RefCell::new(Vec::new());
            let run = |input: &Array, c: &mut KVCache| {
                if input.dim(1) > 1 {
                    chunk_lens.borrow_mut().push(input.dim(1));
                }
                counting_model(input, c)
            };

            let trajs =
                sample_multiturn_with_forward(&run, cache, &[2, 3, 4], &mut env, &config).unwrap();
            assert_eq!(env.resets, 2);
            assert_eq!(trajs.len(), 2);

            // Prompt [2,3,4] prefilled ONCE (len=3), then each of 2 trajectories
            // prefills ONLY its 2 observation tokens [10,11] (len=2).
            assert_eq!(*chunk_lens.borrow(), vec![3, 2, 2]);

            // Each trajectory must start with exactly the prompt's state.
            // Subsequent tool and policy tokens advance the same trajectory.
            let mut staged = Vec::new();
            let hybrid = sample_multiturn_with_state(
                |input, kv, state| {
                    let entry = state.unwrap().get_mut(0).unwrap();
                    let seen = entry.ssm_state.as_ref().map_or(0, |x| x.dim(1));
                    staged.push(seen);
                    let n = seen + input.dim(1);
                    entry.ssm_state = Some(Array::from_slice(&vec![0f32; n as usize], &[1, n]));
                    counting_model(input, kv)
                },
                KVCache::new(kv_cfg),
                Some(MambaCache::new(1)),
                &[2, 3, 4],
                &mut env,
                &config,
            )
            .unwrap();
            assert_eq!(hybrid.len(), 2);
            assert_eq!(staged[0], 0);
            let halfway = staged.len().div_ceil(2);
            assert_eq!(staged[1], 3);
            assert_eq!(&staged[1..halfway], &staged[halfway..]);

            for t in &trajs {
                // Turn 0 assistant: [5, 6] (stops on 6)
                // Observation:      [10, 11] (masked false!)
                // Turn 1 assistant: [12, 13] (stops on 13)
                assert_eq!(t.prompt_ids, vec![2, 3, 4]);
                assert_eq!(t.completion_ids, vec![5, 6, 10, 11, 12, 13]);
                assert_eq!(t.loss_mask, vec![true, true, false, false, true, true]);
                assert_eq!(t.turns, 2);
                assert_eq!(t.reward, 1.0);
                assert!(!t.stopped_by_length);
            }
        }
    }
}
