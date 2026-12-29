//! Looped Qwen3.5 language model and 3-stage composition driver (`plan`, `abc`, `music`).

use std::collections::{BTreeMap, HashMap};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use pmetal_cache::speculative::SpecCapture;
use pmetal_models::architectures::qwen3_dspark::Qwen3DSparkDraftModel;
use pmetal_models::architectures::qwen3_next::{Qwen3NextConfig, Qwen3NextForCausalLM};
use pmetal_models::{Qwen3NextLoadOptions, load_qwen3_next_weights_with_options};
use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::{Array, ops};
use pmetal_runtime::native_weight::QuantParams;
use tokenizers::Tokenizer;

use crate::config::{MusicPrecision, MusicRequest, StageSampling};
use crate::contract::{
    DitCondition, MAX_CODE_NEW_TOKENS, MusicTokenizerContract, PlanMetadata,
    automatic_code_generation_budget, build_chat_prompt, code_generation_budget,
    completed_abc_prefix, cot_retry_seed, extract_cot, given_plan_prefix, parse_cot_metadata,
    prepare_user_prompt, replace_cot_duration, score_metas,
};
use crate::error::{MusicError, Result};
use crate::sampling::{MusicRng, logits_to_probs};

const LM_CONTEXT_LIMIT: usize = 24_576;
const PLAN_LIMIT: usize = 1024;
const ABC_LIMIT: usize = 8192;
const MAX_PLAN_RETRIES: usize = 5;

/// Active generation stage of the ACE-Music language model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmStage {
    /// Stage 1: YAML metadata planning (`<think>...</think>`).
    Plan,
    /// Stage 2: Editable ABC musical score (`<abc>...</abc>`).
    Abc,
    /// Stage 3: 25 Hz music semantic tokens (`<|00000|>`..`<|32767|>`).
    Music,
}

impl LmStage {
    fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Abc => "abc",
            Self::Music => "music",
        }
    }
}

/// Progress events emitted by [`AceMusicLm::run_stages`].
#[derive(Debug, Clone)]
pub enum LmStageEvent {
    /// Plan metadata parsed after `<think>...</think>` closed.
    Metadata {
        /// Parsed YAML metadata.
        metadata: PlanMetadata,
        /// Formatted DiT conditions.
        condition: Box<DitCondition>,
    },
    /// Incremental ABC score text delta.
    AbcDelta {
        /// Full ABC text decoded so far (without closing `</abc>`).
        text: String,
    },
    /// Newly committed 25 Hz semantic music codes (`0..32768`).
    MusicTokens {
        /// Newly committed semantic token codes.
        tokens: Vec<i32>,
    },
    /// Stage finished with timing and token count.
    StageEnd {
        /// Completed stage.
        stage: LmStage,
        /// Tokens generated in this stage.
        tokens: usize,
        /// Elapsed seconds.
        seconds: f64,
    },
}

/// Final output of the LM composition stages.
#[derive(Debug, Clone)]
pub struct LmStageResult {
    /// Raw `<think>...</think>` plan text.
    pub plan_text: String,
    /// Parsed YAML metadata.
    pub metadata: PlanMetadata,
    /// Conditions handed to the DiT.
    pub condition: DitCondition,
    /// Optional ABC musical score (without `<abc>` / `</abc>` wrappers).
    pub abc_score: Option<String>,
    /// Generated 25 Hz semantic music tokens (`0..32768`).
    pub music_tokens: Vec<i32>,
}

struct StageVocab {
    allowed_ids: Option<Vec<i32>>,
    allowed_arr: Option<Array>,
    index_of: HashMap<i32, i32>,
}

impl StageVocab {
    fn full() -> Self {
        Self {
            allowed_ids: None,
            allowed_arr: None,
            index_of: HashMap::new(),
        }
    }

    fn restricted(allowed_ids: Vec<i32>) -> Self {
        let index_of = allowed_ids
            .iter()
            .enumerate()
            .map(|(i, &tok)| (tok, i as i32))
            .collect();
        let allowed_arr = Some(Array::from_i32_slice(&allowed_ids));
        Self {
            allowed_ids: Some(allowed_ids),
            allowed_arr,
            index_of,
        }
    }

    fn to_target(&self, idx: i32) -> i32 {
        match &self.allowed_ids {
            Some(ids) => ids[idx as usize],
            None => idx,
        }
    }

    fn to_target_gpu(&self, idx: &Array) -> Array {
        match &self.allowed_arr {
            Some(table) => table.take_axis(idx, 0),
            None => idx.clone(),
        }
    }

    fn to_stage_idx(&self, target_id: i32) -> i32 {
        match &self.allowed_ids {
            Some(_) => self.index_of.get(&target_id).copied().unwrap_or(-1),
            None => target_id,
        }
    }
}

/// Loaded ACE-Music looped Qwen3.5 LM + optional `Qwen3DSpark` speculative drafter.
pub struct AceMusicLm {
    /// Target looped Qwen3.5 model.
    pub model: Qwen3NextForCausalLM,
    /// Optional DSpark speculative drafter with Markov head.
    pub drafter: Option<Qwen3DSparkDraftModel>,
    /// Tokenizer for the LM.
    pub tokenizer: Tokenizer,
    /// Validated `<|00000|>`..`<|32767|>` music token boundaries.
    pub contract: MusicTokenizerContract,
    /// Weight precision used to load the LM.
    pub precision: MusicPrecision,
    /// Active loop depth (`1`, `2`, or `3`).
    pub loop_depth: usize,
    /// Speculative draft tokens per round for text stages (`plan`, `abc`).
    pub draft_text_tokens: usize,
    /// Speculative draft tokens per round for the `music` stage.
    pub draft_music_tokens: usize,
}

impl AceMusicLm {
    /// Load the ACE-Music LM (`lm_dir`) and optional drafter (`drafter_dir`).
    pub fn load(
        lm_dir: &Path,
        drafter_dir: Option<&Path>,
        precision: MusicPrecision,
        loop_depth: Option<usize>,
        draft_text_tokens: usize,
        draft_music_tokens: usize,
    ) -> Result<Self> {
        let cfg_raw = std::fs::read_to_string(lm_dir.join("config.json"))?;
        let config = Qwen3NextConfig::from_config_json(&cfg_raw)?;
        let mut model = Qwen3NextForCausalLM::new(config.clone())?;
        let keep_quantized = precision != MusicPrecision::Bf16;
        load_qwen3_next_weights_with_options(
            &mut model,
            lm_dir,
            &config,
            Qwen3NextLoadOptions {
                skip_routed_experts: false,
                keep_quantized,
                ..Default::default()
            },
        )?;

        let loop_dir = lm_dir.join("loop");
        if loop_dir.join("config.json").is_file() {
            model.load_ace_loop(&loop_dir, loop_depth)?;
        }
        let active_depth = model.model.ace_loop.as_ref().map_or(2, |rt| rt.depth);

        let tokenizer = tokenizers::from_file(lm_dir.join("tokenizer.json"))
            .map_err(|e| MusicError::Tokenizer(format!("load tokenizer.json: {e}")))?;
        let contract = MusicTokenizerContract::from_tokenizer(&tokenizer)?;

        let drafter = match drafter_dir {
            Some(dir) if draft_text_tokens > 0 || draft_music_tokens > 0 => {
                let quant = keep_quantized.then(|| QuantParams {
                    bits: precision.bits(),
                    group_size: 64,
                    mode: QuantizedMode::Affine,
                });
                Some(Qwen3DSparkDraftModel::load(dir, active_depth, quant)?)
            }
            _ => None,
        };

        Ok(Self {
            model,
            drafter,
            tokenizer,
            contract,
            precision,
            loop_depth: active_depth,
            draft_text_tokens,
            draft_music_tokens,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = crate::contract::encode_ids(&self.tokenizer, text)?;
        Ok(enc.iter().map(|&id| id as i32).collect())
    }

    fn decode(&self, ids: &[i32]) -> Result<String> {
        let u32s: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.tokenizer
            .decode(&u32s, &tokenizers::DecodeOptions::keep_specials())
            .map_err(|e| MusicError::Tokenizer(format!("decode failed: {e}")))
    }

    fn select_head(&mut self, stage: LmStage) -> Result<StageVocab> {
        match stage {
            LmStage::Plan => {
                if let Some(ref mut d) = self.drafter {
                    d.set_stage_vocab(None);
                }
                self.model.set_head_block_range(
                    self.contract.first_music_id,
                    self.contract.last_music_id,
                );
                Ok(StageVocab::full())
            }
            LmStage::Abc => {
                if let Some(ref mut d) = self.drafter {
                    d.set_stage_vocab(None);
                }
                self.model.set_head_block_range(
                    self.contract.endoftext_id,
                    self.model.config.vocab_size - 1,
                );
                Ok(StageVocab::full())
            }
            LmStage::Music => {
                let allowed = self.contract.music_stage_allowed_ids();
                self.model.set_head_allow(&allowed)?;
                if let Some(ref mut d) = self.drafter {
                    d.set_stage_vocab(Some(&allowed));
                }
                Ok(StageVocab::restricted(allowed))
            }
        }
    }

    /// Run `plan` -> optional `abc` -> optional `music` stages for `request`.
    pub fn run_stages(
        &mut self,
        request: &MusicRequest,
        on_event: &mut dyn FnMut(LmStageEvent) -> ControlFlow<()>,
    ) -> Result<LmStageResult> {
        request.validate()?;

        let user_prompt = prepare_user_prompt(&request.caption, &request.lyrics)?;
        let use_abc = request.abc
            || request
                .score
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
        let chat = build_chat_prompt(&user_prompt, use_abc);
        let maximum = request
            .max_duration
            .unwrap_or(crate::contract::MAX_DURATION_SECONDS);
        let music_limit =
            code_generation_budget(request.duration.unwrap_or(maximum), MAX_CODE_NEW_TOKENS)?;

        // Collect given overrides (user flags and/or cover score metadata).
        let mut given: BTreeMap<&'static str, String> = BTreeMap::new();
        let cover_score = request
            .score
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| completed_abc_prefix(&format!("{s}\n")));
        let cover_metas = cover_score.as_deref().map(score_metas);

        let effective_bpm = request
            .bpm
            .or_else(|| cover_metas.as_ref().and_then(|m| m.bpm));
        if let Some(bpm) = effective_bpm {
            let s = if (bpm - bpm.round()).abs() < 1e-6 {
                format!("{}", bpm.round() as i64)
            } else {
                format!("{bpm}")
            };
            given.insert("bpm", s);
        }
        if let Some(ks) = request
            .keyscale
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| cover_metas.as_ref().and_then(|m| m.keyscale.as_deref()))
        {
            given.insert("keyscale", ks.to_string());
        }
        if let Some(ts) = request
            .timesignature
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                cover_metas
                    .as_ref()
                    .and_then(|m| m.timesignature.as_deref())
            })
        {
            given.insert("timesignature", ts.to_string());
        }
        if let Some(dur) = request.duration {
            given.insert("duration", format!("{}", dur.min(maximum)));
        }

        // Stage 1: Plan
        let plan_text;
        let mut plan_ids: Vec<i32> = Vec::new();
        if let Some(bpm) = given.get("bpm") {
            plan_ids = self.encode(&format!("<think>\nbpm: {bpm}\n"))?;
        }
        let metadata;
        let duration_seconds;
        let mut attempt = 0usize;

        loop {
            let prefix = self.encode(&chat)?;
            let started = Instant::now();
            let draft_n = self.draft_text_tokens;
            let stop_ids = self.contract.music_stop_ids();
            let mut stop_with_think = stop_ids.clone();
            stop_with_think.push(self.contract.think_end_id);

            let stage_res = self.sample_stage(
                LmStage::Plan,
                &prefix,
                &mut plan_ids,
                PLAN_LIMIT,
                cot_retry_seed(request.seed, attempt),
                &request.sampling.plan,
                draft_n,
                Some("</think>"),
                &stop_with_think,
                &mut |_ids, _decoded| ControlFlow::Continue(()),
            )?;
            let elapsed = started.elapsed().as_secs_f64();
            if on_event(LmStageEvent::StageEnd {
                stage: LmStage::Plan,
                tokens: stage_res.new_tokens,
                seconds: elapsed,
            })
            .is_break()
            {
                return Err(MusicError::Cancelled);
            }

            if stage_res.stopped_on == Some(self.contract.think_end_id)
                && plan_ids.last().copied() != Some(self.contract.think_end_id)
            {
                plan_ids.push(self.contract.think_end_id);
            }

            let decoded = self.decode(&plan_ids)?;
            let (extracted, complete) = extract_cot(&decoded);
            if !complete {
                attempt += 1;
                if attempt >= MAX_PLAN_RETRIES {
                    return Err(MusicError::Protocol(
                        "the language model did not close the <think> plan".into(),
                    ));
                }
                plan_ids = if let Some(bpm) = given.get("bpm") {
                    self.encode(&format!("<think>\nbpm: {bpm}\n"))?
                } else {
                    Vec::new()
                };
                continue;
            }

            if let Some(forced) = given_plan_prefix(extracted, &given) {
                plan_ids = self.encode(&forced)?;
                continue;
            }

            match parse_cot_metadata(extracted) {
                Ok(parsed) => {
                    let resolved_dur = if given.contains_key("duration") {
                        parsed
                            .duration
                            .ok_or_else(|| MusicError::Protocol("CoT duration missing".into()))?
                    } else {
                        automatic_code_generation_budget(&parsed, MAX_CODE_NEW_TOKENS)?.1
                    };
                    let clamped_dur = resolved_dur.min(maximum);
                    if (clamped_dur - parsed.duration.unwrap_or(clamped_dur)).abs() > 1e-6 {
                        plan_text = replace_cot_duration(extracted, clamped_dur)?;
                        metadata = parse_cot_metadata(&plan_text)?;
                    } else {
                        plan_text = extracted.to_string();
                        metadata = parsed;
                    }
                    duration_seconds = clamped_dur;
                    break;
                }
                Err(err) => {
                    attempt += 1;
                    if attempt >= MAX_PLAN_RETRIES {
                        return Err(err);
                    }
                    plan_ids = if let Some(bpm) = given.get("bpm") {
                        self.encode(&format!("<think>\nbpm: {bpm}\n"))?
                    } else {
                        Vec::new()
                    };
                }
            }
        }

        let normalized_lyrics = if crate::contract::is_instrumental_lyric(&request.lyrics) {
            "[Instrumental]".to_string()
        } else {
            request
                .lyrics
                .trim_start_matches('\u{feff}')
                .replace("\r\n", "\n")
                .replace('\r', "\n")
                .lines()
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("\n")
        };

        let condition = DitCondition {
            caption: metadata
                .caption
                .clone()
                .unwrap_or_else(|| request.caption.trim().to_string()),
            lyrics: normalized_lyrics,
            duration_seconds,
            bpm: metadata.bpm,
            timesignature: metadata.timesignature.clone(),
            keyscale: metadata.keyscale.clone(),
            vocal_language: metadata.language.clone(),
        };

        if on_event(LmStageEvent::Metadata {
            metadata: metadata.clone(),
            condition: Box::new(condition.clone()),
        })
        .is_break()
        {
            return Err(MusicError::Cancelled);
        }

        // Stage 2: ABC score (optional or user-supplied cover score)
        let mut abc_score: Option<String> = None;
        let music_prefix_str = if let Some(score) = cover_score {
            let trimmed = score.trim_end();
            if on_event(LmStageEvent::AbcDelta {
                text: trimmed.to_string(),
            })
            .is_break()
            {
                return Err(MusicError::Cancelled);
            }
            if on_event(LmStageEvent::StageEnd {
                stage: LmStage::Abc,
                tokens: 0,
                seconds: 0.0,
            })
            .is_break()
            {
                return Err(MusicError::Cancelled);
            }
            abc_score = Some(trimmed.to_string());
            format!("{chat}{plan_text}\n<abc>\n{trimmed}\n</abc>\n\n")
        } else if request.abc {
            let prefix = self.encode(&format!("{chat}{plan_text}\n<abc>\n"))?;
            let mut abc_ids = Vec::new();
            let started = Instant::now();
            let stop_ids = self.contract.music_stop_ids();
            let draft_n = self.draft_text_tokens;
            let stage_res = self.sample_stage(
                LmStage::Abc,
                &prefix,
                &mut abc_ids,
                ABC_LIMIT,
                request.seed,
                &request.sampling.abc,
                draft_n,
                Some("</abc>"),
                &stop_ids,
                &mut |_new_ids, decoded_text| {
                    let clean = decoded_text.strip_suffix("</abc>").unwrap_or(decoded_text);
                    on_event(LmStageEvent::AbcDelta {
                        text: clean.to_string(),
                    })
                },
            )?;
            let elapsed = started.elapsed().as_secs_f64();
            if on_event(LmStageEvent::StageEnd {
                stage: LmStage::Abc,
                tokens: stage_res.new_tokens,
                seconds: elapsed,
            })
            .is_break()
            {
                return Err(MusicError::Cancelled);
            }
            let raw_abc = self.decode(&abc_ids)?;
            let final_abc = if let Some(pos) = raw_abc.find("</abc>") {
                raw_abc[..pos].to_string()
            } else {
                completed_abc_prefix(&raw_abc)
            };
            let clean_abc = final_abc.trim_end().to_string();
            if !clean_abc.is_empty() {
                abc_score = Some(clean_abc.clone());
                format!("{chat}{plan_text}\n<abc>\n{clean_abc}\n</abc>\n\n")
            } else {
                format!("{chat}{plan_text}\n\n")
            }
        } else {
            format!("{chat}{plan_text}\n\n")
        };

        // Stage 3: 25 Hz Music tokens
        let mut music_tokens = Vec::new();
        if request.music {
            let prefix = self.encode(&music_prefix_str)?;
            let mut music_ids = Vec::new();
            let started = Instant::now();
            let stop_ids = self.contract.music_stop_ids();
            let draft_n = self.draft_music_tokens;
            let contract = self.contract;
            let stage_res = self.sample_stage(
                LmStage::Music,
                &prefix,
                &mut music_ids,
                music_limit,
                request.seed.wrapping_add(1),
                &request.sampling.music,
                draft_n,
                None,
                &stop_ids,
                &mut |new_ids, _decoded| {
                    let codes = contract.raw_music_tokens_from_ids(new_ids);
                    if codes.is_empty() {
                        ControlFlow::Continue(())
                    } else {
                        music_tokens.extend_from_slice(&codes);
                        on_event(LmStageEvent::MusicTokens { tokens: codes })
                    }
                },
            )?;
            let elapsed = started.elapsed().as_secs_f64();
            if on_event(LmStageEvent::StageEnd {
                stage: LmStage::Music,
                tokens: stage_res.new_tokens,
                seconds: elapsed,
            })
            .is_break()
            {
                return Err(MusicError::Cancelled);
            }
        }

        self.model.clear_head_restriction();
        if let Some(ref mut d) = self.drafter {
            d.set_stage_vocab(None);
        }

        Ok(LmStageResult {
            plan_text,
            metadata,
            condition,
            abc_score,
            music_tokens,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_stage(
        &mut self,
        stage: LmStage,
        prefix: &[i32],
        ids: &mut Vec<i32>,
        limit: usize,
        seed: u64,
        sampling: &StageSampling,
        draft_tokens: usize,
        text_marker: Option<&str>,
        stop_ids: &[i32],
        on_commit: &mut dyn FnMut(&[i32], &str) -> ControlFlow<()>,
    ) -> Result<StageSampleOutput> {
        let mut full_prompt = Vec::with_capacity(prefix.len() + ids.len());
        full_prompt.extend_from_slice(prefix);
        full_prompt.extend_from_slice(ids);
        let remaining = limit.min(LM_CONTEXT_LIMIT.saturating_sub(full_prompt.len()));
        if remaining == 0 {
            return Ok(StageSampleOutput {
                new_tokens: 0,
                stopped_on: None,
            });
        }

        let vocab = self.select_head(stage)?;
        let use_drafter = self.drafter.is_some() && draft_tokens > 0;
        let max_seq = full_prompt.len() + remaining + 16;
        let mut kv_cache = self.model.create_cache(max_seq);
        let mut mamba_cache = self.model.create_mamba_cache();
        let mut rng = MusicRng::new(seed);

        let mut history_indices: Vec<i32> = ids
            .iter()
            .map(|&t| vocab.to_stage_idx(t))
            .filter(|&idx| idx >= 0)
            .collect();
        if sampling.window > 0 && history_indices.len() > sampling.window {
            let drop = history_indices.len() - sampling.window;
            history_indices.drain(..drop);
        }

        let prompt_arr = Array::from_i32_slice_shaped(&full_prompt, &[1, full_prompt.len() as i32]);
        let mut draft_cache = self
            .drafter
            .as_ref()
            .filter(|_| use_drafter)
            .map(|d| d.make_cache(max_seq));
        let mut pending_taps = if let (Some(d), true) = (self.drafter.as_ref(), use_drafter) {
            let mut capture = SpecCapture::with_layers(d.target_layers.clone());
            let logits = self.model.forward_with_capture(
                &prompt_arr,
                None,
                Some(&mut kv_cache),
                Some(&mut mamba_cache),
                &mut capture,
            )?;
            let last_idx = logits.dim(1) - 1;
            let first_logits = logits
                .slice(&[0, last_idx, 0], &[1, last_idx + 1, logits.dim(2)])
                .reshape(&[1, logits.dim(2)]);
            let taps = capture.stack_hidden()?;
            taps.eval();
            let first_probs = logits_to_probs(&first_logits, &history_indices, None, sampling, 0)?;
            let first_idx = rng.sample_1d(&first_probs.reshape(&[first_probs.dim(1)]))?;
            let first_tok = vocab.to_target(first_idx);
            let mut new_tokens = 0usize;
            if let Some(stopped) = self.commit_batch(
                &[first_tok],
                &[first_idx],
                ids,
                &mut history_indices,
                sampling.window,
                text_marker,
                stop_ids,
                &mut new_tokens,
                on_commit,
            )? {
                return Ok(StageSampleOutput {
                    new_tokens,
                    stopped_on: stopped,
                });
            }
            Some((taps, first_tok, new_tokens))
        } else {
            None
        };

        if let Some((mut pending, mut anchor, mut new_tokens)) = pending_taps.take() {
            let block_size = self.drafter.as_ref().expect("drafter").block_size;
            let mask_token_id = self.drafter.as_ref().expect("drafter").config.mask_token_id;
            let draft_k = draft_tokens
                .min(block_size)
                .min(remaining.saturating_sub(new_tokens));

            let mut current_k = draft_k;
            while new_tokens < remaining && current_k > 0 {
                let mut block = vec![mask_token_id; block_size];
                block[0] = anchor;
                let block_arr = Array::from_i32_slice_shaped(&block, &[1, block_size as i32]);
                let block_emb = self.model.model.embed_tokens.forward(&block_arr);

                let draft_hidden = {
                    let drafter = self.drafter.as_mut().expect("drafter");
                    let caches = draft_cache.as_mut().expect("draft cache");
                    drafter.forward_block(&block_emb, &pending, caches)?
                };
                let slice_hidden =
                    draft_hidden.slice(&[0, 0, 0], &[1, current_k as i32, draft_hidden.dim(2)]);
                let base_logits = self
                    .model
                    .lm_head_forward(&slice_hidden)?
                    .reshape(&[current_k as i32, -1]);
                let v_size = base_logits.dim(1);

                let mut draft_stage_ids = Vec::with_capacity(current_k);
                let mut draft_target_ids = Vec::with_capacity(current_k);
                let mut q_rows = Vec::with_capacity(current_k);
                let penalty_active = sampling.window > 0 && (sampling.penalty - 1.0).abs() >= 1e-7;

                if !penalty_active {
                    // Pipeline all `current_k` draft steps entirely on GPU without
                    // per-token `idx.eval()` stalls, then materialize once.
                    let mut stage_arrs = Vec::with_capacity(current_k);
                    let mut target_arrs = Vec::with_capacity(current_k);
                    let mut prev_arr = Array::from_i32_slice(&[anchor]);
                    for pos in 0..current_k {
                        let mut row_logits = base_logits
                            .slice(&[pos as i32, 0], &[pos as i32 + 1, v_size])
                            .reshape(&[1, v_size]);
                        let bias = self
                            .drafter
                            .as_mut()
                            .expect("drafter")
                            .markov_head
                            .step_bias(&prev_arr)?;
                        row_logits = row_logits.add(&bias);
                        let q_row = logits_to_probs(&row_logits, &[], None, sampling, pos)?;
                        let choice_arr = rng.sample_1d_async(&q_row.reshape(&[v_size]));
                        let target_arr = vocab.to_target_gpu(&choice_arr);
                        stage_arrs.push(choice_arr);
                        target_arrs.push(target_arr.clone());
                        q_rows.push(q_row);
                        prev_arr = target_arr;
                    }
                    let s_refs: Vec<&Array> = stage_arrs.iter().collect();
                    let t_refs: Vec<&Array> = target_arrs.iter().collect();
                    let s_cat = ops::concatenate_axis(&s_refs, 0);
                    let t_cat = ops::concatenate_axis(&t_refs, 0);
                    ops::async_eval([&s_cat, &t_cat]);
                    s_cat.eval();
                    t_cat.eval();
                    draft_stage_ids.extend_from_slice(s_cat.as_slice::<i32>());
                    draft_target_ids.extend_from_slice(t_cat.as_slice::<i32>());
                } else {
                    // Repetition penalty depends on previous drafted indices, so
                    // overlap `async_eval` of the current choice with building the
                    // next row's Markov bias slice.
                    let mut prev_arr = Array::from_i32_slice(&[anchor]);
                    for pos in 0..current_k {
                        let mut row_logits = base_logits
                            .slice(&[pos as i32, 0], &[pos as i32 + 1, v_size])
                            .reshape(&[1, v_size]);
                        let bias = self
                            .drafter
                            .as_mut()
                            .expect("drafter")
                            .markov_head
                            .step_bias(&prev_arr)?;
                        row_logits = row_logits.add(&bias);
                        let q_row = logits_to_probs(
                            &row_logits,
                            &history_indices,
                            Some(&draft_stage_ids),
                            sampling,
                            pos,
                        )?;
                        let choice_arr = rng.sample_1d_async(&q_row.reshape(&[v_size]));
                        let target_arr = vocab.to_target_gpu(&choice_arr);
                        ops::async_eval([&choice_arr, &target_arr, &q_row]);
                        choice_arr.eval();
                        let choice_idx = choice_arr.item::<i32>().clamp(0, (v_size - 1).max(0));
                        let target_tok = vocab.to_target(choice_idx);
                        draft_stage_ids.push(choice_idx);
                        draft_target_ids.push(target_tok);
                        q_rows.push(q_row);
                        prev_arr = target_arr;
                    }
                }
                let q_refs: Vec<&Array> = q_rows.iter().collect();
                let q_probs = ops::concatenate_axis(&q_refs, 0);

                let mut verify_ids = Vec::with_capacity(1 + current_k);
                verify_ids.push(anchor);
                verify_ids.extend_from_slice(&draft_target_ids);
                let verify_arr =
                    Array::from_i32_slice_shaped(&verify_ids, &[1, verify_ids.len() as i32]);

                let target_layers = self
                    .drafter
                    .as_ref()
                    .expect("drafter")
                    .target_layers
                    .clone();
                let mamba_snaps = mamba_cache.snapshot();
                let mut capture = SpecCapture::with_layers(target_layers);
                let verify_logits = self
                    .model
                    .forward_with_capture(
                        &verify_arr,
                        None,
                        Some(&mut kv_cache),
                        Some(&mut mamba_cache),
                        &mut capture,
                    )?
                    .reshape(&[verify_ids.len() as i32, -1]);

                let p_probs = logits_to_probs(
                    &verify_logits,
                    &history_indices,
                    Some(&draft_stage_ids),
                    sampling,
                    0,
                )?;
                let (accepted, next_idx) =
                    rng.accept_speculative(&p_probs, &q_probs, &draft_stage_ids)?;
                let rejected = current_k - accepted;
                if rejected > 0 {
                    kv_cache.rollback(rejected);
                    let num_mamba = mamba_cache.num_layers();
                    let mut per_layer = Vec::with_capacity(num_mamba);
                    for layer_idx in 0..num_mamba {
                        per_layer.push(capture.gdn_inputs.remove(&layer_idx));
                    }
                    mamba_cache.rewind_from_snapshots(&mamba_snaps, &per_layer, accepted + 1)?;
                }

                let verify_taps = capture.stack_hidden()?;
                pending =
                    verify_taps.slice(&[0, 0, 0], &[1, (accepted + 1) as i32, verify_taps.dim(2)]);
                pending.eval();

                let next_tok = vocab.to_target(next_idx);
                let mut committed_toks = draft_target_ids[..accepted].to_vec();
                committed_toks.push(next_tok);
                let mut committed_idxs = draft_stage_ids[..accepted].to_vec();
                committed_idxs.push(next_idx);

                // Clamp to `remaining` if speculative batch exceeded budget.
                let room = remaining.saturating_sub(new_tokens);
                if committed_toks.len() > room {
                    committed_toks.truncate(room);
                    committed_idxs.truncate(room);
                }

                if let Some(stopped) = self.commit_batch(
                    &committed_toks,
                    &committed_idxs,
                    ids,
                    &mut history_indices,
                    sampling.window,
                    text_marker,
                    stop_ids,
                    &mut new_tokens,
                    on_commit,
                )? {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: stopped,
                    });
                }
                anchor = next_tok;
                current_k = draft_tokens
                    .min(block_size)
                    .min(remaining.saturating_sub(new_tokens));
                if current_k == 0 {
                    break;
                }
            }

            // Finish any single remaining token without drafting if needed.
            if new_tokens < remaining {
                let mut single_tok = anchor;
                while new_tokens < remaining {
                    let step_arr = Array::from_i32_slice_shaped(&[single_tok], &[1, 1]);
                    let logits = self
                        .model
                        .forward_with_cache(
                            &step_arr,
                            None,
                            Some(&mut kv_cache),
                            Some(&mut mamba_cache),
                        )?
                        .reshape(&[1, -1]);
                    let probs = logits_to_probs(&logits, &history_indices, None, sampling, 0)?;
                    let next_idx = rng.sample_1d(&probs.reshape(&[probs.dim(1)]))?;
                    let next_tok = vocab.to_target(next_idx);
                    if let Some(stopped) = self.commit_batch(
                        &[next_tok],
                        &[next_idx],
                        ids,
                        &mut history_indices,
                        sampling.window,
                        text_marker,
                        stop_ids,
                        &mut new_tokens,
                        on_commit,
                    )? {
                        return Ok(StageSampleOutput {
                            new_tokens,
                            stopped_on: stopped,
                        });
                    }
                    single_tok = next_tok;
                }
            }

            tracing::debug!(
                stage = stage.as_str(),
                new_tokens,
                "AceMusicLm speculative stage completed"
            );
            return Ok(StageSampleOutput {
                new_tokens,
                stopped_on: None,
            });
        }

        // Target-only decoding fallback with `async_eval` pipelining so each
        // forward pass overlaps reading the previous 4-byte token id.
        let logits = self.model.forward_with_cache_last(
            &prompt_arr,
            None,
            Some(&mut kv_cache),
            Some(&mut mamba_cache),
        )?;
        let first_logits = logits.reshape(&[1, logits.dim(2)]);
        let probs = logits_to_probs(&first_logits, &history_indices, None, sampling, 0)?;
        let mut pending_idx = rng.sample_1d_async(&probs.reshape(&[probs.dim(1)]));
        ops::async_eval([&pending_idx]);
        let mut new_tokens = 0usize;

        let penalty_active = sampling.window > 0 && (sampling.penalty - 1.0).abs() >= 1e-7;
        loop {
            if !penalty_active {
                let next_tok_gpu = vocab.to_target_gpu(&pending_idx).reshape(&[1, 1]);
                let next_pending = if new_tokens + 1 < remaining {
                    let next_logits = self
                        .model
                        .forward_with_cache(
                            &next_tok_gpu,
                            None,
                            Some(&mut kv_cache),
                            Some(&mut mamba_cache),
                        )?
                        .reshape(&[1, -1]);
                    let next_probs = logits_to_probs(&next_logits, &[], None, sampling, 0)?;
                    let ni = rng.sample_1d_async(&next_probs.reshape(&[next_probs.dim(1)]));
                    ops::async_eval([&ni]);
                    Some(ni)
                } else {
                    None
                };

                pending_idx.eval();
                let current_idx = pending_idx.item::<i32>();
                let current_tok = vocab.to_target(current_idx);
                if let Some(stopped) = self.commit_batch(
                    &[current_tok],
                    &[current_idx],
                    ids,
                    &mut history_indices,
                    sampling.window,
                    text_marker,
                    stop_ids,
                    &mut new_tokens,
                    on_commit,
                )? {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: stopped,
                    });
                }
                if new_tokens >= remaining {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: None,
                    });
                }
                let Some(ni) = next_pending else {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: None,
                    });
                };
                pending_idx = ni;
            } else {
                // Overlap GPU `forward_with_cache` on `pending_idx` with reading
                // `current_idx`, then apply repetition penalty using updated history.
                let next_tok_gpu = vocab.to_target_gpu(&pending_idx).reshape(&[1, 1]);
                let next_logits_opt = if new_tokens + 1 < remaining {
                    let nl = self
                        .model
                        .forward_with_cache(
                            &next_tok_gpu,
                            None,
                            Some(&mut kv_cache),
                            Some(&mut mamba_cache),
                        )?
                        .reshape(&[1, -1]);
                    ops::async_eval([&nl]);
                    Some(nl)
                } else {
                    None
                };

                pending_idx.eval();
                let current_idx = pending_idx.item::<i32>();
                let current_tok = vocab.to_target(current_idx);
                if let Some(stopped) = self.commit_batch(
                    &[current_tok],
                    &[current_idx],
                    ids,
                    &mut history_indices,
                    sampling.window,
                    text_marker,
                    stop_ids,
                    &mut new_tokens,
                    on_commit,
                )? {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: stopped,
                    });
                }
                if new_tokens >= remaining {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: None,
                    });
                }
                let Some(next_logits) = next_logits_opt else {
                    return Ok(StageSampleOutput {
                        new_tokens,
                        stopped_on: None,
                    });
                };
                let next_probs =
                    logits_to_probs(&next_logits, &history_indices, None, sampling, 0)?;
                let ni = rng.sample_1d_async(&next_probs.reshape(&[next_probs.dim(1)]));
                ops::async_eval([&ni]);
                pending_idx = ni;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_batch(
        &self,
        target_toks: &[i32],
        stage_idxs: &[i32],
        ids: &mut Vec<i32>,
        history_indices: &mut Vec<i32>,
        window: usize,
        text_marker: Option<&str>,
        stop_ids: &[i32],
        new_tokens: &mut usize,
        on_commit: &mut dyn FnMut(&[i32], &str) -> ControlFlow<()>,
    ) -> Result<Option<Option<i32>>> {
        // Check stop token IDs first, truncating before/at the stop token.
        let mut accepted_len = target_toks.len();
        let mut stopped_id = None;
        for (i, &tok) in target_toks.iter().enumerate() {
            if stop_ids.contains(&tok) {
                accepted_len = i;
                stopped_id = Some(tok);
                break;
            }
        }
        let mut slice_toks = &target_toks[..accepted_len];
        let mut slice_idxs = &stage_idxs[..accepted_len];

        if let Some(marker) = text_marker {
            let mut candidate = Vec::with_capacity(ids.len() + slice_toks.len());
            candidate.extend_from_slice(ids);
            candidate.extend_from_slice(slice_toks);
            let decoded = self.decode(&candidate)?;
            if decoded.contains(marker) {
                let mut trim = slice_toks.len();
                while trim > 1 {
                    let prev = &candidate[..ids.len() + trim - 1];
                    if self.decode(prev)?.contains(marker) {
                        trim -= 1;
                    } else {
                        break;
                    }
                }
                slice_toks = &slice_toks[..trim];
                slice_idxs = &slice_idxs[..trim];
                ids.extend_from_slice(slice_toks);
                *new_tokens += slice_toks.len();
                if window > 0 {
                    history_indices.extend_from_slice(slice_idxs);
                    if history_indices.len() > window {
                        let drop = history_indices.len() - window;
                        history_indices.drain(..drop);
                    }
                }
                let final_decoded = self.decode(ids)?;
                if on_commit(slice_toks, &final_decoded).is_break() {
                    return Err(MusicError::Cancelled);
                }
                return Ok(Some(stopped_id));
            }
        }

        if !slice_toks.is_empty() {
            ids.extend_from_slice(slice_toks);
            *new_tokens += slice_toks.len();
            if window > 0 {
                history_indices.extend_from_slice(slice_idxs);
                if history_indices.len() > window {
                    let drop = history_indices.len() - window;
                    history_indices.drain(..drop);
                }
            }
            let decoded = if text_marker.is_some() {
                self.decode(ids)?
            } else {
                String::new()
            };
            if on_commit(slice_toks, &decoded).is_break() {
                return Err(MusicError::Cancelled);
            }
        }

        if let Some(stop) = stopped_id {
            return Ok(Some(Some(stop)));
        }
        Ok(None)
    }
}

struct StageSampleOutput {
    new_tokens: usize,
    stopped_on: Option<i32>,
}
