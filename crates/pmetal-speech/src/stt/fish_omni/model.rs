//! Fish Audio Realtime1-Mini-Thinker (`FishOmniModel`): streaming causal
//! speech-in, reasoning + text/tool-call-out engine on Apple Silicon / MLX.

use super::config::FishOmniConfig;
use super::encoder::{FishAudioEncoder, FishAudioEncoderStream};
use super::frontend::FishAudioFrontend;
use crate::error::{Result, SpeechError};
use crate::stt::qwen3_asr::Transcription;
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_data::Tokenizer;
use pmetal_models::architectures::qwen3_next::{Qwen3NextForCausalLM, Qwen3NextRoutedExpertMode};
use pmetal_models::architectures::{Qwen3NextMtpForCausalLM, load_qwen3_next_mtp_from_dir};
use pmetal_models::generation::{GenerationConfig, StopReason, decode_pipelined};
use pmetal_models::loader::{
    Qwen3NextLoadOptions, load_qwen3_next_weights_with_options, load_weights_filtered,
};
use pmetal_models::qwen3_next_mtp::{
    Qwen3NextMtpConfig, generate_qwen3_next_mtp_embeddings_streaming,
};
use pmetal_runtime::compat::{Array, Dtype, ModuleParametersExt, ops, transforms};
use pmetal_runtime::decode::{last_token_logits, prompt_tokens_to_input};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::Path;

const AUDIO_START_TAG: &str = "<|audio_start|>";
const AUDIO_END_TAG: &str = "<|audio_end|>";
const AUDIO_PAD_TAG: &str = "<|audio_pad|>";
const AUDIO_BLOCK_SAMPLES: usize = 16_000;

/// Options controlling `FishOmniThinker` generation.
#[derive(Debug, Clone, PartialEq)]
pub struct FishOmniOptions {
    /// Optional system prompt prepended before conversation turns.
    pub system: Option<String>,
    /// Optional tool declarations serialized matching `chat_template.jinja`.
    pub tools: Vec<Value>,
    /// Whether to reason inside `<think>...</think>` before answering.
    pub enable_thinking: bool,
    /// Sampling temperature (`1.0` for audio understanding, `0.6` for live agent).
    pub temperature: f32,
    /// Nucleus sampling threshold (`0.9`).
    pub top_p: f32,
    /// Top-k sampling limit (`30`).
    pub top_k: usize,
    /// Maximum new tokens to generate.
    pub max_tokens: usize,
    /// Optional RNG seed for deterministic sampling.
    pub seed: Option<u64>,
    /// Use the bundled 1-layer MTP drafter (3-token speculative decoding) when loaded.
    pub use_mtp: bool,
}

impl Default for FishOmniOptions {
    fn default() -> Self {
        Self {
            system: None,
            tools: Vec::new(),
            enable_thinking: true,
            temperature: 1.0,
            top_p: 0.9,
            top_k: 30,
            max_tokens: 4096,
            seed: None,
            use_mtp: true,
        }
    }
}

impl FishOmniOptions {
    /// Live full-duplex voice agent preset (`temperature = 0.6`).
    pub fn live_agent() -> Self {
        Self {
            temperature: 0.6,
            ..Self::default()
        }
    }
}

/// One conversation message passed to [`FishOmniThinker::think_chat`].
#[derive(Debug, Clone)]
pub struct FishOmniMessage {
    /// `"system"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// Text content (empty if audio-only).
    pub content: String,
    /// Mono 16 kHz PCM clips associated with this message (ordered before text).
    pub audio_16k: Vec<Vec<f32>>,
}

impl FishOmniMessage {
    /// System message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
            audio_16k: Vec::new(),
        }
    }

    /// Text-only user message.
    pub fn user_text(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
            audio_16k: Vec::new(),
        }
    }

    /// User message carrying a mono 16 kHz PCM clip and optional text instruction.
    pub fn user_audio(audio_16k: Vec<f32>, text: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: text.into(),
            audio_16k: vec![audio_16k],
        }
    }

    /// Assistant message (earlier turns have `<think>...</think>` stripped automatically).
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
            audio_16k: Vec::new(),
        }
    }
}

/// A parsed `<tool_call><function=...>...</function></tool_call>` invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishToolCall {
    /// Target function name.
    pub name: String,
    /// Parameter key -> raw string value.
    pub arguments: BTreeMap<String, String>,
}

/// Structured output from [`FishOmniThinker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishOmniResponse {
    /// Full decoded token stream (excluding prompt).
    pub raw_text: String,
    /// Extracted `<think>...</think>` reasoning block, if present.
    pub thinking: Option<String>,
    /// Spoken/text response with `<think>` and `<tool_call>` blocks stripped.
    pub text: String,
    /// Parsed `<tool_call>` invocations emitted by the model.
    pub tool_calls: Vec<FishToolCall>,
    /// Number of new tokens generated.
    pub tokens_generated: usize,
}

/// Loaded `FishOmniModel` (`fishaudio/realtime1-mini-thinker`).
pub struct FishOmniThinker {
    config: FishOmniConfig,
    frontend: FishAudioFrontend,
    audio_encoder: FishAudioEncoder,
    language_model: Qwen3NextForCausalLM,
    mtp: Option<Qwen3NextMtpForCausalLM>,
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
}

/// Incremental 1-second streaming audio encoder state bound to a [`FishOmniThinker`].
pub struct FishOmniAudioSession {
    sample_buf: Vec<f32>,
    encoder_stream: FishAudioEncoderStream,
    encoded_blocks: Vec<Array>,
}

impl FishOmniAudioSession {
    /// Number of audio tokens accumulated so far across completed blocks.
    pub fn audio_tokens(&self) -> i32 {
        self.encoder_stream.tokens_processed()
    }

    /// Push mono 16 kHz audio samples, encoding complete 1-second blocks causally
    /// as soon as 16,000 samples arrive. Returns the number of newly encoded tokens.
    pub fn push_audio(&mut self, thinker: &FishOmniThinker, audio_16k: &[f32]) -> Result<i32> {
        self.sample_buf.extend_from_slice(audio_16k);
        let mut new_tokens = 0;
        while self.sample_buf.len() >= AUDIO_BLOCK_SAMPLES {
            let block: Vec<f32> = self.sample_buf.drain(..AUDIO_BLOCK_SAMPLES).collect();
            let wav = Array::from_f32_slice(&block, &[block.len() as i32]);
            let mel = thinker.frontend.features(&wav)?;
            let embeds = thinker
                .audio_encoder
                .encode_stream_block(&mel, &mut self.encoder_stream)?;
            new_tokens += embeds.dim(0);
            self.encoded_blocks.push(embeds);
        }
        Ok(new_tokens)
    }

    /// Encode any trailing samples shorter than 1 second and concatenate all
    /// accumulated embeddings into `[total_audio_tokens, hidden_size]`.
    pub fn finish(mut self, thinker: &FishOmniThinker) -> Result<Array> {
        if !self.sample_buf.is_empty() {
            let rem = std::mem::take(&mut self.sample_buf);
            let wav = Array::from_f32_slice(&rem, &[rem.len() as i32]);
            let mel = thinker.frontend.features(&wav)?;
            let embeds = thinker
                .audio_encoder
                .encode_stream_block(&mel, &mut self.encoder_stream)?;
            if embeds.dim(0) > 0 {
                self.encoded_blocks.push(embeds);
            }
        }
        if self.encoded_blocks.is_empty() {
            let dtype = thinker.audio_encoder.proj2.weight.value.dtype();
            return Ok(Array::zeros(
                &[0, thinker.config.audio_encoder_config.output_dim],
                dtype,
            ));
        }
        if self.encoded_blocks.len() == 1 {
            return Ok(self.encoded_blocks.pop().expect("single block"));
        }
        let refs: Vec<&Array> = self.encoded_blocks.iter().collect();
        Ok(ops::concatenate_axis(&refs, 0))
    }
}

fn eval_batched<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Result<()> {
    let mut batch: Vec<&'a Array> = Vec::with_capacity(64);
    for arr in arrays {
        batch.push(arr);
        if batch.len() == 64 {
            transforms::eval(batch.drain(..))?;
        }
    }
    if !batch.is_empty() {
        transforms::eval(batch)?;
    }
    Ok(())
}

impl FishOmniThinker {
    /// Load a `fish_omni` release directory using default precision (dense/packed
    /// as stored, loading bundled `mtp.*` weights when present).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_dir_with(dir, false, true)
    }

    /// Load a `fish_omni` release directory casting non-quantized weights to `dtype`.
    pub fn from_dir_as(dir: &Path, dtype: Dtype) -> Result<Self> {
        let mut model = Self::from_dir(dir)?;
        model.cast_unquantized_dtype(dtype)?;
        Ok(model)
    }

    /// Cast floating-point non-quantized parameters to `dtype`.
    fn cast_unquantized_dtype(&mut self, dtype: Dtype) -> Result<()> {
        let is_float = |d: Dtype| matches!(d, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16);
        if !is_float(dtype) {
            return Ok(());
        }
        let mut touched: Vec<Array> = Vec::new();
        for (_name, arr) in self.audio_encoder.flatten_params_mut() {
            if is_float(arr.dtype()) && arr.dtype() != dtype {
                *arr = arr.as_dtype(dtype.as_i32());
                touched.push(arr.clone());
            }
        }
        for (_name, arr) in self.language_model.flatten_params_mut() {
            if is_float(arr.dtype()) && arr.dtype() != dtype {
                *arr = arr.as_dtype(dtype.as_i32());
                touched.push(arr.clone());
            }
        }
        eval_batched(touched.iter())?;
        Ok(())
    }

    /// Load a `fish_omni` release directory with explicit quantization & MTP options.
    pub fn from_dir_with(dir: &Path, keep_quantized: bool, load_mtp: bool) -> Result<Self> {
        let config_path = dir.join("config.json");
        let raw_cfg = std::fs::read_to_string(&config_path)
            .map_err(|e| SpeechError::Config(format!("{}: {e}", config_path.display())))?;
        let config = FishOmniConfig::from_json(&raw_cfg)?;
        let frontend = FishAudioFrontend::new(config.frontend())?;

        let enc_tensors = load_weights_filtered(dir, |k| k.starts_with("audio_encoder."))
            .map_err(|e| SpeechError::Load(format!("load audio_encoder tensors: {e}")))?;
        let audio_encoder =
            FishAudioEncoder::from_tensors(&config.audio_encoder_config, enc_tensors)?;
        let enc_params = audio_encoder.flatten_params();
        eval_batched(enc_params.values())?;

        let lm_config = config.text_qwen_config()?;
        let mut language_model = Qwen3NextForCausalLM::new_with_routed_expert_mode(
            lm_config.clone(),
            Qwen3NextRoutedExpertMode::Resident,
        )?;
        let load_opts = Qwen3NextLoadOptions {
            keep_quantized,
            ..Qwen3NextLoadOptions::default()
        };
        load_qwen3_next_weights_with_options(&mut language_model, dir, &lm_config, load_opts)
            .map_err(|e| SpeechError::Load(format!("load fish_omni_text weights: {e}")))?;
        let lm_params = language_model.flatten_params();
        eval_batched(lm_params.values())?;

        let mtp = if load_mtp && lm_config.mtp_num_hidden_layers() > 0 {
            Some(
                load_qwen3_next_mtp_from_dir(dir, &lm_config)
                    .map_err(|e| SpeechError::Load(format!("load fish_omni mtp weights: {e}")))?,
            )
        } else {
            None
        };

        let tokenizer = Tokenizer::from_model_dir(dir)?;
        let mut stop_tokens = Vec::new();
        if let Some(eos) = config.eos_token_id {
            stop_tokens.push(eos);
        }
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokenizer.inner().token_to_id(tok)
                && !stop_tokens.contains(&id)
            {
                stop_tokens.push(id);
            }
        }

        Ok(Self {
            config,
            frontend,
            audio_encoder,
            language_model,
            mtp,
            tokenizer,
            stop_tokens,
        })
    }

    /// Model configuration.
    pub fn config(&self) -> &FishOmniConfig {
        &self.config
    }

    /// Whether a bundled 1-layer MTP speculative drafter was loaded.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Start a causal 1-second streaming audio encoding session.
    pub fn start_audio_session(&self) -> FishOmniAudioSession {
        FishOmniAudioSession {
            sample_buf: Vec::new(),
            encoder_stream: self.audio_encoder.start_stream(),
            encoded_blocks: Vec::new(),
        }
    }

    /// Encode a mono 16 kHz clip `[samples]` into `[audio_tokens, hidden_size]`.
    pub fn encode_audio(&self, audio_16k: &[f32]) -> Result<Array> {
        if audio_16k.is_empty() {
            let dtype = self.audio_encoder.proj2.weight.value.dtype();
            return Ok(Array::zeros(
                &[0, self.config.audio_encoder_config.output_dim],
                dtype,
            ));
        }
        let wav = Array::from_f32_slice(audio_16k, &[audio_16k.len() as i32]);
        let mel = self.frontend.features(&wav)?;
        let encoded = self.audio_encoder.forward(&mel)?;
        encoded.eval();
        Ok(encoded)
    }

    /// Transcribe or describe mono 16 kHz `audio_16k` as a single speech-to-text turn.
    pub fn transcribe(&mut self, audio_16k: &[f32], prompt: Option<&str>) -> Result<Transcription> {
        let instruction = prompt.unwrap_or("Transcribe the spoken audio faithfully.");
        let msg = FishOmniMessage::user_audio(audio_16k.to_vec(), instruction);
        let opts = FishOmniOptions {
            enable_thinking: false,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            max_tokens: 1024,
            ..FishOmniOptions::default()
        };
        let resp = self.think_chat(&[msg], &opts)?;
        Ok(Transcription {
            text: resp.text,
            language: None,
        })
    }

    /// Reason about a single 16 kHz audio clip and text instruction.
    pub fn think(
        &mut self,
        audio_16k: &[f32],
        prompt: &str,
        options: &FishOmniOptions,
    ) -> Result<FishOmniResponse> {
        let msg = FishOmniMessage::user_audio(audio_16k.to_vec(), prompt);
        self.think_chat(&[msg], options)
    }

    /// Reason over a full multi-turn conversation (with zero, one, or more audio clips).
    pub fn think_chat(
        &mut self,
        messages: &[FishOmniMessage],
        options: &FishOmniOptions,
    ) -> Result<FishOmniResponse> {
        let mut encoded_clips = Vec::new();
        for msg in messages {
            for clip in &msg.audio_16k {
                encoded_clips.push(self.encode_audio(clip)?);
            }
        }
        self.think_with_encoded_audio(messages, &encoded_clips, options)
    }

    /// Reason over `messages` using pre-encoded audio feature tensors (e.g., from
    /// [`FishOmniAudioSession::finish`]). Each clip in `encoded_clips` corresponds
    /// sequentially to each PCM buffer attached across `messages` (or a single
    /// clip for single-clip sessions).
    pub fn think_with_encoded_audio(
        &mut self,
        messages: &[FishOmniMessage],
        encoded_clips: &[Array],
        options: &FishOmniOptions,
    ) -> Result<FishOmniResponse> {
        let counts: Vec<usize> = encoded_clips
            .iter()
            .map(|a| a.dim(0).max(0) as usize)
            .collect();
        let prompt = format_chat_prompt(messages, &counts, options, Some(&self.tokenizer))?;
        let prompt_ids = self.tokenizer.encode(&prompt)?;
        if prompt_ids.is_empty() {
            return Err(SpeechError::Request("empty tokenized prompt".into()));
        }

        let audio_concat = if encoded_clips.is_empty() {
            let dtype = self.audio_encoder.proj2.weight.value.dtype();
            Array::zeros(&[0, self.config.audio_encoder_config.output_dim], dtype)
        } else if encoded_clips.len() == 1 {
            encoded_clips[0].clone()
        } else {
            let refs: Vec<&Array> = encoded_clips.iter().collect();
            ops::concatenate_axis(&refs, 0)
        };

        let ids_arr = prompt_tokens_to_input(&prompt_ids);
        let text_embeds = self.language_model.embed_tokens(&ids_arr)?;
        let inputs_embeds = splice_audio_embeddings(
            &prompt_ids,
            &text_embeds,
            self.config.audio_pad_token_id,
            &audio_concat,
        )?;
        inputs_embeds.eval();

        let max_ctx = (prompt_ids.len() + options.max_tokens + 64)
            .min(self.language_model.config.max_position_embeddings.max(1) as usize);
        let lm_cfg = &self.language_model.config;
        let mut kv_cache = KVCache::new(KVCacheConfig::new(
            lm_cfg.num_hidden_layers.max(1) as usize,
            max_ctx,
            lm_cfg.get_num_kv_heads().max(1) as usize,
            lm_cfg.get_head_dim().max(1) as usize,
        ));
        let mut mamba_cache = MambaCache::new(lm_cfg.num_hidden_layers.max(0) as usize);

        let mut gen_cfg = GenerationConfig::sampling(options.max_tokens, options.temperature)
            .with_top_k(options.top_k)
            .with_top_p(options.top_p)
            .with_min_p(0.0)
            .with_repetition_penalty(1.0)
            .with_stop_tokens(self.stop_tokens.clone());
        if options.temperature <= 0.0 {
            gen_cfg.do_sample = false;
        }
        if let Some(seed) = options.seed {
            gen_cfg = gen_cfg.with_seed(seed);
        }

        let output_tokens: Vec<u32> = if options.use_mtp
            && let Some(ref mut mtp) = self.mtp
        {
            let mut mtp_cache = mtp.create_cache(max_ctx);
            let out = generate_qwen3_next_mtp_embeddings_streaming(
                &mut self.language_model,
                mtp,
                &prompt_ids,
                inputs_embeds,
                gen_cfg.clone(),
                &mut kv_cache,
                &mut mamba_cache,
                &mut mtp_cache,
                Qwen3NextMtpConfig::default(),
                |_| true,
            )?;
            out.token_ids[prompt_ids.len()..].to_vec()
        } else {
            let (_h, logits) = self.language_model.forward_embeddings_with_cache(
                inputs_embeds,
                None,
                Some(&mut kv_cache),
                Some(&mut mamba_cache),
            )?;
            let mut sampler = gen_cfg.sampler(&prompt_ids);
            let mut generated = Vec::new();
            let lm = &mut self.language_model;
            decode_pipelined(
                &last_token_logits(&logits),
                &mut sampler,
                options.max_tokens,
                |input, _| {
                    let next_logits = lm.forward_with_cache(
                        input,
                        None,
                        Some(&mut kv_cache),
                        Some(&mut mamba_cache),
                    )?;
                    Ok(last_token_logits(&next_logits))
                },
                |token, _| {
                    if gen_cfg.is_stop_token(token) {
                        return ControlFlow::Break(());
                    }
                    generated.push(token);
                    ControlFlow::Continue(())
                },
            )
            .map_err(|e| SpeechError::Load(format!("fish_omni decode error: {e}")))?;
            generated
        };

        let mut raw_text = self.tokenizer.decode(&output_tokens)?;
        if options.enable_thinking && !raw_text.contains("<think>") && raw_text.contains("</think>")
        {
            raw_text = format!("<think>\n{raw_text}");
        }
        let mut parsed = parse_omni_response(&raw_text);
        parsed.tokens_generated = output_tokens.len();
        let _ = StopReason::StopToken;
        Ok(parsed)
    }
}

/// Replace `<|audio_pad|>` positions inside `text_embeds` (`[1, L, H]`) with
/// the rows of `audio_embeds` (`[K, H]`), preserving all text token embeddings.
pub(crate) fn splice_audio_embeddings(
    input_ids: &[u32],
    text_embeds: &Array,
    audio_pad_token_id: u32,
    audio_embeds: &Array,
) -> Result<Array> {
    let seq_len = input_ids.len();
    let expected = audio_embeds.dim(0).max(0) as usize;
    let pad_count = input_ids
        .iter()
        .filter(|&&id| id == audio_pad_token_id)
        .count();
    if pad_count != expected {
        return Err(SpeechError::Request(format!(
            "prompt contains {pad_count} <|audio_pad|> placeholders for {expected} encoded audio tokens"
        )));
    }
    if expected == 0 {
        return Ok(text_embeds.clone());
    }

    let dtype = text_embeds.dtype();
    let audio = audio_embeds.as_dtype(dtype);
    let mut parts: Vec<Array> = Vec::new();
    let mut text_start = 0usize;
    let mut audio_cursor = 0i32;

    let mut idx = 0usize;
    while idx < seq_len {
        if input_ids[idx] != audio_pad_token_id {
            idx += 1;
            continue;
        }
        if idx > text_start {
            parts.push(ops::slice_axis(
                text_embeds,
                1,
                text_start as i32,
                idx as i32,
            ));
        }
        let run_start = idx;
        while idx < seq_len && input_ids[idx] == audio_pad_token_id {
            idx += 1;
        }
        let run_len = (idx - run_start) as i32;
        let audio_slice = ops::slice_axis(&audio, 0, audio_cursor, audio_cursor + run_len)
            .reshape(&[1, run_len, -1]);
        parts.push(audio_slice);
        audio_cursor += run_len;
        text_start = idx;
    }
    if text_start < seq_len {
        parts.push(ops::slice_axis(
            text_embeds,
            1,
            text_start as i32,
            seq_len as i32,
        ));
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Ok(ops::concatenate_axis(&refs, 1))
}

fn sanitize_user_text(raw: &str, tokenizer: Option<&Tokenizer>) -> String {
    let mut clean = raw.to_owned();
    let static_specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        AUDIO_START_TAG,
        AUDIO_END_TAG,
        AUDIO_PAD_TAG,
    ];
    loop {
        let before = clean.len();
        for tok in static_specials {
            if clean.contains(tok) {
                clean = clean.replace(tok, "");
            }
        }
        if let Some(tok) = tokenizer {
            for added in tok.inner().get_added_tokens_decoder().values() {
                if added.special && !added.content.is_empty() && clean.contains(&added.content) {
                    clean = clean.replace(&added.content, "");
                }
            }
        }
        if clean.len() == before {
            break;
        }
    }
    clean
}

/// Format multi-turn conversation into ChatML following `chat_template.jinja`.
pub fn format_chat_prompt(
    messages: &[FishOmniMessage],
    audio_token_counts: &[usize],
    options: &FishOmniOptions,
    tokenizer: Option<&Tokenizer>,
) -> Result<String> {
    let mut out = String::new();
    let mut sys_body = options.system.clone().unwrap_or_default();
    if let Some(first) = messages.first()
        && first.role == "system"
    {
        if !sys_body.is_empty() && !first.content.is_empty() {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str(&first.content);
    }

    if !options.tools.is_empty() {
        out.push_str(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>",
        );
        for tool in &options.tools {
            out.push('\n');
            out.push_str(
                &serde_json::to_string(tool).map_err(|e| SpeechError::Config(e.to_string()))?,
            );
        }
        out.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call><|im_end|>\n");
        if !sys_body.trim().is_empty() {
            // Re-open or append directly per template: replace `<|im_end|>` above
            out.truncate(out.len() - "<|im_end|>\n".len());
            out.push_str("\n\n");
            out.push_str(sys_body.trim());
            out.push_str("<|im_end|>\n");
        }
    } else if !sys_body.trim().is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(sys_body.trim());
        out.push_str("<|im_end|>\n");
    }

    let mut clip_cursor = 0usize;
    let total_clips: usize = messages.iter().map(|m| m.audio_16k.len()).sum();
    let effective_counts: Vec<usize> = if audio_token_counts.is_empty() && total_clips == 0 {
        Vec::new()
    } else if audio_token_counts.len() == total_clips {
        audio_token_counts.to_vec()
    } else {
        return Err(SpeechError::Request(format!(
            "expected {total_clips} audio clip count(s), got {}",
            audio_token_counts.len()
        )));
    };

    for (idx, msg) in messages.iter().enumerate() {
        match msg.role.as_str() {
            "system" => {
                if idx != 0 {
                    return Err(SpeechError::Request(
                        "system message must appear first in FishOmni conversation".into(),
                    ));
                }
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                for _ in &msg.audio_16k {
                    let n = effective_counts[clip_cursor];
                    clip_cursor += 1;
                    out.push_str(AUDIO_START_TAG);
                    for _ in 0..n {
                        out.push_str(AUDIO_PAD_TAG);
                    }
                    out.push_str(AUDIO_END_TAG);
                }
                let clean = sanitize_user_text(msg.content.trim(), tokenizer);
                out.push_str(&clean);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                // Past turns drop `<think>...</think>` blocks per README / chat_template.jinja.
                let stripped = if let Some((_, after)) = msg.content.split_once("</think>") {
                    after.trim()
                } else {
                    msg.content.trim()
                };
                out.push_str("<|im_start|>assistant\n");
                out.push_str(stripped);
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>user\n<tool_response>\n");
                out.push_str(msg.content.trim());
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            other => {
                return Err(SpeechError::Request(format!(
                    "unsupported FishOmni chat role `{other}`"
                )));
            }
        }
    }

    if options.enable_thinking {
        out.push_str("<|im_start|>assistant\n<think>\n");
    } else {
        out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
    Ok(out)
}

/// Split generated assistant text into optional `<think>` reasoning, visible
/// spoken reply, and any XML `<tool_call>` invocations.
pub fn parse_omni_response(raw: &str) -> FishOmniResponse {
    let (thinking, rest) = if let Some(after_start) = raw.strip_prefix("<think>") {
        if let Some((think, tail)) = after_start.split_once("</think>") {
            let t = think.trim();
            ((!t.is_empty()).then(|| t.to_owned()), tail.trim())
        } else {
            (Some(after_start.trim().to_owned()), "")
        }
    } else if let Some((before, tail)) = raw.split_once("</think>") {
        let t = before.trim();
        ((!t.is_empty()).then(|| t.to_owned()), tail.trim())
    } else {
        (None, raw.trim())
    };

    let mut tool_calls = Vec::new();
    let mut visible = String::new();
    let mut cursor = rest;
    while let Some((before, after_open)) = cursor.split_once("<tool_call>") {
        visible.push_str(before);
        if let Some((block, after_close)) = after_open.split_once("</tool_call>") {
            if let Some(parsed) = parse_tool_call_block(block) {
                tool_calls.push(parsed);
            }
            cursor = after_close;
        } else {
            break;
        }
    }
    visible.push_str(cursor);

    FishOmniResponse {
        raw_text: raw.to_owned(),
        thinking,
        text: visible.trim().to_owned(),
        tool_calls,
        tokens_generated: 0,
    }
}

fn parse_tool_call_block(block: &str) -> Option<FishToolCall> {
    let (_, after_fn) = block.split_once("<function=")?;
    let (name, body) = after_fn.split_once('>')?;
    let body = body.split("</function>").next().unwrap_or(body);
    let mut arguments = BTreeMap::new();
    let mut cur = body;
    while let Some((_, after_param)) = cur.split_once("<parameter=") {
        let Some((p_name, after_gt)) = after_param.split_once('>') else {
            break;
        };
        let Some((p_val, after_end)) = after_gt.split_once("</parameter>") else {
            break;
        };
        arguments.insert(p_name.trim().to_owned(), p_val.trim().to_owned());
        cur = after_end;
    }
    Some(FishToolCall {
        name: name.trim().to_owned(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::transforms;

    #[test]
    fn chat_prompt_strips_prior_thinking_and_sanitizes_special_tokens() {
        let msgs = vec![
            FishOmniMessage::user_audio(vec![0.0; 16_000], "hello <|audio_pad|> world"),
            FishOmniMessage::assistant("<think>secret thought</think>\nFirst answer."),
            FishOmniMessage::user_text("Follow-up <|im_end|>"),
        ];
        let opts = FishOmniOptions {
            system: Some("Be concise.".into()),
            enable_thinking: true,
            ..FishOmniOptions::default()
        };
        let prompt = format_chat_prompt(&msgs, &[13], &opts, None).unwrap();
        assert!(!prompt.contains("secret thought"));
        assert!(prompt.contains("First answer."));
        assert!(prompt.contains("<|audio_start|>"));
        assert_eq!(prompt.matches(AUDIO_PAD_TAG).count(), 13);
        assert!(prompt.contains("hello  world"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn parse_response_extracts_think_and_tool_calls() {
        let raw = "<think>\nChecking weather.\n</think>\nSure, checking now.\n\
                   <tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_omni_response(raw);
        assert_eq!(parsed.thinking.as_deref(), Some("Checking weather."));
        assert_eq!(parsed.text, "Sure, checking now.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0]
                .arguments
                .get("city")
                .map(String::as_str),
            Some("Tokyo")
        );
    }

    #[test]
    fn splice_audio_embeddings_replaces_exact_audio_pad_spans() {
        let pad = 248_076u32;
        let ids = vec![10, 20, pad, pad, pad, 30, pad, pad, 40];
        // Text rows filled with 1.0, audio rows filled with 2.0..6.0
        let text = Array::from_f32_slice(&vec![1.0f32; ids.len() * 4], &[1, ids.len() as i32, 4]);
        let audio_data: Vec<f32> = (0..5)
            .flat_map(|row| std::iter::repeat_n((row + 2) as f32, 4))
            .collect();
        let audio = Array::from_f32_slice(&audio_data, &[5, 4]);
        let out = splice_audio_embeddings(&ids, &text, pad, &audio).unwrap();
        transforms::eval([&out]).unwrap();
        assert_eq!(out.shape(), &[1, ids.len() as i32, 4]);
        let flat = out.as_slice::<f32>().to_vec();
        // Positions: 0,1 text(1.0); 2,3,4 audio(2,3,4); 5 text(1.0); 6,7 audio(5,6); 8 text(1.0)
        assert_eq!(flat[0], 1.0);
        assert_eq!(flat[4], 1.0);
        assert_eq!(flat[2 * 4], 2.0);
        assert_eq!(flat[4 * 4], 4.0);
        assert_eq!(flat[5 * 4], 1.0);
        assert_eq!(flat[6 * 4], 5.0);
        assert_eq!(flat[7 * 4], 6.0);
        assert_eq!(flat[8 * 4], 1.0);
    }
}
