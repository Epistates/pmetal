//! Constraint compilation, chat templating, media preparation, tokenization, and param validation.

#[allow(unused_imports)]
use super::*;

impl InferenceEngine {
    /// Compile `spec` into a constraint for a generation that continues
    /// `prompt`. `thinks` says the model reasons before it answers.
    ///
    /// Compiling a grammar is CPU work (the first call also builds the
    /// compiler for the tokenizer: a few hundred milliseconds for a large
    /// vocabulary), so it runs off the async threads.
    ///
    /// # Errors
    ///
    /// A 400 naming the compiler's complaint when the grammar is not
    /// supported; a 500 if the tokenizer cannot be put in grammar form.
    pub async fn compile_constraint(
        &self,
        spec: crate::structured::ConstraintSpec,
        prompt: &[u32],
        thinks: bool,
    ) -> ServeResult<crate::structured::Constraint> {
        let grammar_cell = Arc::clone(&self.grammar);
        let vocab_cell = Arc::clone(&self.vocab);
        let tokenizer = Arc::clone(&self.tokenizer);
        let model_vocab = self.model_vocab;
        let stop_token_ids = self.stop_token_ids.clone();
        let prompt = prompt.to_vec();
        tokio::task::spawn_blocking(move || {
            let factory = grammar_cell
                .get_or_init(|| {
                    let vocab = vocab_cell
                        .get_or_init(|| {
                            crate::vocab::ByteVocab::from_tokenizer(&tokenizer).map(Arc::new)
                        })
                        .clone()
                        .ok_or_else(|| {
                            "the tokenizer's vocabulary has no byte spelling to build a grammar on"
                                .to_string()
                        })?;
                    crate::structured::GrammarFactory::new(
                        Arc::clone(&tokenizer),
                        &vocab,
                        model_vocab,
                        &stop_token_ids,
                    )
                    .map(Arc::new)
                })
                .clone()
                .map_err(ServeError::Internal)?;
            factory
                .compile(&spec, &tokenizer, &prompt, thinks)
                .map_err(|why| {
                    ServeError::invalid_with_code(
                        "response_format",
                        "invalid_json_schema",
                        format!("the grammar could not be compiled: {why}"),
                    )
                })
        })
        .await
        .map_err(|e| ServeError::Internal(e.to_string()))?
    }

    /// The control token whose text is `text`, if the vocabulary has one.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.tokenizer.inner().token_to_id(text)
    }

    /// The tool-call family the model's chat template writes, if it knows
    /// tools. A model whose template does not still gets Hermes-style
    /// `<tool_call>` parsing, the convention most tool-trained models share.
    pub fn tool_format(&self) -> crate::tools::ToolFormat {
        crate::tools::ToolFormat::detect(&self.chat_template)
            .unwrap_or(crate::tools::ToolFormat::Hermes)
    }

    /// Whether this model's chat template supports mid-chat
    /// `{"role": "system", "tools": [...]}` injection without mutating earlier
    /// prompt tokens.
    pub fn supports_dynamic_tools(&self) -> bool {
        crate::dynamic_tools::template_supports_dynamic_tools(&self.chat_template)
    }

    /// Borrow the loaded model's chat template.
    pub fn chat_template(&self) -> &pmetal_data::chat_templates::ChatTemplate {
        &self.chat_template
    }

    /// Format chat messages using the detected template.
    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        self.format_chat_with_tools(messages, None)
    }

    /// Format chat messages with optional tool definitions. The chat template
    /// injects tool definitions into the system prompt using the model-specific
    /// format — Qwen, Llama 3.1+, Mistral v3+, and ChatML support this natively;
    /// other templates fall through to a generic ChatML-style injection.
    pub fn format_chat_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
    ) -> String {
        let msgs = Self::template_messages(messages);
        // apply_inference prefers the upstream Jinja template when present, so
        // tool definitions land in the exact shape the model was trained on.
        let formatted = self.chat_template.apply_inference(&msgs, false, tools);
        formatted.text
    }

    /// Format chat messages with tool definitions and chat template kwargs
    /// (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, …), as
    /// `apply_chat_template(messages, tools=tools, add_generation_prompt=True,
    /// **kwargs)` renders them.
    ///
    /// A kwarg the template does not read is ignored, as it is there. A
    /// value the template refuses (its own `raise_exception`), or a
    /// `reasoning_effort` outside the levels a model documents, is a bad
    /// request.
    pub fn format_chat_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
        kwargs: &pmetal_data::chat_templates::ChatTemplateKwargs,
    ) -> ServeResult<String> {
        self.chat_template
            .check_reasoning_effort_level(kwargs)
            .map_err(|e| ServeError::BadRequest(e.to_string()))?;
        let msgs = Self::template_messages(messages);
        self.chat_template
            .apply_inference_with_kwargs(&msgs, tools, kwargs)
            .map(|formatted| formatted.text)
            .map_err(|e| ServeError::BadRequest(e.to_string()))
    }

    /// Whether the model thinks under these chat template kwargs: its
    /// template has a thinking control or block and `enable_thinking` is not
    /// `false`.
    pub fn thinks_with(&self, kwargs: &pmetal_data::chat_templates::ChatTemplateKwargs) -> bool {
        self.chat_template.thinks_with(kwargs)
    }

    /// The output budget for a request that sets none: the model's
    /// recommendation ([`pmetal_data::inference_config::default_max_tokens`]:
    /// `generation_config.json`, else 32768 tokens for a thinking model,
    /// else 256), within the context window and this server's
    /// `--max-seq-len` once the prompt's `prompt_len` tokens are in.
    pub fn default_max_tokens(&self, thinking: bool, prompt_len: usize) -> usize {
        pmetal_data::inference_config::default_max_tokens(&self.model_path, thinking)
            .for_prompt(prompt_len, Some(self.context_tokens))
    }

    /// How many tokens can be generated after a `prompt_len`-token prompt:
    /// the context that is left.
    ///
    /// # Errors
    ///
    /// `context_length_exceeded` when the prompt alone fills the context.
    pub fn room_after(&self, prompt_len: usize) -> ServeResult<usize> {
        Self::room_after_in_context(prompt_len, self.effective_context_limit())
    }

    fn effective_context_limit(&self) -> usize {
        // The ANE engine is compiled for a context of at most
        // `--ane-max-seq-len` tokens.
        match self.backend {
            PreferredGenerationBackend::Ane => self.context_tokens.min(self.ane_max_seq_len),
            PreferredGenerationBackend::Gpu => self.context_tokens,
        }
    }

    pub(crate) fn room_after_in_context(prompt_len: usize, context: usize) -> ServeResult<usize> {
        if prompt_len >= context {
            return Err(ServeError::ContextLength(format!(
                "This model's maximum context length is {context} tokens. However, your messages \
                 resulted in {prompt_len} tokens. Please reduce the length of the messages."
            )));
        }
        Ok(context - prompt_len)
    }

    /// The sampling a request gets for every parameter it leaves out: the
    /// model maker's recommendation for `thinking` or non-thinking mode,
    /// else `generation_config.json` with transformers' defaults (see
    /// [`pmetal_data::inference_config::load_sampling_defaults`]).
    pub fn sampling_defaults(
        &self,
        thinking: bool,
    ) -> pmetal_data::inference_config::SamplingDefaults {
        pmetal_data::inference_config::load_sampling_defaults(
            &self.model_path,
            pmetal_data::inference_config::SamplingMode::Auto,
            thinking,
        )
    }

    pub(super) fn template_messages(
        messages: &[ChatMessage],
    ) -> Vec<pmetal_data::chat_templates::Message> {
        messages
            .iter()
            .map(|m| crate::media::template_message(m, None))
            .collect()
    }

    /// Whether the model reads images and videos.
    pub fn accepts_media(&self) -> bool {
        !matches!(self.vision, Vision::Unsupported(_))
    }

    /// Turn a chat request into a prompt to generate from.
    ///
    /// A text-only conversation is formatted with the chat template and
    /// tokenized. One whose messages carry images or videos (see
    /// [`crate::media`]) is checked against the model, rendered by the
    /// model's own chat template with each image and video an item of its
    /// message, and preprocessed by the checkpoint's processor, which also
    /// expands each placeholder to the media's token run.
    ///
    /// `kwargs` are the request's chat template kwargs, as
    /// [`format_chat_with_kwargs`](Self::format_chat_with_kwargs) takes them.
    ///
    /// Errors with a 400 when the model reads no images, when a part is
    /// unusable, when the template refuses a kwarg, or when the expanded
    /// prompt does not fit in the context.
    pub async fn prepare_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[pmetal_data::chat_templates::ToolDefinition]>,
        kwargs: &pmetal_data::chat_templates::ChatTemplateKwargs,
    ) -> ServeResult<PreparedPrompt> {
        if !crate::media::has_media(messages) {
            let prompt = self.format_chat_with_kwargs(messages, tools, kwargs)?;
            return Ok(PreparedPrompt::from_tokens(self.tokenize(&prompt)?));
        }
        self.chat_template
            .check_reasoning_effort_level(kwargs)
            .map_err(|e| ServeError::BadRequest(e.to_string()))?;
        if let Vision::Unsupported(why) = &self.vision {
            return Err(ServeError::BadRequest(format!(
                "model '{}' does not accept images or videos: {why}",
                self.model_id
            )));
        }
        if self.backend == PreferredGenerationBackend::Ane {
            return Err(ServeError::unsupported(
                "messages",
                "the ANE engine (--ane) reads text only",
            ));
        }
        let mut chat = crate::media::split_messages(messages)?;
        let sources = chat.media;
        let has_audio = sources
            .iter()
            .any(|s| matches!(s, crate::media::MediaSource::Audio(_)));
        if has_audio && !matches!(self.vision, Vision::MiniCpmO { .. }) {
            return Err(ServeError::BadRequest(format!(
                "model '{}' does not accept audio inputs",
                self.model_id
            )));
        }
        // For MiniCPM-o, expand each video content part to N image placeholders
        // matching the ~1 fps (max 64) frame sampling used during preprocessing.
        if matches!(self.vision, Vision::MiniCpmO { .. }) {
            const MAX_MINICPMO_VIDEO_FRAMES: usize = 64;
            let mut video_counts = sources.iter().filter_map(|s| match s {
                crate::media::MediaSource::Video { frames, fps } => {
                    let rate = fps.unwrap_or(24.0).max(1.0);
                    let stride = rate.round().max(1.0) as usize;
                    let mut n = frames.len().div_ceil(stride).min(MAX_MINICPMO_VIDEO_FRAMES);
                    if n == 0 && !frames.is_empty() {
                        n = 1;
                    }
                    Some(n)
                }
                _ => None,
            });
            for msg in &mut chat.messages {
                if let Some(parts) = msg.parts.take() {
                    let mut expanded = Vec::with_capacity(parts.len());
                    for part in parts {
                        if matches!(part, pmetal_data::chat_templates::ContentPart::Video) {
                            let count = video_counts.next().unwrap_or(1);
                            expanded.extend(std::iter::repeat_n(
                                pmetal_data::chat_templates::ContentPart::Image,
                                count,
                            ));
                        } else {
                            expanded.push(part);
                        }
                    }
                    msg.parts = Some(expanded);
                }
            }
        }
        let text = self
            .chat_template
            .render_inference_jinja_with_kwargs(&chat.messages, tools, kwargs)
            .map_err(|e| {
                ServeError::BadRequest(format!(
                    "the model's chat template could not place the media: {e}"
                ))
            })?;
        let media_digest = compute_media_sources_digest(&sources);
        let (input_ids, media) = match &self.vision {
            Vision::Qwen3_5 { processor, config } => {
                let processor = processor.clone();
                let merge_size = config.vision.spatial_merge_size;
                let (text, images, videos) = tokio::task::spawn_blocking(move || {
                    let mut images = Vec::new();
                    let mut videos = Vec::new();
                    for media in crate::media::decode_media(&sources)? {
                        match media {
                            crate::media::DecodedMedia::Image(image) => images.push(
                                processor
                                    .preprocess_image(&image)
                                    .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?,
                            ),
                            crate::media::DecodedMedia::Video(video) => videos.push(
                                processor
                                    .preprocess_video(&video)
                                    .map_err(|e| ServeError::BadRequest(format!("video: {e}")))?,
                            ),
                            _ => {}
                        }
                    }
                    let text = pmetal_data::qwen_vl_processing::expand_placeholders(
                        &text, &images, &videos, merge_size,
                    )
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((text, images, videos))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::Qwen3_5 { images, videos },
                )
            }
            Vision::Mllama {
                processor,
                image_token_id,
            } => {
                if sources
                    .iter()
                    .any(|s| matches!(s, crate::media::MediaSource::Video { .. }))
                {
                    return Err(ServeError::BadRequest(format!(
                        "model '{}' reads images, not videos",
                        self.model_id
                    )));
                }
                let input_ids = self.tokenize(&text)?;
                let processor = processor.clone();
                let image_token_id = *image_token_id;
                tokio::task::spawn_blocking(move || {
                    let images: Vec<RgbImage> = crate::media::decode_media(&sources)?
                        .into_iter()
                        .filter_map(|media| match media {
                            crate::media::DecodedMedia::Image(image) => Some(image),
                            _ => None,
                        })
                        .collect();
                    let num_tiles = images
                        .iter()
                        .map(|image| processor.num_tiles(image.height(), image.width()))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?;
                    let cross_attention_mask = mllama_cross_attention_mask(
                        &input_ids,
                        image_token_id,
                        &num_tiles,
                        processor.config().max_image_tiles,
                    )
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((
                        input_ids,
                        PromptMedia::Mllama {
                            processor,
                            images,
                            cross_attention_mask,
                        },
                    ))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??
            }
            Vision::Glimmer(tokens) => {
                let tokens = *tokens;
                let path = self.model_path.clone();
                let (text, plan) = tokio::task::spawn_blocking(move || {
                    let plan = crate::media::plan_glimmer_media(&sources, &path, tokens)?;
                    let expanded = plan
                        .expand(&text)
                        .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((expanded, plan))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                let ids = self.tokenize(&text)?;
                // Check token layout and context budget BEFORE decoding any selected RGB pixels.
                let plan = plan.admit(tokens, &ids, self.effective_context_limit())?;
                let items = tokio::task::spawn_blocking(move || {
                    crate::media::decode_glimmer_selected(plan)
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (ids, PromptMedia::Glimmer { items })
            }
            Vision::Inkling2 { processor } => {
                if sources
                    .iter()
                    .any(|s| matches!(s, crate::media::MediaSource::Video { .. }))
                {
                    return Err(ServeError::BadRequest(format!(
                        "model '{}' reads images, not videos",
                        self.model_id
                    )));
                }
                let processor = processor.clone();
                let (text, images, image_token_id) = tokio::task::spawn_blocking(move || {
                    let mut processed = Vec::new();
                    for media in crate::media::decode_media(&sources)? {
                        if let crate::media::DecodedMedia::Image(image) = media {
                            let item = processor
                                .process_rgb(
                                    image.width() as usize,
                                    image.height() as usize,
                                    image.as_raw(),
                                )
                                .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?;
                            processed.push(item);
                        }
                    }
                    let counts: Vec<usize> = processed.iter().map(|i| i.num_tokens).collect();
                    let expanded =
                        expand_image_placeholders(&text, &processor.image_token, &counts)
                            .map_err(ServeError::BadRequest)?;
                    Ok::<_, ServeError>((expanded, processed, processor.image_token_id))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::Inkling2 {
                        images,
                        image_token_id,
                    },
                )
            }
            Vision::Gemma4 { processor, config } => {
                if sources
                    .iter()
                    .any(|s| matches!(s, crate::media::MediaSource::Video { .. }))
                {
                    return Err(ServeError::BadRequest(format!(
                        "model '{}' reads images, not videos",
                        self.model_id
                    )));
                }
                let processor = processor.clone();
                let image_token_id = config.image_token_id;
                let config = config.clone();
                let (text, images, processor) = tokio::task::spawn_blocking(move || {
                    let images: Vec<RgbImage> = crate::media::decode_media(&sources)?
                        .into_iter()
                        .filter_map(|media| match media {
                            crate::media::DecodedMedia::Image(image) => Some(image),
                            _ => None,
                        })
                        .collect();
                    let counts = images
                        .iter()
                        .map(|image| processor.soft_token_count(image.height(), image.width()))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?;
                    let expanded = expand_gemma4_image_placeholders(
                        &text,
                        &counts,
                        &config.boi_token,
                        &config.image_token,
                        &config.eoi_token,
                    )
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?;
                    Ok::<_, ServeError>((expanded, images, processor))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::Gemma4 {
                        processor,
                        images,
                        image_token_id,
                    },
                )
            }
            Vision::MiniCpmO { image_config } => {
                let img_cfg = image_config.clone();
                let special_ids = MiniCpmSpecialTokenIds::from_tokenizer(&self.tokenizer, &img_cfg)
                    .map_err(|e| ServeError::Internal(e.to_string()))?;
                let (text, images, audios) = tokio::task::spawn_blocking(move || {
                    const MAX_MINICPMO_VIDEO_FRAMES: usize = 64;
                    let mut images = Vec::new();
                    let mut audios = Vec::new();
                    for media in crate::media::decode_media(&sources)? {
                        match media {
                            crate::media::DecodedMedia::Image(image) => {
                                images.push(
                                    pmetal_data::minicpm_image::preprocess_minicpm_image(
                                        &image, &img_cfg, None,
                                    )
                                    .map_err(|e| ServeError::BadRequest(format!("image: {e}")))?,
                                );
                            }
                            crate::media::DecodedMedia::Video(video) => {
                                let rate = video.fps.unwrap_or(24.0).max(1.0);
                                let stride = rate.round().max(1.0) as usize;
                                let mut count = 0usize;
                                for (idx, frame) in video.frames.iter().enumerate() {
                                    if idx % stride == 0 {
                                        images.push(
                                            pmetal_data::minicpm_image::preprocess_minicpm_image(
                                                frame,
                                                &img_cfg,
                                                Some(1),
                                            )
                                            .map_err(
                                                |e| {
                                                    ServeError::BadRequest(format!(
                                                        "video frame: {e}"
                                                    ))
                                                },
                                            )?,
                                        );
                                        count += 1;
                                        if count >= MAX_MINICPMO_VIDEO_FRAMES {
                                            break;
                                        }
                                    }
                                }
                                if count == 0
                                    && let Some(first) = video.frames.first()
                                {
                                    images.push(
                                        pmetal_data::minicpm_image::preprocess_minicpm_image(
                                            first,
                                            &img_cfg,
                                            Some(1),
                                        )
                                        .map_err(|e| {
                                            ServeError::BadRequest(format!("video frame: {e}"))
                                        })?,
                                    );
                                }
                            }
                            crate::media::DecodedMedia::Audio(samples) => {
                                audios.push(samples);
                            }
                        }
                    }
                    let expanded = if !images.is_empty() {
                        pmetal_data::minicpm_image::expand_minicpm_image_placeholders(
                            &text, &images, &img_cfg,
                        )
                        .map_err(|e| ServeError::BadRequest(e.to_string()))?
                    } else {
                        text
                    };
                    let expanded = if !audios.is_empty() {
                        let counts: Vec<usize> = audios
                            .iter()
                            .map(|clip| {
                                pmetal_data::minicpm_image::minicpm_audio_token_count(
                                    clip.len(),
                                    16_000,
                                    10,
                                )
                            })
                            .collect();
                        pmetal_data::minicpm_image::expand_minicpm_audio_placeholders(
                            &expanded, &counts, true, 10,
                        )
                        .map_err(|e| ServeError::BadRequest(e.to_string()))?
                    } else {
                        expanded
                    };
                    Ok::<_, ServeError>((expanded, images, audios))
                })
                .await
                .map_err(|e| ServeError::Internal(e.to_string()))??;
                (
                    self.tokenize(&text)?,
                    PromptMedia::MiniCpmO {
                        images,
                        audios,
                        special_ids,
                    },
                )
            }
            Vision::Unsupported(_) => unreachable!("refused above"),
        };
        // Apply the same model and server limits as sampling_params.
        self.room_after(input_ids.len())?;
        Ok(PreparedPrompt {
            input_ids,
            media: Some(Arc::new(media)),
            media_digest,
            cache_salt: 0,
            cache_why: None,
            cached_tokens: None,
        })
    }

    /// Tokenize a prompt string.
    pub fn tokenize(&self, text: &str) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode(text)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Tokenize text that may name control tokens (`<|im_end|>`) as the
    /// tokens they are.
    pub fn tokenize_with_special_tokens(&self, text: &str) -> ServeResult<Vec<u32>> {
        self.tokenizer
            .encode_with_special_tokens(text)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Decode token IDs back to text.
    pub fn decode(&self, tokens: &[u32]) -> ServeResult<String> {
        self.tokenizer
            .decode(tokens)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Decode token IDs back to text while preserving special tokens.
    pub fn decode_with_special_tokens(&self, tokens: &[u32]) -> ServeResult<String> {
        self.tokenizer
            .decode_with_special_tokens(tokens)
            .map_err(|e| ServeError::Tokenizer(e.to_string()))
    }

    /// Validate sampling parameters, returning an error for any out-of-range value.
    ///
    /// Deliberately does not error on `max_tokens > max_seq_len` — the engine
    /// clamps silently, matching OpenAI behaviour.
    pub(super) fn validate_params(params: &SamplingParams, _max_seq_len: usize) -> ServeResult<()> {
        if params.max_tokens == 0 && params.prompt_logprobs_top_n.is_none() {
            return Err(ServeError::BadRequest("max_tokens must be >= 1".into()));
        }
        if params.temperature < 0.0 || !params.temperature.is_finite() {
            return Err(ServeError::BadRequest(
                "temperature must be >= 0.0 and finite".into(),
            ));
        }
        if let Some(top_p) = params.top_p {
            if top_p <= 0.0 || top_p > 1.0 || !top_p.is_finite() {
                return Err(ServeError::BadRequest("top_p must be in (0.0, 1.0]".into()));
            }
        }
        if let Some(min_p) = params.min_p {
            if !(0.0..1.0).contains(&min_p) || !min_p.is_finite() {
                return Err(ServeError::BadRequest("min_p must be in [0.0, 1.0)".into()));
            }
        }
        if let Some(rp) = params.repetition_penalty {
            if rp <= 0.0 || !rp.is_finite() {
                return Err(ServeError::BadRequest(
                    "repetition_penalty must be > 0.0".into(),
                ));
            }
        }
        if let Some(fp) = params.frequency_penalty {
            if !fp.is_finite() {
                return Err(ServeError::BadRequest(
                    "frequency_penalty must be finite".into(),
                ));
            }
        }
        if let Some(pp) = params.presence_penalty {
            if !pp.is_finite() {
                return Err(ServeError::BadRequest(
                    "presence_penalty must be finite".into(),
                ));
            }
        }
        if let Some((token, bias)) = params
            .logit_bias
            .iter()
            .find(|(_, bias)| !(-100.0..=100.0).contains(bias))
        {
            return Err(ServeError::BadRequest(format!(
                "logit_bias for token {token} must be in [-100, 100], got {bias}"
            )));
        }
        Ok(())
    }

    /// Whether this engine supports grammar-constrained decoding (`false` on ANE).
    pub fn supports_constraints(&self) -> bool {
        self.backend != PreferredGenerationBackend::Ane
    }

    /// Validate sampling parameters against this engine's serving limits and
    /// its backend: the ANE cannot report log-probabilities or apply a
    /// grammar, so a request that needs either is refused, not run on the GPU
    /// behind the operator's back.
    pub fn validate_sampling_params(&self, params: &SamplingParams) -> ServeResult<()> {
        Self::validate_params(params, self.max_seq_len)?;
        if self.backend == PreferredGenerationBackend::Ane {
            if params.logprobs_top_n.is_some() || params.prompt_logprobs_top_n.is_some() {
                return Err(ServeError::unsupported(
                    "logprobs",
                    "the ANE engine (--ane) does not report log-probabilities",
                ));
            }
            if params.constraint.is_some() {
                return Err(ServeError::unsupported(
                    "response_format",
                    "the ANE engine (--ane) cannot constrain its output to a grammar",
                ));
            }
        }
        Ok(())
    }

    /// Build a `GenerationConfig` from API request sampling parameters.
    ///
    /// Temperature == 0.0 or unset maps to greedy decoding (`do_sample = false`).
    /// All stop tokens (engine-level + per-request) are merged into the config.
    /// `max_tokens` is silently clamped to `max_seq_len` (matches OpenAI behaviour).
    pub fn build_generation_config(&self, params: &SamplingParams) -> GenerationConfig {
        build_generation_config_from_parts(&self.stop_token_ids, self.max_seq_len, params)
    }

    /// OpenAI's `finish_reason` for a finished generation: `length` when the
    /// length limit ended it, and `stop` for every other end. OpenAI's set
    /// (`stop`, `length`, `tool_calls`, `content_filter`, `function_call`)
    /// has nothing closer for a stop token or a deliberate stop.
    pub(super) fn finish_reason(output: &GenerationOutput) -> String {
        if output.stop_reason.ends_at_length_limit() {
            "length".to_string()
        } else {
            "stop".to_string()
        }
    }

    pub(super) fn build_metrics(
        start: Instant,
        prompt_tokens: usize,
        completion_tokens: usize,
        first_token_time_ms: Option<f64>,
    ) -> RequestMetrics {
        let total_latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        let tokens_per_second = if total_latency_ms > 0.0 {
            completion_tokens as f64 / (total_latency_ms / 1000.0)
        } else {
            0.0
        };

        RequestMetrics {
            first_token_latency_ms: first_token_time_ms.unwrap_or(total_latency_ms),
            total_latency_ms,
            tokens_per_second,
            prompt_tokens,
            cached_prompt_tokens: 0,
            completion_tokens,
            speculative: None,
            exactness: crate::contracts::ExactnessCertificate::default(),
        }
    }
}

/// Deterministic SHA-256 digest over preprocessed request media sources in prompt order.
fn compute_media_sources_digest(sources: &[crate::media::MediaSource]) -> Option<[u8; 32]> {
    if sources.is_empty() {
        return None;
    }
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update((sources.len() as u64).to_le_bytes());
    for source in sources {
        match source {
            crate::media::MediaSource::Image(payload) => {
                hasher.update([1u8]);
                hasher.update(crate::media::VisionImageCache::key_for(payload.as_bytes()));
            }
            crate::media::MediaSource::Video { frames, fps } => {
                hasher.update([2u8]);
                hasher.update((frames.len() as u64).to_le_bytes());
                hasher.update([u8::from(fps.is_some())]);
                hasher.update(fps.map_or(0u64, f64::to_bits).to_le_bytes());
                for frame in frames {
                    hasher.update(crate::media::VisionImageCache::key_for(frame.as_bytes()));
                }
            }
            crate::media::MediaSource::Audio(payload) => {
                hasher.update([3u8]);
                hasher.update(crate::media::VisionImageCache::key_for(payload.as_bytes()));
            }
        }
    }
    Some(hasher.finalize().into())
}
