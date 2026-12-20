//! End-to-end workload benchmark runner (inference and training).

#[allow(unused_imports)]
use super::*;

#[expect(clippy::too_many_arguments, reason = "one argument per CLI flag")]
pub(crate) async fn run_workload_benchmark(
    model_id: &str,
    dataset_id: &str,
    experts_dir: Option<&str>,
    prompt_samples: usize,
    max_prompt_tokens: usize,
    inference_context: WorkloadInferenceContext,
    decode_steps: usize,
    inference_warmup_passes: usize,
    inference_session_repeats: usize,
    inference_repeats: usize,
    train_samples: usize,
    train_steps: usize,
    batch_size: usize,
    max_seq_len: usize,
    output: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    run_workload_benchmark_internal(
        None,
        model_id,
        dataset_id,
        experts_dir,
        prompt_samples,
        max_prompt_tokens,
        inference_context,
        decode_steps,
        inference_warmup_passes,
        inference_session_repeats,
        inference_repeats,
        train_samples,
        train_steps,
        batch_size,
        max_seq_len,
        output,
        json,
    )
    .await
}

pub(crate) async fn run_workload_benchmark_preset(
    preset: WorkloadBenchmarkPreset,
    inference_warmup_passes: usize,
    inference_session_repeats: usize,
    experts_dir: Option<&str>,
    output: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    let config = workload_preset_config(preset);
    run_workload_benchmark_internal(
        Some(preset_label(config.preset).to_string()),
        config.model_id,
        config.dataset_id,
        experts_dir,
        config.prompt_samples,
        config.max_prompt_tokens,
        config.inference_context,
        config.decode_steps,
        inference_warmup_passes,
        inference_session_repeats,
        config.inference_repeats,
        config.train_samples,
        config.train_steps,
        config.batch_size,
        config.max_seq_len,
        output,
        json,
    )
    .await
}

#[expect(clippy::too_many_arguments, reason = "one argument per CLI flag")]
pub(super) async fn run_workload_benchmark_internal(
    preset: Option<String>,
    model_id: &str,
    dataset_id: &str,
    experts_dir: Option<&str>,
    prompt_samples: usize,
    max_prompt_tokens: usize,
    inference_context: WorkloadInferenceContext,
    decode_steps: usize,
    inference_warmup_passes: usize,
    inference_session_repeats: usize,
    inference_repeats: usize,
    train_samples: usize,
    train_steps: usize,
    batch_size: usize,
    max_seq_len: usize,
    output: Option<&Path>,
    json: bool,
) -> anyhow::Result<()> {
    let watch = ConditionsWatch::start();
    let device = workload_benchmark_device()?;
    let model_path = resolve_workload_model_path(model_id).await?;
    let dataset_path = pmetal_trainer::resolve_dataset_path(dataset_id).await?;
    let chat_template = pmetal_data::chat_templates::detect_chat_template(&model_path, model_id);
    let text_samples = load_workload_text_samples(&dataset_path, &chat_template)?;

    let selected_inference_samples: Vec<TextSample> = text_samples
        .iter()
        .filter(|sample| !benchmark_prompt_text(sample).is_empty())
        .take(prompt_samples)
        .cloned()
        .collect();
    let selected_training_samples: Vec<TextSample> = text_samples
        .iter()
        .filter(|sample| !sample.text.trim().is_empty())
        .take(train_samples)
        .cloned()
        .collect();

    let inference_prompt_len = resolve_workload_inference_prompt_len(
        &model_path,
        &selected_inference_samples,
        max_prompt_tokens,
        inference_context,
        decode_steps,
    );
    let inference = benchmark_real_inference(
        &model_path,
        experts_dir,
        &selected_inference_samples,
        inference_prompt_len
            .as_ref()
            .map(|selection| selection.effective_max_prompt_tokens)
            .unwrap_or(max_prompt_tokens),
        inference_prompt_len
            .as_ref()
            .map(|selection| {
                resolved_workload_inference_context_from_str(&selection.context_source)
                    .unwrap_or(ResolvedWorkloadInferenceContext::Prompt)
            })
            .unwrap_or(ResolvedWorkloadInferenceContext::Prompt),
        decode_steps,
        inference_warmup_passes,
        inference_session_repeats,
        inference_repeats,
    );
    let training = benchmark_real_training(
        model_id,
        &model_path,
        &selected_training_samples,
        train_steps,
        batch_size,
        max_seq_len,
    )
    .await;
    let (training_seq_len, training) = match training {
        Ok((selection, section)) => (selection, section),
        Err(error) => (
            empty_training_seq_len_selection(max_seq_len),
            WorkloadBenchmarkSection::Failed {
                error: error.to_string(),
            },
        ),
    };
    let inference_prompt_len = match inference_prompt_len {
        Ok(selection) => selection,
        Err(error) => {
            tracing::warn!(
                error = %error,
                requested_max_prompt_tokens = max_prompt_tokens,
                "failed to auto-resolve inference prompt length, falling back to requested limit"
            );
            empty_prompt_len_selection(max_prompt_tokens)
        }
    };

    let report = WorkloadBenchmarkReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        generated_at_unix_ms: now_unix_ms(),
        device,
        conditions: watch.finish(),
        workload: WorkloadBenchmarkConfig {
            preset,
            model_id: model_id.to_string(),
            dataset_id: dataset_id.to_string(),
            experts_dir: experts_dir.map(ToOwned::to_owned),
            resolved_model_path: model_path.display().to_string(),
            resolved_dataset_path: dataset_path.display().to_string(),
            prompt_samples,
            max_prompt_tokens: inference_prompt_len.effective_max_prompt_tokens,
            inference_prompt_len,
            decode_steps,
            inference_warmup_passes,
            inference_session_repeats,
            inference_repeats,
            train_samples,
            train_steps,
            batch_size,
            max_seq_len: training_seq_len.effective_max_seq_len,
            training_seq_len,
        },
        inference: inference.unwrap_or_else(|error| WorkloadBenchmarkSection::Failed {
            error: error.to_string(),
        }),
        training,
    };

    emit_benchmark_report(
        &report,
        output,
        json,
        "workload benchmark",
        print_workload_benchmark_report,
    )
}

pub(super) fn workload_benchmark_device() -> anyhow::Result<KernelBenchmarkDevice> {
    let ctx = MetalContext::new().context("failed to initialize Metal context")?;
    Ok(KernelBenchmarkDevice::from_properties(ctx.properties()))
}

pub(super) async fn resolve_workload_model_path(model_id: &str) -> anyhow::Result<PathBuf> {
    Ok(pmetal_hub::resolve_model_path(model_id, None, None).await?)
}

pub(super) fn load_workload_text_samples(
    dataset_path: &Path,
    chat_template: &pmetal_data::chat_templates::ChatTemplate,
) -> anyhow::Result<Vec<TextSample>> {
    Ok(TrainingDataset::load_jsonl_text(
        dataset_path,
        DatasetFormat::Auto,
        Some(chat_template),
    )?)
}

pub(super) fn benchmark_prompt_text(sample: &TextSample) -> &str {
    sample
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
        .unwrap_or_else(|| sample.text.trim())
}

pub(super) fn benchmark_full_text(sample: &TextSample) -> &str {
    sample.text.trim()
}

pub(super) fn benchmark_inference_text(
    sample: &TextSample,
    inference_context: ResolvedWorkloadInferenceContext,
) -> &str {
    match inference_context {
        ResolvedWorkloadInferenceContext::Prompt => benchmark_prompt_text(sample),
        ResolvedWorkloadInferenceContext::TextPrefix => benchmark_full_text(sample),
    }
}

pub(super) struct InferenceSessionMetrics {
    pub(super) prompt_samples: usize,
    pub(super) measurement_passes: usize,
    pub(super) warmup_passes: usize,
    pub(super) prompt_tokens: usize,
    pub(super) max_prompt_tokens: usize,
    pub(super) decode_steps: usize,
    pub(super) inference_repeats: usize,
    pub(super) cache_mode: String,
    pub(super) cache_mode_source: String,
    pub(super) first_generated_token_id: Option<u32>,
    pub(super) first_generated_token_text: Option<String>,
    pub(super) total_prefill_ms: f64,
    pub(super) total_decode_ms: f64,
    pub(super) prefill_tok_sec_samples: Vec<f64>,
    pub(super) decode_tok_sec_samples: Vec<f64>,
    pub(super) decode_ms_per_token_samples: Vec<f64>,
    pub(super) expert_reads: Option<u64>,
    pub(super) expert_read_bytes: Option<u64>,
    pub(super) expert_read_us: Option<u64>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per benchmark setting"
)]
pub(super) fn benchmark_real_inference(
    model_path: &Path,
    experts_dir: Option<&str>,
    samples: &[TextSample],
    max_prompt_tokens: usize,
    inference_context: ResolvedWorkloadInferenceContext,
    decode_steps: usize,
    inference_warmup_passes: usize,
    inference_session_repeats: usize,
    inference_repeats: usize,
) -> anyhow::Result<WorkloadBenchmarkSection<InferenceWorkloadMetrics>> {
    if samples.is_empty() {
        return Ok(WorkloadBenchmarkSection::Skipped {
            reason: "no non-empty prompt samples available".to_string(),
        });
    }

    let session_runs = inference_session_repeats.max(1);
    let mut sessions = Vec::with_capacity(session_runs);
    for _ in 0..session_runs {
        sessions.push(benchmark_real_inference_session(
            model_path,
            experts_dir,
            samples,
            max_prompt_tokens,
            inference_context,
            decode_steps,
            inference_warmup_passes,
            inference_repeats,
        )?);
    }

    let prompt_samples = sessions[0].prompt_samples;
    let max_prompt_tokens = sessions[0].max_prompt_tokens;
    let decode_steps = sessions[0].decode_steps;
    let inference_repeats = sessions[0].inference_repeats;
    let cache_mode = sessions[0].cache_mode.clone();
    let cache_mode_source = sessions[0].cache_mode_source.clone();
    let first_generated_token_id = sessions[0].first_generated_token_id;
    let first_generated_token_text = sessions[0].first_generated_token_text.clone();

    let mut total_prompt_tokens = 0usize;
    let mut measurement_passes = 0usize;
    let mut warmup_passes = 0usize;
    let mut total_prefill_ms = 0.0;
    let mut total_decode_ms = 0.0;
    let mut prefill_tok_sec_samples = Vec::new();
    let mut decode_tok_sec_samples = Vec::new();
    let mut decode_ms_per_token_samples = Vec::new();
    let mut session_prefill_tok_per_sec = Vec::with_capacity(session_runs);
    let mut session_decode_tok_per_sec = Vec::with_capacity(session_runs);
    let mut session_decode_ms_per_token = Vec::with_capacity(session_runs);
    let mut expert_reads = 0u64;
    let mut expert_read_bytes = 0u64;
    let mut expert_read_us = 0u64;
    let mut saw_expert_reads = true;

    for session in sessions {
        total_prompt_tokens += session.prompt_tokens;
        measurement_passes += session.measurement_passes;
        warmup_passes += session.warmup_passes;
        total_prefill_ms += session.total_prefill_ms;
        total_decode_ms += session.total_decode_ms;
        prefill_tok_sec_samples.extend(session.prefill_tok_sec_samples.iter().copied());
        decode_tok_sec_samples.extend(session.decode_tok_sec_samples.iter().copied());
        decode_ms_per_token_samples.extend(session.decode_ms_per_token_samples.iter().copied());

        let session_decode_tokens = session.measurement_passes * session.decode_steps;
        session_prefill_tok_per_sec
            .push(tok_per_sec(session.prompt_tokens, session.total_prefill_ms));
        session_decode_tok_per_sec
            .push(tok_per_sec(session_decode_tokens, session.total_decode_ms));
        session_decode_ms_per_token
            .push(ms_per_token(session.total_decode_ms, session_decode_tokens));

        match (
            session.expert_reads,
            session.expert_read_bytes,
            session.expert_read_us,
        ) {
            (Some(reads), Some(bytes), Some(us)) => {
                expert_reads += reads;
                expert_read_bytes += bytes;
                expert_read_us += us;
            }
            _ => saw_expert_reads = false,
        }
    }

    if prompt_samples == 0 || total_prompt_tokens == 0 {
        return Ok(WorkloadBenchmarkSection::Skipped {
            reason: "all selected prompt samples tokenized to empty inputs".to_string(),
        });
    }

    let decode_tokens = measurement_passes * decode_steps;
    let (mean_prefill_tok_per_sec, median_prefill_tok_per_sec) =
        mean_and_median(&mut prefill_tok_sec_samples);
    let (mean_decode_tok_per_sec, median_decode_tok_per_sec) =
        mean_and_median(&mut decode_tok_sec_samples);
    let (mean_decode_ms_per_token, median_decode_ms_per_token) =
        mean_and_median(&mut decode_ms_per_token_samples);
    let (mean_session_prefill_tok_per_sec, median_session_prefill_tok_per_sec) =
        mean_and_median(&mut session_prefill_tok_per_sec);
    let (mean_session_decode_tok_per_sec, median_session_decode_tok_per_sec) =
        mean_and_median(&mut session_decode_tok_per_sec);
    let (mean_session_decode_ms_per_token, median_session_decode_ms_per_token) =
        mean_and_median(&mut session_decode_ms_per_token);

    Ok(WorkloadBenchmarkSection::Completed(
        InferenceWorkloadMetrics {
            session_runs,
            prompt_samples,
            measurement_passes,
            warmup_passes,
            prompt_tokens: total_prompt_tokens,
            max_prompt_tokens,
            decode_steps,
            inference_repeats,
            cache_mode,
            cache_mode_source,
            first_generated_token_id,
            first_generated_token_text,
            total_prefill_ms,
            prefill_tok_per_sec: tok_per_sec(total_prompt_tokens, total_prefill_ms),
            mean_prefill_tok_per_sec,
            median_prefill_tok_per_sec,
            total_decode_ms,
            decode_tok_per_sec: tok_per_sec(decode_tokens, total_decode_ms),
            decode_ms_per_token: ms_per_token(total_decode_ms, decode_tokens),
            mean_decode_tok_per_sec,
            median_decode_tok_per_sec,
            mean_decode_ms_per_token,
            median_decode_ms_per_token,
            mean_session_prefill_tok_per_sec,
            median_session_prefill_tok_per_sec,
            mean_session_decode_tok_per_sec,
            median_session_decode_tok_per_sec,
            mean_session_decode_ms_per_token,
            median_session_decode_ms_per_token,
            session_prefill_tok_per_sec,
            session_decode_tok_per_sec,
            session_decode_ms_per_token,
            expert_reads: saw_expert_reads.then_some(expert_reads),
            expert_read_bytes: saw_expert_reads.then_some(expert_read_bytes),
            expert_read_ms: saw_expert_reads.then_some(expert_read_us as f64 / 1000.0),
        },
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per benchmark setting"
)]
pub(super) fn benchmark_real_inference_session(
    model_path: &Path,
    experts_dir: Option<&str>,
    samples: &[TextSample],
    max_prompt_tokens: usize,
    inference_context: ResolvedWorkloadInferenceContext,
    decode_steps: usize,
    inference_warmup_passes: usize,
    inference_repeats: usize,
) -> anyhow::Result<InferenceSessionMetrics> {
    let tokenizer = Tokenizer::from_model_dir(model_path)?;
    let mut model = DynamicModel::load_with_options(
        model_path,
        pmetal_models::dispatcher::DynamicModelLoadOptions {
            prefer_expert_offload: experts_dir.is_some(),
            ..Default::default()
        },
    )?;
    if let Some(experts_dir) = experts_dir {
        model.enable_expert_offloading(Path::new(experts_dir))?;
    } else if model.requires_expert_offloading() {
        anyhow::bail!(
            "this model requires expert offloading; repack routed experts with `pmetal pack-experts` and rerun bench-workload with --experts-dir <packed_dir>"
        );
    }
    let cache_max_seq_len = max_prompt_tokens
        .saturating_add(decode_steps)
        .saturating_add(8);
    let base_cache_config = model.create_cache(cache_max_seq_len).config().clone();
    let cache_selection = select_cache_mode_for_model(
        &base_cache_config,
        model_path,
        model.num_parameters(),
        CacheModeRequest {
            kv_quant: None,
            kv_k_bits: None,
            kv_v_bits: None,
            kv_group_size: 64,
            kv_turboquant: false,
            kv_turboquant_preset: None,
            no_kv_quant: false,
            fp8: false,
        },
    );
    let cache_mode = cache_selection.mode;

    for sample in samples {
        let warmup_ids =
            encode_benchmark_prompt(&tokenizer, sample, max_prompt_tokens, inference_context)?;
        if warmup_ids.is_empty() {
            continue;
        }
        for _ in 0..inference_warmup_passes {
            let _ = run_prefill_decode_pass(&mut model, &warmup_ids, decode_steps, cache_mode)?;
        }
    }
    model.reset_expert_read_stats();

    let inference_repeats = inference_repeats.max(1);
    let mut total_prompt_tokens = 0usize;
    let mut total_prefill = Duration::default();
    let mut total_decode = Duration::default();
    let mut measured_samples = 0usize;
    let mut measurement_passes = 0usize;
    let mut warmup_passes = 0usize;
    let mut first_generated_token_id = None;
    let mut first_generated_token_text = None;
    let mut prefill_tok_sec = Vec::new();
    let mut decode_tok_sec = Vec::new();
    let mut decode_ms_per_token = Vec::new();

    for sample in samples {
        let prompt_ids =
            encode_benchmark_prompt(&tokenizer, sample, max_prompt_tokens, inference_context)?;
        if prompt_ids.is_empty() {
            continue;
        }

        measured_samples += 1;
        warmup_passes += inference_warmup_passes;
        for _ in 0..inference_repeats {
            let pass = run_prefill_decode_pass(&mut model, &prompt_ids, decode_steps, cache_mode)?;
            let prompt_tokens = prompt_ids.len();
            let prefill_ms = duration_to_ms(pass.prefill_elapsed);
            let decode_ms = duration_to_ms(pass.decode_elapsed);

            total_prompt_tokens += prompt_tokens;
            total_prefill += pass.prefill_elapsed;
            total_decode += pass.decode_elapsed;
            measurement_passes += 1;
            if first_generated_token_id.is_none() {
                first_generated_token_id = Some(pass.first_generated_token_id);
                first_generated_token_text =
                    tokenizer.decode(&[pass.first_generated_token_id]).ok();
            }

            if prompt_tokens > 0 && prefill_ms > 0.0 {
                prefill_tok_sec.push(prompt_tokens as f64 / (prefill_ms / 1000.0));
            }
            if decode_steps > 0 && decode_ms > 0.0 {
                decode_tok_sec.push(decode_steps as f64 / (decode_ms / 1000.0));
                decode_ms_per_token.push(decode_ms / decode_steps as f64);
            }
        }
    }

    if measured_samples == 0 || total_prompt_tokens == 0 {
        anyhow::bail!("all selected prompt samples tokenized to empty inputs");
    }

    let expert_reads = model.expert_read_stats();

    Ok(InferenceSessionMetrics {
        prompt_samples: measured_samples,
        measurement_passes,
        warmup_passes,
        prompt_tokens: total_prompt_tokens,
        max_prompt_tokens,
        decode_steps,
        inference_repeats,
        cache_mode: cache_mode.describe(),
        cache_mode_source: cache_selection.source.as_str().to_string(),
        first_generated_token_id,
        first_generated_token_text,
        total_prefill_ms: duration_to_ms(total_prefill),
        total_decode_ms: duration_to_ms(total_decode),
        prefill_tok_sec_samples: prefill_tok_sec,
        decode_tok_sec_samples: decode_tok_sec,
        decode_ms_per_token_samples: decode_ms_per_token,
        expert_reads: expert_reads.map(|stats| stats.experts),
        expert_read_bytes: expert_reads.map(|stats| stats.bytes),
        expert_read_us: expert_reads.map(|stats| stats.read_us),
    })
}

pub(super) struct PrefillDecodePassResult {
    pub(super) prefill_elapsed: Duration,
    pub(super) decode_elapsed: Duration,
    pub(super) first_generated_token_id: u32,
}

pub(super) fn encode_benchmark_prompt(
    tokenizer: &Tokenizer,
    sample: &TextSample,
    max_prompt_tokens: usize,
    inference_context: ResolvedWorkloadInferenceContext,
) -> anyhow::Result<Vec<u32>> {
    let mut ids = tokenizer
        .encode_with_special_tokens(benchmark_inference_text(sample, inference_context))?;
    if max_prompt_tokens > 0 && ids.len() > max_prompt_tokens {
        ids.truncate(max_prompt_tokens);
    }
    Ok(ids)
}

pub(super) fn run_prefill_decode_pass(
    model: &mut DynamicModel,
    prompt_ids: &[u32],
    decode_steps: usize,
    cache_mode: CacheMode,
) -> anyhow::Result<PrefillDecodePassResult> {
    use pmetal_runtime::compat::Array;
    let prompt_tokens: Vec<i32> = prompt_ids.iter().map(|&id| id as i32).collect();
    let prompt = Array::from_slice(&prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let mut cache = model.create_cache_with_mode(
        prompt_ids
            .len()
            .saturating_add(decode_steps)
            .saturating_add(8),
        cache_mode,
    );
    let mut mamba_cache = model.create_mamba_cache();

    let prefill_start = Instant::now();
    let logits = model.forward_with_hybrid_cache_last(
        &prompt,
        None,
        Some(&mut cache),
        mamba_cache.as_mut(),
    )?;
    pmetal_runtime::compat::transforms::eval([&logits])?;
    let prefill_elapsed = prefill_start.elapsed();

    let first_generated_token =
        pmetal_runtime::compat::ops::argmax(&logits.index((.., -1, ..)), -1);
    let first_generated_token_id = first_generated_token.item::<u32>();
    let mut next_token = first_generated_token_id as i32;
    let decode_start = Instant::now();
    for _ in 0..decode_steps {
        let decode_input = Array::from_slice(&[next_token], &[1, 1]);
        let decode_logits = model.forward_with_hybrid_cache_last(
            &decode_input,
            None,
            Some(&mut cache),
            mamba_cache.as_mut(),
        )?;
        let next_token_array =
            pmetal_runtime::compat::ops::argmax(&decode_logits.index((.., -1, ..)), -1);
        next_token = next_token_array.item::<u32>() as i32;
    }
    let decode_elapsed = decode_start.elapsed();

    Ok(PrefillDecodePassResult {
        prefill_elapsed,
        decode_elapsed,
        first_generated_token_id,
    })
}

pub(super) async fn benchmark_real_training(
    model_id: &str,
    model_path: &Path,
    samples: &[TextSample],
    train_steps: usize,
    batch_size: usize,
    requested_max_seq_len: usize,
) -> anyhow::Result<(
    WorkloadTrainingSeqLenSelection,
    WorkloadBenchmarkSection<TrainingWorkloadMetrics>,
)> {
    if train_steps == 0 {
        return Ok((
            empty_training_seq_len_selection(requested_max_seq_len),
            WorkloadBenchmarkSection::Skipped {
                reason: "train_steps set to 0".to_string(),
            },
        ));
    }
    if samples.is_empty() {
        return Ok((
            empty_training_seq_len_selection(requested_max_seq_len),
            WorkloadBenchmarkSection::Skipped {
                reason: "no non-empty training samples available".to_string(),
            },
        ));
    }

    let bench_dir = std::env::temp_dir().join(format!(
        "pmetal-bench-workload-{}-{}",
        std::process::id(),
        now_unix_ms()
    ));
    std::fs::create_dir_all(&bench_dir)?;
    let dataset_path = bench_dir.join("sampled_train.jsonl");
    write_sampled_workload_dataset(samples, &dataset_path)?;
    let training_seq_len = resolve_workload_training_seq_len(
        model_path,
        model_id,
        &dataset_path,
        requested_max_seq_len,
    )?;
    let max_seq_len = training_seq_len.effective_max_seq_len;

    let collector = StepMetricsCollector::new();
    let callback = collector.clone();

    let lora = LoraConfig::default();

    let training_start = Instant::now();
    let mut dispatch = DispatchConfig::builder()
        .sequence_packing(true)
        .pack_max_seq_len_opt(None)
        .gradient_checkpointing(true)
        .gradient_checkpointing_layers(4)
        .cut_cross_entropy(true)
        .auto_fit(false)
        .ane(false)
        .loss_scale(1.0)
        .no_adaptive_lr(true)
        .build();
    #[cfg(feature = "distributed")]
    {
        dispatch.distributed = None;
    }
    let result = run_training(
        TrainingJobConfig::builder()
            .model_id(model_id.to_string())
            .dataset(dataset_path.display().to_string())
            .eval_dataset_opt(None)
            .output_dir(bench_dir.join("output").display().to_string())
            .lora(lora)
            .qlora_opt(None)
            .qat_opt(None)
            .full_opt(None)
            .training(
                TrainingConfig::builder()
                    .batch_size(batch_size)
                    .gradient_accumulation_steps(1)
                    .num_epochs(1)
                    .max_steps(train_steps)
                    .warmup_steps(0)
                    .logging_steps(1)
                    .eval_steps_opt(None)
                    .save_steps_opt(None)
                    .max_seq_len(max_seq_len)
                    .build(),
            )
            .columns(DatasetColumnConfig {
                text_column: Some("text".to_string()),
                prompt_column: Some("prompt".to_string()),
                ..Default::default()
            })
            .dispatch(dispatch)
            .config_path_opt(None)
            .explicit(pmetal_core::jobs::Explicit::All)
            .log_metrics_opt(None)
            .resume(false)
            .seed(42)
            .build(),
        None,
        vec![Box::new(callback)],
    )
    .await?;
    let wall_clock_ms = duration_to_ms(training_start.elapsed());
    let steps = collector.snapshot();
    if steps.is_empty() {
        return Ok((
            training_seq_len,
            WorkloadBenchmarkSection::Skipped {
                reason: "training completed without step metrics".to_string(),
            },
        ));
    }

    let mut tok_sec: Vec<f64> = steps.iter().map(|step| step.tok_sec).collect();
    let mut step_ms: Vec<f64> = steps.iter().map(|step| step.total_ms).collect();

    Ok((
        training_seq_len,
        WorkloadBenchmarkSection::Completed(TrainingWorkloadMetrics {
            train_samples: samples.len(),
            train_steps,
            batch_size,
            max_seq_len,
            total_tokens: result.total_tokens,
            total_steps: result.total_steps,
            wall_clock_ms,
            median_tok_sec: median(&mut tok_sec),
            mean_tok_sec: mean(&tok_sec),
            median_step_ms: median(&mut step_ms),
            mean_step_ms: mean(&step_ms),
            final_loss: result.final_loss,
        }),
    ))
}
