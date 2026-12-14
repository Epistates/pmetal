//! `pmetal dataset synth`: LLM-assisted synthetic Q&A and reasoning recipe generation.

use std::path::PathBuf;

use pmetal_data::chat_templates::{Message, detect_chat_template};
use pmetal_data::doc_ingest::{DatasetRecipeMode, DocIngestOptions, ingest_documents_synthetic};
use pmetal_models::GenerationConfig;
use pmetal_runtime::compat::Array;

#[allow(clippy::too_many_arguments)]
pub(super) async fn synth(
    inputs: Vec<String>,
    output: String,
    model_id: String,
    mode: String,
    max_examples: usize,
    chunk_chars: usize,
    topic: Option<String>,
    max_tokens: usize,
    temperature: f32,
    seed: Option<u64>,
) -> anyhow::Result<()> {
    let recipe_mode = match mode.as_str() {
        "reasoning" => DatasetRecipeMode::SyntheticReasoning,
        _ => DatasetRecipeMode::SyntheticQa,
    };
    let input_paths: Vec<PathBuf> = inputs.into_iter().map(PathBuf::from).collect();
    let output_path = PathBuf::from(&output);

    println!("========================================");
    println!("  PMetal Synthetic Dataset Generator");
    println!("========================================");
    println!("Model:   {model_id}");
    println!("Mode:    {mode}");
    println!("Output:  {output}");
    println!("========================================\n");

    let model_path = pmetal_hub::resolve_model_path(&model_id, None, None).await?;
    let tokenizer = pmetal_data::Tokenizer::from_model_dir(&model_path)?;
    let chat_template = detect_chat_template(&model_path, &model_id);
    let mut model = pmetal_models::dispatcher::DynamicModel::load_with_options(
        &model_path,
        pmetal_models::dispatcher::DynamicModelLoadOptions::default(),
    )?;

    let mut gen_cfg = if temperature <= 0.0 {
        GenerationConfig::greedy(max_tokens)
    } else {
        GenerationConfig::sampling(max_tokens, temperature)
    };
    if let Some(eos) = tokenizer.eos_token_id() {
        gen_cfg = gen_cfg.with_stop_tokens(vec![eos]);
    }
    gen_cfg.seed = seed;

    let options = DocIngestOptions {
        mode: recipe_mode,
        chunk_chars,
        overlap_chars: 150,
        topic_hint: topic,
    };

    let enable_thinking = mode == "reasoning";
    let report = ingest_documents_synthetic(
        &input_paths,
        &output_path,
        &options,
        max_examples,
        |prompt| {
            let formatted =
                chat_template.apply_inference(&[Message::user(prompt)], enable_thinking, None);
            let prompt_ids = tokenizer
                .encode(&formatted.text)
                .map_err(|e| format!("tokenize synthetic prompt: {e}"))?;
            let prompt_len = prompt_ids.len();
            let mut cache = model.create_cache(prompt_len + max_tokens);
            let gen_out = pmetal_models::generate_cached(
                |input_ids: &Array, c| model.forward_with_cache(input_ids, None, Some(c)),
                &prompt_ids,
                gen_cfg.clone(),
                &mut cache,
            )
            .map_err(|e| format!("synthetic generation forward failed: {e}"))?;
            let generated_ids = if gen_out.token_ids.len() > prompt_len {
                &gen_out.token_ids[prompt_len..]
            } else {
                &[]
            };
            tokenizer
                .decode(generated_ids)
                .map_err(|e| format!("decode synthetic output: {e}"))
        },
    )?;

    println!(
        "Generated {} synthetic examples across {} file(s) (~{} tokens) -> {}",
        report.rows_written, report.files_processed, report.approx_tokens, report.output_path
    );
    Ok(())
}
