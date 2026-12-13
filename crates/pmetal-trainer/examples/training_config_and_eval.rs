//! Offline training config validation, optimizer parameter grouping, and `eval::evaluate`.
//!
//! Run with:
//! `cargo run -p pmetal-trainer --example training_config_and_eval`

use pmetal_core::OptimizerType;
use pmetal_core::jobs::TrainSpec;
use pmetal_data::Tokenizer;
use pmetal_trainer::eval::{
    EvalError, EvalModel, LlRequest, LlResult, Task, TaskData, TaskOptions, evaluate,
};
use pmetal_trainer::{GrpoConfig, ParamGroupOptimizerBuilder, TrainingJobConfig};

struct ConstantEvalModel {
    preferred_token: u32,
}

impl EvalModel for ConstantEvalModel {
    fn loglikelihood(&mut self, requests: &[LlRequest]) -> Result<Vec<LlResult>, EvalError> {
        Ok(requests
            .iter()
            .map(|req| LlResult {
                logprob: if req.continuation.first().copied() == Some(self.preferred_token) {
                    -0.2
                } else {
                    -4.0
                },
                greedy: req.continuation.first().copied() == Some(self.preferred_token),
            })
            .collect())
    }

    fn generate(
        &mut self,
        _prompt: &[u32],
        _max_new_tokens: usize,
        _stop: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<Vec<u32>, EvalError> {
        Ok(vec![self.preferred_token])
    }
}

fn minimal_tokenizer() -> Tokenizer {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[UNK]": 0,
                "Question:": 1,
                "Answer:": 2,
                "what": 3,
                "is": 4,
                "best": 5,
                "alpha": 6,
                "beta": 7
            },
            "unk_token": "[UNK]"
        },
        "pre_tokenizer": {
            "type": "Whitespace"
        }
    });
    Tokenizer::from_bytes(tok_json.to_string().as_bytes()).expect("valid wordlevel json")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Validate TrainSpec -> TrainingJobConfig conversion.
    let spec = TrainSpec {
        model: "Qwen/Qwen3-0.6B".into(),
        dataset: "data/train.jsonl".into(),
        lora_r: 16,
        lora_alpha: 32.0,
        quantization: Some("nf4".into()),
        ..TrainSpec::default()
    };
    let job_cfg = TrainingJobConfig::from_spec(&spec)?;
    println!(
        "Resolved TrainingJobConfig: lr={}, lora_r={}, max_seq_len={}",
        job_cfg.training.learning_rate, job_cfg.lora.r, job_cfg.training.max_seq_len
    );

    // 2. Build parameter-grouped optimizer + GRPO config.
    let _optimizer = ParamGroupOptimizerBuilder::new(OptimizerType::AdamW, 2e-4)
        .with_embedding_lr(5e-5)
        .with_weight_decay(0.01)
        .build();
    let grpo = GrpoConfig::new(4);
    println!(
        "GRPO num_generations={}, beta={}",
        grpo.num_generations, grpo.beta
    );

    // 3. Offline evaluation harness against an in-memory EvalModel.
    let tokenizer = minimal_tokenizer();
    let mut model = ConstantEvalModel { preferred_token: 6 }; // "alpha"
    let mut data = TaskData::default();
    data.test = vec![serde_json::json!({
        "question": "what is best",
        "choices": ["alpha", "beta"],
        "answer": 0
    })];

    let report = evaluate(
        &mut model,
        &tokenizer,
        Task::Custom,
        &data,
        &TaskOptions {
            log_samples: true,
            ..TaskOptions::default()
        },
        &mut |_, _| {},
    )?;
    println!("Custom eval report metrics: {:?}", report.metrics);
    assert_eq!(report.value("acc"), Some(1.0));

    Ok(())
}
