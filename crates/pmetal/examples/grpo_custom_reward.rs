//! Offline custom GRPO `RewardFunction` wiring through `pmetal::trainer`.
//!
//! Run with:
//! `cargo run -p pmetal --example grpo_custom_reward`

use pmetal::runtime::compat::Array;
use pmetal::trainer::{
    CombinedReward, GrpoResult, LengthReward, RewardBatch, RewardFunction, XmlFormatReward,
};

struct KeywordBonusReward {
    keyword: &'static str,
}

impl RewardFunction for KeywordBonusReward {
    fn compute(
        &self,
        _prompts: &[String],
        completions: &[String],
        _images: Option<&[Vec<Array>]>,
    ) -> GrpoResult<Vec<f64>> {
        Ok(completions
            .iter()
            .map(|c| if c.contains(self.keyword) { 1.0 } else { 0.0 })
            .collect())
    }

    fn name(&self) -> &str {
        "keyword_bonus"
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reward = CombinedReward::new()
        .add(Box::new(XmlFormatReward::default_reasoning()), 1.0)
        .add(Box::new(LengthReward::new(256)), 0.2)
        .add(Box::new(KeywordBonusReward { keyword: "42" }), 1.5);

    let prompts = vec!["Compute 6 * 7.".to_string(), "Compute 6 * 7.".to_string()];
    let completions = vec![
        "<think>6 * 7 = 42</think><answer>42</answer>".to_string(),
        "I am not sure.".to_string(),
    ];
    let refs = vec![Some("42".to_string()), Some("42".to_string())];

    let scores = reward.score(&RewardBatch {
        prompts: &prompts,
        completions: &completions,
        references: &refs,
        columns: &[],
        images: None,
    })?;

    println!("Combined GRPO reward scores: {scores:?}");
    assert!(scores[0] > scores[1]);

    Ok(())
}
