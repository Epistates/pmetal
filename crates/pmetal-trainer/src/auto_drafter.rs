//! Closed-Loop Auto-Drafter Factory planner (`pmetal accelerate` helper).
//!
//! Inference-only competitors rely on third-party Hugging Face draft checkpoints.
//! Because PMetal owns both training and serving, [`plan_auto_drafter`] inspects
//! any local target checkpoint's `config.json` and the active Apple Silicon
//! [`HardwareProfile`], selects the optimal speculative drafter architecture
//! (`DFlash`, `Qwen3NextMtp`, or `Gemma4Assistant`), computes evenly-spaced
//! tapped target layer IDs and memory-safe hyperparameters, and emits a
//! reproducible training plan + greedy parity verification gate.

use std::path::Path;

use pmetal_models::architectures::{DFlashDraftConfig, DFlashExtras};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::mtp_training::MtpTrainingConfig;
use crate::planner::HardwareProfile;

/// Speculative drafter family selected for a target checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoDrafterKind {
    /// DFlash / DFlash2 block-diffusion drafter (`pmetal train-draft`).
    DFlash,
    /// Native Qwen3Next / Qwen3.5 / Qwen3.6 / Qwen4 MTP predictor (`pmetal train-mtp`).
    Qwen3NextMtp,
    /// Gemma 4 assistant predictor (`pmetal train-mtp`).
    Gemma4Assistant,
}

impl AutoDrafterKind {
    /// Subcommand that trains this drafter family.
    pub const fn cli_subcommand(self) -> &'static str {
        match self {
            Self::DFlash => "train-draft",
            Self::Qwen3NextMtp | Self::Gemma4Assistant => "train-mtp",
        }
    }
}

/// Complete, hardware-aware auto-drafter plan ready to feed into `train-draft` or `train-mtp`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoDrafterPlan {
    /// Selected drafter architecture.
    pub kind: AutoDrafterKind,
    /// Target `model_type` parsed from `config.json`.
    pub target_model_type: String,
    /// Number of hidden layers in the target model.
    pub target_num_layers: usize,
    /// Draft transformer depth (typically 1–5 layers).
    pub draft_layers: usize,
    /// Parallel speculative block size (`8`, `10`, or `16` for DFlash; assistant depth for MTP).
    pub block_size: usize,
    /// Target hidden layer indices tapped as conditioning context for DFlash.
    pub target_layer_ids: Vec<i32>,
    /// Recommended optimizer steps for fast domain/checkpoint adaptation.
    pub recommended_steps: usize,
    /// Recommended peak learning rate.
    pub recommended_lr: f32,
    /// Sequence length sized to fit target + draft inside safe UMA headroom.
    pub recommended_seq_len: usize,
    /// Estimated peak unified memory in GiB during draft training.
    pub estimated_memory_gib: f64,
    /// Ready-to-run `pmetal` CLI command for training the drafter.
    pub train_command: String,
    /// Ready-to-run greedy parity verification command post-training.
    pub verify_parity_command: String,
    /// Optional synthesized [`DFlashDraftConfig`] when `kind == AutoDrafterKind::DFlash`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash_config: Option<DFlashDraftConfig>,
}

impl AutoDrafterPlan {
    /// Build a matching [`MtpTrainingConfig`] pre-populated with this plan's hyperparameters.
    pub fn to_mtp_training_config(&self, output_dir: impl AsRef<Path>) -> MtpTrainingConfig {
        MtpTrainingConfig {
            num_steps: self.recommended_steps,
            learning_rate: self.recommended_lr,
            min_lr: (self.recommended_lr * 0.05).max(1e-6),
            warmup_steps: (self.recommended_steps / 10).clamp(10, 200),
            num_assistant_tokens: self.block_size.clamp(1, 16),
            checkpoint_dir: output_dir.as_ref().to_path_buf(),
            ..MtpTrainingConfig::default()
        }
    }
}

/// Choose `count` evenly-spaced target layer indices across `0..num_layers`
/// (always spanning early, middle, and final layers for DFlash feature fusion).
pub fn select_dflash_target_layers(num_layers: usize, count: usize) -> Vec<i32> {
    if num_layers == 0 || count == 0 {
        return Vec::new();
    }
    let k = count.min(num_layers);
    if k == 1 {
        return vec![(num_layers - 1) as i32];
    }
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let idx = (i * (num_layers - 1)) / (k - 1);
        let id = idx as i32;
        if out.last().copied() != Some(id) {
            out.push(id);
        }
    }
    out
}

/// Inspect a target model's `config.json` string and plan an optimal speculative drafter
/// for `hardware`.
pub fn plan_auto_drafter_from_config_json(
    target_id: &str,
    config_json: &str,
    hardware: &HardwareProfile,
    output_dir: &str,
) -> Result<AutoDrafterPlan, String> {
    let root: Value =
        serde_json::from_str(config_json).map_err(|e| format!("invalid config.json: {e}"))?;
    let text = root.get("text_config").unwrap_or(&root);

    let model_type = pmetal_core::model_type::effective_model_type(&root)
        .unwrap_or_else(|| "unknown".to_owned());
    let lower = model_type.to_ascii_lowercase();

    let u64_f = |k: &str| text.get(k).or_else(|| root.get(k)).and_then(Value::as_u64);
    let hidden_size = u64_f("hidden_size")
        .filter(|&v| v > 0)
        .ok_or_else(|| "config.json missing positive hidden_size".to_owned())?
        as usize;
    let num_layers = u64_f("num_hidden_layers")
        .filter(|&v| v > 0)
        .ok_or_else(|| "config.json missing positive num_hidden_layers".to_owned())?
        as usize;
    let num_heads = u64_f("num_attention_heads").unwrap_or(16).max(1) as usize;
    let num_kv_heads = u64_f("num_key_value_heads")
        .unwrap_or(num_heads as u64)
        .max(1) as usize;
    let head_dim = u64_f("head_dim").unwrap_or((hidden_size / num_heads).max(1) as u64) as usize;
    let intermediate_size = u64_f("intermediate_size").unwrap_or((hidden_size * 3) as u64) as usize;
    let vocab_size = u64_f("vocab_size").unwrap_or(151_936) as usize;
    let max_pos = u64_f("max_position_embeddings").unwrap_or(32_768) as usize;
    let rms_eps = text
        .get("rms_norm_eps")
        .or_else(|| root.get("rms_norm_eps"))
        .and_then(Value::as_f64)
        .unwrap_or(1e-6) as f32;
    let rope_theta = text
        .get("rope_theta")
        .or_else(|| root.get("rope_theta"))
        .and_then(Value::as_f64)
        .map(|v| v as f32);

    let kind = if lower.contains("gemma4") || lower.contains("gemma_4") {
        AutoDrafterKind::Gemma4Assistant
    } else if lower.contains("qwen3_next")
        || lower.contains("qwen3_5")
        || lower.contains("qwen3_6")
        || lower.contains("qwen4")
    {
        AutoDrafterKind::Qwen3NextMtp
    } else {
        AutoDrafterKind::DFlash
    };

    let safe_gib = hardware.safe_budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let (draft_layers, block_size, recommended_seq_len) = if safe_gib >= 48.0 {
        (5usize.min(num_layers.max(1)), 16usize, 1024usize)
    } else if safe_gib >= 20.0 {
        (3usize.min(num_layers.max(1)), 10usize, 512usize)
    } else {
        (2usize.min(num_layers.max(1)), 8usize, 256usize)
    };

    let target_layer_ids = if kind == AutoDrafterKind::DFlash {
        select_dflash_target_layers(num_layers, 5)
    } else {
        Vec::new()
    };

    // Rough memory estimate: quantized/fp16 target + compact draft + AdamW moments + activations.
    let target_params = (num_layers as f64)
        * (4.0 * (hidden_size as f64).powi(2) + 3.0 * (hidden_size * intermediate_size) as f64)
        + (vocab_size * hidden_size) as f64;
    let draft_params = (draft_layers as f64)
        * (4.0 * (hidden_size as f64).powi(2) + 3.0 * (hidden_size * intermediate_size) as f64);
    let target_bytes_gib = (target_params * 0.65) / (1024.0 * 1024.0 * 1024.0);
    let draft_train_gib = (draft_params * 16.0) / (1024.0 * 1024.0 * 1024.0);
    let act_gib =
        (recommended_seq_len as f64 * hidden_size as f64 * 16.0) / (1024.0 * 1024.0 * 1024.0);
    let estimated_memory_gib =
        ((target_bytes_gib + draft_train_gib + act_gib + 0.8) * 100.0).round() / 100.0;

    let dflash_config = (kind == AutoDrafterKind::DFlash).then(|| DFlashDraftConfig {
        model_type: format!("dflash_{lower}"),
        hidden_size: hidden_size as i32,
        num_hidden_layers: draft_layers as i32,
        intermediate_size: intermediate_size as i32,
        num_attention_heads: num_heads as i32,
        num_key_value_heads: num_kv_heads as i32,
        rms_norm_eps: rms_eps,
        vocab_size: vocab_size as i32,
        max_position_embeddings: max_pos as i32,
        rope_theta,
        head_dim: head_dim as i32,
        block_size: block_size as i32,
        dflash_config: DFlashExtras {
            target_layer_ids: target_layer_ids.clone(),
            ..DFlashExtras::default()
        },
        ..DFlashDraftConfig::default()
    });

    let recommended_steps = 1000usize;
    let recommended_lr = 2e-4f32;
    let train_command = match kind {
        AutoDrafterKind::DFlash => format!(
            "pmetal train-draft --target {target_id} --draft-config {output_dir}/draft_config.json --shards <tokens.bin> --seq-len {recommended_seq_len} --steps {recommended_steps} --output {output_dir}"
        ),
        AutoDrafterKind::Qwen3NextMtp | AutoDrafterKind::Gemma4Assistant => format!(
            "pmetal train-mtp --target {target_id} --shards <tokens.bin> --seq-len {recommended_seq_len} --steps {recommended_steps} --output {output_dir}"
        ),
    };
    let verify_parity_command = match kind {
        AutoDrafterKind::DFlash => format!(
            "pmetal dflash --target {target_id} --draft {output_dir} --compare-greedy --json"
        ),
        AutoDrafterKind::Qwen3NextMtp | AutoDrafterKind::Gemma4Assistant => format!(
            "pmetal infer --model {target_id} --mtp --mtp-model {output_dir} --temperature 0 --json"
        ),
    };

    Ok(AutoDrafterPlan {
        kind,
        target_model_type: model_type,
        target_num_layers: num_layers,
        draft_layers,
        block_size,
        target_layer_ids,
        recommended_steps,
        recommended_lr,
        recommended_seq_len,
        estimated_memory_gib,
        train_command,
        verify_parity_command,
        dflash_config,
    })
}

/// Inspect a local checkpoint directory's `config.json` and build an [`AutoDrafterPlan`].
pub fn plan_auto_drafter(
    target_dir: impl AsRef<Path>,
    hardware: &HardwareProfile,
    output_dir: &str,
) -> Result<AutoDrafterPlan, String> {
    let dir = target_dir.as_ref();
    let cfg_path = dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
    plan_auto_drafter_from_config_json(&dir.display().to_string(), &raw, hardware, output_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_dflash_for_qwen3_and_mtp_for_qwen35_and_gemma4() {
        let hw_128 = HardwareProfile::from_unified_memory_gib("Apple M4 Max", 128, false);
        let hw_16 = HardwareProfile::from_unified_memory_gib("Apple M4", 16, false);

        let qwen3_cfg = r#"{
            "model_type": "qwen3",
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936
        }"#;
        let p_qwen3 =
            plan_auto_drafter_from_config_json("Qwen/Qwen3-4B", qwen3_cfg, &hw_128, "./draft-out")
                .unwrap();
        assert_eq!(p_qwen3.kind, AutoDrafterKind::DFlash);
        assert_eq!(p_qwen3.block_size, 16);
        assert_eq!(p_qwen3.target_layer_ids, vec![0, 8, 17, 26, 35]);
        assert!(p_qwen3.dflash_config.is_some());
        assert!(p_qwen3.verify_parity_command.contains("--compare-greedy"));

        // Tighter 16 GB Mac automatically scales down draft depth & block size.
        let p_16 =
            plan_auto_drafter_from_config_json("Qwen/Qwen3-4B", qwen3_cfg, &hw_16, "./draft-out")
                .unwrap();
        assert_eq!(p_16.draft_layers, 2);
        assert_eq!(p_16.block_size, 8);
        assert_eq!(p_16.recommended_seq_len, 256);

        let qwen35_cfg = r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "vocab_size": 248320
            }
        }"#;
        let p_q35 = plan_auto_drafter_from_config_json(
            "Qwen/Qwen3.5-35B-A3B",
            qwen35_cfg,
            &hw_128,
            "./mtp-out",
        )
        .unwrap();
        assert_eq!(p_q35.kind, AutoDrafterKind::Qwen3NextMtp);
        assert!(p_q35.train_command.contains("pmetal train-mtp"));

        let gemma4_cfg = r#"{
            "model_type": "gemma4",
            "hidden_size": 2048,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "vocab_size": 262144
        }"#;
        let p_g4 =
            plan_auto_drafter_from_config_json("google/gemma-4", gemma4_cfg, &hw_128, "./g4-out")
                .unwrap();
        assert_eq!(p_g4.kind, AutoDrafterKind::Gemma4Assistant);
        let mtp_cfg = p_g4.to_mtp_training_config("./g4-out");
        assert!(mtp_cfg.validate().is_ok());
    }
}
