//! Offline PEFT adapter config roundtrip and QAT config validation.
//!
//! Run with:
//! `cargo run -p pmetal-lora --example peft_roundtrip`

use pmetal_core::{LoraConfig, LoraInit};
use pmetal_lora::QatConfig;
use pmetal_lora::peft::{lora_config_from_peft, peft_config};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lora = LoraConfig::builder()
        .r(16)
        .alpha(32.0)
        .dropout(0.05)
        .use_rslora(true)
        .use_dora(false)
        .init_lora_weights(LoraInit::Standard)
        .build();

    let targets = vec![
        "q_proj".to_string(),
        "k_proj".to_string(),
        "v_proj".to_string(),
        "o_proj".to_string(),
    ];
    let peft_json = peft_config(&lora, &targets, Some("Qwen/Qwen3-0.6B"));
    println!(
        "Serialized PEFT adapter_config.json:\n{}",
        serde_json::to_string_pretty(&peft_json)?
    );

    let decoded = lora_config_from_peft(&peft_json)?;
    assert_eq!(decoded.r, lora.r);
    assert!((decoded.alpha - lora.alpha).abs() < 1e-6);
    assert_eq!(decoded.use_rslora, lora.use_rslora);

    // Build a delayed QAT configuration (int4 with group size 64, enabled after 80% warmup).
    let qat = QatConfig::from_name("int4", 64, 0.8)?;
    qat.validate()?;
    println!(
        "Validated QAT scheme: {} (group_size={}, delay={:.0}%)",
        qat.scheme.name(),
        qat.scheme.group_size(),
        qat.delay_fraction * 100.0
    );

    Ok(())
}
