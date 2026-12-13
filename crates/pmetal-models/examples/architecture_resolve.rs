//! Offline checkpoint architecture resolution and refusal diagnostics.
//!
//! Run with:
//! `cargo run -p pmetal-models --example architecture_resolve`

use pmetal_models::ModelArchitecture;
use pmetal_models::resolve::supported_model_types;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "Supported architectures: {} (model_type aliases: {})",
        ModelArchitecture::ALL.len(),
        supported_model_types().len()
    );

    let qwen_cfg = serde_json::json!({
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"]
    });
    let resolved = ModelArchitecture::resolve_config(&qwen_cfg)?;
    println!(
        "Resolved qwen3_5_moe -> {:?} ({})",
        resolved,
        resolved.identifier()
    );

    // Sparse DeepSeek-V3.2 advertises model_type="deepseek_v3" plus `index_topk`
    // and is intentionally refused rather than mis-dispatched as V3.
    let v32_cfg = serde_json::json!({
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "index_topk": 2048
    });
    match ModelArchitecture::resolve_config(&v32_cfg) {
        Ok(arch) => panic!("unexpectedly resolved sparse DeepSeek-V3.2 as {arch:?}"),
        Err(err) => println!("Refused unsupported variant cleanly:\n  {err}"),
    }

    let kimi_cfg = serde_json::json!({
        "model_type": "kimi_k2",
        "architectures": ["DeepseekV3ForCausalLM"]
    });
    assert!(ModelArchitecture::resolve_config(&kimi_cfg).is_err());

    Ok(())
}
