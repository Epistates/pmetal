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

    // Sparse DeepSeek-V3.2 (`deepseek_v3` + `index_topk`) now resolves to DeepSeek.
    let v32_cfg = serde_json::json!({
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "index_topk": 2048
    });
    let v32 = ModelArchitecture::resolve_config(&v32_cfg)?;
    assert_eq!(v32, ModelArchitecture::DeepSeek);
    println!("Resolved deepseek_v3 (index_topk=2048) -> {v32:?}");

    // Kimi K2 routes to the DeepSeek MLA+MoE trunk.
    let kimi_cfg = serde_json::json!({
        "model_type": "kimi_k2",
        "architectures": ["DeepseekV3ForCausalLM"]
    });
    let kimi = ModelArchitecture::resolve_config(&kimi_cfg)?;
    assert_eq!(kimi, ModelArchitecture::DeepSeek);
    println!("Resolved kimi_k2 -> {kimi:?}");

    // Truly unsupported families are still refused cleanly by name.
    let refused_cfg = serde_json::json!({
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"]
    });
    match ModelArchitecture::resolve_config(&refused_cfg) {
        Ok(arch) => panic!("unexpectedly resolved glm5_next as {arch:?}"),
        Err(err) => println!("Refused unsupported variant cleanly:\n  {err}"),
    }

    Ok(())
}
