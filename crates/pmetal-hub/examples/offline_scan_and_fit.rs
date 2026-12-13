//! Offline local model scanning, directory verification, and hardware fit estimation.
//!
//! Run with:
//! `cargo run -p pmetal-hub --example offline_scan_and_fit`

use pmetal_hub::fit::model_spec_from_config;
use pmetal_hub::local::{ScanPlan, scan};
use pmetal_hub::{DeviceSpec, ModelSpec, estimate_fit, verify_model_dir};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Hardware fit estimation without touching the Hub.
    let device = DeviceSpec::from_device(64_000_000_000, 400.0, true);
    let spec_7b = ModelSpec::new(7.0, "mlx-4bit").with_context(8192);
    let est = estimate_fit(&spec_7b, &device);
    println!(
        "7B 4-bit on 64 GB: fit={:?}, total={:.2} GB, est tok/s={:.1}",
        est.fit_level, est.total_required_gb, est.estimated_tps
    );

    // 2. Build a synthetic local model folder and run verify_model_dir + local::scan.
    let tmp = tempfile::tempdir()?;
    let custom_root = tmp.path().join("models");
    let model_dir = custom_root.join("tiny-llama");
    std::fs::create_dir_all(&model_dir)?;

    let config = serde_json::json!({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 1024
    });
    std::fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;
    // Minimal empty safetensors payload (`8`-byte header length = 2, `{}` metadata).
    let mut empty_st = Vec::from(2u64.to_le_bytes());
    empty_st.extend_from_slice(b"{}");
    std::fs::write(model_dir.join("model.safetensors"), &empty_st)?;

    let report = verify_model_dir(&model_dir);
    println!(
        "verify_model_dir complete={}, files={:?}, weight_bytes={}",
        report.is_complete(),
        report.weight_files,
        report.weight_bytes
    );

    let derived = model_spec_from_config(&config, Some(report.weight_bytes));
    println!(
        "Derived spec from config.json: params={:.4}B, quant={}",
        derived.params_b, derived.quantization
    );

    let plan = ScanPlan {
        hub_cache: tmp.path().join("hf_cache"),
        output_root: tmp.path().join("outputs"),
        custom_dirs: vec![custom_root],
        well_known: Vec::new(),
    };
    let found = scan(&plan);
    println!("local::scan discovered {} model(s)", found.len());
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].architecture.as_deref(), Some("llama"));

    Ok(())
}
