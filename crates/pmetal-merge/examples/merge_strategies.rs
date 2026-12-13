//! Offline model merging with `MergeBuilder` on synthetic safetensors checkpoints.
//!
//! Run with:
//! `cargo run -p pmetal-merge --example merge_strategies`

use pmetal_merge::{
    Dtype, MergeBuilder, MergeMethodConfig, SafetensorsLoader, TensorLoader, TensorWriter,
};
use pmetal_runtime::compat::Array;
use std::path::Path;

fn write_tiny_model(dir: &Path, values: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 4,
            "vocab_size": 4,
            "num_hidden_layers": 1
        }))?,
    )?;
    let mut writer = TensorWriter::with_dtype(dir, Dtype::Float32)?;
    let tensor = Array::from_f32_slice(values, &[2, 2]);
    writer.write_tensor("model.embed_tokens.weight", &tensor)?;
    writer.finalize()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_a = tmp.path().join("model_a");
    let model_b = tmp.path().join("model_b");
    let merged_dir = tmp.path().join("merged");

    write_tiny_model(&model_a, &[1.0, 2.0, 3.0, 4.0])?;
    write_tiny_model(&model_b, &[3.0, 6.0, 9.0, 12.0])?;

    let out_path = MergeBuilder::new()
        .method(MergeMethodConfig::Linear)
        .add_model(model_a.to_string_lossy().into_owned())
        .add_model(model_b.to_string_lossy().into_owned())
        .weight(0.5)
        .dtype("float32")
        .output(&merged_dir)
        .run()?;

    let loader = SafetensorsLoader::new(&out_path)?;
    let mut merged = loader.load_tensor("model.embed_tokens.weight")?;
    let values = merged.to_f32_vec(4).expect("4 elements");
    println!(
        "Merged tensor values at {}: {:?}",
        out_path.display(),
        values
    );
    assert!((values[0] - 2.0).abs() < 1e-4 && (values[3] - 8.0).abs() < 1e-4);

    Ok(())
}
