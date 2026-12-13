//! Offline KL-calibrated GGUF quantization and round-trip verification.
//!
//! Run with:
//! `cargo run -p pmetal-gguf --example kl_calibrate_and_roundtrip`

use std::io::Cursor;

use pmetal_gguf::dynamic::{DynamicQuantizationConfig, DynamicQuantizer, KlCalibrationConfig};
use pmetal_gguf::{GgufBuilder, GgufContent, dequant, quantize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Two rows of 256 weights (divisible by all K-quant block sizes).
    let weights: Vec<f32> = (0..512)
        .map(|i| ((i as f32 * 0.037).sin()) * 0.25)
        .collect();

    let quantizer = DynamicQuantizer::new(DynamicQuantizationConfig::default(), None);
    let kl_cfg = KlCalibrationConfig::default();

    let ffn_decision =
        quantizer.calibrate_tensor("blk.0.ffn_up.weight", &weights, &[2, 256], &kl_cfg);
    println!(
        "Calibrated blk.0.ffn_up.weight -> {:?} (score={:.5})",
        ffn_decision.quant_type, ffn_decision.kl_score
    );

    let head_decision = quantizer.calibrate_tensor("output.weight", &weights, &[2, 256], &kl_cfg);
    assert_eq!(head_decision.quant_type, kl_cfg.fallback_type);
    println!(
        "Critical tensor output.weight stays at fallback {:?}",
        head_decision.quant_type
    );

    let packed = quantize::quantize_tensor(&weights, ffn_decision.quant_type, 256, None)?;
    let mut builder = GgufBuilder::with_model("llama", "tiny-demo");
    builder.add_raw_tensor(
        "blk.0.ffn_up.weight",
        vec![2, 256],
        ffn_decision.quant_type,
        packed,
    );
    let raw_gguf = builder.build_to_bytes()?;

    let mut cursor = Cursor::new(raw_gguf);
    let content = GgufContent::read(&mut cursor)?;
    assert_eq!(content.architecture(), Some("llama"));
    let info = content
        .get_tensor_info("blk.0.ffn_up.weight")
        .expect("tensor present");
    let raw_tensor = content.read_tensor_data(&mut cursor, "blk.0.ffn_up.weight")?;
    let shape: Vec<i32> = info.dimensions.iter().map(|&d| d as i32).collect();
    let decoded = dequant::dequantize(&raw_tensor, info.dtype, &shape)?;
    assert_eq!(decoded.len(), weights.len());

    Ok(())
}
