//! Offline FLUX flow-matching scheduler steps and diffusion LoRA spec parsing.
//!
//! Run with:
//! `cargo run -p pmetal-image --example flux_scheduler_and_lora`

use pmetal_image::{
    FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler, LoraSpec,
    calculate_dynamic_shift,
};
use pmetal_runtime::compat::{Array, Dtype, ops};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = FlowMatchEulerDiscreteConfig {
        use_dynamic_shifting: true,
        ..Default::default()
    };
    let mu = calculate_dynamic_shift(4096, &cfg);

    let mut scheduler = FlowMatchEulerDiscreteScheduler::new(cfg);
    scheduler.set_timesteps(4, Some(mu))?;
    println!("FLUX 4-step sigmas (mu={mu:.3}): {:?}", scheduler.sigmas());

    let sample = ops::zeros(&[1, 16, 16], Dtype::Float32);
    let noise = ops::ones(&[1, 16, 16], Dtype::Float32);
    let mut x = scheduler.scale_noise(&sample, 0, &noise)?;
    for step_idx in 0..scheduler.timesteps().len() {
        let model_pred = Array::from_f32(0.1).broadcast_to(x.shape());
        x = scheduler.step(&model_pred, step_idx, &x)?;
    }
    x.eval();
    println!(
        "Completed Euler flow trajectory; output shape = {:?}",
        x.shape()
    );

    let spec = LoraSpec::parse("weights/detail_lora.safetensors:0.75")?;
    assert_eq!(spec.path.to_str(), Some("weights/detail_lora.safetensors"));
    assert!((spec.scale - 0.75).abs() < 1e-6);
    println!("Parsed LoRA spec: {:?} @ scale {}", spec.path, spec.scale);

    Ok(())
}
