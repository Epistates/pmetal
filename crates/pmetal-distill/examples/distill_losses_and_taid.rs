//! Offline knowledge distillation losses, TAID interpolation, and logit caching.
//!
//! Run with:
//! `cargo run -p pmetal-distill --example distill_losses_and_taid`

use pmetal_distill::{
    CompressionMethod, DistillConfig, Distiller, LogitCache, TaidConfig, TaidDistiller,
};
use pmetal_runtime::compat::Array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Standard KL distillation via YAML config.
    let cfg = DistillConfig::from_yaml("teacher: teacher-demo\nstudent: student-demo\n")?;
    let distiller = Distiller::new(cfg)?;

    let teacher = Array::from_f32_slice(&[2.0, 0.5, 0.1, -0.5, 0.2, 2.2, 0.4, -0.2], &[1, 2, 4]);
    let student = Array::from_f32_slice(&[0.0; 8], &[1, 2, 4]);
    let out = distiller.compute_loss(&teacher, &student, None, None, 0, 10)?;
    println!("Distiller total KL loss: {:.5}", out.total.item::<f32>());

    // 2. Temporally Adaptive Interpolated Distillation (TAID).
    let mut taid = TaidDistiller::new(TaidConfig::default())?;
    for step in 1..=3 {
        let taid_out = taid.compute_loss(&teacher, &student, None, None)?;
        let loss_val = taid_out.distillation.item::<f32>();
        taid.observe(f64::from(loss_val), step, 3);
        println!("TAID step {step}: distil={loss_val:.5}, t={:.3}", taid.t());
    }

    // 3. Offline logit caches (TopK and Sampled) in a temporary directory.
    let tmp = tempfile::tempdir()?;

    let topk_dir = tmp.path().join("topk_cache");
    let mut topk_cache = LogitCache::new(&topk_dir, CompressionMethod::TopK, 2)?;
    topk_cache.cache_sequence(0, &teacher)?;
    topk_cache.save_metadata()?;
    let sparse = LogitCache::load(&topk_dir)?.load_sequence_sparse(0)?;
    println!(
        "Loaded TopK SparseLogits: values shape = {:?}, vocab_size = {}",
        sparse.values().shape(),
        sparse.vocab_size()
    );

    let sampled_dir = tmp.path().join("sampled_cache");
    let mut sampled_cache = LogitCache::new(&sampled_dir, CompressionMethod::Sampled, 4)?
        .with_sampling_temperature(1.0);
    sampled_cache.cache_sequence(0, &teacher)?;
    sampled_cache.save_metadata()?;
    let sampled = LogitCache::load(&sampled_dir)?.load_sequence_sampled(0)?;
    println!(
        "Loaded Sampled SparseTargets: probs shape = {:?}, T = {}",
        sampled.probs().shape(),
        sampled.temperature()
    );

    Ok(())
}
