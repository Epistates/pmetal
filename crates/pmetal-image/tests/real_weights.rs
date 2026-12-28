//! Real-weights verification against local Kandinsky ImageSR 2.0 snapshots.
//!
//! Run with:
//! ```text
//! PMETAL_KANDINSKY_BAKED_DIR=<baked-snapshot> \
//! PMETAL_KANDINSKY_DIFFUSERS_DIR=<diffusers-snapshot> \
//!     cargo test --release -p pmetal-image --test real_weights -- --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};

use image::{GenericImageView, ImageReader, RgbImage};
use pmetal_image::{KandinskyImageSrPipeline, QuantizationMode, UpscaleOptions};

fn snapshot_dir(env_var: &str) -> PathBuf {
    std::env::var_os(env_var)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!("{env_var} must be set to a local Kandinsky ImageSR 2.0 snapshot")
        })
}

fn psnr_db(a: &RgbImage, b: &RgbImage) -> f64 {
    assert_eq!(a.dimensions(), b.dimensions());
    let a_raw = a.as_raw();
    let b_raw = b.as_raw();
    let mse: f64 = a_raw
        .iter()
        .zip(b_raw.iter())
        .map(|(&x, &y)| {
            let d = (f64::from(x) - f64::from(y)) / 255.0;
            d * d
        })
        .sum::<f64>()
        / a_raw.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    }
}

fn load_test_crop(baked_snapshot: &Path, snapshot: &Path) -> image::DynamicImage {
    let poster = baked_snapshot.join("assets/promo_poster.png");
    let source = if poster.is_file() {
        poster
    } else {
        snapshot.join("assets/promo_poster.png")
    };
    let img = ImageReader::open(&source)
        .expect("open promo_poster.png")
        .decode()
        .expect("decode promo_poster.png");
    let (w, h) = img.dimensions();
    let cw = w.min(1024);
    let ch = h.min(1024);
    img.crop_imm((w - cw) / 2, (h - ch) / 2, cw, ch)
}

fn verify_snapshot(
    baked_snapshot: &Path,
    snapshot: &Path,
    quant: QuantizationMode,
    label: &str,
) -> RgbImage {
    assert!(
        snapshot.is_dir(),
        "snapshot not present at {}",
        snapshot.display()
    );
    let crop = load_test_crop(baked_snapshot, snapshot);
    let input_rgb = crop.to_rgb8();

    let pipe = KandinskyImageSrPipeline::from_dir(snapshot, quant)
        .unwrap_or_else(|e| panic!("[{label}] failed to load pipeline: {e}"));

    let (out_rgb, report) = pipe
        .upscale_image(
            &crop,
            &UpscaleOptions {
                upscale_factor: 1,
                creativity: Some(4),
                ..UpscaleOptions::default()
            },
            None,
        )
        .unwrap_or_else(|e| panic!("[{label}] upscale_image failed: {e}"));

    assert_eq!(out_rgb.dimensions(), input_rgb.dimensions());
    let psnr = psnr_db(&input_rgb, &out_rgb);
    eprintln!(
        "[{label}] {}x{}, {} tiles, t={:.4}, {:.2} s, PSNR vs input={:.2} dB, active MLX={:.1} MiB",
        report.output_size.0,
        report.output_size.1,
        report.tiles,
        report.timestep,
        report.elapsed_secs,
        psnr,
        report.active_memory_bytes as f64 / (1024.0 * 1024.0),
    );
    assert!(
        psnr > 20.0,
        "[{label}] unexpectedly low PSNR ({psnr:.2} dB) — check VAE/DiT alignment"
    );
    out_rgb
}

#[test]
#[ignore = "requires PMETAL_KANDINSKY_BAKED_DIR and PMETAL_KANDINSKY_DIFFUSERS_DIR"]
fn real_weights_baked_and_diffusers_x1_parity() {
    let baked = snapshot_dir("PMETAL_KANDINSKY_BAKED_DIR");
    let diffusers = snapshot_dir("PMETAL_KANDINSKY_DIFFUSERS_DIR");
    let baked_out = verify_snapshot(&baked, &baked, QuantizationMode::None, "baked-bf16");
    let q8_out = verify_snapshot(&baked, &baked, QuantizationMode::Q8, "baked-q8");
    let diffusers_out =
        verify_snapshot(&baked, &diffusers, QuantizationMode::None, "diffusers-bf16");
    let baked_vs_diffusers = psnr_db(&baked_out, &diffusers_out);
    assert!(
        baked_vs_diffusers > 30.0,
        "baked vs diffusers parity too low: {baked_vs_diffusers:.2} dB"
    );
    let baked_vs_q8 = psnr_db(&baked_out, &q8_out);
    assert!(
        baked_vs_q8 > 25.0,
        "baked vs q8 parity too low: {baked_vs_q8:.2} dB"
    );
}

#[test]
#[ignore = "requires PMETAL_FLUX_DIR"]
fn real_weights_flux_shape_finiteness_and_determinism() {
    let dir = std::env::var_os("PMETAL_FLUX_DIR")
        .map(PathBuf::from)
        .expect("PMETAL_FLUX_DIR must be set to a local FLUX Diffusers snapshot");
    assert!(dir.is_dir(), "FLUX snapshot missing: {}", dir.display());

    let pipe = pmetal_image::FluxPipeline::from_dir(&dir, QuantizationMode::None, None, &[])
        .expect("load FluxPipeline");
    let opts = pmetal_image::FluxGenerationOptions {
        width: 256,
        height: 256,
        num_inference_steps: 2,
        guidance_scale: 0.0,
        seed: 7,
    };
    let a = pipe
        .generate("a minimalist ceramic vase", &opts)
        .expect("run 1");
    let b = pipe
        .generate("a minimalist ceramic vase", &opts)
        .expect("run 2");
    assert_eq!(a.dimensions(), (256, 256));
    assert_eq!(b.dimensions(), (256, 256));
    let psnr = psnr_db(&a, &b);
    eprintln!(
        "[flux] {}x{}, determinism PSNR={psnr:.2} dB",
        a.width(),
        a.height()
    );
    assert!(
        psnr > 45.0,
        "FLUX output not deterministic: PSNR={psnr:.2} dB"
    );

    if let Some(ref_path) = std::env::var_os("PMETAL_FLUX_REF_PNG").map(PathBuf::from) {
        let reference = ImageReader::open(&ref_path)
            .expect("open PMETAL_FLUX_REF_PNG")
            .decode()
            .expect("decode PMETAL_FLUX_REF_PNG")
            .to_rgb8();
        let ref_psnr = psnr_db(&a, &reference);
        eprintln!("[flux] vs reference PSNR={ref_psnr:.2} dB");
        assert!(
            ref_psnr > 20.0,
            "FLUX reference parity too low: {ref_psnr:.2} dB"
        );
    }
}
