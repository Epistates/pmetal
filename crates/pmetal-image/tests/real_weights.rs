//! Real-weights verification against local Kandinsky ImageSR 2.0 snapshots.

use std::path::Path;

use image::{GenericImageView, ImageReader, RgbImage};
use pmetal_image::{KandinskyImageSrPipeline, QuantizationMode, UpscaleOptions};

const BAKED_SNAPSHOT: &str = "/Volumes/Elements/huggingface/hub/models--kandinskylab--Kandinsky-ImageSR-2.0/snapshots/2b5a3acd2f42c87d9a5125c51cc15a47e21bffe2";
const DIFFUSERS_SNAPSHOT: &str = "/Volumes/Elements/huggingface/hub/models--kandinskylab--Kandinsky-ImageSR-2.0-Diffusers/snapshots/dc12e9842f9756290d802ba5a72d3d170b07b519";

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

fn load_test_crop(snapshot: &Path) -> image::DynamicImage {
    let poster = Path::new(BAKED_SNAPSHOT).join("assets/promo_poster.png");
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

fn verify_snapshot(snapshot: &Path, quant: QuantizationMode, label: &str) {
    assert!(
        snapshot.is_dir(),
        "snapshot not present at {}",
        snapshot.display()
    );
    let crop = load_test_crop(snapshot);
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
}

#[test]
#[ignore = "requires local Kandinsky ImageSR 2.0 snapshots and Apple Silicon GPU"]
fn real_weights_baked_and_diffusers_x1_parity() {
    verify_snapshot(
        Path::new(BAKED_SNAPSHOT),
        QuantizationMode::None,
        "baked-bf16",
    );
    verify_snapshot(Path::new(BAKED_SNAPSHOT), QuantizationMode::Q8, "baked-q8");
    verify_snapshot(
        Path::new(DIFFUSERS_SNAPSHOT),
        QuantizationMode::None,
        "diffusers-bf16",
    );
}
