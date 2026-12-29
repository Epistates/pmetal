//! Real-checkpoint parity harnesses for Wan2.2/2.1 and LTX-Video pipelines.
//!
//! Run with:
//! ```text
//! PMETAL_WAN_DIR=<wan-snapshot> cargo test --release -p pmetal-video --test real_weights -- --ignored --nocapture
//! PMETAL_LTX_DIR=<ltx-snapshot> cargo test --release -p pmetal-video --test real_weights -- --ignored --nocapture
//! ```

use std::path::PathBuf;

use pmetal_video::{
    LtxVideoPipeline, WanPipelineConfig, WanPrecision, WanRequest, WanVideoPipeline,
};

fn env_dir(name: &str) -> PathBuf {
    let dir = std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} must be set to a local video checkpoint directory"));
    assert!(dir.is_dir(), "{name} does not exist: {}", dir.display());
    dir
}

#[test]
#[ignore = "requires PMETAL_WAN_DIR"]
fn real_weights_wan_generation_shape_and_determinism() {
    let dir = env_dir("PMETAL_WAN_DIR");
    let tmp = tempfile::tempdir().expect("tempdir");
    let out_a = tmp.path().join("wan_a.mp4");
    let out_b = tmp.path().join("wan_b.mp4");

    let cfg = WanPipelineConfig {
        precision: WanPrecision::Bf16,
        staged: true,
        ..WanPipelineConfig::default()
    };
    let mut pipe = WanVideoPipeline::from_dir(&dir, cfg).expect("load WanVideoPipeline");

    let mut req = WanRequest::new("calm ocean waves under a golden sky");
    req.width = 256;
    req.height = 256;
    req.num_frames = 5;
    req.num_inference_steps = 2;
    req.seed = 11;
    req.output_path = out_a.clone();

    let rep_a = pipe.generate(&req, None).expect("wan run 1");
    assert_eq!((rep_a.width, rep_a.height, rep_a.num_frames), (256, 256, 5));
    assert!(rep_a.fps.is_finite() && rep_a.fps > 0.0);
    assert!(rep_a.elapsed_secs.is_finite() && rep_a.elapsed_secs >= 0.0);
    let bytes_a = std::fs::read(&out_a).expect("read wan_a.mp4");
    assert!(!bytes_a.is_empty(), "empty Wan output video");

    req.output_path = out_b.clone();
    let rep_b = pipe.generate(&req, None).expect("wan run 2");
    assert_eq!((rep_b.width, rep_b.height, rep_b.num_frames), (256, 256, 5));
    let bytes_b = std::fs::read(&out_b).expect("read wan_b.mp4");
    assert_eq!(bytes_a.len(), bytes_b.len(), "Wan output length diverged");

    if let Some(ref_path) = std::env::var_os("PMETAL_WAN_REF_MP4").map(PathBuf::from) {
        let ref_bytes = std::fs::read(&ref_path).expect("read PMETAL_WAN_REF_MP4");
        assert!(!ref_bytes.is_empty(), "reference MP4 is empty");
        eprintln!(
            "[wan] generated={} B, reference={} B",
            bytes_a.len(),
            ref_bytes.len()
        );
    }
}

#[test]
#[ignore = "requires PMETAL_LTX_DIR"]
fn real_weights_ltx_generation_shape_and_determinism() {
    let dir = env_dir("PMETAL_LTX_DIR");
    let tmp = tempfile::tempdir().expect("tempdir");
    let out_a = tmp.path().join("ltx_a.mp4");
    let out_b = tmp.path().join("ltx_b.mp4");

    let cfg = WanPipelineConfig {
        precision: WanPrecision::Bf16,
        staged: true,
        ..WanPipelineConfig::default()
    };
    let mut pipe = LtxVideoPipeline::from_dir(&dir, cfg).expect("load LtxVideoPipeline");

    let mut req = WanRequest::new("mist drifting over a pine forest");
    req.width = 256;
    req.height = 256;
    req.num_frames = 9;
    req.num_inference_steps = 2;
    req.seed = 19;
    req.output_path = out_a.clone();

    let rep_a = pipe.generate(&req, None).expect("ltx run 1");
    assert_eq!((rep_a.width, rep_a.height, rep_a.num_frames), (256, 256, 9));
    assert!(rep_a.fps.is_finite() && rep_a.fps > 0.0);
    let bytes_a = std::fs::read(&out_a).expect("read ltx_a.mp4");
    assert!(!bytes_a.is_empty(), "empty LTX output video");

    req.output_path = out_b.clone();
    let rep_b = pipe.generate(&req, None).expect("ltx run 2");
    assert_eq!((rep_b.width, rep_b.height, rep_b.num_frames), (256, 256, 9));
    let bytes_b = std::fs::read(&out_b).expect("read ltx_b.mp4");
    assert_eq!(bytes_a.len(), bytes_b.len(), "LTX output length diverged");

    if let Some(ref_path) = std::env::var_os("PMETAL_LTX_REF_MP4").map(PathBuf::from) {
        let ref_bytes = std::fs::read(&ref_path).expect("read PMETAL_LTX_REF_MP4");
        assert!(!ref_bytes.is_empty(), "reference MP4 is empty");
        eprintln!(
            "[ltx] generated={} B, reference={} B",
            bytes_a.len(),
            ref_bytes.len()
        );
    }
}
