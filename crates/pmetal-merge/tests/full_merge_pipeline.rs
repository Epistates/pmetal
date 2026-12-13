//! End-to-end merge pipeline tests covering the Phase 2 robustness work:
//!
//!  * tied-embedding detection drops the duplicate `lm_head.weight`
//!  * tokenizer + config sidecars are copied into the output dir
//!  * post-merge sanity sweep aborts on a tensor full of NaNs
//!  * dry-run mode skips writing weights but still validates structure

use pmetal_merge::{
    MergeBuilder, MergeConfig, MergeMethodConfig, ModelConfig, SanityLevel, TensorLoader, run_merge,
};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use std::collections::HashMap;
use std::path::Path;

fn write_model_dir(dir: &Path, tensors: &[(&str, Vec<f32>, Vec<usize>)], cfg_extra: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let bytes_keep: Vec<(String, Vec<u8>, Vec<usize>)> = tensors
        .iter()
        .map(|(n, vals, shape)| {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect();
            (n.to_string(), bytes, shape.clone())
        })
        .collect();
    let views: HashMap<&str, TensorView<'_>> = bytes_keep
        .iter()
        .map(|(n, b, s)| {
            (
                n.as_str(),
                TensorView::new(Dtype::F16, s.clone(), b).unwrap(),
            )
        })
        .collect();
    let payload = safetensors::serialize(views, None).unwrap();
    std::fs::write(dir.join("model.safetensors"), payload).unwrap();
    let cfg = format!(
        "{{\"model_type\": \"test\", \"hidden_size\": 4{}}}",
        cfg_extra
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::write(dir.join("tokenizer.json"), "{\"version\": \"1.0\"}").unwrap();
    std::fs::write(
        dir.join("special_tokens_map.json"),
        "{\"bos_token\": \"<s>\"}",
    )
    .unwrap();
}

#[test]
fn tied_lm_head_merged_once() {
    let workdir = tempfile::tempdir().unwrap();
    let model_a = workdir.path().join("a");
    let model_b = workdir.path().join("b");

    let embed = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let head = embed.clone();
    let tensors = [
        ("model.embed_tokens.weight", embed, vec![2, 4]),
        ("lm_head.weight", head, vec![2, 4]),
    ];
    // tie_word_embeddings: true → alias should be dropped on save.
    write_model_dir(&model_a, &tensors, ", \"tie_word_embeddings\": true");
    write_model_dir(&model_b, &tensors, ", \"tie_word_embeddings\": true");

    let out = workdir.path().join("out_tied");
    let _ = MergeBuilder::new()
        .method(MergeMethodConfig::Linear)
        .add_model(model_a.to_string_lossy())
        .add_model(model_b.to_string_lossy())
        .output(out.clone())
        .dtype("float16")
        .run()
        .unwrap();

    // Reload and confirm only one of the two names is present.
    let names: Vec<String> = pmetal_merge::SafetensorsLoader::new(&out)
        .unwrap()
        .tensor_names();
    assert!(
        names.iter().any(|n| n == "model.embed_tokens.weight"),
        "embed should survive: {:?}",
        names
    );
    assert!(
        !names.iter().any(|n| n == "lm_head.weight"),
        "lm_head alias should be dropped on tie: {:?}",
        names
    );

    // Sidecars must be copied alongside the weights.
    assert!(out.join("config.json").exists(), "config.json must copy");
    assert!(
        out.join("tokenizer.json").exists(),
        "tokenizer.json must copy"
    );
    assert!(
        out.join("special_tokens_map.json").exists(),
        "special_tokens_map.json must copy"
    );
}

#[test]
fn dry_run_does_not_write_weights() {
    let workdir = tempfile::tempdir().unwrap();
    let model_a = workdir.path().join("a");
    let model_b = workdir.path().join("b");

    let v = vec![1.0_f32, 2.0, 3.0, 4.0];
    let tensors = [("model.embed_tokens.weight", v.clone(), vec![1, 4])];
    write_model_dir(&model_a, &tensors, "");
    write_model_dir(&model_b, &tensors, "");

    let out = workdir.path().join("out_dry");

    let config = MergeConfig::builder()
        .merge_method(MergeMethodConfig::Linear)
        .models(vec![
            ModelConfig {
                model: model_a.to_string_lossy().into_owned(),
                parameters: Default::default(),
            },
            ModelConfig {
                model: model_b.to_string_lossy().into_owned(),
                parameters: Default::default(),
            },
        ])
        .output_path(out.clone())
        .dtype("float16")
        .allow_mixed_dtype(false)
        .sanity(SanityLevel::Quick)
        .dry_run(true)
        .build();

    run_merge(&config).expect("dry run should succeed");
    assert!(
        !out.join("model.safetensors").exists(),
        "dry run must not write weights"
    );
    // Sidecar copy is also skipped in dry-run (no tensors written).
    assert!(
        !out.join("config.json").exists(),
        "dry run must not copy sidecars either"
    );
}

#[test]
fn sanity_quick_rejects_nan_tensor() {
    use pmetal_merge::{MergedTensorReport, SanityLevel, check_tensor};
    use pmetal_runtime::compat::Array;

    // Direct unit-style coverage of the sanity guard — useful when the merge
    // produces a NaN through a numerically degenerate parameter combination.
    let arr = Array::from_f32_slice(&[1.0_f32, f32::NAN, 3.0], &[3]);
    let err = check_tensor("layers.0.weight", &arr, SanityLevel::Quick).unwrap_err();
    assert!(err.to_string().contains("NaN"));

    let arr_clean = Array::from_f32_slice(&[1.0_f32, 2.0, 3.0], &[3]);
    let r = check_tensor("layers.0.weight", &arr_clean, SanityLevel::Full)
        .unwrap()
        .expect("full level reports stats");
    let _: &MergedTensorReport = &r;
    assert!(!r.is_corrupt());
    assert!(r.mean.is_some());
}

#[test]
fn all_merge_methods_run_end_to_end() {
    let workdir = tempfile::tempdir().unwrap();
    let base = workdir.path().join("base");
    let model_a = workdir.path().join("model_a");
    let model_b = workdir.path().join("model_b");
    let side_a = workdir.path().join("side_a");
    let side_b = workdir.path().join("side_b");

    // Non-collinear 2x4 matrices keep SLERP/MultiSlerp/ModelStock well-conditioned.
    let w_base = vec![1.0_f32, 0.5, -0.5, 0.25, -0.25, 1.0, 0.5, -0.5];
    let w_a = vec![1.5_f32, 0.7, -0.2, 0.4, -0.1, 1.4, 0.8, -0.3];
    let w_b = vec![0.8_f32, 1.1, -0.8, 0.1, -0.4, 0.7, 0.9, -0.9];
    write_model_dir(&base, &[("layer.weight", w_base, vec![2, 4])], "");
    write_model_dir(&model_a, &[("layer.weight", w_a, vec![2, 4])], "");
    write_model_dir(&model_b, &[("layer.weight", w_b, vec![2, 4])], "");

    // Sidecars for Fisher ([2, 4] matching weights) and RegMean ([4, 4] input Gram).
    let fisher_vals = vec![2.0_f32; 8];
    let gram_vals = vec![
        2.0_f32, 0.1, 0.0, 0.0, //
        0.1, 2.0, 0.0, 0.0, //
        0.0, 0.0, 2.0, 0.1, //
        0.0, 0.0, 0.1, 2.0,
    ];
    write_model_dir(
        &side_a,
        &[("layer.weight", fisher_vals.clone(), vec![2, 4])],
        "",
    );
    write_model_dir(&side_b, &[("layer.weight", fisher_vals, vec![2, 4])], "");
    // Overwrite sidecars for regmean specifically inside their own subdirs.
    let gram_a = workdir.path().join("gram_a");
    let gram_b = workdir.path().join("gram_b");
    write_model_dir(
        &gram_a,
        &[("layer.weight", gram_vals.clone(), vec![4, 4])],
        "",
    );
    write_model_dir(&gram_b, &[("layer.weight", gram_vals, vec![4, 4])], "");

    let methods = [
        ("linear", MergeMethodConfig::Linear, false),
        ("slerp", MergeMethodConfig::Slerp, false),
        ("multi_slerp", MergeMethodConfig::MultiSlerp, false),
        ("passthrough", MergeMethodConfig::Passthrough, false),
        ("task_arithmetic", MergeMethodConfig::TaskArithmetic, true),
        ("ties", MergeMethodConfig::Ties, true),
        ("dare_ties", MergeMethodConfig::DareTies, true),
        ("dare_linear", MergeMethodConfig::DareLinear, true),
        ("della", MergeMethodConfig::Della, true),
        ("della_linear", MergeMethodConfig::DellaLinear, true),
        ("breadcrumbs", MergeMethodConfig::Breadcrumbs, true),
        ("breadcrumbs_ties", MergeMethodConfig::BreadcrumbsTies, true),
        ("model_stock", MergeMethodConfig::ModelStock, true),
        ("consensus", MergeMethodConfig::Consensus, true),
        ("nearswap", MergeMethodConfig::Nearswap, true),
        ("ram", MergeMethodConfig::Ram, true),
        ("ram_plus", MergeMethodConfig::RamPlus, true),
        (
            "fisher",
            MergeMethodConfig::Fisher {
                fisher_paths: vec![side_a.clone(), side_b.clone()],
                fallback_to_mean: false,
                eps: 1e-6,
            },
            false,
        ),
        (
            "regmean",
            MergeMethodConfig::RegMean {
                gram_paths: vec![gram_a.clone(), gram_b.clone()],
                alpha: 0.9,
                ridge: 1e-3,
                fallback_to_mean: false,
            },
            false,
        ),
    ];

    for (tag, method, needs_base) in methods {
        let out = workdir.path().join(format!("out_{tag}"));
        let mut builder = MergeBuilder::new()
            .method(method)
            .add_model(model_a.to_string_lossy())
            .add_model(model_b.to_string_lossy())
            .output(out.clone())
            .dtype("float32");
        if needs_base {
            builder = builder.base_model(base.to_string_lossy());
        }
        builder
            .run()
            .unwrap_or_else(|e| panic!("end-to-end merge `{tag}` failed: {e}"));

        let st_bytes = std::fs::read(out.join("model.safetensors"))
            .unwrap_or_else(|e| panic!("{tag}: missing model.safetensors: {e}"));
        let st = safetensors::SafeTensors::deserialize(&st_bytes).unwrap();
        let view = st.tensor("layer.weight").expect("layer.weight present");
        assert_eq!(view.dtype(), Dtype::F32, "{tag}: unexpected dtype");
        assert_eq!(view.shape(), &[2, 4], "{tag}: unexpected shape");
        let vals: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{tag}: non-finite values: {vals:?}"
        );
    }
}
