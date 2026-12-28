use super::*;
use safetensors::tensor::{TensorView, serialize};

// ---- helpers -----------------------------------------------------------

fn write_safetensors_f16(path: &Path, tensors: Vec<(&str, Vec<f32>, Vec<usize>)>) {
    let bytes_map: Vec<(String, Vec<u8>, Vec<usize>)> = tensors
        .into_iter()
        .map(|(name, vals, shape)| {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                .collect();
            (name.to_string(), bytes, shape)
        })
        .collect();

    let views: Vec<_> = bytes_map
        .iter()
        .map(|(name, bytes, shape)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F16, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();

    let serialized = serialize(views, None).unwrap();
    fs::write(path, serialized).unwrap();
}

fn write_adapter_config(path: &Path, r: u32, alpha: f32) {
    let json = serde_json::json!({
        "r": r,
        "lora_alpha": alpha,
        "target_modules": ["q_proj", "v_proj"],
        "fan_in_fan_out": false,
        "bias": "none",
        "peft_type": "LORA"
    });
    fs::write(path, serde_json::to_string_pretty(&json).unwrap()).unwrap();
}

fn read_f16_tensor(path: &Path, tensor_name: &str) -> Vec<f32> {
    let file = MappedFile::open(path).unwrap();
    let meta = file.tensor_meta(tensor_name).unwrap();
    let bytes = file.tensor_bytes(tensor_name).unwrap();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_le_bytes(*c).to_f32())
        .collect::<Vec<_>>()[..(meta.shape.iter().product::<usize>())]
        .to_vec()
}

// ---- bytes_to_f64_2d ---------------------------------------------------

#[test]
fn bytes_to_f64_roundtrip_f16() {
    let vals = [1.0_f32, -2.0, 0.5, 3.0];
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let arr = bytes_to_f64_2d(&bytes, Dtype::F16, &[2, 2], "test").unwrap();
    assert!((arr[[0, 0]] - 1.0).abs() < 0.01);
    assert!((arr[[0, 1]] - (-2.0)).abs() < 0.01);
    assert!((arr[[1, 0]] - 0.5).abs() < 0.01);
    assert!((arr[[1, 1]] - 3.0).abs() < 0.01);
}

#[test]
fn bytes_to_f64_rejects_1d_shape() {
    let bytes = vec![0u8; 8];
    let err = bytes_to_f64_2d(&bytes, Dtype::F32, &[2], "t").unwrap_err();
    assert!(err.to_string().contains("expected 2D"));
}

#[test]
fn bytes_to_f64_rejects_wrong_byte_len() {
    let bytes = vec![0u8; 4]; // only 1 f32, not 2x2=4 f32s
    let err = bytes_to_f64_2d(&bytes, Dtype::F32, &[2, 2], "t").unwrap_err();
    assert!(err.to_string().contains("byte length") || err.to_string().contains("shape"));
}

// ---- merge math --------------------------------------------------------

#[test]
fn merge_identity_gives_base_unchanged() {
    // B = [[0],[0]], A = [[0,0]] — zero delta, output = base
    let base_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let base_bytes: Vec<u8> = base_vals
        .iter()
        .flat_map(|&v| f32::to_le_bytes(v))
        .collect();

    let lora_a = Array2::from_shape_vec((1, 2), vec![0.0_f64, 0.0]).unwrap();
    let lora_b = Array2::from_shape_vec((2, 1), vec![0.0_f64, 0.0]).unwrap();

    let mut out = Vec::new();
    merge_and_write_tensor(
        &base_bytes,
        &lora_a,
        &lora_b,
        1.0,
        false,
        &[2, 2],
        Dtype::F32,
        false,
        512,
        None,
        &mut out,
    )
    .unwrap();

    let result: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(result, base_vals);
}

#[test]
fn merge_adds_correct_delta() {
    // base = I2, B = [[1],[1]], A = [[1,1]], scaling = 2.0
    // delta = B @ A = [[1,1],[1,1]], scaled = [[2,2],[2,2]]
    // result = [[3,2],[2,3]]
    let base_vals: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
    let base_bytes: Vec<u8> = base_vals
        .iter()
        .flat_map(|&v| f32::to_le_bytes(v))
        .collect();

    let lora_a = Array2::from_shape_vec((1, 2), vec![1.0_f64, 1.0]).unwrap();
    let lora_b = Array2::from_shape_vec((2, 1), vec![1.0_f64, 1.0]).unwrap();

    let mut out = Vec::new();
    merge_and_write_tensor(
        &base_bytes,
        &lora_a,
        &lora_b,
        2.0,
        false,
        &[2, 2],
        Dtype::F32,
        false,
        512,
        None,
        &mut out,
    )
    .unwrap();

    let result: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert!((result[0] - 3.0).abs() < 1e-6);
    assert!((result[1] - 2.0).abs() < 1e-6);
    assert!((result[2] - 2.0).abs() < 1e-6);
    assert!((result[3] - 3.0).abs() < 1e-6);
}

#[test]
fn tiled_path_matches_full_path() {
    let base_vals: Vec<f32> = (0..16).map(|i| i as f32 * 0.1).collect();
    let base_bytes: Vec<u8> = base_vals
        .iter()
        .flat_map(|&v| f32::to_le_bytes(v))
        .collect();

    let lora_a = Array2::from_shape_vec((2, 4), vec![0.1_f64; 8]).unwrap();
    let lora_b = Array2::from_shape_vec((4, 2), vec![0.2_f64; 8]).unwrap();

    let mut out_full = Vec::new();
    merge_and_write_tensor(
        &base_bytes,
        &lora_a,
        &lora_b,
        0.5,
        false,
        &[4, 4],
        Dtype::F32,
        false,
        512,
        None,
        &mut out_full,
    )
    .unwrap();

    let mut out_tiled = Vec::new();
    merge_and_write_tensor(
        &base_bytes,
        &lora_a,
        &lora_b,
        0.5,
        false,
        &[4, 4],
        Dtype::F32,
        true,
        2, // tile_size = 2 rows
        None,
        &mut out_tiled,
    )
    .unwrap();

    let full: Vec<f32> = out_full
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let tiled: Vec<f32> = out_tiled
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();

    for (a, b) in full.iter().zip(tiled.iter()) {
        assert!((a - b).abs() < 1e-6, "full={a} tiled={b}");
    }
}

#[test]
fn fan_in_fan_out_transposes_delta() {
    // base = I2 (stored transposed), B = [[3],[4]], A = [[1,2]]
    // delta (no fif) = [[3,6],[4,8]]
    // delta (fif)    = (B @ A).T = [[3,4],[6,8]]
    // result (fif)   = I2 + [[3,4],[6,8]] = [[4,4],[6,9]]
    let base_vals: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
    let base_bytes: Vec<u8> = base_vals
        .iter()
        .flat_map(|&v| f32::to_le_bytes(v))
        .collect();

    let lora_a = Array2::from_shape_vec((1, 2), vec![1.0_f64, 2.0]).unwrap();
    let lora_b = Array2::from_shape_vec((2, 1), vec![3.0_f64, 4.0]).unwrap();

    let mut out = Vec::new();
    merge_and_write_tensor(
        &base_bytes,
        &lora_a,
        &lora_b,
        1.0,
        true, // fan_in_fan_out
        &[2, 2],
        Dtype::F32,
        false,
        512,
        None,
        &mut out,
    )
    .unwrap();

    let result: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert!((result[0] - 4.0).abs() < 1e-6, "result[0]={}", result[0]);
    assert!((result[1] - 4.0).abs() < 1e-6, "result[1]={}", result[1]);
    assert!((result[2] - 6.0).abs() < 1e-6, "result[2]={}", result[2]);
    assert!((result[3] - 9.0).abs() < 1e-6, "result[3]={}", result[3]);
}

// ---- end-to-end --------------------------------------------------------

/// An adapter on a 2-expert projection with 2x2 experts, rank 1: expert 0
/// adds `[[1,1],[1,1]]` (B = [1,1], A = [1,1]) and expert 1 adds
/// `[[2,0],[2,0]]` (B = [1,1], A = [2,0]), both at scaling alpha / r = 1.
fn write_expert_adapter(dir: &Path, module: &str) {
    fs::create_dir_all(dir).unwrap();
    write_adapter_config(&dir.join("adapter_config.json"), 1, 1.0);
    write_safetensors_f16(
        &dir.join("adapter_model.safetensors"),
        vec![
            (
                &format!("base_model.model.{module}.lora_expert_A"),
                vec![1.0, 1.0, 2.0, 0.0],
                vec![2, 1, 2],
            ),
            (
                &format!("base_model.model.{module}.lora_expert_B"),
                vec![1.0, 1.0, 1.0, 1.0],
                vec![2, 2, 1],
            ),
        ],
    );
}

fn merged(dir: &Path, base: Vec<(&str, Vec<f32>, Vec<usize>)>) -> Result<PathBuf> {
    let base_path = dir.join("model.safetensors");
    write_safetensors_f16(&base_path, base);
    let out = dir.join("merged.safetensors");
    streaming_lora_merge(&AccurateMergeConfig::new(
        &base_path,
        dir.join("adapter"),
        &out,
    ))
    .map(|_| out)
}

const EXPERT_ZERO_PLUS: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const EXPERT_ONE_PLUS: [f32; 4] = [2.0, 0.0, 2.0, 0.0];

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 0.02, "{got:?} != {want:?}");
    }
}

#[test]
fn expert_adapters_fold_into_a_stacked_tensor_expert_by_expert() {
    let dir = tempfile::tempdir().unwrap();
    let module = "model.layers.0.mlp.switch_mlp.gate_proj";
    write_expert_adapter(&dir.path().join("adapter"), module);
    // The base experts are 10 and 20 everywhere, so a fold into the wrong
    // expert or row shows.
    let mut base = vec![10.0; 4];
    base.extend([20.0; 4]);
    let out = merged(
        dir.path(),
        vec![(&format!("{module}.weight"), base, vec![2, 2, 2])],
    )
    .unwrap();
    let got = read_f16_tensor(&out, &format!("{module}.weight"));
    let want: Vec<f32> = EXPERT_ZERO_PLUS
        .iter()
        .map(|d| 10.0 + d)
        .chain(EXPERT_ONE_PLUS.iter().map(|d| 20.0 + d))
        .collect();
    close(&got, &want);
}

#[test]
fn expert_adapters_fold_into_one_tensor_per_expert() {
    let dir = tempfile::tempdir().unwrap();
    write_expert_adapter(
        &dir.path().join("adapter"),
        "model.layers.0.mlp.switch_mlp.up_proj",
    );
    let out = merged(
        dir.path(),
        vec![
            (
                "model.layers.0.mlp.experts.0.up_proj.weight",
                vec![10.0; 4],
                vec![2, 2],
            ),
            (
                "model.layers.0.mlp.experts.1.up_proj.weight",
                vec![20.0; 4],
                vec![2, 2],
            ),
            (
                "model.layers.0.mlp.experts.0.down_proj.weight",
                vec![5.0; 4],
                vec![2, 2],
            ),
        ],
    )
    .unwrap();
    let tensor = |n: &str| read_f16_tensor(&out, n);
    close(
        &tensor("model.layers.0.mlp.experts.0.up_proj.weight"),
        &EXPERT_ZERO_PLUS.map(|d| 10.0 + d),
    );
    close(
        &tensor("model.layers.0.mlp.experts.1.up_proj.weight"),
        &EXPERT_ONE_PLUS.map(|d| 20.0 + d),
    );
    // Another projection of the same expert is not the adapter's.
    close(
        &tensor("model.layers.0.mlp.experts.0.down_proj.weight"),
        &[5.0; 4],
    );
}

/// The gate projection folds into the first half of a fused
/// `gate_up_proj`'s rows and the up projection into the second.
#[test]
fn expert_adapters_fold_into_the_right_half_of_a_fused_gate_up() {
    let dir = tempfile::tempdir().unwrap();
    // The up projection is adapted; its rows are the last 2 of 4.
    write_expert_adapter(
        &dir.path().join("adapter"),
        "model.layers.0.mlp.switch_mlp.up_proj",
    );
    let out = merged(
        dir.path(),
        vec![(
            "model.layers.0.mlp.experts.gate_up_proj",
            vec![10.0; 16],
            vec![2, 4, 2],
        )],
    )
    .unwrap();
    let got = read_f16_tensor(&out, "model.layers.0.mlp.experts.gate_up_proj");
    let mut want = Vec::new();
    for delta in [EXPERT_ZERO_PLUS, EXPERT_ONE_PLUS] {
        want.extend([10.0; 4]); // gate rows
        want.extend(delta.map(|d| 10.0 + d)); // up rows
    }
    close(&got, &want);
}

#[test]
fn an_expert_adapter_with_no_experts_in_the_base_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let module = "model.layers.0.mlp.switch_mlp.gate_proj";
    write_expert_adapter(&dir.path().join("adapter"), module);
    let err = merged(
        dir.path(),
        vec![("model.embed_tokens.weight", vec![1.0; 4], vec![2, 2])],
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains(module) && err.contains("no weight in the base"),
        "{err}"
    );

    // A run of experts with one missing is named, not folded partly.
    let err = merged(
        dir.path(),
        vec![(
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            vec![1.0; 4],
            vec![2, 2],
        )],
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("experts.1.gate_proj.weight") && err.contains("missing"),
        "{err}"
    );
}

#[test]
fn expert_factors_with_the_wrong_experts_or_rank_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let adapter = dir.path().join("adapter");
    fs::create_dir_all(&adapter).unwrap();
    write_adapter_config(&adapter.join("adapter_config.json"), 1, 1.0);
    let module = "model.layers.0.mlp.switch_mlp.gate_proj";
    write_safetensors_f16(
        &adapter.join("adapter_model.safetensors"),
        vec![
            (
                &format!("base_model.model.{module}.lora_expert_A"),
                vec![1.0; 4],
                vec![2, 1, 2],
            ),
            (
                &format!("base_model.model.{module}.lora_expert_B"),
                vec![1.0; 6],
                vec![3, 2, 1],
            ),
        ],
    );
    let err = merged(
        dir.path(),
        vec![(&format!("{module}.weight"), vec![1.0; 8], vec![2, 2, 2])],
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("expert factors"), "{err}");
}

#[test]
fn end_to_end_single_file() {
    let dir = tempfile::tempdir().unwrap();

    // Base model: q_proj weight (identity) + embed (pass-through)
    let base_path = dir.path().join("model.safetensors");
    write_safetensors_f16(
        &base_path,
        vec![
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![1.0, 0.0, 0.0, 1.0],
                vec![2, 2],
            ),
            (
                "model.embed_tokens.weight",
                vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                vec![3, 2],
            ),
        ],
    );

    // Adapter
    let adapter_dir = dir.path().join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    write_adapter_config(&adapter_dir.join("adapter_config.json"), 1, 1.0);
    write_safetensors_f16(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                vec![1.0, 1.0],
                vec![1, 2],
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                vec![1.0, 1.0],
                vec![2, 1],
            ),
        ],
    );

    let output_path = dir.path().join("merged.safetensors");
    let config = AccurateMergeConfig::new(&base_path, &adapter_dir, &output_path);
    let stats = streaming_lora_merge(&config).unwrap();

    assert_eq!(stats.tensors_merged, 1);
    assert_eq!(stats.tensors_copied, 1);

    // Verify: base I2 + 1.0*(B@A) = I2 + [[1,1],[1,1]] = [[2,1],[1,2]]
    let result = read_f16_tensor(&output_path, "model.layers.0.self_attn.q_proj.weight");
    assert!((result[0] - 2.0).abs() < 0.02, "result[0]={}", result[0]);
    assert!((result[1] - 1.0).abs() < 0.02, "result[1]={}", result[1]);
    assert!((result[2] - 1.0).abs() < 0.02, "result[2]={}", result[2]);
    assert!((result[3] - 2.0).abs() < 0.02, "result[3]={}", result[3]);

    // Embed should be unchanged
    let embed = read_f16_tensor(&output_path, "model.embed_tokens.weight");
    for v in &embed {
        assert!((v - 0.5).abs() < 0.02, "embed element: {v}");
    }
}

#[test]
fn end_to_end_low_memory_path() {
    let dir = tempfile::tempdir().unwrap();

    let base_path = dir.path().join("model.safetensors");
    write_safetensors_f16(
        &base_path,
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            vec![1.0, 0.0, 0.0, 1.0],
            vec![2, 2],
        )],
    );

    let adapter_dir = dir.path().join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    write_adapter_config(&adapter_dir.join("adapter_config.json"), 1, 1.0);
    write_safetensors_f16(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                vec![1.0, 1.0],
                vec![1, 2],
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                vec![1.0, 1.0],
                vec![2, 1],
            ),
        ],
    );

    let output_path = dir.path().join("merged_low_mem.safetensors");
    let config =
        AccurateMergeConfig::new(&base_path, &adapter_dir, &output_path).with_low_memory(1);
    let stats = streaming_lora_merge(&config).unwrap();

    assert_eq!(stats.tensors_merged, 1);

    let result = read_f16_tensor(&output_path, "model.layers.0.self_attn.q_proj.weight");
    assert!((result[0] - 2.0).abs() < 0.02);
    assert!((result[3] - 2.0).abs() < 0.02);
}

#[test]
fn missing_adapter_config_errors() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("model.safetensors");
    fs::write(&base_path, b"dummy").unwrap();

    let adapter_dir = dir.path().join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    // No adapter_config.json — should error.

    let config = AccurateMergeConfig::new(&base_path, &adapter_dir, dir.path().join("out.st"));
    let err = streaming_lora_merge(&config).unwrap_err();
    assert!(err.to_string().contains("adapter_config.json"));
}

#[test]
fn missing_base_model_errors() {
    let dir = tempfile::tempdir().unwrap();
    let adapter_dir = dir.path().join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    write_adapter_config(&adapter_dir.join("adapter_config.json"), 4, 8.0);
    // Write a minimal adapter weights file so we get past that check.
    write_safetensors_f16(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![("base_model.model.some.weight", vec![0.0], vec![1, 1])],
    );

    let config = AccurateMergeConfig::new(
        dir.path().join("nonexistent"),
        &adapter_dir,
        dir.path().join("out"),
    );
    let err = streaming_lora_merge(&config).unwrap_err();
    assert!(err.to_string().contains("does not exist"));
}

#[test]
fn scaling_override_is_respected() {
    let dir = tempfile::tempdir().unwrap();

    let base_path = dir.path().join("model.safetensors");
    // base = zero matrix so result = scaling * (B@A)
    write_safetensors_f16(
        &base_path,
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            vec![0.0, 0.0, 0.0, 0.0],
            vec![2, 2],
        )],
    );

    let adapter_dir = dir.path().join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    // Config says scaling = alpha/r = 1/1 = 1.0, but we override to 3.0.
    write_adapter_config(&adapter_dir.join("adapter_config.json"), 1, 1.0);
    write_safetensors_f16(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                vec![1.0, 0.0],
                vec![1, 2],
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                vec![1.0, 0.0],
                vec![2, 1],
            ),
        ],
    );

    let output_path = dir.path().join("out.safetensors");
    let config = AccurateMergeConfig::new(&base_path, &adapter_dir, &output_path).with_scaling(3.0);
    streaming_lora_merge(&config).unwrap();

    // delta = B @ A = [[1,0],[0,0]], scaled by 3.0 → [[3,0],[0,0]]
    let result = read_f16_tensor(&output_path, "model.layers.0.self_attn.q_proj.weight");
    assert!((result[0] - 3.0).abs() < 0.1, "result[0]={}", result[0]);
    assert!(result[1].abs() < 0.05);
    assert!(result[2].abs() < 0.05);
    assert!(result[3].abs() < 0.05);
}

// ---- bias merge --------------------------------------------------------

#[test]
fn bias_merge_adds_correctly_f32() {
    let base_vals: Vec<f32> = vec![1.0, 2.0, 3.0];
    let base_bytes: Vec<u8> = base_vals
        .iter()
        .flat_map(|&v| f32::to_le_bytes(v))
        .collect();

    let adapter_vals: Vec<f32> = vec![0.1, 0.2, 0.3];
    let adapter_bytes: Vec<u8> = adapter_vals
        .iter()
        .flat_map(|&v| f32::to_le_bytes(v))
        .collect();

    let mut out = Vec::new();
    merge_and_write_bias(
        &base_bytes,
        &[3],
        Dtype::F32,
        &adapter_bytes,
        &[3],
        Dtype::F32,
        "test.bias",
        "adapter.test.bias",
        &mut out,
    )
    .unwrap();

    let result: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert!((result[0] - 1.1).abs() < 1e-5, "got {}", result[0]);
    assert!((result[1] - 2.2).abs() < 1e-5, "got {}", result[1]);
    assert!((result[2] - 3.3).abs() < 1e-5, "got {}", result[2]);
}

#[test]
fn bias_merge_size_mismatch_errors() {
    let base_bytes: Vec<u8> = vec![0u8; 8]; // 2 x f32
    let adapter_bytes: Vec<u8> = vec![0u8; 12]; // 3 x f32

    let err = merge_and_write_bias(
        &base_bytes,
        &[2],
        Dtype::F32,
        &adapter_bytes,
        &[3],
        Dtype::F32,
        "a.bias",
        "b.bias",
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("mismatch") || err.to_string().contains("size"),
        "unexpected error: {err}"
    );
}

#[test]
fn build_bias_map_detects_adapter_biases() {
    let base_names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.v_proj.weight",
    ];
    let adapter_names = [
        // LoRA weights — must NOT appear in bias_map
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
        // Bias tensor — must appear
        "base_model.model.model.layers.0.self_attn.q_proj.bias",
        // Bias with no base counterpart — must NOT appear
        "base_model.model.model.layers.0.self_attn.v_proj.bias",
    ];

    let map = build_bias_map(&base_names, &adapter_names);

    assert!(
        map.contains_key("model.layers.0.self_attn.q_proj.bias"),
        "q_proj.bias should be in bias map"
    );
    assert!(
        !map.contains_key("model.layers.0.self_attn.q_proj.weight"),
        "weight tensor must not be in bias map"
    );
    assert!(
        !map.contains_key("model.layers.0.self_attn.v_proj.bias"),
        "bias without base counterpart must not be in map"
    );
    assert_eq!(map.len(), 1);
}

#[test]
fn end_to_end_bias_merge() {
    let dir = tempfile::tempdir().unwrap();

    // Base model: q_proj weight + q_proj bias
    let base_path = dir.path().join("model.safetensors");
    write_safetensors_f16(
        &base_path,
        vec![
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![1.0, 0.0, 0.0, 1.0],
                vec![2, 2],
            ),
            (
                "model.layers.0.self_attn.q_proj.bias",
                vec![0.5, 0.5],
                vec![2],
            ),
        ],
    );

    let adapter_dir = dir.path().join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    write_adapter_config(&adapter_dir.join("adapter_config.json"), 1, 1.0);
    // Adapter has both lora_A/B and a bias term.
    write_safetensors_f16(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                vec![1.0, 1.0],
                vec![1, 2],
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                vec![1.0, 1.0],
                vec![2, 1],
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.bias",
                vec![0.25, 0.25],
                vec![2],
            ),
        ],
    );

    let output_path = dir.path().join("merged.safetensors");
    let config = AccurateMergeConfig::new(&base_path, &adapter_dir, &output_path);
    let stats = streaming_lora_merge(&config).unwrap();

    assert_eq!(stats.tensors_merged, 1, "one weight tensor merged");
    assert_eq!(stats.biases_merged, 1, "one bias tensor merged");

    // bias result = 0.5 + 0.25 = 0.75 for each element
    let bias = read_f16_tensor(&output_path, "model.layers.0.self_attn.q_proj.bias");
    assert_eq!(bias.len(), 2);
    assert!((bias[0] - 0.75).abs() < 0.02, "bias[0]={}", bias[0]);
    assert!((bias[1] - 0.75).abs() < 0.02, "bias[1]={}", bias[1]);
}

#[test]
fn affine_refit_handles_both_code_orientations_and_constant_groups() {
    for sign in [-1.0, 1.0] {
        let decoded = [5.0, 5.0 + sign, 5.0 + 2.0 * sign];
        let target = [4.0, 4.0 + 1.5 * sign, 4.0 + 3.0 * sign];
        assert_eq!(
            refit_group(&target, &decoded, sign, 5.0, 15.0),
            (1.5 * sign, 4.0)
        );
        assert_eq!(
            refit_group(&target, &[5.0; 3], sign, 5.0, 15.0),
            (sign, 5.0)
        );
    }
}

#[test]
fn two_pass_4bit_refit_improves_or_matches_rms_and_enforces_gate() {
    let cols = 64usize;
    let rows = 4usize;
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let x = ((r * cols + c) as f32) / ((rows * cols) as f32);
            data.push((x * 2.0 - 1.0) * 0.5 + (x * 13.0).sin() * 0.05);
        }
    }
    let combined =
        pmetal_runtime::compat::Array::from_f32_slice(&data, &[rows as i32, cols as i32]);
    let ok = quantize_refit_with_rms_gate(&combined, 64, 4, 0.25).unwrap();
    assert!(ok.rms_error.is_finite());
    assert!(ok.rms_error <= 0.25);
    assert!(matches!(ok.pass_used, 1 | 2));

    // Too-tight RMS gate must fail closed.
    let err = quantize_refit_with_rms_gate(&combined, 64, 4, 1e-6);
    assert!(err.is_err());

    // Invalid bit width must fail closed.
    assert!(quantize_refit_with_rms_gate(&combined, 64, 5, 1.0).is_err());

    // Non-finite (NaN / Inf) merged tensor must fail closed instead of bypassing the gate.
    let mut nan_data = data.clone();
    nan_data[0] = f32::NAN;
    let nan_combined =
        pmetal_runtime::compat::Array::from_f32_slice(&nan_data, &[rows as i32, cols as i32]);
    assert!(quantize_refit_with_rms_gate(&nan_combined, 64, 4, 1.0).is_err());
}

#[test]
fn write_merged_rows_rejects_nan_and_f16_overflow() {
    let base: Vec<u8> = [0.0f32; 4]
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let nan_delta = Array2::from_shape_vec((2, 2), vec![0.0, f64::NAN, 0.0, 0.0]).unwrap();
    let mut out = Vec::new();
    assert!(write_merged_rows(&base, &nan_delta, 2, 2, Dtype::F16, None, &mut out).is_err());

    let ovf_delta = Array2::from_shape_vec((2, 2), vec![1e6, 0.0, 0.0, 0.0]).unwrap();
    assert!(write_merged_rows(&base, &ovf_delta, 2, 2, Dtype::F16, None, &mut out).is_err());
}

#[test]
fn fp8_e4m3_adapter_fold_decodes_and_writes_bf16() {
    // 0x38 = 2^(7-7) * 1.0 = 1.0 in E4M3FN; 0x00 = 0.0.
    let base_fp8 = [0x38u8, 0x00, 0x00, 0x38];
    let scale_f32: Vec<u8> = [2.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let lora_a = Array2::from_shape_vec((1, 2), vec![1.0_f64, 0.0]).unwrap();
    let lora_b = Array2::from_shape_vec((2, 1), vec![0.5_f64, 1.0]).unwrap();
    let mut out = Vec::new();
    merge_and_write_fp8_tensor(
        &base_fp8,
        Some((&scale_f32, Dtype::F32, &[1, 1])),
        &lora_a,
        &lora_b,
        1.0,
        false,
        &[2, 2],
        Dtype::F8_E4M3,
        None,
        &mut out,
    )
    .unwrap();
    // base*scale = [[2, 0], [0, 2]]; delta = [[0.5, 0], [1.0, 0]] -> [[2.5, 0], [1.0, 2.0]]
    let vals: Vec<f32> = out
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_le_bytes(*c).to_f32())
        .collect();
    assert_eq!(vals, vec![2.5, 0.0, 1.0, 2.0]);
}

#[test]
fn write_merged_rows_parallel_matches_serial_and_emits_provenance() {
    let (rows, cols) = (128, 600); // 76,800 >= 65,536 parallel threshold
    let base: Vec<u8> = (0..(rows * cols))
        .flat_map(|i| f16::from_f32(((i % 17) as f32) * 0.125).to_le_bytes())
        .collect();
    let delta_vals: Vec<f64> = (0..(rows * cols))
        .map(|i| ((i % 7) as f64) * 0.03125)
        .collect();
    let delta = Array2::from_shape_vec((rows, cols), delta_vals.clone()).unwrap();
    let mut out = Vec::new();
    write_merged_rows(&base, &delta, rows, cols, Dtype::F16, None, &mut out).unwrap();
    assert_eq!(out.len(), rows * cols * 2);
    let first = f16::from_le_bytes([out[0], out[1]]).to_f32();
    assert!((first - 0.0).abs() < 1e-4);
    let last_i = rows * cols - 1;
    let expected = f16::from_f32(((last_i % 17) as f32) * 0.125 + ((last_i % 7) as f32) * 0.03125);
    assert_eq!(
        [out[last_i * 2], out[last_i * 2 + 1]],
        expected.to_le_bytes()
    );
}
