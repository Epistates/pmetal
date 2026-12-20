//! Host-only checkpoint security tests for `pmetal-hub`.
//!
//! Covers:
//! - Restricted PyTorch unpickler rejecting code-execution gadgets (`os.system`,
//!   `builtins.eval`, `subprocess.Popen`), unknown opcodes, truncated buffers,
//!   oversized string claims, and deep/cyclic container abuse.
//! - Path traversal rejection in `verify_model_dir` for `model.safetensors.index.json`.
//! - LFS SHA-256 verification and valid safetensors / PyTorch archive boundaries.

use pmetal_hub::torch::testing::{FixtureTensor, stored_zip};
use pmetal_hub::torch::{TorchArchive, fuzz_unpickle};
use pmetal_hub::verify_model_dir;
use std::path::Path;

fn write_minimal_safetensors(path: &Path, tensor_name: &str, dtype: &str, shape: &[usize]) {
    let elem_bytes = match dtype {
        "F32" => 4usize,
        "F16" | "BF16" => 2usize,
        _ => 1usize,
    };
    let nbytes = shape.iter().product::<usize>() * elem_bytes;
    let header = serde_json::json!({
        tensor_name: {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [0, nbytes],
        }
    })
    .to_string();
    let header_bytes = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + nbytes);
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header_bytes);
    file_bytes.resize(file_bytes.len() + nbytes, 0u8);
    std::fs::write(path, file_bytes).expect("write safetensors");
}

fn open_pickle_as_archive(dir: &Path, pickle_bytes: &[u8]) -> Result<TorchArchive, String> {
    let archive = stored_zip(&[("archive/data.pkl", pickle_bytes)], false);
    let path = dir.join("evil.pt");
    std::fs::write(&path, archive).expect("write zip");
    TorchArchive::open(&path).map_err(|e| e.to_string())
}

#[test]
fn unpickler_rejects_code_execution_gadgets() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gadgets = [
        ("os", "system", "id"),
        ("posix", "system", "uname -a"),
        ("builtins", "eval", "1+1"),
        ("builtins", "exec", "pass"),
        ("subprocess", "Popen", "sh"),
    ];
    for (module, name, arg) in gadgets {
        let mut p = vec![0x80, 2];
        p.extend_from_slice(format!("c{module}\n{name}\n").as_bytes());
        p.push(0x8c);
        p.push(arg.len() as u8);
        p.extend_from_slice(arg.as_bytes());
        p.extend_from_slice(&[0x85, b'R', b'.']);

        let err =
            open_pickle_as_archive(dir.path(), &p).expect_err("gadget pickle must be rejected");
        assert!(
            err.contains(module) || err.contains(name) || err.contains("call of"),
            "unexpected error for {module}.{name}: {err}"
        );
    }
}

#[test]
fn unpickler_rejects_oversized_allocations_and_truncation() {
    let dir = tempfile::tempdir().expect("tempdir");

    // BINUNICODE claiming ~2 GiB length with 1 byte present.
    let huge_str = [0x80, 2, b'X', 0xff, 0xff, 0xff, 0x7f, b'a'];
    assert!(open_pickle_as_archive(dir.path(), &huge_str).is_err());

    // SHORT_BINBYTES truncated mid-payload.
    let trunc_bytes = [0x80, 2, b'C', 0x40, b'x', b'y'];
    assert!(open_pickle_as_archive(dir.path(), &trunc_bytes).is_err());

    // Unknown opcode 0xfe.
    let bad_op = [0x80, 2, 0xfe];
    assert!(open_pickle_as_archive(dir.path(), &bad_op).is_err());

    // Empty pickle.
    assert!(open_pickle_as_archive(dir.path(), &[]).is_err());
}

#[test]
fn unpickler_survives_deep_nesting_and_self_referential_amplification() {
    // Deeply nested list/tuple chain via repeated MARK + LIST/TUPLE.
    let mut deep = Vec::new();
    deep.extend_from_slice(&[0x80, 2]);
    deep.extend(std::iter::repeat_n(b'(', 1024));
    deep.push(b'N');
    deep.extend(std::iter::repeat_n(b't', 1024));
    deep.push(b'.');
    // Must never stack-overflow or panic.
    fuzz_unpickle(&deep);

    // Self-referential dict DUP amplification storm.
    let mut storm = vec![0x80, 2, b'}'];
    storm.extend(std::iter::repeat_n(b'2', 200));
    storm.extend(std::iter::repeat_n(b's', 100));
    storm.push(b'.');
    fuzz_unpickle(&storm);
}

#[test]
fn unpickler_accepts_benign_pytorch_tensor_archive() {
    let dir = tempfile::tempdir().expect("tempdir");
    let t = FixtureTensor::f32("model.weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let layout = pmetal_hub::torch::testing::CheckpointLayout::default();
    let bytes = pmetal_hub::torch::testing::checkpoint(&[t], &layout);
    let path = dir.path().join("clean.pt");
    std::fs::write(&path, bytes).expect("write clean checkpoint");

    let archive = TorchArchive::open(&path).expect("clean checkpoint should open");
    let tensors = archive.tensors(None).expect("read tensors");
    assert_eq!(tensors.len(), 1);
    assert_eq!(tensors[0].name, "model.weight");
    assert_eq!(tensors[0].shape, vec![2, 2]);
    assert_eq!(tensors[0].numel(), 4);
}

#[test]
fn verify_model_dir_rejects_path_traversal_in_weight_index() {
    let outside = tempfile::tempdir().expect("outside tempdir");
    let secret = outside.path().join("secret.safetensors");
    write_minimal_safetensors(&secret, "leak", "F32", &[4]);

    let model_dir = tempfile::tempdir().expect("model tempdir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"llama"}"#,
    )
    .expect("write config");
    // Place one valid shard so verify_model_dir inspects the index.
    write_minimal_safetensors(
        &model_dir.path().join("model-00001-of-00002.safetensors"),
        "w0",
        "F32",
        &[4],
    );

    for malicious in [
        "../secret.safetensors",
        "sub/../../secret.safetensors",
        "/etc/passwd",
    ] {
        let index = serde_json::json!({
            "weight_map": {
                "w0": "model-00001-of-00002.safetensors",
                "w1": malicious,
            }
        });
        std::fs::write(
            model_dir.path().join("model.safetensors.index.json"),
            index.to_string(),
        )
        .expect("write malicious index");

        let report = verify_model_dir(model_dir.path());
        assert!(
            !report.is_complete(),
            "path traversal `{malicious}` must fail verify_model_dir"
        );
    }
}

#[test]
fn verify_model_dir_detects_truncated_and_corrupted_safetensors() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), r#"{"model_type":"llama"}"#)
        .expect("write config");
    let shard = dir.path().join("model.safetensors");
    write_minimal_safetensors(&shard, "w", "F32", &[64]);

    // Clean directory passes.
    assert!(verify_model_dir(dir.path()).is_complete());

    // Truncate by 32 bytes -> must fail integrity check.
    let bytes = std::fs::read(&shard).expect("read shard");
    std::fs::write(&shard, &bytes[..bytes.len() - 32]).expect("truncate shard");
    let report = verify_model_dir(dir.path());
    assert!(!report.is_complete());
}

#[test]
fn sha256_integrity_digest_matches_nist_vector() {
    use sha2::{Digest, Sha256};

    let hex = |bytes: &[u8]| -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    };

    let mut hasher = Sha256::new();
    hasher.update(b"abc");
    let got = hex(&hasher.finalize());
    assert_eq!(
        got,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    // Flipping a single byte in checkpoint data must change the digest.
    let mut altered = Sha256::new();
    altered.update(b"abd");
    assert_ne!(hex(&altered.finalize()), got);
}
