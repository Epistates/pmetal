//! Cached Apple Silicon numerical and determinism self-check.
//!
//! Verifies three foundational invariants once per `(chip, macos_build,
//! pmetal_version, mlx_revision)` tuple and caches passing reports at
//! `~/.pmetal/self_check.json` without recording usernames, hostnames, or
//! filesystem paths:
//!
//! 1. `bf16_fp32_matmul_accuracy`: BF16 and FP32 GPU GEMM accuracy vs an `f64`
//!    CPU reference (`rel_err <= 2^-7` BF16, `<= 2^-12` FP32) plus bit-exact
//!    repeatability across two independent executions.
//! 2. `quantized_dequant_exactness`: 4-bit affine GPU dequantization exactness
//!    against an exact CPU nibble decoder plus repeatability.
//! 3. `tiny_streamed_determinism`: 2-layer synthetic transformer 2-step LoRA run
//!    from RAM vs a streamed `PSSS` slab store verifying identical losses and
//!    final adapter weight SHA-256 digests.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use pmetal_runtime::compat::{Array, Dtype, Exception, FlattenedModuleParam};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::planner::HardwareProfile;
use crate::slab_store::{SlabKey, SssReader, SssWriter};
use crate::streamed_lora::{StreamedLayerSource, StreamedLoraTrainer};

/// Versioned schema identifier for persisted self-check records.
pub const SELF_CHECK_SCHEMA: &str = "pmetal.self_check.v1";

/// Maximum relative Frobenius error allowed for BF16 GEMM vs `f64` CPU reference (`2^-7`).
pub const BF16_REL_ERR_LIMIT: f64 = 1.0 / 128.0;

/// Maximum relative Frobenius error allowed for FP32 GEMM vs `f64` CPU reference (`2^-12`).
pub const FP32_REL_ERR_LIMIT: f64 = 1.0 / 4096.0;

/// Cache key identifying the hardware and software stack a self-check stands for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfCheckCacheKey {
    pub chip: String,
    pub macos_build: String,
    pub pmetal_version: String,
    pub mlx_revision: String,
}

impl SelfCheckCacheKey {
    /// Detect the current machine's cache key without recording user/host/path data.
    pub fn current() -> Self {
        let chip = HardwareProfile::detect()
            .map(|h| h.device_name)
            .unwrap_or_else(|| format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH));
        let macos_build = detect_macos_build();
        Self {
            chip,
            macos_build,
            pmetal_version: env!("CARGO_PKG_VERSION").to_owned(),
            mlx_revision: pmetal_runtime::mlx_version_numeric().to_string(),
        }
    }
}

/// Outcome of one individual self-check probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfCheckItem {
    pub name: String,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_error: Option<f64>,
    pub repeat_equal: bool,
    pub detail: String,
}

/// Complete self-check report persisted to `~/.pmetal/self_check.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfCheckReport {
    pub schema: String,
    pub key: SelfCheckCacheKey,
    pub passed: bool,
    pub checks: Vec<SelfCheckItem>,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub cached: bool,
}

/// Default cache path (`~/.pmetal/self_check.json`), if `HOME` is set.
pub fn default_self_check_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".pmetal").join("self_check.json"))
}

/// Run (or reuse cached) self-check at `~/.pmetal/self_check.json`.
pub fn run_self_check(force: bool) -> Result<SelfCheckReport, Exception> {
    let key = SelfCheckCacheKey::current();
    match default_self_check_path() {
        Some(path) => run_self_check_at(&path, &key, force),
        None => {
            let start = Instant::now();
            let checks = execute_all_checks()?;
            let passed = checks.iter().all(|c| c.passed);
            Ok(SelfCheckReport {
                schema: SELF_CHECK_SCHEMA.to_owned(),
                key,
                passed,
                checks,
                elapsed_ms: start.elapsed().as_millis() as u64,
                cached: false,
            })
        }
    }
}

/// Run (or reuse cached) self-check against an explicit cache file path and key.
pub fn run_self_check_at(
    cache_path: &Path,
    key: &SelfCheckCacheKey,
    force: bool,
) -> Result<SelfCheckReport, Exception> {
    if !force {
        if let Some(mut record) = read_cached_report(cache_path) {
            if record.schema == SELF_CHECK_SCHEMA && &record.key == key && record.passed {
                record.cached = true;
                return Ok(record);
            }
        }
    }

    let start = Instant::now();
    let checks = execute_all_checks()?;
    let passed = checks.iter().all(|c| c.passed);
    let report = SelfCheckReport {
        schema: SELF_CHECK_SCHEMA.to_owned(),
        key: key.clone(),
        passed,
        checks,
        elapsed_ms: start.elapsed().as_millis() as u64,
        cached: false,
    };

    write_report_atomic(cache_path, &report)
        .map_err(|e| Exception::custom(format!("failed to persist self-check cache: {e}")))?;
    Ok(report)
}

fn execute_all_checks() -> Result<Vec<SelfCheckItem>, Exception> {
    Ok(vec![
        check_bf16_fp32_matmul_accuracy()?,
        check_quantized_dequant_exactness()?,
        check_tiny_streamed_determinism()?,
    ])
}

fn read_cached_report(path: &Path) -> Option<SelfCheckReport> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_report_atomic(path: &Path, report: &SelfCheckReport) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".self_check.{}.tmp", std::process::id()));
    let mut persisted = report.clone();
    persisted.cached = false;
    let payload = serde_json::to_string_pretty(&persisted)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(payload.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn detect_macos_build() -> String {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("/usr/bin/sw_vers")
            .arg("-buildVersion")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_owned())
    }
    #[cfg(not(target_os = "macos"))]
    {
        format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
    }
}

/// Deterministic SplitMix64 PRNG producing standard normal-like values in `[-scale, scale]`.
pub(crate) fn det_uniform(seed: &mut u64, scale: f32) -> f32 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let unit = ((z >> 40) as f64) / ((1u64 << 24) as f64); // [0, 1)
    ((unit * 2.0 - 1.0) as f32) * scale
}

fn relative_frobenius_error(got: &[f32], want: &[f64]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let diff = g as f64 - w;
        num += diff * diff;
        den += w * w;
    }
    num.sqrt() / den.sqrt().max(1e-300)
}

fn slices_bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn ref_matmul_nt_f64(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (a[i * k + p] as f64) * (b[j * k + p] as f64);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn read_f32_vec(arr: &Array) -> Result<Vec<f32>, Exception> {
    let mut cloned = arr.as_dtype(Dtype::Float32.as_i32());
    cloned.eval().into_result()?;
    let n = cloned.size();
    cloned
        .to_f32_vec(n)
        .ok_or_else(|| Exception::custom("failed to extract f32 elements from array"))
}

fn check_bf16_fp32_matmul_accuracy() -> Result<SelfCheckItem, Exception> {
    let mut seed = 0x51A0_0001u64;
    let mut worst_bf16 = 0.0f64;
    let mut worst_fp32 = 0.0f64;
    let mut repeat_equal = true;

    for &(m, k, n) in &[(16usize, 64usize, 128usize), (7, 64, 130), (32, 128, 64)] {
        let x_raw: Vec<f32> = (0..m * k).map(|_| det_uniform(&mut seed, 1.0)).collect();
        let w_raw: Vec<f32> = (0..n * k).map(|_| det_uniform(&mut seed, 0.2)).collect();
        let x_arr = Array::from_f32_slice(&x_raw, &[m as i32, k as i32]);
        let w_arr = Array::from_f32_slice(&w_raw, &[n as i32, k as i32]);

        // BF16 path: compare against f64 product of the exact BF16-rounded inputs.
        let x_bf16 = x_arr.as_dtype(Dtype::Bfloat16.as_i32());
        let w_bf16 = w_arr.as_dtype(Dtype::Bfloat16.as_i32());
        let x_bf16_f32 = read_f32_vec(&x_bf16)?;
        let w_bf16_f32 = read_f32_vec(&w_bf16)?;
        let ref_bf16 = ref_matmul_nt_f64(&x_bf16_f32, &w_bf16_f32, m, k, n);
        let y1_bf16 = read_f32_vec(&x_bf16.matmul(&w_bf16.t()))?;
        let y2_bf16 = read_f32_vec(&x_bf16.matmul(&w_bf16.t()))?;
        repeat_equal &= slices_bit_equal(&y1_bf16, &y2_bf16);
        worst_bf16 = worst_bf16.max(relative_frobenius_error(&y1_bf16, &ref_bf16));

        // FP32 path: compare against f64 product.
        let ref_fp32 = ref_matmul_nt_f64(&x_raw, &w_raw, m, k, n);
        let y1_fp32 = read_f32_vec(&x_arr.matmul(&w_arr.t()))?;
        let y2_fp32 = read_f32_vec(&x_arr.matmul(&w_arr.t()))?;
        repeat_equal &= slices_bit_equal(&y1_fp32, &y2_fp32);
        worst_fp32 = worst_fp32.max(relative_frobenius_error(&y1_fp32, &ref_fp32));
    }

    let passed =
        worst_bf16 <= BF16_REL_ERR_LIMIT && worst_fp32 <= FP32_REL_ERR_LIMIT && repeat_equal;
    Ok(SelfCheckItem {
        name: "bf16_fp32_matmul_accuracy".to_owned(),
        passed,
        max_error: Some(worst_bf16.max(worst_fp32)),
        repeat_equal,
        detail: format!(
            "bf16_rel_err={worst_bf16:.3e} (limit={BF16_REL_ERR_LIMIT:.3e}), fp32_rel_err={worst_fp32:.3e} (limit={FP32_REL_ERR_LIMIT:.3e}), repeat_equal={repeat_equal}"
        ),
    })
}

fn check_quantized_dequant_exactness() -> Result<SelfCheckItem, Exception> {
    let mut seed = 0x51A0_0002u64;
    let group_size = 64usize;
    let bits = 4usize;
    let mut worst_err = 0.0f64;
    let mut repeat_equal = true;

    for &(rows, cols) in &[(8usize, 128usize), (3, 64), (1, 64)] {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|_| det_uniform(&mut seed, 0.5))
            .collect();
        let w = Array::from_f32_slice(&vals, &[rows as i32, cols as i32]);
        let (packed, scales, biases) = w.quantize_weights(group_size as i32, bits as i32);
        packed.eval().into_result()?;
        scales.eval().into_result()?;
        biases.eval().into_result()?;

        let dq1 =
            read_f32_vec(&packed.dequantize(&scales, &biases, group_size as i32, bits as i32))?;
        let dq2 =
            read_f32_vec(&packed.dequantize(&scales, &biases, group_size as i32, bits as i32))?;
        repeat_equal &= slices_bit_equal(&dq1, &dq2);

        let packed_u32 = packed.as_slice::<u32>();
        let scales_f32 = read_f32_vec(&scales)?;
        let biases_f32 = read_f32_vec(&biases)?;
        let groups_per_row = cols / group_size;
        let words_per_row = cols / 8;

        for r in 0..rows {
            for g in 0..groups_per_row {
                let scale = scales_f32[r * groups_per_row + g] as f64;
                let bias = biases_f32[r * groups_per_row + g] as f64;
                for local in 0..group_size {
                    let c = g * group_size + local;
                    let word = packed_u32[r * words_per_row + c / 8];
                    let nibble = ((word >> ((c % 8) * 4)) & 0xF) as f64;
                    let want = nibble * scale + bias;
                    let got = dq1[r * cols + c] as f64;
                    worst_err = worst_err.max((got - want).abs());
                }
            }
        }
    }

    let passed = worst_err <= 1e-6 && repeat_equal;
    Ok(SelfCheckItem {
        name: "quantized_dequant_exactness".to_owned(),
        passed,
        max_error: Some(worst_err),
        repeat_equal,
        detail: format!("4bit_affine_max_abs_err={worst_err:.3e}, repeat_equal={repeat_equal}"),
    })
}

fn sha256_f32_slice(vals: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for v in vals {
        hasher.update(v.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

struct TinyRamSource {
    weights: Vec<Array>,
}

impl StreamedLayerSource for TinyRamSource {
    type FrozenLayer = Array;
    fn num_layers(&self) -> usize {
        self.weights.len()
    }
    fn load_layer(&mut self, layer_idx: usize) -> Result<Array, Exception> {
        Ok(self.weights[layer_idx].clone())
    }
    fn forward_layer(
        frozen: &Array,
        adapters: &FlattenedModuleParam,
        hidden: &Array,
    ) -> Result<Array, Exception> {
        let a = &adapters["lora_a"];
        let b = &adapters["lora_b"];
        let proj = hidden.matmul(&frozen.t()).add(
            &hidden
                .matmul(&a.t())
                .matmul(&b.t())
                .multiply(&Array::from_f32(2.0)),
        );
        Ok(hidden.add(&pmetal_runtime::compat::nn::silu(&proj)))
    }
}

struct TinySlabSource {
    reader: SssReader,
    dim: i32,
}

impl StreamedLayerSource for TinySlabSource {
    type FrozenLayer = Array;
    fn num_layers(&self) -> usize {
        self.reader.entries().len()
    }
    fn load_layer(&mut self, layer_idx: usize) -> Result<Array, Exception> {
        let bytes = self
            .reader
            .read_slab((layer_idx as u32, 0))
            .map_err(|e| Exception::custom(format!("slab read error: {e}")))?;
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect();
        Ok(Array::from_f32_slice(&vals, &[self.dim, self.dim]))
    }
    fn forward_layer(
        frozen: &Array,
        adapters: &FlattenedModuleParam,
        hidden: &Array,
    ) -> Result<Array, Exception> {
        TinyRamSource::forward_layer(frozen, adapters, hidden)
    }
}

fn check_tiny_streamed_determinism() -> Result<SelfCheckItem, Exception> {
    let mut seed = 0x51A0_0003u64;
    let layers = 2usize;
    let dim = 16i32;
    let rank = 4i32;
    let seq = 4i32;

    let raw_weights: Vec<Vec<f32>> = (0..layers)
        .map(|_| {
            (0..(dim * dim) as usize)
                .map(|_| det_uniform(&mut seed, 0.1))
                .collect()
        })
        .collect();
    let ram_weights: Vec<Array> = raw_weights
        .iter()
        .map(|w| Array::from_f32_slice(w, &[dim, dim]))
        .collect();

    let x_vals: Vec<f32> = (0..(seq * dim) as usize)
        .map(|_| det_uniform(&mut seed, 0.5))
        .collect();
    let t_vals: Vec<f32> = (0..(seq * dim) as usize)
        .map(|_| det_uniform(&mut seed, 0.5))
        .collect();
    let x = Array::from_f32_slice(&x_vals, &[1, seq, dim]);
    let target = Array::from_f32_slice(&t_vals, &[1, seq, dim]);

    let make_adapters = || -> Vec<FlattenedModuleParam> {
        let mut s = 0xCAFE_BABEu64;
        (0..layers)
            .map(|_| {
                let a_vals: Vec<f32> = (0..(rank * dim) as usize)
                    .map(|_| det_uniform(&mut s, 0.1))
                    .collect();
                let b_vals: Vec<f32> = (0..(dim * rank) as usize)
                    .map(|_| det_uniform(&mut s, 0.1))
                    .collect();
                let mut m = FlattenedModuleParam::new();
                m.insert(
                    Rc::from("lora_a"),
                    Array::from_f32_slice(&a_vals, &[rank, dim]),
                );
                m.insert(
                    Rc::from("lora_b"),
                    Array::from_f32_slice(&b_vals, &[dim, rank]),
                );
                m
            })
            .collect()
    };

    let tmp = tempfile::tempdir().map_err(|e| Exception::custom(format!("tempdir error: {e}")))?;
    let sss_path = tmp.path().join("model.sss");
    let specs: Vec<(SlabKey, usize)> = raw_weights
        .iter()
        .enumerate()
        .map(|(i, w)| ((i as u32, 0), w.len() * 4))
        .collect();
    let mut writer =
        SssWriter::create(&sss_path, &specs, serde_json::json!({"kind": "self_check"}))
            .map_err(|e| Exception::custom(format!("slab writer error: {e}")))?;
    for (i, w) in raw_weights.iter().enumerate() {
        let mut bytes = Vec::with_capacity(w.len() * 4);
        for v in w {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        writer
            .write((i as u32, 0), 0, &bytes)
            .map_err(|e| Exception::custom(format!("slab write error: {e}")))?;
    }
    let reader = writer
        .finish()
        .map_err(|e| Exception::custom(format!("slab finish error: {e}")))?;

    let mut ram_trainer = StreamedLoraTrainer::new(
        TinyRamSource {
            weights: ram_weights,
        },
        make_adapters(),
    )?;
    let mut sss_trainer =
        StreamedLoraTrainer::new(TinySlabSource { reader, dim }, make_adapters())?;

    let mut ram_losses = Vec::new();
    let mut sss_losses = Vec::new();
    let lr = Array::from_f32(0.05);
    for _ in 0..2 {
        let r = ram_trainer.step(
            &x,
            |h| h.subtract(&target).square().mean(None),
            |_idx, params, grads| {
                for (k, g) in grads {
                    let next = params[&k].subtract(&g.multiply(&lr));
                    next.eval().into_result()?;
                    params.insert(k, next);
                }
                Ok(())
            },
        )?;
        let s = sss_trainer.step(
            &x,
            |h| h.subtract(&target).square().mean(None),
            |_idx, params, grads| {
                for (k, g) in grads {
                    let next = params[&k].subtract(&g.multiply(&lr));
                    next.eval().into_result()?;
                    params.insert(k, next);
                }
                Ok(())
            },
        )?;
        ram_losses.push(r.loss);
        sss_losses.push(s.loss);
    }

    let losses_equal = slices_bit_equal(&ram_losses, &sss_losses);
    let mut ram_digests = BTreeMap::new();
    let mut sss_digests = BTreeMap::new();
    for (idx, (rm, sm)) in ram_trainer
        .adapters()
        .iter()
        .zip(sss_trainer.adapters().iter())
        .enumerate()
    {
        for key in ["lora_a", "lora_b"] {
            let rv = read_f32_vec(&rm[key])?;
            let sv = read_f32_vec(&sm[key])?;
            ram_digests.insert(format!("layers.{idx}.{key}"), sha256_f32_slice(&rv));
            sss_digests.insert(format!("layers.{idx}.{key}"), sha256_f32_slice(&sv));
        }
    }
    let digests_equal = ram_digests == sss_digests;
    let passed = losses_equal && digests_equal;
    Ok(SelfCheckItem {
        name: "tiny_streamed_determinism".to_owned(),
        passed,
        max_error: Some(if passed { 0.0 } else { f64::NAN }),
        repeat_equal: passed,
        detail: format!("losses_equal={losses_equal}, adapter_digests_equal={digests_equal}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_check_runs_caches_and_preserves_privacy() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("self_check.json");
        let key = SelfCheckCacheKey {
            chip: "test-chip".to_owned(),
            macos_build: "test-build".to_owned(),
            pmetal_version: env!("CARGO_PKG_VERSION").to_owned(),
            mlx_revision: pmetal_runtime::mlx_version_numeric().to_string(),
        };

        let first = run_self_check_at(&cache, &key, false).unwrap();
        assert!(first.passed, "checks failed: {:?}", first.checks);
        assert!(!first.cached);
        assert_eq!(first.schema, SELF_CHECK_SCHEMA);
        assert_eq!(first.checks.len(), 3);

        let second = run_self_check_at(&cache, &key, false).unwrap();
        assert!(second.cached);
        assert_eq!(second.checks, first.checks);

        let forced = run_self_check_at(&cache, &key, true).unwrap();
        assert!(!forced.cached);
        assert!(forced.passed);

        let raw_json = fs::read_to_string(&cache).unwrap();
        if let Ok(user) = std::env::var("USER") {
            if !user.is_empty() && user.len() >= 3 {
                assert!(!raw_json.contains(&user), "cache leaked USER");
            }
        }
        assert!(!raw_json.contains(&dir.path().display().to_string()));
        assert!(!raw_json.contains("/Users/"));

        // Mismatched cache key triggers re-run.
        let mut other_key = key.clone();
        other_key.mlx_revision = "0".to_owned();
        let third = run_self_check_at(&cache, &other_key, false).unwrap();
        assert!(!third.cached);
    }
}
