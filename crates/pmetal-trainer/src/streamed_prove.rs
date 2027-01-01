//! Bit-exact streamed-vs-resident LoRA equivalence prover.
//!
//! Runs the exact same seeded synthetic (or local safetensors) model through
//! both a full-resident autodiff arm and a layer-streamed [`StreamedLoraTrainer`]
//! arm, comparing per-step losses, gradient L2 norms, and SHA-256 digests plus
//! max-abs-diff of every final adapter tensor. Emits a schema-versioned
//! [`ProveReceipt`] (`"pmetal.prove.v1"`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use pmetal_runtime::compat::{Array, Dtype, Exception, FlattenedModuleParam};
use pmetal_runtime::inline_array::value_and_grad;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::self_check::{SelfCheckCacheKey, det_uniform};
use crate::slab_store::{SlabKey, SssReader, SssWriter};
use crate::streamed_lora::{
    SafetensorsDecoderSource, StreamedDecoderLayer, StreamedLayerSource, StreamedLoraTrainer,
};

/// Schema identifier for emitted equivalence receipts.
pub const PROVE_SCHEMA: &str = "pmetal.prove.v1";

/// Configuration for [`prove_streamed_equivalence`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProveConfig {
    /// Local HuggingFace safetensors directory, or `None` for a synthetic decoder.
    pub model_dir: Option<PathBuf>,
    /// Number of training steps compared.
    pub steps: usize,
    /// Sequence length per step.
    pub seq_len: usize,
    /// Hidden width (synthetic mode only).
    pub hidden_size: usize,
    /// Decoder layer count (synthetic mode only).
    pub num_layers: usize,
    /// LoRA rank.
    pub lora_rank: i32,
    /// LoRA scaling alpha (`scale = alpha / rank`).
    pub lora_alpha: f32,
    /// Deterministic SGD learning rate.
    pub learning_rate: f32,
    /// Deterministic seed governing weights, inputs, and initial adapters.
    pub seed: u64,
    /// Maximum allowed absolute difference across losses, grad norms, and adapter
    /// tensors (`0.0` requires strict bit-exactness).
    pub max_abs_tol: f32,
}

impl Default for ProveConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            steps: 3,
            seq_len: 8,
            hidden_size: 16,
            num_layers: 2,
            lora_rank: 4,
            lora_alpha: 8.0,
            learning_rate: 1e-2,
            seed: 42,
            max_abs_tol: 0.0,
        }
    }
}

/// Hardware and software pin captured in a [`ProveReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProveHardwarePin {
    pub chip: String,
    pub macos_build: String,
    pub pmetal_version: String,
    pub mlx_revision: String,
    pub os_arch: String,
}

impl ProveHardwarePin {
    pub fn current() -> Self {
        let key = SelfCheckCacheKey::current();
        Self {
            chip: key.chip,
            macos_build: key.macos_build,
            pmetal_version: key.pmetal_version,
            mlx_revision: key.mlx_revision,
            os_arch: format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
        }
    }
}

/// Per-step numerical comparison between resident and streamed arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProveStepRecord {
    pub step: usize,
    pub resident_loss: f32,
    pub streamed_loss: f32,
    pub loss_abs_diff: f32,
    pub resident_grad_norm: f32,
    pub streamed_grad_norm: f32,
    pub grad_norm_abs_diff: f32,
    pub bit_exact: bool,
}

/// Final adapter tensor digest and diff record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterTensorComparison {
    pub name: String,
    pub resident_sha256: String,
    pub streamed_sha256: String,
    pub max_abs_diff: f32,
    pub bit_exact: bool,
}

/// Versioned JSON receipt returned by [`prove_streamed_equivalence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProveReceipt {
    pub schema: String,
    pub verdict: String,
    pub model_kind: String,
    pub seed: u64,
    pub steps: usize,
    pub seq_len: usize,
    pub hardware_pin: ProveHardwarePin,
    pub transcript: Vec<ProveStepRecord>,
    pub adapter_comparisons: Vec<AdapterTensorComparison>,
    pub max_loss_abs_diff: f32,
    pub max_grad_norm_abs_diff: f32,
    pub max_adapter_abs_diff: f32,
    pub all_bit_exact: bool,
}

impl ProveReceipt {
    /// True when `verdict == "pass"`.
    pub fn passed(&self) -> bool {
        self.verdict == "pass"
    }
}

/// Run identical seeded training steps on resident vs streamed LoRA arms and
/// return a versioned [`ProveReceipt`].
pub fn prove_streamed_equivalence(cfg: ProveConfig) -> Result<ProveReceipt, Exception> {
    if cfg.steps == 0 || cfg.seq_len == 0 || cfg.lora_rank <= 0 {
        return Err(Exception::custom(
            "ProveConfig requires steps > 0, seq_len > 0, and lora_rank > 0",
        ));
    }
    if !cfg.max_abs_tol.is_finite() || cfg.max_abs_tol < 0.0 {
        return Err(Exception::custom(
            "ProveConfig max_abs_tol must be finite and >= 0",
        ));
    }
    match cfg.model_dir.clone() {
        Some(dir) => prove_local_model(&dir, &cfg),
        None => prove_synthetic_model(&cfg),
    }
}

fn read_f32(arr: &Array) -> Result<Vec<f32>, Exception> {
    let mut f = arr.as_dtype(Dtype::Float32.as_i32());
    f.eval().into_result()?;
    let n = f.size();
    f.to_f32_vec(n)
        .ok_or_else(|| Exception::custom("failed reading f32 array"))
}

fn sha256_f32(vals: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for v in vals {
        hasher.update(v.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn grad_l2_norm(grads: &[FlattenedModuleParam]) -> Result<f32, Exception> {
    let mut sum_sq = 0.0f64;
    for layer in grads {
        let mut keys: Vec<&Rc<str>> = layer.keys().collect();
        keys.sort();
        for key in keys {
            for v in read_f32(&layer[key])? {
                sum_sq += (v as f64) * (v as f64);
            }
        }
    }
    Ok(sum_sq.sqrt() as f32)
}

struct ArmOutput<'a> {
    losses: &'a [f32],
    grad_norms: &'a [f32],
    adapters: &'a [FlattenedModuleParam],
}

fn compare_arms(
    cfg: &ProveConfig,
    model_kind: &str,
    resident: ArmOutput<'_>,
    streamed: ArmOutput<'_>,
) -> Result<ProveReceipt, Exception> {
    let mut transcript = Vec::with_capacity(cfg.steps);
    let mut max_loss_abs_diff = 0.0f32;
    let mut max_grad_norm_abs_diff = 0.0f32;
    let mut all_bit_exact = true;
    let mut passed = true;

    for i in 0..cfg.steps {
        let rl = resident.losses[i];
        let sl = streamed.losses[i];
        let rn = resident.grad_norms[i];
        let sn = streamed.grad_norms[i];
        let ld = (rl - sl).abs();
        let nd = (rn - sn).abs();
        let bit_exact = rl.to_bits() == sl.to_bits() && rn.to_bits() == sn.to_bits();
        all_bit_exact &= bit_exact;
        max_loss_abs_diff = max_loss_abs_diff.max(ld);
        max_grad_norm_abs_diff = max_grad_norm_abs_diff.max(nd);
        let finite = rl.is_finite() && sl.is_finite() && rn.is_finite() && sn.is_finite();
        let within = ld <= cfg.max_abs_tol && nd <= cfg.max_abs_tol;
        passed &= finite && within && (cfg.max_abs_tol > 0.0 || bit_exact);
        transcript.push(ProveStepRecord {
            step: i + 1,
            resident_loss: rl,
            streamed_loss: sl,
            loss_abs_diff: ld,
            resident_grad_norm: rn,
            streamed_grad_norm: sn,
            grad_norm_abs_diff: nd,
            bit_exact,
        });
    }

    let mut resident_map = BTreeMap::new();
    let mut streamed_map = BTreeMap::new();
    for (idx, (ra, sa)) in resident
        .adapters
        .iter()
        .zip(streamed.adapters.iter())
        .enumerate()
    {
        for (k, v) in ra {
            resident_map.insert(format!("layers.{idx}.{k}"), v);
        }
        for (k, v) in sa {
            streamed_map.insert(format!("layers.{idx}.{k}"), v);
        }
    }

    let mut adapter_comparisons = Vec::with_capacity(resident_map.len());
    let mut max_adapter_abs_diff = 0.0f32;
    for (name, r_arr) in resident_map {
        let Some(s_arr) = streamed_map.get(&name) else {
            passed = false;
            all_bit_exact = false;
            adapter_comparisons.push(AdapterTensorComparison {
                name,
                resident_sha256: sha256_f32(&read_f32(r_arr)?),
                streamed_sha256: "missing".to_owned(),
                max_abs_diff: f32::INFINITY,
                bit_exact: false,
            });
            continue;
        };
        let rv = read_f32(r_arr)?;
        let sv = read_f32(s_arr)?;
        let r_sha = sha256_f32(&rv);
        let s_sha = sha256_f32(&sv);
        let mut max_diff = 0.0f32;
        let mut tensor_exact = rv.len() == sv.len() && r_sha == s_sha;
        for (a, b) in rv.iter().zip(sv.iter()) {
            let d = (a - b).abs();
            if d.is_nan() || d > max_diff {
                max_diff = d;
            }
            if a.to_bits() != b.to_bits() {
                tensor_exact = false;
            }
        }
        if rv.len() != sv.len() {
            max_diff = f32::INFINITY;
        }
        max_adapter_abs_diff = max_adapter_abs_diff.max(max_diff);
        all_bit_exact &= tensor_exact;
        let ok = max_diff.is_finite()
            && max_diff <= cfg.max_abs_tol
            && (cfg.max_abs_tol > 0.0 || tensor_exact);
        passed &= ok;
        adapter_comparisons.push(AdapterTensorComparison {
            name,
            resident_sha256: r_sha,
            streamed_sha256: s_sha,
            max_abs_diff: max_diff,
            bit_exact: tensor_exact,
        });
    }

    Ok(ProveReceipt {
        schema: PROVE_SCHEMA.to_owned(),
        verdict: if passed { "pass" } else { "fail" }.to_owned(),
        model_kind: model_kind.to_owned(),
        seed: cfg.seed,
        steps: cfg.steps,
        seq_len: cfg.seq_len,
        hardware_pin: ProveHardwarePin::current(),
        transcript,
        adapter_comparisons,
        max_loss_abs_diff,
        max_grad_norm_abs_diff,
        max_adapter_abs_diff,
        all_bit_exact,
    })
}

struct SyntheticSlabSource {
    reader: SssReader,
    dim: i32,
    scale: f32,
}

impl StreamedLayerSource for SyntheticSlabSource {
    type FrozenLayer = (Array, f32);

    fn num_layers(&self) -> usize {
        self.reader.entries().len()
    }

    fn load_layer(&mut self, layer_idx: usize) -> Result<Self::FrozenLayer, Exception> {
        let bytes = self
            .reader
            .read_slab((layer_idx as u32, 0))
            .map_err(|e| Exception::custom(format!("prove slab read failed: {e}")))?;
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect();
        Ok((
            Array::from_f32_slice(&vals, &[self.dim, self.dim]),
            self.scale,
        ))
    }

    fn forward_layer(
        frozen: &Self::FrozenLayer,
        adapters: &FlattenedModuleParam,
        hidden: &Array,
    ) -> Result<Array, Exception> {
        let (w, scale) = frozen;
        let a = &adapters["lora_a"];
        let b = &adapters["lora_b"];
        let proj = hidden.matmul(&w.t()).add(
            &hidden
                .matmul(&a.t())
                .matmul(&b.t())
                .multiply(&Array::from_f32(*scale)),
        );
        Ok(hidden.add(&pmetal_runtime::compat::nn::silu(&proj)))
    }
}

fn run_resident_arm<F>(
    layers: usize,
    x: &Array,
    target: &Array,
    adapters: &mut [FlattenedModuleParam],
    steps: usize,
    lr: f32,
    mut forward_layer: F,
) -> Result<(Vec<f32>, Vec<f32>), Exception>
where
    F: FnMut(usize, &FlattenedModuleParam, &Array) -> Result<Array, Exception>,
{
    let mut losses = Vec::with_capacity(steps);
    let mut norms = Vec::with_capacity(steps);
    let lr_arr = Array::from_f32(lr);

    let key_lists: Vec<Vec<Rc<str>>> = adapters
        .iter()
        .map(|m| {
            let mut ks: Vec<Rc<str>> = m.keys().cloned().collect();
            ks.sort();
            ks
        })
        .collect();

    for _ in 0..steps {
        let mut flat_params = Vec::new();
        for (l, keys) in key_lists.iter().enumerate() {
            for k in keys {
                flat_params.push(adapters[l][k].clone());
            }
        }
        let fwd_err = std::cell::RefCell::new(None);
        let (loss_arr, flat_grads) = value_and_grad(
            |args: &[Array]| {
                let mut h = x.clone();
                let mut offset = 0usize;
                for (l, keys) in key_lists.iter().enumerate().take(layers) {
                    let mut m = FlattenedModuleParam::new();
                    for k in keys {
                        m.insert(k.clone(), args[offset].clone());
                        offset += 1;
                    }
                    h = match forward_layer(l, &m, &h) {
                        Ok(next) => next,
                        Err(e) => {
                            *fwd_err.borrow_mut() = Some(e);
                            return Array::from_f32(0.0);
                        }
                    };
                }
                h.subtract(target).square().mean(None)
            },
            &flat_params,
            &[],
        );
        if let Some(e) = fwd_err.into_inner() {
            return Err(e);
        }
        loss_arr.eval().into_result()?;
        for g in &flat_grads {
            g.eval().into_result()?;
        }

        let mut layer_grads = vec![FlattenedModuleParam::new(); layers];
        let mut offset = 0usize;
        for (l, keys) in key_lists.iter().enumerate() {
            for k in keys {
                let g = flat_grads[offset].clone();
                let next = adapters[l][k].subtract(&g.multiply(&lr_arr));
                next.eval().into_result()?;
                adapters[l].insert(k.clone(), next);
                layer_grads[l].insert(k.clone(), g);
                offset += 1;
            }
        }
        losses.push(loss_arr.item_f32());
        norms.push(grad_l2_norm(&layer_grads)?);
    }

    Ok((losses, norms))
}

fn prove_synthetic_model(cfg: &ProveConfig) -> Result<ProveReceipt, Exception> {
    if cfg.hidden_size == 0 || cfg.num_layers == 0 {
        return Err(Exception::custom(
            "synthetic prove requires hidden_size > 0 and num_layers > 0",
        ));
    }
    let dim = cfg.hidden_size as i32;
    let rank = cfg.lora_rank;
    let scale = cfg.lora_alpha / (rank as f32);
    let mut seed = cfg.seed;

    let raw_weights: Vec<Vec<f32>> = (0..cfg.num_layers)
        .map(|_| {
            (0..(dim * dim) as usize)
                .map(|_| det_uniform(&mut seed, 0.1))
                .collect()
        })
        .collect();
    let res_weights: Vec<Array> = raw_weights
        .iter()
        .map(|w| Array::from_f32_slice(w, &[dim, dim]))
        .collect();

    let x_vals: Vec<f32> = (0..cfg.seq_len * cfg.hidden_size)
        .map(|_| det_uniform(&mut seed, 0.5))
        .collect();
    let t_vals: Vec<f32> = (0..cfg.seq_len * cfg.hidden_size)
        .map(|_| det_uniform(&mut seed, 0.5))
        .collect();
    let x = Array::from_f32_slice(&x_vals, &[1, cfg.seq_len as i32, dim]);
    let target = Array::from_f32_slice(&t_vals, &[1, cfg.seq_len as i32, dim]);

    let make_adapters = || -> Vec<FlattenedModuleParam> {
        let mut s = cfg.seed ^ 0xA5A5_5A5A_1234_5678;
        (0..cfg.num_layers)
            .map(|_| {
                let a: Vec<f32> = (0..(rank * dim) as usize)
                    .map(|_| det_uniform(&mut s, 0.1))
                    .collect();
                let b: Vec<f32> = (0..(dim * rank) as usize)
                    .map(|_| det_uniform(&mut s, 0.1))
                    .collect();
                let mut m = FlattenedModuleParam::new();
                m.insert(Rc::from("lora_a"), Array::from_f32_slice(&a, &[rank, dim]));
                m.insert(Rc::from("lora_b"), Array::from_f32_slice(&b, &[dim, rank]));
                m
            })
            .collect()
    };

    let mut resident_adapters = make_adapters();
    let (res_losses, res_norms) = run_resident_arm(
        cfg.num_layers,
        &x,
        &target,
        &mut resident_adapters,
        cfg.steps,
        cfg.learning_rate,
        |layer, adapters, h| {
            SyntheticSlabSource::forward_layer(&(res_weights[layer].clone(), scale), adapters, h)
        },
    )?;

    let tmp = tempfile::tempdir().map_err(|e| Exception::custom(format!("tempdir error: {e}")))?;
    let sss_path = tmp.path().join("prove.sss");
    let specs: Vec<(SlabKey, usize)> = raw_weights
        .iter()
        .enumerate()
        .map(|(i, w)| ((i as u32, 0), w.len() * 4))
        .collect();
    let mut writer = SssWriter::create(&sss_path, &specs, serde_json::json!({"seed": cfg.seed}))
        .map_err(|e| Exception::custom(format!("prove slab writer: {e}")))?;
    for (i, w) in raw_weights.iter().enumerate() {
        let mut bytes = Vec::with_capacity(w.len() * 4);
        for v in w {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        writer
            .write((i as u32, 0), 0, &bytes)
            .map_err(|e| Exception::custom(format!("prove slab write: {e}")))?;
    }
    let reader = writer
        .finish()
        .map_err(|e| Exception::custom(format!("prove slab finish: {e}")))?;

    let mut trainer =
        StreamedLoraTrainer::new(SyntheticSlabSource { reader, dim, scale }, make_adapters())?;
    let (str_losses, str_norms) = run_streamed_arm(&mut trainer, &x, &target, cfg)?;

    compare_arms(
        cfg,
        "synthetic",
        ArmOutput {
            losses: &res_losses,
            grad_norms: &res_norms,
            adapters: &resident_adapters,
        },
        ArmOutput {
            losses: &str_losses,
            grad_norms: &str_norms,
            adapters: trainer.adapters(),
        },
    )
}

fn prove_local_model(model_dir: &Path, cfg: &ProveConfig) -> Result<ProveReceipt, Exception> {
    let scale = cfg.lora_alpha / (cfg.lora_rank as f32);
    let mut preload_source = SafetensorsDecoderSource::open(model_dir, scale)?;
    let num_layers = preload_source.num_layers();
    let hidden = preload_source.geometry().hidden_size;
    let mut resident_layers: Vec<StreamedDecoderLayer> = Vec::with_capacity(num_layers);
    for idx in 0..num_layers {
        resident_layers.push(preload_source.load_layer(idx)?);
    }
    let targets = vec!["all-linear".to_owned()];
    pmetal_runtime::compat::random::seed(cfg.seed);
    let mut resident_adapters = preload_source.init_layer_adapters(cfg.lora_rank, &targets)?;

    let mut seed = cfg.seed;
    let x_vals: Vec<f32> = (0..cfg.seq_len * hidden as usize)
        .map(|_| det_uniform(&mut seed, 0.2))
        .collect();
    let t_vals: Vec<f32> = (0..cfg.seq_len * hidden as usize)
        .map(|_| det_uniform(&mut seed, 0.2))
        .collect();
    let x = Array::from_f32_slice(&x_vals, &[1, cfg.seq_len as i32, hidden]);
    let target = Array::from_f32_slice(&t_vals, &[1, cfg.seq_len as i32, hidden]);

    let (res_losses, res_norms) = run_resident_arm(
        num_layers,
        &x,
        &target,
        &mut resident_adapters,
        cfg.steps,
        cfg.learning_rate,
        |layer, adapters, h| {
            SafetensorsDecoderSource::forward_layer(&resident_layers[layer], adapters, h)
        },
    )?;

    let stream_source = SafetensorsDecoderSource::open(model_dir, scale)?;
    pmetal_runtime::compat::random::seed(cfg.seed);
    let stream_adapters = stream_source.init_layer_adapters(cfg.lora_rank, &targets)?;
    let mut trainer = StreamedLoraTrainer::new(stream_source, stream_adapters)?;
    let (str_losses, str_norms) = run_streamed_arm(&mut trainer, &x, &target, cfg)?;

    compare_arms(
        cfg,
        "local",
        ArmOutput {
            losses: &res_losses,
            grad_norms: &res_norms,
            adapters: &resident_adapters,
        },
        ArmOutput {
            losses: &str_losses,
            grad_norms: &str_norms,
            adapters: trainer.adapters(),
        },
    )
}

fn run_streamed_arm<S: StreamedLayerSource>(
    trainer: &mut StreamedLoraTrainer<S>,
    x: &Array,
    target: &Array,
    cfg: &ProveConfig,
) -> Result<(Vec<f32>, Vec<f32>), Exception> {
    let mut losses = Vec::with_capacity(cfg.steps);
    let mut norms = Vec::with_capacity(cfg.steps);
    let num_layers = trainer.source().num_layers();
    let lr = Array::from_f32(cfg.learning_rate);

    for _ in 0..cfg.steps {
        let mut step_grads = vec![FlattenedModuleParam::new(); num_layers];
        let stats = trainer.step(
            x,
            |h| h.subtract(target).square().mean(None),
            |layer_idx, params, grads| {
                for (k, g) in grads {
                    let next = params[&k].subtract(&g.multiply(&lr));
                    next.eval().into_result()?;
                    params.insert(k.clone(), next);
                    step_grads[layer_idx].insert(k, g);
                }
                Ok(())
            },
        )?;
        losses.push(stats.loss);
        norms.push(grad_l2_norm(&step_grads)?);
    }

    Ok((losses, norms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prove_synthetic_receipt_roundtrips_and_matches() {
        let cfg = ProveConfig {
            max_abs_tol: 1e-5,
            ..ProveConfig::default()
        };
        let receipt = prove_streamed_equivalence(cfg).unwrap();
        assert_eq!(receipt.schema, PROVE_SCHEMA);
        assert!(receipt.passed(), "receipt failed: {receipt:?}");
        assert_eq!(receipt.transcript.len(), 3);
        assert_eq!(receipt.adapter_comparisons.len(), 4);
        assert!(receipt.max_loss_abs_diff <= 1e-5);
        assert!(receipt.max_grad_norm_abs_diff <= 1e-5);
        assert!(receipt.max_adapter_abs_diff <= 1e-5);

        let json = serde_json::to_string_pretty(&receipt).unwrap();
        let parsed: ProveReceipt = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, receipt);
    }

    #[test]
    fn compare_arms_flags_perturbed_adapter_tensor() {
        let cfg = ProveConfig {
            steps: 1,
            max_abs_tol: 0.0,
            ..ProveConfig::default()
        };
        let mut ra = FlattenedModuleParam::new();
        ra.insert(
            Rc::from("lora_a"),
            Array::from_f32_slice(&[1.0, 2.0], &[1, 2]),
        );
        let mut sa = FlattenedModuleParam::new();
        sa.insert(
            Rc::from("lora_a"),
            Array::from_f32_slice(&[1.0, 2.5], &[1, 2]),
        );

        let receipt = compare_arms(
            &cfg,
            "synthetic",
            ArmOutput {
                losses: &[0.5],
                grad_norms: &[1.0],
                adapters: &[ra],
            },
            ArmOutput {
                losses: &[0.5],
                grad_norms: &[1.0],
                adapters: &[sa],
            },
        )
        .unwrap();
        assert_eq!(receipt.verdict, "fail");
        assert!(!receipt.passed());
        assert!(!receipt.all_bit_exact);
        assert!((receipt.max_adapter_abs_diff - 0.5).abs() < 1e-6);
        assert!(!receipt.adapter_comparisons[0].bit_exact);
    }
}
