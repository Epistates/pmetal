//! Out-of-core `PSSS` media LoRA training for FLUX.1, Wan2.2, LTX-Video, and ACE-Music.
//!
//! Delivers bounded-memory media LoRA fine-tuning natively in Rust/Metal by
//! combining:
//! 1. **Pre-step-1 memory planning** ([`plan_media_placement`]): predicts peak
//!    unified memory for `Resident`, `Checkpointed`, `Streamed`, and `Ssd`
//!    (`PSSS` v1) placements with a `1.10×` activation safety margin, AdamW
//!    `2×` adapter moment accounting, `max(1 GiB, 8%)` headroom, and automatic
//!    text-encoder offloading (T5-XXL / UMT5-XXL / Qwen text encoders never
//!    set the peak on a 16 GB Mac!).
//! 2. **4 KiB-aligned CRC32C `PSSS` media block streaming**
//!    ([`PsssMediaBlockSource`]): stores frozen denoiser blocks in an atomic
//!    `model.sss` + `model.sss.idx` archive via [`SssWriter`]/[`SssReader`],
//!    streams blocks on demand through [`StreamedLoraTrainer`] with
//!    [`MemoryWatchdog`] protection, and drops each frozen block slab
//!    immediately after forward/backward recomputation.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use pmetal_runtime::compat::{Array, Dtype, Exception, FlattenedModuleParam, nn};
use serde::{Deserialize, Serialize};

use crate::memory_watchdog::MemoryWatchdog;
use crate::preflight::follow_schedule;
use crate::slab_store::{SlabKey, SssError, SssReader, SssWriter};
use crate::streamed_lora::{StreamedLayerSource, StreamedLoraTrainer, StreamedStepStats};

/// Activation safety factor applied to measured/estimated block activations
/// (`1.10×` empirical margin).
pub const MEDIA_ACTIVATION_MARGIN: f64 = 1.10;

/// Minimum allocator/fragmentation headroom reserved below the GPU budget (1 GiB).
pub const MEDIA_HEADROOM_MIN_BYTES: u64 = 1 << 30;

/// Fractional headroom reserved below the GPU budget (8%).
pub const MEDIA_HEADROOM_SHARE: f64 = 0.08;

/// Supported multimodal media LoRA families for out-of-core Apple Silicon training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MediaLoraFamily {
    /// FLUX.1 image diffusion transformer (`transformer_blocks` + `single_transformer_blocks`).
    Flux1,
    /// Wan 2.2 TI2V / T2V video diffusion transformer (`blocks`).
    Wan22,
    /// LTX-Video / LTX-2 audio-video diffusion transformer (`transformer_blocks`).
    LtxVideo,
    /// ACE-Music / ACE-Step audio-music decoder (`decoder.layers`).
    AceMusic,
}

impl MediaLoraFamily {
    /// Canonical CLI/JSON family identifier.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Flux1 => "flux-1",
            Self::Wan22 => "wan-2.2",
            Self::LtxVideo => "ltx-video",
            Self::AceMusic => "ace-music",
        }
    }

    /// Modality label (`"image"`, `"video"`, or `"music"`).
    pub const fn modality(self) -> &'static str {
        match self {
            Self::Flux1 => "image",
            Self::Wan22 | Self::LtxVideo => "video",
            Self::AceMusic => "music",
        }
    }

    /// Canonical denoiser block stack prefixes discovered in forward order.
    pub const fn block_stacks(self) -> &'static [&'static str] {
        match self {
            Self::Flux1 => &["transformer_blocks", "single_transformer_blocks"],
            Self::Wan22 => &["blocks"],
            Self::LtxVideo => &["transformer_blocks"],
            Self::AceMusic => &["model.decoder.layers"],
        }
    }

    /// Default LoRA linear target modules for this media family.
    pub const fn default_lora_targets(self) -> &'static [&'static str] {
        match self {
            Self::Flux1 | Self::LtxVideo => &["to_q", "to_k", "to_v", "to_out.0"],
            Self::Wan22 => &["q", "k", "v", "o"],
            Self::AceMusic => &["q_proj", "k_proj", "v_proj", "o_proj"],
        }
    }

    /// Typical architecture sizing profile used for pre-download Apple Silicon planning.
    pub fn default_profile(self) -> MediaArchitectureProfile {
        const MIB: u64 = 1 << 20;
        match self {
            Self::Flux1 => MediaArchitectureProfile {
                family: self,
                num_blocks: 57, // 19 double-stream + 38 single-stream
                block_weight_bytes: 110 * MIB,
                text_encoder_bytes: 4_800 * MIB, // T5-XXL + CLIP (offloaded to SSD/host)
                fixed_boundary_bytes: 450 * MIB, // patch embed + VAE latents + final proj
                block_activation_bytes: 42 * MIB,
                adapter_bytes: 48 * MIB,
            },
            Self::Wan22 => MediaArchitectureProfile {
                family: self,
                num_blocks: 30,
                block_weight_bytes: 145 * MIB,
                text_encoder_bytes: 5_400 * MIB, // UMT5-XXL (offloaded to SSD/host)
                fixed_boundary_bytes: 520 * MIB,
                block_activation_bytes: 68 * MIB,
                adapter_bytes: 44 * MIB,
            },
            Self::LtxVideo => MediaArchitectureProfile {
                family: self,
                num_blocks: 28,
                block_weight_bytes: 95 * MIB,
                text_encoder_bytes: 4_600 * MIB, // T5-XXL (offloaded to SSD/host)
                fixed_boundary_bytes: 420 * MIB,
                block_activation_bytes: 56 * MIB,
                adapter_bytes: 36 * MIB,
            },
            Self::AceMusic => MediaArchitectureProfile {
                family: self,
                num_blocks: 24,
                block_weight_bytes: 80 * MIB,
                text_encoder_bytes: 1_200 * MIB, // lyric/style encoder
                fixed_boundary_bytes: 280 * MIB,
                block_activation_bytes: 32 * MIB,
                adapter_bytes: 28 * MIB,
            },
        }
    }

    /// All supported media families.
    pub const ALL: &'static [Self] = &[Self::Flux1, Self::Wan22, Self::LtxVideo, Self::AceMusic];
}

/// Requested placement mode for media LoRA training (`--placement`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaPlacementRequest {
    /// Automatically pick the fastest placement that fits the device budget.
    Auto,
    /// Keep all denoiser blocks resident on GPU.
    Resident,
    /// Keep all denoiser blocks resident with activation gradient checkpointing.
    Checkpointed,
    /// Stream frozen blocks from host RAM / unified memory with optional kept blocks.
    Streamed,
    /// Stream frozen blocks from 4 KiB-aligned `PSSS` SSD slab store.
    Ssd,
}

/// Selected placement strategy returned by [`plan_media_placement`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaPlacementKind {
    Resident,
    Checkpointed,
    Streamed,
    Ssd,
}

/// Measured or estimated block-level footprint for a media denoiser.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaArchitectureProfile {
    pub family: MediaLoraFamily,
    pub num_blocks: usize,
    pub block_weight_bytes: u64,
    pub text_encoder_bytes: u64,
    pub fixed_boundary_bytes: u64,
    pub block_activation_bytes: u64,
    pub adapter_bytes: u64,
}

/// Pre-step-1 memory plan for a media LoRA training run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaPlacementPlan {
    pub family: MediaLoraFamily,
    pub placement: MediaPlacementKind,
    /// Number of denoiser blocks kept resident on GPU (`num_blocks` when resident/checkpointed).
    pub keep_blocks: usize,
    /// Number of blocks read ahead while the current block executes.
    pub prefetch: usize,
    /// True when oversized text encoders are pre-encoded and unloaded / streamed from SSD.
    pub offload_text_encoder: bool,
    /// Whether the memory watchdog must be active during training.
    pub enable_memory_watchdog: bool,
    /// GPU budget in bytes.
    pub budget_bytes: u64,
    /// Reserved allocator headroom in bytes.
    pub headroom_bytes: u64,
    /// Predicted peak GPU/unified memory in bytes.
    pub predicted_peak_bytes: u64,
    /// Whether the selected placement fits strictly inside `budget_bytes - headroom_bytes`.
    pub fits_budget: bool,
    /// Human-readable rationale for the chosen placement.
    pub reason: String,
    /// Predicted peaks for each candidate placement (`resident`, `checkpointed`, `streamed:k`, `ssd:k`).
    pub candidate_peaks_bytes: BTreeMap<String, u64>,
}

/// Compute allocator/fragmentation headroom (`max(1 GiB, 8% of total)`).
pub fn media_headroom_bytes(total_working_set_bytes: u64) -> u64 {
    let frac = (total_working_set_bytes as f64 * MEDIA_HEADROOM_SHARE) as u64;
    MEDIA_HEADROOM_MIN_BYTES.max(frac)
}

/// Plan the fastest safe placement for a media LoRA run before step 1,
/// incorporating Apple Silicon `PSSS` SSD streaming and automatic text-encoder offloading.
pub fn plan_media_placement(
    profile: &MediaArchitectureProfile,
    budget_bytes: u64,
    request: MediaPlacementRequest,
    prefetch: usize,
) -> MediaPlacementPlan {
    let n = profile.num_blocks.max(1);
    let headroom_bytes = media_headroom_bytes(budget_bytes).min(budget_bytes / 2);
    let limit = budget_bytes.saturating_sub(headroom_bytes);

    // AdamW holds two fp32 moment tensors (2x) plus gradient (1x) alongside adapter weights.
    let adapter_state = profile.adapter_bytes.saturating_mul(4);
    let base_fixed = profile.fixed_boundary_bytes.saturating_add(adapter_state);
    let total_weights = profile.block_weight_bytes.saturating_mul(n as u64);
    let total_acts =
        ((profile.block_activation_bytes as f64) * (n as f64) * MEDIA_ACTIVATION_MARGIN) as u64;
    let one_act = ((profile.block_activation_bytes as f64) * MEDIA_ACTIVATION_MARGIN) as u64;

    // Text encoder stays resident only if even with it the full resident plan fits comfortably.
    let resident_with_te = base_fixed
        .saturating_add(total_weights)
        .saturating_add(total_acts)
        .saturating_add(profile.text_encoder_bytes);
    let offload_text_encoder = resident_with_te > limit;

    let resident_peak = base_fixed
        .saturating_add(total_weights)
        .saturating_add(total_acts)
        .saturating_add(if offload_text_encoder {
            0
        } else {
            profile.text_encoder_bytes
        });
    let checkpointed_peak = base_fixed
        .saturating_add(total_weights)
        .saturating_add(one_act);

    let mut candidates = BTreeMap::new();
    candidates.insert("resident".to_owned(), resident_peak);
    candidates.insert("checkpointed".to_owned(), checkpointed_peak);

    let window = (1 + prefetch) as u64;
    let mut best_stream_k: Option<(usize, u64)> = None;
    for k in (0..=n).rev() {
        let kept = profile.block_weight_bytes.saturating_mul(k as u64);
        let streamed_buf = if k == n {
            0
        } else {
            profile.block_weight_bytes.saturating_mul(window)
        };
        let peak = base_fixed
            .saturating_add(kept)
            .saturating_add(streamed_buf)
            .saturating_add(one_act);
        if k == 0 || k == n / 2 || k == n {
            candidates.insert(format!("streamed:{k}"), peak);
        }
        if best_stream_k.is_none() && peak <= limit {
            best_stream_k = Some((k, peak));
        }
    }

    // SSD (`PSSS`) holds only the active + prefetch block window + minimal boundary state.
    let ssd_peak = base_fixed
        .saturating_add(profile.block_weight_bytes.saturating_mul(window.min(2)))
        .saturating_add(one_act);
    candidates.insert("ssd:0".to_owned(), ssd_peak);

    let try_resident = matches!(
        request,
        MediaPlacementRequest::Auto | MediaPlacementRequest::Resident
    );
    let try_checkpointed = matches!(
        request,
        MediaPlacementRequest::Auto
            | MediaPlacementRequest::Resident
            | MediaPlacementRequest::Checkpointed
    );

    let make_plan = |placement: MediaPlacementKind,
                     keep_blocks: usize,
                     pf: usize,
                     offload_te: bool,
                     peak: u64,
                     reason: String| MediaPlacementPlan {
        family: profile.family,
        placement,
        keep_blocks,
        prefetch: pf,
        offload_text_encoder: offload_te,
        enable_memory_watchdog: true,
        budget_bytes,
        headroom_bytes,
        predicted_peak_bytes: peak,
        fits_budget: peak <= limit,
        reason,
        candidate_peaks_bytes: candidates,
    };

    if try_resident && resident_peak <= limit {
        let note = if offload_text_encoder {
            " (text encoder pre-encoded/offloaded)"
        } else {
            ""
        };
        return make_plan(
            MediaPlacementKind::Resident,
            n,
            0,
            offload_text_encoder,
            resident_peak,
            format!(
                "resident {} fits {:.2} GiB <= {:.2} GiB safe budget{note}",
                profile.family.id(),
                gib(resident_peak),
                gib(limit),
            ),
        );
    }

    if try_checkpointed && checkpointed_peak <= limit {
        return make_plan(
            MediaPlacementKind::Checkpointed,
            n,
            0,
            true,
            checkpointed_peak,
            format!(
                "checkpointed {} fits {:.2} GiB <= {:.2} GiB safe budget (text encoder offloaded)",
                profile.family.id(),
                gib(checkpointed_peak),
                gib(limit),
            ),
        );
    }

    if request == MediaPlacementRequest::Ssd {
        return make_plan(
            MediaPlacementKind::Ssd,
            0,
            prefetch.min(1),
            true,
            ssd_peak,
            format!(
                "PSSS SSD streaming for {}: predicted {:.2} GiB vs {:.2} GiB safe budget",
                profile.family.id(),
                gib(ssd_peak),
                gib(limit),
            ),
        );
    }

    if let Some((k, peak)) = best_stream_k {
        let placement = if k == 0 {
            MediaPlacementKind::Ssd
        } else {
            MediaPlacementKind::Streamed
        };
        return make_plan(
            placement,
            k,
            prefetch.min(1),
            true,
            peak,
            format!(
                "{} {:?} keeping {k}/{n} blocks: predicted {:.2} GiB <= {:.2} GiB safe budget",
                profile.family.id(),
                placement,
                gib(peak),
                gib(limit),
            ),
        );
    }

    make_plan(
        MediaPlacementKind::Ssd,
        0,
        0,
        true,
        ssd_peak,
        format!(
            "PSSS SSD fallback (0/{n} kept): predicted {:.2} GiB vs {:.2} GiB safe budget",
            gib(ssd_peak),
            gib(limit),
        ),
    )
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn det_vec(len: usize, mut seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| crate::self_check::det_uniform(&mut seed, scale))
        .collect()
}

/// Geometry of a streamed media denoiser linear/residual block stored inside `PSSS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaBlockGeometry {
    pub family: MediaLoraFamily,
    pub num_blocks: usize,
    pub hidden_size: usize,
    pub lora_rank: usize,
    pub lora_scale: f32,
}

/// Frozen denoiser block materialized on demand from a 4 KiB-aligned `PSSS` slab.
pub struct FrozenMediaBlock {
    /// Frozen projection matrix `[D, D]` in f32.
    pub weight: Array,
}

/// Crash-safe `PSSS` v1 slab source for out-of-core media LoRA training.
///
/// Packs frozen media denoiser blocks into a 4 KiB-aligned `model.sss` +
/// `model.sss.idx` store with per-slab CRC32C checksums, and streams one block
/// at a time into [`StreamedLoraTrainer`] with lookahead prefetch hints.
pub struct PsssMediaBlockSource {
    geometry: MediaBlockGeometry,
    reader: SssReader,
    store_path: PathBuf,
    schedule: Vec<Option<usize>>,
    prefetch_cursor: usize,
    prefetched: Vec<usize>,
}

impl PsssMediaBlockSource {
    /// Pack frozen media block weight slices (`num_blocks` slices of length `D * D`)
    /// into a new atomic 4 KiB-aligned `PSSS` store at `store_path`, then open it
    /// for CRC32C-verified streamed reading.
    pub fn write_and_open(
        store_path: impl AsRef<Path>,
        geometry: MediaBlockGeometry,
        block_weights_f32: &[Vec<f32>],
    ) -> Result<Self, SssError> {
        let store_path = store_path.as_ref().to_path_buf();
        let expected_elems = geometry.hidden_size.saturating_mul(geometry.hidden_size);
        if block_weights_f32.len() != geometry.num_blocks || geometry.num_blocks == 0 {
            return Err(SssError::InvalidWrite(format!(
                "expected {} non-empty media blocks, got {}",
                geometry.num_blocks,
                block_weights_f32.len()
            )));
        }
        let slab_nbytes = expected_elems.saturating_mul(std::mem::size_of::<f32>());
        let mut slabs: Vec<(SlabKey, usize)> = Vec::with_capacity(geometry.num_blocks);
        let mut kinds = BTreeMap::new();
        for (i, w) in block_weights_f32.iter().enumerate() {
            if w.len() != expected_elems {
                return Err(SssError::InvalidWrite(format!(
                    "media block {i} has {} f32 elements, expected {expected_elems}",
                    w.len()
                )));
            }
            let key: SlabKey = (i as u32, 0);
            slabs.push((key, slab_nbytes));
            kinds.insert(key, "denoiser_block".to_owned());
        }

        let meta = serde_json::json!({
            "family": geometry.family.id(),
            "modality": geometry.family.modality(),
            "num_blocks": geometry.num_blocks,
            "hidden_size": geometry.hidden_size,
            "lora_rank": geometry.lora_rank,
        });
        let mut writer = SssWriter::create_with_kinds(&store_path, &slabs, meta, &kinds)?;
        let mut raw_buf = Vec::with_capacity(slab_nbytes);
        for (i, w) in block_weights_f32.iter().enumerate() {
            raw_buf.clear();
            for &val in w {
                raw_buf.extend_from_slice(&val.to_le_bytes());
            }
            writer.write((i as u32, 0), 0, &raw_buf)?;
        }
        writer.finish()?;

        Self::open(store_path, geometry)
    }

    /// Open an existing `PSSS` media block store with CRC32C verification enabled.
    pub fn open(
        store_path: impl AsRef<Path>,
        geometry: MediaBlockGeometry,
    ) -> Result<Self, SssError> {
        let store_path = store_path.as_ref().to_path_buf();
        let reader = SssReader::open(&store_path)?;
        let visits: Vec<usize> = (0..geometry.num_blocks).collect();
        let schedule = follow_schedule(&visits, &HashSet::new());
        Ok(Self {
            geometry,
            reader,
            store_path,
            schedule,
            prefetch_cursor: 0,
            prefetched: Vec::new(),
        })
    }

    /// Geometry metadata of the packed media denoiser.
    pub fn geometry(&self) -> &MediaBlockGeometry {
        &self.geometry
    }

    /// Path to the backing `model.sss` store.
    pub fn store_path(&self) -> &Path {
        &self.store_path
    }

    /// Sequence of prefetched block indices observed during streaming (useful for telemetry/tests).
    pub fn prefetched_blocks(&self) -> &[usize] {
        &self.prefetched
    }

    /// Construct zero-initialized LoRA B and seeded LoRA A adapter parameter maps
    /// matching [`PsssMediaBlockSource::forward_layer`].
    pub fn init_lora_adapters(&self, seed: u64) -> Vec<FlattenedModuleParam> {
        let d = self.geometry.hidden_size as i32;
        let r = self.geometry.lora_rank as i32;
        let scale = Array::from_f32(self.geometry.lora_scale);
        (0..self.geometry.num_blocks)
            .map(|idx| {
                let mut params = FlattenedModuleParam::new();
                let a_vals = det_vec(
                    self.geometry.lora_rank * self.geometry.hidden_size,
                    seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    0.05,
                );
                let a = Array::from_slice(&a_vals, &[r, d]);
                let b = pmetal_runtime::compat::ops::zeros(&[d, r], Dtype::Float32);
                params.insert(Rc::from("lora_a"), a);
                params.insert(Rc::from("lora_b"), b);
                params.insert(Rc::from("lora_scale"), scale.clone());
                params
            })
            .collect()
    }
}

impl StreamedLayerSource for PsssMediaBlockSource {
    type FrozenLayer = FrozenMediaBlock;

    fn num_layers(&self) -> usize {
        self.geometry.num_blocks
    }

    fn load_layer(&mut self, layer_idx: usize) -> Result<Self::FrozenLayer, Exception> {
        let raw = self.reader.read_slab((layer_idx as u32, 0)).map_err(|e| {
            Exception::custom(format!("PSSS media slab {layer_idx} read failed: {e}"))
        })?;
        let d = self.geometry.hidden_size;
        let expected_bytes = d * d * std::mem::size_of::<f32>();
        if raw.len() != expected_bytes {
            return Err(Exception::custom(format!(
                "PSSS media slab {layer_idx} size mismatch: got {} bytes, expected {expected_bytes}",
                raw.len()
            )));
        }
        let (chunks, _) = raw.as_chunks::<4>();
        let floats: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let weight = Array::from_slice(&floats, &[d as i32, d as i32]);
        Ok(FrozenMediaBlock { weight })
    }

    fn prefetch_layer(&mut self, layer_idx: usize) {
        let hinted = self
            .schedule
            .get(self.prefetch_cursor)
            .copied()
            .flatten()
            .unwrap_or(layer_idx);
        self.prefetch_cursor = (self.prefetch_cursor + 1) % self.schedule.len().max(1);
        self.prefetched.push(hinted);
    }

    fn forward_layer(
        frozen: &Self::FrozenLayer,
        adapters: &FlattenedModuleParam,
        hidden: &Array,
    ) -> Result<Array, Exception> {
        let lora_a = adapters
            .get(&Rc::from("lora_a"))
            .ok_or_else(|| Exception::custom("missing media adapter `lora_a`"))?;
        let lora_b = adapters
            .get(&Rc::from("lora_b"))
            .ok_or_else(|| Exception::custom("missing media adapter `lora_b`"))?;
        let scale = adapters
            .get(&Rc::from("lora_scale"))
            .cloned()
            .unwrap_or_else(|| Array::from_f32(1.0));

        // Residual DiT-style block: h + silu(h @ W^T + scale * (h @ A^T) @ B^T)
        let base_proj = hidden.matmul(&frozen.weight.t());
        let lora_proj = hidden
            .matmul(&lora_a.t())
            .matmul(&lora_b.t())
            .multiply(&scale);
        let act = nn::silu(&base_proj.add(&lora_proj));
        Ok(hidden.add(&act))
    }
}

/// Convenience builder creating a [`StreamedLoraTrainer`] over a [`PsssMediaBlockSource`]
/// with an optional macOS [`MemoryWatchdog`] attached.
pub fn build_media_streamed_trainer(
    source: PsssMediaBlockSource,
    seed: u64,
    watchdog: Option<Arc<MemoryWatchdog>>,
) -> Result<StreamedLoraTrainer<PsssMediaBlockSource>, Exception> {
    let adapters = source.init_lora_adapters(seed);
    let mut trainer = StreamedLoraTrainer::new(source, adapters)?;
    if let Some(wd) = watchdog {
        trainer = trainer.with_watchdog(wd);
    }
    Ok(trainer)
}

/// Run one flow-matching / velocity-prediction MSE step on a streamed media LoRA trainer.
pub fn media_flow_matching_step<O>(
    trainer: &mut StreamedLoraTrainer<PsssMediaBlockSource>,
    noisy_latents: &Array,
    target_velocity: &Array,
    optimizer_step: O,
) -> Result<StreamedStepStats, Exception>
where
    O: FnMut(usize, &mut FlattenedModuleParam, FlattenedModuleParam) -> Result<(), Exception>,
{
    let target = target_velocity.clone();
    trainer.step(
        noisy_latents,
        move |pred| {
            let diff = pred.subtract(&target);
            diff.multiply(&diff).mean_all()
        },
        optimizer_step,
    )
}

#[cfg(test)]
mod tests;
