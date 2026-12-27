//! Dense safetensors layer-streamed and budgeted decoder loading.

use std::path::Path;

use crate::architectures::MuseGlimmerForCausalLM;
use pmetal_runtime::compat::Exception;

use super::config::{has_vision_config, resolve_architecture};
use super::{DynamicModel, DynamicModelLoadOptions, ModelArchitecture};

impl DynamicModel {
    /// Load a text decoder with the first `resident` layers in memory and
    /// the remaining layers read from local safetensors on every forward.
    /// This model is for serial inference only. Its streamed parameters are
    /// placeholders outside forward calls and cannot be saved or fine-tuned.
    pub fn load_layer_streamed(dir: impl AsRef<Path>, resident: usize) -> Result<Self, Exception> {
        let dir = dir.as_ref();
        let (model, reader) = Self::open_dense_decoder(dir)?;
        model.install_dense_stream(dir, reader, resident)
    }

    fn open_dense_decoder(
        dir: &Path,
    ) -> Result<(Self, crate::SafetensorsLayerStreamer), Exception> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| Exception::custom(e.to_string()))?;
        let arch = resolve_architecture(&raw)?;
        let supported = match arch {
            ModelArchitecture::MuseGlimmer => true,
            ModelArchitecture::Llama
            | ModelArchitecture::Mistral
            | ModelArchitecture::Qwen2
            | ModelArchitecture::Qwen3 => !has_vision_config(&raw),
            _ => false,
        };
        if !supported {
            return Err(Exception::custom(format!(
                "layer streaming requires a supported dense text decoder, got {arch}"
            )));
        }
        let reader = if arch == ModelArchitecture::MuseGlimmer {
            crate::SafetensorsLayerStreamer::open_filtered(
                dir,
                MuseGlimmerForCausalLM::is_text_tensor,
            )
        } else {
            crate::SafetensorsLayerStreamer::open(dir)
        }
        .map_err(|e| Exception::custom(e.to_string()))?;
        Ok((Self::from_config(&raw)?, reader))
    }

    /// Load a dense safetensors decoder under an estimated working-set budget.
    /// Reserve full-precision cache capacity for each active sequence and 20%
    /// headroom. If all layers fit, use ordinary packed resident inference.
    pub fn load_with_layer_budget(
        dir: impl AsRef<Path>,
        budget_bytes: u64,
        context: usize,
        sequences: usize,
    ) -> Result<(Self, crate::LayerResidencyPlan), Exception> {
        Self::load_budgeted_decoder(dir.as_ref(), budget_bytes, context, sequences, false)
    }

    pub(crate) fn load_budgeted_decoder(
        dir: &Path,
        budget_bytes: u64,
        context: usize,
        sequences: usize,
        reserve_vision: bool,
    ) -> Result<(Self, crate::LayerResidencyPlan), Exception> {
        Self::prepare_budgeted_decoder(dir, budget_bytes, context, sequences, reserve_vision)?()
    }

    // Keep the validated split, shard index and lazy template together. A
    // serial encoder can run and drop its weights before this loader executes.
    pub(crate) fn prepare_budgeted_decoder(
        dir: &Path,
        budget_bytes: u64,
        context: usize,
        sequences: usize,
        reserve_vision: bool,
    ) -> Result<impl FnOnce() -> Result<(Self, crate::LayerResidencyPlan), Exception> + '_, Exception>
    {
        if context == 0 || sequences == 0 || budget_bytes == 0 {
            return Err(Exception::custom(
                "layer budget, context and sequence count must be positive",
            ));
        }
        let (model, reader) = Self::open_dense_decoder(dir)?;
        let cache = model.decode_cache_config(context);
        // Use the unquantized cache layout, even if a later policy selects
        // compressed KV. The lazy model template has F32 parameters.
        let mut kv = 0u64;
        for i in 0..cache.num_layers {
            let (heads, k, v) = cache.layer_shape(i);
            let len = cache.sliding_window_for(i).unwrap_or(context).min(context);
            let bytes = [heads, len, sequences, 4]
                .into_iter()
                .try_fold(k as u64 + v as u64, |n, m| n.checked_mul(m as u64));
            kv = bytes
                .and_then(|n| n.checked_add(kv))
                .ok_or_else(|| Exception::custom("decoder KV budget overflow"))?;
        }
        let vision = if reserve_vision && matches!(model, Self::MuseGlimmer(_)) {
            let raw = std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| Exception::custom(e.to_string()))?;
            if has_vision_config(&raw) {
                crate::architectures::glimmer_vision::VisionFootprint::for_server(dir, context)?
            } else {
                Default::default()
            }
        } else {
            Default::default()
        };
        // Decoder layers are used every token. Prefer the split keeping
        // more of those resident, then avoid image I/O on ties.
        let mut plan = reader.plan_residency(kv.saturating_add(vision.resident), budget_bytes);
        let mut stream_vision = false;
        if vision.streamed < vision.resident && (!plan.fits() || plan.streamed_layers > 0) {
            let alt = reader.plan_residency(kv.saturating_add(vision.streamed), budget_bytes);
            if !plan.fits() || (alt.fits() && alt.resident_layers > plan.resident_layers) {
                plan = alt;
                stream_vision = true;
            }
        }
        let vision_bytes = if stream_vision {
            vision.streamed
        } else {
            vision.resident
        };
        if !plan.fits() {
            return Err(Exception::custom(format!(
                "no layer split fits: minimum {} bytes including {} bytes of KV and {vision_bytes} bytes for vision, usable {} bytes after headroom. Reduce context or concurrent slots, or increase the memory budget",
                plan.peak_working_set_bytes, kv, plan.usable_budget_bytes
            )));
        }
        tracing::info!(
            resident_layers = plan.resident_layers,
            streamed_layers = plan.streamed_layers,
            kv_bytes = kv,
            stream_vision,
            vision_bytes,
            estimated_peak_bytes = plan.peak_working_set_bytes,
            usable_bytes = plan.usable_budget_bytes,
            ssd_bytes_per_pass = plan.ssd_bytes_per_pass,
            "Dense decoder residency plan"
        );
        Ok(move || {
            let mut loaded = if plan.streamed_layers == 0 {
                drop(reader);
                drop(model);
                Self::load_with_options(
                    dir,
                    DynamicModelLoadOptions {
                        keep_quantized: true,
                        ..Default::default()
                    },
                )?
            } else {
                model.install_dense_stream(dir, reader, plan.resident_layers)?
            };
            if let Self::MuseGlimmer(m) = &mut loaded {
                m.model.stream_vision = stream_vision;
            }
            Ok((loaded, plan))
        })
    }

    fn install_dense_stream(
        mut self,
        dir: &Path,
        reader: crate::SafetensorsLayerStreamer,
        resident: usize,
    ) -> Result<Self, Exception> {
        let policy = self.architecture().load_policy().keeping_quantized(true);
        macro_rules! install {
            ($model:ident) => {{
                let stream = crate::dense_stream::DenseStream::prepare(
                    dir,
                    reader,
                    &mut $model.model.layers,
                    resident,
                    &policy,
                )?;
                let tail = $model.model.layers.split_off(resident);
                crate::loader::load_prepared_filtered(
                    $model,
                    dir,
                    &policy,
                    &[],
                    |k| stream.keep(k),
                    |w, _| Ok(w),
                )
                .map_err(|e| Exception::custom(e.to_string()))?;
                $model.model.layers.extend(tail);
                $model.model.stream = Some(stream);
            }};
        }
        match &mut self {
            Self::Llama(m) => install!(m),
            Self::Mistral(m) => install!(m),
            Self::Qwen2(m) => install!(m),
            Self::Qwen3(m) => install!(m),
            Self::MuseGlimmer(m) => m.load_streamed_weights(dir, &policy, reader, resident)?,
            _ => return Err(Exception::custom("unsupported streamed decoder")),
        }
        Ok(self)
    }

    /// Completed decoder-layer reads since this streamed model was opened.
    pub fn layer_stream_stats(&self) -> Option<crate::LayerStreamStats> {
        let stream = match self {
            Self::Llama(m) => &m.model.stream,
            Self::Mistral(m) => &m.model.stream,
            Self::Qwen2(m) => &m.model.stream,
            Self::Qwen3(m) => &m.model.stream,
            Self::MuseGlimmer(m) => &m.model.stream,
            _ => return None,
        };
        stream.as_ref().map(|s| s.reader.stats())
    }
}
