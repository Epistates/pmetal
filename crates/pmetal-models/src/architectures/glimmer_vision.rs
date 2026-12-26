//! Muse Glimmer image and video encoder. Keep packed vision linears on device.
use super::{qwen3_5_vision::rotate, utils::gelu_erf};
use crate::SafetensorsLayerStreamer;
use crate::dense_stream::DenseStream;
use crate::loader::{LoadPolicy, load_prepared_filtered};
use pmetal_core::capabilities::GlimmerTokens;
use pmetal_data::glimmer_image::{GlimmerImage, GlimmerMedia};
use pmetal_runtime::{
    compat::{Array, Dtype, Exception, VisitLinears, nn, ops},
    impl_module_params,
};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Config {
    vision_config: VisionConfig,
    text_config: Text,
    projector_hidden_size: i32,
    projector_hidden_act: String,
    out_hidden_size: i32,
    image_token_id: u32,
    #[serde(skip)]
    video_token_id: Option<u32>,
}
#[derive(Deserialize)]
struct Text {
    hidden_size: i32,
    rms_norm_eps: f32,
}
#[derive(Deserialize)]
struct VisionConfig {
    hidden_size: i32,
    intermediate_size: i32,
    num_attention_heads: i32,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    hidden_act: String,
    patch_temporal: i32,
    patch_size: i32,
    merge_size: i32,
    pos_emb_height: i32,
    pos_emb_width: i32,
    layer_norm_eps: f32,
    rope_parameters: Rope,
}
#[derive(Deserialize)]
struct Rope {
    rope_theta: f32,
}

struct Patch {
    patch_embedding: nn::Linear,
    position_embedding_table: nn::Embedding,
}
impl_module_params!(Patch;patch_embedding,position_embedding_table);
#[derive(Clone)]
struct Attention {
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    proj: nn::Linear,
}
impl_module_params!(Attention;q_proj,k_proj,v_proj,proj);
#[derive(Clone)]
struct Mlp {
    fc1: nn::Linear,
    fc2: nn::Linear,
}
impl_module_params!(Mlp;fc1,fc2);
#[derive(Clone)]
struct Block {
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    attn: Attention,
    mlp: Mlp,
}
impl_module_params!(Block;norm1,norm2,attn,mlp);
struct Tower {
    patch_embedder: Patch,
    ln_pre: nn::LayerNorm,
    layers: Vec<Block>,
    ln_post: nn::LayerNorm,
}
impl_module_params!(Tower;patch_embedder,ln_pre,layers,ln_post);

/// Glimmer vision weights and projection into normalized text embeddings.
pub struct GlimmerVision {
    cfg: Config,
    stream: Option<DenseStream>,
    vision_tower: Tower,
    vision_adapter: Mlp,
    vision_projection: nn::Linear,
}
impl_module_params!(GlimmerVision;vision_tower,vision_adapter,vision_projection);

/// Projected rows and their expected prompt placeholders in media order.
#[derive(Debug, Clone)]
pub struct GlimmerFeatures {
    rows: Array,
    expected: Vec<u32>,
    image: u32,
    video: Option<u32>,
}

impl GlimmerFeatures {
    /// Space for the feature rows and merged F32 decoder input.
    pub fn retained_bytes(&self, prompt_len: usize) -> u64 {
        (self.rows.nbytes() as u64).saturating_add(
            (self.rows.dim(1) as u64)
                .saturating_mul(prompt_len as u64)
                .saturating_mul(4),
        )
    }

    /// Verify image/video ordering before scattering the rows into the prompt.
    pub fn merge(
        &self,
        model: &mut super::muse_glimmer::MuseGlimmerForCausalLM,
        ids: &[u32],
    ) -> Result<Array, Exception> {
        let placeholder = |id: u32| id == self.image || Some(id) == self.video;
        if !ids
            .iter()
            .copied()
            .filter(|&id| placeholder(id))
            .eq(self.expected.iter().copied())
        {
            return Err(Exception::custom(
                "Glimmer media token count or order differs from the encoded features",
            ));
        }
        let normalized = ids
            .iter()
            .map(|&id| if placeholder(id) { self.image } else { id })
            .collect::<Vec<_>>();
        model.image_embeddings(&normalized, &self.rows, self.image)
    }
}

struct Layout {
    order: Array,
    reverse: Array,
    windows: Vec<i32>,
    cos: Array,
    sin: Array,
    indices: Array,
    weights: Array,
}
impl Layout {
    fn new(c: &VisionConfig, h: i32, w: i32) -> Self {
        let side = c.pos_emb_height;
        let d = c.hidden_size / c.num_attention_heads;
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut order = Vec::new();
        let mut reverse = vec![0; (h * w) as usize];
        let mut windows = Vec::new();
        let mut angles = Vec::new();
        // Glimmer swaps grid axes for the learned position table. Sampling
        // uses pixel centers and zero padding outside the source square.
        for i in 0..h * w {
            let y = ((i / h) as f32 + 0.5) * side as f32 / w as f32 - 0.5;
            let x = ((i % h) as f32 + 0.5) * side as f32 / h as f32 - 0.5;
            for row in [y.floor() as i32, y.floor() as i32 + 1] {
                for col in [x.floor() as i32, x.floor() as i32 + 1] {
                    if (0..side).contains(&row) && (0..side).contains(&col) {
                        indices.push(row * side + col);
                        weights.push((1. - (y - row as f32).abs()) * (1. - (x - col as f32).abs()));
                    } else {
                        indices.push(0);
                        weights.push(0.);
                    }
                }
            }
        }
        for top in (0..h).step_by(side as usize) {
            for left in (0..w).step_by(side as usize) {
                let start = order.len();
                for y in top..(top + side).min(h) {
                    for x in left..(left + side).min(w) {
                        reverse[(y * w + x) as usize] = order.len() as i32;
                        order.push(y * w + x);
                        for pos in [x + 1, y + 1] {
                            for j in 0..d / 4 {
                                angles.push(
                                    pos as f32
                                        * c.rope_parameters
                                            .rope_theta
                                            .powf(-4. * j as f32 / d as f32),
                                );
                            }
                        }
                    }
                }
                windows.push((order.len() - start) as i32);
            }
        }
        let a = Array::from_f32_slice(&angles, &[h * w, 1, d / 2]);
        let a = ops::concatenate_axis(&[&a, &a], -1);
        Self {
            order: Array::from_i32_slice(&order),
            reverse: Array::from_i32_slice(&reverse),
            windows,
            cos: a.cos(),
            sin: a.sin(),
            indices: Array::from_i32_slice(&indices).reshape(&[h * w, 4]),
            weights: Array::from_f32_slice(&weights, &[h * w, 4, 1]),
        }
    }
}

fn is_vision(key: &str) -> bool {
    key.strip_prefix("model.")
        .unwrap_or(key)
        .starts_with("vision_")
}

fn vision_index(key: &str) -> Option<usize> {
    key.strip_prefix("model.")
        .unwrap_or(key)
        .strip_prefix("vision_tower.layers.")?
        .split_once('.')?
        .0
        .parse()
        .ok()
}

fn open_vision(dir: &Path) -> Result<SafetensorsLayerStreamer, Exception> {
    SafetensorsLayerStreamer::open_indexed(dir, is_vision, vision_index)
        .map_err(|e| Exception::custom(e.to_string()))
}

fn promoted(key: &str, dtype: Dtype, rank: usize) -> bool {
    dtype == Dtype::Bfloat16
        && rank == 2
        && (key.contains("patch_embedder.")
            || key.contains("vision_adapter.")
            || key.ends_with("vision_projection.weight"))
}

impl Config {
    fn tokens(&self) -> GlimmerTokens {
        GlimmerTokens {
            image: self.image_token_id,
            video: self.video_token_id,
        }
    }

    fn read(dir: &Path) -> Result<Self, Exception> {
        let raw =
            std::fs::read(dir.join("config.json")).map_err(|e| Exception::custom(e.to_string()))?;
        let value: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| Exception::custom(e.to_string()))?;
        let tokens = GlimmerTokens::from_config(&value).ok_or_else(|| {
            Exception::custom("Glimmer images require vision_config and a u32 image_token_id")
        })?;
        let mut cfg: Config =
            serde_json::from_value(value).map_err(|e| Exception::custom(e.to_string()))?;
        cfg.video_token_id = tokens.video;
        let c = &cfg.vision_config;
        let h = c.hidden_size;
        let p = cfg.projector_hidden_size;
        let side = c.pos_emb_height;
        if !(1..=16384).contains(&h)
            || c.num_attention_heads <= 0
            || h % c.num_attention_heads != 0
            || (h / c.num_attention_heads) % 4 != 0
            || !(1..=256).contains(&side)
            || side != c.pos_emb_width
            || c.patch_size != 14
            || c.patch_temporal != 2
            || c.merge_size != 2
            || c.hidden_act != "gelu"
            || !matches!(cfg.projector_hidden_act.as_str(), "silu" | "gelu")
            || cfg.out_hidden_size != 4 * h
            || !(1..=256).contains(&c.num_hidden_layers)
            || c.layer_types.len() != c.num_hidden_layers
            || c.layer_types
                .iter()
                .any(|s| !matches!(s.as_str(), "full_attention" | "window_attention"))
            || c.intermediate_size <= 0
            || p <= 0
            || cfg.text_config.hidden_size <= 0
            || c.rope_parameters.rope_theta <= 0.
            || c.layer_norm_eps <= 0.
            || cfg.text_config.rms_norm_eps <= 0.
        {
            return Err(Exception::custom(
                "unsupported Glimmer vision configuration",
            ));
        }

        Ok(cfg)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VisionFootprint {
    pub resident: u64,
    pub streamed: u64,
}

impl VisionFootprint {
    fn estimate(
        cfg: &Config,
        reader: &SafetensorsLayerStreamer,
        largest: usize,
        total: usize,
    ) -> Result<Self, Exception> {
        let c = &cfg.vision_config;
        if !(1..=4096).contains(&largest)
            || largest > total
            || reader.num_layers() != c.num_hidden_layers
            || reader
                .layers()
                .iter()
                .enumerate()
                .any(|(i, l)| i != l.layer_idx)
        {
            return Err(Exception::custom(
                "invalid Glimmer vision layers or image token counts",
            ));
        }
        // Promoted matrices are twice as large in memory as their BF16 payloads.
        let extra = reader
            .fixed_tensors()
            .filter(|t| promoted(&t.name, t.dtype, t.shape.len()))
            .fold(0u64, |n, t| n.saturating_add(t.byte_len as u64));
        // Images run serially. Estimate F32 residual, attention projections,
        // rotary scratch and both MLP intermediates for the largest grid.
        let h = c.hidden_size as u64;
        let intermediate = c.intermediate_size as u64;
        let per_patch = (9 * h).max(3 * h + 2 * intermediate).max(2 * 1176 + 5 * h);
        let projector = 4 * h + 2 * cfg.projector_hidden_size as u64;
        let workspace = (largest as u64) * 4 * (4 * per_patch).max(projector);
        // Encoded rows and their concatenated copy can coexist.
        let features = (total as u64).saturating_mul(8 * cfg.text_config.hidden_size as u64);
        let fixed = extra.saturating_add(workspace).saturating_add(features);
        Ok(Self {
            resident: reader.stack_bytes(false).saturating_add(fixed),
            streamed: reader.stack_bytes(true).saturating_add(fixed),
        })
    }

    pub(crate) fn for_server(dir: &Path, context: usize) -> Result<Self, Exception> {
        let cfg = Config::read(dir)?;
        let reader = open_vision(dir)?;
        Self::estimate(&cfg, &reader, context.min(4096), context)
    }
}

impl GlimmerVision {
    /// Check tower geometry and placeholder IDs without opening weight shards.
    pub fn media_tokens(dir: &Path) -> Result<GlimmerTokens, Exception> {
        Ok(Config::read(dir)?.tokens())
    }

    /// Plan both stages from metadata before reading any vision blocks.
    /// The serial encoder releases its weights before decoder materialization.
    pub fn load_serial_with_budget(
        dir: &Path,
        budget: u64,
        context: usize,
        ids: &[u32],
        items: &[GlimmerMedia],
    ) -> Result<(crate::DynamicModel, GlimmerFeatures), Exception> {
        let cfg = Config::read(dir)?;
        GlimmerMedia::validate_prompt(items, cfg.tokens(), ids)?;
        if ids.len() >= context {
            return Err(Exception::custom(
                "Glimmer prompt leaves no room to generate",
            ));
        }
        let counts = items
            .iter()
            .flat_map(GlimmerMedia::batch_counts)
            .collect::<Vec<_>>();
        // Reserve F32 for both the normalized feature rows and merged input.
        let retained = counts
            .iter()
            .try_fold(ids.len() as u64, |n, &c| n.checked_add(c as u64))
            .and_then(|n| n.checked_mul(4 * cfg.text_config.hidden_size as u64))
            .ok_or_else(|| Exception::custom("Glimmer embedding size overflow"))?;
        let decoder_budget = budget.checked_sub(retained).ok_or_else(|| {
            Exception::custom("Glimmer media embeddings exceed the decoder budget")
        })?;
        let load =
            crate::DynamicModel::prepare_budgeted_decoder(dir, decoder_budget, context, 1, false)?;
        let features = Self::load_with_budget(dir, budget, &counts)?.encode_media(items)?;
        let (model, _) = load()?;
        Ok((model, features))
    }

    /// Select vision placement for a serial batch before opening weight payloads.
    /// Counts refer to merged tokens, one entry per encoder batch.
    pub fn load_with_budget(dir: &Path, budget: u64, counts: &[usize]) -> Result<Self, Exception> {
        let cfg = Config::read(dir)?;
        let reader = open_vision(dir)?;
        let total = counts
            .iter()
            .try_fold(0usize, |n, &v| if v == 0 { None } else { n.checked_add(v) })
            .ok_or_else(|| Exception::custom("invalid Glimmer image counts"))?;
        let size = VisionFootprint::estimate(
            &cfg,
            &reader,
            counts.iter().copied().max().unwrap_or(0),
            total,
        )?;
        let usable = budget - budget.div_ceil(5);
        let stream = size.resident > usable;
        if size.resident.min(size.streamed) > usable {
            return Err(Exception::custom(format!(
                "Glimmer vision needs at least {} bytes, usable {usable} bytes after headroom. Reduce image size or increase the budget",
                size.resident.min(size.streamed)
            )));
        }
        tracing::info!(
            stream_vision = stream,
            resident_bytes = size.resident,
            streamed_bytes = size.streamed,
            usable_bytes = usable,
            "Glimmer vision placement"
        );
        Self::load_inner(dir, stream.then_some(reader))
    }

    /// Use the encoder placement reserved by the server's decoder plan.
    pub fn load_for_decoder(
        dir: &Path,
        decoder: &super::muse_glimmer::MuseGlimmerForCausalLM,
    ) -> Result<Self, Exception> {
        if decoder.model.stream_vision {
            Self::load_streamed(dir)
        } else {
            Self::load(dir)
        }
    }

    /// Load just the vision tensors, including quantization sidecars.
    pub fn load(dir: &Path) -> Result<Self, Exception> {
        Self::load_inner(dir, None)
    }

    /// Keep the patch embedder and output adapter in memory and prefetch
    /// each vision block directly from the original checkpoint.
    pub fn load_streamed(dir: &Path) -> Result<Self, Exception> {
        Self::load_inner(dir, Some(open_vision(dir)?))
    }

    /// Completed vision block reads for a streamed encoder.
    pub fn stream_stats(&self) -> Option<crate::LayerStreamStats> {
        self.stream.as_ref().map(|s| s.reader.stats())
    }

    fn load_inner(dir: &Path, reader: Option<SafetensorsLayerStreamer>) -> Result<Self, Exception> {
        let cfg = Config::read(dir)?;
        let c = &cfg.vision_config;
        let h = c.hidden_size;
        let p = cfg.projector_hidden_size;
        let side = c.pos_emb_height;
        let norm = || nn::LayerNorm::with_affine(h, c.layer_norm_eps, true);
        let proj = || nn::Linear::new(h, h, true);
        let mut layers = Vec::new();
        for _ in 0..c.num_hidden_layers {
            layers.push(Block {
                norm1: norm(),
                norm2: norm(),
                attn: Attention {
                    q_proj: proj()?,
                    k_proj: proj()?,
                    v_proj: proj()?,
                    proj: proj()?,
                },
                mlp: Mlp {
                    fc1: nn::Linear::new(h, c.intermediate_size, true)?,
                    fc2: nn::Linear::new(c.intermediate_size, h, true)?,
                },
            });
        }
        let mut model = Self {
            stream: None,
            vision_tower: Tower {
                patch_embedder: Patch {
                    patch_embedding: nn::Linear::new(1176, h, false)?,
                    position_embedding_table: nn::Embedding::new(side * side, h)?,
                },
                ln_pre: norm(),
                layers,
                ln_post: norm(),
            },
            vision_adapter: Mlp {
                fc1: nn::Linear::new(4 * h, p, false)?,
                fc2: nn::Linear::new(p, p, false)?,
            },
            vision_projection: nn::Linear::new(p, cfg.text_config.hidden_size, false)?,
            cfg,
        };
        let policy = LoadPolicy::strict().keeping_quantized(true);
        let templates = if let Some(reader) = reader {
            model.stream = Some(DenseStream::prepare(
                dir,
                reader,
                &mut model.vision_tower.layers,
                0,
                &policy,
            )?);
            std::mem::take(&mut model.vision_tower.layers)
        } else {
            Vec::new()
        };
        let streaming = model.stream.is_some();
        let canonical = |k: &str| k.strip_prefix("model.").unwrap_or(k).to_owned();
        let aliases = crate::loader::packable_paths(&mut model)
            .iter()
            .map(|p| format!("model.{p}"))
            .collect::<Vec<_>>();
        load_prepared_filtered(
            &mut model,
            dir,
            &policy,
            &aliases,
            |k| is_vision(k) && (!streaming || vision_index(k).is_none()),
            |weights, packed| {
                packed.rename(canonical)?;
                let mut mapped = std::collections::HashMap::new();
                for (key, t) in weights {
                    // Avoid the dense BF16 linear path rounding both the
                    // patch input and the final projection a second time.
                    // Packed weights and sidecars stay in their file format.
                    let t = if promoted(&key, t.dtype(), t.ndim() as usize) {
                        t.as_type::<f32>()
                    } else {
                        t
                    };
                    if mapped.insert(canonical(&key), t).is_some() {
                        return Err(crate::loader::LoadError::SafeTensors(format!(
                            "duplicate Glimmer tensor {key}"
                        )));
                    }
                }
                Ok(mapped)
            },
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        model.vision_tower.layers.extend(templates);
        // The released affine checkpoint mixes F16 scales with BF16
        // biases and norms. Preserve the promoted residual precision through
        // the quantized matmuls, especially the high-range MLP projections.
        model.visit_linears_mut("", &mut |_, linear| {
            if let Some(q) = &mut linear.quant
                && q.params.mode == pmetal_runtime::QuantizedMode::Affine
                && q.codebook.is_none()
            {
                q.dtype = Dtype::Float32;
            }
        });
        Ok(model)
    }
    /// Checkpoint token replaced by each merged patch.
    pub fn image_token_id(&self) -> u32 {
        self.cfg.image_token_id
    }
    /// Encode items in prompt order. Equal-sized temporal groups share each
    /// layer read, with a separate attention batch for each pair.
    pub fn encode_media(&self, items: &[GlimmerMedia]) -> Result<GlimmerFeatures, Exception> {
        if items.is_empty() {
            return Err(Exception::custom("missing Glimmer media"));
        }
        let tokens = self.cfg.tokens();
        if items.iter().any(GlimmerMedia::is_video) {
            tokens.require_video().map_err(Exception::custom)?;
        }
        let mut rows = Vec::new();
        let mut expected = Vec::new();
        for item in items {
            let id = if item.is_video() {
                tokens.video.expect("validated above")
            } else {
                tokens.image
            };
            for first in (0..item.groups()).step_by(item.batch_size()) {
                let (patches, h, w, batch) = item.patch_batch(first)?;
                let encoded = self.encode_batch(&patches, h, w, batch)?;
                expected.extend(std::iter::repeat_n(
                    id,
                    batch as usize * item.tokens_per_group(),
                ));
                rows.push(encoded);
            }
        }
        Ok(GlimmerFeatures {
            rows: ops::concatenate_owned_axis(&rows, 0),
            expected,
            image: tokens.image,
            video: tokens.video,
        })
    }

    /// Encode one still image independently so attention cannot cross images.
    pub fn encode(&self, img: &GlimmerImage) -> Result<Array, Exception> {
        self.encode_batch(&img.patches, img.height, img.width, 1)
    }

    fn encode_batch(
        &self,
        patches: &Array,
        h: i32,
        w: i32,
        batch: i32,
    ) -> Result<Array, Exception> {
        if h <= 0
            || w <= 0
            || h % 2 != 0
            || w % 2 != 0
            || batch <= 0
            || h.saturating_mul(w).saturating_mul(batch) > 16384
            || patches.shape() != [batch * h * w, 1176]
        {
            return Err(Exception::custom("invalid Glimmer patch grid"));
        }
        let c = &self.cfg.vision_config;
        let layout = Layout::new(c, h, w);
        let t = &self.vision_tower;
        let patch = &t.patch_embedder;
        let x = patch
            .patch_embedding
            .forward(patches)
            .reshape(&[batch, h * w, c.hidden_size]);
        let pos = patch.position_embedding_table.forward(&layout.indices);
        let pos = ops::sum_axis(&pos.multiply(&layout.weights), 1, false).as_dtype(x.dtype_raw());
        let mut x = ops::take_axis(&t.ln_pre.forward(&x.add(&pos)), &layout.order, 1)
            .reshape(&[batch * h * w, c.hidden_size]);
        let n = h * w;
        let d = c.hidden_size / c.num_attention_heads;
        let full = [n];
        let forward = |b: &Block, i: usize, x: &Array| {
            let kind = &c.layer_types[i];
            let z = b.norm1.forward(x);
            let heads = |p: &nn::Linear, rope: bool| {
                let a = p.forward(&z).reshape(&[batch, n, c.num_attention_heads, d]);
                let a = if rope {
                    rotate(&a, &layout.cos, &layout.sin)
                } else {
                    a
                };
                a.transpose_axes(&[0, 2, 1, 3])
            };
            let q = heads(&b.attn.q_proj, true);
            let k = heads(&b.attn.k_proj, true);
            let v = heads(&b.attn.v_proj, false);
            let segments = if kind == "window_attention" {
                layout.windows.as_slice()
            } else {
                &full
            };
            let mut start = 0;
            let mut out = Vec::new();
            for &len in segments {
                let cut = |a: &Array| ops::slice_axis(a, 2, start, start + len);
                out.push(cut(&q).sdpa_with_mask(
                    &cut(&k),
                    &cut(&v),
                    (d as f32).sqrt().recip(),
                    None,
                ));
                start += len;
            }
            let y = ops::concatenate_owned_axis(&out, 2)
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[batch * n, c.hidden_size]);
            let x = x.add(&b.attn.proj.forward(&y));
            x.add(
                &b.mlp
                    .fc2
                    .forward(&gelu_erf(&b.mlp.fc1.forward(&b.norm2.forward(&x)))),
            )
        };
        if let Some(stream) = &self.stream {
            x = stream
                .prefetch(&t.layers)?
                .run(x, None, None, |b, i, x, _| Ok(forward(b, i, x)))?;
        } else {
            for (i, b) in t.layers.iter().enumerate() {
                x = forward(b, i, &x);
            }
        }
        let x = t
            .ln_post
            .forward(&ops::take_axis(
                &x.reshape(&[batch, n, c.hidden_size]),
                &layout.reverse,
                1,
            ))
            .reshape(&[batch * h / 2, 2, w / 2, 2, c.hidden_size])
            .transpose_axes(&[0, 2, 4, 1, 3])
            .reshape(&[batch * n / 4, 4 * c.hidden_size]);
        let a = &self.vision_adapter;
        let act: fn(&Array) -> Array = if self.cfg.projector_hidden_act == "gelu" {
            gelu_erf
        } else {
            nn::silu
        };
        let y = act(&a.fc2.forward(&act(&a.fc1.forward(&x))));
        let result = self
            .vision_projection
            .forward(&y)
            .rms_norm(None, self.cfg.text_config.rms_norm_eps);
        // A sum propagates NaNs even when an extrema kernel skips them.
        if !ops::sum_all(&result.as_type::<f32>().abs())
            .item_f32()
            .is_finite()
        {
            return Err(Exception::custom("non-finite Glimmer image features"));
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires PMETAL_GLIMMER_CHECKPOINT"]
    fn packed_vision_features() {
        let dir = std::path::PathBuf::from(std::env::var_os("PMETAL_GLIMMER_CHECKPOINT").unwrap());
        let vision = GlimmerVision::load(&dir).unwrap();
        let streamed = GlimmerVision::load_with_budget(&dir, 1 << 30, &[1, 16, 81]).unwrap();
        assert_eq!(streamed.stream_stats().unwrap().layers_read, 0);
        let icons = Path::new(env!("CARGO_MANIFEST_DIR")).join("../pmetal-gui/src-tauri/icons");
        for name in ["32x32.png", "128x128.png", "128x128@2x.png"] {
            let img = GlimmerImage::load(&icons.join(name), 4096).unwrap();
            let feats = vision.encode(&img).unwrap();
            let other = streamed.encode(&img).unwrap();
            let err = feats.subtract(&other).abs().max(None).item_f32();
            assert!(err < 1e-5, "streamed image error {err}");
            assert_eq!(feats.dim(0) as usize, img.num_tokens());
            let max = feats.as_type::<f32>().abs().max(None).item_f32();
            assert!(max.is_finite() && max > 0.);
            if name == "128x128.png"
                && let Ok(path) = std::env::var("PMETAL_GLIMMER_REFERENCE")
            {
                let reference = Array::load_safetensors(&path, "ref").unwrap();
                assert_eq!(reference.shape(), feats.shape());
                let diff = feats.subtract(&reference);
                let rmse =
                    (ops::sum_all(&diff.multiply(&diff)).item_f32() / diff.size() as f32).sqrt();
                eprintln!("projected feature RMSE {rmse}");
                assert!(rmse < 0.01);
            }
            eprintln!("{name} {:?} max {max}", feats.shape());
        }
        assert_eq!(
            streamed.stream_stats().unwrap().layers_read,
            3 * vision.cfg.vision_config.num_hidden_layers as u64
        );
    }

    #[test]
    fn image_placement_accounts_for_scratch_and_rejects_bad_counts() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glimmer-vision");
        let cfg = Config::read(&dir).unwrap();
        let reader = open_vision(&dir).unwrap();
        let one = VisionFootprint::estimate(&cfg, &reader, 12, 12).unwrap();
        let pair = VisionFootprint::estimate(&cfg, &reader, 12, 24).unwrap();
        assert_eq!(pair.resident - one.resident, 12 * 32 * 8);
        assert!(
            VisionFootprint::estimate(&cfg, &reader, 24, 24)
                .unwrap()
                .resident
                > pair.resident
        );
        assert!(
            one.streamed > one.resident,
            "tiny blocks should cost less than two aligned slabs"
        );
        let v = GlimmerVision::load_with_budget(&dir, 1 << 20, &[12]).unwrap();
        assert!(v.stream_stats().is_none());
        for counts in [&[][..], &[0], &[12, 0], &[4097], &[usize::MAX, 1]] {
            assert!(GlimmerVision::load_with_budget(&dir, u64::MAX, counts).is_err());
        }
        assert!(GlimmerVision::load_with_budget(&dir, 1, &[12]).is_err());
    }

    #[test]
    fn glimmer_batch_boundary_preserves_mixed_order_and_stream_reads() {
        use pmetal_data::glimmer_image::{GlimmerFrame, GlimmerVideoProcessor};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glimmer-vision");
        let frames = (0..34)
            .map(|i| {
                GlimmerFrame::Pixels(image::RgbImage::from_fn(448, 448, |x, y| {
                    image::Rgb([
                        (x + i * 7) as u8,
                        (y + i * 13) as u8,
                        (x + y + i * 29) as u8,
                    ])
                }))
            })
            .collect();
        let clip = GlimmerVideoProcessor::load(&dir)
            .unwrap()
            .sample(frames, Some(2.))
            .unwrap();
        assert_eq!(clip.batch_counts().collect::<Vec<_>>(), [4096, 256]);
        let still =
            GlimmerMedia::image(GlimmerFrame::Pixels(image::RgbImage::new(28, 28))).unwrap();
        let reference = GlimmerVision::load(&dir).unwrap();
        let pairs = (0..17)
            .map(|i| reference.encode(&clip.group(i).unwrap()).unwrap())
            .collect::<Vec<_>>();
        let single = reference.encode(&still.group(0).unwrap()).unwrap();
        let mut items = [still, clip];
        let vision = GlimmerVision::load_streamed(&dir).unwrap();
        for reverse in [false, true] {
            if reverse {
                items.reverse();
            }
            let before = vision.stream_stats().unwrap().layers_read;
            let out = vision.encode_media(&items).unwrap();
            assert_eq!(vision.stream_stats().unwrap().layers_read - before, 6);
            let mut expected = vec![31; 4353];
            expected[if reverse { 4352 } else { 0 }] = 30;
            assert_eq!(out.expected, expected);
            let tokens = vision.cfg.tokens();
            GlimmerMedia::validate_prompt(&items, tokens, &expected).unwrap();
            expected.reverse();
            assert!(GlimmerMedia::validate_prompt(&items, tokens, &expected).is_err());
            let mut ordered = pairs.clone();
            ordered.insert(if reverse { 17 } else { 0 }, single.clone());
            let diff = out
                .rows
                .subtract(&ops::concatenate_owned_axis(&ordered, 0))
                .abs()
                .max(None)
                .item_f32();
            assert!(diff < 2e-5, "mixed feature error {diff}");
        }
    }

    #[test]
    fn temporal_groups_match_transformers_and_independent_pairs() {
        use pmetal_data::glimmer_image::{GlimmerFrame, GlimmerVideoProcessor};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glimmer-vision");
        let frames = (0..4)
            .map(|f| {
                GlimmerFrame::Pixels(
                    image::RgbImage::from_raw(
                        106,
                        76,
                        (0..106 * 76 * 3).map(|i| (i * 37 + 61 * f) as u8).collect(),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let clip = GlimmerVideoProcessor::load(&dir)
            .unwrap()
            .sample(frames, Some(2.))
            .unwrap();
        assert_eq!(clip.batch_counts().collect::<Vec<_>>(), vec![24]);
        let vision = GlimmerVision::load_streamed(&dir).unwrap();
        let out = vision.encode_media(std::slice::from_ref(&clip)).unwrap();
        assert_eq!(vision.stream_stats().unwrap().layers_read, 2);
        assert_eq!(out.expected, vec![31; 24]);
        let reference =
            Array::load_safetensors(dir.join("reference.safetensors").to_str().unwrap(), "video")
                .unwrap();
        let diff = out.rows.subtract(&reference).abs().max(None).item_f32();
        assert!(diff < 2e-5, "video feature error {diff}");
        for i in 0..2 {
            let one = vision.encode(&clip.group(i).unwrap()).unwrap();
            let actual = ops::slice_axis(&out.rows, 0, 12 * i as i32, 12 * (i + 1) as i32);
            assert!(one.subtract(&actual).abs().max(None).item_f32() < 2e-5);
        }
    }

    #[test]
    fn reference_encoder() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glimmer-vision");
        let v = GlimmerVision::load(&dir).unwrap();
        let file = dir.join("reference.safetensors");
        let read = |name| Array::load_safetensors(file.to_str().unwrap(), name).unwrap();
        let rgb =
            image::RgbImage::from_raw(106, 76, (0..106 * 76 * 3).map(|i| (i * 37) as u8).collect())
                .unwrap();
        let mut image = GlimmerImage::from_rgb(&rgb, 4096).unwrap();
        assert_eq!((image.height, image.width, image.num_tokens()), (6, 8, 12));
        let pixels = image
            .patches
            .subtract(&read("input"))
            .abs()
            .max(None)
            .item_f32();
        assert!(pixels < 2e-7, "patch error {pixels}");
        let out = v.encode(&image).unwrap();
        assert_eq!(out.shape(), [12, 32]);
        let streamed = GlimmerVision::load_streamed(&dir).unwrap();
        let other = streamed.encode(&image).unwrap();
        assert_eq!(streamed.stream_stats().unwrap().layers_read, 2);
        assert!(other.subtract(&out).abs().max(None).item_f32() < 1e-6);
        let err = out.subtract(&read("output")).abs().max(None).item_f32();
        assert!(err < 2e-5, "maximum error {err}");
        image.height = 3;
        assert!(v.encode(&image).is_err());
    }
}
