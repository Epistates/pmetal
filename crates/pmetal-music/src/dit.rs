//! Bidirectional GDN Streaming Diffusion Transformer (DiT) for ACE-Music.
//!
//! Architecture of `dit/`:
//! - Two 24-layer causal Qwen3.5 text encoders (`prompt_encoder`, `lyrics_encoder`,
//!   `hidden_size = 1024`), loaded either on demand or kept resident, optionally
//!   quantized to 4-bit or 8-bit MLX affine weights, with an 8-entry LRU cache.
//! - One 24-layer bidirectional Qwen3.5 backbone (`model.transformer`,
//!   `hidden_size = 2048`), alternating forward GDN scans on even layers and
//!   reverse GDN scans on odd layers (`index % 2 == 1`), full bidirectional
//!   attention on `layers.3, 7, 11, 15, 19, 23`, and learned 16-slot refiner
//!   cross-reads on `layers.18..=23`.
//! - Patch-1 flow-matching conditioning (`target_proj`, `src_proj`, `mask_embed`,
//!   5-frame landmark `time_embed`, `proj_in`, `ace_music_token_embed`,
//!   `ace_music_token_proj`, `t_embed` sinusoidal MLP, `proj_out`, `flow_head`).
//! - Flow ODE integration (`midpoint`, `ab3`, `euler`) with shifted time grids
//!   and optional APG/CFG classifier-free guidance.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pmetal_models::architectures::qwen3_next::{
    Qwen3NextConfig, Qwen3NextDecoderLayer, Qwen3NextModel, Qwen3NextSanitizeOptions,
    sanitize_weights,
};
use pmetal_runtime::QuantizedMode;
use pmetal_runtime::compat::{
    Array, Dtype, ModuleParametersExt, VisitLinears, fast, nn, ops, random,
};
use pmetal_runtime::native_weight::QuantParams;
use tokenizers::Tokenizer;

use crate::config::{DitConfig, DitSamplerKind, MusicPrecision};
use crate::contract::{DitCondition, format_condition};
use crate::error::{MusicError, Result};

const MAX_PROMPT_TOKENS: usize = 512;
const MAX_LYRIC_TOKENS: usize = 2048;
const TEXT_CACHE_CAP: usize = 8;
const NUM_BACKBONE_LAYERS: usize = 24;
const REFINER_START_LAYER: usize = 18;

/// Statistics reported for a single DiT window or full-song generation.
#[derive(Debug, Clone)]
pub struct DitStepStats {
    /// Output latent frames (`frames`).
    pub frames: usize,
    /// Padded frame count fed to the backbone (`frames` or `frames + 1` or `768`).
    pub model_frames: usize,
    /// Requested ODE step budget.
    pub steps: usize,
    /// Number of network velocity evaluations performed.
    pub nfe: usize,
    /// ODE sampler used.
    pub sampler: DitSamplerKind,
    /// Whether both prompt and lyrics text encodings hit the LRU cache.
    pub condition_cache_hit: bool,
    /// Time spent tokenizing and encoding conditions in seconds.
    pub condition_seconds: f64,
    /// Total DiT generation time in seconds.
    pub seconds: f64,
}

/// Optional refiner constants on DiT layers `18..=23`.
struct LayerRefiner {
    key: Array,   // [16, 2048]
    value: Array, // [16, 2048]
    scale: f32,   // scalar f32
}

struct TextLru {
    entries: HashMap<String, Array>,
    order: VecDeque<String>,
}

impl TextLru {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &str) -> Option<Array> {
        let val = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key.to_string());
        }
        Some(val)
    }

    fn insert(&mut self, key: String, val: Array) {
        if let Some(pos) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos);
        }
        if self.entries.len() >= TEXT_CACHE_CAP && !self.entries.contains_key(&key) {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
    }
}

struct TextEncoder {
    prefix: String,
    config: Qwen3NextConfig,
    quant: Option<QuantParams>,
    model: Option<Qwen3NextModel>,
}

impl TextEncoder {
    fn ensure_loaded(
        &mut self,
        weights_path: &Path,
        keys: &[String],
    ) -> Result<&mut Qwen3NextModel> {
        if self.model.is_none() {
            let loaded =
                load_text_encoder(&self.prefix, &self.config, weights_path, keys, self.quant)?;
            self.model = Some(loaded);
        }
        Ok(self.model.as_mut().expect("loaded above"))
    }

    fn unload(&mut self) {
        self.model = None;
    }
}

/// Timestep sinusoidal embedding (`256 -> 2048 -> SiLU -> 2048`).
struct TimestepEmbedding {
    freqs: Array, // [128] f32
    fc1: nn::Linear,
    fc2: nn::Linear,
}

impl TimestepEmbedding {
    fn new(hidden: i32, w0: Array, b0: Array, w2: Array, b2: Array) -> Result<Self> {
        let half = 128i32;
        let max_period = 10_000.0f32;
        let freqs_vec: Vec<f32> = (0..half)
            .map(|i| (-max_period.ln() * (i as f32) / (half as f32)).exp())
            .collect();
        let freqs = Array::from_f32_slice(&freqs_vec, &[half]);
        let fc1 = linear_from_tensors(w0, Some(b0));
        let fc2 = linear_from_tensors(w2, Some(b2));
        debug_assert_eq!(fc2.weight.value.dim(0), hidden);
        Ok(Self { freqs, fc1, fc2 })
    }

    fn forward(&self, t: f32) -> Array {
        let args = self.freqs.multiply(&Array::from_f32(t)).reshape(&[1, 128]);
        let cos = ops::cos(&args);
        let sin = ops::sin(&args);
        let emb = ops::concatenate_axis(&[&cos, &sin], -1);
        let target_dtype = self.fc1.weight.value.dtype();
        let emb = if emb.dtype() != target_dtype {
            emb.as_dtype(target_dtype.as_i32())
        } else {
            emb
        };
        let h = nn::silu(&self.fc1.forward(&emb));
        self.fc2.forward(&h)
    }
}

struct BackboneTower {
    layers: Vec<Qwen3NextDecoderLayer>,
    refiners: Vec<Option<LayerRefiner>>,
    final_norm: nn::RmsNorm,
}

impl BackboneTower {
    fn forward(&mut self, hidden: &Array, audio_start: i32) -> Result<Array> {
        self.forward_masked(hidden, audio_start, None, None)
    }

    fn forward_masked(
        &mut self,
        hidden: &Array,
        audio_start: i32,
        gdn_mask: Option<&Array>,
        attn_mask: Option<&Array>,
    ) -> Result<Array> {
        let b = hidden.dim(0);
        let total_len = hidden.dim(1);
        let positions = Array::from_iter(0..total_len, &[total_len]);
        let rev_idx = Array::from_iter((0..total_len).rev(), &[total_len]);
        let rev_gdn_mask = gdn_mask.map(|m| m.take_axis(&rev_idx, 1));

        let mut h = hidden.clone();
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let normed = layer.input_layernorm.forward(&h);
            let refiner = self.refiners.get(idx).and_then(Option::as_ref);
            let is_reverse = layer.is_linear && (idx % 2 == 1);

            let (mixed, query_bthd) = if layer.is_linear {
                let gdn = layer
                    .linear_attn
                    .as_mut()
                    .ok_or_else(|| MusicError::DiT(format!("layer {idx} missing linear_attn")))?;
                if is_reverse {
                    let rev_normed = normed.take_axis(&rev_idx, 1);
                    let (m_rev, q_rev) =
                        gdn.forward_with_query(&rev_normed, rev_gdn_mask.as_ref(), None)?;
                    (m_rev.take_axis(&rev_idx, 1), q_rev.take_axis(&rev_idx, 1))
                } else {
                    gdn.forward_with_query(&normed, gdn_mask, None)?
                }
            } else {
                let attn = layer
                    .self_attn
                    .as_mut()
                    .ok_or_else(|| MusicError::DiT(format!("layer {idx} missing self_attn")))?;
                attn.forward_with_query(&normed, attn_mask, Some(&positions), attn_mask.is_none())?
            };

            let mixed_refined = if let Some(refiner) = refiner {
                let audio_len = total_len - audio_start;
                let n_heads = query_bthd.dim(2);
                let head_dim = query_bthd.dim(3);
                let hidden_dim = n_heads * head_dim;

                let q_audio = query_bthd
                    .slice(&[0, audio_start, 0, 0], &[b, total_len, n_heads, head_dim])
                    .transpose_axes(&[0, 2, 1, 3]); // [B, heads, audio_len, head_dim]

                let n_slots = refiner.key.dim(0);
                let keys = refiner
                    .key
                    .reshape(&[n_slots, n_heads, head_dim])
                    .transpose_axes(&[1, 0, 2])
                    .reshape(&[1, n_heads, n_slots, head_dim]);
                let values = refiner
                    .value
                    .reshape(&[n_slots, n_heads, head_dim])
                    .transpose_axes(&[1, 0, 2])
                    .reshape(&[1, n_heads, n_slots, head_dim]);
                let keys = ops::broadcast_to(&keys, &[b, n_heads, n_slots, head_dim]);
                let values = ops::broadcast_to(&values, &[b, n_heads, n_slots, head_dim]);

                let attended = fast::scaled_dot_product_attention(
                    &q_audio,
                    &keys,
                    &values,
                    (head_dim as f32).powf(-0.5),
                    "",
                );
                let update = attended
                    .transpose_axes(&[0, 2, 1, 3])
                    .reshape(&[b, audio_len, hidden_dim])
                    .multiply(&Array::from_f32(refiner.scale))
                    .as_dtype(mixed.dtype().as_i32());

                let prefix_mixed = mixed.slice(&[0, 0, 0], &[b, audio_start, hidden_dim]);
                let audio_mixed = mixed
                    .slice(&[0, audio_start, 0], &[b, total_len, hidden_dim])
                    .add(&update);
                ops::concatenate_axis(&[&prefix_mixed, &audio_mixed], 1)
            } else {
                mixed
            };

            let residual = h.add(&mixed_refined);
            let post_norm = layer.post_attention_layernorm.forward(&residual);
            let mlp_out = layer.mlp.forward(&post_norm)?;
            h = residual.add(&mlp_out);
        }
        Ok(self.final_norm.forward(&h))
    }
}

/// Complete ACE-Music Bidirectional GDN Diffusion Transformer.
pub struct AceMusicDit {
    config: DitConfig,
    weights_path: PathBuf,
    safekeys: Vec<String>,
    on_demand_text_encoders: bool,
    tokenizer: Tokenizer,
    prompt_encoder: TextEncoder,
    lyrics_encoder: TextEncoder,
    prompt_cache: TextLru,
    lyric_cache: TextLru,
    backbone: BackboneTower,
    target_proj: nn::Linear,
    src_proj: nn::Linear,
    proj_in_weight_t: Array, // [8192, 2048] (transposed once on load)
    proj_in_bias: Array,     // [2048]
    proj_out_weight: Array,  // [2048, 2048] (ConvTranspose1d weight[:,:,0], applied as x @ W)
    proj_out_bias: Array,    // [2048]
    prompt_proj: nn::Linear,
    lyric_proj: nn::Linear,
    flow_head: nn::Linear,
    t_embed: TimestepEmbedding,
    mask_embed: Array,             // [2, 2048]
    time_embed: Array,             // [4096, 2048]
    ace_music_token_embed: Array,  // [32768, 512]
    ace_music_token_proj_t: Array, // [512, 2048]
    vocal_null_token: Array,       // [1, 1, 2048]
    prompt_null_emb: Array,        // [1, 1, 1024]
    lyrics_null_emb: Array,        // [1, 1, 1024]
    silence_latents: Array,        // [10000, 128] f32
}

impl AceMusicDit {
    /// Load `dit/` (`config.json`, `tokenizer/`, `weights.safetensors`).
    pub fn load(
        dit_dir: &Path,
        precision: MusicPrecision,
        on_demand_text_encoders: bool,
    ) -> Result<Self> {
        let config = DitConfig::from_file(&dit_dir.join("config.json"))?;
        if config.patch_size != 1 {
            return Err(MusicError::DiT(format!(
                "ACE-Music Flash requires patch_size=1, got {}",
                config.patch_size
            )));
        }

        let tokenizer_path = dit_dir.join("tokenizer").join("tokenizer.json");
        let tokenizer = tokenizers::from_file(&tokenizer_path).map_err(|e| {
            MusicError::Tokenizer(format!("load {}: {e}", tokenizer_path.display()))
        })?;

        let weights_path = dit_dir.join("weights.safetensors");
        let safekeys = read_safetensors_keys(&weights_path)?;

        let text_quant = (precision != MusicPrecision::Bf16).then(|| QuantParams {
            bits: precision.bits(),
            group_size: 64,
            mode: QuantizedMode::Affine,
        });

        // Load only non-text-encoder weights initially when on-demand encoders are enabled,
        // avoiding double-materializing 2.8 GB of text encoders when they will run once.
        let non_encoder_keys: Vec<String> = safekeys
            .iter()
            .filter(|k| !k.starts_with("prompt_encoder.") && !k.starts_with("lyrics_encoder."))
            .cloned()
            .collect();
        let mut weights = load_safetensors_subset(&weights_path, &non_encoder_keys)?;

        let backbone = build_backbone_tower(&config.tower, &mut weights)?;

        let take = |map: &mut HashMap<String, Array>, name: &str| -> Result<Array> {
            map.remove(name)
                .ok_or_else(|| MusicError::DiT(format!("missing tensor `{name}` in dit weights")))
        };

        let target_proj = linear_from_tensors(
            take(&mut weights, "model.target_proj.weight")?,
            Some(take(&mut weights, "model.target_proj.bias")?),
        );
        let src_proj = linear_from_tensors(
            take(&mut weights, "model.src_proj.weight")?,
            Some(take(&mut weights, "model.src_proj.bias")?),
        );

        let proj_in_w = take(&mut weights, "model.proj_in.weight")?;
        if proj_in_w.ndim() != 3 || proj_in_w.dim(2) != 1 {
            return Err(MusicError::DiT(format!(
                "unexpected model.proj_in.weight shape {:?}",
                proj_in_w.shape()
            )));
        }
        let proj_in_weight_t = proj_in_w
            .reshape(&[proj_in_w.dim(0), proj_in_w.dim(1)])
            .transpose_axes(&[1, 0]);
        let proj_in_bias = take(&mut weights, "model.proj_in.bias")?;

        let proj_out_w = take(&mut weights, "model.proj_out.weight")?;
        if proj_out_w.ndim() != 3 || proj_out_w.dim(2) != 1 {
            return Err(MusicError::DiT(format!(
                "unexpected model.proj_out.weight shape {:?}",
                proj_out_w.shape()
            )));
        }
        // `proj_out` is stored as ConvTranspose1d [in=2048, out=2048, 1], so matrix
        // multiply uses `x @ proj_out_w[:,:,0]` directly without transposing.
        let proj_out_weight = proj_out_w.reshape(&[proj_out_w.dim(0), proj_out_w.dim(1)]);
        let proj_out_bias = take(&mut weights, "model.proj_out.bias")?;

        let prompt_proj = linear_from_tensors(
            take(&mut weights, "model.prompt_proj.weight")?,
            Some(take(&mut weights, "model.prompt_proj.bias")?),
        );
        let lyric_proj = linear_from_tensors(
            take(&mut weights, "model.lyric_proj.weight")?,
            Some(take(&mut weights, "model.lyric_proj.bias")?),
        );
        let flow_head = linear_from_tensors(
            take(&mut weights, "model.flow_head.weight")?,
            Some(take(&mut weights, "model.flow_head.bias")?),
        );
        let t_embed = TimestepEmbedding::new(
            config.tower.hidden_size,
            take(&mut weights, "model.t_embed.mlp.0.weight")?,
            take(&mut weights, "model.t_embed.mlp.0.bias")?,
            take(&mut weights, "model.t_embed.mlp.2.weight")?,
            take(&mut weights, "model.t_embed.mlp.2.bias")?,
        )?;

        let mask_embed = take(&mut weights, "model.embeddings.mask_embed.weight")?;
        let time_embed = take(&mut weights, "model.embeddings.time_embed.weight")?;
        let ace_music_token_embed = take(
            &mut weights,
            "model.embeddings.ace_music_token_embed.weight",
        )?;
        let ace_music_token_proj_t =
            take(&mut weights, "model.embeddings.ace_music_token_proj.weight")?
                .transpose_axes(&[1, 0]);
        let vocal_null_token = take(&mut weights, "model.vocal_ref_encoder.null_token")?;
        let prompt_null_emb = take(&mut weights, "prompt_null_emb")?.reshape(&[1, 1, -1]);
        let lyrics_null_emb = take(&mut weights, "lyrics_null_emb")?.reshape(&[1, 1, -1]);
        let silence_raw = take(&mut weights, "silence_latents")?;
        let silence_latents = if silence_raw.ndim() == 3 {
            silence_raw.squeeze_axes(&[0])
        } else {
            silence_raw
        }
        .as_dtype(Dtype::Float32.as_i32());

        let mut prompt_encoder = TextEncoder {
            prefix: "prompt_encoder".to_string(),
            config: config.text_tower.clone(),
            quant: text_quant,
            model: None,
        };
        let mut lyrics_encoder = TextEncoder {
            prefix: "lyrics_encoder".to_string(),
            config: config.text_tower.clone(),
            quant: text_quant,
            model: None,
        };
        if !on_demand_text_encoders {
            prompt_encoder.ensure_loaded(&weights_path, &safekeys)?;
            lyrics_encoder.ensure_loaded(&weights_path, &safekeys)?;
        }

        Ok(Self {
            config,
            weights_path,
            safekeys,
            on_demand_text_encoders,
            tokenizer,
            prompt_encoder,
            lyrics_encoder,
            prompt_cache: TextLru::new(),
            lyric_cache: TextLru::new(),
            backbone,
            target_proj,
            src_proj,
            proj_in_weight_t,
            proj_in_bias,
            proj_out_weight,
            proj_out_bias,
            prompt_proj,
            lyric_proj,
            flow_head,
            t_embed,
            mask_embed,
            time_embed,
            ace_music_token_embed,
            ace_music_token_proj_t,
            vocal_null_token,
            prompt_null_emb,
            lyrics_null_emb,
            silence_latents,
        })
    }

    /// Tokenizer and DiT configuration accessor.
    pub fn config(&self) -> &DitConfig {
        &self.config
    }

    /// Encode `(caption, lyrics)` conditions via the LRU cache or text towers.
    /// Returns `(prompt_hidden [1, Tp, 1024], lyric_hidden [1, Tl, 1024], cache_hit)`.
    pub fn encode_conditions(&mut self, condition: &DitCondition) -> Result<(Array, Array, bool)> {
        let (prompt_text, lyric_text) = format_condition(condition);

        let (prompt_h, p_hit) = if let Some(cached) = self.prompt_cache.get(&prompt_text) {
            (cached, true)
        } else {
            let ids = encode_truncated(&self.tokenizer, &prompt_text, MAX_PROMPT_TOKENS)?;
            let ids_arr = Array::from_slice(&ids, &[1, ids.len() as i32]);
            let model = self
                .prompt_encoder
                .ensure_loaded(&self.weights_path, &self.safekeys)?;
            let encoded = model.forward(&ids_arr, None)?;
            encoded.eval();
            if self.on_demand_text_encoders {
                self.prompt_encoder.unload();
            }
            self.prompt_cache.insert(prompt_text, encoded.clone());
            (encoded, false)
        };

        let (lyric_h, l_hit) = if let Some(cached) = self.lyric_cache.get(&lyric_text) {
            (cached, true)
        } else {
            let ids = encode_truncated(&self.tokenizer, &lyric_text, MAX_LYRIC_TOKENS)?;
            let ids_arr = Array::from_slice(&ids, &[1, ids.len() as i32]);
            let model = self
                .lyrics_encoder
                .ensure_loaded(&self.weights_path, &self.safekeys)?;
            let encoded = model.forward(&ids_arr, None)?;
            encoded.eval();
            if self.on_demand_text_encoders {
                self.lyrics_encoder.unload();
            }
            self.lyric_cache.insert(lyric_text, encoded.clone());
            (encoded, false)
        };

        Ok((prompt_h, lyric_h, p_hit && l_hit))
    }

    /// Generate 25 Hz stereo-latent frames `[frames, 128]` for one window or full song.
    ///
    /// - `music_tokens`: semantic token IDs (`0..32768`), one per 25 Hz frame.
    /// - `reference`: `[ref_len, 128]` clean overlap prefix from the previous window
    ///   (may be `[0, 128]` for the initial window).
    /// - `redo`: trailing frames of `reference` to linearly crossfade with newly
    ///   synthesized latents (`0 <= redo <= ref_len < frames`).
    #[expect(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        music_tokens: &[i32],
        condition: &DitCondition,
        reference: &Array,
        seed: u64,
        redo: usize,
        sampler: DitSamplerKind,
        steps: Option<usize>,
        cfg_scale: f32,
        full_context: bool,
        fixed_window: bool,
    ) -> Result<(Array, DitStepStats)> {
        let started = Instant::now();
        let frames = music_tokens.len();
        if frames == 0 {
            return Err(MusicError::InvalidRequest(
                "DiT requires at least one music token frame".into(),
            ));
        }
        if !full_context && frames > crate::timeline::WINDOW_FRAMES {
            return Err(MusicError::InvalidRequest(format!(
                "streaming DiT window exceeds {} frames (got {frames})",
                crate::timeline::WINDOW_FRAMES
            )));
        }
        let ref_len = reference.dim(0).max(0) as usize;
        if reference.ndim() != 2 || reference.dim(1) != 128 || redo > ref_len || ref_len >= frames {
            return Err(MusicError::InvalidRequest(format!(
                "invalid DiT reference shape {:?} or redo={redo} for frames={frames}",
                reference.shape()
            )));
        }

        let cond_start = Instant::now();
        let (prompt_h, lyric_h, condition_cache_hit) = self.encode_conditions(condition)?;
        let condition_seconds = cond_start.elapsed().as_secs_f64();

        let padded = if full_context {
            frames + (frames % 2)
        } else if fixed_window {
            crate::timeline::WINDOW_FRAMES
        } else {
            frames
        };

        let source = self.silence_slice(padded);
        let mut padded_codes = Vec::with_capacity(padded);
        padded_codes.extend_from_slice(music_tokens);
        let last_code = *music_tokens.last().unwrap_or(&0);
        padded_codes.resize(padded, last_code);
        let codes_arr = Array::from_slice(&padded_codes, &[padded as i32]);

        let noise_rows = if full_context {
            frames
        } else {
            crate::timeline::WINDOW_FRAMES
        };
        let key = random::key(seed);
        let full_noise =
            random::normal_keyed(&[noise_rows as i32, 128], Dtype::Float32, Some(&key));
        let noise = full_noise.slice(&[0, 0], &[frames as i32, 128]);
        let initial = if padded > frames {
            let tail_src = source.slice(&[frames as i32, 0], &[padded as i32, 128]);
            ops::concatenate_axis(&[&noise, &tail_src], 0)
        } else {
            noise.clone()
        };

        let pos_i32 = Array::from_iter(0..padded as i32, &[padded as i32]);
        let mask_bool = pos_i32.lt(&Array::from_i32(frames as i32));
        let mask_col = mask_bool.reshape(&[padded as i32, 1]);
        let chunk_mask = mask_bool.as_dtype(Dtype::Int32.as_i32());

        let locked = ref_len - redo;
        let reference_f32 = if reference.dtype() != Dtype::Float32 {
            reference.as_dtype(Dtype::Float32.as_i32())
        } else {
            reference.clone()
        };

        let prep_cond =
            self.prepare_window(&source, &chunk_mask, &codes_arr, &prompt_h, &lyric_h)?;
        let use_cfg = (cfg_scale - 1.0).abs() > 1e-6;
        let prep_uncond = if use_cfg {
            let null_p = self.prompt_null_emb.clone();
            let null_l = self.lyrics_null_emb.clone();
            Some(self.prepare_window(&source, &chunk_mask, &codes_arr, &null_p, &null_l)?)
        } else {
            None
        };

        let steps = steps.unwrap_or_else(|| sampler.default_steps());
        let nfe = sampler.evaluations(steps);
        let shift = self.config.sampler.shift;
        let defaults = self.config.sampler.clone();
        let use_apg = defaults.guidance_mode.eq_ignore_ascii_case("apg");
        let mut apg_momentum: Option<Array> = None;

        let locked_i32 = locked as i32;
        let mut x0 = Array::zeros_f32(&[padded as i32, 128]);
        let mut eps = initial;

        let eval_velocity = |this: &mut Self,
                             x0_s: &Array,
                             eps_s: &Array,
                             raw_t: f32,
                             apg_buf: &mut Option<Array>|
         -> Result<Array> {
            let mut state = lerp_pair(x0_s, eps_s, raw_t);
            if locked > 0 {
                let locked_ref = reference_f32.slice(&[0, 0], &[locked_i32, 128]);
                let locked_noise = noise.slice(&[0, 0], &[locked_i32, 128]);
                let locked_state = lerp_pair(&locked_ref, &locked_noise, raw_t);
                let tail = state.slice(&[locked_i32, 0], &[padded as i32, 128]);
                state = ops::concatenate_axis(&[&locked_state, &tail], 0);
            }
            let value = ops::r#where(&mask_col, &state, &source);
            let guided = if let Some(ref prep_u) = prep_uncond {
                if raw_t >= defaults.cfg_interval_start && raw_t <= defaults.cfg_interval_end {
                    let (v_cond, v_u) =
                        this.forward_prepared_cfg_batch(&value, raw_t, &prep_cond, prep_u)?;
                    let v_cond_f32 = if v_cond.dtype() != Dtype::Float32 {
                        v_cond.as_dtype(Dtype::Float32.as_i32())
                    } else {
                        v_cond
                    };
                    let v_u_f32 = if v_u.dtype() != Dtype::Float32 {
                        v_u.as_dtype(Dtype::Float32.as_i32())
                    } else {
                        v_u
                    };
                    if use_apg {
                        apply_apg(
                            &v_cond_f32,
                            &v_u_f32,
                            cfg_scale,
                            defaults.apg_momentum,
                            defaults.apg_eta,
                            defaults.apg_norm_threshold,
                            apg_buf,
                        )
                    } else {
                        apply_cfg(&v_cond_f32, &v_u_f32, cfg_scale)
                    }
                } else {
                    let v_cond = this.forward_prepared(&value, raw_t, &prep_cond)?;
                    if v_cond.dtype() != Dtype::Float32 {
                        v_cond.as_dtype(Dtype::Float32.as_i32())
                    } else {
                        v_cond
                    }
                }
            } else {
                let v_cond = this.forward_prepared(&value, raw_t, &prep_cond)?;
                if v_cond.dtype() != Dtype::Float32 {
                    v_cond.as_dtype(Dtype::Float32.as_i32())
                } else {
                    v_cond
                }
            };
            guided.eval();
            Ok(guided)
        };

        let times = euler_times(
            match sampler {
                DitSamplerKind::Midpoint => steps,
                DitSamplerKind::Ab3 => nfe - 1,
                DitSamplerKind::Euler => nfe,
            },
            shift,
        );

        match sampler {
            DitSamplerKind::Euler => {
                for &time in &times[..times.len() - 1] {
                    let velocity = eval_velocity(self, &x0, &eps, time, &mut apg_momentum)?;
                    let state = lerp_pair(&x0, &eps, time);
                    x0 = state.subtract(&velocity.multiply(&Array::from_f32(time)));
                    eps = state.add(&velocity.multiply(&Array::from_f32(1.0 - time)));
                    x0.eval();
                    eps.eval();
                }
            }
            DitSamplerKind::Midpoint => {
                for pair in times.windows(2) {
                    let start = pair[0];
                    let end = pair[1];
                    let state = lerp_pair(&x0, &eps, start);
                    let first = eval_velocity(self, &x0, &eps, start, &mut apg_momentum)?;
                    let half_x0 = state.subtract(&first.multiply(&Array::from_f32(start)));
                    let half_eps = state.add(&first.multiply(&Array::from_f32(1.0 - start)));
                    let mid_t = 0.5 * (start + end);
                    let middle =
                        eval_velocity(self, &half_x0, &half_eps, mid_t, &mut apg_momentum)?;
                    x0 = state.subtract(&middle.multiply(&Array::from_f32(start)));
                    eps = state.add(&middle.multiply(&Array::from_f32(1.0 - start)));
                    x0.eval();
                    eps.eval();
                }
            }
            DitSamplerKind::Ab3 => {
                let mut history: Vec<(f32, Array)> = Vec::with_capacity(3);
                for (index, pair) in times.windows(2).enumerate() {
                    let time = pair[0];
                    let next = pair[1];
                    let step = time - next;
                    let state = lerp_pair(&x0, &eps, time);
                    let velocity = eval_velocity(self, &x0, &eps, time, &mut apg_momentum)?;
                    history.insert(0, (time, velocity.clone()));
                    if history.len() > 3 {
                        history.truncate(3);
                    }
                    let increment = if index == 0 {
                        let half_x0 = state.subtract(&velocity.multiply(&Array::from_f32(time)));
                        let half_eps = state.add(&velocity.multiply(&Array::from_f32(1.0 - time)));
                        eval_velocity(
                            self,
                            &half_x0,
                            &half_eps,
                            time - 0.5 * step,
                            &mut apg_momentum,
                        )?
                    } else {
                        let nodes: Vec<f32> = history.iter().map(|(n, _)| *n).collect();
                        let weights = adams_bashforth_weights(&nodes, time, next);
                        let mut acc = history[0].1.multiply(&Array::from_f32(weights[0]));
                        for (w, (_, v)) in weights.iter().zip(history.iter()).skip(1) {
                            acc = acc.add(&v.multiply(&Array::from_f32(*w)));
                        }
                        acc
                    };
                    x0 = state.subtract(&increment.multiply(&Array::from_f32(time)));
                    eps = state.add(&increment.multiply(&Array::from_f32(1.0 - time)));
                    x0.eval();
                    eps.eval();
                }
            }
        }

        let mut result = x0.slice(&[0, 0], &[frames as i32, 128]);
        if ref_len > 0 {
            let locked_part = reference_f32.slice(&[0, 0], &[locked_i32, 128]);
            let rest_part = result.slice(&[ref_len as i32, 0], &[frames as i32, 128]);
            if redo > 0 {
                let redo_ref = reference_f32.slice(&[locked_i32, 0], &[ref_len as i32, 128]);
                let redo_new = result.slice(&[locked_i32, 0], &[ref_len as i32, 128]);
                let blend_vec: Vec<f32> = if redo == 1 {
                    vec![0.0]
                } else {
                    (0..redo)
                        .map(|i| (i as f32) / ((redo - 1) as f32))
                        .collect()
                };
                let blend = Array::from_f32_slice(&blend_vec, &[redo as i32, 1]);
                let one_minus = Array::from_f32(1.0).subtract(&blend);
                let blended = redo_ref
                    .multiply(&one_minus)
                    .add(&redo_new.multiply(&blend));
                result = if locked > 0 {
                    ops::concatenate_axis(&[&locked_part, &blended, &rest_part], 0)
                } else {
                    ops::concatenate_axis(&[&blended, &rest_part], 0)
                };
            } else if locked > 0 {
                result = ops::concatenate_axis(&[&locked_part, &rest_part], 0);
            }
        }
        result.eval();

        Ok((
            result,
            DitStepStats {
                frames,
                model_frames: padded,
                steps,
                nfe,
                sampler,
                condition_cache_hit,
                condition_seconds,
                seconds: started.elapsed().as_secs_f64(),
            },
        ))
    }

    fn silence_slice(&self, padded: usize) -> Array {
        let base_len = self.silence_latents.dim(0) as usize;
        if padded <= base_len {
            return self.silence_latents.slice(&[0, 0], &[padded as i32, 128]);
        }
        let reps = padded.div_ceil(base_len);
        let pieces: Vec<&Array> = std::iter::repeat_n(&self.silence_latents, reps).collect();
        ops::concatenate_axis(&pieces, 0).slice(&[0, 0], &[padded as i32, 128])
    }

    fn prepare_window(
        &self,
        source: &Array,
        chunk_mask: &Array,
        music_codes: &Array,
        prompt_h: &Array,
        lyric_h: &Array,
    ) -> Result<PreparedWindow> {
        let model_dtype = self.proj_in_weight_t.dtype();
        let len = source.dim(0);
        let pos: Vec<i32> = (0..len)
            .map(|p| {
                if p % 5 == 0 {
                    (p / 5 + 1).min(self.time_embed.dim(0) - 1)
                } else {
                    0
                }
            })
            .collect();
        let marks = Array::from_slice(&pos, &[len]);
        let src_cast = if source.dtype() != model_dtype {
            source.as_dtype(model_dtype.as_i32())
        } else {
            source.clone()
        };
        let src_emb = self.src_proj.forward(&src_cast);
        let mask_emb = self.mask_embed.take_axis(chunk_mask, 0);
        let time_emb = self.time_embed.take_axis(&marks, 0);
        let static_tail = ops::concatenate_axis(&[&src_emb, &mask_emb, &time_emb], -1);

        let token_emb = self.ace_music_token_embed.take_axis(music_codes, 0);
        let music_h = token_emb.matmul(&self.ace_music_token_proj_t);

        let prompt_proj_h = self.prompt_proj.forward(prompt_h);
        let lyric_proj_h = self.lyric_proj.forward(lyric_h);
        let prefix_h =
            ops::concatenate_axis(&[&prompt_proj_h, &lyric_proj_h, &self.vocal_null_token], 1);

        prefix_h.eval();
        static_tail.eval();
        music_h.eval();
        Ok(PreparedWindow {
            prefix_h,
            static_tail,
            music_h,
        })
    }

    fn forward_prepared_cfg_batch(
        &mut self,
        value: &Array,
        time: f32,
        cond: &PreparedWindow,
        uncond: &PreparedWindow,
    ) -> Result<(Array, Array)> {
        let model_dtype = self.proj_in_weight_t.dtype();
        let length = value.dim(0);
        let val_cast = if value.dtype() != model_dtype {
            value.as_dtype(model_dtype.as_i32())
        } else {
            value.clone()
        };
        let target_emb = self.target_proj.forward(&val_cast);
        let audio_4d = ops::concatenate_axis(&[&target_emb, &cond.static_tail], -1);
        let audio_h = audio_4d
            .matmul(&self.proj_in_weight_t)
            .add(&self.proj_in_bias)
            .add(&cond.music_h)
            .reshape(&[1, length, self.config.tower.hidden_size]);
        let audio_b2 = ops::concatenate_axis(&[&audio_h, &audio_h], 0);

        let time_h = self.t_embed.forward(time).reshape(&[1, 1, -1]);
        let time_b2 = ops::concatenate_axis(&[&time_h, &time_h], 0);

        let cond_len = cond.prefix_h.dim(1);
        let uncond_len = uncond.prefix_h.dim(1);
        let max_prefix = cond_len.max(uncond_len);
        let cond_pad = max_prefix - cond_len;
        let uncond_pad = max_prefix - uncond_len;

        let pad_left = |p: &Array, pad: i32| -> Array {
            if pad > 0 {
                ops::pad(p, &[(0, 0), (pad, 0), (0, 0)], None, Some(0.0))
            } else {
                p.clone()
            }
        };
        let prefix_b2 = ops::concatenate_axis(
            &[
                &pad_left(&cond.prefix_h, cond_pad),
                &pad_left(&uncond.prefix_h, uncond_pad),
            ],
            0,
        );

        let audio_start = max_prefix + 1;
        let packed = ops::concatenate_axis(&[&prefix_b2, &time_b2, &audio_b2], 1);
        let total_len = packed.dim(1);

        let (gdn_mask, attn_mask) = if cond_pad == 0 && uncond_pad == 0 {
            (None, None)
        } else {
            let pos = Array::from_iter(0..total_len, &[1, total_len]);
            let valid_c = pos.greater_equal(&Array::from_i32(cond_pad));
            let valid_u = pos.greater_equal(&Array::from_i32(uncond_pad));
            let gm = ops::concatenate_axis(&[&valid_c, &valid_u], 0); // [2, total_len] bool
            let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(model_dtype.as_i32());
            let zero = Array::from_f32(0.0).as_dtype(model_dtype.as_i32());
            let am = ops::r#where(&gm.reshape(&[2, 1, 1, total_len]), &zero, &neg_inf);
            let am = ops::broadcast_to(&am, &[2, 1, total_len, total_len]);
            (Some(gm), Some(am))
        };

        let hidden = self.backbone.forward_masked(
            &packed,
            audio_start,
            gdn_mask.as_ref(),
            attn_mask.as_ref(),
        )?;
        let audio_out = hidden.slice(
            &[0, audio_start, 0],
            &[2, total_len, self.config.tower.hidden_size],
        );
        let depatched = audio_out
            .matmul(&self.proj_out_weight)
            .add(&self.proj_out_bias);
        let vel = self.flow_head.forward(&depatched);
        let v_cond = vel
            .slice(&[0, 0, 0], &[1, length, vel.dim(2)])
            .reshape(&[length, -1]);
        let v_uncond = vel
            .slice(&[1, 0, 0], &[2, length, vel.dim(2)])
            .reshape(&[length, -1]);
        Ok((v_cond, v_uncond))
    }

    fn forward_prepared(
        &mut self,
        value: &Array,
        time: f32,
        prepared: &PreparedWindow,
    ) -> Result<Array> {
        let model_dtype = self.proj_in_weight_t.dtype();
        let length = value.dim(0);
        let val_cast = if value.dtype() != model_dtype {
            value.as_dtype(model_dtype.as_i32())
        } else {
            value.clone()
        };
        let target_emb = self.target_proj.forward(&val_cast);
        let audio_4d = ops::concatenate_axis(&[&target_emb, &prepared.static_tail], -1);
        let audio_h = audio_4d
            .matmul(&self.proj_in_weight_t)
            .add(&self.proj_in_bias)
            .add(&prepared.music_h)
            .reshape(&[1, length, self.config.tower.hidden_size]);

        let time_h = self.t_embed.forward(time).reshape(&[1, 1, -1]);
        let audio_start = prepared.prefix_h.dim(1) + 1;
        let packed = ops::concatenate_axis(&[&prepared.prefix_h, &time_h, &audio_h], 1);
        let hidden = self.backbone.forward(&packed, audio_start)?;
        let total_len = hidden.dim(1);
        let audio_out = hidden
            .slice(
                &[0, audio_start, 0],
                &[1, total_len, self.config.tower.hidden_size],
            )
            .reshape(&[length, self.config.tower.hidden_size]);
        let depatched = audio_out
            .matmul(&self.proj_out_weight)
            .add(&self.proj_out_bias);
        Ok(self.flow_head.forward(&depatched))
    }
}

struct PreparedWindow {
    prefix_h: Array,
    static_tail: Array,
    music_h: Array,
}

fn lerp_pair(x0: &Array, eps: &Array, t: f32) -> Array {
    x0.multiply(&Array::from_f32(1.0 - t))
        .add(&eps.multiply(&Array::from_f32(t)))
}

/// Flow-matching shifted time grid (`[t_0 = 1.0, ..., t_steps = 0.0]`).
pub fn euler_times(steps: usize, shift: f32) -> Vec<f32> {
    assert!(steps >= 1, "steps must be >= 1");
    (0..=steps)
        .map(|i| {
            let u = 1.0 - (i as f32) / (steps as f32);
            shift * u / (1.0 + (shift - 1.0) * u)
        })
        .collect()
}

/// Variable-step Adams-Bashforth Lagrange quadrature weights over `[end, start]`.
///
/// `nodes` are ordered newest-first (`nodes[0] == start`). Exact for up to
/// quadratic polynomials via 2-point Gauss-Legendre quadrature.
pub fn adams_bashforth_weights(nodes: &[f32], start: f32, end: f32) -> Vec<f32> {
    let middle = 0.5 * f64::from(start + end);
    let half = 0.5 * f64::from(start - end);
    let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
    let pts = [middle - half * inv_sqrt3, middle + half * inv_sqrt3];

    let basis = |idx: usize, x: f64| -> f64 {
        let mut v = 1.0;
        let xi = f64::from(nodes[idx]);
        for (j, &nj) in nodes.iter().enumerate() {
            if j != idx {
                v *= (x - f64::from(nj)) / (xi - f64::from(nj));
            }
        }
        v
    };

    (0..nodes.len())
        .map(|idx| (0.5 * (basis(idx, pts[0]) + basis(idx, pts[1]))) as f32)
        .collect()
}

/// Plain classifier-free guidance: `v_uncond + scale * (v_cond - v_uncond)`.
pub fn apply_cfg(v_cond: &Array, v_uncond: &Array, scale: f32) -> Array {
    let diff = v_cond.subtract(v_uncond);
    v_uncond.add(&diff.multiply(&Array::from_f32(scale)))
}

/// Adaptive Projected Guidance (APG) with momentum and parallel-component projection.
pub fn apply_apg(
    v_cond: &Array,
    v_uncond: &Array,
    scale: f32,
    momentum: f32,
    eta: f32,
    norm_threshold: f32,
    momentum_buf: &mut Option<Array>,
) -> Array {
    let diff = v_cond.subtract(v_uncond);
    let delta = if let Some(prev) = momentum_buf.take() {
        diff.add(&prev.multiply(&Array::from_f32(momentum)))
    } else {
        diff
    };
    *momentum_buf = Some(delta.clone());

    let flat_cond = v_cond.reshape(&[-1]);
    let flat_delta = delta.reshape(&[-1]);
    let cond_norm = flat_cond
        .square()
        .sum(None)
        .sqrt()
        .maximum(&Array::from_f32(1e-8));
    let unit = flat_cond.divide(&cond_norm);
    let proj_scalar = flat_delta.multiply(&unit).sum(None);
    let parallel = unit.multiply(&proj_scalar).reshape(v_cond.shape());
    let orth = delta.subtract(&parallel);
    let mut update = if eta.abs() > 0.0 {
        orth.add(&parallel.multiply(&Array::from_f32(eta)))
    } else {
        orth
    };

    if norm_threshold > 0.0 {
        let up_norm = update.reshape(&[-1]).square().sum(None).sqrt();
        up_norm.eval();
        let norm_val = up_norm.item::<f32>();
        if norm_val > norm_threshold {
            update = update.multiply(&Array::from_f32(norm_threshold / norm_val));
        }
    }

    v_cond.add(&update.multiply(&Array::from_f32(scale - 1.0)))
}

fn encode_truncated(tokenizer: &Tokenizer, text: &str, max_len: usize) -> Result<Vec<i32>> {
    let enc = crate::contract::encode_ids(tokenizer, text)?;
    let mut ids: Vec<i32> = enc.iter().map(|&id| id as i32).collect();
    if ids.len() > max_len {
        ids.truncate(max_len);
    }
    if ids.is_empty() {
        ids.push(0);
    }
    Ok(ids)
}

fn linear_from_tensors(weight: Array, bias: Option<Array>) -> nn::Linear {
    nn::Linear::from_weight(weight, bias)
}

fn read_safetensors_keys(path: &Path) -> Result<Vec<String>> {
    let mut f = File::open(path)?;
    let (_data_start, metadata) = pmetal_runtime::safetensors_header::read(&mut f)?;
    Ok(metadata.tensors().keys().cloned().collect())
}

fn load_safetensors_subset(path: &Path, keys: &[String]) -> Result<HashMap<String, Array>> {
    let path_str = path.to_string_lossy();
    let mut out = HashMap::with_capacity(keys.len());
    for key in keys {
        let arr = Array::try_load_safetensors(&path_str, key).map_err(|e| {
            MusicError::DiT(format!("load tensor `{key}` from {}: {e}", path.display()))
        })?;
        out.insert(key.clone(), arr);
    }
    Ok(out)
}

fn load_text_encoder(
    prefix: &str,
    config: &Qwen3NextConfig,
    weights_path: &Path,
    all_keys: &[String],
    quant: Option<QuantParams>,
) -> Result<Qwen3NextModel> {
    let prefix_dot = format!("{prefix}.");
    let encoder_keys: Vec<String> = all_keys
        .iter()
        .filter(|k| k.starts_with(&prefix_dot))
        .cloned()
        .collect();
    let raw = load_safetensors_subset(weights_path, &encoder_keys)?;

    let mut mapped = HashMap::with_capacity(raw.len());
    let layers_pfx = format!("{prefix}.transformer.layers.");
    let emb_key = format!("{prefix}.embed_tokens.weight");
    let norm_key = format!("{prefix}.norm.weight");
    for (k, v) in raw {
        if let Some(rest) = k.strip_prefix(&layers_pfx) {
            mapped.insert(format!("model.layers.{rest}"), v);
        } else if k == emb_key {
            mapped.insert("model.embed_tokens.weight".to_string(), v);
        } else if k == norm_key {
            mapped.insert("model.norm.weight".to_string(), v);
        } else {
            return Err(MusicError::DiT(format!(
                "unexpected text encoder tensor `{k}`"
            )));
        }
    }

    sanitize_weights(&mut mapped, config, Qwen3NextSanitizeOptions::default())
        .map_err(|e| MusicError::DiT(format!("sanitize {prefix}: {e}")))?;

    let mut model = Qwen3NextModel::new(config)?;
    assign_model_weights(&mut model, mapped, "model.", prefix)?;

    if let Some(qparams) = quant {
        let mut qres = Ok(());
        for (idx, layer) in model.layers.iter_mut().enumerate() {
            let pfx = format!("layers.{idx}");
            VisitLinears::visit_linears_mut(layer, &pfx, &mut |_, linear| {
                if qres.is_ok() {
                    qres = linear.quantize(qparams);
                }
            });
        }
        qres?;
    }
    Ok(model)
}

fn build_backbone_tower(
    config: &Qwen3NextConfig,
    weights: &mut HashMap<String, Array>,
) -> Result<BackboneTower> {
    let mut layer_weights = HashMap::new();
    let mut refiners: Vec<Option<LayerRefiner>> = (0..NUM_BACKBONE_LAYERS).map(|_| None).collect();

    let all_keys: Vec<String> = weights.keys().cloned().collect();
    for key in all_keys {
        if let Some(rest) = key.strip_prefix("model.transformer.layers.") {
            let arr = weights.remove(&key).expect("present");
            if let Some((idx_str, suffix)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
                && matches!(suffix, "refiner_key" | "refiner_value" | "refiner_scale")
            {
                // Keep separate for refiner assignment below.
                layer_weights.insert(format!("refiner.{idx}.{suffix}"), arr);
                continue;
            }
            layer_weights.insert(format!("model.layers.{rest}"), arr);
        } else if key == "model.final_norm.weight" {
            let arr = weights.remove(&key).expect("present");
            layer_weights.insert("model.norm.weight".to_string(), arr);
        }
    }

    for (idx, slot) in refiners
        .iter_mut()
        .enumerate()
        .take(NUM_BACKBONE_LAYERS)
        .skip(REFINER_START_LAYER)
    {
        let key = layer_weights
            .remove(&format!("refiner.{idx}.refiner_key"))
            .ok_or_else(|| MusicError::DiT(format!("missing refiner_key on layer {idx}")))?;
        let value = layer_weights
            .remove(&format!("refiner.{idx}.refiner_value"))
            .ok_or_else(|| MusicError::DiT(format!("missing refiner_value on layer {idx}")))?;
        let scale_arr = layer_weights
            .remove(&format!("refiner.{idx}.refiner_scale"))
            .ok_or_else(|| MusicError::DiT(format!("missing refiner_scale on layer {idx}")))?;
        scale_arr.eval();
        let scale = scale_arr.item::<f32>();
        *slot = Some(LayerRefiner { key, value, scale });
    }

    let final_norm_raw = layer_weights
        .get("model.norm.weight")
        .cloned()
        .ok_or_else(|| MusicError::DiT("missing model.final_norm.weight".into()))?;
    // Shift final_norm together with all transformer layer norms using `sanitize_weights`.
    sanitize_weights(
        &mut layer_weights,
        config,
        Qwen3NextSanitizeOptions::default(),
    )
    .map_err(|e| MusicError::DiT(format!("sanitize backbone: {e}")))?;
    let final_norm_w = layer_weights
        .remove("model.norm.weight")
        .unwrap_or(final_norm_raw);

    let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
    for idx in 0..config.num_hidden_layers as usize {
        layers.push(Qwen3NextDecoderLayer::new(config, idx)?);
    }

    for (idx, layer) in layers.iter_mut().enumerate() {
        let pfx = format!("model.layers.{idx}.");
        let sub: HashMap<String, Array> = layer_weights
            .iter()
            .filter_map(|(k, v)| k.strip_prefix(&pfx).map(|r| (r.to_string(), v.clone())))
            .collect();
        assign_layer_weights(layer, sub, idx)?;
    }

    let mut final_norm = nn::RmsNorm::new(config.hidden_size)?;
    final_norm.weight = pmetal_runtime::compat::Param::new(final_norm_w);
    final_norm.eps = config.rms_norm_eps;

    Ok(BackboneTower {
        layers,
        refiners,
        final_norm,
    })
}

fn assign_model_weights(
    model: &mut Qwen3NextModel,
    weights: HashMap<String, Array>,
    strip_prefix: &str,
    label: &str,
) -> Result<()> {
    let mut params = model.flatten_params_mut();
    let mut unmatched = Vec::new();
    for (k, v) in weights {
        let target = k.strip_prefix(strip_prefix).unwrap_or(&k);
        if let Some(slot) = params.get_mut(target) {
            **slot = v;
        } else {
            unmatched.push(target.to_string());
        }
    }
    if !unmatched.is_empty() {
        return Err(MusicError::DiT(format!(
            "{label} had {} unexpected weights (first: {})",
            unmatched.len(),
            unmatched[0]
        )));
    }
    Ok(())
}

fn assign_layer_weights(
    layer: &mut Qwen3NextDecoderLayer,
    weights: HashMap<String, Array>,
    idx: usize,
) -> Result<()> {
    let mut params = layer.flatten_params_mut();
    for (k, v) in weights {
        if let Some(slot) = params.get_mut(k.as_str()) {
            **slot = v;
        } else {
            return Err(MusicError::DiT(format!(
                "backbone layer {idx} unexpected weight `{k}`"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_euler_times_and_ab3_weights_match_exact_quadrature() {
        let t = euler_times(4, 1.0);
        assert_eq!(t, vec![1.0, 0.75, 0.5, 0.25, 0.0]);

        let shifted = euler_times(4, 3.0);
        assert!((shifted[0] - 1.0).abs() < 1e-6);
        assert!((*shifted.last().unwrap() - 0.0).abs() < 1e-6);
        assert!(shifted[2] > 0.5, "shift > 1 pushes interior points higher");

        // Equal spacing weights match classical AB1, AB2, AB3 coefficients.
        let w1 = adams_bashforth_weights(&[1.0], 1.0, 0.75);
        assert!((w1[0] - 1.0).abs() < 1e-5);
        let w2 = adams_bashforth_weights(&[0.75, 1.0], 0.75, 0.5);
        assert!((w2[0] - 1.5).abs() < 1e-4);
        assert!((w2[1] + 0.5).abs() < 1e-4);
        let w3 = adams_bashforth_weights(&[0.5, 0.75, 1.0], 0.5, 0.25);
        assert!((w3[0] - 23.0 / 12.0).abs() < 1e-4);
        assert!((w3[1] + 16.0 / 12.0).abs() < 1e-4);
        assert!((w3[2] - 5.0 / 12.0).abs() < 1e-4);
    }

    #[test]
    fn apg_orthogonalizes_and_clips_update() {
        let v_cond = Array::from_f32_slice(&[1.0, 0.0, 0.0, 0.0], &[4]);
        // Difference has both parallel (+2.0 along x) and orthogonal (+4.0 along y) parts.
        let v_uncond = Array::from_f32_slice(&[-1.0, -4.0, 0.0, 0.0], &[4]);
        let mut buf = None;
        let out = apply_apg(&v_cond, &v_uncond, 2.0, -0.75, 0.0, 2.5, &mut buf);
        out.eval();
        let vals = out.as_slice::<f32>();
        // Parallel component removed, orthogonal [0, 4, 0, 0] clipped to norm 2.5 -> [1, 2.5, 0, 0].
        assert!((vals[0] - 1.0).abs() < 1e-5, "{vals:?}");
        assert!((vals[1] - 2.5).abs() < 1e-5, "{vals:?}");
        assert!(vals[2].abs() < 1e-5 && vals[3].abs() < 1e-5);
    }

    #[test]
    fn cfg_rescales_velocity_linearly() {
        let v_c = Array::from_f32_slice(&[3.0, -1.0], &[2]);
        let v_u = Array::from_f32_slice(&[1.0, 1.0], &[2]);
        let out = apply_cfg(&v_c, &v_u, 2.5);
        out.eval();
        let vals = out.as_slice::<f32>();
        assert!((vals[0] - 6.0).abs() < 1e-5);
        assert!((vals[1] + 4.0).abs() < 1e-5);
    }

    #[test]
    fn read_safetensors_keys_rejects_unbounded_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bogus.safetensors");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(10u64 << 30).to_le_bytes());
        bytes.extend_from_slice(b"{}      ");
        std::fs::write(&path, bytes).unwrap();
        assert!(read_safetensors_keys(&path).is_err());
    }
}
