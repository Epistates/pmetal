use pmetal_cache::kv_cache::MambaCacheEntry;
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters,
    VisitLinears, nn, ops,
};
use pmetal_runtime::impl_module_params;

use crate::common::{GqaAttention, build_gqa_projections, build_rms_norm, build_rms_norm_pair};

use super::config::MiniMaxM3Config;

const LIGHTNING_CHUNK_SIZE: usize = 64;

/// Cached per-chunk static geometric decay tensors for a Lightning Attention layer.
#[derive(Debug, Clone)]
struct LightningDecayCache {
    chunk_len: usize,
    decay_mat: Array,
    q_decay: Array,
    k_decay: Array,
    chunk_decay: Array,
}

impl LightningDecayCache {
    fn build(slopes: &[f32], chunk_len: usize) -> Self {
        let n_heads = slopes.len();
        let c = chunk_len;
        let mut decay_mat_vals = vec![0.0f32; n_heads * c * c];
        let mut q_decay_vals = vec![0.0f32; n_heads * c];
        let mut k_decay_vals = vec![0.0f32; n_heads * c];
        let mut chunk_decay_vals = vec![0.0f32; n_heads];

        for (h, &slope) in slopes.iter().enumerate() {
            chunk_decay_vals[h] = (-slope * (c as f32)).exp();
            let h_mat = h * c * c;
            let h_vec = h * c;
            for i in 0..c {
                q_decay_vals[h_vec + i] = (-slope * ((i + 1) as f32)).exp();
                k_decay_vals[h_vec + i] = (-slope * ((c - 1 - i) as f32)).exp();
                for j in 0..=i {
                    decay_mat_vals[h_mat + i * c + j] = (-slope * ((i - j) as f32)).exp();
                }
            }
        }
        let h_i32 = n_heads as i32;
        let c_i32 = c as i32;
        Self {
            chunk_len: c,
            decay_mat: Array::from_f32_slice(&decay_mat_vals, &[1, h_i32, c_i32, c_i32]),
            q_decay: Array::from_f32_slice(&q_decay_vals, &[1, h_i32, c_i32, 1]),
            k_decay: Array::from_f32_slice(&k_decay_vals, &[1, h_i32, c_i32, 1]),
            chunk_decay: Array::from_f32_slice(&chunk_decay_vals, &[1, h_i32, 1, 1]),
        }
    }
}

/// Causal Lightning Attention with per-head geometric decay, QK RMSNorm, SiLU
/// feature map, per-head output RMSNorm, and sigmoid output gate (`g_proj`).
#[derive(Debug, Clone)]
pub struct MiniMaxM3LightningAttention {
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub g_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub q_norm: Option<nn::RmsNorm>,
    pub k_norm: Option<nn::RmsNorm>,
    pub norm: nn::RmsNorm,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub slopes: Vec<f32>,
    decay_1: Array,
    full_chunk_decay: LightningDecayCache,
    tail_chunk_decay: Option<LightningDecayCache>,
}
impl_module_params!(
    MiniMaxM3LightningAttention;
    q_proj,
    k_proj,
    v_proj,
    g_proj,
    o_proj,
    q_norm,
    k_norm,
    norm
);

impl MiniMaxM3LightningAttention {
    pub fn new(config: &MiniMaxM3Config, layer_idx: usize) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_kv_heads();
        let head_dim = config.get_head_dim();
        let hidden = config.hidden_size;

        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            config.attention_bias,
            config.attention_bias,
        )?;
        let g_proj = nn::LinearBuilder::new(hidden, n_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let (q_norm, k_norm) = if config.use_qk_norm {
            let (qn, kn) = build_rms_norm_pair(head_dim, config.rms_norm_eps)?;
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };
        let norm = build_rms_norm(head_dim, config.rms_norm_eps)?;

        let num_layers = config.num_hidden_layers.max(1) as f64;
        let layer_factor = 1.0 - (layer_idx as f64) / num_layers + 1e-5;
        let slopes: Vec<f32> = (0..n_heads as usize)
            .map(|h| {
                let base = 2.0_f64.powf(-8.0 * ((h + 1) as f64) / (n_heads as f64));
                (base * layer_factor) as f32
            })
            .collect();
        let decay_1_vals: Vec<f32> = slopes.iter().map(|&s| (-s).exp()).collect();
        let decay_1 = Array::from_f32_slice(&decay_1_vals, &[1, n_heads, 1, 1]);
        let full_chunk_decay = LightningDecayCache::build(&slopes, LIGHTNING_CHUNK_SIZE);

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            g_proj,
            o_proj,
            q_norm,
            k_norm,
            norm,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
            slopes,
            decay_1,
            full_chunk_decay,
            tail_chunk_decay: None,
        })
    }

    fn expand_kv_heads(&self, t: Array, batch: i32, seq_len: i32) -> Array {
        if self.n_kv_heads == self.n_heads {
            return t;
        }
        let repeat = self.n_heads / self.n_kv_heads;
        t.expand_dims(2)
            .broadcast_to(&[batch, self.n_kv_heads, repeat, seq_len, self.head_dim])
            .reshape(&[batch, self.n_heads, seq_len, self.head_dim])
    }

    pub fn forward(
        &mut self,
        x: &Array,
        ssm_entry: Option<&mut MambaCacheEntry>,
    ) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let seq_len = x.dim(1);
        if seq_len == 0 {
            return Ok(ops::zeros(&[batch, 0, x.dim(2)], x.dtype()));
        }
        let in_dtype = x.dtype_raw();
        let f32_dtype = Dtype::Float32.as_i32();

        let mut q = Module::forward(&mut self.q_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
        ]);
        let mut k = Module::forward(&mut self.k_proj, x)?.reshape(&[
            batch,
            seq_len,
            self.n_kv_heads,
            self.head_dim,
        ]);
        let v = Module::forward(&mut self.v_proj, x)?
            .reshape(&[batch, seq_len, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q);
        }
        if let Some(ref kn) = self.k_norm {
            k = kn.forward(&k);
        }

        let q = q.transpose_axes(&[0, 2, 1, 3]);
        let k = self.expand_kv_heads(k.transpose_axes(&[0, 2, 1, 3]), batch, seq_len);
        let v = self.expand_kv_heads(v, batch, seq_len);

        let q_f32 = nn::silu(&q)
            .as_dtype(f32_dtype)
            .multiply(&Array::from_f32(self.scale));
        let k_f32 = nn::silu(&k).as_dtype(f32_dtype);
        let v_f32 = v.as_dtype(f32_dtype);

        let mut state = match ssm_entry.as_ref().and_then(|e| e.ssm_state.as_ref()) {
            Some(prev) => prev.as_dtype(f32_dtype),
            None => ops::zeros(
                &[batch, self.n_heads, self.head_dim, self.head_dim],
                Dtype::Float32,
            ),
        };

        let attn_out_f32 = if seq_len == 1 {
            let kv = k_f32.swap_axes(-1, -2).matmul(&v_f32);
            state = state.multiply(&self.decay_1).add(&kv);
            q_f32.matmul(&state)
        } else {
            let seq_usize = seq_len as usize;
            let mut chunk_outs = Vec::with_capacity(seq_usize.div_ceil(LIGHTNING_CHUNK_SIZE));

            let mut start = 0usize;
            while start < seq_usize {
                let end = (start + LIGHTNING_CHUNK_SIZE).min(seq_usize);
                let c = end - start;
                let qc = ops::slice_axis(&q_f32, 2, start as i32, end as i32);
                let kc = ops::slice_axis(&k_f32, 2, start as i32, end as i32);
                let vc = ops::slice_axis(&v_f32, 2, start as i32, end as i32);

                let cached = if c == LIGHTNING_CHUNK_SIZE {
                    &self.full_chunk_decay
                } else {
                    let needs_rebuild = self
                        .tail_chunk_decay
                        .as_ref()
                        .is_none_or(|t| t.chunk_len != c);
                    if needs_rebuild {
                        self.tail_chunk_decay = Some(LightningDecayCache::build(&self.slopes, c));
                    }
                    self.tail_chunk_decay
                        .as_ref()
                        .ok_or_else(|| Exception::custom("minimax_m3: missing tail decay cache"))?
                };

                let intra = qc
                    .matmul(&kc.swap_axes(-1, -2))
                    .multiply(&cached.decay_mat)
                    .matmul(&vc);
                let inter = qc.multiply(&cached.q_decay).matmul(&state);
                chunk_outs.push(intra.add(&inter));

                let kv = kc.multiply(&cached.k_decay).swap_axes(-1, -2).matmul(&vc);
                state = state.multiply(&cached.chunk_decay).add(&kv);

                start = end;
            }

            if chunk_outs.len() == 1 {
                chunk_outs
                    .pop()
                    .ok_or_else(|| Exception::custom("minimax_m3: missing lightning chunk"))?
            } else {
                let refs: Vec<&Array> = chunk_outs.iter().collect();
                ops::concatenate_axis(&refs, 2)
            }
        };

        if let Some(entry) = ssm_entry {
            entry.ssm_state = Some(state);
        }

        let attn_out = self
            .norm
            .forward(&attn_out_f32.as_dtype(in_dtype))
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, self.n_heads * self.head_dim]);
        let gate = nn::sigmoid(&Module::forward(&mut self.g_proj, x)?).as_dtype(in_dtype);
        Module::forward(&mut self.o_proj, &attn_out.multiply(&gate))
    }
}

/// Hybrid attention operator for a MiniMax-M3 layer.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3Attention {
    Lightning(MiniMaxM3LightningAttention),
    Full(GqaAttention),
}

impl VisitLinears for MiniMaxM3Attention {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        match self {
            Self::Lightning(a) => a.visit_linears_mut(prefix, f),
            Self::Full(a) => a.visit_linears_mut(prefix, f),
        }
    }
}

impl ModuleParameters for MiniMaxM3Attention {
    fn num_parameters(&self) -> usize {
        match self {
            Self::Lightning(a) => a.num_parameters(),
            Self::Full(a) => a.num_parameters(),
        }
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Lightning(a) => a.parameters(),
            Self::Full(a) => a.parameters(),
        }
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        match self {
            Self::Lightning(a) => a.trainable_parameters(),
            Self::Full(a) => a.trainable_parameters(),
        }
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        match self {
            Self::Lightning(a) => a.parameters_mut(),
            Self::Full(a) => a.parameters_mut(),
        }
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Lightning(a) => a.freeze_parameters(recursive),
            Self::Full(a) => a.freeze_parameters(recursive),
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        match self {
            Self::Lightning(a) => a.unfreeze_parameters(recursive),
            Self::Full(a) => a.unfreeze_parameters(recursive),
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        match self {
            Self::Lightning(a) => a.all_frozen(),
            Self::Full(a) => a.all_frozen(),
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        match self {
            Self::Lightning(a) => a.any_frozen(),
            Self::Full(a) => a.any_frozen(),
        }
    }
}
