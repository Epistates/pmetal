//! DeepSeek-V4.1 Flash Engram conditional memory module.
//!
//! Computes multi-order hashed n-gram embedding lookups (reusing PMetal's fused
//! GPU kernel [`pmetal_runtime::ngram_hash_kernel::ngram_hash_rows`] for
//! resident tables and [`pmetal_runtime::disk_embedding::DiskEmbeddingTable`]
//! for disk-backed tables), gates values against normalized query hidden states,
//! and applies a causal depthwise dilated `Conv1d` before residual injection.

use std::sync::Arc;

use pmetal_runtime::compat::{Array, Dtype, Exception, Param, nn, ops, random};
use pmetal_runtime::disk_embedding::DiskEmbeddingTable;
use pmetal_runtime::impl_module_params;
use pmetal_runtime::ngram_hash_kernel::{i64_slice_to_array, ngram_hash_rows};

use super::config::DeepSeekV4Config;

// SplitMix64 constants matching `qwen4_exp::NgramHash`.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME_1: i128 = 1_000_000_007;

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3i64;
    while d.saturating_mul(d) <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: i64, nth: usize) -> i64 {
    let mut candidate = start.max(2);
    let mut found = 0usize;
    loop {
        candidate += 1;
        if is_prime(candidate) {
            found += 1;
            if found == nth {
                return candidate;
            }
        }
    }
}

/// Deterministic multi-order n-gram hash table schedule compatible with
/// [`pmetal_runtime::ngram_hash_kernel::ngram_hash_rows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramHash {
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub rows: i64,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos: i64,
}

impl EngramHash {
    /// Construct the hash parameters for the `engram_idx`-th Engram layer.
    pub fn new(config: &DeepSeekV4Config, engram_idx: usize) -> Self {
        let ngram_size = config.engram_ngram_size.max(2) as usize;
        let heads_per_ngram = config.engram_heads_per_ngram.max(1) as usize;
        let heads = (ngram_size - 1) * heads_per_ngram;

        let multiplier_max = i64::MAX / i64::from(config.vocab_size.max(1));
        let half_bound = (multiplier_max / 2).max(1) as u64;
        let base_seed = i128::from(config.engram_seed) + PRIME_1 * engram_idx as i128;
        let multipliers = (0..ngram_size)
            .map(|index| {
                let value = (base_seed + i128::from(SPLITMIX_GAMMA) * (index as i128 + 1))
                    .rem_euclid(1i128 << 64) as u64;
                (2 * (splitmix64(value) % half_bound) + 1) as i64
            })
            .collect();

        let mut head_vocab_sizes = Vec::with_capacity(heads);
        let mut head_offsets = Vec::with_capacity(heads);
        let mut total = 0i64;
        let explicit_base = config
            .engram_vocab_sizes
            .as_ref()
            .and_then(|v| v.get(engram_idx).copied());
        let vocab_base = explicit_base
            .unwrap_or(config.engram_vocab_size_base)
            .max(16);

        for head in 0..heads {
            let global_head = engram_idx * heads + head;
            let size = nth_prime_after(vocab_base - 1, global_head + 1);
            head_vocab_sizes.push(size);
            head_offsets.push(total);
            total += size;
        }
        let divisor = config.engram_vocab_size_divisible_by.max(1);
        Self {
            multipliers,
            head_vocab_sizes,
            head_offsets,
            rows: (total + divisor - 1) / divisor * divisor,
            ngram_size,
            heads_per_ngram,
            eos: config.eos_id().unwrap_or(0),
        }
    }

    pub fn heads(&self) -> usize {
        self.head_vocab_sizes.len()
    }

    /// Reference CPU implementation matching `pmetal_qwen4_ngram_hash` bit-for-bit.
    pub fn rows_for(&self, context: &[i64], tokens: &[i64]) -> Vec<i32> {
        let history: Vec<i64> = context.iter().chain(tokens).copied().collect();
        let ctx_len = context.len();
        let mut out = Vec::with_capacity(tokens.len() * self.heads());

        for l in 0..tokens.len() {
            let t = ctx_len + l;
            for h in 0..self.heads() {
                let order = (2 + (h / self.heads_per_ngram)).min(self.ngram_size);
                let p = self.head_vocab_sizes[h];
                let off = self.head_offsets[h];
                if p <= 0 || order == 0 {
                    out.push(off as i32);
                    continue;
                }
                let mut mixed = (history[t] as u64).wrapping_mul(self.multipliers[0] as u64);
                let mut hit_eos = false;
                for pos in 1..order {
                    let tok = if hit_eos || t < pos {
                        self.eos
                    } else {
                        let prev = history[t - pos];
                        if prev == self.eos {
                            hit_eos = true;
                            self.eos
                        } else {
                            prev
                        }
                    };
                    mixed ^= (tok as u64).wrapping_mul(self.multipliers[pos] as u64);
                }
                let rem = (mixed as i64).rem_euclid(p);
                out.push((rem + off) as i32);
            }
        }
        out
    }
}

/// Resident or disk-backed Engram embedding table.
#[derive(Debug)]
pub struct EngramTable {
    pub weight: Param<Option<Array>>,
    pub disk: Option<Arc<DiskEmbeddingTable>>,
    pub dim: i32,
}
impl_module_params!(EngramTable; weight);

impl EngramTable {
    pub fn new_resident(rows: i32, dim: i32) -> Self {
        let scale = (dim.max(1) as f32).sqrt().recip();
        let weight = random::uniform_range(-scale, scale, &[rows.max(1), dim], Dtype::Float32);
        Self {
            weight: Param::new(Some(weight)),
            disk: None,
            dim,
        }
    }

    pub fn new_placeholder(dim: i32) -> Self {
        Self {
            weight: Param::new(None),
            disk: None,
            dim,
        }
    }

    pub fn attach_disk(&mut self, table: Arc<DiskEmbeddingTable>) {
        self.weight = Param::new(None);
        self.disk = Some(table);
    }

    pub fn lookup_cpu_rows(&self, rows: &[i32]) -> Result<Array, Exception> {
        if let Some(weight) = self.weight.value.as_ref() {
            let ids = Array::from_i32_slice(rows);
            return Ok(weight.take_axis(&ids, 0));
        }
        if let Some(disk) = &self.disk {
            return disk
                .gather(rows)
                .map_err(|e| Exception::custom(format!("engram disk gather failed: {e}")));
        }
        Err(Exception::custom("engram embedding table is not loaded"))
    }
}

/// Per-request streaming state for one Engram layer (kept outside `self`).
#[derive(Debug, Clone, Default)]
pub struct EngramLayerState {
    /// Trailing `ngram_size - 1` token ids `[B, ngram_size - 1]` (`Int32`).
    pub token_ctx: Option<Array>,
    /// Trailing `(kernel - 1) * dilation` gated frames `[B, conv_history, width]`.
    pub conv_state: Option<Array>,
}

/// Multi-order hashed n-gram memory module injected after attention on
/// configured `engram_layers`.
#[derive(Debug)]
pub struct DeepSeekV4Engram {
    pub ngram_embedding: EngramTable,
    pub hash: EngramHash,
    pub key_proj: nn::Linear,
    pub value_proj: nn::Linear,
    pub norm_key: nn::RmsNorm,
    pub norm_query: nn::RmsNorm,
    pub norm_conv: nn::RmsNorm,
    pub conv1d: nn::Conv1d,
    pub hc_mult: i32,
    pub hidden_size: i32,
    /// Lookback frames required by the dilated causal depthwise `Conv1d`.
    pub conv_history: i32,
}
impl_module_params!(DeepSeekV4Engram; ngram_embedding, key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d);

impl DeepSeekV4Engram {
    pub fn new(
        config: &DeepSeekV4Config,
        engram_idx: usize,
        resident_table: bool,
    ) -> Result<Self, Exception> {
        let hidden = config.hidden_size;
        let hc_mult = config.hc_mult.max(1);
        let width = hidden * hc_mult;
        let embed_dim = config.engram_embed_dim();
        let hash = EngramHash::new(config, engram_idx);
        let per_head_dim = (embed_dim / hash.heads().max(1) as i32).max(1);
        let kernel = config.engram_conv_kernel_size.max(1);
        let dilation = config.engram_ngram_size.max(1);

        let ngram_embedding = if resident_table {
            EngramTable::new_resident(hash.rows as i32, per_head_dim)
        } else {
            EngramTable::new_placeholder(per_head_dim)
        };
        let key_proj = nn::LinearBuilder::new(embed_dim, width)
            .bias(false)
            .build()?;
        let value_proj = nn::LinearBuilder::new(embed_dim, hidden)
            .bias(false)
            .build()?;
        let norm_key = nn::RmsNormBuilder::new(hidden)
            .eps(config.rms_norm_eps)
            .build()?;
        let norm_query = nn::RmsNormBuilder::new(hidden)
            .eps(config.rms_norm_eps)
            .build()?;
        let norm_conv = nn::RmsNormBuilder::new(width)
            .eps(config.rms_norm_eps)
            .build()?;
        let conv1d = nn::Conv1dBuilder::new(width, width, kernel)
            .bias(false)
            .groups(width)
            .dilation(dilation)
            .padding(0)
            .build()?;

        Ok(Self {
            ngram_embedding,
            hash,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            hc_mult,
            hidden_size: hidden,
            conv_history: (kernel - 1) * dilation,
        })
    }

    pub fn new_for_loading(config: &DeepSeekV4Config, engram_idx: usize) -> Self {
        let hidden = config.hidden_size;
        let hc_mult = config.hc_mult.max(1);
        let embed_dim = config.engram_embed_dim();
        let hash = EngramHash::new(config, engram_idx);
        let per_head_dim = (embed_dim / hash.heads().max(1) as i32).max(1);
        let kernel = config.engram_conv_kernel_size.max(1);
        let dilation = config.engram_ngram_size.max(1);
        Self {
            ngram_embedding: EngramTable::new_placeholder(per_head_dim),
            hash,
            key_proj: nn::Linear::placeholder(),
            value_proj: nn::Linear::placeholder(),
            norm_key: crate::common::placeholder_rms_norm(config.rms_norm_eps),
            norm_query: crate::common::placeholder_rms_norm(config.rms_norm_eps),
            norm_conv: crate::common::placeholder_rms_norm(config.rms_norm_eps),
            conv1d: nn::Conv1d::new(1, 1, kernel, 1, 0, dilation, 1, false),
            hc_mult,
            hidden_size: hidden,
            conv_history: (kernel - 1) * dilation,
        }
    }

    /// Compute GPU-native hashed row indices `[B, L, H]` (`Int32`) and update
    /// `state.token_ctx` without host readback.
    pub fn hash_rows_gpu(
        &self,
        input_ids: &Array,
        state: Option<&mut EngramLayerState>,
    ) -> Result<Array, Exception> {
        let ctx_len = (self.hash.ngram_size - 1) as i32;
        let ids_2d = if input_ids.ndim() == 1 {
            input_ids.reshape(&[1, -1])
        } else {
            input_ids.clone()
        }
        .as_dtype(Dtype::Int32.as_i32());
        let batch = ids_2d.dim(0);
        let seq = ids_2d.dim(1);

        let prev_ctx = match state.as_ref().and_then(|s| s.token_ctx.as_ref()) {
            Some(c) if c.ndim() == 2 && c.dim(0) == batch && c.dim(1) == ctx_len => {
                c.as_dtype(Dtype::Int32.as_i32())
            }
            _ => {
                let fill = vec![self.hash.eos as i32; (batch as usize) * (ctx_len as usize)];
                Array::from_i32_slice_shaped(&fill, &[batch, ctx_len])
            }
        };
        let history = ops::concatenate_axis(&[&prev_ctx, &ids_2d], 1);
        let multipliers = i64_slice_to_array(&self.hash.multipliers);
        let head_vocab_sizes = i64_slice_to_array(&self.hash.head_vocab_sizes);
        let head_offsets = i64_slice_to_array(&self.hash.head_offsets);
        let rows = ngram_hash_rows(
            &history,
            &multipliers,
            &head_vocab_sizes,
            &head_offsets,
            ctx_len,
            self.hash.ngram_size as i32,
            self.hash.heads_per_ngram as i32,
            self.hash.eos,
        )?;
        if let Some(st) = state {
            let total = history.dim(1);
            st.token_ctx = Some(ops::slice_axis(&history, 1, total - ctx_len, total));
        }
        let _ = seq;
        Ok(rows)
    }

    /// Look up n-gram embeddings `[B, L, H * dim]` using GPU hashing for
    /// resident tables or CPU hashing for disk-backed tables.
    pub fn embed(
        &self,
        input_ids: &Array,
        state: Option<&mut EngramLayerState>,
    ) -> Result<Array, Exception> {
        let ids_2d = if input_ids.ndim() == 1 {
            input_ids.reshape(&[1, -1])
        } else {
            input_ids.clone()
        }
        .as_dtype(Dtype::Int32.as_i32());
        let batch = ids_2d.dim(0);
        let seq = ids_2d.dim(1);
        let embed_w = self.hash.heads() as i32 * self.ngram_embedding.dim;

        if let Some(weight) = self.ngram_embedding.weight.value.as_ref() {
            let rows = self.hash_rows_gpu(&ids_2d, state)?;
            let gathered = weight.take_axis(&rows.reshape(&[-1]), 0);
            return Ok(gathered.reshape(&[batch, seq, embed_w]));
        }

        // Disk-backed path: compute rows on CPU and gather from DiskEmbeddingTable.
        let ctx_len = self.hash.ngram_size - 1;
        ids_2d.eval();
        let flat_ids = ids_2d.as_slice::<i32>();
        let prev: Vec<i64> = match state.as_ref().and_then(|s| s.token_ctx.as_ref()) {
            Some(c) if c.ndim() == 2 && c.dim(0) == batch && c.dim(1) == ctx_len as i32 => {
                c.eval();
                c.as_slice::<i32>().iter().map(|&t| i64::from(t)).collect()
            }
            _ => vec![self.hash.eos; (batch as usize) * ctx_len],
        };
        let mut all_rows = Vec::with_capacity((batch as usize) * (seq as usize) * self.hash.heads());
        let mut next_ctx = Vec::with_capacity((batch as usize) * ctx_len);
        for b in 0..batch as usize {
            let ctx = &prev[b * ctx_len..(b + 1) * ctx_len];
            let toks: Vec<i64> = flat_ids[b * seq as usize..(b + 1) * seq as usize]
                .iter()
                .map(|&t| i64::from(t))
                .collect();
            all_rows.extend(self.hash.rows_for(ctx, &toks));
            let hist: Vec<i64> = ctx.iter().chain(&toks).copied().collect();
            next_ctx.extend(hist[hist.len() - ctx_len..].iter().map(|&t| t as i32));
        }
        if let Some(st) = state {
            st.token_ctx = Some(Array::from_i32_slice_shaped(
                &next_ctx,
                &[batch, ctx_len as i32],
            ));
        }
        let gathered = self.ngram_embedding.lookup_cpu_rows(&all_rows)?;
        Ok(gathered.reshape(&[batch, seq, embed_w]))
    }

    /// Compute the Engram residual contribution for `streams` (`[B, S, M, D]`)
    /// matching the input shape and dtype.
    pub fn forward(
        &self,
        streams: &Array,
        input_ids: &Array,
        mut state: Option<&mut EngramLayerState>,
    ) -> Result<Array, Exception> {
        let orig_shape = streams.shape().to_vec();
        let b = streams.dim(0);
        let s = streams.dim(1);
        let orig_dtype = streams.dtype();
        let m = self.hc_mult;
        let d = self.hidden_size;

        let tok_state = state.as_deref_mut();
        let embeddings = self.embed(input_ids, tok_state)?.as_dtype(orig_dtype.as_i32());

        let grid = [b, s, m, d];
        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&embeddings).reshape(&grid));
        let query = self.norm_query.forward(&streams.reshape(&grid));
        let value = self
            .value_proj
            .forward(&embeddings)
            .reshape(&[b, s, 1, d]);

        let scale = (d as f32).sqrt().recip();
        let dot = key
            .multiply(&query)
            .sum_axis(-1, true)
            .multiply(&Array::from_f32(scale));
        // Signed square-root stabilization before sigmoid gating (matches qwen4_exp).
        let f32_dt = Dtype::Float32.as_i32();
        let dot_f = dot.as_dtype(f32_dt);
        let eps_arr = Array::from_f32(1e-6);
        let gate_mag = ops::maximum(&dot_f.abs(), &eps_arr)
            .sqrt()
            .multiply(&dot_f.sign());
        let gate = ops::sigmoid(&gate_mag).as_dtype(orig_dtype.as_i32());
        let gated = gate.multiply(&value).reshape(&[b, s, m * d]);
        let gated_normed = self.norm_conv.forward(&gated);

        let conv_out = if self.conv_history > 0 {
            let hist_len = self.conv_history;
            let prefix = match state.as_ref().and_then(|st| st.conv_state.as_ref()) {
                Some(prev)
                    if prev.ndim() == 3
                        && prev.dim(0) == b
                        && prev.dim(1) == hist_len
                        && prev.dim(2) == m * d =>
                {
                    prev.as_dtype(orig_dtype.as_i32())
                }
                _ => ops::zeros_dtype(&[b, hist_len, m * d], orig_dtype),
            };
            let padded = ops::concatenate_axis(&[&prefix, &gated_normed], 1);
            if let Some(st) = state {
                let total = padded.dim(1);
                st.conv_state = Some(ops::slice_axis(&padded, 1, total - hist_len, total));
            }
            self.conv1d.forward(&padded)
        } else {
            self.conv1d.forward(&gated_normed)
        };

        let activated = nn::silu(&conv_out).add(&gated);
        Ok(activated.reshape(&orig_shape))
    }
}
