//! Pooling strategies for converting sequence representations to fixed-size embeddings.

use crate::projection::{DenseProjection, PreparedDenseProjection};
use pmetal_runtime::compat::{Array, Dtype, Exception, ops};
/// Pooling modes for sentence embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum PoolingMode {
    /// Mean of all non-padding tokens.
    #[default]
    Mean,
    /// First token (`[CLS]` for BERT, `<s>` for RoBERTa).
    Cls,
    /// Element-wise max across sequence dimension.
    Max,
    /// Last non-padding token (useful for causal models used as embedders).
    LastToken,
    /// Weighted mean with linearly increasing position weights.
    WeightedMean,
    /// Mean sum divided by square root of attended sequence length.
    MeanSqrtLenTokens,
}

impl std::fmt::Display for PoolingMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mean => write!(f, "mean"),
            Self::Cls => write!(f, "cls"),
            Self::Max => write!(f, "max"),
            Self::LastToken => write!(f, "last_token"),
            Self::WeightedMean => write!(f, "weighted_mean"),
            Self::MeanSqrtLenTokens => write!(f, "mean_sqrt_len_tokens"),
        }
    }
}

impl std::str::FromStr for PoolingMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "cls" => Ok(Self::Cls),
            "max" => Ok(Self::Max),
            "last" | "last_token" | "lasttoken" | "last-token" => Ok(Self::LastToken),
            "weighted" | "weighted_mean" | "weightedmean" | "weighted-mean" => {
                Ok(Self::WeightedMean)
            }
            "mean_sqrt_len_tokens" | "mean_sqrt_len" => Ok(Self::MeanSqrtLenTokens),
            _ => Err(format!("unknown pooling mode {value:?}")),
        }
    }
}

// Legacy boolean flags have a defined output order. Modern lists carry
// their own order, which is significant for the next linear layer.
const POOLING_FLAGS: [(&str, PoolingMode); 6] = [
    ("pooling_mode_cls_token", PoolingMode::Cls),
    ("pooling_mode_max_tokens", PoolingMode::Max),
    ("pooling_mode_mean_tokens", PoolingMode::Mean),
    (
        "pooling_mode_mean_sqrt_len_tokens",
        PoolingMode::MeanSqrtLenTokens,
    ),
    (
        "pooling_mode_weightedmean_tokens",
        PoolingMode::WeightedMean,
    ),
    ("pooling_mode_lasttoken", PoolingMode::LastToken),
];

/// How a sentence-transformers model turns encoder states into its embedding,
/// as `modules.json` and the pooling module's `config.json` describe it.
///
/// A sentence-transformers directory is a pipeline of modules: the encoder,
/// then a [`Pooling`](PoolingMode) module and usually a `Normalize`. The encoder
/// alone gives per-token states; which pooling the model was trained with is
/// written down only here, and pooling a model the wrong way (CLS for a
/// mean-pooled model) gives embeddings that are plausible and wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentenceTransformerConfig {
    /// Where the encoder's `config.json` and weights are, relative to the
    /// model directory (`""` for the directory itself, or `0_Transformer`).
    pub transformer_path: String,
    /// The pooling the model was trained with.
    pub pooling: PoolingMode,
    /// Whether the pooled vector is L2-normalized (a `Normalize` module).
    pub normalize: bool,
    /// The longest input the model was trained for, from
    /// `sentence_bert_config.json`.
    pub max_seq_length: Option<usize>,
}

/// A checkpoint's inference pipeline after the transformer trunk.
/// Load once and share between requests. Modes are in output column order.
#[derive(Debug)]
pub struct SentenceTransformerPipeline<P = DenseProjection> {
    config: SentenceTransformerConfig,
    modes: Vec<PoolingMode>,
    projection: Vec<P>,
    include_prompt: bool,
}

impl SentenceTransformerPipeline {
    /// Build a single-pooling pipeline for a bare encoder.
    pub fn new(config: SentenceTransformerConfig) -> Self {
        Self {
            modes: vec![config.pooling],
            config,
            projection: Vec::new(),
            include_prompt: true,
        }
    }

    /// Cache the Dense arrays on the current worker for repeated inference
    /// or training. The prepared head owns its arrays independently of this
    /// shareable checkpoint and of any other workers.
    pub fn prepare(&self) -> Result<PreparedSentenceTransformerPipeline, Exception> {
        Ok(PreparedSentenceTransformerPipeline {
            config: self.config.clone(),
            modes: self.modes.clone(),
            projection: self
                .projection
                .iter()
                .map(DenseProjection::prepare)
                .collect::<Result<_, _>>()?,
            include_prompt: self.include_prompt,
        })
    }
}

/// Worker-local pipeline whose trainable parameters are named
/// `projection.0.linear.weight`, `projection.0.linear.bias` and so on.
pub type PreparedSentenceTransformerPipeline = SentenceTransformerPipeline<PreparedDenseProjection>;
pmetal_runtime::impl_module_params!(PreparedSentenceTransformerPipeline; projection);

/// A Dense module stored in a shareable checkpoint or on a runtime worker.
pub trait SentenceProjection {
    /// Number of input columns expected from the preceding module.
    fn input_dim(&self) -> usize;
    /// Number of columns after the projection.
    fn output_dim(&self) -> usize;
    /// Apply the projection and its optional residual connection.
    fn forward(&self, x: &Array) -> Result<Array, Exception>;
    /// Export a Dense module, preserving its activation and current weights.
    fn write_module(&self, target: &std::path::Path) -> std::io::Result<()>;
}

impl SentenceProjection for DenseProjection {
    fn input_dim(&self) -> usize {
        self.input_dim()
    }
    fn output_dim(&self) -> usize {
        self.output_dim()
    }
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        self.forward(x)
    }
    fn write_module(&self, target: &std::path::Path) -> std::io::Result<()> {
        if target.canonicalize()? == self.source {
            return Err(std::io::Error::other(
                "cannot overwrite the source projection",
            ));
        }
        for file in ["config.json", "model.safetensors"] {
            std::fs::copy(self.source.join(file), target.join(file))?;
        }
        Ok(())
    }
}

impl SentenceProjection for PreparedDenseProjection {
    fn input_dim(&self) -> usize {
        self.input_dim()
    }
    fn output_dim(&self) -> usize {
        self.output_dim()
    }
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        self.forward(x)
    }
    fn write_module(&self, target: &std::path::Path) -> std::io::Result<()> {
        self.save(target)
    }
}

impl<P: SentenceProjection> SentenceTransformerPipeline<P> {
    /// Whether the pooling output passes through learned Dense layers.
    pub fn has_projections(&self) -> bool {
        !self.projection.is_empty()
    }

    /// Dense (input, output) widths in execution order.
    pub fn projection_dimensions(&self) -> Vec<(usize, usize)> {
        self.projection
            .iter()
            .map(|p| (p.input_dim(), p.output_dim()))
            .collect()
    }

    /// Apply a training or serving override only if it preserves the input
    /// contract of any learned projection.
    pub fn set_pooling(&mut self, mode: PoolingMode) -> Result<(), Exception> {
        if mode != self.config.pooling && !self.allows_pooling_override() {
            return Err(Exception::custom(
                "cannot override pooling on a multi-branch or projected model",
            ));
        }
        self.modes[0] = mode;
        self.config.pooling = mode;
        Ok(())
    }

    /// Export the head. A prepared head saves its current weights in f32.
    /// An unprepared head copies the original files at checkpoint precision.
    /// The caller writes the encoder and its sequence limit.
    pub fn write_head(
        &self,
        output: &std::path::Path,
        hidden_size: usize,
        normalize: bool,
    ) -> std::io::Result<()> {
        use serde_json::json;
        use std::fs;
        let width = hidden_size
            .checked_mul(self.modes.len())
            .filter(|&w| w > 0 && w <= i32::MAX as usize)
            .ok_or_else(|| std::io::Error::other("invalid pooled width"))?;
        if self
            .projection
            .first()
            .is_some_and(|p| p.input_dim() != width)
        {
            return Err(std::io::Error::other(
                "pooled width does not match first Dense projection",
            ));
        }
        let mut config = self.config.clone();
        config.transformer_path.clear();
        config.normalize = false;
        let (mut modules, mut pooling) = config.pipeline_metadata(hidden_size);
        pooling["include_prompt"] = self.include_prompt.into();
        if self.modes.len() > 1 {
            // Write modern names in their original order. Keep the legacy
            // flags in sync for readers which understand only those.
            let names = self
                .modes
                .iter()
                .map(|mode| match mode {
                    PoolingMode::LastToken => "lasttoken".to_string(),
                    PoolingMode::WeightedMean => "weightedmean".to_string(),
                    other => other.to_string(),
                })
                .collect::<Vec<_>>();
            pooling["pooling_mode"] = json!(names);
            for (key, mode) in POOLING_FLAGS {
                pooling[key] = self.modes.contains(&mode).into();
            }
        }
        let list = modules
            .as_array_mut()
            .expect("pipeline_metadata builds an array");
        for projection in &self.projection {
            let idx = list.len();
            let path = format!("{idx}_Dense");
            let target = output.join(&path);
            fs::create_dir_all(&target)?;
            projection.write_module(&target)?;
            list.push(json!({"idx":idx,"name":idx.to_string(),"path":path,"type":"sentence_transformers.models.Dense"}));
        }
        if normalize {
            let idx = list.len();
            list.push(json!({"idx":idx,"name":idx.to_string(),"path":format!("{idx}_Normalize"),"type":"sentence_transformers.models.Normalize"}));
        }
        let pool_dir = output.join("1_Pooling");
        fs::create_dir_all(&pool_dir)?;
        fs::write(
            pool_dir.join("config.json"),
            serde_json::to_vec_pretty(&pooling)?,
        )?;
        fs::write(
            output.join("modules.json"),
            serde_json::to_vec_pretty(&modules)?,
        )
    }

    /// Encoder location, first pooling mode, normalization and context limit.
    pub fn config(&self) -> &SentenceTransformerConfig {
        &self.config
    }

    /// Ordered pooling modes, including all branches of concatenated pooling.
    pub fn modes(&self) -> &[PoolingMode] {
        &self.modes
    }

    /// Whether prompt positions participate in pooling.
    pub fn include_prompt(&self) -> bool {
        self.include_prompt
    }

    /// Changing the pooling of a trained projection would change its input semantics.
    pub fn allows_pooling_override(&self) -> bool {
        self.modes.len() == 1 && self.projection.is_empty()
    }

    /// Pool and project. The caller can then apply dimensional truncation
    /// and normalization in a single pass. Exclude prompt positions from
    /// the pooling mask when requested by the checkpoint.
    pub fn project(&self, hidden: &Array, mask: &Array) -> Result<Array, Exception> {
        let mut pooled = if self.modes.len() == 1 {
            pool(hidden, mask, self.modes[0])?
        } else {
            let parts = self
                .modes
                .iter()
                .map(|&mode| pool(hidden, mask, mode))
                .collect::<Result<Vec<_>, _>>()?;
            ops::concatenate_axis(&parts.iter().collect::<Vec<_>>(), 1)
        };
        for projection in &self.projection {
            pooled = projection.forward(&pooled)?;
        }
        Ok(pooled)
    }

    /// Run the complete pipeline, including the optional Normalize module.
    pub fn forward(&self, hidden: &Array, mask: &Array) -> Result<Array, Exception> {
        let output = self.project(hidden, mask)?;
        if self.config.normalize {
            normalize_embeddings(&output)
        } else {
            Ok(output)
        }
    }
}

impl SentenceTransformerPipeline {
    /// Read a Transformer → Pooling → optional Dense layers → optional Normalize pipeline.
    pub fn from_dir(dir: &std::path::Path) -> Result<Option<Self>, Exception> {
        Self::read(dir, false)
    }

    fn read(dir: &std::path::Path, single_only: bool) -> Result<Option<Self>, Exception> {
        let read = |path: std::path::PathBuf| -> Result<Option<serde_json::Value>, Exception> {
            match std::fs::read_to_string(&path) {
                Ok(text) => serde_json::from_str(&text)
                    .map(Some)
                    .map_err(|e| Exception::custom(format!("{}: {e}", path.display()))),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(Exception::custom(format!("{}: {e}", path.display()))),
            }
        };
        let Some(modules) = read(dir.join("modules.json"))? else {
            return Ok(None);
        };
        let modules = modules
            .as_array()
            .ok_or_else(|| Exception::custom("modules.json is not a list"))?;

        let mut transformer_path = None;
        let mut pooling = None;
        let mut normalize = false;
        let mut include_prompt = true;
        let mut projections = Vec::new();
        let mut width = None;
        for module in modules {
            let kind = module["type"].as_str().unwrap_or_default();
            let path = module["path"]
                .as_str()
                .ok_or_else(|| Exception::custom("modules.json: missing module path"))?;
            if !path.is_empty() && !pmetal_core::safetensors_index::is_safe_relative_path(path) {
                return Err(Exception::custom(format!(
                    "modules.json: unsafe module path {path:?}"
                )));
            }
            match kind.rsplit('.').next().unwrap_or_default() {
                "Transformer" if transformer_path.is_none() => {
                    transformer_path = Some(path.to_string())
                }
                "Pooling" if transformer_path.is_some() && pooling.is_none() => {
                    let config = read(dir.join(path).join("config.json"))?.ok_or_else(|| {
                        Exception::custom(format!(
                            "modules.json names {path}/config.json, which is missing"
                        ))
                    })?;
                    let modes = Self::pooling_modes(&config)?;
                    if single_only && modes.len() > 1 {
                        return Err(Exception::custom(
                            "this checkpoint concatenates poolings; use SentenceTransformerPipeline for inference",
                        ));
                    }
                    if let Some(value) = config.get("include_prompt") {
                        include_prompt = value
                            .as_bool()
                            .ok_or_else(|| Exception::custom("include_prompt must be boolean"))?;
                    }
                    if let Some(value) = config
                        .get("embedding_dimension")
                        .or_else(|| config.get("word_embedding_dimension"))
                    {
                        width = Some(
                            value
                                .as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .and_then(|n| n.checked_mul(modes.len()))
                                .filter(|&n| n > 0 && n <= i32::MAX as usize)
                                .ok_or_else(|| {
                                    Exception::custom("invalid pooling embedding dimension")
                                })?,
                        );
                    }
                    pooling = Some(modes);
                }
                "Dense" if pooling.is_some() && !normalize && !path.is_empty() => {
                    if single_only {
                        return Err(Exception::custom(
                            "Dense requires SentenceTransformerPipeline for inference",
                        ));
                    }
                    let projection = DenseProjection::from_dir(&dir.join(path))?;
                    if width.is_some_and(|n| n != projection.input_dim()) {
                        return Err(Exception::custom(format!(
                            "Dense module {path} expects {} inputs, previous module produces {width:?}",
                            projection.input_dim()
                        )));
                    }
                    width = Some(projection.output_dim());
                    projections.push(projection);
                }
                "Normalize" if pooling.is_some() && !normalize => normalize = true,
                "Transformer" | "Pooling" | "Normalize" => {
                    return Err(Exception::custom(format!(
                        "modules.json: duplicate or out-of-order module {kind}"
                    )));
                }
                other => {
                    return Err(Exception::custom(format!(
                        "sentence-transformers module {other:?} ({kind}) is not implemented; \
                         embeddings from this pipeline would differ from the published model's"
                    )));
                }
            }
        }
        let transformer_path = transformer_path
            .ok_or_else(|| Exception::custom("modules.json has no Transformer module"))?;
        let mut limits = read(
            dir.join(&transformer_path)
                .join("sentence_bert_config.json"),
        )?;
        if limits.is_none() && !transformer_path.is_empty() {
            limits = read(dir.join("sentence_bert_config.json"))?;
        }
        let max_seq_length = match limits.as_ref().and_then(|c| c.get("max_seq_length")) {
            None | Some(serde_json::Value::Null) => None,
            Some(n) => Some(
                n.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        Exception::custom("max_seq_length must be a positive integer")
                    })?,
            ),
        };
        let modes =
            pooling.ok_or_else(|| Exception::custom("modules.json has no Pooling module"))?;
        Ok(Some(Self {
            config: SentenceTransformerConfig {
                transformer_path,
                pooling: modes[0],
                normalize,
                max_seq_length,
            },
            modes,
            projection: projections,
            include_prompt,
        }))
    }

    fn pooling_modes(config: &serde_json::Value) -> Result<Vec<PoolingMode>, Exception> {
        let parse = |value: &serde_json::Value| {
            value
                .as_str()
                .ok_or_else(|| Exception::custom("expected a pooling mode name"))?
                .parse::<PoolingMode>()
                .map_err(Exception::custom)
        };
        let modes = match config.get("pooling_mode") {
            Some(serde_json::Value::Array(list)) => {
                list.iter().map(parse).collect::<Result<Vec<_>, _>>()?
            }
            Some(value) => vec![parse(value)?],
            None => {
                let mut selected = Vec::new();
                for (key, mode) in POOLING_FLAGS {
                    if let Some(flag) = config.get(key)
                        && flag
                            .as_bool()
                            .ok_or_else(|| Exception::custom(format!("{key} must be boolean")))?
                    {
                        selected.push(mode);
                    }
                }
                selected
            }
        };
        if modes.is_empty() {
            return Err(Exception::custom(
                "the pooling module selects no pooling mode",
            ));
        }
        if modes
            .iter()
            .enumerate()
            .any(|(i, mode)| modes[..i].contains(mode))
        {
            return Err(Exception::custom("duplicate pooling mode"));
        }
        Ok(modes)
    }
}

impl SentenceTransformerConfig {
    /// Read a single-pool encoder for training. For inference with concatenated
    /// pooling or Dense projections, use [`SentenceTransformerPipeline`].
    pub fn from_dir(dir: &std::path::Path) -> Result<Option<Self>, Exception> {
        Ok(SentenceTransformerPipeline::read(dir, true)?.map(|pipeline| pipeline.config))
    }

    /// The pipeline metadata for an exported encoder, including the actual
    /// training overrides instead of the source model's pooling defaults.
    pub fn pipeline_metadata(&self, hidden_size: usize) -> (serde_json::Value, serde_json::Value) {
        let mut modules = vec![
            serde_json::json!({"idx":0, "name":"0", "path":self.transformer_path, "type":"sentence_transformers.models.Transformer"}),
            serde_json::json!({"idx":1, "name":"1", "path":"1_Pooling", "type":"sentence_transformers.models.Pooling"}),
        ];
        if self.normalize {
            modules.push(serde_json::json!({"idx":2, "name":"2", "path":"2_Normalize", "type":"sentence_transformers.models.Normalize"}));
        }
        let mut pooling = serde_json::json!({"word_embedding_dimension":hidden_size});
        for (flag, mode) in POOLING_FLAGS {
            pooling[flag] = (self.pooling == mode).into();
        }
        (serde_json::Value::Array(modules), pooling)
    }
}

/// Pool sequence hidden states into a single embedding vector.
///
/// The arithmetic runs in f32 whatever the model's dtype and the result is cast
/// back to it: summing a long sequence, or weighting positions up to the
/// sequence length, loses real precision in bf16 (257 is not representable),
/// and an f32 scalar mixed into bf16 operands silently promotes the whole
/// result to f32.
///
/// # Arguments
/// * `hidden_states` - `[batch, seq_len, hidden_dim]`
/// * `attention_mask` - `[batch, seq_len]` (1 for real tokens, 0 for padding)
/// * `mode` - Pooling strategy
///
/// # Returns
/// Embedding tensor `[batch, hidden_dim]`, in the dtype of `hidden_states`.
pub fn pool(
    hidden_states: &Array,
    attention_mask: &Array,
    mode: PoolingMode,
) -> Result<Array, Exception> {
    let shape = hidden_states.shape();
    if shape.len() != 3 || shape.iter().any(|&v| v <= 0) || attention_mask.shape() != &shape[..2] {
        return Err(Exception::custom(format!(
            "pooling requires nonempty [batch, sequence, width] states and matching [batch, sequence] mask, got {shape:?} and {:?}",
            attention_mask.shape()
        )));
    }
    let batch = hidden_states.dim(0);
    let seq_len = hidden_states.dim(1);
    let out_dtype = hidden_states.dtype().as_i32();
    let f32_dtype = Dtype::Float32.as_i32();
    // CLS and last-token only gather rows. Avoid widening the whole
    // sequence before gathering a single vector from each example.
    let hidden = match mode {
        PoolingMode::Cls | PoolingMode::LastToken => hidden_states.clone(),
        _ => hidden_states.as_dtype(f32_dtype),
    };
    // `[batch, seq_len, 1]`, 1.0 where a real token sits.
    let mask = attention_mask
        .reshape(&[batch, seq_len, 1])
        .as_dtype(f32_dtype);
    let tiny = Array::from_f32(1e-9);
    // Multiplying padding by zero cannot suppress NaN or infinity.
    let masked_sum = |values: &Array| {
        let zero = Array::from_f32(0.0);
        ops::where_fn(&mask.gt(&zero), values, &zero).sum_axes(&[1], false)
    };

    let pooled = match mode {
        PoolingMode::Mean => {
            let sum = masked_sum(&hidden);
            let count = ops::maximum(&mask.sum_axes(&[1], false), &tiny);
            sum.divide(&count)
        }
        PoolingMode::Max => {
            // Addition cannot mask a NaN or a very large padding state.
            let zero = Array::from_f32(0.0);
            let masked = ops::where_fn(
                &mask.gt(&zero),
                &hidden,
                &Array::from_f32(f32::NEG_INFINITY),
            );
            ops::where_fn(
                &mask.max_axis(1, false).gt(&zero),
                &masked.max_axis(1, false),
                &zero,
            )
        }
        PoolingMode::Cls | PoolingMode::LastToken => {
            let attended = attention_mask.as_dtype(Dtype::Int32.as_i32());
            let position = if mode == PoolingMode::Cls {
                ops::argmax(&attended, 1).as_dtype(Dtype::Int32.as_i32())
            } else {
                let positions = ops::arange(seq_len, Dtype::Int32).reshape(&[1, seq_len]);
                ops::where_fn(
                    &attended.gt(&Array::from_int(0)),
                    &positions,
                    &Array::from_int(0),
                )
                .max_axis(1, false)
            };
            let indices = ops::broadcast_to(
                &position.reshape(&[batch, 1, 1]),
                &[batch, 1, hidden.dim(2)],
            );
            let selected = hidden.take_along_axis(&indices, 1).squeeze_axes(&[1]);
            let any = attended.max_axis(1, true).gt(&Array::from_int(0));
            ops::where_fn(&any, &selected, &ops::zeros_like(&selected))
        }
        PoolingMode::WeightedMean => {
            // Linearly increasing weights: position i gets weight (i+1)
            let weights = ops::arange(seq_len, Dtype::Float32)
                .add(&Array::from_f32(1.0))
                .reshape(&[1, seq_len, 1]);
            let sum = masked_sum(&hidden.multiply(&weights));
            let weight_sum = ops::maximum(&weights.multiply(&mask).sum_axes(&[1], false), &tiny);
            sum.divide(&weight_sum)
        }
        PoolingMode::MeanSqrtLenTokens => {
            let sum = masked_sum(&hidden);
            let denom = ops::maximum(&mask.sum_axes(&[1], false), &tiny).sqrt();
            sum.divide(&denom)
        }
    };
    Ok(pooled.as_dtype(out_dtype))
}

/// L2-normalize embeddings along the last axis.
///
/// Computed in f32 and returned in the dtype of `embeddings`.
///
/// # Arguments
/// * `embeddings` - `[batch, dim]`
///
/// # Returns
/// Unit-normalized embeddings `[batch, dim]`
pub fn normalize_embeddings(embeddings: &Array) -> Result<Array, Exception> {
    let wide = embeddings.as_dtype(Dtype::Float32.as_i32());
    let norm = wide.square().sum_axes(&[-1], true).sqrt();
    let norm = ops::maximum(&norm, &Array::from_f32(1e-12));
    Ok(wide.divide(&norm).as_dtype(embeddings.dtype().as_i32()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_hidden(batch: i32, seq: i32, dim: i32) -> Array {
        Array::from_slice(
            &vec![1.0f32; (batch * seq * dim) as usize],
            &[batch, seq, dim],
        )
    }

    #[test]
    fn test_mean_pooling_no_padding() {
        let hidden = make_hidden(2, 4, 8);
        let mask = Array::from_slice(&[1i32, 1, 1, 1, 1, 1, 1, 1], &[2, 4]);
        let out = pool(&hidden, &mask, PoolingMode::Mean).unwrap();
        out.eval().unwrap();
        assert_eq!(out.shape(), &[2, 8]);
        // Mean of all-ones is 1.0 — check first element
        let v: f32 = out.flatten(0, -1).index(0).item();
        assert!((v - 1.0).abs() < 1e-5, "expected 1.0, got {}", v);
    }

    #[test]
    fn test_cls_pooling() {
        let batch = 2i32;
        let seq = 4i32;
        let dim = 8i32;
        let mut data = vec![1.0f32; (batch * seq * dim) as usize];
        for b in 0..batch as usize {
            for d in 0..dim as usize {
                data[b * seq as usize * dim as usize + d] = 2.0;
            }
        }
        let hidden = Array::from_slice(&data, &[batch, seq, dim]);
        let mask = Array::from_slice(&[1i32, 1, 1, 1, 1, 1, 1, 1], &[2, 4]);
        let out = pool(&hidden, &mask, PoolingMode::Cls).unwrap();
        out.eval().unwrap();
        assert_eq!(out.shape(), &[2, 8]);
        let v: f32 = out.flatten(0, -1).index(0).item();
        assert!((v - 2.0).abs() < 1e-5, "expected 2.0, got {}", v);
    }

    /// `[batch, seq, 1]` hidden states whose value at position `p` is `p`, so a
    /// pooled value names the position it came from.
    fn positional(batch: i32, seq: i32) -> Array {
        let values: Vec<f32> = (0..batch * seq).map(|i| (i % seq) as f32).collect();
        Array::from_slice(&values, &[batch, seq, 1])
    }

    fn values(array: &Array) -> Vec<f32> {
        let n = array.size();
        let mut array = array.as_dtype(Dtype::Float32.as_i32());
        array.to_f32_vec(n).unwrap()
    }

    /// ⚠️ The last token is the last *attended* one, wherever the padding is.
    /// Qwen3-Embedding (and every other last-token embedder) pads on the left,
    /// where `count - 1` indexes a pad position instead of the final token.
    #[test]
    fn last_token_pooling_handles_left_and_right_padding() {
        let hidden = positional(3, 5);
        let mask = Array::from_slice(
            &[
                0i32, 0, 1, 1, 1, // left-padded: last real token is position 4
                1, 1, 1, 0, 0, // right-padded: position 2
                1, 1, 1, 1, 1, // unpadded: position 4
            ],
            &[3, 5],
        );
        let pooled = pool(&hidden, &mask, PoolingMode::LastToken).unwrap();
        assert_eq!(pooled.shape(), &[3, 1]);
        assert_eq!(values(&pooled), vec![4.0, 2.0, 4.0]);
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    /// A row with nothing attended returns zero without reading out of bounds.
    #[test]
    fn last_token_pooling_of_an_empty_row_stays_in_bounds() {
        let hidden = positional(1, 4);
        let mask = Array::from_slice(&[0i32, 0, 0, 0], &[1, 4]);
        let pooled = pool(&hidden, &mask, PoolingMode::LastToken).unwrap();
        assert_eq!(values(&pooled), vec![0.0]);
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    /// Pooling a bf16 model's states must hand back bf16, not an f32 the
    /// scalars promoted it to.
    #[test]
    fn pooling_keeps_the_dtype_of_the_hidden_states() {
        let hidden = positional(2, 4).as_dtype(Dtype::Bfloat16.as_i32());
        let mask = Array::from_slice(&[1i32, 1, 1, 0, 1, 1, 1, 1], &[2, 4]);
        for mode in [
            PoolingMode::Mean,
            PoolingMode::Cls,
            PoolingMode::Max,
            PoolingMode::LastToken,
            PoolingMode::WeightedMean,
        ] {
            let pooled = pool(&hidden, &mask, mode).unwrap();
            assert_eq!(pooled.dtype(), Dtype::Bfloat16, "{mode}");
        }
        let normed = normalize_embeddings(&hidden.reshape(&[2, 4])).unwrap();
        assert_eq!(normed.dtype(), Dtype::Bfloat16);
        pmetal_runtime::check_unobserved_error().unwrap();
    }

    /// Mean and weighted-mean over a long bf16 sequence accumulate in f32: the
    /// position weights 1..=seq are not all representable in bf16 (257 is not),
    /// so weighting in the model dtype shifts the answer.
    #[test]
    fn weighted_mean_is_exact_over_a_long_bf16_sequence() {
        let seq = 600;
        let hidden = Array::from_slice(&vec![1.0f32; seq as usize], &[1, seq, 1])
            .as_dtype(Dtype::Bfloat16.as_i32());
        let mask = Array::from_slice(&vec![1i32; seq as usize], &[1, seq]);
        let pooled = pool(&hidden, &mask, PoolingMode::WeightedMean).unwrap();
        // Every state is 1, so any weighting of them is 1.
        assert_eq!(values(&pooled), vec![1.0]);
        let mean = pool(&hidden, &mask, PoolingMode::Mean).unwrap();
        assert_eq!(values(&mean), vec![1.0]);
    }

    #[test]
    fn mean_and_weighted_mean_skip_padding() {
        let hidden = positional(1, 4); // 0 1 2 3
        let mask = Array::from_slice(&[1i32, 1, 0, 0], &[1, 4]);
        let mean = values(&pool(&hidden, &mask, PoolingMode::Mean).unwrap());
        assert!((mean[0] - 0.5).abs() < 1e-6, "{mean:?}");
        // Weights 1 and 2 on states 0 and 1: (0*1 + 1*2) / (1 + 2).
        let weighted = values(&pool(&hidden, &mask, PoolingMode::WeightedMean).unwrap());
        assert!((weighted[0] - 2.0 / 3.0).abs() < 1e-6, "{weighted:?}");
    }

    #[test]
    fn max_pooling_ignores_padding() {
        let hidden = positional(1, 4);
        let mask = Array::from_slice(&[1i32, 1, 0, 0], &[1, 4]);
        let pooled = pool(&hidden, &mask, PoolingMode::Max).unwrap();
        assert_eq!(values(&pooled), vec![1.0]);
    }

    /// A sentence-transformers directory with the given module list, pooling
    /// flags and (optionally) max length.
    fn st_dir(modules: &str, pooling: &str, max_seq: Option<usize>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("modules.json"), modules).unwrap();
        std::fs::create_dir(dir.path().join("1_Pooling")).unwrap();
        std::fs::write(dir.path().join("1_Pooling/config.json"), pooling).unwrap();
        if let Some(n) = max_seq {
            std::fs::write(
                dir.path().join("sentence_bert_config.json"),
                format!(r#"{{"max_seq_length": {n}, "do_lower_case": false}}"#),
            )
            .unwrap();
        }
        dir
    }

    const MINILM_MODULES: &str = r#"[
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}
    ]"#;

    /// The layout `sentence-transformers/all-MiniLM-L6-v2` ships: mean pooling,
    /// then normalization, a 256-token limit.
    #[test]
    fn a_sentence_transformers_directory_names_its_pooling() {
        let dir = st_dir(
            MINILM_MODULES,
            r#"{"word_embedding_dimension": 384, "pooling_mode_cls_token": false,
                "pooling_mode_mean_tokens": true, "pooling_mode_max_tokens": false,
                "pooling_mode_mean_sqrt_len_tokens": false}"#,
            Some(256),
        );
        let config = SentenceTransformerConfig::from_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(
            config,
            SentenceTransformerConfig {
                transformer_path: String::new(),
                pooling: PoolingMode::Mean,
                normalize: true,
                max_seq_length: Some(256),
            }
        );
    }

    #[test]
    fn cls_pooling_without_a_normalize_module_and_a_transformer_subdirectory() {
        let dir = st_dir(
            r#"[{"idx": 0, "name": "0", "path": "0_Transformer",
                 "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "1_Pooling",
                 "type": "sentence_transformers.models.Pooling"}]"#,
            r#"{"pooling_mode_cls_token": true}"#,
            None,
        );
        let config = SentenceTransformerConfig::from_dir(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(config.pooling, PoolingMode::Cls);
        assert!(!config.normalize);
        assert_eq!(config.transformer_path, "0_Transformer");
        assert_eq!(config.max_seq_length, None);
    }

    #[test]
    fn a_directory_without_modules_json_is_not_a_sentence_transformers_model() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            SentenceTransformerConfig::from_dir(dir.path()).unwrap(),
            None
        );
    }

    #[test]
    fn pipeline_preserves_explicit_and_legacy_branch_order_and_masks() {
        let hidden = Array::from_slice(&[f32::NAN, 2., 6., 4.], &[1, 4, 1]);
        let mask = Array::from_slice(&[0i32, 1, 1, 1], &[1, 4]);
        for (config, expected) in [
            (
                r#"{"pooling_mode":["lasttoken","mean","cls","max"]}"#,
                [4., 4., 2., 6.],
            ),
            (
                r#"{"pooling_mode_mean_tokens":true,"pooling_mode_max_tokens":true,"pooling_mode_cls_token":true,"pooling_mode_lasttoken":true}"#,
                [2., 6., 4., 4.],
            ),
        ] {
            let dir = st_dir(MINILM_MODULES, config, None);
            let pipeline = SentenceTransformerPipeline::from_dir(dir.path())
                .unwrap()
                .unwrap();
            assert_eq!(values(&pipeline.project(&hidden, &mask).unwrap()), expected);
            let normalized = values(&pipeline.forward(&hidden, &mask).unwrap());
            for (value, raw) in normalized.iter().zip(expected) {
                assert!((value - raw / 72f32.sqrt()).abs() < 1e-6);
            }
        }
        for invalid in [
            r#"{"pooling_mode":[]}"#,
            r#"{"pooling_mode":["mean","mean"]}"#,
            r#"{"pooling_mode_mean_tokens":"yes"}"#,
        ] {
            let dir = st_dir(MINILM_MODULES, invalid, None);
            assert!(SentenceTransformerPipeline::from_dir(dir.path()).is_err());
        }
    }

    fn projected_checkpoint() -> tempfile::TempDir {
        use safetensors::tensor::{Dtype as Storage, TensorView, serialize_to_file};
        let modules = r#"[{"type":"Transformer","path":""},{"type":"Pooling","path":"1_Pooling"},
            {"type":"Dense","path":"2_Dense"},{"type":"Normalize","path":"3_Normalize"}]"#;
        let dir = st_dir(
            modules,
            r#"{"embedding_dimension":1,"pooling_mode":["max","cls"]}"#,
            None,
        );
        let dense = dir.path().join("2_Dense");
        std::fs::create_dir(&dense).unwrap();
        std::fs::write(
            dense.join("config.json"),
            r#"{"in_features":2,"out_features":2,"bias":false,"activation_function":null}"#,
        )
        .unwrap();
        let data: Vec<_> = [1f32, -1., 0., 2.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let matrix = TensorView::new(Storage::F32, vec![2, 2], &data).unwrap();
        serialize_to_file(
            [("linear.weight", matrix)],
            None,
            &dense.join("model.safetensors"),
        )
        .unwrap();
        dir
    }

    #[test]
    fn prepared_projection_trains_and_exports_without_source_files() {
        use pmetal_runtime::compat::{ModuleParameters, ModuleParametersExt, nn};
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SentenceTransformerPipeline>();
        let dir = projected_checkpoint();
        let original = SentenceTransformerPipeline::from_dir(dir.path())
            .unwrap()
            .unwrap();
        let mut prepared = original.prepare().unwrap();
        drop(dir);
        assert_eq!(prepared.projection_dimensions(), [(2, 2)]);
        let hidden = Array::from_slice(&[2f32, 5.], &[1, 2, 1]);
        let mask = Array::from_slice(&[1i32, 1], &[1, 2]);
        let name = "projection.0.linear.weight";
        assert_eq!(prepared.num_parameters(), 1);
        prepared.freeze_parameters(true);
        assert!(prepared.flatten_trainable_params().is_empty());
        prepared.unfreeze_parameters(true);
        assert!(prepared.flatten_trainable_params().contains_key(name));
        let (loss, gradients) =
            nn::value_and_grad(|head: &mut PreparedSentenceTransformerPipeline, ()| {
                Ok(head.project(&hidden, &mask)?.sum_all())
            })(&mut prepared, ())
            .unwrap();
        assert_eq!(values(&loss), [7.]);
        assert_eq!(values(&gradients[name]), [5., 2., 5., 2.]);
        *prepared.flatten_params_mut().remove(name).unwrap() =
            Array::from_slice(&[1f32, 0., 0., 1.], &[2, 2]);
        assert_eq!(values(&prepared.project(&hidden, &mask).unwrap()), [5., 2.]);
        assert_eq!(values(&original.project(&hidden, &mask).unwrap()), [3., 4.]);
        let exported = tempfile::tempdir().unwrap();
        assert!(prepared.write_head(exported.path(), 2, false).is_err());
        prepared.write_head(exported.path(), 1, false).unwrap();
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(exported.path().join("2_Dense/config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            config["activation_function"],
            "torch.nn.modules.linear.Identity"
        );
        assert!(config.get("use_residual").is_none());
        let restored = SentenceTransformerPipeline::from_dir(exported.path())
            .unwrap()
            .unwrap();
        assert_eq!(values(&restored.forward(&hidden, &mask).unwrap()), [5., 2.]);
        *prepared.flatten_params_mut().remove(name).unwrap() =
            Array::from_slice(&[f32::NAN; 4], &[2, 2]);
        assert!(prepared.write_head(exported.path(), 1, false).is_err());
        let restored = SentenceTransformerPipeline::from_dir(exported.path())
            .unwrap()
            .unwrap();
        assert_eq!(values(&restored.forward(&hidden, &mask).unwrap()), [5., 2.]);
    }

    #[test]
    fn projection_sees_the_concatenated_width_before_normalize() {
        let dir = projected_checkpoint();
        let pipeline = SentenceTransformerPipeline::from_dir(dir.path())
            .unwrap()
            .unwrap();
        let hidden = Array::from_slice(&[2f32, 5.], &[1, 2, 1]);
        let mask = Array::from_slice(&[1i32, 1], &[1, 2]);
        assert_eq!(values(&pipeline.project(&hidden, &mask).unwrap()), [3., 4.]);
        let exported = tempfile::tempdir().unwrap();
        pipeline.write_head(exported.path(), 1, true).unwrap();
        let restored = SentenceTransformerPipeline::from_dir(exported.path())
            .unwrap()
            .unwrap();
        assert_eq!(restored.modes(), pipeline.modes());
        assert_eq!(values(&restored.project(&hidden, &mask).unwrap()), [3., 4.]);
        let result = values(&pipeline.forward(&hidden, &mask).unwrap());
        assert!((result[0] - 0.6).abs() < 1e-6 && (result[1] - 0.8).abs() < 1e-6);
        std::fs::write(
            dir.path().join("1_Pooling/config.json"),
            r#"{"embedding_dimension":1,"pooling_mode":"mean"}"#,
        )
        .unwrap();
        assert!(SentenceTransformerPipeline::from_dir(dir.path()).is_err());
    }

    /// A pipeline this crate cannot reproduce is refused by name rather than
    /// read as if the module were not there.
    #[test]
    fn pipelines_that_cannot_be_reproduced_are_refused() {
        let dense = r#"[
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"}
        ]"#;
        let dir = st_dir(dense, r#"{"pooling_mode_mean_tokens": true}"#, None);
        let err = SentenceTransformerConfig::from_dir(dir.path()).unwrap_err();
        assert!(err.to_string().contains("Dense"), "{err}");

        for (flags, needle) in [
            (
                r#"{"pooling_mode_mean_tokens": true, "pooling_mode_cls_token": true}"#,
                "concatenates",
            ),
            (r#"{"pooling_mode_mean_tokens": false}"#, "no pooling mode"),
        ] {
            let dir = st_dir(MINILM_MODULES, flags, None);
            let err = SentenceTransformerConfig::from_dir(dir.path()).unwrap_err();
            assert!(err.to_string().contains(needle), "{flags}: {err}");
        }
    }

    #[test]
    fn reject_unsafe_and_duplicate_modules() {
        for modules in [
            MINILM_MODULES.replace("1_Pooling", "../1_Pooling"),
            MINILM_MODULES.replace("1_Pooling", "/outside"),
            MINILM_MODULES.replace("models.Normalize", "models.Pooling"),
        ] {
            let dir = st_dir(&modules, r#"{"pooling_mode":"mean"}"#, None);
            assert!(SentenceTransformerConfig::from_dir(dir.path()).is_err());
        }
    }

    #[test]
    fn exported_pipeline_round_trips_every_pooling_mode_and_nested_limit() {
        for (_, pooling) in POOLING_FLAGS {
            let config = SentenceTransformerConfig {
                transformer_path: "0_Transformer".into(),
                pooling,
                normalize: true,
                max_seq_length: Some(48),
            };
            let (modules, flags) = config.pipeline_metadata(16);
            let dir = st_dir(&modules.to_string(), &flags.to_string(), Some(256));
            let nested = dir.path().join("0_Transformer");
            std::fs::create_dir(&nested).unwrap();
            std::fs::write(
                nested.join("sentence_bert_config.json"),
                r#"{"max_seq_length":48}"#,
            )
            .unwrap();
            assert_eq!(
                SentenceTransformerConfig::from_dir(dir.path()).unwrap(),
                Some(config)
            );
            assert_eq!(pooling.to_string().parse::<PoolingMode>().unwrap(), pooling);
        }
    }

    #[test]
    fn reductions_exclude_nonfinite_padding_and_empty_rows_are_zero() {
        let hidden = Array::from_slice(&[-2e10f32, f32::NAN, 3.0, 4.0], &[2, 2, 1]);
        let mask = Array::from_slice(&[1, 0, 0, 0], &[2, 2]);
        for mode in [
            PoolingMode::Cls,
            PoolingMode::LastToken,
            PoolingMode::Max,
            PoolingMode::Mean,
            PoolingMode::WeightedMean,
            PoolingMode::MeanSqrtLenTokens,
        ] {
            assert_eq!(
                values(&pool(&hidden, &mask, mode).unwrap()),
                vec![-2e10, 0.0],
                "{mode}"
            );
        }
        assert!(pool(&hidden, &mask.reshape(&[1, 4]), PoolingMode::Mean).is_err());
    }

    #[test]
    fn last_token_weighted_mean_and_mean_sqrt_len_pooling_are_read() {
        for (flag, want) in [
            ("pooling_mode_lasttoken", PoolingMode::LastToken),
            (
                "pooling_mode_weightedmean_tokens",
                PoolingMode::WeightedMean,
            ),
            ("pooling_mode_max_tokens", PoolingMode::Max),
            (
                "pooling_mode_mean_sqrt_len_tokens",
                PoolingMode::MeanSqrtLenTokens,
            ),
        ] {
            let dir = st_dir(MINILM_MODULES, &format!(r#"{{"{flag}": true}}"#), None);
            let config = SentenceTransformerConfig::from_dir(dir.path())
                .unwrap()
                .unwrap();
            assert_eq!(config.pooling, want, "{flag}");
        }
    }

    #[test]
    fn mean_sqrt_len_tokens_matches_reference() {
        let hidden = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 99.0, 99.0], &[1, 4, 2]);
        let mask = Array::from_slice(&[1i32, 1, 1, 0], &[1, 4]);
        let pooled = pool(&hidden, &mask, PoolingMode::MeanSqrtLenTokens).unwrap();
        let got = values(&pooled);
        let sqrt3 = 3.0f64.sqrt();
        let expected = [(1.0 + 3.0 + 5.0) / sqrt3, (2.0 + 4.0 + 6.0) / sqrt3];
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!(((*g as f64) - e).abs() < 1e-5, "got={g}, expected={e}");
        }

        // All-zero mask stays finite rather than dividing by zero.
        let zero_mask = Array::from_slice(&[0i32, 0, 0, 0], &[1, 4]);
        let zero_pooled = pool(&hidden, &zero_mask, PoolingMode::MeanSqrtLenTokens).unwrap();
        let zero_vals = values(&zero_pooled);
        assert!(zero_vals.iter().all(|v| v.is_finite() && *v == 0.0));
    }

    #[test]
    fn test_normalize_embeddings() {
        let emb = Array::from_slice(&[3.0f32, 4.0], &[1, 2]);
        let normed = normalize_embeddings(&emb).unwrap();
        normed.eval().unwrap();
        // norm = 5.0, so [0.6, 0.8]
        let flat = normed.flatten(0, -1);
        let v0: f32 = flat.index(0).item();
        let v1: f32 = flat.index(1).item();
        assert!((v0 - 0.6).abs() < 1e-5);
        assert!((v1 - 0.8).abs() < 1e-5);
    }
}
