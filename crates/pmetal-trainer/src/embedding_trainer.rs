//! Embedding / sentence-transformer training loop.
//!
//! Trains encoder models (BERT-family) for producing high-quality sentence
//! embeddings using contrastive learning objectives, either the whole encoder
//! or LoRA adapters on it ([`AdaptedModel`]).
//!
//! ## Supported losses
//!
//! | Loss | Data format | Best for |
//! |------|-------------|----------|
//! | `InfoNce` / `Mnrl` | pairs | Large batches, no explicit labels |
//! | `Triplet` | triplets | Hard negative mining workflows |
//! | `CoSent` | pairs with labels | Ranks pairs by their labels |
//! | `CosineSimilarity` | pairs with labels | Direct similarity regression |
//!
//! In-batch negatives are the other examples of the batch, so the batch size
//! is the number of negatives: it is not split across gradient accumulation.
//!
//! ## Usage
//!
//! ```rust,no_run
//! use pmetal_data::EmbeddingDataset;
//! use pmetal_trainer::embedding_trainer::{
//!     EmbeddingModel, EmbeddingTrainer, EmbeddingTrainerConfig,
//! };
//!
//! # fn run_doc<E: EmbeddingModel>(
//! #     mut encoder: E,
//! #     tokenizer: pmetal_data::Tokenizer,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! let dataset = EmbeddingDataset::from_jsonl("data/pairs.jsonl")?;
//! let mut trainer = EmbeddingTrainer::new(EmbeddingTrainerConfig::default())?;
//!
//! // encoder: EncoderModel (or an AdaptedModel over one), tokenizer: Tokenizer
//! let _ = trainer.run(&mut encoder, &tokenizer, &dataset)?;
//! # Ok(())
//! # }
//! ```

use pmetal_core::{ConfigValidator, EvalMetrics, TrainingCallback, TrainingConfig};
use pmetal_data::{EmbeddingDataset, Tokenizer};
use pmetal_lora::AdaptedModel;
use pmetal_models::architectures::encoder::EncoderModel;
use pmetal_models::pooling::{
    PoolingMode, PreparedSentenceTransformerPipeline, SentenceTransformerPipeline,
    normalize_embeddings, pool,
};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, NestedValue, nn,
};

use crate::contrastive_loss;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Embedding loss function selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum EmbeddingLossType {
    /// InfoNCE with in-batch negatives. Equivalent to MNRL.
    /// Best for large batch sizes (≥ 32) with no explicit negative labels.
    #[default]
    InfoNce,
    /// Triplet margin loss. Requires triplet data (anchor, positive, negative).
    Triplet,
    /// CoSENT: every pair labelled less similar than another should score a
    /// lower cosine. Binary or graded labels.
    CoSent,
    /// Multiple Negatives Ranking Loss — alias for InfoNCE.
    Mnrl,
    /// Cosine similarity MSE regression. Requires float labels in [0, 1].
    CosineSimilarity,
}

impl std::fmt::Display for EmbeddingLossType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InfoNce => write!(f, "info_nce"),
            Self::Triplet => write!(f, "triplet"),
            Self::CoSent => write!(f, "cosent"),
            Self::Mnrl => write!(f, "mnrl"),
            Self::CosineSimilarity => write!(f, "cosine_similarity"),
        }
    }
}

/// Configuration for embedding training.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct EmbeddingTrainerConfig {
    /// Core training hyperparameters: learning rate and its schedule, weight
    /// decay, gradient clipping, batch size, epochs.
    #[serde(default)]
    pub training: TrainingConfig,
    /// Loss function.
    #[serde(default)]
    pub loss_type: EmbeddingLossType,
    /// Temperature for InfoNCE, and 1/scale for CoSENT (0.05 is CoSENT's
    /// reference scale of 20).
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Margin for triplet loss.
    #[serde(default = "default_margin")]
    pub margin: f32,
    /// Pooling strategy for extracting sentence embeddings from hidden states.
    #[serde(default)]
    pub pooling_mode: PoolingMode,
    /// L2-normalise the embeddings before the loss, which makes the losses
    /// cosine-based (the usual choice; required by CoSENT). `false` trains on
    /// raw dot products.
    #[serde(default = "default_true")]
    pub normalize: bool,
    /// Optimize the checkpoint's Dense projections jointly with the encoder
    /// or its adapters. Requires a pipeline containing at least one Dense layer.
    #[serde(default)]
    pub train_projections: bool,
    /// Maximum input sequence length, special tokens included.
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    /// Log training progress every N steps.
    #[serde(default = "default_log_every")]
    pub log_every: usize,
    /// Shuffle the dataset at the start of each epoch.
    #[serde(default = "default_true")]
    pub shuffle: bool,
    /// Random seed for shuffling.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_temperature() -> f32 {
    0.05
}
fn default_margin() -> f32 {
    0.3
}
fn default_true() -> bool {
    true
}
fn default_max_seq_len() -> usize {
    512
}
fn default_log_every() -> usize {
    10
}
fn default_seed() -> u64 {
    42
}

impl Default for EmbeddingTrainerConfig {
    fn default() -> Self {
        Self {
            training: TrainingConfig::default(),
            loss_type: EmbeddingLossType::InfoNce,
            temperature: default_temperature(),
            margin: default_margin(),
            pooling_mode: PoolingMode::Mean,
            normalize: true,
            train_projections: false,
            max_seq_len: default_max_seq_len(),
            log_every: default_log_every(),
            shuffle: true,
            seed: default_seed(),
        }
    }
}

impl EmbeddingTrainerConfig {
    /// Check the configuration, naming what cannot work.
    pub fn validate(&self) -> EmbeddingResult<()> {
        self.training
            .validate()
            .map_err(|e| EmbeddingTrainerError::Config(e.to_string()))?;
        let mut problems = Vec::new();
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            problems.push(format!(
                "temperature must be positive, got {}",
                self.temperature
            ));
        }
        if !(self.margin.is_finite() && self.margin >= 0.0) {
            problems.push(format!("margin must not be negative, got {}", self.margin));
        }
        if self.max_seq_len < 2 {
            problems.push("max_seq_len must hold at least the two special tokens".into());
        }
        if self.training.batch_size == 0 {
            problems.push("batch_size must be at least 1".into());
        }
        let in_batch = !matches!(
            self.loss_type,
            EmbeddingLossType::Triplet | EmbeddingLossType::CosineSimilarity
        );
        if in_batch && self.training.batch_size < 2 {
            problems.push(format!(
                "{} takes its negatives from the rest of the batch, so batch_size must be at least 2",
                self.loss_type
            ));
        }
        if self.loss_type == EmbeddingLossType::CoSent && !self.normalize {
            problems.push("cosent scores cosines: it needs normalize".into());
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(EmbeddingTrainerError::Config(problems.join("; ")))
        }
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors produced by the embedding trainer.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EmbeddingTrainerError {
    /// An MLX operation failed.
    #[error("MLX error: {0}")]
    Mlx(#[from] Exception),
    /// A text could not be tokenized.
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    /// The configuration or the data cannot be trained on.
    #[error("Configuration error: {0}")]
    Config(String),
    /// An I/O error.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// Result type of the embedding trainer.
pub type EmbeddingResult<T> = Result<T, EmbeddingTrainerError>;

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

/// A model whose token states the trainer pools into sentence embeddings.
///
/// Implemented for the whole encoder ([`EncoderModel`], every parameter
/// trains) and for LoRA adapters over one ([`AdaptedModel`], only the
/// adapters train).
pub trait EmbeddingModel: ModuleParameters {
    /// Hidden states `[batch, seq, hidden]` of `input_ids` under
    /// `attention_mask` (1 for real tokens, 0 for padding).
    fn token_states(
        &mut self,
        input_ids: &Array,
        attention_mask: &Array,
    ) -> Result<Array, Exception>;

    /// Optional position-table and vocabulary bounds for token validation.
    fn input_limits(&self) -> (usize, usize) {
        (usize::MAX, usize::MAX)
    }

    /// Toggle training/eval mode (e.g. LoRA dropout) across the model.
    fn set_training(&mut self, _training: bool) {}
}

impl EmbeddingModel for EncoderModel {
    fn input_limits(&self) -> (usize, usize) {
        (self.max_sequence_length(), self.vocab_size())
    }

    fn token_states(
        &mut self,
        input_ids: &Array,
        attention_mask: &Array,
    ) -> Result<Array, Exception> {
        self.forward(input_ids, Some(attention_mask))
    }

    fn set_training(&mut self, training: bool) {
        use pmetal_runtime::compat::VisitLinears;
        self.visit_linears_mut("", &mut |_, linear| linear.set_adapter_training(training));
    }
}

impl EmbeddingModel for AdaptedModel {
    fn input_limits(&self) -> (usize, usize) {
        match self.model() {
            pmetal_models::DynamicModel::Bert(encoder) => encoder.input_limits(),
            model => (usize::MAX, model.vocab_size() as usize),
        }
    }

    fn token_states(
        &mut self,
        input_ids: &Array,
        attention_mask: &Array,
    ) -> Result<Array, Exception> {
        // Causal adapters return vocabulary logits from forward(). Pool
        // their trunk like serving does. Only bidirectional encoders take
        // the 2-D padding mask, as causal rows are right-padded.
        let mask = self.model().takes_padding_mask().then_some(attention_mask);
        self.forward_hidden(input_ids, mask)
            .map_err(|e| Exception::custom(e.to_string()))
    }

    fn set_training(&mut self, training: bool) {
        AdaptedModel::set_training(self, training);
    }
}

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

/// One text as the encoder was trained to read it: the tokenizer's own
/// special tokens around it (`[CLS] ... [SEP]`, `<s> ... </s>`), cut to
/// `max_len` tokens *inside* them, so a long text keeps its closing token.
///
/// A tokenizer failure is an error, not an empty row.
pub fn encode_text(tokenizer: &Tokenizer, text: &str, max_len: usize) -> EmbeddingResult<Vec<i32>> {
    tokenizer
        .encode_with_special_tokens_bounded(text, max_len)
        .map(|ids| ids.into_iter().map(|id| id as i32).collect())
        .map_err(|e| EmbeddingTrainerError::Tokenizer(e.to_string()))
}

/// Right-padded `(input_ids, attention_mask)` for `texts`.
fn tokenize_batch(
    tokenizer: &Tokenizer,
    texts: &[&str],
    max_len: usize,
    vocab_size: usize,
) -> EmbeddingResult<(Array, Array)> {
    if texts.is_empty() {
        return Err(EmbeddingTrainerError::Config(
            "empty embedding batch".into(),
        ));
    }
    let pad_id = tokenizer.pad_token_id().unwrap_or(0) as i32;
    let rows = texts
        .iter()
        .map(|text| encode_text(tokenizer, text, max_len))
        .collect::<EmbeddingResult<Vec<_>>>()?;
    if rows.iter().any(Vec::is_empty)
        || rows
            .iter()
            .flatten()
            .chain([&pad_id])
            .any(|&id| id < 0 || id as usize >= vocab_size)
    {
        return Err(EmbeddingTrainerError::Tokenizer(
            "empty encoded input or token ID outside the model vocabulary".into(),
        ));
    }
    let seq = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut ids = vec![pad_id; rows.len() * seq];
    let mut mask = vec![0i32; rows.len() * seq];
    for (i, row) in rows.iter().enumerate() {
        for (j, &id) in row.iter().enumerate() {
            ids[i * seq + j] = id;
            mask[i * seq + j] = 1;
        }
    }
    let shape = [rows.len() as i32, seq as i32];
    Ok((
        Array::from_slice(&ids, &shape),
        Array::from_slice(&mask, &shape),
    ))
}

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------

/// Keep the backbone's trainable filter (notably the LoRA adapter scope)
/// and differentiate the projection and backbone together. Separate namespaces
/// prevent a custom encoder's parameter names from aliasing head weights.
struct TrainingTarget<'a, M> {
    backbone: &'a mut M,
    pipeline: Option<&'a mut PreparedSentenceTransformerPipeline>,
    train_projections: bool,
}

impl<M: ModuleParameters> ModuleParameters for TrainingTarget<'_, M> {
    fn num_parameters(&self) -> usize {
        self.backbone.num_parameters()
            + self
                .pipeline
                .as_deref()
                .map_or(0, ModuleParameters::num_parameters)
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut tree = ModuleParamRef::new();
        tree.insert(
            "backbone".into(),
            NestedValue::Map(self.backbone.parameters()),
        );
        if let Some(pipeline) = self.pipeline.as_deref() {
            tree.insert("head".into(), NestedValue::Map(pipeline.parameters()));
        }
        tree
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let mut tree = ModuleParamRef::new();
        tree.insert(
            "backbone".into(),
            NestedValue::Map(self.backbone.trainable_parameters()),
        );
        if self.train_projections
            && let Some(pipeline) = self.pipeline.as_deref()
        {
            tree.insert(
                "head".into(),
                NestedValue::Map(pipeline.trainable_parameters()),
            );
        }
        tree
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut tree = ModuleParamMut::new();
        tree.insert(
            "backbone".into(),
            NestedValue::Map(self.backbone.parameters_mut()),
        );
        if let Some(pipeline) = self.pipeline.as_deref_mut() {
            tree.insert("head".into(), NestedValue::Map(pipeline.parameters_mut()));
        }
        tree
    }
}

/// Embedding / sentence-transformer trainer.
pub struct EmbeddingTrainer {
    /// Configuration.
    pub config: EmbeddingTrainerConfig,
    /// Current global step count.
    pub step: usize,
    pipeline: Option<PreparedSentenceTransformerPipeline>,
    /// Training callbacks.
    callbacks: Vec<Box<dyn TrainingCallback>>,
}

/// The texts of one training example, in the order the loss reads them.
struct Example<'a> {
    texts: Vec<&'a str>,
    label: f32,
}

impl EmbeddingTrainer {
    /// Create a new trainer with the given configuration, validated.
    pub fn new(config: EmbeddingTrainerConfig) -> EmbeddingResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            step: 0,
            pipeline: None,
            callbacks: Vec::new(),
        })
    }

    /// Prepare the checkpoint's pooling branches and projections once.
    /// Projections stay fixed unless `train_projections` is enabled.
    pub fn with_pipeline(
        mut self,
        mut pipeline: SentenceTransformerPipeline,
    ) -> EmbeddingResult<Self> {
        pipeline.set_pooling(self.config.pooling_mode)?;
        if let Some(limit) = pipeline.config().max_seq_length {
            self.config.max_seq_len = self.config.max_seq_len.min(limit);
            self.config.validate()?;
        }
        self.pipeline = Some(pipeline.prepare()?);
        self.validate_projections()?;
        Ok(self)
    }

    fn validate_projections(&self) -> EmbeddingResult<()> {
        if self.config.train_projections
            && !self
                .pipeline
                .as_ref()
                .is_some_and(|head| head.has_projections())
        {
            return Err(EmbeddingTrainerError::Config(
                "train_projections requires a sentence-transformers pipeline with a Dense layer"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The effective pooling and projection pipeline for export.
    pub fn pipeline(&self) -> Option<&PreparedSentenceTransformerPipeline> {
        self.pipeline.as_ref()
    }

    /// Register a training callback.
    pub fn add_callback(&mut self, cb: Box<dyn TrainingCallback>) {
        self.callbacks.push(cb);
    }

    /// Train `model` on `dataset`; returns each step's loss.
    ///
    /// The optimizer is the configuration's ([`crate::TrainOptimizer`]), on its
    /// learning-rate schedule (warmup, decay) with the gradient clipped to
    /// `max_grad_norm`. Pairs train with InfoNCE, CoSENT or cosine regression
    /// and triplets with the triplet margin loss; a dataset the loss cannot
    /// use is an error.
    pub fn run<M: EmbeddingModel>(
        &mut self,
        model: &mut M,
        tokenizer: &Tokenizer,
        dataset: &EmbeddingDataset,
    ) -> EmbeddingResult<Vec<f32>> {
        self.config.validate()?;
        self.validate_projections()?;
        let (positions, vocab_size) = model.input_limits();
        let max_len = self.config.max_seq_len.min(positions);
        let examples: Vec<Example<'_>> = match dataset {
            EmbeddingDataset::Pairs(pairs) => {
                if self.config.loss_type == EmbeddingLossType::Triplet {
                    return Err(EmbeddingTrainerError::Config(
                        "triplet loss requires triplet data with anchor/positive/negative fields"
                            .into(),
                    ));
                }
                if pairs
                    .iter()
                    .any(|pair| pair.label.is_some_and(|value| !value.is_finite()))
                {
                    return Err(EmbeddingTrainerError::Config(
                        "pair labels must be finite".into(),
                    ));
                }
                if self.config.loss_type == EmbeddingLossType::CoSent
                    && (pairs.iter().any(|pair| pair.label.is_none())
                        || pairs.windows(2).all(|p| p[0].label == p[1].label))
                {
                    return Err(EmbeddingTrainerError::Config(
                        "cosent needs labeled pairs with at least two distinct scores".into(),
                    ));
                }
                pairs
                    .iter()
                    .map(|p| Example {
                        texts: vec![p.text_a.as_str(), p.text_b.as_str()],
                        label: p.label.unwrap_or(1.0),
                    })
                    .collect()
            }
            EmbeddingDataset::Triplets(triplets) => {
                if self.config.loss_type != EmbeddingLossType::Triplet {
                    tracing::warn!(
                        "triplet data trains with the triplet margin loss, not {}",
                        self.config.loss_type
                    );
                }
                triplets
                    .iter()
                    .map(|t| Example {
                        texts: vec![t.anchor.as_str(), t.positive.as_str(), t.negative.as_str()],
                        label: 1.0,
                    })
                    .collect()
            }
        };
        if examples.is_empty() {
            return Err(EmbeddingTrainerError::Config(
                "the dataset has no examples".into(),
            ));
        }
        let triplets = matches!(dataset, EmbeddingDataset::Triplets(_));

        let batch_size = self.config.training.batch_size;
        let epochs = self.config.training.num_epochs.max(1);
        let in_batch = !triplets && self.config.loss_type != EmbeddingLossType::CosineSimilarity;
        let drop_singleton = in_batch && examples.len() % batch_size == 1;
        let batches = examples.len().div_ceil(batch_size) - usize::from(drop_singleton);
        if batches == 0 {
            return Err(EmbeddingTrainerError::Config(
                "in-batch ranking requires at least two examples".into(),
            ));
        }
        let total_steps =
            pmetal_core::total_training_steps(&self.config.training, batches, 1, true);
        let scheduler =
            pmetal_core::LearningRateScheduler::for_training(&self.config.training, total_steps);
        let max_grad_norm = self.config.training.max_grad_norm as f32;
        let mut optimizer = crate::TrainOptimizer::from_config(&self.config.training);

        self.fire_train_start();
        model.set_training(true);
        tracing::info!(
            "Embedding training ({}): {} examples, batch={}, epochs={epochs}, {total_steps} steps, loss={}, {:?} schedule",
            if triplets { "triplets" } else { "pairs" },
            examples.len(),
            batch_size,
            self.config.loss_type,
            self.config.training.lr_scheduler,
        );

        let mut losses = Vec::with_capacity(total_steps.min(batches));
        let mut order: Vec<usize> = (0..examples.len()).collect();
        'epochs: for epoch in 0..epochs {
            if self.config.shuffle {
                use rand::SeedableRng;
                use rand::seq::SliceRandom;
                let mut rng =
                    rand::rngs::StdRng::seed_from_u64(self.config.seed.wrapping_add(epoch as u64));
                order.shuffle(&mut rng);
            }
            self.fire_epoch_start(epoch);
            let mut epoch_loss = 0.0f64;
            let mut epoch_steps = 0usize;

            for chunk in order.chunks(batch_size).take(batches) {
                if self.step >= total_steps {
                    break 'epochs;
                }
                let started = std::time::Instant::now();
                let batch: Vec<&Example<'_>> = chunk.iter().map(|&i| &examples[i]).collect();
                // One padded tensor pair per text of the example.
                let groups = (0..batch[0].texts.len())
                    .map(|k| {
                        let texts: Vec<&str> = batch.iter().map(|e| e.texts[k]).collect();
                        tokenize_batch(tokenizer, &texts, max_len, vocab_size)
                    })
                    .collect::<EmbeddingResult<Vec<_>>>()?;
                let labels = Array::from_slice(
                    &batch.iter().map(|e| e.label).collect::<Vec<_>>(),
                    &[batch.len() as i32],
                );

                let (loss_type, temperature, margin) = (
                    self.config.loss_type,
                    self.config.temperature,
                    self.config.margin,
                );
                let (pooling_mode, normalize) = (self.config.pooling_mode, self.config.normalize);
                let mut target = TrainingTarget {
                    backbone: model,
                    pipeline: self.pipeline.as_mut(),
                    train_projections: self.config.train_projections,
                };
                let loss_fn = |target: &mut TrainingTarget<'_, M>,
                               (groups, labels): (&Vec<(Array, Array)>, &Array)|
                 -> Result<Array, Exception> {
                    let embeddings = groups
                        .iter()
                        .map(|(ids, mask)| {
                            encode_inner(
                                target.backbone,
                                ids,
                                mask,
                                pooling_mode,
                                normalize,
                                target.pipeline.as_deref(),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    compute_loss(&embeddings, labels, loss_type, temperature, margin)
                };
                let mut loss_and_grad = nn::value_and_grad(loss_fn);
                let (loss, mut grads) = loss_and_grad(&mut target, (&groups, &labels))?;

                let (loss_val, grad_norm) = crate::step_check::clip_and_check_step(
                    self.step + 1,
                    &mut grads,
                    max_grad_norm,
                    &loss,
                    std::iter::empty(),
                )?;

                let lr = scheduler.get_lr(self.step) as f32;
                optimizer.set_lr(lr);
                crate::step_check::apply_and_materialize(&mut target, &mut optimizer, grads)?;
                losses.push(loss_val);
                epoch_loss += loss_val as f64;
                epoch_steps += 1;
                self.step += 1;

                if self.step % self.config.log_every.max(1) == 0 {
                    tracing::info!(
                        "step={} loss={:.4} lr={lr:.2e} epoch={}/{epochs}",
                        self.step,
                        loss_val,
                        epoch + 1,
                    );
                }
                let elapsed = started.elapsed().as_secs_f64();
                let mut metrics = pmetal_core::StepMetrics::default();
                metrics.step = self.step;
                metrics.epoch = epoch;
                metrics.total_epochs = epochs;
                metrics.total_steps = total_steps;
                metrics.loss = loss_val as f64;
                metrics.lr = lr as f64;
                metrics.total_ms = elapsed * 1000.0;
                metrics.grad_norm = grad_norm.map(f64::from);
                for cb in &mut self.callbacks {
                    cb.on_step_end_with_metrics(&metrics);
                }
                // A callback's request to stop ends the run after this step;
                // what is trained so far is the caller's to save.
                if self.callbacks.iter().any(|cb| cb.should_stop()) {
                    tracing::info!("stop requested: ending after step {}", self.step);
                    break 'epochs;
                }
            }

            let avg_loss = epoch_loss / epoch_steps.max(1) as f64;
            tracing::info!("epoch={}/{epochs} avg_loss={avg_loss:.4}", epoch + 1);
            self.fire_epoch_end(epoch, avg_loss as f32);
        }

        // Expose averaged x weights for ScheduleFreeAdamW before returning.
        model.set_training(false);
        optimizer.eval_weights(&mut TrainingTarget {
            backbone: model,
            pipeline: self.pipeline.as_mut(),
            train_projections: self.config.train_projections,
        });
        self.fire_train_end();
        Ok(losses)
    }

    // -----------------------------------------------------------------------
    // Inference / encoding (no gradient)
    // -----------------------------------------------------------------------

    /// Encode a batch of texts into sentence embeddings (f32, no gradient
    /// tracking), framed and pooled as in training.
    ///
    /// Useful for evaluation and similarity search after training.
    pub fn encode<M: EmbeddingModel>(
        &self,
        model: &mut M,
        tokenizer: &Tokenizer,
        texts: &[&str],
    ) -> EmbeddingResult<Array> {
        model.set_training(false);
        let (positions, vocab_size) = model.input_limits();
        let (ids, mask) = tokenize_batch(
            tokenizer,
            texts,
            self.config.max_seq_len.min(positions),
            vocab_size,
        )?;
        Ok(encode_inner(
            model,
            &ids,
            &mask,
            self.config.pooling_mode,
            self.config.normalize,
            self.pipeline.as_ref(),
        )?)
    }

    // -----------------------------------------------------------------------
    // Callback helpers
    // -----------------------------------------------------------------------

    fn fire_train_start(&mut self) {
        for cb in &mut self.callbacks {
            cb.on_train_start();
        }
    }

    fn fire_train_end(&mut self) {
        for cb in &mut self.callbacks {
            cb.on_train_end();
        }
    }

    fn fire_epoch_start(&mut self, epoch: usize) {
        for cb in &mut self.callbacks {
            cb.on_epoch_start(epoch);
        }
    }

    fn fire_epoch_end(&mut self, epoch: usize, avg_loss: f32) {
        let mut metrics = EvalMetrics::default();
        metrics.loss = avg_loss as f64;
        for cb in &mut self.callbacks {
            cb.on_epoch_end(epoch, &metrics);
        }
    }
}

// ---------------------------------------------------------------------------
// Free functions used inside autograd closures (must be stateless)
// ---------------------------------------------------------------------------

/// Forward pass → pool → f32 → optional L2-normalise.
///
/// The embeddings are f32 whatever the model's dtype: the contrastive losses
/// divide similarities by a small temperature, which magnifies half-precision
/// rounding.
fn encode_inner<M: EmbeddingModel>(
    model: &mut M,
    input_ids: &Array,
    attention_mask: &Array,
    pooling_mode: PoolingMode,
    normalize: bool,
    pipeline: Option<&PreparedSentenceTransformerPipeline>,
) -> Result<Array, Exception> {
    let hidden = model.token_states(input_ids, attention_mask)?;
    let emb = match pipeline {
        Some(pipeline) => pipeline.project(&hidden, attention_mask)?,
        None => pool(&hidden, attention_mask, pooling_mode)?,
    }
    .as_dtype(Dtype::Float32.as_i32());
    if normalize {
        normalize_embeddings(&emb)
    } else {
        Ok(emb)
    }
}

/// The contrastive loss of a batch's embeddings: one `[B, dim]` matrix per
/// text of the example (anchor and positive, or anchor, positive, negative).
fn compute_loss(
    embeddings: &[Array],
    labels: &Array,
    loss_type: EmbeddingLossType,
    temperature: f32,
    margin: f32,
) -> Result<Array, Exception> {
    match (loss_type, embeddings) {
        (_, [anchor, positive, negative]) => {
            contrastive_loss::triplet_loss(anchor, positive, negative, margin)
        }
        (EmbeddingLossType::InfoNce | EmbeddingLossType::Mnrl, [a, b]) => {
            contrastive_loss::info_nce_loss(a, b, temperature)
        }
        (EmbeddingLossType::CoSent, [a, b]) => {
            contrastive_loss::cosent_loss(a, b, labels, temperature)
        }
        (EmbeddingLossType::CosineSimilarity, [a, b]) => {
            contrastive_loss::cosine_similarity_loss(a, b, labels)
        }
        (EmbeddingLossType::Triplet, _) => Err(Exception::custom(
            "the triplet loss needs anchor, positive and negative texts",
        )),
        _ => Err(Exception::custom("unexpected number of texts per example")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_data::EmbeddingPair;

    /// A WordPiece tokenizer whose post-processor frames text as
    /// `[CLS] text [SEP]`, as a BERT encoder's does.
    fn bert_tokenizer() -> Tokenizer {
        let json = r###"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "special": true, "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 1, "content": "[UNK]", "special": true, "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 2, "content": "[CLS]", "special": true, "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 3, "content": "[SEP]", "special": true, "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                    {"SpecialToken": {"id": "[SEP]", "type_id": 1}}
                ],
                "special_tokens": {
                    "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
                    "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}
                }
            },
            "model": {
                "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
                          "one": 4, "two": 5, "three": 6, "four": 7,
                          "red": 8, "blue": 9, "green": 10, "cat": 11, "dog": 12, "bird": 13}
            }
        }"###;
        Tokenizer::from_bytes(json.as_bytes()).expect("tokenizer parses")
    }

    /// An encoder reads `[CLS] ... [SEP]`; rows built without them train a
    /// model on text it is never shown at inference. A long text is cut inside
    /// the frame and keeps its `[SEP]`.
    #[test]
    fn rows_are_framed_by_the_special_tokens_and_cut_inside_them() {
        let tokenizer = bert_tokenizer();
        assert_eq!(
            encode_text(&tokenizer, "one two", 16).unwrap(),
            vec![2, 4, 5, 3]
        );
        assert_eq!(
            encode_text(&tokenizer, "one two three four", 5).unwrap(),
            vec![2, 4, 5, 6, 3]
        );
        assert_eq!(encode_text(&tokenizer, "", 8).unwrap(), vec![2, 3]);
        assert_eq!(encode_text(&tokenizer, "one", 2).unwrap(), vec![2, 3]);
        assert!(encode_text(&tokenizer, "one", 1).is_err());
    }

    const BERT: &str = r#"{
        "model_type": "bert", "vocab_size": 16, "hidden_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
        "max_position_embeddings": 32, "type_vocab_size": 2, "layer_norm_eps": 1e-12,
        "hidden_act": "gelu", "pad_token_id": 0
    }"#;

    /// Pairs whose two sides are the same words: a trained encoder should put
    /// each pair together and the other pairs apart.
    fn pairs() -> EmbeddingDataset {
        let words = [
            "red cat",
            "blue dog",
            "green bird",
            "one two",
            "three four",
            "red dog",
            "blue bird",
            "green cat",
        ];
        EmbeddingDataset::Pairs(
            words
                .iter()
                .map(|w| EmbeddingPair {
                    text_a: w.to_string(),
                    text_b: w.to_string(),
                    label: None,
                })
                .collect(),
        )
    }

    fn config(epochs: usize) -> EmbeddingTrainerConfig {
        EmbeddingTrainerConfig::builder()
            .training(
                TrainingConfig::builder()
                    .learning_rate(3e-3)
                    .num_epochs(epochs)
                    .batch_size(4)
                    .warmup_steps(0)
                    .lr_scheduler(pmetal_core::LrSchedulerType::Constant)
                    .weight_decay(0.0)
                    .build(),
            )
            .max_seq_len(8)
            .build()
    }

    fn projected_fixture() -> tempfile::TempDir {
        use safetensors::tensor::{Dtype as Storage, TensorView, serialize_to_file};
        let dir = tempfile::tempdir().unwrap();
        let dense = dir.path().join("2_Dense");
        std::fs::create_dir(&dense).unwrap();
        std::fs::create_dir(dir.path().join("1_Pooling")).unwrap();
        std::fs::write(dir.path().join("modules.json"),r#"[{"path":"","type":"Transformer"},{"path":"1_Pooling","type":"Pooling"},{"path":"2_Dense","type":"Dense"}]"#).unwrap();
        std::fs::write(
            dir.path().join("1_Pooling/config.json"),
            r#"{"pooling_mode":["mean","cls"],"embedding_dimension":32}"#,
        )
        .unwrap();
        std::fs::write(
            dense.join("config.json"),
            r#"{"in_features":64,"out_features":16,"bias":false,"activation_function":null}"#,
        )
        .unwrap();
        let bytes: Vec<_> = (0..16 * 64)
            .flat_map(|i| if i % 32 == i / 64 { 1f32 } else { 0f32 }.to_le_bytes())
            .collect();
        let view = TensorView::new(Storage::F32, vec![16, 64], &bytes).unwrap();
        serialize_to_file(
            [("linear.weight", view)],
            None,
            &dense.join("model.safetensors"),
        )
        .unwrap();
        dir
    }

    fn projection_weights(trainer: &EmbeddingTrainer) -> Vec<f32> {
        use pmetal_runtime::compat::ModuleParametersExt;
        let mut tensors = trainer.pipeline().unwrap().flatten_params();
        assert_eq!(tensors.len(), 1);
        tensors
            .values_mut()
            .next()
            .unwrap()
            .to_f32_vec(16 * 64)
            .unwrap()
    }

    #[test]
    fn training_uses_the_projected_width_and_backpropagates_through_a_frozen_head() {
        let dir = projected_fixture();
        let pipeline = SentenceTransformerPipeline::from_dir(dir.path())
            .unwrap()
            .unwrap();
        let mut trainer = EmbeddingTrainer::new(config(2))
            .unwrap()
            .with_pipeline(pipeline)
            .unwrap();
        pmetal_runtime::compat::random::seed(31);
        let mut model = EncoderModel::from_config_str(BERT).unwrap();
        let tokenizer = bert_tokenizer();
        let measure = |trainer: &EmbeddingTrainer, model: &mut EncoderModel| {
            let mut result = trainer.encode(model, &tokenizer, &["a", "b"]).unwrap();
            assert_eq!(result.shape(), &[2, 16]);
            result.to_f32_vec(32).unwrap()
        };
        let frozen = projection_weights(&trainer);
        let before = measure(&trainer, &mut model);
        let losses = trainer.run(&mut model, &tokenizer, &pairs()).unwrap();
        assert_eq!(losses.len(), 4);
        assert!(losses.iter().all(|loss| loss.is_finite()));
        let after = measure(&trainer, &mut model);
        assert_eq!(projection_weights(&trainer), frozen);
        assert!(before.iter().zip(after).any(|(a, b)| (a - b).abs() > 1e-5));
    }

    #[test]
    fn joint_training_updates_and_exports_dense_weights_with_both_backbones() {
        fn check<M: EmbeddingModel>(model: &mut M) {
            let dir = projected_fixture();
            let mut cfg = config(1);
            cfg.train_projections = true;
            let load = |dir: &std::path::Path| {
                EmbeddingTrainer::new(cfg.clone())
                    .unwrap()
                    .with_pipeline(SentenceTransformerPipeline::from_dir(dir).unwrap().unwrap())
                    .unwrap()
            };
            let tokenizer = bert_tokenizer();
            let mut trainer = load(dir.path());
            let before = projection_weights(&trainer);
            trainer.run(model, &tokenizer, &pairs()).unwrap();
            let after = projection_weights(&trainer);
            assert!(after.iter().all(|w| w.is_finite()));
            assert!(before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-6));

            let output = tempfile::tempdir().unwrap();
            trainer
                .pipeline()
                .unwrap()
                .write_head(output.path(), 32, true)
                .unwrap();
            assert_eq!(projection_weights(&load(output.path())), after);
            assert_eq!(projection_weights(&load(dir.path())), before);
        }
        pmetal_runtime::compat::random::seed(31);
        check(&mut EncoderModel::from_config_str(BERT).unwrap());
        let mut adapted = AdaptedModel::attach(
            pmetal_models::DynamicModel::from_config(BERT).unwrap(),
            pmetal_core::LoraConfig::builder()
                .r(8)
                .alpha(16.0)
                .dropout(0.0)
                .build(),
        )
        .unwrap();
        check(&mut adapted);
    }

    #[test]
    fn projection_training_requires_a_dense_head_before_the_first_step() {
        let mut cfg = config(1);
        cfg.train_projections = true;
        let mut trainer = EmbeddingTrainer::new(cfg).unwrap();
        let mut model = EncoderModel::from_config_str(BERT).unwrap();
        let err = trainer
            .run(&mut model, &bert_tokenizer(), &pairs())
            .unwrap_err();
        assert!(err.to_string().contains("Dense"));
        assert_eq!(trainer.step, 0);
    }

    /// Training lowers the InfoNCE loss of both backbones: the whole encoder
    /// and LoRA adapters on it. Each starts from the same weights, so what moves is
    /// what trains.
    #[test]
    fn the_loss_falls_for_the_encoder_and_for_lora_adapters() {
        let tokenizer = bert_tokenizer();
        let dataset = pairs();

        // The whole encoder.
        pmetal_runtime::compat::random::seed(31);
        let mut encoder = EncoderModel::from_config_str(BERT).unwrap();
        let mut trainer = EmbeddingTrainer::new(config(40)).unwrap();
        let losses = trainer.run(&mut encoder, &tokenizer, &dataset).unwrap();
        pmetal_runtime::check_unobserved_error().unwrap();
        assert_eq!(losses.len(), 80);
        let (first, last) = (mean(&losses[..4]), mean(&losses[losses.len() - 4..]));
        assert!(last < 0.5 * first, "encoder: {first} -> {last}");

        // LoRA adapters on the same architecture.
        pmetal_runtime::compat::random::seed(31);
        let mut adapted = AdaptedModel::attach(
            pmetal_models::DynamicModel::from_config(BERT).unwrap(),
            pmetal_core::LoraConfig::builder()
                .r(8)
                .alpha(16.0)
                .dropout(0.0)
                .build(),
        )
        .unwrap();
        let before: Vec<_> = adapted
            .lora_parameters()
            .into_values()
            .map(|p| p.as_dtype(Dtype::Float32.as_i32()))
            .collect();
        let mut cfg = config(40);
        cfg.training.learning_rate = 1e-2;
        let mut trainer = EmbeddingTrainer::new(cfg).unwrap();
        let losses = trainer.run(&mut adapted, &tokenizer, &dataset).unwrap();
        pmetal_runtime::check_unobserved_error().unwrap();
        let (first, last) = (mean(&losses[..4]), mean(&losses[losses.len() - 4..]));
        assert!(last < 0.7 * first, "adapters: {first} -> {last}");
        let after: Vec<_> = adapted
            .lora_parameters()
            .into_values()
            .map(|p| p.as_dtype(Dtype::Float32.as_i32()))
            .collect();
        let moved = before.iter().zip(&after).any(|(b, a)| {
            let d = a.subtract(b).abs().max(None);
            d.eval();
            d.item_f32() > 1e-6
        });
        assert!(moved, "no adapter moved");
    }

    fn mean(v: &[f32]) -> f32 {
        v.iter().sum::<f32>() / v.len() as f32
    }

    /// The learning rate follows the schedule (warmup then decay) rather than
    /// the constant peak, and the gradient norm is reported.
    #[test]
    fn the_schedule_and_clipping_are_applied() {
        type Seen = std::sync::Arc<std::sync::Mutex<Vec<(f64, Option<f64>)>>>;
        struct Collect(Seen);
        impl TrainingCallback for Collect {
            fn on_step_end_with_metrics(&mut self, m: &pmetal_core::StepMetrics) {
                self.0.lock().unwrap().push((m.lr, m.grad_norm));
            }
        }
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut cfg = config(2);
        cfg.training.lr_scheduler = pmetal_core::LrSchedulerType::Linear;
        cfg.training.warmup_steps = 2;
        let mut trainer = EmbeddingTrainer::new(cfg).unwrap();
        trainer.add_callback(Box::new(Collect(seen.clone())));
        pmetal_runtime::compat::random::seed(31);
        let mut encoder = EncoderModel::from_config_str(BERT).unwrap();
        trainer
            .run(&mut encoder, &bert_tokenizer(), &pairs())
            .unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        let lrs: Vec<f64> = seen.iter().map(|s| s.0).collect();
        assert!(lrs[0] < lrs[1], "warmup: {lrs:?}");
        assert!(lrs[3] < lrs[2], "decay: {lrs:?}");
        assert!(seen.iter().all(|s| s.1.is_some_and(f64::is_finite)));
    }

    /// A callback's request to stop ends the run after the step in flight,
    /// cleanly, so the command saves what was trained.
    #[test]
    fn a_stop_request_ends_the_run_after_its_step() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct StopAfter(usize, std::sync::Arc<AtomicUsize>);
        impl TrainingCallback for StopAfter {
            fn on_step_end_with_metrics(&mut self, _: &pmetal_core::StepMetrics) {
                self.1.fetch_add(1, Ordering::SeqCst);
            }
            fn should_stop(&self) -> bool {
                self.1.load(Ordering::SeqCst) >= self.0
            }
        }
        let steps = std::sync::Arc::new(AtomicUsize::new(0));
        let mut trainer = EmbeddingTrainer::new(config(3)).unwrap();
        trainer.add_callback(Box::new(StopAfter(2, steps.clone())));
        pmetal_runtime::compat::random::seed(31);
        let mut encoder = EncoderModel::from_config_str(BERT).unwrap();
        let losses = trainer
            .run(&mut encoder, &bert_tokenizer(), &pairs())
            .unwrap();
        assert_eq!(losses.len(), 2, "stopped after the second step of 3 epochs");
        assert_eq!(steps.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn encoding_obeys_position_table_and_rejects_invalid_rows() {
        let mut cfg = config(1);
        cfg.max_seq_len = 128;
        let trainer = EmbeddingTrainer::new(cfg).unwrap();
        let mut encoder = EncoderModel::from_config_str(BERT).unwrap();
        let tokenizer = bert_tokenizer();
        let long = "one ".repeat(80);
        let truncated = "one ".repeat(30);
        let rows = trainer
            .encode(&mut encoder, &tokenizer, &[&long, &truncated])
            .unwrap();
        let values = rows.as_slice::<f32>();
        assert_eq!(&values[..32], &values[32..]);
        assert!(trainer.encode(&mut encoder, &tokenizer, &[]).is_err());
        assert!(tokenize_batch(&tokenizer, &["one"], 10, 4).is_err());
    }

    #[test]
    fn ranking_rejects_batches_without_training_signal() {
        let mut encoder = EncoderModel::from_config_str(BERT).unwrap();
        let mut cfg = config(1);
        let EmbeddingDataset::Pairs(mut data) = pairs() else {
            unreachable!()
        };
        data.truncate(1);
        let mut trainer = EmbeddingTrainer::new(cfg.clone()).unwrap();
        assert!(
            trainer
                .run(
                    &mut encoder,
                    &bert_tokenizer(),
                    &EmbeddingDataset::Pairs(data)
                )
                .is_err()
        );
        cfg.loss_type = EmbeddingLossType::CoSent;
        let mut trainer = EmbeddingTrainer::new(cfg).unwrap();
        assert!(
            trainer
                .run(&mut encoder, &bert_tokenizer(), &pairs())
                .is_err()
        );
    }

    #[test]
    fn the_configuration_is_validated_at_construction() {
        let with = |f: fn(&mut EmbeddingTrainerConfig)| {
            let mut c = config(1);
            f(&mut c);
            EmbeddingTrainer::new(c)
        };
        assert!(with(|_| {}).is_ok());
        assert!(with(|c| c.temperature = 0.0).is_err());
        assert!(with(|c| c.training.batch_size = 1).is_err());
        assert!(with(|c| c.max_seq_len = 1).is_err());
        assert!(
            with(|c| {
                c.loss_type = EmbeddingLossType::CoSent;
                c.normalize = false;
            })
            .is_err()
        );
        // A triplet loss on pair data is refused when it runs.
        let mut c = config(1);
        c.loss_type = EmbeddingLossType::Triplet;
        let mut trainer = EmbeddingTrainer::new(c).unwrap();
        let mut encoder = EncoderModel::from_config_str(BERT).unwrap();
        assert!(
            trainer
                .run(&mut encoder, &bert_tokenizer(), &pairs())
                .is_err()
        );
    }
}
