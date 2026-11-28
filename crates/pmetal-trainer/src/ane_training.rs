//! ANE training loop integration (dynamic weight pipeline).
//!
//! Bridges [`pmetal_metal::ane::dynamic_trainer::DynamicAneTrainer`] with
//! pmetal's callback system, training state tracking, and checkpointing.
//!
//! The dynamic pipeline compiles 9 ANE kernels once at startup and never
//! recompiles. Weight updates are injected via IOSurface memcpy.

use std::path::{Path, PathBuf};
use std::time::Instant;

use pmetal_core::{EvalMetrics, StepMetrics, TrainingCallback, TrainingState};
use pmetal_metal::ane::dynamic_trainer::{DynamicAneTrainer, DynamicAneTrainerConfig};

/// Configuration for the ANE training loop.
#[derive(Debug, Clone)]
pub struct AneTrainingLoopConfig {
    /// Inner dynamic ANE trainer configuration.
    pub trainer: DynamicAneTrainerConfig,
    /// Total number of training batches.
    pub num_batches: usize,
    /// Total max steps for LR schedule.
    pub max_steps: usize,
    /// Log metrics every N batches.
    pub log_every: usize,
    /// Save checkpoint every N batches.
    pub save_every: Option<usize>,
    /// Output directory for checkpoints.
    pub output_dir: PathBuf,
}

/// ANE training loop with callback and state tracking support.
///
/// Wraps `DynamicAneTrainer` to provide:
/// - `TrainingCallback` dispatch (progress, logging, metrics)
/// - `TrainingState` tracking (step, loss, tokens/sec)
/// - Periodic checkpointing
/// - No budget exhaustion handling needed (9 compiles total)
pub struct AneTrainingLoop {
    trainer: DynamicAneTrainer,
    state: TrainingState,
    callbacks: Vec<Box<dyn TrainingCallback>>,
    config: AneTrainingLoopConfig,
}

impl AneTrainingLoop {
    /// Create a new ANE training loop.
    pub fn new(config: AneTrainingLoopConfig) -> Self {
        let trainer = DynamicAneTrainer::new(config.trainer.clone());
        Self {
            trainer,
            state: TrainingState::default(),
            callbacks: Vec::new(),
            config,
        }
    }

    /// Add a training callback.
    pub fn add_callback(&mut self, callback: Box<dyn TrainingCallback>) {
        self.callbacks.push(callback);
    }

    /// Get a reference to the inner trainer.
    pub fn trainer(&self) -> &DynamicAneTrainer {
        &self.trainer
    }

    /// Get a mutable reference to the inner trainer.
    pub fn trainer_mut(&mut self) -> &mut DynamicAneTrainer {
        &mut self.trainer
    }

    /// Get the current training state.
    pub fn state(&self) -> &TrainingState {
        &self.state
    }

    /// Load weights into the trainer from a flat f32 buffer.
    pub fn load_weights_flat(&mut self, weights: &[f32]) {
        self.trainer.load_weights_flat(weights);
    }

    /// Load weights from SafeTensors files on disk.
    pub fn load_weights_safetensors(
        &mut self,
        path: &Path,
    ) -> Result<(), pmetal_metal::error::MetalError> {
        self.trainer.load_weights_safetensors(path)
    }

    /// Number of currently attached callbacks.
    pub fn callback_count(&self) -> usize {
        self.callbacks.len()
    }

    /// Take ownership of all attached callbacks (used to preserve caller
    /// callbacks when ANE training falls back to GPU).
    pub fn take_callbacks(&mut self) -> Vec<Box<dyn TrainingCallback>> {
        std::mem::take(&mut self.callbacks)
    }

    /// Write the trained weights to `path`, an f32 safetensors file under
    /// the checkpoint's own tensor names.
    pub fn save_model(&self, path: &Path) -> Result<(), pmetal_metal::error::MetalError> {
        self.trainer.save_safetensors(path)
    }

    /// Resume from a checkpoint directory this loop wrote: the weights, the
    /// optimizer's moments and step count, and the training state, so that
    /// [`train`](Self::train) continues from the step it was saved at with the
    /// update the uninterrupted run would have taken. Call it in place of
    /// `load_weights_*`, before [`compile_kernels`](Self::compile_kernels).
    pub fn resume_from(&mut self, dir: &Path) -> Result<(), pmetal_metal::error::MetalError> {
        self.trainer
            .load_weights_safetensors(&dir.join("model.safetensors"))?;
        self.trainer.load_optimizer_state(dir)?;
        let state_path = dir.join("training_state.json");
        let state = std::fs::read_to_string(&state_path)
            .map_err(|e| format!("{}: {e}", state_path.display()))
            .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
            .map_err(|e| {
                pmetal_metal::error::MetalError::InvalidConfig(format!("training state: {e}"))
            })?;
        self.state = state;
        tracing::info!(step = self.state.step, "Resumed the ANE training state");
        Ok(())
    }

    /// Install a vocab map, so batches can carry compact u16 token ids.
    ///
    /// Must be called after `load_weights_*` and before `compile_kernels()`.
    pub fn install_vocab_map(&mut self, vocab_map: pmetal_metal::ane::dynamic_trainer::VocabMap) {
        self.trainer.install_vocab_map(vocab_map);
    }

    /// Compile dynamic ANE kernels (one-time operation).
    pub fn compile_kernels(&mut self) -> Result<(), pmetal_metal::error::MetalError> {
        self.trainer.compile_kernels()
    }

    /// Run the full training loop over the provided data.
    ///
    /// `data` is a slice of batches, where each batch is a slice of
    /// `(input_tokens, target_tokens)` pairs for gradient accumulation.
    ///
    /// Run one epoch of training over `data`. Kernels must be compiled first.
    pub fn train(
        &mut self,
        data: &[Vec<(Vec<u16>, Vec<u16>)>],
    ) -> Result<TrainingState, pmetal_metal::error::MetalError> {
        self.train_epochs(data, 1)
    }

    /// Run `num_epochs` epochs of training over `data`, firing `on_train_start`
    /// and `on_train_end` once, tracking global step separately from within-epoch
    /// batch index, and honoring callback cancellation (`cb.should_stop()`).
    pub fn train_epochs(
        &mut self,
        data: &[Vec<(Vec<u16>, Vec<u16>)>],
        num_epochs: usize,
    ) -> Result<TrainingState, pmetal_metal::error::MetalError> {
        let start = Instant::now();
        let num_epochs = num_epochs.max(1);

        for cb in &mut self.callbacks {
            cb.on_train_start();
        }

        let num_batches = data.len().min(self.config.num_batches);
        let seq_len = self.config.trainer.seq_len;
        let max_steps = self.config.max_steps;

        // A resumed run continues from the epoch and batch it was saved at.
        let start_epoch = self.state.step.checked_div(num_batches).unwrap_or(0);
        let mut first_batch = self.state.step.checked_rem(num_batches).unwrap_or(0);

        'epochs: for epoch in start_epoch..num_epochs {
            tracing::info!(epoch = epoch + 1, total = num_epochs, "Starting epoch");
            for (batch_idx, batch) in data.iter().enumerate().take(num_batches).skip(first_batch) {
                if max_steps > 0 && self.state.step >= max_steps {
                    tracing::info!(
                        step = self.state.step,
                        max_steps,
                        "ANE training reached max_steps"
                    );
                    break 'epochs;
                }
                if self.callbacks.iter().any(|cb| cb.should_stop()) {
                    tracing::info!(step = self.state.step, "ANE training stopped by callback");
                    break 'epochs;
                }

                let global_step = self.state.step;
                if global_step == 0 {
                    tracing::info!(
                        "ANE training: warming up (first step initializes optimizer)..."
                    );
                }

                for cb in &mut self.callbacks {
                    cb.on_step_start(global_step);
                }

                // No budget check needed — dynamic pipeline never recompiles.
                let loss = self.trainer.train_batch(batch, max_steps)?;

                // Detect ANE throughput degradation (~2-3x slowdown after ~40 steps)
                // and recompile kernels to recover. The check is O(1) — ring buffer
                // average vs. baseline — so it adds no measurable overhead.
                if self.trainer.check_degradation() {
                    tracing::info!(
                        step = global_step + 1,
                        "ANE throughput degradation detected, refreshing kernels"
                    );
                    self.trainer.refresh_kernels()?;
                }

                // Update state
                self.state.step = global_step + 1;
                self.state.loss = loss as f64;
                let lr = self.trainer.last_learning_rate();
                self.state.learning_rate = f64::from(lr);
                self.state.tokens_processed += batch.len() * seq_len;
                self.state.elapsed_secs = start.elapsed().as_secs_f64();

                // Log
                if self.state.step % self.config.log_every.max(1) == 0 {
                    let tok_sec =
                        self.state.tokens_processed as f64 / self.state.elapsed_secs.max(0.001);
                    tracing::info!(
                        epoch = epoch + 1,
                        batch = batch_idx + 1,
                        step = self.state.step,
                        loss = format!("{:.4}", loss),
                        tok_sec = format!("{:.0}", tok_sec),
                        compiles = self.trainer.compile_count(),
                        "Training step"
                    );
                }

                let timings = &self.trainer.last_timings;
                let tok_sec =
                    self.state.tokens_processed as f64 / self.state.elapsed_secs.max(0.001);
                let metrics = StepMetrics {
                    step: self.state.step,
                    epoch,
                    total_epochs: num_epochs,
                    total_steps: max_steps,
                    loss: loss as f64,
                    lr: f64::from(lr),
                    tok_sec,
                    ane_fwd_ms: timings.ane_fwd_us as f64 / 1000.0,
                    ane_bwd_ms: timings.ane_bwd_us as f64 / 1000.0,
                    rmsnorm_ms: timings.rmsnorm_us as f64 / 1000.0,
                    cblas_ms: timings.cblas_dw_us as f64 / 1000.0,
                    adam_ms: timings.adam_us as f64 / 1000.0,
                    total_ms: timings.total_us as f64 / 1000.0,
                    tokens: batch.len() * seq_len,
                    grad_norm: None,
                    io_staging_ms: timings.io_write_us as f64 / 1000.0
                        + timings.io_read_us as f64 / 1000.0,
                    optimizer_ms: timings.adam_us as f64 / 1000.0,
                    ..Default::default()
                };
                for cb in &mut self.callbacks {
                    cb.on_step_end_with_metrics(&metrics);
                }

                // Periodic checkpoint
                if let Some(save_every) = self.config.save_every {
                    if save_every > 0 && self.state.step % save_every == 0 {
                        let path = self
                            .config
                            .output_dir
                            .join(format!("checkpoint-{}", self.state.step));
                        self.save_checkpoint(&path);
                    }
                }
            }
            first_batch = 0;

            let metrics = EvalMetrics {
                loss: self.state.loss,
                perplexity: self.state.loss.exp(),
                accuracy: None,
                custom: Default::default(),
            };
            for cb in &mut self.callbacks {
                cb.on_epoch_end(epoch, &metrics);
            }
        }

        for cb in &mut self.callbacks {
            cb.on_train_end();
        }

        Ok(self.state.clone())
    }

    /// Save a checkpoint.
    fn save_checkpoint(&mut self, path: &Path) {
        tracing::info!(path = %path.display(), step = self.state.step, "Saving ANE checkpoint");

        if let Err(e) = std::fs::create_dir_all(path) {
            tracing::error!(error = %e, "Failed to create checkpoint directory");
            return;
        }

        // The weights, which a checkpoint used to leave out.
        let weights_path = path.join("model.safetensors");
        if let Err(e) = self.save_model(&weights_path) {
            tracing::error!(error = %e, "Failed to write checkpoint weights");
        }

        // The optimizer's moments and step count: without them a resume
        // restarts Adam cold, at step 1 of its bias correction.
        if let Err(e) = self.trainer.save_optimizer_state(path) {
            tracing::error!(error = %e, "Failed to write the optimizer state");
        }

        let state_path = path.join("training_state.json");
        match serde_json::to_string_pretty(&self.state) {
            Ok(json) => {
                if let Err(e) = std::fs::write(&state_path, json) {
                    tracing::error!(error = %e, "Failed to write training state");
                }
            }
            Err(e) => {
                tracing::error!(error = %e, "Failed to serialize training state");
            }
        }

        for cb in &mut self.callbacks {
            cb.on_save(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ane_training_loop_creation() {
        let config = AneTrainingLoopConfig {
            trainer: DynamicAneTrainerConfig {
                dim: 64,
                hidden_dim: 128,
                n_heads: 4,
                n_layers: 2,
                vocab_size: 100,
                seq_len: 16,
                ..Default::default()
            },
            num_batches: 10,
            max_steps: 100,
            log_every: 1,
            save_every: None,
            output_dir: PathBuf::from("/tmp/ane-test"),
        };

        let training_loop = AneTrainingLoop::new(config);
        assert_eq!(training_loop.state().step, 0);
        assert_eq!(training_loop.trainer().config().n_layers, 2);
        assert_eq!(training_loop.trainer().compile_count(), 0);
    }

    /// A checkpoint carries what a resume needs: the weights, the optimizer's
    /// step, and the training state the loop continues from.
    #[test]
    fn a_checkpoint_resumes_the_weights_the_optimizer_and_the_step() {
        let config = AneTrainingLoopConfig {
            trainer: DynamicAneTrainerConfig {
                dim: 16,
                hidden_dim: 32,
                n_heads: 4,
                n_kv_heads: 2,
                n_layers: 2,
                vocab_size: 50,
                seq_len: 4,
                ..Default::default()
            },
            num_batches: 10,
            max_steps: 100,
            log_every: 1,
            save_every: None,
            output_dir: PathBuf::from("unused"),
        };
        let mut training_loop = AneTrainingLoop::new(config.clone());
        let n = training_loop.trainer().export_weights_flat().len();
        let weights: Vec<f32> = (0..n).map(|i| (i % 89) as f32 * 0.002 - 0.08).collect();
        training_loop.load_weights_flat(&weights);
        training_loop.state.step = 7;
        training_loop.state.loss = 3.25;

        let dir = tempfile::tempdir().unwrap();
        training_loop.save_checkpoint(dir.path());
        assert!(dir.path().join("optimizer.safetensors").exists());

        let mut resumed = AneTrainingLoop::new(config);
        resumed.resume_from(dir.path()).unwrap();
        assert_eq!(resumed.state().step, 7);
        assert_eq!(resumed.state().loss, 3.25);
        assert_eq!(resumed.trainer().export_weights_flat(), weights);
        // A directory with no checkpoint is refused.
        assert!(resumed.resume_from(&dir.path().join("absent")).is_err());
    }

    #[test]
    fn test_ane_training_loop_with_callback() {
        use std::sync::{Arc, Mutex};

        struct TestCallback {
            steps: Arc<Mutex<Vec<usize>>>,
        }

        impl TrainingCallback for TestCallback {
            fn on_step_end(&mut self, step: usize, _loss: f64) {
                self.steps.lock().unwrap().push(step);
            }
        }

        let steps = Arc::new(Mutex::new(Vec::new()));
        let config = AneTrainingLoopConfig {
            trainer: DynamicAneTrainerConfig {
                dim: 64,
                hidden_dim: 128,
                n_heads: 4,
                n_layers: 2,
                vocab_size: 100,
                seq_len: 16,
                ..Default::default()
            },
            num_batches: 10,
            max_steps: 100,
            log_every: 1,
            save_every: None,
            output_dir: PathBuf::from("/tmp/ane-test"),
        };

        let mut training_loop = AneTrainingLoop::new(config);
        training_loop.add_callback(Box::new(TestCallback {
            steps: steps.clone(),
        }));

        assert_eq!(training_loop.state().step, 0);
    }
}
