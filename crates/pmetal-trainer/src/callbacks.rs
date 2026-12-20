//! Training callbacks for monitoring and logging.
//!
//! This module provides various callbacks for training visualization and logging:
//!
//! - [`ProgressCallback`] - Progress bar for training visualization
//! - [`LoggingCallback`] - Basic logging with tracing
//! - [`MetricsJsonCallback`] - JSONL metrics file (Wandb-compatible import)
//! - [`TensorBoardCallback`] - TensorBoard event files
//!
//! # Wandb Integration
//!
//! For Wandb integration, use [`MetricsJsonCallback`] to write JSONL metrics files,
//! then import them using Wandb's offline sync:
//!
//! ```bash
//! wandb sync --include-offline --include-synced path/to/metrics.jsonl
//! ```

use pmetal_core::{EvalMetrics, StepMetrics, TrainingCallback};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Progress bar callback for training visualization.
pub struct ProgressCallback {
    progress: indicatif::ProgressBar,
}

impl ProgressCallback {
    /// Create a new progress callback.
    pub fn new(total_steps: usize) -> Self {
        let progress = indicatif::ProgressBar::new(total_steps as u64);
        progress.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta}) {msg}")
                .expect("invariant: hardcoded progress bar template is valid")
                .progress_chars("#>-"),
        );
        Self { progress }
    }
}

impl TrainingCallback for ProgressCallback {
    fn on_train_start(&mut self) {
        self.progress.reset();
    }

    fn on_train_end(&mut self) {
        self.progress.finish_with_message("Training complete!");
    }

    fn on_step_end(&mut self, step: usize, loss: f64) {
        self.progress.set_position(step as u64);
        self.progress.set_message(format!("loss: {:.4}", loss));
    }
}

/// Logging callback for training metrics.
pub struct LoggingCallback {
    log_every: usize,
}

impl LoggingCallback {
    /// Create a new logging callback.
    pub fn new(log_every: usize) -> Self {
        Self {
            log_every: log_every.max(1),
        }
    }
}

impl TrainingCallback for LoggingCallback {
    fn on_step_end(&mut self, step: usize, loss: f64) {
        if step % self.log_every == 0 {
            tracing::info!(step = step, loss = loss, "Training step");
        }
    }

    fn on_epoch_end(&mut self, epoch: usize, metrics: &EvalMetrics) {
        tracing::info!(
            epoch = epoch,
            loss = metrics.loss,
            perplexity = metrics.perplexity,
            "Epoch complete"
        );
    }
}

/// JSONL metrics callback for Wandb-compatible logging.
///
/// Writes training metrics to a JSONL file that can be imported into Wandb
/// using `wandb sync` or imported into other visualization tools.
///
/// # Example
///
/// ```
/// use pmetal_core::TrainingCallback;
/// use pmetal_trainer::callbacks::MetricsJsonCallback;
///
/// let path = std::env::temp_dir().join(format!("pmetal-doc-metrics-{:?}.jsonl", std::thread::current().id()));
/// let mut callback = MetricsJsonCallback::new(&path)?;
/// callback.on_step_end(1, 0.42);
/// callback.on_train_end();
/// std::fs::remove_file(&path)?;
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// The output format is JSONL with one JSON object per line:
///
/// ```json
/// {"step": 0, "loss": 2.5, "epoch": 0, "timestamp": "2024-12-31T12:00:00Z"}
/// {"step": 1, "loss": 2.3, "epoch": 0, "timestamp": "2024-12-31T12:00:01Z"}
/// ```
pub struct MetricsJsonCallback {
    writer: BufWriter<File>,
    path: PathBuf,
    current_epoch: usize,
    run_name: Option<String>,
    config: Option<serde_json::Value>,
}

impl MetricsJsonCallback {
    /// Create a new JSONL metrics callback.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the output JSONL file
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be created.
    pub fn new(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();

        // Create parent directory if needed
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;

        Ok(Self {
            writer: BufWriter::new(file),
            path,
            current_epoch: 0,
            run_name: None,
            config: None,
        })
    }

    /// Set an optional run name for identification.
    pub fn with_run_name(mut self, name: impl Into<String>) -> Self {
        self.run_name = Some(name.into());
        self
    }

    /// Set training configuration to log at start.
    pub fn with_config(mut self, config: serde_json::Value) -> Self {
        self.config = Some(config);
        self
    }

    /// Get the path to the metrics file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn write_entry(&mut self, entry: serde_json::Value) {
        if let Ok(line) = serde_json::to_string(&entry) {
            let _ = writeln!(self.writer, "{}", line);
        }
    }
}

impl TrainingCallback for MetricsJsonCallback {
    fn on_train_start(&mut self) {
        let timestamp = chrono::Utc::now().to_rfc3339();
        let mut entry = serde_json::json!({
            "event": "train_start",
            "timestamp": timestamp,
        });

        if let Some(ref name) = self.run_name {
            entry["run_name"] = serde_json::json!(name);
        }

        if let Some(ref config) = self.config {
            entry["config"] = config.clone();
        }

        self.write_entry(entry);
        let _ = self.writer.flush();
    }

    fn on_train_end(&mut self) {
        let timestamp = chrono::Utc::now().to_rfc3339();
        self.write_entry(serde_json::json!({
            "event": "train_end",
            "timestamp": timestamp,
        }));
        let _ = self.writer.flush();
    }

    fn on_epoch_start(&mut self, epoch: usize) {
        self.current_epoch = epoch;
    }

    fn on_epoch_end(&mut self, epoch: usize, metrics: &EvalMetrics) {
        let timestamp = chrono::Utc::now().to_rfc3339();
        self.write_entry(serde_json::json!({
            "event": "epoch_end",
            "epoch": epoch,
            "loss": metrics.loss,
            "perplexity": metrics.perplexity,
            "timestamp": timestamp,
        }));
        let _ = self.writer.flush();
    }

    fn on_step_end(&mut self, step: usize, loss: f64) {
        let timestamp = chrono::Utc::now().to_rfc3339();
        self.write_entry(serde_json::json!({
            "step": step,
            "epoch": self.current_epoch,
            "loss": loss,
            "timestamp": timestamp,
        }));

        // Flush frequently so TUI/GUI watchers see metrics promptly.
        if step <= 20 || step % 5 == 0 {
            let _ = self.writer.flush();
        }
    }

    fn on_step_end_with_metrics(&mut self, metrics: &StepMetrics) {
        let timestamp = chrono::Utc::now().to_rfc3339();
        self.write_entry(serde_json::json!({
            "step": metrics.step,
            "epoch": metrics.epoch,
            "total_epochs": metrics.total_epochs,
            "total_steps": metrics.total_steps,
            "loss": metrics.loss,
            "lr": metrics.lr,
            "tok_sec": metrics.tok_sec,
            "ane_fwd_ms": metrics.ane_fwd_ms,
            "ane_bwd_ms": metrics.ane_bwd_ms,
            "rmsnorm_ms": metrics.rmsnorm_ms,
            "cblas_ms": metrics.cblas_ms,
            "adam_ms": metrics.adam_ms,
            "total_ms": metrics.total_ms,
            "tokens": metrics.tokens,
            "grad_norm": metrics.grad_norm,
            "timestamp": timestamp,
        }));

        // Flush frequently so TUI/GUI watchers see metrics promptly.
        // The first 20 steps flush every step; after that every 5 steps.
        if metrics.step <= 20 || metrics.step % 5 == 0 {
            let _ = self.writer.flush();
        }
    }

    fn on_save(&mut self, path: &Path) {
        let timestamp = chrono::Utc::now().to_rfc3339();
        self.write_entry(serde_json::json!({
            "event": "checkpoint_saved",
            "path": path.display().to_string(),
            "timestamp": timestamp,
        }));
        let _ = self.writer.flush();
    }
}

/// TensorBoard callback for real-time training visualization.
///
/// Writes training metrics to TensorBoard event files that can be viewed
/// using `tensorboard --logdir <path>`.
///
/// # Example
///
/// ```
/// use pmetal_core::TrainingCallback;
/// use pmetal_trainer::callbacks::TensorBoardCallback;
///
/// let log_dir = std::env::temp_dir().join(format!("pmetal-doc-tb-{:?}", std::thread::current().id()));
/// let mut callback = TensorBoardCallback::new(&log_dir)?;
/// callback.on_step_end(1, 0.42);
/// callback.on_train_end();
/// std::fs::remove_dir_all(&log_dir)?;
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct TensorBoardCallback {
    writer: crate::tensorboard::EventWriter,
    log_dir: PathBuf,
    current_epoch: usize,
}

impl TensorBoardCallback {
    /// Create a new TensorBoard callback.
    ///
    /// # Arguments
    ///
    /// * `log_dir` - Directory to write TensorBoard event files
    ///
    /// # Errors
    ///
    /// Returns an error if the directory or event file cannot be created.
    pub fn new(log_dir: impl AsRef<Path>) -> std::io::Result<Self> {
        let log_dir = log_dir.as_ref().to_path_buf();
        let writer = crate::tensorboard::EventWriter::new(&log_dir)?;

        Ok(Self {
            writer,
            log_dir,
            current_epoch: 0,
        })
    }

    /// Get the log directory path.
    pub fn log_dir(&self) -> &Path {
        &self.log_dir
    }
}

impl TrainingCallback for TensorBoardCallback {
    fn on_train_start(&mut self) {
        tracing::info!(
            log_dir = %self.log_dir.display(),
            "TensorBoard logging started"
        );
    }

    fn on_train_end(&mut self) {
        let _ = self.writer.flush();
        tracing::info!("TensorBoard logging complete");
    }

    fn on_epoch_start(&mut self, epoch: usize) {
        self.current_epoch = epoch;
    }

    fn on_epoch_end(&mut self, epoch: usize, metrics: &EvalMetrics) {
        let _ = self.writer.add_scalars(
            &[
                ("epoch/loss", metrics.loss as f32),
                ("epoch/perplexity", metrics.perplexity as f32),
            ],
            epoch as i64,
        );
        let _ = self.writer.flush();
    }

    fn on_step_end(&mut self, step: usize, loss: f64) {
        let _ = self.writer.add_scalars(
            &[
                ("train/loss", loss as f32),
                ("train/epoch", self.current_epoch as f32),
            ],
            step as i64,
        );

        // Flush every 50 steps to reduce I/O overhead
        if step % 50 == 0 {
            let _ = self.writer.flush();
        }
    }

    fn on_step_end_with_metrics(&mut self, metrics: &StepMetrics) {
        let mut scalars = vec![
            ("train/loss", metrics.loss as f32),
            ("train/lr", metrics.lr as f32),
            ("train/tok_sec", metrics.tok_sec as f32),
            ("train/epoch", metrics.epoch as f32),
        ];
        if let Some(grad_norm) = metrics.grad_norm {
            scalars.push(("train/grad_norm", grad_norm as f32));
        }
        let _ = self.writer.add_scalars(&scalars, metrics.step as i64);
        if metrics.step % 50 == 0 {
            let _ = self.writer.flush();
        }
    }
}

/// Composite callback that forwards events to multiple callbacks.
///
/// Useful for combining multiple logging backends (e.g., progress bar + JSONL + TensorBoard).
///
/// # Example
///
/// ```
/// use pmetal_trainer::callbacks::{CompositeCallback, MetricsJsonCallback, ProgressCallback};
///
/// let path = std::env::temp_dir().join(format!("pmetal-doc-composite-{:?}.jsonl", std::thread::current().id()));
/// let mut composite = CompositeCallback::new();
/// composite.add(Box::new(ProgressCallback::new(1000)));
/// composite.add(Box::new(MetricsJsonCallback::new(&path)?));
/// assert_eq!(composite.len(), 2);
/// drop(composite);
/// std::fs::remove_file(&path)?;
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct CompositeCallback {
    callbacks: Vec<Box<dyn TrainingCallback>>,
}

impl CompositeCallback {
    /// Create a new empty composite callback.
    pub fn new() -> Self {
        Self {
            callbacks: Vec::new(),
        }
    }

    /// Add a callback to the composite.
    pub fn add(&mut self, callback: Box<dyn TrainingCallback>) {
        self.callbacks.push(callback);
    }

    /// Get the number of callbacks.
    pub fn len(&self) -> usize {
        self.callbacks.len()
    }

    /// Check if there are no callbacks.
    pub fn is_empty(&self) -> bool {
        self.callbacks.is_empty()
    }
}

impl Default for CompositeCallback {
    fn default() -> Self {
        Self::new()
    }
}

impl TrainingCallback for CompositeCallback {
    fn on_train_start(&mut self) {
        for cb in &mut self.callbacks {
            cb.on_train_start();
        }
    }

    fn on_train_end(&mut self) {
        for cb in &mut self.callbacks {
            cb.on_train_end();
        }
    }

    fn on_epoch_start(&mut self, epoch: usize) {
        for cb in &mut self.callbacks {
            cb.on_epoch_start(epoch);
        }
    }

    fn on_epoch_end(&mut self, epoch: usize, metrics: &EvalMetrics) {
        for cb in &mut self.callbacks {
            cb.on_epoch_end(epoch, metrics);
        }
    }

    fn on_step_start(&mut self, step: usize) {
        for cb in &mut self.callbacks {
            cb.on_step_start(step);
        }
    }

    fn on_step_end(&mut self, step: usize, loss: f64) {
        for cb in &mut self.callbacks {
            cb.on_step_end(step, loss);
        }
    }

    fn on_step_end_with_metrics(&mut self, metrics: &StepMetrics) {
        for cb in &mut self.callbacks {
            cb.on_step_end_with_metrics(metrics);
        }
    }

    fn on_save(&mut self, path: &Path) {
        for cb in &mut self.callbacks {
            cb.on_save(path);
        }
    }

    fn on_lr_event(&mut self, event: &str) {
        for cb in &mut self.callbacks {
            cb.on_lr_event(event);
        }
    }

    fn should_stop(&self) -> bool {
        self.callbacks.iter().any(|cb| cb.should_stop())
    }
}

impl From<Vec<Box<dyn TrainingCallback>>> for CompositeCallback {
    fn from(callbacks: Vec<Box<dyn TrainingCallback>>) -> Self {
        Self { callbacks }
    }
}

/// The telemetry of one step of a loop with no epochs and no timing
/// breakdown (pretraining, the MTP and draft trainers): what the callbacks'
/// [`on_step_end_with_metrics`](TrainingCallback::on_step_end_with_metrics)
/// takes. `tokens` is zero for a loop that does not count them.
pub fn plain_step_metrics(
    step: usize,
    total_steps: usize,
    loss: f64,
    lr: f64,
    tokens: usize,
    elapsed: std::time::Duration,
) -> StepMetrics {
    let secs = elapsed.as_secs_f64();
    let mut metrics = StepMetrics::default();
    metrics.step = step;
    metrics.total_epochs = 1;
    metrics.total_steps = total_steps;
    metrics.loss = loss;
    metrics.lr = lr;
    metrics.tok_sec = if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    };
    metrics.total_ms = secs * 1000.0;
    metrics.tokens = tokens;
    metrics
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct RecordingCallback {
        events: Arc<Mutex<Vec<String>>>,
        stop: bool,
    }

    impl TrainingCallback for RecordingCallback {
        fn on_train_start(&mut self) {
            self.events.lock().unwrap().push("start".into());
        }
        fn on_step_end(&mut self, step: usize, loss: f64) {
            self.events
                .lock()
                .unwrap()
                .push(format!("step:{step}:{loss:.2}"));
        }
        fn should_stop(&self) -> bool {
            self.stop
        }
    }

    #[test]
    fn metrics_json_callback_writes_valid_jsonl_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub/metrics.jsonl");
        let mut cb = MetricsJsonCallback::new(&path)
            .unwrap()
            .with_run_name("unit-run");

        cb.on_train_start();
        let m = plain_step_metrics(
            3,
            10,
            1.25,
            1e-4,
            200,
            std::time::Duration::from_millis(500),
        );
        assert_eq!(m.step, 3);
        assert!((m.tok_sec - 400.0).abs() < 1e-6);
        assert!((m.total_ms - 500.0).abs() < 1e-6);
        cb.on_step_end_with_metrics(&m);
        cb.on_train_end();

        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["event"], "train_start");
        assert_eq!(lines[0]["run_name"], "unit-run");
        assert_eq!(lines[1]["step"], 3);
        assert_eq!(lines[1]["loss"], 1.25);
        assert_eq!(lines[1]["tokens"], 200);
        assert_eq!(lines[2]["event"], "train_end");
    }

    #[test]
    fn composite_callback_forwards_events_and_stop_signal() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut composite = CompositeCallback::new();
        composite.add(Box::new(RecordingCallback {
            events: Arc::clone(&events),
            stop: false,
        }));
        composite.add(Box::new(RecordingCallback {
            events: Arc::clone(&events),
            stop: true,
        }));

        composite.on_train_start();
        composite.on_step_end(2, 0.75);
        assert!(composite.should_stop());
        assert_eq!(
            *events.lock().unwrap(),
            vec!["start", "start", "step:2:0.75", "step:2:0.75"]
        );
    }
}
