//! Training pipeline phase reporting and result types.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Phase reporting
// ---------------------------------------------------------------------------

/// Training pipeline phase for status reporting.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum TrainingPhase {
    ResolvingModel,
    ResolvingDataset,
    LoadingTokenizer,
    TokenizingDataset,
    LoadingModel,
    CompilingAneKernels,
    /// ANE was attempted but fell back to GPU. Contains the reason.
    AneFallback(String),
    Training,
    SavingWeights,
    Complete,
    Failed(String),
}

impl TrainingPhase {
    /// Human-readable status string.
    pub fn message(&self) -> &str {
        match self {
            Self::ResolvingModel => "Resolving model…",
            Self::ResolvingDataset => "Resolving dataset…",
            Self::LoadingTokenizer => "Loading tokenizer…",
            Self::TokenizingDataset => "Tokenizing dataset…",
            Self::LoadingModel => "Loading model…",
            Self::CompilingAneKernels => "Compiling ANE kernels…",
            Self::AneFallback(_) => "ANE unavailable, using GPU…",
            Self::Training => "Training…",
            Self::SavingWeights => "Saving weights…",
            Self::Complete => "Complete",
            Self::Failed(_) => "Failed",
        }
    }
}

/// Callback trait for receiving phase updates.
pub trait PhaseCallback: Send + Sync {
    fn on_phase(&self, phase: &TrainingPhase);
}

/// Blanket impl for closures.
impl<F: Fn(&TrainingPhase) + Send + Sync> PhaseCallback for F {
    fn on_phase(&self, phase: &TrainingPhase) {
        self(phase);
    }
}

// ---------------------------------------------------------------------------
// Result
// ---------------------------------------------------------------------------

/// Result of a completed training run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TrainingResult {
    pub final_loss: f64,
    pub total_steps: usize,
    pub total_tokens: usize,
    pub output_dir: PathBuf,
    /// The trained weights: a LoRA adapter, or for full-parameter ANE
    /// training the model's own weights (`model.safetensors`).
    pub lora_weights_path: PathBuf,
    /// What to do with the result, as commands to run: the lines the command
    /// line prints under "Next steps". The library prints nothing itself.
    pub next_steps: Vec<String>,
}

impl TrainingResult {
    /// The command line's closing summary: the run's totals, then
    /// [`next_steps`](Self::next_steps).
    pub fn console_summary(&self) -> String {
        let mut text = format!(
            "\n========================================\n  Training Complete!\n\
             ========================================\n\
             Final Loss:   {:.4}\n\
             Total Steps:  {}\n\
             Total Tokens: {}\n\
             Output:       {}\n\
             ========================================\n\nNext steps:",
            self.final_loss,
            self.total_steps,
            self.total_tokens,
            self.output_dir.display()
        );
        for step in &self.next_steps {
            text.push_str("\n  ");
            text.push_str(step);
        }
        text
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Emit a phase update if a callback is set.
pub(super) fn emit_phase(phase_cb: Option<&dyn PhaseCallback>, p: TrainingPhase) {
    if let Some(cb) = phase_cb {
        cb.on_phase(&p);
    }
}
