//! Pure-`std` streaming window constants and planning state for `pmetal-music`.
//!
//! Tracks token/frame/sample cursors for overlapping 768-frame DiT windows
//! without runtime array or tensor dependencies.

/// Semantic token & DiT latent frame rate (Hz).
pub const FRAME_RATE: usize = 25;
/// Output PCM audio sample rate (Hz).
pub const SAMPLE_RATE: u32 = 48_000;
/// Number of output audio channels (stereo).
pub const CHANNELS: u16 = 2;
/// Stereo sample frames produced per 25 Hz latent frame (`48000 / 25`).
pub const SAMPLES_PER_FRAME: usize = (SAMPLE_RATE as usize) / FRAME_RATE;
/// Samples held back at the tail of non-final windows (`480`, 10 ms ISTFT tail).
pub const CODEC_TAIL: usize = 480;
/// Context overlap frames preserved from the preceding DiT window.
pub const CONTEXT: usize = 256;
/// Novel frames per streaming DiT window after the initial window.
pub const HOP: usize = 512;
/// Maximum DiT streaming window length (`CONTEXT + HOP = 768`, 30.72 s).
pub const WINDOW_FRAMES: usize = CONTEXT + HOP;

/// Left-hand decoder context frame count prepended when publishing PCM audio.
pub const DECODER_CONTEXT_FRAMES: usize = 32;

/// A planned streaming DiT window along with its overlap coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowSpec {
    /// Start frame index in the full song token sequence.
    pub start: usize,
    /// End frame index (exclusive) in the full song token sequence.
    pub end: usize,
    /// Number of overlap frames from the previous window (`0` for the first window).
    pub overlap: usize,
    /// Number of trailing overlap frames blended between old and new predictions.
    pub redo: usize,
    /// Number of trailing frames withheld until the following window arrives.
    pub hold: usize,
}

/// Sample emission bounds for decoding a newly committed window suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleBounds {
    /// Global sample end index (exclusive) safe to publish for this window.
    pub publish_end: usize,
    /// First latent frame index included as left-hand decoder context.
    pub ctx_start_frame: usize,
    /// Start sample offset relative to `ctx_start_frame`.
    pub local_start_sample: usize,
    /// End sample offset (exclusive) relative to `ctx_start_frame`.
    pub local_end_sample: usize,
}

/// Pure-`std` cursor state machine for overlapping streaming music windows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowPlanner {
    redo: usize,
    seed: u64,
    total_tokens: usize,
    lm_done: bool,
    emitted_frames: usize,
    emitted_samples: usize,
    window_index: usize,
}

impl WindowPlanner {
    /// Create a planner with overlap crossfade length `redo` and RNG `seed`.
    pub fn new(redo: usize, seed: u64) -> Self {
        Self {
            redo,
            seed,
            total_tokens: 0,
            lm_done: false,
            emitted_frames: 0,
            emitted_samples: 0,
            window_index: 0,
        }
    }

    /// Total number of 25 Hz music tokens recorded so far.
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Total number of latent frames committed to the audio stream.
    pub fn emitted_frames(&self) -> usize {
        self.emitted_frames
    }

    /// Total number of 48 kHz stereo sample frames emitted so far.
    pub fn emitted_samples(&self) -> usize {
        self.emitted_samples
    }

    /// Number of windows committed so far.
    pub fn window_index(&self) -> usize {
        self.window_index
    }

    /// Whether token generation has been marked finished.
    pub fn is_done(&self) -> bool {
        self.lm_done
    }

    /// Window seed for the next DiT synthesis call.
    pub fn window_seed(&self) -> u64 {
        self.seed.wrapping_add(self.window_index as u64)
    }

    /// Record `count` newly buffered music tokens.
    pub fn add_tokens(&mut self, count: usize) {
        self.total_tokens += count;
    }

    /// Mark token generation as finished so the final window flushes cleanly.
    pub fn finish(&mut self) {
        self.lm_done = true;
    }

    /// Clone planner cursors with updated `redo` and `seed` for branching.
    pub fn fork(&self, redo: usize, seed: u64) -> Self {
        Self {
            redo,
            seed,
            total_tokens: self.total_tokens,
            lm_done: self.lm_done,
            emitted_frames: self.emitted_frames,
            emitted_samples: self.emitted_samples,
            window_index: self.window_index,
        }
    }

    /// Return the next ready DiT window `[start..end]`, if enough tokens are buffered.
    pub fn plan_next_window(&self) -> Option<WindowSpec> {
        let total = self.total_tokens;
        if total <= self.emitted_frames {
            return None;
        }
        let overlap = if self.emitted_frames == 0 {
            0
        } else {
            CONTEXT.min(self.emitted_frames)
        };
        let start = self.emitted_frames - overlap;
        let max_end = total.min(start + WINDOW_FRAMES);
        let ready = if self.lm_done {
            max_end > self.emitted_frames
        } else {
            max_end - self.emitted_frames >= HOP
                || (self.emitted_frames == 0 && total >= WINDOW_FRAMES)
        };
        if !ready {
            return None;
        }
        let is_final = self.lm_done && max_end == total;
        let hold = if is_final { 0 } else { self.redo };
        let eff_redo = if overlap == 0 {
            0
        } else {
            self.redo.min(overlap)
        };
        Some(WindowSpec {
            start,
            end: max_end,
            overlap,
            redo: eff_redo,
            hold,
        })
    }

    /// Commit `spec` by advancing `emitted_frames` and `window_index`.
    ///
    /// Returns the window-local `commit_end` frame count, or `None` when the
    /// window commits no frames past its overlap prefix.
    pub fn advance_window(&mut self, spec: &WindowSpec) -> Option<usize> {
        let expected = spec.end - spec.start;
        let commit_end = expected.saturating_sub(spec.hold);
        if commit_end <= spec.overlap {
            return None;
        }
        self.emitted_frames = spec.start + commit_end;
        self.window_index += 1;
        Some(commit_end)
    }

    /// Compute decoder slice and publish sample bounds after committing `spec`.
    ///
    /// Returns `None` if no new stable audio samples can be finalized yet.
    pub fn emit_sample_bounds(&self, spec: &WindowSpec) -> Option<SampleBounds> {
        let target_total_samples = self.emitted_frames * SAMPLES_PER_FRAME;
        let is_final = self.lm_done && spec.end == self.total_tokens;
        let publish_end = if is_final {
            target_total_samples
        } else {
            target_total_samples.saturating_sub(CODEC_TAIL)
        };
        if publish_end <= self.emitted_samples {
            return None;
        }
        let first_needed_frame = self.emitted_samples / SAMPLES_PER_FRAME;
        let ctx_start_frame = first_needed_frame.saturating_sub(DECODER_CONTEXT_FRAMES);
        let local_start_sample = self.emitted_samples - ctx_start_frame * SAMPLES_PER_FRAME;
        let local_end_sample = publish_end - ctx_start_frame * SAMPLES_PER_FRAME;
        Some(SampleBounds {
            publish_end,
            ctx_start_frame,
            local_start_sample,
            local_end_sample,
        })
    }

    /// Record `count` newly emitted stereo PCM sample frames.
    pub fn record_emitted_samples(&mut self, count: usize) {
        self.emitted_samples += count;
    }
}
