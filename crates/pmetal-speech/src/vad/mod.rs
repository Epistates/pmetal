//! Standalone 32 ms frame Voice Activity Detection (VAD).
//!
//! Designed for low-latency full-duplex voice pipelines (`16 kHz` mono PCM,
//! `512` samples = `32 ms` per frame). Provides:
//! - [`AdaptiveEnergyVad`]: zero-dependency adaptive noise-floor energy +
//!   zero-crossing rate detector suitable for embedded / offline deployments.
//! - [`SileroVadBackend`] / [`NeuralVadScorer`]: neural probability interface
//!   compatible with Silero VAD v5 (`[512]` audio frame + persistent recurrent
//!   state `[2, 1, 128]`), so callers can plug in Core ML, ANE, or MLX weights.
//! - [`VadProcessor`]: stateful framer that accepts arbitrary chunk sizes,
//!   buffers partial frames until 512 samples accumulate, runs hysteresis
//!   (`min_speech_frames` / `min_silence_frames`), emits [`VadEvent`]s, and
//!   fires optional `on_start` / `on_end` callbacks.

/// Default audio sample rate expected by the 32 ms VAD (16 kHz).
pub const VAD_SAMPLE_RATE: u32 = 16_000;
/// Exact sample count per frame at [`VAD_SAMPLE_RATE`] (512 samples = 32 ms).
pub const VAD_FRAME_SAMPLES: usize = 512;
/// Duration of a single VAD frame in milliseconds.
pub const VAD_FRAME_MS: u64 = 32;
/// Number of hidden-state elements in a Silero-compatible `[2, 1, 128]` tensor.
pub const SILERO_STATE_LEN: usize = 2 * 128;

/// Frame-level classification decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadDecision {
    /// Non-speech / background noise.
    Silence,
    /// Active speech.
    Speech,
}

/// Transition or steady-state event emitted once per 32 ms frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadEvent {
    /// Transition from silence into active speech.
    SpeechStart {
        /// Zero-based 32 ms frame index.
        frame_index: u64,
        /// Elapsed stream timestamp in milliseconds.
        timestamp_ms: u64,
        /// Speech probability in `[0.0, 1.0]`.
        prob: f32,
    },
    /// Ongoing speech frame after [`VadEvent::SpeechStart`].
    SpeechFrame {
        /// Zero-based 32 ms frame index.
        frame_index: u64,
        /// Speech probability in `[0.0, 1.0]`.
        prob: f32,
    },
    /// Transition from active speech back to silence.
    SpeechEnd {
        /// Zero-based 32 ms frame index.
        frame_index: u64,
        /// Elapsed stream timestamp in milliseconds.
        timestamp_ms: u64,
        /// Total duration of the ended speech segment in milliseconds.
        duration_ms: u64,
    },
    /// Ongoing silence frame.
    Silence,
}

/// Hysteresis and detector thresholds for [`VadProcessor`] and [`AdaptiveEnergyVad`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    /// Probability threshold at or above which a frame counts as speech.
    pub threshold: f32,
    /// Release threshold below which an active speech segment counts silence.
    /// Defaults slightly below [`Self::threshold`] for Schmitt-trigger hysteresis.
    pub release_threshold: f32,
    /// Consecutive speech frames required to emit [`VadEvent::SpeechStart`].
    pub min_speech_frames: usize,
    /// Consecutive silence frames required to emit [`VadEvent::SpeechEnd`].
    pub min_silence_frames: usize,
    /// Minimum RMS floor (dBFS) used by [`AdaptiveEnergyVad`].
    pub energy_floor_db: f32,
    /// Signal-to-noise margin (dB) above the adaptive noise floor for full speech prob.
    pub snr_margin_db: f32,
    /// Exponential smoothing factor for updating the background noise floor.
    pub noise_adapt_alpha: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            release_threshold: 0.35,
            min_speech_frames: 2,
            min_silence_frames: 10, // 320 ms hangover
            energy_floor_db: -55.0,
            snr_margin_db: 12.0,
            noise_adapt_alpha: 0.05,
        }
    }
}

/// Per-frame speech probability scorer operating on [`VAD_FRAME_SAMPLES`] mono samples.
pub trait VadScorer: Send {
    /// Score one 32 ms frame (`frame.len() == VAD_FRAME_SAMPLES`) in `[0.0, 1.0]`.
    fn score(&mut self, frame: &[f32]) -> f32;

    /// Clear any internal noise-floor or recurrent hidden state.
    fn reset(&mut self);
}

/// Silero-compatible neural VAD inference backend interface.
///
/// Matches Silero VAD v5's streaming contract: each step consumes one 512-sample
/// 16 kHz mono frame plus the recurrent LSTM state (`[2, 1, 128]` flattened to
/// [`SILERO_STATE_LEN`] floats), mutating `state` in place and returning the
/// speech probability in `[0.0, 1.0]`.
pub trait SileroVadBackend: Send {
    /// Run one 32 ms neural VAD step, updating `state` in place.
    fn infer_frame(&mut self, frame: &[f32; VAD_FRAME_SAMPLES], state: &mut [f32]) -> f32;

    /// Optional backend-specific reset hook.
    fn reset(&mut self) {}
}

/// [`VadScorer`] adapter wrapping any [`SileroVadBackend`] with persistent state.
pub struct NeuralVadScorer<B: SileroVadBackend> {
    backend: B,
    state: Vec<f32>,
}

impl<B: SileroVadBackend> NeuralVadScorer<B> {
    /// Construct a new Silero-compatible scorer with zero-initialized hidden state.
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            state: vec![0.0f32; SILERO_STATE_LEN],
        }
    }

    /// Borrow the current flattened `[2, 1, 128]` recurrent state tensor.
    pub fn state(&self) -> &[f32] {
        &self.state
    }
}

impl<B: SileroVadBackend> VadScorer for NeuralVadScorer<B> {
    fn score(&mut self, frame: &[f32]) -> f32 {
        let mut fixed = [0.0f32; VAD_FRAME_SAMPLES];
        let copy_len = frame.len().min(VAD_FRAME_SAMPLES);
        fixed[..copy_len].copy_from_slice(&frame[..copy_len]);
        self.backend
            .infer_frame(&fixed, &mut self.state)
            .clamp(0.0, 1.0)
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.backend.reset();
    }
}

/// Pure-Rust adaptive energy + zero-crossing rate VAD scorer.
///
/// Tracks an adaptive background noise floor in dBFS on non-speech frames and
/// maps SNR above that floor (modulated by a soft zero-crossing voice-band
/// weighting) into a smooth speech probability in `[0.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct AdaptiveEnergyVad {
    energy_floor_db: f32,
    snr_margin_db: f32,
    noise_adapt_alpha: f32,
    noise_floor_db: f32,
    initialized: bool,
}

impl AdaptiveEnergyVad {
    /// Construct an adaptive energy VAD from [`VadConfig`].
    pub fn new(config: &VadConfig) -> Self {
        Self {
            energy_floor_db: config.energy_floor_db,
            snr_margin_db: config.snr_margin_db.max(1.0),
            noise_adapt_alpha: config.noise_adapt_alpha.clamp(0.001, 0.5),
            noise_floor_db: config.energy_floor_db,
            initialized: false,
        }
    }

    /// Current tracked background noise floor in dBFS.
    pub fn noise_floor_db(&self) -> f32 {
        self.noise_floor_db
    }

    fn frame_rms_db(frame: &[f32]) -> f32 {
        if frame.is_empty() {
            return -100.0;
        }
        let sum_sq: f64 = frame
            .iter()
            .map(|&s| {
                let x = f64::from(s);
                x * x
            })
            .sum();
        let rms = (sum_sq / frame.len() as f64).sqrt();
        if rms <= 1e-10 {
            -100.0
        } else {
            (20.0 * rms.log10()) as f32
        }
    }

    fn zero_crossing_rate(frame: &[f32]) -> f32 {
        if frame.len() < 2 {
            return 0.0;
        }
        let crossings = frame
            .windows(2)
            .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
            .count();
        crossings as f32 / (frame.len() - 1) as f32
    }
}

impl Default for AdaptiveEnergyVad {
    fn default() -> Self {
        Self::new(&VadConfig::default())
    }
}

impl VadScorer for AdaptiveEnergyVad {
    fn score(&mut self, frame: &[f32]) -> f32 {
        let db = Self::frame_rms_db(frame);
        let zcr = Self::zero_crossing_rate(frame);
        if !self.initialized {
            self.noise_floor_db = db.max(self.energy_floor_db).min(-35.0);
            self.initialized = true;
        }
        let effective_floor = self.noise_floor_db.max(self.energy_floor_db);
        let snr_db = db - effective_floor;
        // Map SNR cleanly via a smooth sigmoid centered at half the margin.
        let half = self.snr_margin_db * 0.5;
        let energy_prob = 1.0 / (1.0 + (-(snr_db - half) / (half.max(1.0) * 0.4)).exp());
        // Penalize extreme broadband hiss (very high ZCR) slightly while
        // preserving voiced vowels and fricatives.
        let zcr_weight = if zcr > 0.45 {
            0.55
        } else if zcr > 0.32 {
            0.8
        } else {
            1.0
        };
        let prob = (energy_prob * zcr_weight).clamp(0.0, 1.0);
        // Adapt noise floor down quickly and up slowly only on quiet frames.
        if db < self.noise_floor_db {
            self.noise_floor_db = self.noise_floor_db * 0.75 + db * 0.25;
        } else if prob < 0.35 {
            let a = self.noise_adapt_alpha;
            self.noise_floor_db = (self.noise_floor_db * (1.0 - a) + db * a).min(-20.0);
        }
        prob
    }

    fn reset(&mut self) {
        self.noise_floor_db = self.energy_floor_db;
        self.initialized = false;
    }
}

/// Callback invoked when speech starts (`frame_index`, `timestamp_ms`, `prob`).
pub type SpeechStartCallback = Box<dyn FnMut(u64, u64, f32) + Send>;
/// Callback invoked when speech ends (`frame_index`, `timestamp_ms`, `duration_ms`).
pub type SpeechEndCallback = Box<dyn FnMut(u64, u64, u64) + Send>;

/// Stateful 32 ms frame VAD processor with hysteresis and start/end callbacks.
pub struct VadProcessor {
    config: VadConfig,
    scorer: Box<dyn VadScorer>,
    pending: Vec<f32>,
    frame_index: u64,
    in_speech: bool,
    speech_run: usize,
    silence_run: usize,
    speech_start_ms: u64,
    on_start: Option<SpeechStartCallback>,
    on_end: Option<SpeechEndCallback>,
}

impl VadProcessor {
    /// Construct a processor with the default [`AdaptiveEnergyVad`] scorer.
    pub fn with_adaptive_energy(config: VadConfig) -> Self {
        let scorer = Box::new(AdaptiveEnergyVad::new(&config));
        Self::new(config, scorer)
    }

    /// Construct a processor around any custom [`VadScorer`] (including [`NeuralVadScorer`]).
    pub fn new(config: VadConfig, scorer: Box<dyn VadScorer>) -> Self {
        Self {
            config,
            scorer,
            pending: Vec::with_capacity(VAD_FRAME_SAMPLES * 2),
            frame_index: 0,
            in_speech: false,
            speech_run: 0,
            silence_run: 0,
            speech_start_ms: 0,
            on_start: None,
            on_end: None,
        }
    }

    /// Attach a callback invoked on every [`VadEvent::SpeechStart`].
    pub fn set_on_speech_start(&mut self, cb: impl FnMut(u64, u64, f32) + Send + 'static) {
        self.on_start = Some(Box::new(cb));
    }

    /// Attach a callback invoked on every [`VadEvent::SpeechEnd`].
    pub fn set_on_speech_end(&mut self, cb: impl FnMut(u64, u64, u64) + Send + 'static) {
        self.on_end = Some(Box::new(cb));
    }

    /// Current configuration.
    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    /// Whether the processor is currently inside an active speech segment.
    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Number of complete 32 ms frames processed since creation or [`Self::reset`].
    pub fn frames_processed(&self) -> u64 {
        self.frame_index
    }

    /// Feed arbitrary-length 16 kHz mono PCM samples and emit one [`VadEvent`]
    /// per completed 512-sample (32 ms) frame.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        self.pending.extend_from_slice(samples);
        let mut events = Vec::new();
        while self.pending.len() >= VAD_FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending.drain(..VAD_FRAME_SAMPLES).collect();
            events.push(self.process_frame(&frame));
        }
        events
    }

    /// Process exactly one 512-sample (32 ms) frame.
    pub fn process_frame(&mut self, frame: &[f32]) -> VadEvent {
        let prob = self.scorer.score(frame).clamp(0.0, 1.0);
        let idx = self.frame_index;
        let ts_ms = idx.saturating_mul(VAD_FRAME_MS);
        self.frame_index = self.frame_index.saturating_add(1);

        if !self.in_speech {
            if prob >= self.config.threshold {
                self.speech_run += 1;
                if self.speech_run >= self.config.min_speech_frames.max(1) {
                    self.in_speech = true;
                    self.silence_run = 0;
                    self.speech_start_ms = ts_ms;
                    if let Some(cb) = self.on_start.as_mut() {
                        cb(idx, ts_ms, prob);
                    }
                    return VadEvent::SpeechStart {
                        frame_index: idx,
                        timestamp_ms: ts_ms,
                        prob,
                    };
                }
            } else {
                self.speech_run = 0;
            }
            VadEvent::Silence
        } else if prob < self.config.release_threshold {
            self.silence_run += 1;
            if self.silence_run >= self.config.min_silence_frames.max(1) {
                self.in_speech = false;
                self.speech_run = 0;
                self.silence_run = 0;
                let duration_ms = ts_ms.saturating_sub(self.speech_start_ms);
                if let Some(cb) = self.on_end.as_mut() {
                    cb(idx, ts_ms, duration_ms);
                }
                VadEvent::SpeechEnd {
                    frame_index: idx,
                    timestamp_ms: ts_ms,
                    duration_ms,
                }
            } else {
                VadEvent::SpeechFrame {
                    frame_index: idx,
                    prob,
                }
            }
        } else {
            self.silence_run = 0;
            VadEvent::SpeechFrame {
                frame_index: idx,
                prob,
            }
        }
    }

    /// Current binary decision for callers that only need speech vs silence.
    pub fn decision(&self) -> VadDecision {
        if self.in_speech {
            VadDecision::Speech
        } else {
            VadDecision::Silence
        }
    }

    /// Reset buffers, hysteresis counters, and scorer state.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.frame_index = 0;
        self.in_speech = false;
        self.speech_run = 0;
        self.silence_run = 0;
        self.speech_start_ms = 0;
        self.scorer.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn sine_frame(amp: f32, freq_hz: f32) -> Vec<f32> {
        (0..VAD_FRAME_SAMPLES)
            .map(|i| {
                let t = i as f32 / VAD_SAMPLE_RATE as f32;
                (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
            })
            .collect()
    }

    #[test]
    fn adaptive_energy_vad_detects_speech_start_and_end_with_callbacks() {
        let cfg = VadConfig {
            min_speech_frames: 2,
            min_silence_frames: 3,
            ..VadConfig::default()
        };
        let mut vad = VadProcessor::with_adaptive_energy(cfg);
        let starts = Arc::new(Mutex::new(Vec::new()));
        let ends = Arc::new(Mutex::new(Vec::new()));
        let s_cb = Arc::clone(&starts);
        let e_cb = Arc::clone(&ends);
        vad.set_on_speech_start(move |idx, ts, prob| {
            s_cb.lock().unwrap().push((idx, ts, prob));
        });
        vad.set_on_speech_end(move |idx, ts, dur| {
            e_cb.lock().unwrap().push((idx, ts, dur));
        });

        let quiet = vec![0.0005f32; VAD_FRAME_SAMPLES];
        let speech = sine_frame(0.25, 440.0);

        // Prime noise floor with silence.
        for _ in 0..4 {
            assert_eq!(vad.process_frame(&quiet), VadEvent::Silence);
        }
        assert_eq!(vad.decision(), VadDecision::Silence);

        // Speech begins after min_speech_frames = 2.
        let mut all = Vec::new();
        for _ in 0..5 {
            all.push(vad.process_frame(&speech));
        }
        assert!(
            all.iter()
                .any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "expected SpeechStart in {all:?}"
        );
        assert_eq!(vad.decision(), VadDecision::Speech);

        // Speech ends after min_silence_frames = 3.
        let mut tail = Vec::new();
        for _ in 0..5 {
            tail.push(vad.process_frame(&quiet));
        }
        assert!(
            tail.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
            "expected SpeechEnd in {tail:?}"
        );
        assert_eq!(vad.decision(), VadDecision::Silence);
        assert_eq!(starts.lock().unwrap().len(), 1);
        assert_eq!(ends.lock().unwrap().len(), 1);
        assert!(ends.lock().unwrap()[0].2 >= VAD_FRAME_MS);
    }

    #[test]
    fn push_samples_buffers_arbitrary_chunk_sizes_into_32ms_frames() {
        let mut vad = VadProcessor::with_adaptive_energy(VadConfig::default());
        assert!(vad.push_samples(&vec![0.0; 200]).is_empty());
        assert_eq!(vad.frames_processed(), 0);
        let evs = vad.push_samples(&vec![0.0; 400]); // 600 total -> 1 frame + 88 remainder
        assert_eq!(evs.len(), 1);
        assert_eq!(vad.frames_processed(), 1);
        let evs2 = vad.push_samples(&vec![0.0; 936]); // 1024 total -> 2 frames
        assert_eq!(evs2.len(), 2);
        assert_eq!(vad.frames_processed(), 3);
        vad.reset();
        assert_eq!(vad.frames_processed(), 0);
    }

    struct MockSilero {
        calls: usize,
    }

    impl SileroVadBackend for MockSilero {
        fn infer_frame(&mut self, frame: &[f32; VAD_FRAME_SAMPLES], state: &mut [f32]) -> f32 {
            assert_eq!(state.len(), SILERO_STATE_LEN);
            self.calls += 1;
            state[0] = self.calls as f32;
            let energy: f32 = frame.iter().map(|x| x.abs()).sum::<f32>() / frame.len() as f32;
            if energy > 0.1 { 0.92 } else { 0.05 }
        }
    }

    #[test]
    fn neural_vad_scorer_preserves_silero_state_and_resets() {
        let mut scorer = NeuralVadScorer::new(MockSilero { calls: 0 });
        assert!(scorer.score(&vec![0.0; VAD_FRAME_SAMPLES]) < 0.1);
        assert_eq!(scorer.state()[0], 1.0);
        assert!(scorer.score(&vec![0.3; VAD_FRAME_SAMPLES]) > 0.9);
        assert_eq!(scorer.state()[0], 2.0);
        scorer.reset();
        assert_eq!(scorer.state()[0], 0.0);
    }
}
