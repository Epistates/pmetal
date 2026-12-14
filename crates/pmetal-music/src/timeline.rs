//! Streaming window scheduler and latent overlap-add timeline (`timeline.rs`).
//!
//! Coordinates chunked DiT diffusion and 48 kHz stereo spectral decoding:
//! - `FRAME_RATE = 25` Hz semantic music tokens and DiT latents
//! - `SAMPLE_RATE = 48_000` Hz stereo audio
//! - `SAMPLES_PER_FRAME = 1920` stereo samples per latent frame
//! - `CODEC_TAIL = 480` samples (10 ms) withheld at window boundaries for seamless
//!   ISTFT overlap-add continuity across streaming chunks
//! - `CONTEXT = 256` overlap prefix frames + `HOP = 512` new frames = `WINDOW_FRAMES = 768`

use std::sync::Arc;

use pmetal_runtime::compat::{Array, ops};

use crate::error::{MusicError, Result};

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

/// A planned streaming DiT window along with its overlap coordinates.
#[derive(Debug, Clone)]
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

/// Incremental state machine turning 25 Hz music tokens into 48 kHz stereo PCM chunks.
#[derive(Debug)]
pub struct MusicTimeline {
    redo: usize,
    seed: u64,
    tokens: Vec<i32>,
    lm_done: bool,
    emitted_frames: usize,
    emitted_samples: usize,
    window_index: usize,
    latent: Option<Array>,
}

impl MusicTimeline {
    /// Create a timeline with overlap crossfade length `redo` (`12`, `16`, or `32`) and RNG `seed`.
    pub fn new(redo: usize, seed: u64) -> Self {
        Self {
            redo,
            seed,
            tokens: Vec::new(),
            lm_done: false,
            emitted_frames: 0,
            emitted_samples: 0,
            window_index: 0,
            latent: None,
        }
    }

    /// Total number of 25 Hz music tokens accumulated so far.
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Total number of latent frames committed to the audio stream.
    pub fn emitted_frames(&self) -> usize {
        self.emitted_frames
    }

    /// Total number of 48 kHz stereo sample frames emitted so far.
    pub fn emitted_samples(&self) -> usize {
        self.emitted_samples
    }

    /// Window seed for the next DiT synthesis call.
    pub fn window_seed(&self) -> u64 {
        self.seed.wrapping_add(self.window_index as u64)
    }

    /// Append newly sampled semantic music tokens (`0..32768`).
    pub fn push_tokens(&mut self, new_tokens: &[i32]) {
        self.tokens.extend_from_slice(new_tokens);
    }

    /// Mark token generation as finished so the final window flushes cleanly.
    pub fn finish(&mut self) {
        self.lm_done = true;
    }

    /// Clone the committed token prefix and state for branching/re-rendering from `frame`.
    pub fn fork(&self, redo: usize, seed: u64) -> Self {
        let mut forked = Self::new(redo, seed);
        forked.tokens = self.tokens.clone();
        forked.lm_done = self.lm_done;
        forked.emitted_frames = self.emitted_frames;
        forked.emitted_samples = self.emitted_samples;
        forked.window_index = self.window_index;
        forked.latent = self.latent.clone();
        forked
    }

    /// Return the next ready DiT window `[start..end]`, if enough tokens are buffered.
    pub fn next_window(&self) -> Option<WindowSpec> {
        let total = self.tokens.len();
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

    /// Slice the music tokens for `spec`.
    pub fn window_tokens(&self, spec: &WindowSpec) -> &[i32] {
        &self.tokens[spec.start..spec.end]
    }

    /// Build the `[overlap, 128]` overlap reference prefix for `spec`.
    pub fn reference(&self, spec: &WindowSpec) -> Result<Array> {
        if spec.overlap == 0 {
            return Ok(Array::zeros_f32(&[0, 128]));
        }
        let lat = self.latent.as_ref().ok_or_else(|| {
            MusicError::Pipeline("timeline missing latent state for overlap reference".into())
        })?;
        let end = lat.dim(0);
        let start = (end as usize).saturating_sub(spec.overlap) as i32;
        Ok(lat.slice(&[start, 0], &[end, 128]))
    }

    /// Accept the denoised window latent `[end - start, 128]` and return
    /// `(decode_latent, decode_start_sample)` to render any newly finalized audio.
    ///
    /// Returns `None` if no new stable audio samples can be finalized yet.
    pub fn accept(
        &mut self,
        spec: &WindowSpec,
        window_latent: &Array,
        decode: &dyn Fn(&Array, usize) -> Result<Array>,
    ) -> Result<Option<Array>> {
        let len = window_latent.dim(0) as usize;
        let expected = spec.end - spec.start;
        if len != expected {
            return Err(MusicError::Pipeline(format!(
                "window latent length mismatch: got {len}, expected {expected}"
            )));
        }
        let commit_end = expected.saturating_sub(spec.hold);
        if commit_end <= spec.overlap {
            return Ok(None);
        }

        // Replace overlapping tail of `self.latent` with the newly blended window prefix
        // and extend with newly synthesized frames `[overlap..expected]`.
        let new_tail = window_latent.clone();
        let combined = match self.latent.take() {
            Some(prev) => {
                let prev_len = prev.dim(0) as usize;
                let keep_len = prev_len.saturating_sub(spec.overlap);
                if keep_len > 0 {
                    let keep = prev.slice(&[0, 0], &[keep_len as i32, 128]);
                    ops::concatenate_axis(&[&keep, &new_tail], 0)
                } else {
                    new_tail
                }
            }
            None => new_tail,
        };
        combined.eval();
        self.latent = Some(combined.clone());
        self.emitted_frames = spec.start + commit_end;
        self.window_index += 1;

        let target_total_samples = self.emitted_frames * SAMPLES_PER_FRAME;
        let is_final = self.lm_done && spec.end == self.tokens.len();
        let publish_end = if is_final {
            target_total_samples
        } else {
            target_total_samples.saturating_sub(CODEC_TAIL)
        };
        if publish_end <= self.emitted_samples {
            return Ok(None);
        }

        // Decode suffix covering `self.emitted_samples..publish_end` using a shared
        // pre-split tail context slice of `combined` aligned to latent frames.
        let combined_frames = combined.dim(0) as usize;
        let first_needed_frame = self.emitted_samples / SAMPLES_PER_FRAME;
        let ctx_start_frame = first_needed_frame.saturating_sub(32);
        let decode_slice =
            combined.slice(&[ctx_start_frame as i32, 0], &[combined_frames as i32, 128]);
        let local_start_sample = self.emitted_samples - ctx_start_frame * SAMPLES_PER_FRAME;
        let local_end_sample = publish_end - ctx_start_frame * SAMPLES_PER_FRAME;
        let pcm = decode(&decode_slice, local_start_sample)?;
        let avail = pcm.dim(0) as usize;
        let want = local_end_sample - local_start_sample;
        let take = avail.min(want) as i32;
        if take <= 0 {
            return Ok(None);
        }
        let chunk = pcm.slice(&[0, 0], &[take, 2]);
        chunk.eval();
        self.emitted_samples += take as usize;
        Ok(Some(chunk))
    }

    /// Consume the accumulated full-song latents if available.
    pub fn take_latent(&mut self) -> Option<Array> {
        self.latent.take()
    }
}

/// Optional Arc wrapper for cheap shared decoded audio emission.
pub type SharedPcmChunk = Arc<Vec<i16>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_schedules_initial_and_overlapping_windows() {
        let mut tl = MusicTimeline::new(16, 42);
        assert!(tl.next_window().is_none());

        // Push 500 tokens: not finished and < 768 -> no window yet.
        tl.push_tokens(&vec![10; 500]);
        assert!(tl.next_window().is_none());

        // Push up to 768 -> first window [0..768], overlap 0, redo 0, hold 16.
        tl.push_tokens(&vec![11; 268]);
        let w0 = tl.next_window().expect("initial 768 window ready");
        assert_eq!(
            (w0.start, w0.end, w0.overlap, w0.redo, w0.hold),
            (0, 768, 0, 0, 16)
        );
        assert_eq!(tl.window_seed(), 42);

        let lat0 = Array::zeros_f32(&[(w0.end - w0.start) as i32, 128]);
        let pcm0 = tl
            .accept(&w0, &lat0, &|lat, start_sample| {
                let total = (lat.dim(0) as usize) * SAMPLES_PER_FRAME;
                Ok(Array::zeros_f32(&[(total - start_sample) as i32, 2]))
            })
            .unwrap()
            .unwrap();
        let expected_frames0 = 768 - 16; // 752
        assert_eq!(tl.emitted_frames(), expected_frames0);
        assert_eq!(
            pcm0.dim(0) as usize,
            expected_frames0 * SAMPLES_PER_FRAME - CODEC_TAIL
        );
        assert_eq!(tl.emitted_samples(), pcm0.dim(0) as usize);

        // Push remaining tokens and finish -> second window overlaps by 256 frames!
        tl.push_tokens(&vec![12; 100]); // total 868
        tl.finish();
        let w1 = tl.next_window().expect("final window ready");
        assert_eq!(w1.start, 752 - 256);
        assert_eq!(w1.end, 868);
        assert_eq!(w1.overlap, 256);
        assert_eq!(w1.redo, 16);
        assert_eq!(w1.hold, 0);
        assert_eq!(tl.window_seed(), 43);

        let lat1 = Array::zeros_f32(&[(w1.end - w1.start) as i32, 128]);
        let pcm1 = tl
            .accept(&w1, &lat1, &|lat, start_sample| {
                let total = (lat.dim(0) as usize) * SAMPLES_PER_FRAME;
                Ok(Array::zeros_f32(&[(total - start_sample) as i32, 2]))
            })
            .unwrap()
            .unwrap();
        assert_eq!(tl.emitted_frames(), 868);
        assert_eq!(tl.emitted_samples(), 868 * SAMPLES_PER_FRAME);
        assert_eq!(pcm0.dim(0) + pcm1.dim(0), (868 * SAMPLES_PER_FRAME) as i32);
        assert!(tl.next_window().is_none());
    }
}
