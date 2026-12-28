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
pub use crate::window_plan::{
    CHANNELS, CODEC_TAIL, CONTEXT, FRAME_RATE, HOP, SAMPLE_RATE, SAMPLES_PER_FRAME, WINDOW_FRAMES,
    WindowPlanner, WindowSpec,
};

/// Incremental state machine turning 25 Hz music tokens into 48 kHz stereo PCM chunks.
#[derive(Debug)]
pub struct MusicTimeline {
    planner: WindowPlanner,
    tokens: Vec<i32>,
    /// Committed frames `[0..emitted_frames]`.
    latent: Option<Array>,
    /// Withheld trailing frames `[emitted_frames..last_window_end]`.
    hold_latent: Option<Array>,
}

type DecodeChunkFn<'a> = &'a dyn Fn(&Array, usize) -> Result<Array>;

impl MusicTimeline {
    /// Create a timeline with overlap crossfade length `redo` (`12`, `16`, or `32`) and RNG `seed`.
    pub fn new(redo: usize, seed: u64) -> Self {
        Self {
            planner: WindowPlanner::new(redo, seed),
            tokens: Vec::new(),
            latent: None,
            hold_latent: None,
        }
    }

    /// Total number of 25 Hz music tokens accumulated so far.
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Total number of latent frames committed to the audio stream.
    pub fn emitted_frames(&self) -> usize {
        self.planner.emitted_frames()
    }

    /// Total number of 48 kHz stereo sample frames emitted so far.
    pub fn emitted_samples(&self) -> usize {
        self.planner.emitted_samples()
    }

    /// Window seed for the next DiT synthesis call.
    pub fn window_seed(&self) -> u64 {
        self.planner.window_seed()
    }

    /// Append newly sampled semantic music tokens (`0..32768`).
    pub fn push_tokens(&mut self, new_tokens: &[i32]) {
        self.tokens.extend_from_slice(new_tokens);
        self.planner.add_tokens(new_tokens.len());
    }

    /// Mark token generation as finished so the final window flushes cleanly.
    pub fn finish(&mut self) {
        self.planner.finish();
    }

    /// Clone the committed token prefix and state for branching/re-rendering from `frame`.
    pub fn fork(&self, redo: usize, seed: u64) -> Self {
        Self {
            planner: self.planner.fork(redo, seed),
            tokens: self.tokens.clone(),
            latent: self.latent.clone(),
            hold_latent: self.hold_latent.clone(),
        }
    }

    /// Return the next ready DiT window `[start..end]`, if enough tokens are buffered.
    pub fn next_window(&self) -> Option<WindowSpec> {
        self.planner.plan_next_window()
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
        let committed_len = lat.dim(0) as usize;
        let end = spec.start + spec.overlap;
        if end > committed_len {
            return Err(MusicError::Pipeline(format!(
                "overlap reference range [{}, {end}) exceeds committed frames ({committed_len})",
                spec.start
            )));
        }
        Ok(lat.slice(&[spec.start as i32, 0], &[end as i32, 128]))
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
        self.accept_inner(spec, window_latent, Some(decode))
    }

    /// Accept the denoised window latent `[end - start, 128]` without decoding
    /// audio (for staged mode, where the audio decoder loads only after all
    /// DiT windows complete).
    pub fn accept_latent(&mut self, spec: &WindowSpec, window_latent: &Array) -> Result<()> {
        let _ = self.accept_inner(spec, window_latent, None)?;
        Ok(())
    }

    fn accept_inner(
        &mut self,
        spec: &WindowSpec,
        window_latent: &Array,
        decode: Option<DecodeChunkFn<'_>>,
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

        let committed_len = self.latent.as_ref().map_or(0, |l| l.dim(0) as usize);
        if spec.start + spec.overlap != committed_len || spec.start > committed_len {
            return Err(MusicError::Pipeline(format!(
                "window start/overlap mismatch: start={}, overlap={}, committed={committed_len}",
                spec.start, spec.overlap
            )));
        }

        // Splice the newly committed frames `[0..commit_end]` at `spec.start`,
        // keeping held tail frames `[commit_end..expected]` separate so overlap
        // references and future splices never shift by `+hold` or duplicate frames.
        let new_committed = if commit_end == expected {
            window_latent.clone()
        } else {
            window_latent.slice(&[0, 0], &[commit_end as i32, 128])
        };
        let new_hold = if spec.hold > 0 {
            Some(window_latent.slice(&[commit_end as i32, 0], &[expected as i32, 128]))
        } else {
            None
        };

        let prev = self.latent.take();
        let committed = match prev.as_ref() {
            Some(p) if spec.start > 0 => {
                let keep = p.slice(&[0, 0], &[spec.start as i32, 128]);
                ops::concatenate_axis(&[&keep, &new_committed], 0)
            }
            _ => new_committed,
        };
        committed.eval();
        if let Some(ref hold) = new_hold {
            hold.eval();
        }
        self.latent = Some(committed);
        self.hold_latent = new_hold;
        self.planner.advance_window(spec);

        let Some(decode_fn) = decode else {
            return Ok(None);
        };
        let Some(bounds) = self.planner.emit_sample_bounds(spec) else {
            return Ok(None);
        };

        // Decode suffix covering `emitted_samples..publish_end` using a shared
        // pre-split tail context slice ending at `spec.end` (including held tail
        // frames as right-hand decoder context).
        let ctx_start_frame = bounds.ctx_start_frame;
        let decode_slice = if ctx_start_frame >= spec.start {
            let local_start = (ctx_start_frame - spec.start) as i32;
            window_latent.slice(&[local_start, 0], &[expected as i32, 128])
        } else if let Some(ref p) = prev {
            let prefix = p.slice(&[ctx_start_frame as i32, 0], &[spec.start as i32, 128]);
            ops::concatenate_axis(&[&prefix, window_latent], 0)
        } else {
            window_latent.clone()
        };
        let pcm = decode_fn(&decode_slice, bounds.local_start_sample)?;
        let avail = pcm.dim(0) as usize;
        let want = bounds.local_end_sample - bounds.local_start_sample;
        let take = avail.min(want) as i32;
        if take <= 0 {
            return Ok(None);
        }
        let chunk = pcm.slice(&[0, 0], &[take, 2]);
        chunk.eval();
        self.planner.record_emitted_samples(take as usize);
        Ok(Some(chunk))
    }

    /// Consume the accumulated full-song latents if available.
    pub fn take_latent(&mut self) -> Option<Array> {
        let committed = self.latent.take();
        let hold = self.hold_latent.take();
        match (committed, hold) {
            (Some(c), Some(h)) => {
                let full = ops::concatenate_axis(&[&c, &h], 0);
                full.eval();
                Some(full)
            }
            (Some(c), None) => Some(c),
            (None, Some(h)) => Some(h),
            (None, None) => None,
        }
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

    #[test]
    fn timeline_overlap_reference_and_splice_preserve_exact_frame_indices() {
        let redo = 16;
        let total_frames = 2000usize;
        let mut tl = MusicTimeline::new(redo, 99);
        tl.push_tokens(&(0..total_frames as i32).collect::<Vec<_>>());
        tl.finish();

        let make_window_latent = |start: usize, end: usize| -> Array {
            let mut data = vec![0.0f32; (end - start) * 128];
            for local in 0..(end - start) {
                let frame_idx = (start + local) as f32;
                data[local * 128] = frame_idx;
            }
            Array::from_f32_slice(&data, &[(end - start) as i32, 128])
        };

        let mut windows = 0usize;
        let mut total_pcm = 0usize;
        while let Some(spec) = tl.next_window() {
            windows += 1;
            let ref_lat = tl.reference(&spec).expect("reference");
            ref_lat.eval();
            assert_eq!(ref_lat.dim(0) as usize, spec.overlap);
            if spec.overlap > 0 {
                let ref_slice = ref_lat.as_slice::<f32>();
                assert_eq!(ref_slice[0], spec.start as f32);
                assert_eq!(
                    ref_slice[(spec.overlap - 1) * 128],
                    (spec.start + spec.overlap - 1) as f32
                );
            }

            let win_lat = make_window_latent(spec.start, spec.end);
            let pcm = tl
                .accept(&spec, &win_lat, &|lat, start_sample| {
                    let total = (lat.dim(0) as usize) * SAMPLES_PER_FRAME;
                    Ok(Array::zeros_f32(&[(total - start_sample) as i32, 2]))
                })
                .expect("accept")
                .expect("pcm chunk");
            total_pcm += pcm.dim(0) as usize;

            let expected_committed = spec.end - spec.hold;
            assert_eq!(tl.emitted_frames(), expected_committed);
            let committed = tl.latent.as_ref().expect("committed latent");
            assert_eq!(committed.dim(0) as usize, expected_committed);
        }

        assert_eq!(windows, 4);
        assert_eq!(tl.emitted_frames(), total_frames);
        assert_eq!(tl.emitted_samples(), total_frames * SAMPLES_PER_FRAME);
        assert_eq!(total_pcm, total_frames * SAMPLES_PER_FRAME);

        let full = tl.take_latent().expect("full latent");
        full.eval();
        assert_eq!(full.dim(0) as usize, total_frames);
        let full_slice = full.as_slice::<f32>();
        for frame in 0..total_frames {
            assert_eq!(
                full_slice[frame * 128],
                frame as f32,
                "frame index mismatch at {frame}"
            );
        }
    }
}
