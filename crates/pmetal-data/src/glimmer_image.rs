//! Image and video preprocessing for Muse Glimmer.
use crate::pillow_resample::{ResampleFilter, resize_rgb8};
use image::RgbImage;
pub use pmetal_core::capabilities::GlimmerTokens;
use pmetal_runtime::compat::{Array, Exception};
use std::{
    borrow::Cow,
    path::{Path, PathBuf},
};

/// Row-major patch grid before the 2×2 spatial merge.
#[derive(Debug, Clone)]
pub struct GlimmerImage {
    /// Normalized patches in temporal CHW order.
    pub patches: Array,
    /// Patch rows.
    pub height: i32,
    /// Patch columns.
    pub width: i32,
}

fn grid(h: u32, w: u32, cap: u32) -> Result<(u32, u32), Exception> {
    if h == 0 || w == 0 || !(1..=4096).contains(&cap) {
        return Err(Exception::custom(
            "invalid Glimmer image geometry or token budget",
        ));
    }
    let ratio = w as f64 / h as f64;
    let mut y = h as f64 / 28.;
    let mut x = w as f64 / 28.;
    if x * y > cap as f64 {
        y = (cap as f64 / ratio).sqrt();
        x = y * ratio;
    }
    let mut best = None;
    let mut error = f64::INFINITY;
    for a in [y.floor() as u32, y.ceil() as u32] {
        for b in [x.floor() as u32, x.ceil() as u32] {
            if a == 0 || b == 0 || a.saturating_mul(b) > cap {
                continue;
            }
            let d = (a as f64 / b as f64 - h as f64 / w as f64).abs();
            if d < error {
                best = Some((a, b));
                error = d;
            }
        }
    }
    best.ok_or_else(|| Exception::custom("Glimmer image aspect ratio exceeds token budget"))
}

impl GlimmerImage {
    /// Number of decoder patch tokens after spatial merging.
    pub fn num_tokens(&self) -> usize {
        (self.height * self.width / 4) as usize
    }

    /// Read an RGB image with a maximum of 4096 merged tokens.
    pub fn load(path: &Path, cap: u32) -> Result<Self, Exception> {
        let img = image::open(path)
            .map_err(|e| Exception::custom(format!("{}: {e}", path.display())))?
            .into_rgb8();
        Self::from_rgb(&img, cap)
    }

    /// Inspect image dimensions without decoding the pixel payload.
    pub fn path_token_count(path: &Path, cap: u32) -> Result<usize, Exception> {
        let (w, h) = image::image_dimensions(path)
            .map_err(|e| Exception::custom(format!("{}: {e}", path.display())))?;
        Self::token_count(h, w, cap)
    }

    /// Count image tokens before constructing any MLX arrays.
    pub fn token_count(h: u32, w: u32, cap: u32) -> Result<usize, Exception> {
        let (a, b) = grid(h, w, cap)?;
        Ok((a * b) as usize)
    }

    /// Turn decoded RGB bytes into temporal patches on the model thread.
    pub fn from_rgb(img: &image::RgbImage, cap: u32) -> Result<Self, Exception> {
        Ok(Self::pair(img, None, grid(img.height(), img.width(), cap)?))
    }

    fn pair(img: &RgbImage, second: Option<&RgbImage>, (h, w): (u32, u32)) -> Self {
        let height = 2 * h as i32;
        let width = 2 * w as i32;
        let patchify = |img: &RgbImage| {
            let resized;
            let rgb = if img.dimensions() == (w * 28, h * 28) {
                img
            } else {
                resized = resize_rgb8(img, w * 28, h * 28, ResampleFilter::Lanczos);
                &resized
            };

            let x = Array::from_u8_slice(rgb.as_raw(), &[rgb.as_raw().len() as i32])
                .as_type::<f32>()
                .mul_scalar(1. / 255.)
                .add_scalar(-0.5)
                .mul_scalar(2.);
            x.reshape(&[height, 14, width, 14, 3])
                .transpose_axes(&[0, 2, 4, 1, 3])
                .reshape(&[height * width, 588])
        };
        let rows = patchify(img);
        let next = second.map(patchify);
        let patches = pmetal_runtime::compat::ops::concatenate_axis(
            &[&rows, next.as_ref().unwrap_or(&rows)],
            1,
        );
        Self {
            patches,
            height,
            width,
        }
    }
}

/// One input frame. Paths let CLI callers inspect and sample before decoding.
#[derive(Debug, Clone)]
pub enum GlimmerFrame {
    /// An extracted frame on disk.
    File(PathBuf),
    /// RGB pixels from a decoded request.
    Pixels(RgbImage),
}
impl GlimmerFrame {
    fn dimensions(&self) -> Result<(u32, u32), Exception> {
        match self {
            Self::File(path) => image::image_dimensions(path)
                .map_err(|e| Exception::custom(format!("{}: {e}", path.display()))),
            Self::Pixels(rgb) => Ok(rgb.dimensions()),
        }
    }
    fn pixels(&self) -> Result<Cow<'_, RgbImage>, Exception> {
        match self {
            Self::File(path) => image::open(path)
                .map(|im| Cow::Owned(im.into_rgb8()))
                .map_err(|e| Exception::custom(format!("{}: {e}", path.display()))),
            Self::Pixels(rgb) => Ok(Cow::Borrowed(rgb)),
        }
    }
}

/// Processor settings for checkpoints using Glimmer's two-frame patches.
#[derive(Debug, serde::Deserialize)]
pub struct GlimmerVideoProcessor {
    fps: f64,
    num_frames: usize,
    max_video_frame_tokens: u32,
    patch_size: u32,
    temporal_patch_size: u32,
    merge_size: u32,
    resample: u32,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    do_sample_frames: bool,
    do_convert_rgb: Option<bool>,
    do_resize: Option<bool>,
    do_rescale: Option<bool>,
    do_normalize: Option<bool>,
    rescale_factor: Option<f32>,
    frame_timestamp_format: Option<String>,
}
impl GlimmerVideoProcessor {
    /// Load and check the video section of the checkpoint processor.
    pub fn load(dir: &Path) -> Result<Self, Exception> {
        #[derive(serde::Deserialize)]
        struct Processor {
            video_processor: GlimmerVideoProcessor,
        }
        let bytes = std::fs::read(dir.join("processor_config.json"))
            .map_err(|e| Exception::custom(format!("Glimmer processor_config.json: {e}")))?;
        let c = serde_json::from_slice::<Processor>(&bytes)
            .map_err(|e| Exception::custom(e.to_string()))?
            .video_processor;
        if c.patch_size != 14
            || c.temporal_patch_size != 2
            || c.merge_size != 2
            || c.resample != 1
            || c.image_mean != [0.5; 3]
            || c.image_std != [0.5; 3]
            || !c.do_sample_frames
            || [c.do_convert_rgb, c.do_resize, c.do_rescale, c.do_normalize].contains(&Some(false))
            || c.rescale_factor.is_some_and(|factor| factor != 1. / 255.)
            || !c.fps.is_finite()
            || c.fps <= 0.
            || c.num_frames < 2
            || !(1..=4096).contains(&c.max_video_frame_tokens)
            || c.frame_timestamp_format
                .as_deref()
                .is_some_and(|s| s != "Time: {timestamp:.1f}s")
        {
            return Err(Exception::custom(
                "unsupported Glimmer video processor settings",
            ));
        }
        Ok(c)
    }
    /// Verify checkpoint tokens before reading the local video processor.
    pub fn for_video(dir: &Path, tokens: GlimmerTokens) -> Result<Self, Exception> {
        tokens.require_video().map_err(Exception::custom)?;
        Self::load(dir)
    }

    /// Sample uniformly over both endpoints. A lone frame is repeated by patchification.
    pub fn sample(
        &self,
        frames: Vec<GlimmerFrame>,
        fps: Option<f64>,
    ) -> Result<GlimmerMedia, Exception> {
        self.sample_map(frames, fps, |_, frame| Ok(frame))
    }

    /// Decode only selected frames. The callback receives the original zero-based
    /// frame index so diagnostics and timestamps refer to the source clip.
    pub fn sample_map<T>(
        &self,
        frames: Vec<T>,
        fps: Option<f64>,
        mut decode: impl FnMut(usize, T) -> Result<GlimmerFrame, Exception>,
    ) -> Result<GlimmerMedia, Exception> {
        let (sampled, times) = self.select(frames, fps)?;
        GlimmerMedia::new(
            sampled.map(|(i, frame)| decode(i, frame)),
            self.max_video_frame_tokens,
            Some(times),
        )
    }

    /// Select compressed frames using the same indices as file-backed inference.
    /// The original frame index is retained for decode diagnostics.
    pub fn plan_video<T>(
        &self,
        frames: Vec<T>,
        fps: Option<f64>,
        dimensions: impl Fn(&T) -> (u32, u32),
    ) -> Result<GlimmerMedia<(usize, T)>, Exception> {
        let (sampled, times) = self.select(frames, fps)?;
        GlimmerMedia::from_headers(
            sampled,
            self.max_video_frame_tokens,
            Some(times),
            |(_, frame)| dimensions(frame),
        )
    }

    fn select<T>(
        &self,
        frames: Vec<T>,
        fps: Option<f64>,
    ) -> Result<(impl Iterator<Item = (usize, T)> + use<T>, Vec<f64>), Exception> {
        let rate = fps.unwrap_or(24.);
        let n = frames.len();
        if n == 0 || !rate.is_finite() || rate <= 0. || !((n - 1) as f64 / rate).is_finite() {
            return Err(Exception::custom(
                "Glimmer requires frames and a positive finite frame rate",
            ));
        }
        let count = ((n as f64 * self.fps / rate) as usize)
            .min(self.num_frames)
            .min(n);
        let count = (count / 2 * 2).max(2).min(n);
        // Transformers truncates torch.linspace in float32. PyTorch computes
        // each half from its nearest endpoint, which can change a frame index.
        let end = (n - 1) as f32;
        let step = end / (count - 1).max(1) as f32;
        let indices = (0..count)
            .map(|i| {
                let position = if i < count / 2 {
                    step * i as f32
                } else {
                    (-step).mul_add((count - 1 - i) as f32, end)
                };
                (position as usize).min(n - 1)
            })
            .collect::<Vec<_>>();
        if indices.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Exception::custom(
                "Glimmer frame indices exceed float32 precision",
            ));
        }
        let timestamps = indices
            .iter()
            .step_by(2)
            .map(|&i| i as f64 / rate)
            .collect();
        let mut selected = indices.into_iter().peekable();
        let sampled = frames.into_iter().enumerate().filter_map(move |(i, f)| {
            if selected.peek() == Some(&i) {
                selected.next();
                Some((i, f))
            } else {
                None
            }
        });
        Ok((sampled, timestamps))
    }
}

/// A single still or sampled clip. No device arrays are created until encoding.
#[derive(Debug, Clone)]
pub struct GlimmerMedia<T = GlimmerFrame> {
    frames: Vec<T>,
    timestamps: Option<Vec<f64>>,
    dimensions: (u32, u32),
    grid: (u32, u32),
}

impl GlimmerMedia {
    /// Prepare a still image.
    pub fn image(frame: GlimmerFrame) -> Result<Self, Exception> {
        Self::new([Ok(frame)], 4096, None)
    }
    fn new(
        source: impl IntoIterator<Item = Result<GlimmerFrame, Exception>>,
        cap: u32,
        timestamps: Option<Vec<f64>>,
    ) -> Result<Self, Exception> {
        let mut frames = Vec::new();
        let mut geometry = None;
        for frame in source {
            let frame = frame?;
            let (w, h) = frame.dimensions()?;
            let (original, (rows, cols)) = match geometry {
                Some(value) => value,
                None => *geometry.insert(((w, h), grid(h, w, cap)?)),
            };
            if original != (w, h) {
                return Err(Exception::custom(
                    "Glimmer frames must have equal dimensions",
                ));
            }
            let frame = Self::prepare_frame(frame, original, (rows, cols));
            frames.push(frame);
        }
        let (dimensions, grid) =
            geometry.ok_or_else(|| Exception::custom("missing Glimmer frame"))?;
        Ok(Self {
            frames,
            timestamps,
            dimensions,
            grid,
        })
    }

    fn prepare_frame(
        frame: GlimmerFrame,
        (w, h): (u32, u32),
        (rows, cols): (u32, u32),
    ) -> GlimmerFrame {
        // Downsize decoded frames as they arrive, before retaining the next
        // one. File-backed CLI frames remain lazy until the encoder batch.
        let target = (cols * 28, rows * 28);
        match frame {
            GlimmerFrame::Pixels(rgb)
                if u64::from(target.0) * u64::from(target.1) < u64::from(w) * u64::from(h) =>
            {
                GlimmerFrame::Pixels(resize_rgb8(
                    &rgb,
                    target.0,
                    target.1,
                    ResampleFilter::Lanczos,
                ))
            }
            other => other,
        }
    }
}

impl<T> GlimmerMedia<T> {
    /// Plan a still from its encoded header, without processing RGB pixels.
    pub fn plan_image(frame: T, dimensions: (u32, u32)) -> Result<Self, Exception> {
        Self::from_headers([frame], 4096, None, |_| dimensions)
    }

    fn from_headers(
        source: impl IntoIterator<Item = T>,
        cap: u32,
        timestamps: Option<Vec<f64>>,
        size: impl Fn(&T) -> (u32, u32),
    ) -> Result<Self, Exception> {
        let frames: Vec<_> = source.into_iter().collect();
        let first = frames
            .first()
            .ok_or_else(|| Exception::custom("missing Glimmer frame"))?;
        let dimensions = size(first);
        if frames.iter().skip(1).any(|frame| size(frame) != dimensions) {
            return Err(Exception::custom(
                "Glimmer frames must have equal dimensions",
            ));
        }
        let grid = grid(dimensions.1, dimensions.0, cap)?;
        Ok(Self {
            frames,
            timestamps,
            dimensions,
            grid,
        })
    }

    /// Number of source frames retained by the sampling plan.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Decode each selected frame once and verify the original header dimensions.
    /// Downsize it immediately to keep only one full-size RGB image live.
    pub fn decode_pixels(
        self,
        mut decode: impl FnMut(T) -> Result<RgbImage, Exception>,
    ) -> Result<GlimmerMedia, Exception> {
        let mut frames = Vec::with_capacity(self.frames.len());
        for frame in self.frames {
            let pixels = decode(frame)?;
            if pixels.dimensions() != self.dimensions {
                return Err(Exception::custom(
                    "Glimmer frame dimensions changed during decoding",
                ));
            }
            frames.push(GlimmerMedia::prepare_frame(
                GlimmerFrame::Pixels(pixels),
                self.dimensions,
                self.grid,
            ));
        }
        Ok(GlimmerMedia {
            frames,
            timestamps: self.timestamps,
            dimensions: self.dimensions,
            grid: self.grid,
        })
    }

    /// Check tokenizer output against the planned groups before loading weights.
    pub fn validate_prompt(
        items: &[Self],
        tokens: GlimmerTokens,
        ids: &[u32],
    ) -> Result<(), Exception> {
        let mut placeholders = ids
            .iter()
            .copied()
            .filter(|&id| id == tokens.image || Some(id) == tokens.video);
        for item in items {
            let id = if item.is_video() {
                tokens.require_video().map_err(Exception::custom)?
            } else {
                tokens.image
            };
            let count = item.groups() * item.tokens_per_group();
            if !placeholders
                .by_ref()
                .take(count)
                .eq(std::iter::repeat_n(id, count))
            {
                return Err(Exception::custom(
                    "Glimmer tokenizer produced the wrong media token count or order",
                ));
            }
        }
        if placeholders.next().is_some() {
            return Err(Exception::custom("unexpected extra Glimmer media tokens"));
        }
        Ok(())
    }

    /// Whether this item uses video placeholders.
    pub fn is_video(&self) -> bool {
        self.timestamps.is_some()
    }
    /// Spatial tokens per temporal group.
    pub fn tokens_per_group(&self) -> usize {
        (self.grid.0 * self.grid.1) as usize
    }
    /// Number of independent temporal patches along the time axis.
    pub fn groups(&self) -> usize {
        self.frames.len().div_ceil(2)
    }
    /// Number of groups fitting in the encoder's image-sized working set.
    pub fn batch_size(&self) -> usize {
        (4096 / self.tokens_per_group()).min(self.groups())
    }
    /// Token counts used by the automatic vision placement planner.
    pub fn batch_counts(&self) -> impl Iterator<Item = usize> + '_ {
        let size = self.batch_size();
        (0..self.groups())
            .step_by(size)
            .map(move |i| size.min(self.groups() - i) * self.tokens_per_group())
    }
}

impl GlimmerMedia {
    fn load_frame(&self, i: usize) -> Result<Cow<'_, RgbImage>, Exception> {
        let frame = &self.frames[i];
        let pixels = frame.pixels()?;
        if matches!(frame, GlimmerFrame::File(_)) && pixels.dimensions() != self.dimensions {
            return Err(Exception::custom(
                "Glimmer frame dimensions changed during loading",
            ));
        }
        Ok(pixels)
    }

    /// Patchify one bounded batch. Stage RGB8 once, then normalize and reorder
    /// the entire batch on device without concatenating per-frame F32 arrays.
    /// Returns (patches, patch rows, patch columns, temporal groups).
    pub fn patch_batch(&self, first: usize) -> Result<(Array, i32, i32, i32), Exception> {
        if first >= self.groups() {
            return Err(Exception::custom("Glimmer frame group out of bounds"));
        }
        let count = self.batch_size().min(self.groups() - first);
        if count == 1 {
            let group = self.group(first)?;
            return Ok((group.patches, group.height, group.width, 1));
        }
        let (rows, cols) = self.grid;
        let target = (cols * 28, rows * 28);
        let mut bytes = Vec::with_capacity(count * self.tokens_per_group() * 4 * 1176);
        for i in first * 2..(first + count) * 2 {
            let frame = self.load_frame(i.min(self.frames.len() - 1))?;
            if frame.dimensions() == target {
                bytes.extend_from_slice(frame.as_raw());
            } else {
                bytes.extend_from_slice(
                    resize_rgb8(&frame, target.0, target.1, ResampleFilter::Lanczos).as_raw(),
                );
            }
        }
        let (h, w, b) = (rows as i32 * 2, cols as i32 * 2, count as i32);
        let patches = Array::from_u8_slice(&bytes, &[b, 2, h, 14, w, 14, 3])
            .as_type::<f32>()
            .mul_scalar(1. / 255.)
            .add_scalar(-0.5)
            .mul_scalar(2.)
            .transpose_axes(&[0, 2, 4, 1, 6, 3, 5])
            .reshape(&[b * h * w, 1176]);
        Ok((patches, h, w, b))
    }

    /// Decode and patchify one temporal group, duplicating an unpaired final frame.
    pub fn group(&self, index: usize) -> Result<GlimmerImage, Exception> {
        if index >= self.groups() {
            return Err(Exception::custom("Glimmer frame group out of bounds"));
        }
        let a = self.load_frame(2 * index)?;
        let b = (2 * index + 1 < self.frames.len())
            .then(|| self.load_frame(2 * index + 1))
            .transpose()?;
        Ok(GlimmerImage::pair(&a, b.as_deref(), self.grid))
    }
}

impl<T> GlimmerMedia<T> {
    /// Expand the checkpoint's template markers in media order, including frame timestamps.
    pub fn expand(text: &str, media: &[Self]) -> Result<String, Exception> {
        const IMAGE: &str = "<|patch|>";
        const VIDEO: &str = "<|video|>";
        let mut rest = text;
        let mut out = String::new();
        for item in media {
            let (marker, other) = if item.is_video() {
                (VIDEO, IMAGE)
            } else {
                (IMAGE, VIDEO)
            };
            let (before, after) = rest.split_once(marker).ok_or_else(|| {
                Exception::custom(format!("missing Glimmer placeholder {marker}"))
            })?;
            if before.contains(other) {
                return Err(Exception::custom(
                    "Glimmer media order differs from template",
                ));
            }
            out.push_str(before);
            if let Some(times) = &item.timestamps {
                out.push_str("<|vid_start|>");
                for (i, ts) in times.iter().enumerate() {
                    if i != 0 {
                        out.push_str("<|vid_frame_separator|>");
                    }
                    out.push_str(&format!("Time: {ts:.1}s"));
                    out.push_str(&VIDEO.repeat(item.tokens_per_group()));
                }
                out.push_str("<|vid_end|>");
            } else {
                let wrapped =
                    before.ends_with("<|image_start|>") && after.starts_with("<|image_end|>");
                if !wrapped {
                    out.push_str("<|image_start|>");
                }
                out.push_str(&IMAGE.repeat(item.tokens_per_group()));
                if !wrapped {
                    out.push_str("<|image_end|>");
                }
            }
            rest = after;
        }
        if rest.contains(IMAGE) || rest.contains(VIDEO) {
            return Err(Exception::custom("unexpected Glimmer media placeholder"));
        }
        out.push_str(rest);
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn processor() -> GlimmerVideoProcessor {
        GlimmerVideoProcessor {
            fps: 2.,
            num_frames: 600,
            max_video_frame_tokens: 256,
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            resample: 1,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            do_sample_frames: true,
            do_convert_rgb: None,
            do_resize: None,
            do_rescale: None,
            do_normalize: None,
            rescale_factor: None,
            frame_timestamp_format: None,
        }
    }

    #[test]
    fn only_selected_frames_are_decoded_and_downsizing_preserves_patches() {
        let mut proc = processor();
        proc.max_video_frame_tokens = 12;
        let source = RgbImage::from_fn(213, 157, |x, y| {
            image::Rgb([x as u8, y as u8, (x * y) as u8])
        });
        let mut calls = vec![];
        let clip = proc
            .sample_map((0..48).collect(), Some(24.), |index, value| {
                assert_eq!(index, value);
                calls.push(index);
                Ok(GlimmerFrame::Pixels(source.clone()))
            })
            .unwrap();
        assert_eq!(calls, [0, 15, 31, 47]);
        assert_eq!(clip.timestamps.as_deref(), Some([0., 31. / 24.].as_slice()));
        assert!(
            clip.frames
                .iter()
                .all(|f| f.dimensions().unwrap() == (112, 84))
        );
        let reference = GlimmerImage::from_rgb(&source, 12).unwrap();
        for i in 0..clip.groups() {
            let group = clip.group(i).unwrap();
            assert_eq!(group.num_tokens(), clip.tokens_per_group());
            assert_eq!(
                group
                    .patches
                    .subtract(&reference.patches)
                    .abs()
                    .max(None)
                    .item_f32(),
                0.
            );
        }
    }

    #[test]
    fn temporal_sampling_and_mixed_placeholders() {
        let proc = processor();
        let frame = |i| GlimmerFrame::Pixels(RgbImage::from_pixel(28, 28, image::Rgb([i; 3])));
        let clip = proc.sample((0..10).map(frame).collect(), Some(4.)).unwrap();
        assert_eq!(clip.groups(), 2);
        let values = clip
            .frames
            .iter()
            .map(|f| f.pixels().unwrap().as_raw()[0])
            .collect::<Vec<_>>();
        assert_eq!(values, [0, 3, 6, 9]);
        for (n, rate, index, expected) in [(40, 2.3, 11, 12), (57, 2.25, 28, 31)] {
            let sampled = proc
                .sample((0..n).map(frame).collect(), Some(rate))
                .unwrap();
            assert_eq!(
                sampled.frames[index].pixels().unwrap().as_raw()[0],
                expected
            );
        }
        let items = [clip, GlimmerMedia::image(frame(5)).unwrap()];
        assert_eq!(
            GlimmerMedia::expand("A<|video|>B<|patch|>C", &items).unwrap(),
            "A<|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>Time: 1.5s<|video|><|vid_end|>B<|image_start|><|patch|><|image_end|>C"
        );
        assert!(GlimmerMedia::expand("<|patch|><|video|>", &items).is_err());
        assert!(GlimmerMedia::expand("<|video|>", &items).is_err());
        assert!(proc.sample(vec![], None).is_err());
        assert!(proc.sample(vec![frame(0)], Some(f64::NAN)).is_err());
        assert!(
            proc.sample(
                vec![frame(1), GlimmerFrame::Pixels(RgbImage::new(1, 1))],
                None
            )
            .is_err()
        );
        let single = proc.sample(vec![frame(5)], None).unwrap().group(0).unwrap();
        let still = items[1].group(0).unwrap();
        assert_eq!(
            single
                .patches
                .subtract(&still.patches)
                .abs()
                .max(None)
                .item_f32(),
            0.
        );
    }

    #[test]
    fn token_budget_preserves_aspect_ratio() {
        assert_eq!(grid(28, 56, 4096).unwrap(), (1, 2));
        assert_eq!(grid(4096, 4096, 4096).unwrap(), (64, 64));
        assert_eq!(grid(1, 1, 4096).unwrap(), (1, 1));
        assert!(grid(0, 1, 4096).is_err());
        assert!(grid(1, 1, 0).is_err());
        assert!(grid(1, 1_000_000, 4096).is_err());
    }
}
