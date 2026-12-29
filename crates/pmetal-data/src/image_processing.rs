//! Image processing utilities for Vision Language Models.
//!
//! Two families live here:
//!
//! * [`FixedSizeImageProcessor`] / [`SiglipImageProcessor`] — plain
//!   resize-to-a-fixed-square `[N, 3, H, W]` preprocessing, used for generic
//!   image training data.
//! * [`Gemma4ImageProcessor`] — Gemma 4's patch-budget preprocessing, which
//!   resizes to preserve aspect ratio, patchifies to
//!   `[B, max_patches, 3·patch²]`, and emits the `(x, y)` patch coordinates the
//!   vision tower's 2-D position table and pooler are indexed by.

use image::{DynamicImage, RgbImage};
use pmetal_runtime::compat::{Array, Exception};
use serde::Deserialize;
use std::path::Path;

use crate::pillow_resample::{self, ResampleFilter};

/// Configuration for [`FixedSizeImageProcessor`].
#[derive(Debug, Clone)]
pub struct FixedSizeImageProcessorConfig {
    /// Target image size (width, height).
    pub size: (u32, u32),
    /// Normalization mean (RGB).
    pub mean: [f32; 3],
    /// Normalization standard deviation (RGB).
    pub std: [f32; 3],
    /// Rescaling factor (e.g., 1/255.0). An `f64`, as the reference holds it:
    /// it multiplies in f64, and an f32 factor rounds some pixels one ULP away.
    pub rescale_factor: f64,
    /// Resampling filter, corresponding to `preprocessor_config.json`'s
    /// `resample`. Llama 3.2 Vision ships `2` = bilinear.
    pub resample: ResampleFilter,
}

impl Default for FixedSizeImageProcessorConfig {
    fn default() -> Self {
        Self {
            // Llama 3.2 11B Vision's tile size and stats. NOTE: the released
            // checkpoint does *not* simply resize to this — it fits the image
            // into a tiled canvas of up to `max_image_tiles` 560x560 tiles.
            // These defaults reproduce its colour handling, not its geometry.
            size: (560, 560),
            // CLIP stats (canonical values from OpenAI CLIP)
            #[allow(clippy::excessive_precision)]
            mean: [0.48145466, 0.4578275, 0.40821073],
            #[allow(clippy::excessive_precision)]
            std: [0.26862954, 0.26130258, 0.27577711],
            rescale_factor: 1.0 / 255.0,
            resample: ResampleFilter::Bilinear,
        }
    }
}

/// Fixed-size CLIP-style image processor: stretch to a fixed size, rescale,
/// normalise.
///
/// This is the generic training-data path — it is *not* any released VLM's
/// preprocessing, because every one of them preserves aspect ratio somehow.
/// Llama 3.2 Vision in particular tiles (see the caveat on the defaults below).
/// What it does reproduce is the processor that stretches, SigLIP's
/// (`SiglipImageProcessor` in `transformers`), exactly: the image is
/// converted to RGB, resized with the Pillow-exact resampler and normalised
/// with the reference's staging (see `PixelNormalizer`), at atol 0 on its
/// fixture. Decoding a file is the `image` crate's, which is not bit-exact
/// with Pillow's for lossy formats.
#[derive(Debug, Clone)]
pub struct FixedSizeImageProcessor {
    config: FixedSizeImageProcessorConfig,
}

impl FixedSizeImageProcessor {
    /// Create a new processor.
    pub fn new(config: FixedSizeImageProcessorConfig) -> Self {
        Self { config }
    }

    /// Load and preprocess an image from file into raw NCHW float32 CPU pixels
    /// `[1, 3, H, W]` without constructing any MLX [`Array`].
    ///
    /// Safe to invoke on background prefetch threads while tensor
    /// materialization stays on the consumer thread.
    pub fn preprocess_raw(
        &self,
        image_path: impl AsRef<Path>,
    ) -> Result<(Vec<f32>, [i32; 4]), Exception> {
        let img = image::open(image_path)
            .map_err(|e| Exception::custom(format!("Failed to open image: {}", e)))?;

        Ok(self.process_image_raw(&img))
    }

    /// Process a loaded `DynamicImage` into raw NCHW float32 CPU pixels and
    /// shape `[1, 3, H, W]` without constructing any MLX [`Array`].
    pub fn process_image_raw(&self, img: &DynamicImage) -> (Vec<f32>, [i32; 4]) {
        let rgb = pillow_resample::resize_rgb8(
            &img.to_rgb8(),
            self.config.size.0,
            self.config.size.1,
            self.config.resample,
        );

        let width = rgb.width() as usize;
        let height = rgb.height() as usize;
        let num_pixels = height * width;
        let pixels = rgb.as_raw();

        let normalizer = PixelNormalizer::new(
            true,
            self.config.rescale_factor,
            true,
            self.config.mean,
            self.config.std,
        );
        // Pixels are stored [R, G, B, R, G, B, ...]; the output is planar
        // [R0, R1, ..., G0, ...].
        let mut data = Vec::with_capacity(3 * num_pixels);
        for c in 0..3 {
            data.extend((0..num_pixels).map(|i| normalizer.apply(pixels[i * 3 + c], c)));
        }

        (data, [1, 3i32, height as i32, width as i32])
    }

    /// Load and preprocess an image from file.
    ///
    /// Returns a tensor of shape [1, 3, H, W] (NCHW format).
    pub fn preprocess(&self, image_path: impl AsRef<Path>) -> Result<Array, Exception> {
        let (data, shape) = self.preprocess_raw(image_path)?;
        Ok(Array::from_f32_slice(&data, &shape))
    }

    /// Process a loaded DynamicImage.
    ///
    /// 1. Converts to RGB, then resizes to the target size (the reference's
    ///    order: `do_convert_rgb` runs before the resize);
    /// 2. rescales and normalises with the reference's staging;
    /// 3. lays the result out as NCHW float32.
    ///
    /// Returns: Array of shape [1, 3, H, W]
    pub fn process_image(&self, img: &DynamicImage) -> Result<Array, Exception> {
        let (data, shape) = self.process_image_raw(img);
        Ok(Array::from_f32_slice(&data, &shape))
    }

    /// Process a batch of images.
    ///
    /// Returns: Array of shape [batch, 3, H, W]
    pub fn process_batch(&self, images: &[DynamicImage]) -> Result<Array, Exception> {
        if images.is_empty() {
            return Err(Exception::custom("Empty image batch"));
        }

        let processed = images
            .iter()
            .map(|img| self.process_image(img))
            .collect::<Result<Vec<_>, _>>()?;

        // Stack along batch dimension
        let batch_refs: Vec<&Array> = processed.iter().collect();
        Ok(pmetal_runtime::compat::ops::concatenate_axis(
            &batch_refs,
            0,
        ))
    }

    /// Process a batch from file paths.
    pub fn process_batch_from_paths(&self, paths: &[impl AsRef<Path>]) -> Result<Array, Exception> {
        let images: Result<Vec<_>, _> = paths
            .iter()
            .map(|p| {
                image::open(p)
                    .map_err(|e| Exception::custom(format!("Failed to open image: {}", e)))
            })
            .collect();

        self.process_batch(&images?)
    }

    /// Get the config.
    pub fn config(&self) -> &FixedSizeImageProcessorConfig {
        &self.config
    }
}

/// SigLIP-style image processor with different normalization.
#[derive(Debug, Clone)]
pub struct SiglipImageProcessor {
    inner: FixedSizeImageProcessor,
}

impl SiglipImageProcessor {
    /// Create a new SigLIP processor for a `(width, height)` target.
    pub fn new(size: (u32, u32)) -> Self {
        Self {
            inner: FixedSizeImageProcessor::new(FixedSizeImageProcessorConfig {
                size,
                // SigLIP normalises with `IMAGENET_STANDARD_MEAN/STD`, not
                // CLIP's stats, and resamples bicubic (`"resample": 3`) where
                // Llama 3.2 Vision uses bilinear.
                mean: [0.5, 0.5, 0.5],
                std: [0.5, 0.5, 0.5],
                rescale_factor: 1.0 / 255.0,
                resample: ResampleFilter::Bicubic,
            }),
        }
    }

    /// Process an image.
    pub fn process_image(&self, img: &DynamicImage) -> Result<Array, Exception> {
        self.inner.process_image(img)
    }
}

/// The reference's rescale-then-normalise chain, reproduced step for step.
///
/// Both halves have a precision quirk that matters if you want to assert
/// bit-exactness rather than a tolerance:
///
/// * the rescale is `image.astype(np.float64) * scale` — done in **f64** and
///   only then narrowed, so an f32 `rescale_factor` lands 1 ULP off;
/// * the normalisation is `(image - mean) / std` in **f32**, a real divide.
///   Folding it into `x · (1/std) + shift` costs another ULP.
///
/// Folding both into a single affine pass is tempting and measurably wrong, so
/// this keeps the reference's staging. Shared by every processor here, because
/// the arithmetic is the same wherever `do_rescale` / `do_normalize` appear.
#[derive(Debug, Clone, Copy)]
struct PixelNormalizer {
    /// `Some(factor)` when `do_rescale`.
    rescale: Option<f64>,
    /// `Some((mean, std))` when `do_normalize`.
    normalize: Option<([f32; 3], [f32; 3])>,
}

impl PixelNormalizer {
    fn new(
        do_rescale: bool,
        rescale_factor: f64,
        do_normalize: bool,
        mean: [f32; 3],
        std: [f32; 3],
    ) -> Self {
        Self {
            rescale: do_rescale.then_some(rescale_factor),
            normalize: do_normalize.then_some((mean, std)),
        }
    }

    /// Map one raw sample in `channel` to its model-ready value.
    #[inline]
    fn apply(&self, raw: u8, channel: usize) -> f32 {
        let value = match self.rescale {
            Some(factor) => (raw as f64 * factor) as f32,
            None => raw as f32,
        };
        match self.normalize {
            Some((mean, std)) => (value - mean[channel]) / std[channel],
            None => value,
        }
    }

    /// The value a zero-valued (padding) pixel takes after the chain — the
    /// reference pads *before* normalising, so padded regions are not zero.
    #[inline]
    fn padding_value(&self, channel: usize) -> f32 {
        self.apply(0, channel)
    }
}

/// Every `(tiles_high, tiles_wide)` arrangement that fits inside `max_tiles`.
///
/// The order is load-bearing: an image's `aspect_ratio_id` is its index in this
/// list **plus one** (0 is reserved for batch padding), and the model looks that
/// id up in a precomputed embedding table. Generated exactly as the reference
/// does — height-major within a width loop — so the ids agree.
///
/// For `max_tiles = 4`:
/// `[(1,1), (1,2), (1,3), (1,4), (2,1), (2,2), (3,1), (4,1)]`.
pub fn supported_aspect_ratios(max_tiles: usize) -> Vec<(usize, usize)> {
    let mut ratios = Vec::new();
    for width in 1..=max_tiles {
        for height in 1..=max_tiles {
            if width * height <= max_tiles {
                ratios.push((width, height));
            }
        }
    }
    ratios
}

/// Configuration for [`MllamaImageProcessor`].
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct MllamaImageProcessorConfig {
    /// Tile side length in pixels. Must be square — the reference validates it.
    pub tile_size: u32,
    /// Most tiles one image may be split into.
    pub max_image_tiles: usize,
    /// Whether to scale raw `[0, 255]` samples by [`Self::rescale_factor`].
    pub do_rescale: bool,
    /// Pixel scale, `1/255`. `f64` for the reason spelled out on
    /// `PixelNormalizer`: the reference rescales in f64, so an f32 factor is
    /// already rounded before the multiply and lands a ULP off.
    pub rescale_factor: f64,
    /// Whether to apply mean/std normalisation after rescaling.
    pub do_normalize: bool,
    /// Per-channel mean.
    pub image_mean: [f32; 3],
    /// Per-channel standard deviation.
    pub image_std: [f32; 3],
    /// Resampling filter; Llama 3.2 Vision ships `2` = bilinear.
    pub resample: ResampleFilter,
}

impl Default for MllamaImageProcessorConfig {
    fn default() -> Self {
        Self {
            tile_size: 560,
            max_image_tiles: 4,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: true,
            // CLIP stats. Confirmed against the released Llama 3.2 Vision
            // `preprocessor_config.json`, which also pins `size` 560x560,
            // `max_image_tiles` 4, `resample` 2 and `rescale_factor` 1/255 —
            // every default here. Note transformers' *class* default is
            // IMAGENET 0.5/0.5, so a reference built on the class defaults
            // silently diverges.
            #[allow(clippy::excessive_precision)]
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            #[allow(clippy::excessive_precision)]
            image_std: [0.26862954, 0.26130258, 0.27577711],
            resample: ResampleFilter::Bilinear,
        }
    }
}

/// Preprocessed images in the layout `MllamaVisionModel::forward` consumes.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MllamaImageBatch {
    /// `[B, max_num_images, max_image_tiles, 3, tile, tile]`. Unused image and
    /// tile slots are zero.
    pub pixel_values: Array,
    /// `[B, max_num_images]` — index into [`supported_aspect_ratios`] plus one,
    /// `0` where a batch row has fewer images than the widest one. The vision
    /// tower indexes its tile-embedding tables by this.
    pub aspect_ratio_ids: Array,
    /// `[B, max_num_images, max_image_tiles]` — `1` for real tiles, `0` for
    /// padding, so attention can ignore the padded tiles.
    pub aspect_ratio_mask: Array,
    /// Real tile count per image, per batch row.
    pub num_tiles: Vec<Vec<usize>>,
}

/// Llama 3.2 Vision (Mllama) image processor: fit into a tiled canvas, pad,
/// split into tiles.
///
/// Mllama does not resize to a fixed square. It picks the arrangement of up to
/// `max_image_tiles` `tile_size²` tiles whose canvas best matches the image's
/// aspect ratio, scales the image to fit inside that canvas *without* distorting
/// it, pads the remainder, and splits the result into tiles the vision tower
/// encodes independently before a global transformer attends across them. The
/// chosen arrangement is reported back as `aspect_ratio_ids`, which the tower
/// uses to look up per-tile position embeddings — so the geometry is not merely
/// a preprocessing detail, it is an input the model reads.
///
/// One ordering detail worth knowing: the reference **pads before it
/// normalises**, so padded pixels leave the processor at `-mean/std`, not at
/// zero. `aspect_ratio_mask` is what marks them, not their value.
#[derive(Debug, Clone)]
pub struct MllamaImageProcessor {
    config: MllamaImageProcessorConfig,
    /// `supported_aspect_ratios(max_image_tiles)`, cached for id lookup.
    ratios: Vec<(usize, usize)>,
}

impl MllamaImageProcessor {
    /// Create a processor, validating the tiling geometry.
    pub fn new(config: MllamaImageProcessorConfig) -> Result<Self, Exception> {
        if config.tile_size == 0 || config.max_image_tiles == 0 {
            return Err(Exception::custom(
                "tile_size and max_image_tiles must be non-zero",
            ));
        }
        let ratios = supported_aspect_ratios(config.max_image_tiles);
        Ok(Self { config, ratios })
    }

    /// Get the config.
    pub fn config(&self) -> &MllamaImageProcessorConfig {
        &self.config
    }

    /// The tile arrangements this processor can emit, in `aspect_ratio_id`
    /// order (id = index + 1).
    pub fn aspect_ratios(&self) -> &[(usize, usize)] {
        &self.ratios
    }

    fn normalizer(&self) -> PixelNormalizer {
        PixelNormalizer::new(
            self.config.do_rescale,
            self.config.rescale_factor,
            self.config.do_normalize,
            self.config.image_mean,
            self.config.image_std,
        )
    }

    /// The value padded pixels carry once the batch is built. Exposed because
    /// it is not zero and callers reasonably expect it to be.
    pub fn padding_value(&self, channel: usize) -> f32 {
        self.normalizer().padding_value(channel)
    }

    /// Best `(tiles_high, tiles_wide)` arrangement for an image.
    ///
    /// Mirrors the reference `get_optimal_tiled_canvas`: score every arrangement
    /// by `min(canvas_h / h, canvas_w / w)` — the factor that makes the image
    /// fit — then prefer the *smallest* upscale if any arrangement can hold the
    /// image at full size, else the *largest* downscale. Ties break toward the
    /// smallest canvas area, so a square image gets 1x1 rather than a padded
    /// 2x2.
    pub fn optimal_tiling(&self, height: u32, width: u32) -> Result<(usize, usize), Exception> {
        if height == 0 || width == 0 {
            return Err(Exception::custom("cannot preprocess a zero-sized image"));
        }
        let tile = self.config.tile_size as f64;
        // The reference compares scales with `==` against the selected value, so
        // these must be computed exactly as it computes them.
        let scale_of = |&(tiles_h, tiles_w): &(usize, usize)| {
            let scale_h = (tiles_h as f64 * tile) / height as f64;
            let scale_w = (tiles_w as f64 * tile) / width as f64;
            if scale_w > scale_h { scale_h } else { scale_w }
        };

        let scales: Vec<f64> = self.ratios.iter().map(scale_of).collect();
        let upscales: Vec<f64> = scales.iter().copied().filter(|&s| s >= 1.0).collect();
        let selected = if !upscales.is_empty() {
            upscales.iter().copied().fold(f64::INFINITY, f64::min)
        } else {
            scales
                .iter()
                .copied()
                .filter(|&s| s < 1.0)
                .fold(f64::NEG_INFINITY, f64::max)
        };

        // `argmin` over ties keeps the first, as numpy does.
        self.ratios
            .iter()
            .zip(&scales)
            .filter(|&(_, &s)| s == selected)
            .map(|(&ratio, _)| ratio)
            .min_by_key(|&(tiles_h, tiles_w)| tiles_h * tiles_w)
            .ok_or_else(|| Exception::custom("no tile arrangement matched"))
    }

    /// Size the image should be scaled to inside `canvas`, preserving aspect
    /// ratio. Mirrors the reference `get_image_size_fit_to_canvas`.
    fn fit_to_canvas(&self, height: u32, width: u32, canvas: (u32, u32)) -> (u32, u32) {
        let tile = self.config.tile_size;
        let target_h = height.clamp(tile, canvas.0) as f64;
        let target_w = width.clamp(tile, canvas.1) as f64;
        let scale_h = target_h / height as f64;
        let scale_w = target_w / width as f64;

        if scale_w < scale_h {
            // Width is the binding axis; derive the height and never exceed the
            // canvas. The `.max(1)` mirrors the reference's `or 1` guard against
            // an extreme aspect ratio flooring a side to zero.
            let new_h = ((height as f64 * scale_w).floor() as u32).max(1);
            (new_h.min(target_h as u32), target_w as u32)
        } else {
            let new_w = ((width as f64 * scale_h).floor() as u32).max(1);
            (target_h as u32, new_w.min(target_w as u32))
        }
    }

    /// Resize, pad, normalise and split one image into `[num_tiles, 3, t, t]`
    /// worth of f32, appended to `out` in tile-row-major order.
    fn append_tiles(
        &self,
        img: &DynamicImage,
        out: &mut Vec<f32>,
    ) -> Result<(usize, usize), Exception> {
        let rgb = img.to_rgb8();
        let (height, width) = (rgb.height(), rgb.width());
        let (tiles_h, tiles_w) = self.optimal_tiling(height, width)?;
        let tile = self.config.tile_size;
        let canvas = (tiles_h as u32 * tile, tiles_w as u32 * tile);
        let (fit_h, fit_w) = self.fit_to_canvas(height, width, canvas);

        let resized = pillow_resample::resize_rgb8(&rgb, fit_w, fit_h, self.config.resample);
        let raw = resized.as_raw();

        let normalizer = self.normalizer();

        // Tiles are emitted row-major, each as a contiguous `[3, t, t]` block.
        // The image occupies the top-left `fit_h x fit_w` of the canvas and the
        // rest is padding — zero *before* the normalisation, so it comes out at
        // `padding_value`, not at zero.
        let tile = tile as usize;
        for tile_row in 0..tiles_h {
            for tile_col in 0..tiles_w {
                for ch in 0..3 {
                    let pad = normalizer.padding_value(ch);
                    for r in 0..tile {
                        let y = tile_row * tile + r;
                        for c in 0..tile {
                            let x = tile_col * tile + c;
                            out.push(if y < fit_h as usize && x < fit_w as usize {
                                normalizer.apply(raw[(y * fit_w as usize + x) * 3 + ch], ch)
                            } else {
                                pad
                            });
                        }
                    }
                }
            }
        }
        Ok((tiles_h, tiles_w))
    }

    /// Preprocess a batch of samples, each carrying one or more images.
    ///
    /// Samples may hold different numbers of images and images may tile
    /// differently; everything is padded up to the widest sample and to
    /// `max_image_tiles`.
    pub fn preprocess(&self, samples: &[Vec<DynamicImage>]) -> Result<MllamaImageBatch, Exception> {
        if samples.is_empty() || samples.iter().all(|s| s.is_empty()) {
            return Err(Exception::custom("Empty image batch"));
        }
        let batch = samples.len();
        let max_images = samples.iter().map(|s| s.len()).max().unwrap_or(0);
        let max_tiles = self.config.max_image_tiles;
        let tile = self.config.tile_size as usize;
        let tile_len = 3 * tile * tile;

        let mut pixels = vec![0f32; batch * max_images * max_tiles * tile_len];
        let mut ids = vec![0i32; batch * max_images];
        let mut mask = vec![0i32; batch * max_images * max_tiles];
        let mut num_tiles = Vec::with_capacity(batch);

        // Scratch reused per image so a 4-tile 560px image doesn't reallocate.
        let mut scratch = Vec::with_capacity(max_tiles * tile_len);

        for (sample_idx, sample) in samples.iter().enumerate() {
            let mut sample_tiles = Vec::with_capacity(sample.len());
            for (image_idx, img) in sample.iter().enumerate() {
                scratch.clear();
                let (tiles_h, tiles_w) = self.append_tiles(img, &mut scratch)?;
                let count = tiles_h * tiles_w;

                let base = ((sample_idx * max_images) + image_idx) * max_tiles * tile_len;
                pixels[base..base + scratch.len()].copy_from_slice(&scratch);

                let ratio_index = self
                    .ratios
                    .iter()
                    .position(|&r| r == (tiles_h, tiles_w))
                    .ok_or_else(|| {
                        Exception::custom(format!(
                            "tiling {tiles_h}x{tiles_w} is not a supported arrangement for \
                             max_image_tiles {max_tiles}"
                        ))
                    })?;
                ids[sample_idx * max_images + image_idx] = ratio_index as i32 + 1;

                // The reference marks tile 0 valid for *every* slot, including
                // padded ones, then fills in each image's real tiles.
                let mask_base = ((sample_idx * max_images) + image_idx) * max_tiles;
                for slot in 0..count {
                    mask[mask_base + slot] = 1;
                }
                sample_tiles.push(count);
            }
            for image_idx in 0..max_images {
                mask[((sample_idx * max_images) + image_idx) * max_tiles] = 1;
            }
            num_tiles.push(sample_tiles);
        }

        let tile_i32 = tile as i32;
        Ok(MllamaImageBatch {
            pixel_values: Array::from_f32_slice(
                &pixels,
                &[
                    batch as i32,
                    max_images as i32,
                    max_tiles as i32,
                    3,
                    tile_i32,
                    tile_i32,
                ],
            ),
            aspect_ratio_ids: Array::from_i32_slice_shaped(
                &ids,
                &[batch as i32, max_images as i32],
            ),
            aspect_ratio_mask: Array::from_i32_slice_shaped(
                &mask,
                &[batch as i32, max_images as i32, max_tiles as i32],
            ),
            num_tiles,
        })
    }

    /// Preprocess a single image as a one-sample, one-image batch.
    pub fn preprocess_one(&self, img: &DynamicImage) -> Result<MllamaImageBatch, Exception> {
        self.preprocess(std::slice::from_ref(&vec![img.clone()]))
    }

    /// How many tiles an image of this size becomes, without preprocessing it.
    pub fn num_tiles(&self, height: u32, width: u32) -> Result<usize, Exception> {
        let (tiles_h, tiles_w) = self.optimal_tiling(height, width)?;
        Ok(tiles_h * tiles_w)
    }
}

/// Which tiles of which image each prompt token may attend to: the reference
/// processor's `get_cross_attention_token_mask` followed by
/// `convert_sparse_cross_attention_mask_to_dense`, for one prompt.
///
/// Returns a row-major `[input_ids.len(), num_tiles.len(), max_tiles]` 0/1
/// mask. An image's span runs from its `<|image|>` token to the next image's
/// token, the last image's to the end of the prompt; a run of consecutive
/// image tokens all take the span after the run. Tokens before the first
/// image see nothing. `num_tiles` holds each image's real tile count, in
/// prompt order, and must have one entry per image token.
pub fn mllama_cross_attention_mask(
    input_ids: &[u32],
    image_token_id: u32,
    num_tiles: &[usize],
    max_tiles: usize,
) -> Result<Vec<f32>, Exception> {
    let locations: Vec<usize> = input_ids
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id == image_token_id)
        .map(|(i, _)| i)
        .collect();
    if locations.len() != num_tiles.len() {
        return Err(Exception::custom(format!(
            "the prompt has {} image tokens for {} images",
            locations.len(),
            num_tiles.len()
        )));
    }
    let len = input_ids.len();
    let mut spans: Vec<(usize, usize)> = locations
        .iter()
        .enumerate()
        .map(|(i, &start)| (start, locations.get(i + 1).copied().unwrap_or(len)))
        .collect();
    // Consecutive image tokens share the span that follows the run.
    let mut last_end = len;
    for span in spans.iter_mut().rev() {
        if span.0 + 1 == span.1 {
            span.1 = last_end;
        }
        last_end = span.1;
    }
    let images = num_tiles.len();
    let mut mask = vec![0f32; len * images * max_tiles];
    for (image, (&(start, end), &tiles)) in spans.iter().zip(num_tiles).enumerate() {
        for token in start..end {
            let row = (token * images + image) * max_tiles;
            mask[row..row + tiles.min(max_tiles)].fill(1.0);
        }
    }
    Ok(mask)
}

/// Soft-token budgets Gemma 4 was trained with. Anything else is rejected, as
/// in the reference `Gemma4ImageProcessor`.
pub const GEMMA4_SOFT_TOKEN_BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];

/// Configuration for [`Gemma4ImageProcessor`].
///
/// Field names and defaults mirror a Gemma 4 checkpoint's
/// `preprocessor_config.json`, so the struct deserializes straight from it.
/// Note the unusual pixel policy: Gemma 4 was trained on plain `[0, 1]` pixels,
/// so `do_normalize` is off and mean/std are the identity.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Gemma4ImageProcessorConfig {
    /// Patch side length in pixels. Each patch flattens to `3 · patch_size²`.
    pub patch_size: usize,
    /// Soft-token budget per image; must be one of [`GEMMA4_SOFT_TOKEN_BUDGETS`].
    pub max_soft_tokens: usize,
    /// Spatial pooling kernel the vision tower applies after patchification.
    /// Also constrains the resize: both sides land on a multiple of
    /// `pooling_kernel_size · patch_size` so each pooling block is full.
    pub pooling_kernel_size: usize,
    /// Whether to run the aspect-ratio-preserving resize. Off means the image
    /// must already be patch- and pooling-aligned.
    pub do_resize: bool,
    /// Whether to scale raw `[0, 255]` samples by [`Self::rescale_factor`].
    pub do_rescale: bool,
    /// Pixel scale, `1/255` for Gemma 4. `f64` rather than `f32` on purpose: the
    /// reference rescales via `image.astype(np.float64) * scale` before casting
    /// back down, so an `f32` factor lands 1 ULP off on some samples.
    pub rescale_factor: f64,
    /// Whether to apply mean/std normalisation after rescaling.
    pub do_normalize: bool,
    /// Per-channel mean, only used when [`Self::do_normalize`] is set.
    pub image_mean: [f32; 3],
    /// Per-channel standard deviation, only used when [`Self::do_normalize`] is set.
    pub image_std: [f32; 3],
}

impl Default for Gemma4ImageProcessorConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            max_soft_tokens: 280,
            pooling_kernel_size: 3,
            do_resize: true,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: false,
            image_mean: [0.0; 3],
            image_std: [1.0; 3],
        }
    }
}

/// Preprocessed images in the layout `Gemma4VisionModel::forward` consumes.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Gemma4ImageBatch {
    /// `[B, max_patches, 3 · patch_size²]`. Within a patch the layout is
    /// row-major with the channel innermost (`(row, col, channel)`), and rows
    /// past an image's real patch count are zero.
    pub pixel_values: Array,
    /// `[B, max_patches, 2]` — `(x, y)` = `(column, row)` patch coordinates,
    /// `(-1, -1)` on padding rows. The tower keys its position table, RoPE, and
    /// pooling blocks off these, and treats `(-1, -1)` as "ignore".
    pub image_position_ids: Array,
    /// Real (unpadded) soft-token count per image,
    /// `num_patches / pooling_kernel_size²`.
    pub num_soft_tokens_per_image: Vec<usize>,
}

/// Gemma 4 image processor: aspect-ratio-preserving resize into a patch budget,
/// then patchify + position ids + padding.
///
/// Unlike the fixed-size VLM processors above, Gemma 4 spends a *patch budget*
/// rather than a fixed resolution: an image is scaled so that it produces at
/// most `max_soft_tokens · pooling_kernel_size²` patches, with both sides
/// divisible by `pooling_kernel_size · patch_size`. Tall and wide images
/// therefore keep their aspect ratio and simply use a different patch grid,
/// which is why the tower needs explicit `(x, y)` coordinates instead of
/// inferring them from a known grid shape.
///
/// **Bit-exact against the reference, resize included.** The resize goes through
/// [`crate::pillow_resample`], which reproduces Pillow's fixed-point resampling
/// rather than approximating it — off-the-shelf Rust resamplers (`image`'s
/// `CatmullRom`, `fast_image_resize`) get the kernel right but clamp bicubic
/// overshoot in the wrong place and land 14-15/255 off at hard edges. Rescale is
/// evaluated in f64 for the same reason the reference does. Patchify, position
/// ids and padding are integer bookkeeping.
///
/// So `crates/pmetal-data/tests/gemma4_image_parity.rs` asserts **atol 0** on
/// every checkpoint of every case, and there is no tolerance in it to loosen.
#[derive(Debug, Clone)]
pub struct Gemma4ImageProcessor {
    config: Gemma4ImageProcessorConfig,
}

impl Gemma4ImageProcessor {
    /// Create a processor, validating the soft-token budget and geometry.
    pub fn new(config: Gemma4ImageProcessorConfig) -> Result<Self, Exception> {
        if !GEMMA4_SOFT_TOKEN_BUDGETS.contains(&config.max_soft_tokens) {
            return Err(Exception::custom(format!(
                "max_soft_tokens must be one of {:?}, got {}",
                GEMMA4_SOFT_TOKEN_BUDGETS, config.max_soft_tokens
            )));
        }
        if config.patch_size == 0 || config.pooling_kernel_size == 0 {
            return Err(Exception::custom(
                "patch_size and pooling_kernel_size must be non-zero",
            ));
        }
        Ok(Self { config })
    }

    /// Load processor configuration from a Gemma 4 checkpoint directory.
    ///
    /// Reads `processor_config.json` (`"image_processor"` or top-level),
    /// falling back to `preprocessor_config.json`, then `config.json`
    /// (`"vision_config"`), and finally [`Gemma4ImageProcessorConfig::default`].
    pub fn from_model_dir(dir: &Path) -> Result<Self, Exception> {
        let proc_path = dir.join("processor_config.json");
        if proc_path.is_file() {
            let text = std::fs::read_to_string(&proc_path).map_err(|e| {
                Exception::custom(format!("Failed to read {}: {e}", proc_path.display()))
            })?;
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
                Exception::custom(format!("Failed to parse {}: {e}", proc_path.display()))
            })?;
            if let Some(img_proc) = value.get("image_processor").filter(|v| v.is_object()) {
                let config: Gemma4ImageProcessorConfig = serde_json::from_value(img_proc.clone())
                    .map_err(|e| {
                    Exception::custom(format!(
                        "Invalid image_processor config in {}: {e}",
                        proc_path.display()
                    ))
                })?;
                return Self::new(config);
            }
            if value.get("patch_size").is_some() || value.get("max_soft_tokens").is_some() {
                let config: Gemma4ImageProcessorConfig =
                    serde_json::from_value(value).map_err(|e| {
                        Exception::custom(format!(
                            "Invalid Gemma 4 image config in {}: {e}",
                            proc_path.display()
                        ))
                    })?;
                return Self::new(config);
            }
        }

        let pre_path = dir.join("preprocessor_config.json");
        if pre_path.is_file() {
            let text = std::fs::read_to_string(&pre_path).map_err(|e| {
                Exception::custom(format!("Failed to read {}: {e}", pre_path.display()))
            })?;
            let config: Gemma4ImageProcessorConfig = serde_json::from_str(&text).map_err(|e| {
                Exception::custom(format!("Failed to parse {}: {e}", pre_path.display()))
            })?;
            return Self::new(config);
        }

        let cfg_path = dir.join("config.json");
        if cfg_path.is_file() {
            let text = std::fs::read_to_string(&cfg_path).map_err(|e| {
                Exception::custom(format!("Failed to read {}: {e}", cfg_path.display()))
            })?;
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
                let mut config = Gemma4ImageProcessorConfig::default();
                if let Some(vision) = value.get("vision_config").filter(|v| v.is_object()) {
                    if let Some(p) = vision.get("patch_size").and_then(|v| v.as_u64()) {
                        config.patch_size = p as usize;
                    }
                    if let Some(k) = vision.get("pooling_kernel_size").and_then(|v| v.as_u64()) {
                        config.pooling_kernel_size = k as usize;
                    }
                    if let Some(n) = vision
                        .get("default_output_length")
                        .and_then(|v| v.as_u64())
                        .or_else(|| {
                            value
                                .get("vision_soft_tokens_per_image")
                                .and_then(|v| v.as_u64())
                        })
                    {
                        config.max_soft_tokens = n as usize;
                    }
                }
                return Self::new(config);
            }
        }

        Self::new(Gemma4ImageProcessorConfig::default())
    }

    /// Get the config.
    pub fn config(&self) -> &Gemma4ImageProcessorConfig {
        &self.config
    }

    /// Patch budget per image: `max_soft_tokens · pooling_kernel_size²`.
    pub fn max_patches(&self) -> usize {
        self.config.max_soft_tokens * self.config.pooling_kernel_size.pow(2)
    }

    /// Flattened patch width: `3 · patch_size²`.
    pub fn patch_dim(&self) -> usize {
        3 * self.config.patch_size.pow(2)
    }

    /// Largest `(height, width)` that preserves the aspect ratio, fits the
    /// patch budget, and has both sides divisible by
    /// `pooling_kernel_size · patch_size`.
    ///
    /// Mirrors the reference `get_aspect_ratio_preserving_size`, including its
    /// degenerate-side fallback: when one ideal side floors to zero, that axis
    /// is pinned to a single pooling block and the other is derived from the
    /// *integer* aspect ratio, clamped to the budget's longest side.
    pub fn target_size(&self, height: u32, width: u32) -> Result<(u32, u32), Exception> {
        if height == 0 || width == 0 {
            return Err(Exception::custom("cannot preprocess a zero-sized image"));
        }
        let patch = self.config.patch_size;
        let side = self.config.pooling_kernel_size * patch;
        let target_px = self.max_patches() * patch.pow(2);

        let factor = (target_px as f64 / (height as f64 * width as f64)).sqrt();
        let mut target_h = (factor * height as f64 / side as f64).floor() as usize * side;
        let mut target_w = (factor * width as f64 / side as f64).floor() as usize * side;

        if target_h == 0 && target_w == 0 {
            return Err(Exception::custom(format!(
                "resizing {height}x{width} into {target_px} pixels rounds to 0x0; both sides \
                 must reach pooling_kernel_size · patch_size = {side}"
            )));
        }
        // One pooling block on the short axis, integer aspect ratio on the long
        // one — capped so a pathological ratio cannot blow the patch budget.
        let max_side = self.config.max_soft_tokens * side;
        if target_h == 0 {
            target_h = side;
            target_w = ((width / height) as usize * side).min(max_side);
        } else if target_w == 0 {
            target_w = side;
            target_h = ((height / width) as usize * side).min(max_side);
        }

        if target_h * target_w > target_px {
            return Err(Exception::custom(format!(
                "resizing {height}x{width} to {target_h}x{target_w} exceeds the \
                 {} patch budget at patch_size {patch}",
                self.max_patches()
            )));
        }
        Ok((target_h as u32, target_w as u32))
    }

    fn resolve_grid(&self, height: u32, width: u32) -> Result<(u32, u32, usize, usize), Exception> {
        let (target_h, target_w) = if self.config.do_resize {
            self.target_size(height, width)?
        } else {
            (height, width)
        };
        let patch = self.config.patch_size;
        if target_h as usize % patch != 0 || target_w as usize % patch != 0 {
            return Err(Exception::custom(format!(
                "image {target_h}x{target_w} is not divisible by patch_size {patch}; enable \
                 `do_resize` so the aspect-ratio-preserving resize can align it"
            )));
        }
        let (rows, cols) = (target_h as usize / patch, target_w as usize / patch);
        let kernel = self.config.pooling_kernel_size;
        if rows % kernel != 0 || cols % kernel != 0 {
            return Err(Exception::custom(format!(
                "patch grid {rows}x{cols} is not divisible by pooling_kernel_size {kernel}, so \
                 the tower's pooling blocks would be partial; enable `do_resize`"
            )));
        }
        let num_patches = rows * cols;
        let max_patches = self.max_patches();
        if num_patches > max_patches {
            return Err(Exception::custom(format!(
                "image {target_h}x{target_w} yields {num_patches} patches, over the \
                 {max_patches} budget"
            )));
        }
        Ok((target_h, target_w, rows, cols))
    }

    /// Number of pooled soft tokens an image of `height` x `width` produces.
    pub fn soft_token_count(&self, height: u32, width: u32) -> Result<usize, Exception> {
        let (_target_h, _target_w, rows, cols) = self.resolve_grid(height, width)?;
        Ok((rows * cols) / self.config.pooling_kernel_size.pow(2))
    }

    /// The reference's rescale/normalise chain for this config.
    ///
    /// Gemma 4 ships `do_normalize = false` with `rescale_factor = 1/255`, so in
    /// practice this is a plain `[0, 255] -> [0, 1]` — but it goes through the
    /// shared [`PixelNormalizer`] so the f64 rescale and f32 divide match the
    /// reference exactly either way.
    fn normalizer(&self) -> PixelNormalizer {
        PixelNormalizer::new(
            self.config.do_rescale,
            self.config.rescale_factor,
            self.config.do_normalize,
            self.config.image_mean,
            self.config.image_std,
        )
    }

    /// Resize, rescale, patchify and pad one image, appending to the batch
    /// buffers. Returns the image's real soft-token count.
    fn append_image(
        &self,
        img: &DynamicImage,
        pixels: &mut Vec<f32>,
        positions: &mut Vec<i32>,
    ) -> Result<usize, Exception> {
        // `do_convert_rgb`: alpha is dropped rather than composited, matching
        // PIL's `convert("RGB")`.
        let rgb = img.to_rgb8();
        let (height, width) = (rgb.height(), rgb.width());
        let (target_h, target_w, rows, cols) = self.resolve_grid(height, width)?;
        let resized: RgbImage = if (target_h, target_w) == (height, width) {
            rgb
        } else {
            pillow_resample::resize_rgb8(&rgb, target_w, target_h, ResampleFilter::Bicubic)
        };

        let patch = self.config.patch_size;
        let kernel = self.config.pooling_kernel_size;
        let num_patches = rows * cols;
        let max_patches = self.max_patches();

        let normalizer = self.normalizer();
        let raw = resized.as_raw();
        let stride = target_w as usize * 3;
        for patch_row in 0..rows {
            for patch_col in 0..cols {
                // `(row, col, channel)` within the patch: the flattening order
                // the tower's `input_proj` was trained against.
                for r in 0..patch {
                    let row_base = (patch_row * patch + r) * stride + patch_col * patch * 3;
                    for c in 0..patch {
                        let px = row_base + c * 3;
                        for ch in 0..3 {
                            pixels.push(normalizer.apply(raw[px + ch], ch));
                        }
                    }
                }
                positions.push(patch_col as i32);
                positions.push(patch_row as i32);
            }
        }

        let pad = max_patches - num_patches;
        pixels.resize(pixels.len() + pad * self.patch_dim(), 0.0);
        positions.resize(positions.len() + pad * 2, -1);
        Ok(num_patches / kernel.pow(2))
    }

    /// Preprocess a batch of images. Each is resized independently — they may
    /// have different aspect ratios — then padded to the shared patch budget.
    pub fn preprocess(&self, images: &[DynamicImage]) -> Result<Gemma4ImageBatch, Exception> {
        if images.is_empty() {
            return Err(Exception::custom("Empty image batch"));
        }
        let max_patches = self.max_patches();
        let patch_dim = self.patch_dim();
        let mut pixels = Vec::with_capacity(images.len() * max_patches * patch_dim);
        let mut positions = Vec::with_capacity(images.len() * max_patches * 2);
        let mut num_soft_tokens_per_image = Vec::with_capacity(images.len());
        for img in images {
            num_soft_tokens_per_image.push(self.append_image(img, &mut pixels, &mut positions)?);
        }

        let batch = images.len() as i32;
        Ok(Gemma4ImageBatch {
            pixel_values: Array::from_f32_slice(
                &pixels,
                &[batch, max_patches as i32, patch_dim as i32],
            ),
            image_position_ids: Array::from_i32_slice_shaped(
                &positions,
                &[batch, max_patches as i32, 2],
            ),
            num_soft_tokens_per_image,
        })
    }

    /// Preprocess a batch from file paths.
    pub fn preprocess_paths(
        &self,
        paths: &[impl AsRef<Path>],
    ) -> Result<Gemma4ImageBatch, Exception> {
        let images: Result<Vec<_>, _> = paths
            .iter()
            .map(|p| {
                image::open(p)
                    .map_err(|e| Exception::custom(format!("Failed to open image: {}", e)))
            })
            .collect();
        self.preprocess(&images?)
    }
}

/// Expand each `image_token` placeholder in `text` to `soft_token_counts[i]`
/// copies of `image_token`, wrapped in `boi_token` / `eoi_token` unless already
/// flanked by those delimiter tokens.
pub fn expand_gemma4_image_placeholders(
    text: &str,
    soft_token_counts: &[usize],
    boi_token: &str,
    image_token: &str,
    eoi_token: &str,
) -> Result<String, Exception> {
    if image_token.is_empty() {
        return Err(Exception::custom("Gemma 4 image_token cannot be empty"));
    }
    let matches: Vec<(usize, &str)> = text.match_indices(image_token).collect();
    if matches.len() != soft_token_counts.len() {
        return Err(Exception::custom(format!(
            "expected {} `{image_token}` placeholder(s) in prompt, found {}",
            soft_token_counts.len(),
            matches.len()
        )));
    }
    if matches.is_empty() {
        return Ok(text.to_string());
    }

    let extra_tokens: usize = soft_token_counts.iter().sum();
    let extra_cap =
        extra_tokens * image_token.len() + matches.len() * (boi_token.len() + eoi_token.len());
    let mut out = String::with_capacity(text.len() + extra_cap);
    let mut cursor = 0usize;
    for ((start, matched), &count) in matches.into_iter().zip(soft_token_counts) {
        out.push_str(&text[cursor..start]);
        let end = start + matched.len();
        let already_wrapped = !boi_token.is_empty()
            && !eoi_token.is_empty()
            && text[..start].ends_with(boi_token)
            && text[end..].starts_with(eoi_token);
        if !already_wrapped {
            out.push_str(boi_token);
        }
        for _ in 0..count {
            out.push_str(image_token);
        }
        if !already_wrapped {
            out.push_str(eoi_token);
        }
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    Ok(out)
}

/// Configuration for [`Llama4ImageProcessor`].
///
/// Field names and defaults mirror Hugging Face's `Llama4ImageProcessorFast`
/// (`preprocessor_config.json` for Llama 4 Scout / Maverick): `tile_size = 336`,
/// `max_patches = 16`, bilinear resampling, rescale `1/255`, and `[0.5, 0.5, 0.5]`
/// mean/std normalization.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Llama4ImageProcessorConfig {
    /// Tile side length in pixels (`size.height == size.width`).
    pub tile_size: u32,
    /// Maximum number of local tiles allowed per image.
    pub max_patches: usize,
    /// When `true`, prefer the largest canvas resolution without distorting the
    /// aspect ratio; when `false`, minimize downscaling/upscaling distortion.
    pub resize_to_max_canvas: bool,
    /// Whether to scale raw `[0, 255]` samples by [`Self::rescale_factor`].
    pub do_rescale: bool,
    /// Pixel scale (`1/255`), applied in `f64` to match the reference.
    pub rescale_factor: f64,
    /// Whether to apply mean/std normalization after rescaling.
    pub do_normalize: bool,
    /// Per-channel normalization mean (RGB).
    pub image_mean: [f32; 3],
    /// Per-channel normalization standard deviation (RGB).
    pub image_std: [f32; 3],
    /// Resampling filter (`2` = bilinear in Llama 4 checkpoints).
    pub resample: ResampleFilter,
}

impl Default for Llama4ImageProcessorConfig {
    fn default() -> Self {
        Self {
            tile_size: 336,
            max_patches: 16,
            resize_to_max_canvas: false,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: true,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            resample: ResampleFilter::Bilinear,
        }
    }
}

/// Preprocessed images produced by [`Llama4ImageProcessor`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Llama4ImageBatch {
    /// `[total_tiles, 3, tile_size, tile_size]` float32 tensor in NCHW layout.
    ///
    /// Multi-tile images emit `tiles_h * tiles_w` row-major local tiles
    /// followed by one global thumbnail tile resized to `(tile_size, tile_size)`.
    /// Single-tile (`1x1`) images emit just the single tile.
    pub pixel_values: Array,
    /// Selected `(tiles_h, tiles_w)` grid for each input image.
    pub aspect_ratios: Vec<(usize, usize)>,
    /// Total number of tiles emitted for each input image (including the global
    /// thumbnail when `tiles_h * tiles_w > 1`).
    pub num_tiles: Vec<usize>,
}

/// Llama 4 image processor matching Hugging Face's `Llama4ImageProcessorFast`:
/// dynamic aspect-ratio tile grid selection, resize + crop into `tile_size²`
/// tiles, optional global thumbnail for multi-tile images, and normalization.
#[derive(Debug, Clone)]
pub struct Llama4ImageProcessor {
    config: Llama4ImageProcessorConfig,
    /// Cached `(canvas_height, canvas_width)` resolutions for `1..=max_patches`.
    resolutions: Vec<(u32, u32)>,
}

impl Llama4ImageProcessor {
    /// Create a new Llama 4 image processor, validating tile geometry.
    pub fn new(config: Llama4ImageProcessorConfig) -> Result<Self, Exception> {
        if config.tile_size == 0 || config.max_patches == 0 {
            return Err(Exception::custom(
                "tile_size and max_patches must be non-zero",
            ));
        }
        let resolutions = Self::find_supported_resolutions(config.max_patches, config.tile_size);
        Ok(Self {
            config,
            resolutions,
        })
    }

    /// Borrow the processor configuration.
    pub fn config(&self) -> &Llama4ImageProcessorConfig {
        &self.config
    }

    /// Supported `(height, width)` canvas resolutions for `max_patches` and
    /// `tile_size`, mirroring `find_supported_resolutions`.
    pub fn find_supported_resolutions(max_patches: usize, tile_size: u32) -> Vec<(u32, u32)> {
        let mut resolutions = Vec::new();
        for num_tiles in 1..=max_patches {
            for tiles_h in 1..=num_tiles {
                if num_tiles % tiles_h == 0 {
                    let tiles_w = num_tiles / tiles_h;
                    resolutions.push((tiles_h as u32 * tile_size, tiles_w as u32 * tile_size));
                }
            }
        }
        resolutions
    }

    /// Cached `(height, width)` resolutions supported by this processor.
    pub fn supported_resolutions(&self) -> &[(u32, u32)] {
        &self.resolutions
    }

    /// Select the best `(canvas_height, canvas_width)` resolution for an image
    /// of `(height, width)`, mirroring `get_best_fit`.
    pub fn get_best_fit(&self, height: u32, width: u32) -> Result<(u32, u32), Exception> {
        if height == 0 || width == 0 {
            return Err(Exception::custom("cannot preprocess a zero-sized image"));
        }
        let orig_h = height as f64;
        let orig_w = width as f64;

        let score = |&(th, tw): &(u32, u32)| {
            let scale_h = th as f64 / orig_h;
            let scale_w = tw as f64 / orig_w;
            let ratio = scale_h.min(scale_w);
            let fits_without_downscale = scale_h >= 1.0 && scale_w >= 1.0;
            let area = (th as u64) * (tw as u64);
            (ratio, fits_without_downscale, area)
        };

        if self.config.resize_to_max_canvas {
            return self
                .resolutions
                .iter()
                .copied()
                .max_by(|a, b| {
                    let (ra, _, aa) = score(a);
                    let (rb, _, ab) = score(b);
                    ra.total_cmp(&rb).then_with(|| ab.cmp(&aa))
                })
                .ok_or_else(|| Exception::custom("no supported resolutions available"));
        }

        let any_upscale = self.resolutions.iter().any(|r| score(r).1);
        let best = if any_upscale {
            // Prefer the smallest upscale canvas that holds the whole image;
            // break ties by smallest area.
            self.resolutions
                .iter()
                .copied()
                .filter(|r| score(r).1)
                .min_by(|a, b| {
                    let (ra, _, aa) = score(a);
                    let (rb, _, ab) = score(b);
                    ra.total_cmp(&rb).then_with(|| aa.cmp(&ab))
                })
        } else {
            // Image exceeds all canvases: pick the largest downscale factor
            // (least downscaling), breaking ties by smallest area.
            self.resolutions.iter().copied().max_by(|a, b| {
                let (ra, _, aa) = score(a);
                let (rb, _, ab) = score(b);
                ra.total_cmp(&rb).then_with(|| ab.cmp(&aa))
            })
        };

        best.ok_or_else(|| Exception::custom("no supported resolutions available"))
    }

    /// Optimal `(tiles_h, tiles_w)` grid for an image of `(height, width)`.
    pub fn optimal_tiling(&self, height: u32, width: u32) -> Result<(usize, usize), Exception> {
        let (target_h, target_w) = self.get_best_fit(height, width)?;
        let tile = self.config.tile_size;
        Ok(((target_h / tile) as usize, (target_w / tile) as usize))
    }

    fn normalizer(&self) -> PixelNormalizer {
        PixelNormalizer::new(
            self.config.do_rescale,
            self.config.rescale_factor,
            self.config.do_normalize,
            self.config.image_mean,
            self.config.image_std,
        )
    }

    /// Append one NCHW `[3, tile, tile]` normalized tile cropped from `img`
    /// starting at `(offset_y, offset_x)`.
    fn push_tile(
        img: &RgbImage,
        offset_y: usize,
        offset_x: usize,
        tile: usize,
        normalizer: PixelNormalizer,
        out: &mut Vec<f32>,
    ) {
        let width = img.width() as usize;
        let raw = img.as_raw();
        for ch in 0..3 {
            for r in 0..tile {
                let row_base = (offset_y + r) * width * 3 + offset_x * 3;
                for c in 0..tile {
                    out.push(normalizer.apply(raw[row_base + c * 3 + ch], ch));
                }
            }
        }
    }

    /// Preprocess a single image into a [`Llama4ImageBatch`].
    pub fn process_image(&self, img: &DynamicImage) -> Result<Llama4ImageBatch, Exception> {
        self.preprocess(std::slice::from_ref(img))
    }

    /// Preprocess a batch of images into concatenated `[total_tiles, 3, tile, tile]`
    /// NCHW tiles, appending a global thumbnail tile after each multi-tile image.
    pub fn preprocess(&self, images: &[DynamicImage]) -> Result<Llama4ImageBatch, Exception> {
        if images.is_empty() {
            return Err(Exception::custom("Empty image batch"));
        }
        let tile_u32 = self.config.tile_size;
        let tile = tile_u32 as usize;
        let normalizer = self.normalizer();

        let mut pixels = Vec::new();
        let mut aspect_ratios = Vec::with_capacity(images.len());
        let mut num_tiles = Vec::with_capacity(images.len());
        let mut total_tiles = 0usize;

        for img in images {
            let rgb = img.to_rgb8();
            let (tiles_h, tiles_w) = self.optimal_tiling(rgb.height(), rgb.width())?;
            let canvas_h = tiles_h as u32 * tile_u32;
            let canvas_w = tiles_w as u32 * tile_u32;
            let resized = if rgb.width() == canvas_w && rgb.height() == canvas_h {
                rgb.clone()
            } else {
                pillow_resample::resize_rgb8(&rgb, canvas_w, canvas_h, self.config.resample)
            };

            let local_tiles = tiles_h * tiles_w;
            let include_global = local_tiles > 1;
            let emitted = local_tiles + usize::from(include_global);
            pixels.reserve(emitted * 3 * tile * tile);

            for tr in 0..tiles_h {
                for tc in 0..tiles_w {
                    Self::push_tile(
                        &resized,
                        tr * tile,
                        tc * tile,
                        tile,
                        normalizer,
                        &mut pixels,
                    );
                }
            }
            if include_global {
                let thumb = if rgb.width() == tile_u32 && rgb.height() == tile_u32 {
                    rgb
                } else {
                    pillow_resample::resize_rgb8(&rgb, tile_u32, tile_u32, self.config.resample)
                };
                Self::push_tile(&thumb, 0, 0, tile, normalizer, &mut pixels);
            }

            aspect_ratios.push((tiles_h, tiles_w));
            num_tiles.push(emitted);
            total_tiles += emitted;
        }

        let tile_i32 = tile_u32 as i32;
        Ok(Llama4ImageBatch {
            pixel_values: Array::from_f32_slice(
                &pixels,
                &[total_tiles as i32, 3, tile_i32, tile_i32],
            ),
            aspect_ratios,
            num_tiles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The masks transformers 5.19's `get_cross_attention_token_mask` +
    /// `convert_sparse_cross_attention_mask_to_dense` give for one image, two
    /// images with text between them, and two consecutive images.
    #[test]
    fn mllama_cross_attention_mask_matches_the_reference() {
        const I: u32 = 9;
        let rows = |mask: Vec<f32>, images: usize| -> Vec<Vec<Vec<u8>>> {
            mask.chunks(images * 4)
                .map(|row| {
                    row.chunks(4)
                        .map(|t| t.iter().map(|&v| v as u8).collect())
                        .collect()
                })
                .collect()
        };
        let one = mllama_cross_attention_mask(&[1, I, 2, 3], I, &[2], 4).unwrap();
        assert_eq!(
            rows(one, 1),
            [
                vec![vec![0, 0, 0, 0]],
                vec![vec![1, 1, 0, 0]],
                vec![vec![1, 1, 0, 0]],
                vec![vec![1, 1, 0, 0]],
            ]
        );
        let two = mllama_cross_attention_mask(&[I, 5, I, 6, 7], I, &[1, 3], 4).unwrap();
        let (a, b) = (vec![1, 0, 0, 0], vec![1, 1, 1, 0]);
        let z = vec![0, 0, 0, 0];
        assert_eq!(
            rows(two, 2),
            [
                vec![a.clone(), z.clone()],
                vec![a, z.clone()],
                vec![z.clone(), b.clone()],
                vec![z.clone(), b.clone()],
                vec![z, b],
            ]
        );
        let run = mllama_cross_attention_mask(&[5, I, I, 6], I, &[4, 2], 4).unwrap();
        let (all, half, z) = (vec![1, 1, 1, 1], vec![1, 1, 0, 0], vec![0, 0, 0, 0]);
        assert_eq!(
            rows(run, 2),
            [
                vec![z.clone(), z.clone()],
                vec![all.clone(), z],
                vec![all.clone(), half.clone()],
                vec![all, half],
            ]
        );
        assert!(mllama_cross_attention_mask(&[I, I], I, &[1], 4).is_err());
    }

    #[test]
    fn test_normalization_values() {
        let config = FixedSizeImageProcessorConfig::default();

        // CLIP stats should be correct
        assert!((config.mean[0] - 0.48145466).abs() < 1e-6);
        assert!((config.std[0] - 0.26862954).abs() < 1e-6);
    }

    #[test]
    fn test_siglip_processor() {
        let processor = SiglipImageProcessor::new((384, 384));

        // SigLIP uses 0.5 mean/std
        let config = processor.inner.config();
        assert_eq!(config.mean, [0.5, 0.5, 0.5]);
        assert_eq!(config.std, [0.5, 0.5, 0.5]);
        // ...and bicubic resampling, where Llama 3.2 Vision ships bilinear.
        assert_eq!(config.resample, ResampleFilter::Bicubic);
        assert_eq!(
            FixedSizeImageProcessorConfig::default().resample,
            ResampleFilter::Bilinear
        );
    }

    #[test]
    fn test_synthetic_image_processing() {
        let config = FixedSizeImageProcessorConfig {
            size: (4, 4), // Small for testing
            ..Default::default()
        };
        let processor = FixedSizeImageProcessor::new(config);

        // Create a simple synthetic image
        let img_buf = image::RgbImage::from_fn(4, 4, |_x, _y| image::Rgb([128u8, 64, 192]));
        let img = DynamicImage::ImageRgb8(img_buf);

        let mut result = processor.process_image(&img).unwrap();
        result.eval();

        // Check shape: [1, 3, 4, 4]
        assert_eq!(result.shape(), &[1, 3, 4, 4]);

        // Check normalization was applied (values should not be 0-255)
        let n = result.shape().iter().product::<i32>() as usize;
        let vals: Vec<f32> = result.to_f32_vec(n).unwrap();

        // With CLIP normalization, 128 in red channel becomes:
        // (128/255 - 0.48145466) / 0.26862954 ≈ 0.082
        let expected_r = (128.0 / 255.0 - 0.48145466) / 0.26862954;
        assert!((vals[0] - expected_r).abs() < 0.01);
    }

    // ── Gemma 4 ─────────────────────────────────────────────────────────────

    fn gemma4_processor(config: Gemma4ImageProcessorConfig) -> Gemma4ImageProcessor {
        Gemma4ImageProcessor::new(config).expect("config is valid")
    }

    #[test]
    fn gemma4_rejects_untrained_soft_token_budget() {
        let config = Gemma4ImageProcessorConfig {
            max_soft_tokens: 300,
            ..Default::default()
        };
        assert!(Gemma4ImageProcessor::new(config).is_err());
        for budget in GEMMA4_SOFT_TOKEN_BUDGETS {
            let config = Gemma4ImageProcessorConfig {
                max_soft_tokens: budget,
                ..Default::default()
            };
            assert!(Gemma4ImageProcessor::new(config).is_ok(), "budget {budget}");
        }
    }

    #[test]
    fn gemma4_default_geometry_matches_checkpoints() {
        let processor = gemma4_processor(Gemma4ImageProcessorConfig::default());
        assert_eq!(processor.max_patches(), 2520); // 280 · 3²
        assert_eq!(processor.patch_dim(), 768); // 3 · 16²
    }

    /// Values produced by the reference `get_aspect_ratio_preserving_size` at
    /// `patch_size=16, max_soft_tokens=280, pooling_kernel_size=3`
    /// (`side_mult = 48`, budget 645120 px).
    #[test]
    fn gemma4_target_size_matches_reference_table() {
        let processor = gemma4_processor(Gemma4ImageProcessorConfig::default());
        let table = [
            ((896, 896), (768, 768)),
            ((1024, 768), (912, 672)),
            ((480, 640), (672, 912)),
            ((3000, 2000), (960, 624)),
            // Below the budget: the resize scales *up* to spend it.
            ((64, 64), (768, 768)),
            ((48, 48), (768, 768)),
            // Degenerate axis: the short side floors to 0, so it is pinned to
            // one pooling block and the long side is clamped to 280 · 48.
            ((4, 4000), (48, 13440)),
            ((4000, 4), (13440, 48)),
            ((12, 10000), (48, 13440)),
        ];
        for ((height, width), expected) in table {
            assert_eq!(
                processor.target_size(height, width).expect("resolves"),
                expected,
                "{height}x{width}"
            );
        }
        assert!(processor.target_size(0, 32).is_err());
    }

    /// The patch flattening, position ids and padding are exact bookkeeping, so
    /// they can be asserted by construction: each pixel is stamped with its own
    /// coordinates, and every output slot is checked against where it came from.
    #[test]
    fn gemma4_patch_layout_positions_and_padding() {
        // 12x24 with patch 4 / kernel 3 → a 3x6 patch grid = 18 of 630 patches,
        // so the padding tail is exercised too. `do_resize` off keeps the
        // resampler out of it.
        let config = Gemma4ImageProcessorConfig {
            patch_size: 4,
            max_soft_tokens: 70,
            pooling_kernel_size: 3,
            do_resize: false,
            ..Default::default()
        };
        let processor = gemma4_processor(config);
        let (height, width) = (12u32, 24u32);
        // Stamp each pixel with its coordinates: red = x, green = y, blue = a
        // mix, so a transposed or channel-swapped read cannot pass.
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([x as u8, y as u8, (x * 3 + y * 7) as u8])
        }));

        let batch = processor.preprocess(&[img]).expect("preprocess runs");
        assert_eq!(batch.num_soft_tokens_per_image, vec![2]); // 18 / 3²
        assert_eq!(batch.pixel_values.shape(), &[1, 630, 48]);
        assert_eq!(batch.image_position_ids.shape(), &[1, 630, 2]);

        let pixels = batch.pixel_values.clone();
        let mut pixels_eval = pixels;
        pixels_eval.eval();
        let pixels = pixels_eval.to_f32_vec(630 * 48).expect("materialises");
        let mut positions_eval = batch.image_position_ids.clone();
        positions_eval.eval();
        let positions = positions_eval.to_f32_vec(630 * 2).expect("materialises");

        let (rows, cols) = (3usize, 6usize);
        for patch_row in 0..rows {
            for patch_col in 0..cols {
                let p = patch_row * cols + patch_col;
                // `(x, y)` = `(column, row)`, not the other way round.
                assert_eq!(positions[p * 2], patch_col as f32, "patch {p} x");
                assert_eq!(positions[p * 2 + 1], patch_row as f32, "patch {p} y");
                for r in 0..4usize {
                    for c in 0..4usize {
                        let (x, y) = (patch_col * 4 + c, patch_row * 4 + r);
                        // Within a patch: row-major with the channel innermost.
                        let base = p * 48 + (r * 4 + c) * 3;
                        let expected = [x as f32, y as f32, ((x * 3 + y * 7) % 256) as f32];
                        for (ch, want) in expected.iter().enumerate() {
                            // `do_rescale` is on by default: [0, 255] → [0, 1].
                            let got = pixels[base + ch] * 255.0;
                            assert!(
                                (got - want).abs() < 1e-3,
                                "patch {p} ({r},{c}) ch{ch}: got {got}, want {want}"
                            );
                        }
                    }
                }
            }
        }
        // Padding: zeroed pixels, `(-1, -1)` positions.
        assert!(pixels[rows * cols * 48..].iter().all(|&v| v == 0.0));
        assert!(positions[rows * cols * 2..].iter().all(|&v| v == -1.0));
    }

    #[test]
    fn gemma4_unaligned_image_is_rejected_without_resize() {
        let config = Gemma4ImageProcessorConfig {
            patch_size: 4,
            max_soft_tokens: 70,
            pooling_kernel_size: 3,
            do_resize: false,
            ..Default::default()
        };
        let processor = gemma4_processor(config);
        // 10 is not a multiple of patch_size.
        let unaligned = DynamicImage::ImageRgb8(RgbImage::new(24, 10));
        assert!(processor.preprocess(&[unaligned]).is_err());
        // 4x4 patches, but the 1x1 patch grid is not divisible by the pooling
        // kernel, so the tower's pooling blocks would be partial.
        let unpooled = DynamicImage::ImageRgb8(RgbImage::new(4, 4));
        assert!(processor.preprocess(&[unpooled]).is_err());
    }

    /// The rescale/normalise chain must be staged exactly as the reference
    /// stages it: f64 rescale, narrow to f32, *then* `(x - mean) / std` in f32.
    /// Folding it into one affine is a ULP off, which is the whole distance
    /// between an atol-0 parity assertion and one carrying slack.
    #[test]
    fn pixel_normalizer_matches_reference_staging() {
        let mean = [0.1f32, 0.2, 0.3];
        let std = [0.5f32, 0.25, 0.125];
        let normalizer = PixelNormalizer::new(true, 1.0 / 255.0, true, mean, std);
        for raw in [0u8, 1, 37, 128, 200, 254, 255] {
            for ch in 0..3 {
                let staged = ((raw as f64 * (1.0 / 255.0)) as f32 - mean[ch]) / std[ch];
                assert_eq!(normalizer.apply(raw, ch), staged, "raw {raw} ch {ch}");
            }
        }
        // Padding enters as a zero *pixel*, so it inherits the normalisation.
        for ch in 0..3 {
            assert_eq!(normalizer.padding_value(ch), -mean[ch] / std[ch]);
        }

        // Gemma 4's shipped config: rescale only, identity mean/std.
        let plain = PixelNormalizer::new(true, 1.0 / 255.0, false, [0.0; 3], [1.0; 3]);
        assert_eq!(plain.apply(200, 0), (200.0f64 / 255.0) as f32);
        assert_eq!(plain.padding_value(2), 0.0);

        // Neither step: a straight widening.
        let raw_only = PixelNormalizer::new(false, 1.0 / 255.0, false, [0.0; 3], [1.0; 3]);
        assert_eq!(raw_only.apply(200, 1), 200.0);
    }

    #[test]
    fn gemma4_image_processor_loads_from_model_dir() {
        // 1. From processor_config.json ("image_processor" wrapper)
        let dir1 = tempfile::tempdir().unwrap();
        std::fs::write(
            dir1.path().join("processor_config.json"),
            serde_json::json!({
                "image_processor": {
                    "patch_size": 16,
                    "max_soft_tokens": 560,
                    "pooling_kernel_size": 3,
                    "do_normalize": false,
                    "rescale_factor": 1.0 / 255.0
                }
            })
            .to_string(),
        )
        .unwrap();
        let p1 = Gemma4ImageProcessor::from_model_dir(dir1.path()).unwrap();
        assert_eq!(p1.config().max_soft_tokens, 560);

        // 2. Fallback to config.json vision_config
        let dir2 = tempfile::tempdir().unwrap();
        std::fs::write(
            dir2.path().join("config.json"),
            serde_json::json!({
                "model_type": "gemma4",
                "vision_config": {
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                    "default_output_length": 140
                }
            })
            .to_string(),
        )
        .unwrap();
        let p2 = Gemma4ImageProcessor::from_model_dir(dir2.path()).unwrap();
        assert_eq!(p2.config().max_soft_tokens, 140);

        // 3. Empty directory -> default
        let dir3 = tempfile::tempdir().unwrap();
        let p3 = Gemma4ImageProcessor::from_model_dir(dir3.path()).unwrap();
        assert_eq!(p3.config().max_soft_tokens, 280);
    }

    #[test]
    fn gemma4_expand_placeholders_avoids_double_wrapping_and_checks_counts() {
        let expanded = expand_gemma4_image_placeholders(
            "before <|image|> after",
            &[3],
            "<|image>",
            "<|image|>",
            "<image|>",
        )
        .unwrap();
        assert_eq!(
            expanded,
            "before <|image><|image|><|image|><|image|><image|> after"
        );

        // Already flanked by boi/eoi delimiters must not double-wrap.
        let already = expand_gemma4_image_placeholders(
            "<|image><|image|><image|> hi <|image><|image|><image|>",
            &[2, 1],
            "<|image>",
            "<|image|>",
            "<image|>",
        )
        .unwrap();
        assert_eq!(
            already,
            "<|image><|image|><|image|><image|> hi <|image><|image|><image|>"
        );

        // Mismatch between placeholder occurrences and soft_token_counts fails.
        assert!(
            expand_gemma4_image_placeholders(
                "<|image|> <|image|>",
                &[4],
                "<|image>",
                "<|image|>",
                "<image|>"
            )
            .is_err()
        );
    }

    // ── Llama 4 ─────────────────────────────────────────────────────────────

    #[test]
    fn llama4_tile_grid_selection_for_square_wide_tall_and_small_images() {
        let processor = Llama4ImageProcessor::new(Llama4ImageProcessorConfig::default()).unwrap();
        assert_eq!(processor.config().tile_size, 336);
        assert_eq!(processor.config().max_patches, 16);

        // Small image fits inside a single 1x1 tile.
        assert_eq!(processor.optimal_tiling(200, 200).unwrap(), (1, 1));
        // Square image larger than 2x2 but fitting in 3x3.
        assert_eq!(processor.optimal_tiling(1000, 1000).unwrap(), (3, 3));
        // Huge square image exceeds all canvases -> max square 4x4.
        assert_eq!(processor.optimal_tiling(2000, 2000).unwrap(), (4, 4));
        // Wide image -> exact 2x4 match.
        assert_eq!(processor.optimal_tiling(672, 1344).unwrap(), (2, 4));
        // Tall image -> exact 4x2 match.
        assert_eq!(processor.optimal_tiling(1344, 672).unwrap(), (4, 2));
        // Extreme wide/tall images stay within max_patches = 16.
        assert_eq!(processor.optimal_tiling(336, 3000).unwrap(), (1, 9));
        assert_eq!(processor.optimal_tiling(3000, 336).unwrap(), (9, 1));
        assert!(processor.optimal_tiling(0, 336).is_err());
    }

    #[test]
    fn llama4_output_shapes_thumbnail_and_normalization() {
        let cfg = Llama4ImageProcessorConfig {
            tile_size: 4,
            max_patches: 4,
            ..Default::default()
        };
        let processor = Llama4ImageProcessor::new(cfg).unwrap();

        // Small 3x3 -> 1x1 grid (1 tile, no global thumbnail).
        let small =
            DynamicImage::ImageRgb8(RgbImage::from_fn(3, 3, |_, _| image::Rgb([128, 128, 128])));
        let small_batch = processor.process_image(&small).unwrap();
        assert_eq!(small_batch.aspect_ratios, vec![(1, 1)]);
        assert_eq!(small_batch.num_tiles, vec![1]);
        assert_eq!(small_batch.pixel_values.shape(), &[1, 3, 4, 4]);

        // Wide 4x8 -> exact 1x2 grid (2 local tiles + 1 global thumbnail = 3 tiles).
        let wide = DynamicImage::ImageRgb8(RgbImage::from_fn(8, 4, |x, _| {
            if x < 4 {
                image::Rgb([255, 0, 128])
            } else {
                image::Rgb([0, 255, 128])
            }
        }));
        let wide_batch = processor.process_image(&wide).unwrap();
        assert_eq!(wide_batch.aspect_ratios, vec![(1, 2)]);
        assert_eq!(wide_batch.num_tiles, vec![3]);
        assert_eq!(wide_batch.pixel_values.shape(), &[3, 3, 4, 4]);

        let mut pixels = wide_batch.pixel_values.clone();
        pixels.eval();
        let vals = pixels.to_f32_vec(3 * 3 * 4 * 4).unwrap();
        let tile_len = 3 * 4 * 4;
        // Tile 0 (left half): R=255 -> +1.0, G=0 -> -1.0.
        assert!((vals[0] - 1.0).abs() < 1e-5);
        assert!((vals[16] - (-1.0)).abs() < 1e-5);
        // Tile 1 (right half): R=0 -> -1.0, G=255 -> +1.0.
        assert!((vals[tile_len] - (-1.0)).abs() < 1e-5);
        assert!((vals[tile_len + 16] - 1.0).abs() < 1e-5);

        // Batch of both concatenates cleanly along tile dimension (1 + 3 = 4).
        let combined = processor.preprocess(&[small, wide]).unwrap();
        assert_eq!(combined.aspect_ratios, vec![(1, 1), (1, 2)]);
        assert_eq!(combined.num_tiles, vec![1, 3]);
        assert_eq!(combined.pixel_values.shape(), &[4, 3, 4, 4]);
    }
}
