//! Text-to-image (`POST /v1/images/generations`) and image editing (`POST /v1/images/edits`)
//! backed by FLUX.1 (`pmetal_image::FluxPipeline`).

use crate::error::{ServeError, ServeResult};
use crate::routes::AppState;
use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use image::{DynamicImage, ImageFormat, RgbImage};
use pmetal_image::{FluxGenerationOptions, FluxPipeline, QuantizationMode};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use serde::Deserialize;
use serde_json::json;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Image generation model interface driven by the route: [`FluxImageGenerator`]
/// or a mock implementation in tests.
pub trait ImageGenModel: 'static {
    /// Generate an RGB image from `prompt` and `options`.
    fn generate(
        &mut self,
        prompt: &str,
        options: &FluxGenerationOptions,
    ) -> pmetal_image::Result<RgbImage>;

    /// Edit `init_image` conditioned on `prompt`, `strength` in `(0, 1]`, and `options`.
    fn edit(
        &mut self,
        init_image: &DynamicImage,
        prompt: &str,
        strength: f32,
        options: &FluxGenerationOptions,
    ) -> pmetal_image::Result<RgbImage>;
}

/// FLUX.1 Diffusers / GGUF implementation of [`ImageGenModel`].
pub struct FluxImageGenerator {
    /// Warm loaded pipeline.
    pub pipeline: FluxPipeline,
}

impl ImageGenModel for FluxImageGenerator {
    fn generate(
        &mut self,
        prompt: &str,
        options: &FluxGenerationOptions,
    ) -> pmetal_image::Result<RgbImage> {
        self.pipeline.generate(prompt, options)
    }

    fn edit(
        &mut self,
        init_image: &DynamicImage,
        prompt: &str,
        strength: f32,
        options: &FluxGenerationOptions,
    ) -> pmetal_image::Result<RgbImage> {
        self.pipeline.img2img(init_image, prompt, strength, options)
    }
}

/// Warm image generation engine running on its own [`ModelThread`].
pub struct ImageGenEngine {
    model_id: String,
    created_at: i64,
    model: ModelThread<Box<dyn ImageGenModel>>,
}

enum ImageGenJob {
    Generate {
        prompt: String,
        options: FluxGenerationOptions,
        count: usize,
    },
    Edit {
        image_bytes: Vec<u8>,
        prompt: String,
        strength: f32,
        options: FluxGenerationOptions,
    },
}

impl ImageGenEngine {
    /// Spawn a model thread built by `load` and wait until ready.
    pub fn spawn(
        model_id: impl Into<String>,
        load: impl FnOnce() -> anyhow::Result<Box<dyn ImageGenModel>> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-image-gen", load).map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;
        Ok(Self {
            model_id: model_id.into(),
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load a FLUX.1 Diffusers or GGUF bundle from `model_dir`.
    pub fn load_flux(
        model_id: impl Into<String>,
        model_dir: PathBuf,
        quantize: QuantizationMode,
    ) -> anyhow::Result<Self> {
        Self::spawn(model_id, move || {
            let pipeline = FluxPipeline::from_dir(&model_dir, quantize, None, &[])
                .map_err(|e| anyhow::anyhow!("loading FLUX bundle {}: {e}", model_dir.display()))?;
            Ok(Box::new(FluxImageGenerator { pipeline }))
        })
    }

    /// Configured model id exposed on `/v1/models`.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Unix timestamp recorded when the engine loaded.
    pub fn created_at(&self) -> i64 {
        self.created_at
    }

    async fn run_job(&self, job: ImageGenJob) -> ServeResult<Vec<RgbImage>> {
        let (tx, mut rx) = mpsc::channel(1);
        self.model
            .submit(move |model| {
                let result = match job {
                    ImageGenJob::Generate {
                        prompt,
                        options,
                        count,
                    } => (0..count)
                        .map(|idx| {
                            let mut o = options.clone();
                            o.seed = o.seed.wrapping_add(idx as u64);
                            model
                                .generate(&prompt, &o)
                                .map_err(|e| ServeError::Internal(e.to_string()))
                        })
                        .collect::<Result<Vec<_>, _>>(),
                    ImageGenJob::Edit {
                        image_bytes,
                        prompt,
                        strength,
                        options,
                    } => match image::load_from_memory(&image_bytes) {
                        Ok(dyn_img) => model
                            .edit(&dyn_img, &prompt, strength, &options)
                            .map(|img| vec![img])
                            .map_err(|e| ServeError::Internal(e.to_string())),
                        Err(e) => Err(ServeError::invalid(
                            "image",
                            format!("Could not decode `image`: {e}"),
                        )),
                    },
                };
                let _ = tx.blocking_send(result);
            })
            .map_err(|_| ServeError::ModelNotLoaded)?;
        rx.recv().await.ok_or(ServeError::ModelNotLoaded)?
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageOutFormat {
    B64Json,
    Png,
    Jpeg,
    WebP,
}

impl ImageOutFormat {
    fn parse(raw: Option<&str>) -> ServeResult<Self> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("b64_json") => Ok(Self::B64Json),
            Some("png") => Ok(Self::Png),
            Some("jpeg" | "jpg") => Ok(Self::Jpeg),
            Some("webp") => Ok(Self::WebP),
            Some("url") => Err(ServeError::invalid(
                "response_format",
                "`response_format: \"url\"` is not served; request `b64_json`, `png`, `jpeg`, or `webp`.",
            )),
            Some(other) => Err(ServeError::invalid(
                "response_format",
                format!(
                    "Unsupported `response_format` '{other}'; expected b64_json, png, jpeg, or webp."
                ),
            )),
        }
    }

    fn encoding_format(self) -> ImageFormat {
        match self {
            Self::B64Json | Self::Png => ImageFormat::Png,
            Self::Jpeg => ImageFormat::Jpeg,
            Self::WebP => ImageFormat::WebP,
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::B64Json => "application/json",
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::WebP => "image/webp",
        }
    }
}

/// Request payload for `POST /v1/images/generations`.
#[derive(Deserialize)]
pub struct GenerateJsonBody {
    #[serde(default)]
    model: String,
    prompt: String,
    #[serde(default = "default_one")]
    n: usize,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    steps: Option<usize>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

#[derive(Deserialize)]
struct EditJsonBody {
    #[serde(default)]
    model: String,
    prompt: String,
    image: String,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    strength: Option<f32>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    steps: Option<usize>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

fn default_one() -> usize {
    1
}

fn parse_size(size: Option<&str>, default_w: u32, default_h: u32) -> ServeResult<(u32, u32)> {
    let Some(raw) = size.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((default_w, default_h));
    };
    let (ws, hs) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .ok_or_else(|| {
            ServeError::invalid(
                "size",
                format!("Invalid `size` '{raw}'; expected WxH (e.g. 1024x1024)."),
            )
        })?;
    let w: u32 = ws
        .trim()
        .parse()
        .map_err(|_| ServeError::invalid("size", format!("Invalid width in `size` '{raw}'.")))?;
    let h: u32 = hs
        .trim()
        .parse()
        .map_err(|_| ServeError::invalid("size", format!("Invalid height in `size` '{raw}'.")))?;
    if w == 0 || h == 0 || !w.is_multiple_of(16) || !h.is_multiple_of(16) {
        return Err(ServeError::invalid(
            "size",
            format!("Image dimensions ({w}x{h}) must be positive multiples of 16."),
        ));
    }
    Ok((w, h))
}

fn decode_b64_image(raw: &str) -> ServeResult<Vec<u8>> {
    let payload = raw
        .trim()
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
        .map(|(_, b64)| b64)
        .unwrap_or_else(|| raw.trim());
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| ServeError::invalid("image", format!("Invalid base64 `image`: {e}")))
}

fn encode_rgb(img: &RgbImage, fmt: ImageFormat) -> ServeResult<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut buf, fmt)
        .map_err(|e| ServeError::Internal(format!("encoding generated image: {e}")))?;
    Ok(buf.into_inner())
}

fn build_image_response(images: &[RgbImage], out_fmt: ImageOutFormat) -> ServeResult<Response> {
    let img_fmt = out_fmt.encoding_format();
    if out_fmt == ImageOutFormat::B64Json {
        let mut items = Vec::with_capacity(images.len());
        for img in images {
            let bytes = encode_rgb(img, img_fmt)?;
            items.push(json!({
                "b64_json": base64::engine::general_purpose::STANDARD.encode(&bytes)
            }));
        }
        return Ok(axum::Json(json!({
            "created": chrono::Utc::now().timestamp(),
            "data": items,
        }))
        .into_response());
    }
    let bytes = encode_rgb(&images[0], img_fmt)?;
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(out_fmt.content_type()),
    );
    Ok(resp)
}

/// `POST /v1/images/generations`
pub async fn generations(
    State(state): State<Arc<AppState>>,
    axum::Json(body): axum::Json<GenerateJsonBody>,
) -> ServeResult<Response> {
    if body.prompt.trim().is_empty() {
        return Err(ServeError::invalid("prompt", "`prompt` must not be empty."));
    }
    if !(1..=4).contains(&body.n) {
        return Err(ServeError::invalid("n", "`n` must be between 1 and 4."));
    }
    let out_fmt = ImageOutFormat::parse(body.response_format.as_deref())?;
    let (width, height) = parse_size(body.size.as_deref(), 1024, 1024)?;
    let engine = state.image_gen_model(&body.model)?;
    let _permit = state.try_acquire_request_permit()?;

    let mut opts = FluxGenerationOptions {
        width,
        height,
        ..FluxGenerationOptions::default()
    };
    if let Some(steps) = body.steps {
        if steps == 0 || steps > 200 {
            return Err(ServeError::invalid(
                "steps",
                "`steps` must be between 1 and 200.",
            ));
        }
        opts.num_inference_steps = steps;
    }
    if let Some(gs) = body.guidance_scale {
        opts.guidance_scale = gs;
    }
    if let Some(seed) = body.seed {
        opts.seed = seed;
    }

    let images = engine
        .run_job(ImageGenJob::Generate {
            prompt: body.prompt,
            options: opts,
            count: body.n,
        })
        .await?;
    build_image_response(&images, out_fmt)
}

/// `POST /v1/images/edits` (accepts `multipart/form-data` or `application/json`).
pub async fn edits(State(state): State<Arc<AppState>>, request: Request) -> ServeResult<Response> {
    let ct = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (model, prompt, image_bytes, size, strength, response_format, steps, guidance_scale, seed) =
        if ct.starts_with("multipart/form-data") {
            let mut mp = Multipart::from_request(request, &state)
                .await
                .map_err(|e| ServeError::BadRequest(format!("Invalid multipart body: {e}")))?;
            let mut model = String::new();
            let mut prompt = None;
            let mut image_bytes = None;
            let mut size = None;
            let mut strength = None;
            let mut response_format = None;
            let mut steps = None;
            let mut guidance_scale = None;
            let mut seed = None;

            while let Some(field) = mp
                .next_field()
                .await
                .map_err(|e| ServeError::BadRequest(format!("Malformed multipart field: {e}")))?
            {
                let name = field.name().unwrap_or("").to_owned();
                if name == "image" || name == "file" {
                    let bytes: Bytes = field.bytes().await.map_err(|e| {
                        ServeError::invalid("image", format!("Reading `image` upload: {e}"))
                    })?;
                    if bytes.len() > crate::image_upscale::MAX_IMAGE_UPLOAD_BYTES {
                        return Err(ServeError::PayloadTooLarge);
                    }
                    image_bytes = Some(bytes.to_vec());
                } else {
                    let txt = field.text().await.map_err(|e| {
                        ServeError::invalid(name.clone(), format!("Reading `{name}`: {e}"))
                    })?;
                    match name.as_str() {
                        "model" => model = txt,
                        "prompt" => prompt = Some(txt),
                        "size" => size = Some(txt),
                        "strength" => {
                            strength = Some(txt.parse::<f32>().map_err(|_| {
                                ServeError::invalid("strength", "`strength` must be a float.")
                            })?);
                        }
                        "response_format" => response_format = Some(txt),
                        "steps" => {
                            steps = Some(txt.parse::<usize>().map_err(|_| {
                                ServeError::invalid("steps", "`steps` must be an integer.")
                            })?);
                        }
                        "guidance_scale" => {
                            guidance_scale = Some(txt.parse::<f32>().map_err(|_| {
                                ServeError::invalid(
                                    "guidance_scale",
                                    "`guidance_scale` must be a float.",
                                )
                            })?);
                        }
                        "seed" => {
                            seed = Some(txt.parse::<u64>().map_err(|_| {
                                ServeError::invalid("seed", "`seed` must be an integer.")
                            })?);
                        }
                        _ => {}
                    }
                }
            }
            let prompt = prompt.ok_or_else(|| {
                ServeError::invalid("prompt", "Multipart request missing `prompt`.")
            })?;
            let image_bytes = image_bytes.ok_or_else(|| {
                ServeError::invalid("image", "Multipart request missing `image`.")
            })?;
            (
                model,
                prompt,
                image_bytes,
                size,
                strength,
                response_format,
                steps,
                guidance_scale,
                seed,
            )
        } else {
            let axum::Json(body) = axum::Json::<EditJsonBody>::from_request(request, &state)
                .await
                .map_err(|e| ServeError::BadRequest(format!("Invalid JSON body: {e}")))?;
            let bytes = decode_b64_image(&body.image)?;
            (
                body.model,
                body.prompt,
                bytes,
                body.size,
                body.strength,
                body.response_format,
                body.steps,
                body.guidance_scale,
                body.seed,
            )
        };

    if prompt.trim().is_empty() {
        return Err(ServeError::invalid("prompt", "`prompt` must not be empty."));
    }
    let strength = strength.unwrap_or(0.65);
    if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
        return Err(ServeError::invalid(
            "strength",
            "`strength` must lie in (0, 1].",
        ));
    }
    let out_fmt = ImageOutFormat::parse(response_format.as_deref())?;
    let (width, height) = parse_size(size.as_deref(), 1024, 1024)?;
    let engine = state.image_gen_model(&model)?;
    let _permit = state.try_acquire_request_permit()?;

    let mut opts = FluxGenerationOptions {
        width,
        height,
        ..FluxGenerationOptions::default()
    };
    if let Some(s) = steps {
        opts.num_inference_steps = s;
    }
    if let Some(gs) = guidance_scale {
        opts.guidance_scale = gs;
    }
    if let Some(sd) = seed {
        opts.seed = sd;
    }

    let images = engine
        .run_job(ImageGenJob::Edit {
            image_bytes,
            prompt,
            strength,
            options: opts,
        })
        .await?;
    build_image_response(&images, out_fmt)
}
