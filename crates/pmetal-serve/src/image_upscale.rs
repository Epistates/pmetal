//! Image super-resolution: `POST /v1/images/upscale`.
//!
//! Keeps the loaded [`KandinskyImageSrPipeline`] warm on its own thread (see
//! [`ModelThread`]), accepting either `multipart/form-data` (`file` / `image`)
//! or `application/json` (`image` as base64 or `data:image/...;base64,...`).
//! Supports binary image responses (`png`, `jpeg`, `webp`), JSON (`b64_json`),
//! and Server-Sent Events (`stream: true`) reporting per-tile progress.

use crate::error::{ServeError, ServeResult};
use crate::routes::AppState;
use axum::body::{Body, Bytes};
use axum::extract::multipart::{Field, MultipartRejection};
use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::{HeaderValue, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use futures::stream::{self, StreamExt};
use image::ImageFormat;
use pmetal_image::{
    BitDepth, ColorFix, KandinskyImageSrPipeline, QuantizationMode, TileProgress, UpscaleOptions,
    UpscaleReport,
};
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use serde::Deserialize;
use serde_json::json;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Maximum raw image upload accepted (32 MiB).
pub const MAX_IMAGE_UPLOAD_BYTES: usize = 32 * 1024 * 1024;

/// Image super-resolution model interface driven by the route: [`KandinskyUpscaler`]
/// or a mock implementation in tests.
pub trait ImageUpscaler: 'static {
    /// Super-resolve `input_bytes`, invoking `on_tile` after each tile finishes.
    fn upscale(
        &mut self,
        input_bytes: &[u8],
        format: ImageFormat,
        options: &UpscaleOptions,
        on_tile: &mut dyn FnMut(TileProgress),
    ) -> pmetal_image::Result<(Vec<u8>, UpscaleReport)>;
}

/// Kandinsky ImageSR 2.0 implementation of [`ImageUpscaler`].
pub struct KandinskyUpscaler {
    /// Warm loaded pipeline.
    pub pipeline: KandinskyImageSrPipeline,
}

impl ImageUpscaler for KandinskyUpscaler {
    fn upscale(
        &mut self,
        input_bytes: &[u8],
        format: ImageFormat,
        options: &UpscaleOptions,
        on_tile: &mut dyn FnMut(TileProgress),
    ) -> pmetal_image::Result<(Vec<u8>, UpscaleReport)> {
        self.pipeline
            .upscale_bytes(input_bytes, format, options, Some(on_tile))
    }
}

/// A warm image super-resolution model running on its own thread.
pub struct ImageUpscaleEngine {
    model_id: String,
    created_at: i64,
    model: ModelThread<Box<dyn ImageUpscaler>>,
}

struct ImageJob {
    input_bytes: Vec<u8>,
    format: ImageFormat,
    options: UpscaleOptions,
}

enum EngineEvent {
    Progress(TileProgress),
    Complete(Result<(Vec<u8>, UpscaleReport), ServeError>),
}

impl ImageUpscaleEngine {
    /// Spawn a model thread built by `load` and wait until it is ready.
    pub fn spawn(
        model_id: impl Into<String>,
        load: impl FnOnce() -> anyhow::Result<Box<dyn ImageUpscaler>> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-image-upscale", load).map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;
        Ok(Self {
            model_id: model_id.into(),
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load a Kandinsky ImageSR 2.0 bundle from `path` with `quantize`.
    pub fn load_kandinsky(
        model_id: impl Into<String>,
        path: PathBuf,
        quantize: QuantizationMode,
    ) -> anyhow::Result<Self> {
        Self::spawn(model_id, move || {
            let pipeline = KandinskyImageSrPipeline::from_dir(&path, quantize)?;
            Ok(Box::new(KandinskyUpscaler { pipeline }) as Box<dyn ImageUpscaler>)
        })
    }

    /// The id requests name this model by.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Unix timestamp (seconds) when the model finished loading.
    pub fn created_at(&self) -> i64 {
        self.created_at
    }

    fn submit(&self, job: ImageJob) -> mpsc::Receiver<EngineEvent> {
        let (tx, rx) = mpsc::channel(64);
        let prog_tx = tx.clone();
        let done_tx = tx;

        let submit_res = self.model.submit(move |model| {
            let mut on_tile = |p: TileProgress| {
                let _ = prog_tx.blocking_send(EngineEvent::Progress(p));
            };
            let res = model
                .upscale(&job.input_bytes, job.format, &job.options, &mut on_tile)
                .map_err(|e| match e {
                    pmetal_image::ImageError::InvalidInput(msg) => ServeError::BadRequest(msg),
                    other => ServeError::Internal(other.to_string()),
                });
            let _ = done_tx.blocking_send(EngineEvent::Complete(res));
        });

        if submit_res.is_err() {
            // Best-effort error send if thread shut down.
            let (err_tx, err_rx) = mpsc::channel(1);
            let _ = err_tx.try_send(EngineEvent::Complete(Err(ServeError::ModelNotLoaded)));
            return err_rx;
        }
        rx
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseFormat {
    Png,
    Jpeg,
    WebP,
    B64Json,
}

impl ResponseFormat {
    fn parse(raw: Option<&str>) -> ServeResult<Self> {
        match raw.unwrap_or("png").trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "jpg" | "jpeg" => Ok(Self::Jpeg),
            "webp" => Ok(Self::WebP),
            "b64_json" => Ok(Self::B64Json),
            other => Err(ServeError::invalid(
                "response_format",
                format!(
                    "unsupported response_format '{other}' (expected png, jpeg, webp, or b64_json)"
                ),
            )),
        }
    }

    fn image_format(self) -> ImageFormat {
        match self {
            Self::Png | Self::B64Json => ImageFormat::Png,
            Self::Jpeg => ImageFormat::Jpeg,
            Self::WebP => ImageFormat::WebP,
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::WebP => "image/webp",
            Self::B64Json => "application/json",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Png | Self::B64Json => "png",
            Self::Jpeg => "jpeg",
            Self::WebP => "webp",
        }
    }
}

#[derive(Deserialize)]
struct JsonUpscaleRequest {
    image: String,
    model: Option<String>,
    upscale_factor: Option<u32>,
    recursive: Option<u32>,
    creativity: Option<u8>,
    one_step_t: Option<f32>,
    overlap: Option<f32>,
    color_fix: Option<String>,
    bit_depth: Option<u8>,
    quality: Option<u8>,
    target_width: Option<u32>,
    target_height: Option<u32>,
    staged: Option<bool>,
    vae_tiling: Option<bool>,
    response_format: Option<String>,
    stream: Option<bool>,
}

#[derive(Default)]
struct ParsedRequest {
    image_bytes: Vec<u8>,
    model: Option<String>,
    options: UpscaleOptions,
    response_format: Option<ResponseFormat>,
    stream: bool,
}

fn decode_base64_image(raw: &str) -> ServeResult<Vec<u8>> {
    let payload = if let Some((_, rest)) = raw.strip_prefix("data:").and_then(|s| s.split_once(','))
    {
        rest
    } else {
        raw.trim()
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| ServeError::invalid("image", format!("invalid base64 image: {e}")))?;
    if bytes.len() > MAX_IMAGE_UPLOAD_BYTES {
        return Err(ServeError::PayloadTooLarge);
    }
    Ok(bytes)
}

async fn field_text(field: Field<'_>) -> ServeResult<String> {
    let name = field.name().unwrap_or_default().to_owned();
    field
        .text()
        .await
        .map_err(|e| ServeError::invalid(name, format!("unreadable field: {e}")))
}

async fn parse_multipart_request(mut multipart: Multipart) -> ServeResult<ParsedRequest> {
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut model = None;
    let mut options = UpscaleOptions::default();
    let mut response_format = None;
    let mut stream = false;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ServeError::BadRequest(format!("invalid multipart body: {}", e.body_text())))?
    {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "file" | "image" => {
                let bytes = field.bytes().await.map_err(|e| {
                    ServeError::invalid(name, format!("unreadable image upload: {}", e.body_text()))
                })?;
                if bytes.len() > MAX_IMAGE_UPLOAD_BYTES {
                    return Err(ServeError::PayloadTooLarge);
                }
                image_bytes = Some(bytes.to_vec());
            }
            "model" => model = Some(field_text(field).await?),
            "upscale_factor" => {
                let v = field_text(field).await?;
                options.upscale_factor = v.trim().parse::<u32>().map_err(|_| {
                    ServeError::invalid("upscale_factor", "expected integer 1, 2, or 4")
                })?;
            }
            "recursive" => {
                let v = field_text(field).await?;
                let passes = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| ServeError::invalid("recursive", "expected integer 1..=16"))?;
                if !(1..=16).contains(&passes) {
                    return Err(ServeError::invalid(
                        "recursive",
                        "expected integer in 1..=16",
                    ));
                }
                options.recursive_passes = passes;
            }
            "creativity" => {
                let v = field_text(field).await?;
                options.creativity =
                    Some(v.trim().parse::<u8>().map_err(|_| {
                        ServeError::invalid("creativity", "expected integer 0..=8")
                    })?);
            }
            "one_step_t" => {
                let v = field_text(field).await?;
                options.one_step_t =
                    Some(v.trim().parse::<f32>().map_err(|_| {
                        ServeError::invalid("one_step_t", "expected float in (0, 1)")
                    })?);
            }
            "overlap" => {
                let v = field_text(field).await?;
                options.overlap = Some(
                    v.trim()
                        .parse::<f32>()
                        .map_err(|_| ServeError::invalid("overlap", "expected float in [0, 1)"))?,
                );
            }
            "color_fix" => {
                let v = field_text(field).await?;
                options.color_fix = v
                    .trim()
                    .parse::<ColorFix>()
                    .map_err(|e| ServeError::invalid("color_fix", e))?;
            }
            "bit_depth" => {
                let v = field_text(field).await?;
                let bits = v
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| ServeError::invalid("bit_depth", "expected 8 or 16"))?;
                options.bit_depth = BitDepth::from_u8(bits)
                    .map_err(|e| ServeError::invalid("bit_depth", e.to_string()))?;
            }
            "quality" => {
                let v = field_text(field).await?;
                options.quality = v
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| ServeError::invalid("quality", "expected integer 1..=100"))?;
            }
            "target_width" => {
                let v = field_text(field).await?;
                options.target_width = Some(v.trim().parse::<u32>().map_err(|_| {
                    ServeError::invalid("target_width", "expected positive integer")
                })?);
            }
            "target_height" => {
                let v = field_text(field).await?;
                options.target_height = Some(v.trim().parse::<u32>().map_err(|_| {
                    ServeError::invalid("target_height", "expected positive integer")
                })?);
            }
            "staged" => {
                let v = field_text(field).await?;
                options.staged = matches!(v.trim(), "true" | "1" | "yes");
            }
            "vae_tiling" => {
                let v = field_text(field).await?;
                options.vae_tiling = matches!(v.trim(), "true" | "1" | "yes");
            }
            "response_format" => {
                let v = field_text(field).await?;
                response_format = Some(ResponseFormat::parse(Some(&v))?);
            }
            "stream" => {
                let v = field_text(field).await?;
                stream = matches!(v.trim(), "true" | "1" | "yes");
            }
            _ => {}
        }
    }

    let bytes = image_bytes.ok_or_else(|| {
        ServeError::invalid(
            "file",
            "multipart request must contain a `file` or `image` field",
        )
    })?;

    Ok(ParsedRequest {
        image_bytes: bytes,
        model,
        options,
        response_format,
        stream,
    })
}

/// `POST /v1/images/upscale`
pub async fn upscale(State(state): State<Arc<AppState>>, req: Request) -> ServeResult<Response> {
    let permit = state.try_acquire_request_permit()?;

    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let parsed = if content_type.starts_with("multipart/form-data") {
        let multipart = Multipart::from_request(req, &state)
            .await
            .map_err(|e: MultipartRejection| ServeError::BadRequest(e.body_text()))?;
        parse_multipart_request(multipart).await?
    } else {
        let body = Bytes::from_request(req, &state)
            .await
            .map_err(|e| ServeError::BadRequest(format!("unreadable request body: {e}")))?;
        let jr: JsonUpscaleRequest = serde_json::from_slice(&body)
            .map_err(|e| ServeError::BadRequest(format!("invalid JSON body: {e}")))?;
        let mut options = UpscaleOptions::default();
        if let Some(f) = jr.upscale_factor {
            options.upscale_factor = f;
        }
        if let Some(r) = jr.recursive {
            if !(1..=16).contains(&r) {
                return Err(ServeError::invalid(
                    "recursive",
                    "expected integer in 1..=16",
                ));
            }
            options.recursive_passes = r as usize;
        }
        options.creativity = jr.creativity;
        options.one_step_t = jr.one_step_t;
        options.overlap = jr.overlap;
        if let Some(cf) = jr.color_fix.as_deref() {
            options.color_fix = cf
                .parse::<ColorFix>()
                .map_err(|e| ServeError::invalid("color_fix", e))?;
        }
        if let Some(bd) = jr.bit_depth {
            options.bit_depth = BitDepth::from_u8(bd)
                .map_err(|e| ServeError::invalid("bit_depth", e.to_string()))?;
        }
        if let Some(q) = jr.quality {
            options.quality = q;
        }
        options.target_width = jr.target_width;
        options.target_height = jr.target_height;
        if let Some(s) = jr.staged {
            options.staged = s;
        }
        if let Some(vt) = jr.vae_tiling {
            options.vae_tiling = vt;
        }
        ParsedRequest {
            image_bytes: decode_base64_image(&jr.image)?,
            model: jr.model,
            options,
            response_format: jr
                .response_format
                .as_deref()
                .map(|rf| ResponseFormat::parse(Some(rf)))
                .transpose()?,
            stream: jr.stream.unwrap_or(false),
        }
    };

    if parsed.options.creativity.is_some() && parsed.options.one_step_t.is_some() {
        return Err(ServeError::invalid(
            "creativity",
            "`creativity` and `one_step_t` are mutually exclusive",
        ));
    }

    let engine = match parsed.model.as_deref() {
        Some(requested) => Arc::clone(state.image_upscale_model(requested)?),
        None => {
            let slot = state.image_upscale.as_ref().ok_or_else(|| {
                ServeError::NotServed("This server serves no image upscale model.".into())
            })?;
            Arc::clone(slot.get()?)
        }
    };

    let format = parsed.response_format.unwrap_or(ResponseFormat::Png);
    let img_fmt = format.image_format();
    let mut rx = engine.submit(ImageJob {
        input_bytes: parsed.image_bytes,
        format: img_fmt,
        options: parsed.options,
    });

    if parsed.stream {
        let body = stream::unfold((rx, false), move |(mut rx, finished)| async move {
            if finished {
                return None;
            }
            let ev = rx.recv().await?;
            match ev {
                EngineEvent::Progress(p) => {
                    let data = json!({
                        "pass": p.pass_index,
                        "total_passes": p.total_passes,
                        "tile": p.tile_index,
                        "total": p.total_tiles,
                        "elapsed_secs": p.elapsed_secs,
                    })
                    .to_string();
                    Some((
                        Ok::<Event, Infallible>(Event::default().event("progress").data(data)),
                        (rx, false),
                    ))
                }
                EngineEvent::Complete(Ok((bytes, report))) => {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                    let data = json!({
                        "b64_json": b64,
                        "format": format.label(),
                        "width": report.output_size.0,
                        "height": report.output_size.1,
                        "tiles": report.tiles,
                        "passes": report.passes,
                        "timestep": report.timestep,
                        "elapsed_secs": report.elapsed_secs,
                    })
                    .to_string();
                    Some((
                        Ok::<Event, Infallible>(Event::default().event("complete").data(data)),
                        (rx, true),
                    ))
                }
                EngineEvent::Complete(Err(e)) => {
                    let info = e.describe();
                    let data = json!({ "error": info.message }).to_string();
                    Some((
                        Ok::<Event, Infallible>(Event::default().event("error").data(data)),
                        (rx, true),
                    ))
                }
            }
        })
        .inspect(move |_| {
            let _ = &permit;
        });

        return Ok(Sse::new(body)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Progress(_) => {}
            EngineEvent::Complete(res) => {
                let (bytes, report) = res?;
                let mut response = if format == ResponseFormat::B64Json {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                    axum::Json(json!({
                        "created": chrono::Utc::now().timestamp(),
                        "data": [{ "b64_json": b64 }],
                        "meta": {
                            "input_size": report.input_size,
                            "output_size": report.output_size,
                            "upscale_factor": report.upscale_factor,
                            "passes": report.passes,
                            "timestep": report.timestep,
                            "tiles": report.tiles,
                            "elapsed_secs": report.elapsed_secs,
                        }
                    }))
                    .into_response()
                } else {
                    let mut resp = Response::new(Body::from(bytes));
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static(format.content_type()),
                    );
                    resp
                };
                if let Ok(v) = HeaderValue::from_str(&report.tiles.to_string()) {
                    response.headers_mut().insert("x-pmetal-tiles", v);
                }
                if let Ok(v) = HeaderValue::from_str(&report.passes.to_string()) {
                    response.headers_mut().insert("x-pmetal-passes", v);
                }
                if let Ok(v) =
                    HeaderValue::from_str(&format!("{:.1}", report.elapsed_secs * 1000.0))
                {
                    response.headers_mut().insert("x-pmetal-elapsed-ms", v);
                }
                if let Ok(v) = HeaderValue::from_str(&format!("{:.4}", report.timestep)) {
                    response.headers_mut().insert("x-pmetal-timestep", v);
                }
                return Ok(response);
            }
        }
    }

    Err(ServeError::ModelNotLoaded)
}
