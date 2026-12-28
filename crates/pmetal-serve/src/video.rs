//! Video generation: `POST /v1/videos/generations`.
//!
//! Holds a warm (or staged) [`WanVideoPipeline`] on its own dedicated thread
//! (`ModelThread`), returning encoded MP4 / GIF bytes (`"video/mp4"`, `"image/gif"`)
//! or JSON containing base64 video data + generation metadata (`response_format: "b64_json"` or `"json"`).

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use pmetal_data::qwen_vl_processing::decode_image_base64_or_data_uri;
use pmetal_models::model_thread::{ModelThread, ModelThreadStartError};
use pmetal_video::{
    LtxVideoPipeline, VideoEvent, VideoReport, WanPipelineConfig, WanPrecision, WanRequest,
    WanVideoPipeline, is_ltx_video_dir,
};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::oneshot;

struct TempVideoFile(PathBuf);

impl TempVideoFile {
    /// Atomically create a uniquely named mode-`0600` temp file under
    /// `std::env::temp_dir()` using a random UUID v4 (no predictable PID/counter
    /// names or symlink-clobber races).
    fn create(ext: &str) -> ServeResult<(Self, std::fs::File)> {
        let dir = std::env::temp_dir();
        for _ in 0..8 {
            let path = dir.join(format!(
                "pmetal-video-{}.{ext}",
                uuid::Uuid::new_v4().simple()
            ));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(file) => return Ok((Self(path), file)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(ServeError::Internal(format!(
                        "failed creating temporary video file: {e}"
                    )));
                }
            }
        }
        Err(ServeError::Internal(
            "failed to allocate unique temporary video file".into(),
        ))
    }

    fn new(ext: &str) -> ServeResult<Self> {
        let (tmp, _file) = Self::create(ext)?;
        Ok(tmp)
    }

    fn write_bytes(ext: &str, bytes: &[u8]) -> ServeResult<Self> {
        let (tmp, mut file) = Self::create(ext)?;
        file.write_all(bytes)
            .map_err(|e| ServeError::Internal(format!("failed staging temporary image: {e}")))?;
        Ok(tmp)
    }
}

/// Decode an optional HTTP image field (`image_path` / `last_image_path`).
///
/// Untrusted HTTP JSON payloads MUST NOT reference arbitrary local filesystem
/// paths; only base64 payloads or `data:image/...;base64,...` URIs are accepted
/// and staged into an unpredictable mode-`0600` temporary file.
fn decode_optional_image_input(
    raw: Option<&str>,
    field: &str,
    temps: &mut Vec<TempVideoFile>,
) -> ServeResult<Option<PathBuf>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let looks_like_data_uri = s.starts_with("data:");
    if !looks_like_data_uri && (s.starts_with('/') || s.starts_with('\\') || s.starts_with('~')) {
        return Err(ServeError::invalid(
            field,
            format!(
                "local filesystem paths are not allowed in `{field}`; send base64 or a data URI"
            ),
        ));
    }
    let img = decode_image_base64_or_data_uri(s).map_err(|e| {
        ServeError::invalid(
            field,
            format!("`{field}` must be valid base64 or a data URI image ({e})"),
        )
    })?;
    let mut png_bytes = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut png_bytes),
        image::ImageFormat::Png,
    )
    .map_err(|e| ServeError::Internal(format!("failed encoding staged image: {e}")))?;
    let tmp = TempVideoFile::write_bytes("png", &png_bytes)?;
    let path = tmp.0.clone();
    temps.push(tmp);
    Ok(Some(path))
}

impl Drop for TempVideoFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

use crate::error::{ServeError, ServeResult};
use crate::extract::ApiJson;
use crate::routes::AppState;

/// Video generator backend driven by `/v1/videos/generations`.
pub trait VideoGenerator: 'static {
    /// Generate a video clip from `request`, invoking `on_event` for progress.
    fn generate(
        &mut self,
        request: &WanRequest,
        on_event: &mut dyn FnMut(VideoEvent),
    ) -> pmetal_video::Result<VideoReport>;
}

/// Native Apple Silicon Wan2.1/Wan2.2 implementation of [`VideoGenerator`].
pub struct WanVideoGenerator {
    /// Loaded Wan video pipeline.
    pub pipeline: WanVideoPipeline,
}

impl VideoGenerator for WanVideoGenerator {
    fn generate(
        &mut self,
        request: &WanRequest,
        on_event: &mut dyn FnMut(VideoEvent),
    ) -> pmetal_video::Result<VideoReport> {
        self.pipeline.generate(request, Some(on_event))
    }
}

/// Native Apple Silicon Lightricks LTX-Video implementation of [`VideoGenerator`].
pub struct LtxVideoGenerator {
    /// Loaded LTX-Video pipeline.
    pub pipeline: LtxVideoPipeline,
}

impl VideoGenerator for LtxVideoGenerator {
    fn generate(
        &mut self,
        request: &WanRequest,
        on_event: &mut dyn FnMut(VideoEvent),
    ) -> pmetal_video::Result<VideoReport> {
        self.pipeline.generate(request, Some(on_event))
    }
}

/// A warm or staged Wan video generation engine running on its own thread.
pub struct VideoEngine {
    model_id: String,
    created_at: i64,
    model: ModelThread<Box<dyn VideoGenerator>>,
}

impl VideoEngine {
    /// Spawn a model thread built by `load` and wait until ready.
    pub fn spawn(
        model_id: impl Into<String>,
        load: impl FnOnce() -> anyhow::Result<Box<dyn VideoGenerator>> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let model = ModelThread::spawn("pmetal-video", load).map_err(|e| match e {
            ModelThreadStartError::Init(e) => e,
            other => anyhow::anyhow!("{other}"),
        })?;
        Ok(Self {
            model_id: model_id.into(),
            created_at: chrono::Utc::now().timestamp(),
            model,
        })
    }

    /// Load a Wan2.x or LTX-Video Diffusers bundle from string flags (`--video-precision`, `--video-staged`).
    pub fn load_wan_with_options(
        model_id: impl Into<String>,
        path: PathBuf,
        precision_str: &str,
        staged: bool,
    ) -> anyhow::Result<Self> {
        let precision = WanPrecision::from_label(precision_str).map_err(anyhow::Error::msg)?;
        let cfg = WanPipelineConfig {
            precision,
            staged,
            ..WanPipelineConfig::default()
        };
        Self::spawn(model_id, move || {
            if is_ltx_video_dir(&path) {
                let pipeline = LtxVideoPipeline::from_dir(&path, cfg)?;
                return Ok(Box::new(LtxVideoGenerator { pipeline }) as Box<dyn VideoGenerator>);
            }
            let pipeline = WanVideoPipeline::from_dir(&path, cfg)?;
            Ok(Box::new(WanVideoGenerator { pipeline }) as Box<dyn VideoGenerator>)
        })
    }

    /// Served model ID.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Creation Unix timestamp.
    pub fn created_at(&self) -> i64 {
        self.created_at
    }
}

/// Request payload for `POST /v1/videos/generations`.
#[derive(Debug, Deserialize)]
pub struct VideoHttpRequest {
    /// Served model ID.
    pub model: String,
    /// Positive text prompt describing the video scene.
    pub prompt: String,
    /// Optional negative prompt for classifier-free guidance.
    pub negative_prompt: Option<String>,
    /// Output width in pixels (`832` default).
    pub width: Option<u32>,
    /// Output height in pixels (`480` default).
    pub height: Option<u32>,
    /// Target frame count (`49` default).
    pub num_frames: Option<usize>,
    /// Frame rate (`24.0` default).
    pub fps: Option<f32>,
    /// Denoising steps (`30` default).
    pub steps: Option<usize>,
    /// Guidance scale (`5.0` default).
    pub guidance_scale: Option<f32>,
    /// Low-noise expert guidance scale for A14B models.
    pub guidance_scale_2: Option<f32>,
    /// Random seed (`42` default).
    pub seed: Option<u64>,
    /// Video container format: `"mp4"` (default) or `"gif"`.
    pub format: Option<String>,
    /// HTTP response body format: `"mp4"` / `"gif"` (binary) or `"b64_json"` / `"json"`.
    pub response_format: Option<String>,
    /// Optional local/base64 first-frame image path.
    pub image_path: Option<String>,
    /// Optional local last-frame image path.
    pub last_image_path: Option<String>,
    /// Video codec (`"libx264"`, `"h264_videotoolbox"`, etc.).
    pub video_codec: Option<String>,
    /// Video quality CRF (`0..=51`).
    pub video_crf: Option<u8>,
}

/// Handle `POST /v1/videos/generations`.
pub async fn generate_video(
    State(state): State<Arc<AppState>>,
    ApiJson(body): ApiJson<VideoHttpRequest>,
) -> ServeResult<Response> {
    let engine = Arc::clone(state.video_model(&body.model)?);
    let _permit = state.try_acquire_request_permit()?;

    let container = match body
        .format
        .as_deref()
        .unwrap_or("mp4")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "mp4" => "mp4",
        "mov" => "mov",
        "mkv" => "mkv",
        "webm" => "webm",
        "gif" => "gif",
        other => {
            return Err(ServeError::invalid(
                "format",
                format!("unsupported `format` `{other}`; expected mp4, mov, mkv, webm, or gif"),
            ));
        }
    };

    let want_json = match body
        .response_format
        .as_deref()
        .unwrap_or("binary")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "binary" | "mp4" | "mov" | "mkv" | "webm" | "gif" => false,
        "b64_json" | "json" => true,
        other => {
            return Err(ServeError::invalid(
                "response_format",
                format!(
                    "unsupported `response_format` `{other}`; expected binary, b64_json, or json"
                ),
            ));
        }
    };

    let tmp_file = TempVideoFile::new(container)?;
    let out_path = tmp_file.0.clone();

    let mut req = WanRequest::new(body.prompt);
    if let Some(neg) = body.negative_prompt {
        req.negative_prompt = neg;
    }
    if let Some(w) = body.width {
        req.width = w;
    }
    if let Some(h) = body.height {
        req.height = h;
    }
    if let Some(f) = body.num_frames {
        req.num_frames = f;
    }
    if let Some(fps) = body.fps {
        req.fps = fps;
    }
    if let Some(steps) = body.steps {
        req.num_inference_steps = steps;
    }
    if let Some(g) = body.guidance_scale {
        req.guidance_scale = g;
    }
    req.guidance_scale_2 = body.guidance_scale_2;
    if let Some(seed) = body.seed {
        req.seed = seed;
    }
    let mut temp_inputs = Vec::new();
    req.image_path =
        decode_optional_image_input(body.image_path.as_deref(), "image_path", &mut temp_inputs)?;
    req.last_image_path = decode_optional_image_input(
        body.last_image_path.as_deref(),
        "last_image_path",
        &mut temp_inputs,
    )?;
    if let Some(codec) = body.video_codec {
        req.video_codec = codec;
    }
    if let Some(crf) = body.video_crf {
        req.video_crf = crf;
    }
    req.output_path = out_path.clone();

    let (tx, rx) = oneshot::channel();
    engine
        .model
        .submit(move |generator| {
            let mut noop = |_ev: VideoEvent| {};
            let res = generator.generate(&req, &mut noop).and_then(|rep| {
                let data = std::fs::read(&rep.output_path)?;
                Ok((rep, data))
            });
            let _ = tx.send(res);
        })
        .map_err(|_| ServeError::Internal("video model worker exited".into()))?;

    let (report, bytes) = rx
        .await
        .map_err(|_| ServeError::Internal("video model worker exited".into()))?
        .map_err(|e| ServeError::Internal(format!("video generation failed: {e}")))?;

    drop(temp_inputs);
    drop(tmp_file);

    if want_json {
        let payload = json!({
            "created": chrono::Utc::now().timestamp(),
            "variant": report.variant.as_str(),
            "width": report.width,
            "height": report.height,
            "num_frames": report.num_frames,
            "fps": report.fps,
            "seed": report.seed,
            "elapsed_secs": report.elapsed_secs,
            "format": container,
            "data": [{ "b64_json": base64::engine::general_purpose::STANDARD.encode(&bytes) }],
        });
        Ok(axum::Json(payload).into_response())
    } else {
        let content_type = match container {
            "gif" => "image/gif",
            "mov" => "video/quicktime",
            "mkv" => "video/x-matroska",
            "webm" => "video/webm",
            _ => "video/mp4",
        };
        let mut resp = Bytes::from(bytes).into_response();
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_image_input_rejects_local_paths_and_stages_base64_safely() {
        let mut temps = Vec::new();
        assert!(
            decode_optional_image_input(Some("/etc/passwd"), "image_path", &mut temps).is_err(),
            "arbitrary absolute local paths must be rejected"
        );
        assert!(
            decode_optional_image_input(Some("~/.ssh/id_rsa"), "image_path", &mut temps).is_err(),
            "tilde local paths must be rejected"
        );
        assert!(temps.is_empty());

        // Minimal 1x1 RGB PNG encoded as a data URI.
        let mut png = Vec::new();
        let img = image::RgbImage::from_pixel(1, 1, image::Rgb([10, 20, 30]));
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let data_uri = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png)
        );
        let staged = decode_optional_image_input(Some(&data_uri), "image_path", &mut temps)
            .unwrap()
            .expect("staged path");
        assert!(staged.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&staged).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "staged temp file must be mode 0600");
        }
        drop(temps);
        assert!(!staged.exists(), "TempVideoFile drop must clean up file");
    }
}
