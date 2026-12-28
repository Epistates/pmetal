//! Native animated GIF and streaming `ffmpeg` video super-resolution.
//!
//! Each frame is decoded in sequence, passed through [`KandinskyImageSrPipeline`]
//! (preserving recursive passes, quantization, LoRA merging, GGUF weights, tiling,
//! color correction, and alpha on GIFs), and streamed directly back out to an animated
//! GIF or an `ffmpeg`-encoded video container with original audio copied when present.

use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::thread::JoinHandle;
use std::time::Instant;

use image::codecs::gif::{GifDecoder, GifEncoder, Repeat};
use image::{AnimationDecoder, Delay, DynamicImage, Frame, RgbImage};
use pmetal_runtime::inline_array::{clear_cache, get_active_memory};
use serde::Deserialize;

use crate::error::{ImageError, Result};
use crate::pipeline::{KandinskyImageSrPipeline, UpscaleOptions};

/// Returns `true` if `path` has a `.gif` extension (case-insensitive).
pub fn is_gif_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gif"))
}

/// Returns `true` if `path` has a supported video container extension.
pub fn is_video_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "ts" | "flv"
    )
}

/// Stream metadata returned by [`probe_video`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoProbe {
    /// Video frame width in pixels.
    pub width: u32,
    /// Video frame height in pixels.
    pub height: u32,
    /// Frame rate numerator.
    pub fps_num: u32,
    /// Frame rate denominator.
    pub fps_den: u32,
    /// Total number of frames reported by the container/stream, if known.
    pub nb_frames: Option<usize>,
    /// Whether the input contains at least one audio stream.
    pub has_audio: bool,
}

impl VideoProbe {
    /// Frame rate in frames per second.
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            24.0
        } else {
            f64::from(self.fps_num) / f64::from(self.fps_den)
        }
    }
}

/// Options controlling animated GIF and video super-resolution.
#[derive(Debug, Clone)]
pub struct VideoUpscaleOptions {
    /// Per-frame image super-resolution options (including [`UpscaleOptions::recursive_passes`]).
    pub upscale: UpscaleOptions,
    /// Output video codec passed to `ffmpeg -c:v` (e.g. `libx264`, `libx265`,
    /// `h264_videotoolbox`, `hevc_videotoolbox`, `libvpx-vp9`, `prores_ks`).
    pub video_codec: String,
    /// Video quality CRF (`0..=51`; mapped to `-q:v` on VideoToolbox encoders).
    pub video_crf: u8,
    /// Optional frame rate override; when `None`, preserves the input frame rate/delays.
    pub fps: Option<f32>,
    /// Optional cap on the number of processed frames (`None` processes the whole clip).
    pub max_frames: Option<usize>,
    /// Copy the source audio track into video output containers when present.
    pub keep_audio: bool,
    /// NeuQuant speed (`1..=30`) used when writing animated GIFs (`10` balances speed/quality).
    pub gif_speed: i32,
}

impl Default for VideoUpscaleOptions {
    fn default() -> Self {
        Self {
            upscale: UpscaleOptions::default(),
            video_codec: "libx264".to_string(),
            video_crf: 18,
            fps: None,
            max_frames: None,
            keep_audio: true,
            gif_speed: 10,
        }
    }
}

/// Per-frame progress notification for [`KandinskyImageSrPipeline::upscale_gif_file`]
/// and [`KandinskyImageSrPipeline::upscale_video_file`].
#[derive(Debug, Clone, Copy)]
pub struct FrameProgress {
    /// 1-based index of the completed frame.
    pub frame_index: usize,
    /// Total number of frames when known up front.
    pub total_frames: Option<usize>,
    /// Processing time of this frame in seconds.
    pub elapsed_secs: f64,
}

/// Summary statistics returned by GIF and video upscaling.
#[derive(Debug, Clone)]
pub struct VideoUpscaleReport {
    /// Input frame dimensions `(width, height)`.
    pub input_size: (u32, u32),
    /// Output frame dimensions `(width, height)`.
    pub output_size: (u32, u32),
    /// Number of processed frames.
    pub frames: usize,
    /// Output frame rate in frames per second.
    pub fps: f64,
    /// Per-pass spatial upscale factor (`1`, `2`, or `4`).
    pub upscale_factor: u32,
    /// Number of recursive passes executed per frame.
    pub recursive_passes: usize,
    /// Total wall-clock elapsed time in seconds.
    pub elapsed_secs: f64,
    /// Active MLX GPU memory reported after finishing, in bytes.
    pub active_memory_bytes: usize,
    /// Whether an audio stream was copied to the output container.
    pub has_audio: bool,
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    nb_frames: Option<serde_json::Value>,
    duration: Option<String>,
}

fn parse_rational(raw: Option<&str>) -> Option<(u32, u32)> {
    let text = raw?.trim();
    let (num_s, den_s) = text.split_once('/')?;
    let num = num_s.parse::<u32>().ok()?;
    let den = den_s.parse::<u32>().ok()?;
    if num == 0 || den == 0 {
        return None;
    }
    Some((num, den))
}

fn parse_nb_frames(val: Option<&serde_json::Value>) -> Option<usize> {
    match val? {
        serde_json::Value::Number(n) => n.as_u64().and_then(|v| usize::try_from(v).ok()),
        serde_json::Value::String(s) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn parse_duration(raw: Option<&str>) -> Option<f64> {
    let val = raw?.trim().parse::<f64>().ok()?;
    (val.is_finite() && val > 0.0).then_some(val)
}

fn ffmpeg_passthrough_args() -> &'static [&'static str] {
    static HAS_FPS_MODE: OnceLock<bool> = OnceLock::new();
    let supported = *HAS_FPS_MODE.get_or_init(|| {
        Command::new("ffmpeg")
            .args(["-v", "error", "-h", "long"])
            .output()
            .is_ok_and(|out| {
                String::from_utf8_lossy(&out.stdout).contains("-fps_mode")
                    || String::from_utf8_lossy(&out.stderr).contains("-fps_mode")
            })
    });
    if supported {
        &["-fps_mode", "passthrough"]
    } else {
        // Fallback for ffmpeg < 5.1 before -fps_mode replaced -vsync.
        &["-vsync", "0"]
    }
}

/// Sanitize a file path before passing it as a positional argument to `ffmpeg`/`ffprobe`.
///
/// Relative paths starting with `-` are prefixed with `./` so they can never be parsed
/// as CLI options by `ffmpeg`/`ffprobe`.
pub fn sanitize_ffmpeg_path(path: &Path) -> Result<PathBuf> {
    let raw = path.as_os_str();
    if raw.is_empty() {
        return Err(ImageError::InvalidInput(
            "ffmpeg/ffprobe path must not be empty".to_string(),
        ));
    }
    let bytes = raw.as_encoded_bytes();
    if bytes.starts_with(b"-") {
        Ok(PathBuf::from(".").join(path))
    } else {
        Ok(path.to_path_buf())
    }
}

/// Validate `video_codec` against an explicit allowlist of safe `ffmpeg` encoders.
pub fn validate_video_codec(codec: &str) -> Result<&'static str> {
    match codec.trim() {
        "libx264" => Ok("libx264"),
        "libx265" => Ok("libx265"),
        "h264_videotoolbox" => Ok("h264_videotoolbox"),
        "hevc_videotoolbox" => Ok("hevc_videotoolbox"),
        "libvpx-vp9" => Ok("libvpx-vp9"),
        "prores_ks" => Ok("prores_ks"),
        "libaom-av1" => Ok("libaom-av1"),
        "libsvtav1" => Ok("libsvtav1"),
        "ffv1" => Ok("ffv1"),
        "mpeg4" => Ok("mpeg4"),
        other => Err(ImageError::InvalidInput(format!(
            "unsupported video_codec '{other}'; allowed: libx264, libx265, h264_videotoolbox, hevc_videotoolbox, libvpx-vp9, prores_ks, libaom-av1, libsvtav1, ffv1, mpeg4"
        ))),
    }
}

fn probe_video_with_duration(path: &Path) -> Result<(VideoProbe, Option<f64>)> {
    let safe_path = sanitize_ffmpeg_path(path)?;
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
            "-of",
            "json",
        ])
        .arg(&safe_path)
        .output()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                ImageError::VideoIo(
                    "ffprobe not found on PATH; install ffmpeg (for example `brew install ffmpeg`)"
                        .to_string(),
                )
            } else {
                ImageError::VideoIo(format!("failed to execute ffprobe: {e}"))
            }
        })?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(ImageError::VideoIo(format!(
            "ffprobe failed for '{}': {}",
            path.display(),
            stderr.trim()
        )));
    }

    let parsed: FfprobeOutput = serde_json::from_slice(&out.stdout)?;
    let mut video_stream: Option<&FfprobeStream> = None;
    let mut has_audio = false;
    for stream in &parsed.streams {
        match stream.codec_type.as_deref() {
            Some("video") if video_stream.is_none() => video_stream = Some(stream),
            Some("audio") => has_audio = true,
            _ => {}
        }
    }

    let vs = video_stream.ok_or_else(|| {
        ImageError::VideoIo(format!("no video stream found in '{}'", path.display()))
    })?;
    let width = vs.width.ok_or_else(|| {
        ImageError::VideoIo(format!(
            "ffprobe did not report video width for '{}'",
            path.display()
        ))
    })?;
    let height = vs.height.ok_or_else(|| {
        ImageError::VideoIo(format!(
            "ffprobe did not report video height for '{}'",
            path.display()
        ))
    })?;
    if width == 0 || height == 0 {
        return Err(ImageError::VideoIo(format!(
            "invalid video dimensions {width}x{height} in '{}'",
            path.display()
        )));
    }

    let (fps_num, fps_den) = parse_rational(vs.avg_frame_rate.as_deref())
        .or_else(|| parse_rational(vs.r_frame_rate.as_deref()))
        .unwrap_or((24, 1));

    let duration_secs = parse_duration(vs.duration.as_deref()).or_else(|| {
        parsed
            .format
            .as_ref()
            .and_then(|f| parse_duration(f.duration.as_deref()))
    });

    Ok((
        VideoProbe {
            width,
            height,
            fps_num,
            fps_den,
            nb_frames: parse_nb_frames(vs.nb_frames.as_ref()),
            has_audio,
        },
        duration_secs,
    ))
}

/// Inspect a video file's dimensions, frame rate, frame count, and audio presence using `ffprobe`.
pub fn probe_video(path: &Path) -> Result<VideoProbe> {
    probe_video_with_duration(path).map(|(probe, _)| probe)
}

fn spawn_stderr_drain(stderr: Option<std::process::ChildStderr>) -> JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut err) = stderr {
            let _ = err.read_to_string(&mut buf);
        }
        buf
    })
}

fn delay_from_fps(fps: f64) -> Delay {
    let clamped = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    };
    let ms = (1000.0 / clamped).round().clamp(10.0, 60_000.0) as u32;
    Delay::from_numer_denom_ms(ms, 1)
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Streaming `ffmpeg` raw RGB24 pipe encoder for generated or upscaled video frames.
pub struct VideoPipeEncoder {
    child: Child,
    stdin: Option<std::process::ChildStdin>,
    stderr_thread: Option<JoinHandle<String>>,
    finished: bool,
}

impl VideoPipeEncoder {
    /// Spawn an `ffmpeg` subprocess reading `out_w x out_h` RGB24 frames at `fps_str`.
    pub fn spawn(
        output: &Path,
        out_w: u32,
        out_h: u32,
        fps_str: &str,
        audio_source: Option<&Path>,
        options: &VideoUpscaleOptions,
    ) -> Result<Self> {
        let codec = validate_video_codec(&options.video_codec)?;
        let safe_output = sanitize_ffmpeg_path(output)?;
        ensure_parent_dir(output)?;

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{out_w}x{out_h}"),
            "-r",
            fps_str,
            "-i",
            "pipe:0",
        ]);

        if let Some(audio_in) = audio_source {
            let safe_audio = sanitize_ffmpeg_path(audio_in)?;
            cmd.arg("-i").arg(&safe_audio).args([
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:a",
                "copy",
                "-shortest",
            ]);
        }

        let crf = options.video_crf.min(51);
        let mut pix_fmt = "yuv420p";

        match codec {
            "libx264" | "libx265" => {
                cmd.args(["-c:v", codec, "-preset", "medium", "-crf", &crf.to_string()]);
            }
            "h264_videotoolbox" | "hevc_videotoolbox" => {
                // Map CRF 0..51 -> VideoToolbox quality 100..10.
                let qv = (100i32 - (i32::from(crf) * 90 / 51)).clamp(10, 100);
                cmd.args(["-c:v", codec, "-q:v", &qv.to_string()]);
            }
            "libvpx-vp9" | "libaom-av1" => {
                cmd.args(["-c:v", codec, "-crf", &crf.to_string(), "-b:v", "0"]);
            }
            "libsvtav1" => {
                cmd.args(["-c:v", codec, "-crf", &crf.to_string()]);
            }
            "prores_ks" => {
                pix_fmt = "yuv422p10le";
                cmd.args(["-c:v", "prores_ks", "-profile:v", "3"]);
            }
            "ffv1" => {
                cmd.args(["-c:v", "ffv1"]);
            }
            "mpeg4" => {
                let qv = (1 + (i32::from(crf) * 30 / 51)).clamp(1, 31);
                cmd.args(["-c:v", "mpeg4", "-q:v", &qv.to_string()]);
            }
            _ => unreachable!("validated by validate_video_codec"),
        }

        if pix_fmt == "yuv420p" && (!out_w.is_multiple_of(2) || !out_h.is_multiple_of(2)) {
            cmd.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]);
        }
        cmd.args(["-pix_fmt", pix_fmt]);

        if output
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov" | "m4v"))
        {
            cmd.args(["-movflags", "+faststart"]);
        }

        cmd.arg("-y")
            .arg(&safe_output)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                ImageError::VideoIo(
                    "ffmpeg not found on PATH; install ffmpeg (for example `brew install ffmpeg`)"
                        .to_string(),
                )
            } else {
                ImageError::VideoIo(format!("failed to spawn ffmpeg encoder: {e}"))
            }
        })?;

        let stdin = child.stdin.take();
        let stderr_thread = Some(spawn_stderr_drain(child.stderr.take()));
        Ok(Self {
            child,
            stdin,
            stderr_thread,
            finished: false,
        })
    }

    /// Write one packed RGB24 frame (`out_w * out_h * 3` bytes) to the encoder pipe.
    pub fn write_rgb_frame(&mut self, rgb_bytes: &[u8]) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| ImageError::VideoIo("ffmpeg encoder stdin closed".to_string()))?;
        stdin
            .write_all(rgb_bytes)
            .map_err(|e| ImageError::VideoIo(format!("failed writing frame to ffmpeg: {e}")))
    }

    /// Close stdin, wait for `ffmpeg` to finalize the container, and surface any errors.
    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        let status = self
            .child
            .wait()
            .map_err(|e| ImageError::VideoIo(format!("failed waiting for ffmpeg encoder: {e}")))?;
        self.finished = true;
        let stderr = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(ImageError::VideoIo(format!(
                "ffmpeg encoder exited with {status}: {}",
                stderr.trim()
            )));
        }
        Ok(())
    }
}

impl Drop for VideoPipeEncoder {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

impl KandinskyImageSrPipeline {
    /// Super-resolve an animated GIF frame-by-frame into either an animated GIF (preserving
    /// per-frame delays and RGBA transparency) or an `ffmpeg`-encoded video file.
    pub fn upscale_gif_file(
        &self,
        input: &Path,
        output: &Path,
        options: &VideoUpscaleOptions,
        mut progress: Option<&mut dyn FnMut(FrameProgress)>,
    ) -> Result<VideoUpscaleReport> {
        let start = Instant::now();
        let file = File::open(input)?;
        let decoder = GifDecoder::new(BufReader::new(file))?;
        let mut frames_iter = decoder.into_frames();

        ensure_parent_dir(output)?;
        let write_video = is_video_path(output);

        let mut gif_encoder = if write_video {
            None
        } else {
            let out_file = File::create(output)?;
            let mut enc = GifEncoder::new_with_speed(
                BufWriter::new(out_file),
                options.gif_speed.clamp(1, 30),
            );
            enc.set_repeat(Repeat::Infinite)?;
            Some(enc)
        };
        let mut vid_encoder: Option<VideoPipeEncoder> = None;

        let mut frame_count = 0usize;
        let mut in_dims = (0u32, 0u32);
        let mut out_dims = (0u32, 0u32);
        let mut delay_sum_ms = 0.0f64;

        for frame_res in &mut frames_iter {
            if options.max_frames.is_some_and(|cap| frame_count >= cap) {
                break;
            }
            let frame = frame_res?;
            let frame_start = Instant::now();
            let src_delay = frame.delay();
            let rgba = frame.into_buffer();
            if frame_count == 0 {
                in_dims = rgba.dimensions();
            }

            let dyn_in = DynamicImage::ImageRgba8(rgba);
            let (out_dyn, rep) = self.upscale_dynamic_image(&dyn_in, &options.upscale, None)?;
            out_dims = rep.output_size;

            let effective_delay = options
                .fps
                .map(|fps| delay_from_fps(f64::from(fps)))
                .unwrap_or(src_delay);
            let (num_ms, den_ms) = effective_delay.numer_denom_ms();
            delay_sum_ms += f64::from(num_ms) / f64::from(den_ms.max(1));

            if let Some(enc) = gif_encoder.as_mut() {
                let out_frame = Frame::from_parts(out_dyn.to_rgba8(), 0, 0, effective_delay);
                enc.encode_frame(out_frame)?;
            } else {
                if vid_encoder.is_none() {
                    let fps = options.fps.map(f64::from).unwrap_or_else(|| {
                        let d_ms = f64::from(num_ms) / f64::from(den_ms.max(1));
                        if d_ms > 0.0 { 1000.0 / d_ms } else { 24.0 }
                    });
                    vid_encoder = Some(VideoPipeEncoder::spawn(
                        output,
                        out_dims.0,
                        out_dims.1,
                        &format!("{fps:.4}"),
                        None,
                        options,
                    )?);
                }
                if let Some(enc) = vid_encoder.as_mut() {
                    enc.write_rgb_frame(out_dyn.to_rgb8().as_raw())?;
                }
            }

            clear_cache();
            frame_count += 1;
            if let Some(cb) = progress.as_mut() {
                cb(FrameProgress {
                    frame_index: frame_count,
                    total_frames: options.max_frames,
                    elapsed_secs: frame_start.elapsed().as_secs_f64(),
                });
            }
        }

        if frame_count == 0 {
            return Err(ImageError::InvalidInput(format!(
                "no frames decoded from GIF '{}'",
                input.display()
            )));
        }

        drop(gif_encoder);
        if let Some(enc) = vid_encoder {
            enc.finish()?;
        }

        let avg_delay_ms = delay_sum_ms / frame_count as f64;
        let fps = options.fps.map(f64::from).unwrap_or_else(|| {
            if avg_delay_ms > 0.0 {
                1000.0 / avg_delay_ms
            } else {
                24.0
            }
        });

        Ok(VideoUpscaleReport {
            input_size: in_dims,
            output_size: out_dims,
            frames: frame_count,
            fps,
            upscale_factor: options.upscale.upscale_factor,
            recursive_passes: options.upscale.recursive_passes,
            elapsed_secs: start.elapsed().as_secs_f64(),
            active_memory_bytes: get_active_memory(),
            has_audio: false,
        })
    }

    /// Super-resolve a video file frame-by-frame via streaming `ffmpeg` pipes, muxing source audio
    /// (unless `options.keep_audio` is `false` or the target is a GIF).
    pub fn upscale_video_file(
        &self,
        input: &Path,
        output: &Path,
        options: &VideoUpscaleOptions,
        mut progress: Option<&mut dyn FnMut(FrameProgress)>,
    ) -> Result<VideoUpscaleReport> {
        let start = Instant::now();
        if let Some(fps) = options.fps
            && (!fps.is_finite() || fps <= 0.0)
        {
            return Err(ImageError::InvalidInput(format!(
                "invalid video fps override {fps}; expected a positive finite value"
            )));
        }
        let (probe, duration_secs) = probe_video_with_duration(input)?;
        ensure_parent_dir(output)?;

        let out_fps = options.fps.map(f64::from).unwrap_or_else(|| probe.fps());
        let fps_str = if let Some(fps) = options.fps {
            format!("{fps:.4}")
        } else {
            format!("{}/{}", probe.fps_num, probe.fps_den.max(1))
        };

        let safe_input = sanitize_ffmpeg_path(input)?;
        let mut dec_cmd = Command::new("ffmpeg");
        dec_cmd.args(["-v", "error", "-i"]).arg(&safe_input);
        if let Some(fps) = options.fps {
            dec_cmd.args(["-vf", &format!("fps={fps}")]);
        } else {
            // Decode coded frames 1:1 without CFR duplication/dropping on VFR inputs.
            dec_cmd.args(ffmpeg_passthrough_args());
        }
        dec_cmd
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut dec_child = dec_cmd.spawn().map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                ImageError::VideoIo(
                    "ffmpeg not found on PATH; install ffmpeg (for example `brew install ffmpeg`)"
                        .to_string(),
                )
            } else {
                ImageError::VideoIo(format!("failed to spawn ffmpeg decoder: {e}"))
            }
        })?;

        let mut dec_stdout = dec_child
            .stdout
            .take()
            .ok_or_else(|| ImageError::VideoIo("ffmpeg decoder stdout missing".to_string()))?;
        let dec_stderr_thread = spawn_stderr_drain(dec_child.stderr.take());

        let frame_bytes = (probe.width as usize) * (probe.height as usize) * 3;
        let mut frame_buf = vec![0u8; frame_bytes];
        let stream_expected = if let Some(fps) = options.fps {
            let est_dur = duration_secs.or_else(|| {
                let src_fps = probe.fps();
                (src_fps > 0.0).then(|| probe.nb_frames.map(|n| n as f64 / src_fps))?
            });
            est_dur.map(|d| (d * f64::from(fps)).round().max(1.0) as usize)
        } else {
            probe.nb_frames
        };
        let total_expected = match (stream_expected, options.max_frames) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, b) => b,
        };

        let write_gif = is_gif_path(output);
        let gif_delay = delay_from_fps(out_fps);
        let copy_audio = options.keep_audio && probe.has_audio && !write_gif;

        let mut gif_encoder = if write_gif {
            let out_file = File::create(output)?;
            let mut enc = GifEncoder::new_with_speed(
                BufWriter::new(out_file),
                options.gif_speed.clamp(1, 30),
            );
            enc.set_repeat(Repeat::Infinite)?;
            Some(enc)
        } else {
            None
        };
        let mut vid_encoder: Option<VideoPipeEncoder> = None;

        let mut frame_count = 0usize;
        let mut out_dims = (0u32, 0u32);
        let mut hit_cap = false;

        loop {
            if options.max_frames.is_some_and(|cap| frame_count >= cap) {
                hit_cap = true;
                break;
            }
            if !read_exact_or_eof(&mut dec_stdout, &mut frame_buf)? {
                break;
            }
            let frame_start = Instant::now();
            let rgb = RgbImage::from_raw(probe.width, probe.height, frame_buf.clone())
                .ok_or_else(|| ImageError::VideoIo("invalid raw frame buffer size".to_string()))?;
            let (out_dyn, rep) =
                self.upscale_dynamic_image(&DynamicImage::ImageRgb8(rgb), &options.upscale, None)?;
            out_dims = rep.output_size;

            if let Some(enc) = gif_encoder.as_mut() {
                let out_frame = Frame::from_parts(out_dyn.to_rgba8(), 0, 0, gif_delay);
                enc.encode_frame(out_frame)?;
            } else {
                if vid_encoder.is_none() {
                    vid_encoder = Some(VideoPipeEncoder::spawn(
                        output,
                        out_dims.0,
                        out_dims.1,
                        &fps_str,
                        copy_audio.then_some(input),
                        options,
                    )?);
                }
                if let Some(enc) = vid_encoder.as_mut() {
                    enc.write_rgb_frame(out_dyn.to_rgb8().as_raw())?;
                }
            }

            clear_cache();
            frame_count += 1;
            if let Some(cb) = progress.as_mut() {
                cb(FrameProgress {
                    frame_index: frame_count,
                    total_frames: total_expected,
                    elapsed_secs: frame_start.elapsed().as_secs_f64(),
                });
            }
        }

        drop(dec_stdout);
        if hit_cap {
            let _ = dec_child.kill();
            let _ = dec_child.wait();
            let _ = dec_stderr_thread.join();
        } else {
            let dec_status = dec_child.wait().map_err(|e| {
                ImageError::VideoIo(format!("failed waiting for ffmpeg decoder: {e}"))
            })?;
            let dec_err = dec_stderr_thread.join().unwrap_or_default();
            if !dec_status.success() {
                return Err(ImageError::VideoIo(format!(
                    "ffmpeg decoder exited with {dec_status}: {}",
                    dec_err.trim()
                )));
            }
        }

        if frame_count == 0 {
            return Err(ImageError::VideoIo(format!(
                "no frames decoded from '{}'",
                input.display()
            )));
        }

        drop(gif_encoder);
        if let Some(enc) = vid_encoder {
            enc.finish()?;
        }

        Ok(VideoUpscaleReport {
            input_size: (probe.width, probe.height),
            output_size: out_dims,
            frames: frame_count,
            fps: out_fps,
            upscale_factor: options.upscale.upscale_factor,
            recursive_passes: options.upscale.recursive_passes,
            elapsed_secs: start.elapsed().as_secs_f64(),
            active_memory_bytes: get_active_memory(),
            has_audio: copy_audio,
        })
    }
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut read_total = 0usize;
    while read_total < buf.len() {
        match reader.read(&mut buf[read_total..])? {
            0 if read_total == 0 => return Ok(false),
            0 => {
                return Err(ImageError::VideoIo(
                    "truncated video frame received from ffmpeg".to_string(),
                ));
            }
            n => read_total += n,
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::tests::tiny_pipeline;
    use image::{Rgba, RgbaImage};

    #[test]
    fn animated_gif_round_trip_and_recursive() {
        let pipe = tiny_pipeline();
        let tmp = tempfile::tempdir().unwrap();
        let in_gif = tmp.path().join("in.gif");
        let out_gif = tmp.path().join("out.gif");

        {
            let file = File::create(&in_gif).unwrap();
            let mut enc = GifEncoder::new(file);
            enc.set_repeat(Repeat::Infinite).unwrap();
            let f1 = Frame::from_parts(
                RgbaImage::from_pixel(6, 5, Rgba([220, 40, 40, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(80, 1),
            );
            let f2 = Frame::from_parts(
                RgbaImage::from_pixel(6, 5, Rgba([40, 220, 40, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(120, 1),
            );
            enc.encode_frames([f1, f2]).unwrap();
        }

        let mut seen = Vec::new();
        let mut cb = |p: FrameProgress| seen.push(p.frame_index);
        let opts = VideoUpscaleOptions {
            upscale: UpscaleOptions {
                upscale_factor: 2,
                creativity: Some(4),
                recursive_passes: 2,
                ..UpscaleOptions::default()
            },
            ..VideoUpscaleOptions::default()
        };
        let rep = pipe
            .upscale_gif_file(&in_gif, &out_gif, &opts, Some(&mut cb))
            .unwrap();
        assert_eq!(rep.input_size, (6, 5));
        assert_eq!(rep.output_size, (24, 20));
        assert_eq!(rep.frames, 2);
        assert_eq!(rep.recursive_passes, 2);
        assert_eq!(seen, vec![1, 2]);

        let dec = GifDecoder::new(BufReader::new(File::open(&out_gif).unwrap())).unwrap();
        let out_frames: Vec<Frame> = dec.into_frames().map(|f| f.unwrap()).collect();
        assert_eq!(out_frames.len(), 2);
        assert_eq!(out_frames[0].buffer().dimensions(), (24, 20));
        assert_eq!(out_frames[0].delay().numer_denom_ms(), (80, 1));
        assert_eq!(out_frames[1].delay().numer_denom_ms(), (120, 1));
        let f0 = out_frames[0].buffer();
        let f1 = out_frames[1].buffer();
        assert!(f0.pixels().all(|p| p[3] == 255));
        assert!(f1.pixels().all(|p| p[3] == 255));
        let f0_energy: u64 = f0
            .pixels()
            .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
            .sum();
        let f1_energy: u64 = f1
            .pixels()
            .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
            .sum();
        assert!(
            f0_energy > 0 && f1_energy > 0,
            "GIF frames should have non-zero pixel energy"
        );
        assert_ne!(
            out_frames[0].buffer().as_raw(),
            out_frames[1].buffer().as_raw()
        );
    }

    fn ffmpeg_and_ffprobe_available(test_name: &str) -> bool {
        for bin in ["ffmpeg", "ffprobe"] {
            let ver = match Command::new(bin).arg("-version").output() {
                Ok(out) => out,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    eprintln!("skipping {test_name}: {bin} not found on PATH");
                    return false;
                }
                Err(e) => panic!("failed to run {bin} -version: {e}"),
            };
            assert!(ver.status.success(), "{bin} -version failed");
        }
        true
    }

    #[test]
    fn ffmpeg_video_streaming_round_trip_with_audio() {
        if !ffmpeg_and_ffprobe_available("ffmpeg_video_streaming_round_trip_with_audio") {
            return;
        }

        let pipe = tiny_pipeline();
        let tmp = tempfile::tempdir().unwrap();
        let in_mp4 = tmp.path().join("in.mp4");
        let out_mp4 = tmp.path().join("out.mp4");

        // Create a 3-frame 16x16 MP4 with an AAC audio stream.
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=16x16:rate=10:duration=0.3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.3",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                "-y",
            ])
            .arg(&in_mp4)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg synthetic clip creation failed");

        let opts = VideoUpscaleOptions {
            upscale: UpscaleOptions {
                upscale_factor: 2,
                creativity: Some(4),
                ..UpscaleOptions::default()
            },
            video_codec: "libx264".to_string(),
            video_crf: 18,
            keep_audio: true,
            ..VideoUpscaleOptions::default()
        };
        let rep = pipe
            .upscale_video_file(&in_mp4, &out_mp4, &opts, None)
            .unwrap();
        assert_eq!(rep.input_size, (16, 16));
        assert_eq!(rep.output_size, (32, 32));
        assert_eq!(rep.frames, 3);
        assert!(rep.has_audio);

        let out_probe = probe_video(&out_mp4).unwrap();
        assert_eq!((out_probe.width, out_probe.height), (32, 32));
        assert_eq!(out_probe.nb_frames, Some(3));
        assert!(out_probe.has_audio);
    }

    #[test]
    fn ffmpeg_vfr_video_does_not_duplicate_frames() {
        if !ffmpeg_and_ffprobe_available("ffmpeg_vfr_video_does_not_duplicate_frames") {
            return;
        }

        let pipe = tiny_pipeline();
        let tmp = tempfile::tempdir().unwrap();
        let in_mp4 = tmp.path().join("vfr.mp4");
        let out_mp4 = tmp.path().join("out_vfr.mp4");

        // Create an 11-frame VFR MP4 (frame 0 held for 0.5s, frames 1..10 at 100fps),
        // which causes ffmpeg to report r_frame_rate >> avg_frame_rate and duplicate frames
        // to ~60 frames unless passthrough mode is used during decode.
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=16x16:rate=100:duration=0.11",
            "-vf",
            "settb=1/1000,setpts=if(eq(N\\,0)\\,0\\,500+(N-1)*10)",
        ])
        .args(ffmpeg_passthrough_args())
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-y"])
        .arg(&in_mp4);
        let status = cmd.status().unwrap();
        assert!(status.success(), "ffmpeg VFR clip creation failed");

        let in_probe = probe_video(&in_mp4).unwrap();
        assert_eq!(in_probe.nb_frames, Some(11));

        let mut progress_log = Vec::new();
        let mut cb = |p: FrameProgress| progress_log.push((p.frame_index, p.total_frames));

        let opts = VideoUpscaleOptions {
            upscale: UpscaleOptions {
                upscale_factor: 1,
                creativity: Some(4),
                ..UpscaleOptions::default()
            },
            video_codec: "libx264".to_string(),
            video_crf: 18,
            keep_audio: false,
            ..VideoUpscaleOptions::default()
        };
        let rep = pipe
            .upscale_video_file(&in_mp4, &out_mp4, &opts, Some(&mut cb))
            .unwrap();
        assert_eq!(rep.frames, 11);
        assert_eq!(progress_log.len(), 11);
        assert!(
            progress_log
                .iter()
                .enumerate()
                .all(|(i, &(idx, tot))| idx == i + 1 && tot == Some(11))
        );

        let out_probe = probe_video(&out_mp4).unwrap();
        assert_eq!(out_probe.nb_frames, Some(11));
    }

    #[test]
    fn ffmpeg_video_fps_override_progress_matches_decoded_frames() {
        if !ffmpeg_and_ffprobe_available(
            "ffmpeg_video_fps_override_progress_matches_decoded_frames",
        ) {
            return;
        }

        let pipe = tiny_pipeline();
        let tmp = tempfile::tempdir().unwrap();
        let in_mp4 = tmp.path().join("in_10fps.mp4");
        let out_mp4 = tmp.path().join("out_20fps.mp4");

        // 5 frames at 10 fps (0.5s), resampled to 20 fps -> 10 frames.
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=16x16:rate=10:duration=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-y",
            ])
            .arg(&in_mp4)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg synthetic clip creation failed");

        let mut progress_log = Vec::new();
        let mut cb = |p: FrameProgress| progress_log.push((p.frame_index, p.total_frames));

        let opts = VideoUpscaleOptions {
            upscale: UpscaleOptions {
                upscale_factor: 1,
                creativity: Some(4),
                ..UpscaleOptions::default()
            },
            video_codec: "libx264".to_string(),
            video_crf: 18,
            fps: Some(20.0),
            keep_audio: false,
            ..VideoUpscaleOptions::default()
        };
        let rep = pipe
            .upscale_video_file(&in_mp4, &out_mp4, &opts, Some(&mut cb))
            .unwrap();
        assert_eq!(rep.frames, 10);
        assert_eq!(progress_log.len(), 10);
        assert!(
            progress_log
                .iter()
                .enumerate()
                .all(|(i, &(idx, tot))| idx == i + 1 && tot == Some(10))
        );
    }

    #[test]
    fn video_pipe_encoder_drop_kills_and_reaps_child_process() {
        let mut child = Command::new("sh")
            .args(["-c", "sleep 60"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sleep child");
        let pid = child.id();
        let stdin = child.stdin.take();
        let stderr_thread = Some(spawn_stderr_drain(child.stderr.take()));
        let enc = VideoPipeEncoder {
            child,
            stdin,
            stderr_thread,
            finished: false,
        };
        drop(enc);

        // Give the kernel a moment to finish reaping, then confirm the PID is gone
        // (neither alive nor left as a zombie).
        let mut alive = true;
        for _ in 0..20 {
            let ok = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !ok {
                alive = false;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(!alive, "VideoPipeEncoder::drop leaked child pid {pid}");
    }

    #[test]
    fn sanitize_ffmpeg_path_prefixes_leading_dash_and_rejects_empty() {
        assert!(sanitize_ffmpeg_path(Path::new("")).is_err());
        assert_eq!(
            sanitize_ffmpeg_path(Path::new("-evil.mp4")).unwrap(),
            PathBuf::from("./-evil.mp4")
        );
        assert_eq!(
            sanitize_ffmpeg_path(Path::new("-")).unwrap(),
            PathBuf::from("./-")
        );
        assert_eq!(
            sanitize_ffmpeg_path(Path::new("clips/normal.mp4")).unwrap(),
            PathBuf::from("clips/normal.mp4")
        );
        assert_eq!(
            sanitize_ffmpeg_path(Path::new("/tmp/-safe.mp4")).unwrap(),
            PathBuf::from("/tmp/-safe.mp4")
        );
    }

    #[test]
    fn validate_video_codec_allowlist_rejects_arbitrary_flags() {
        for ok in [
            "libx264",
            " libx265 ",
            "h264_videotoolbox",
            "hevc_videotoolbox",
            "libvpx-vp9",
            "prores_ks",
            "libaom-av1",
            "libsvtav1",
            "ffv1",
            "mpeg4",
        ] {
            assert!(validate_video_codec(ok).is_ok(), "should allow {ok}");
        }
        for bad in [
            "",
            "-vf scale=1:1",
            "copy",
            "libx264 -y /etc/passwd",
            "unknown_codec",
        ] {
            assert!(validate_video_codec(bad).is_err(), "should reject {bad}");
        }

        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out.mp4");
        let opts = VideoUpscaleOptions {
            video_codec: "-f null".to_string(),
            ..VideoUpscaleOptions::default()
        };
        let err = match VideoPipeEncoder::spawn(&out, 16, 16, "24", None, &opts) {
            Ok(_) => panic!("expected invalid codec error"),
            Err(e) => e,
        };
        assert!(matches!(err, ImageError::InvalidInput(_)));
    }
}
