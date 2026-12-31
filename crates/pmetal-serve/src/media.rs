//! Images and videos in chat requests.
//!
//! A chat message's `content` may be a list of parts. Besides
//! `{"type": "text", "text": ...}`, the server reads:
//!
//! * `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`
//!   (OpenAI's form; `image_url` may also be the URL string itself, and the
//!   Responses API's `input_image` spelling is read the same way). The image
//!   is any format the `image` crate decodes: PNG, JPEG, WebP, GIF, BMP, TIFF.
//!   `detail` is accepted and has no effect: the checkpoint's own processor
//!   sets each image's resolution from its pixel budget, as the reference
//!   processor does.
//! * `{"type": "video", "video": [frame, ...]}` or
//!   `{"type": "video", "video": {"frames": [frame, ...], "fps": 30}}`, each
//!   frame a `data:image/...;base64,` URI. This is pmetal's own form, the same
//!   as a `/v1/systemone` record's videos: `fps` is the rate of the frames
//!   given, used to sample them to the processor's rate and to time-stamp them
//!   in the prompt; the reference processor assumes 24 when it is absent.
//!
//! `/v1/messages` image blocks (`{"type": "image", "source": {"type":
//! "base64", "media_type": ..., "data": ...}}`) are translated into the first
//! form by [`crate::anthropic`].
//!
//! Refused with a 400, by name: remote `http(s)` URLs (the server fetches
//! nothing on a client's behalf), file paths and every other URL scheme (the
//! server does not read its own disk for a client), video files (`video_url`:
//! decode the frames and send those), audio, and any other part type.
//!
//! Images are bounded before anything is decoded: at most [`MAX_IMAGE_PIXELS`]
//! each, [`MAX_REQUEST_PIXELS`] and [`MAX_MEDIA_ITEMS`] items in a request.
//!
//! Each image and video goes to the chat template as an item of its message,
//! where the client put it among the text, so the template places the model's
//! own placeholder exactly as the reference processor's `apply_chat_template`
//! does.

use std::collections::{HashMap, VecDeque};

use base64::Engine as _;
use pmetal_data::chat_templates::{ContentPart, Message};
use pmetal_data::glimmer_image::{GlimmerMedia, GlimmerTokens, GlimmerVideoProcessor};
use pmetal_data::qwen_vl_processing::{RgbImage, VideoFrames, decode_image};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{ServeError, ServeResult};
use crate::types::ChatMessage;

/// Bounds for [`VisionImageCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionCacheConfig {
    /// Maximum number of cached images.
    pub max_entries: usize,
    /// Maximum aggregate byte size of cached entries.
    pub max_bytes: usize,
}

impl Default for VisionCacheConfig {
    fn default() -> Self {
        Self {
            max_entries: 64,
            max_bytes: 128 * 1024 * 1024, // 128 MiB
        }
    }
}

/// Snapshot of [`VisionImageCache`] occupancy and hit-rate counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionCacheStats {
    pub entries: usize,
    pub bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// Hardened SHA-256-keyed bounded LRU cache for prepared/encoded vision payloads.
#[derive(Debug)]
pub struct VisionImageCache {
    config: VisionCacheConfig,
    entries: HashMap<[u8; 32], Vec<u8>>,
    order: VecDeque<[u8; 32]>,
    bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl VisionImageCache {
    /// Create a new bounded cache with `config`.
    pub fn new(config: VisionCacheConfig) -> Self {
        Self {
            config,
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Compute the SHA-256 cache key for raw image bytes or base64 payload.
    pub fn key_for(payload: &[u8]) -> [u8; 32] {
        Sha256::digest(payload).into()
    }

    fn touch(&mut self, key: &[u8; 32]) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
    }

    fn evict_one(&mut self) -> bool {
        let Some(oldest) = self.order.pop_front() else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&oldest) {
            self.bytes = self.bytes.saturating_sub(removed.len());
            self.evictions += 1;
            true
        } else {
            false
        }
    }

    /// Look up a cached prepared image by its SHA-256 key, updating LRU order.
    pub fn get(&mut self, key: &[u8; 32]) -> Option<&[u8]> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.touch(key);
            self.entries.get(key).map(Vec::as_slice)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert prepared bytes under `key`, evicting LRU entries as needed to stay
    /// within `max_entries` and `max_bytes`. Returns `false` if the single item
    /// exceeds `max_bytes` or caching is disabled.
    pub fn insert(&mut self, key: [u8; 32], value: Vec<u8>) -> bool {
        if self.config.max_entries == 0 || self.config.max_bytes == 0 {
            return false;
        }
        if value.len() > self.config.max_bytes {
            return false;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(prev.len());
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        }
        while self.entries.len() >= self.config.max_entries
            || self.bytes.saturating_add(value.len()) > self.config.max_bytes
        {
            if !self.evict_one() {
                break;
            }
        }
        self.bytes += value.len();
        self.entries.insert(key, value);
        self.order.push_back(key);
        true
    }

    /// Current cache statistics.
    pub fn stats(&self) -> VisionCacheStats {
        VisionCacheStats {
            entries: self.entries.len(),
            bytes: self.bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

/// Strategy for dividing a request's pixel budget across multiple images
/// (`--vision-image-share`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VisionImageShare {
    /// Divide evenly across all images in the request (capped by `MAX_IMAGE_PIXELS`).
    Auto,
    /// Fixed fraction `(0, 1]` of the total request pixel budget per image.
    Fixed(f32),
}

/// Parse a `--vision-image-share` specification (`"auto"` or `"fixed:<0..=1>"`).
pub fn parse_vision_image_share(raw: &str) -> Result<VisionImageShare, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed == "auto" {
        return Ok(VisionImageShare::Auto);
    }
    if let Some(rest) = trimmed.strip_prefix("fixed:") {
        let frac: f32 = rest
            .trim()
            .parse()
            .map_err(|_| format!("invalid --vision-image-share fixed value: {rest:?}"))?;
        if !frac.is_finite() || frac <= 0.0 || frac > 1.0 {
            return Err("--vision-image-share fixed fraction must be in (0, 1]".to_string());
        }
        return Ok(VisionImageShare::Fixed(frac));
    }
    Err(format!(
        "invalid --vision-image-share {raw:?}: expected `auto` or `fixed:<fraction>`"
    ))
}

/// Compute the per-image pixel ceiling under `share`.
pub fn per_image_pixel_budget(
    max_total_pixels: u64,
    num_images: usize,
    share: VisionImageShare,
) -> u64 {
    let raw = match share {
        VisionImageShare::Auto => max_total_pixels / (num_images.max(1) as u64),
        VisionImageShare::Fixed(frac) => {
            ((max_total_pixels as f64) * f64::from(frac)).round() as u64
        }
    };
    raw.clamp(1, MAX_IMAGE_PIXELS)
}

/// Filter requested TTS delivery control tags against an explicit allowlist
/// (`--allowed-controls`), returning `(accepted, rejected)`.
pub fn filter_tts_controls(requested: &[String], allowed: &[String]) -> (Vec<String>, Vec<String>) {
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    for ctrl in requested {
        let norm = ctrl.trim().to_ascii_lowercase();
        if norm.is_empty() {
            continue;
        }
        if allowed.iter().any(|a| a.trim().eq_ignore_ascii_case(&norm)) {
            accepted.push(norm);
        } else {
            rejected.push(norm);
        }
    }
    (accepted, rejected)
}

/// One image, video, or audio clip as the request sent it: base64 payloads,
/// not yet decoded.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// An image's base64 payload.
    Image(String),
    /// A video's frames (base64 payloads) and their frame rate.
    Video {
        frames: Vec<String>,
        fps: Option<f64>,
    },
    /// An encoded audio clip's base64 payload.
    Audio(String),
}

/// One image, video, or audio clip, decoded.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecodedMedia {
    Image(RgbImage),
    Video(VideoFrames),
    /// Mono 16 kHz audio samples in `[-1.0, 1.0]`.
    Audio(Vec<f32>),
}

/// A chat request split for a vision model: the messages as the chat template
/// takes them, and the media in prompt order.
#[derive(Debug)]
#[non_exhaustive]
pub struct ChatMedia {
    pub messages: Vec<Message>,
    pub media: Vec<MediaSource>,
}

/// Whether any message carries content parts other than text.
pub fn has_media(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| m.parts.is_some())
}

/// The chat template's view of a message.
pub(crate) fn template_message(message: &ChatMessage, parts: Option<Vec<ContentPart>>) -> Message {
    let mut out = match parts {
        Some(parts) => Message::with_parts(message.role.clone(), parts),
        None => Message::new(message.role.clone(), message.content.clone()),
    };
    out.tool_calls = message.tool_calls.clone().map(|calls| {
        calls
            .into_iter()
            .map(|mut call| {
                // OpenAI sends a call's arguments as a string of JSON; chat
                // templates iterate them as an object (`arguments|items`).
                if let Value::String(text) = &call.function.arguments {
                    if let Ok(object @ Value::Object(_)) = serde_json::from_str::<Value>(text) {
                        call.function.arguments = object;
                    }
                }
                call
            })
            .collect()
    });
    out.tool_call_id = message.tool_call_id.clone();
    out.reasoning_content = message.reasoning_content.clone();
    out
}

/// Validate every message's parts and split the request into template
/// messages and media. Errors name the offending part.
pub fn split_messages(messages: &[ChatMessage]) -> ServeResult<ChatMedia> {
    let mut media = Vec::new();
    let messages = messages
        .iter()
        .enumerate()
        .map(|(i, message)| {
            let Some(raw) = message.parts.as_ref() else {
                return Ok(template_message(message, None));
            };
            let parts = raw
                .iter()
                .enumerate()
                .map(|(j, part)| parse_part(part, &format!("messages[{i}].content[{j}]")))
                .collect::<ServeResult<Vec<_>>>()?;
            let template_parts = parts
                .into_iter()
                .map(|part| match part {
                    Parsed::Text(text) => ContentPart::Text(text),
                    Parsed::Media(source) => {
                        let part = match source {
                            MediaSource::Image(_) => ContentPart::Image,
                            MediaSource::Video { .. } => ContentPart::Video,
                            MediaSource::Audio(_) => ContentPart::Audio,
                        };
                        media.push(source);
                        part
                    }
                })
                .collect();
            Ok(template_message(message, Some(template_parts)))
        })
        .collect::<ServeResult<Vec<_>>>()?;
    Ok(ChatMedia { messages, media })
}

enum Parsed {
    Text(String),
    Media(MediaSource),
}

fn bad(at: &str, message: impl std::fmt::Display) -> ServeError {
    ServeError::BadRequest(format!("{at}: {message}"))
}

fn parse_part(part: &Value, at: &str) -> ServeResult<Parsed> {
    let kind = part
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(at, "a content part needs a string \"type\""))?;
    match kind {
        "text" => part
            .get("text")
            .and_then(Value::as_str)
            .map(|text| Parsed::Text(text.to_owned()))
            .ok_or_else(|| bad(at, "a text part needs a string \"text\"")),
        // `input_image` is the Responses API's spelling, `image_url` holding
        // the URL itself; some clients send it here too. `detail` is accepted
        // and has no effect: the checkpoint's processor sets the resolution.
        "image_url" | "input_image" => {
            let url = match part.get("image_url") {
                Some(Value::String(url)) => url.as_str(),
                Some(Value::Object(image)) => image
                    .get("url")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad(at, "image_url needs a string \"url\""))?,
                _ if part.get("file_id").is_some() => {
                    return Err(bad(
                        at,
                        "uploaded files are not supported; send the image inline as a \
                         data:image/...;base64,... URI",
                    ));
                }
                _ => return Err(bad(at, format!("an {kind} part needs an \"image_url\""))),
            };
            Ok(Parsed::Media(MediaSource::Image(image_payload(url, at)?)))
        }
        "video" => {
            let (frames, fps) = match part.get("video") {
                Some(Value::Array(frames)) => (frames, None),
                Some(Value::Object(video)) => {
                    let frames = video
                        .get("frames")
                        .and_then(Value::as_array)
                        .ok_or_else(|| bad(at, "video.frames must be a list of frames"))?;
                    let fps = match video.get("fps") {
                        None | Some(Value::Null) => None,
                        Some(fps) => Some(
                            fps.as_f64()
                                .filter(|fps| fps.is_finite() && *fps > 0.0)
                                .ok_or_else(|| bad(at, "video.fps must be a positive number"))?,
                        ),
                    };
                    (frames, fps)
                }
                Some(Value::String(_)) => {
                    return Err(bad(
                        at,
                        "video files are not decoded; send the video's frames as a list of \
                         data:image/...;base64 URIs",
                    ));
                }
                _ => {
                    return Err(bad(
                        at,
                        "a video part needs \"video\": a list of frames, or {\"frames\": [...], \
                         \"fps\": ...}",
                    ));
                }
            };
            if frames.is_empty() {
                return Err(bad(at, "a video needs at least one frame"));
            }
            let frames = frames
                .iter()
                .enumerate()
                .map(|(k, frame)| {
                    let at = format!("{at}.video.frames[{k}]");
                    let url = frame
                        .as_str()
                        .ok_or_else(|| bad(&at, "a frame must be a data:image/...;base64 URI"))?;
                    image_payload(url, &at)
                })
                .collect::<ServeResult<Vec<_>>>()?;
            Ok(Parsed::Media(MediaSource::Video { frames, fps }))
        }
        "video_url" => Err(bad(
            at,
            "video files are not decoded; send the video's frames as a \"video\" part \
             ({\"type\": \"video\", \"video\": [data:image/...;base64 URIs]})",
        )),
        "input_audio" => {
            let data = part
                .get("input_audio")
                .and_then(|v| v.get("data"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    bad(
                        at,
                        "an input_audio part needs \"input_audio\": {\"data\": \"<base64>\"}",
                    )
                })?;
            Ok(Parsed::Media(MediaSource::Audio(data.to_owned())))
        }
        "audio_url" | "audio" => {
            let url = match part.get("audio_url").or_else(|| part.get("audio")) {
                Some(Value::String(url)) => url.as_str(),
                Some(Value::Object(obj)) => obj
                    .get("url")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad(at, format!("{kind} needs a string \"url\"")))?,
                _ => return Err(bad(at, format!("an {kind} part needs an \"audio_url\""))),
            };
            Ok(Parsed::Media(MediaSource::Audio(audio_payload(url, at)?)))
        }
        other => Err(bad(at, format!("unsupported content part type {other:?}"))),
    }
}

/// The base64 payload of an image URL, which must be a
/// `data:image/<format>;base64,<payload>` URI.
fn image_payload(url: &str, at: &str) -> ServeResult<String> {
    let url = url.trim();
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Err(bad(
            at,
            "remote image URLs are not fetched; send the image inline as a \
             data:image/...;base64,... URI",
        ));
    }
    let Some(uri) = url.strip_prefix("data:") else {
        return Err(bad(
            at,
            "an image must be a data:image/...;base64,... URI; the server does not read file \
             paths or other URL schemes",
        ));
    };
    let (header, payload) = uri
        .split_once(',')
        .ok_or_else(|| bad(at, "malformed data URI: no ',' before the payload"))?;
    let mut fields = header.split(';');
    let mime = fields.next().unwrap_or_default();
    if !mime.to_ascii_lowercase().starts_with("image/") {
        return Err(bad(
            at,
            format!("a data URI for an image must have an image/* media type, got {mime:?}"),
        ));
    }
    if !fields.any(|field| field.eq_ignore_ascii_case("base64")) {
        return Err(bad(
            at,
            "the image data URI must be base64-encoded (;base64,)",
        ));
    }
    if payload.trim().is_empty() {
        return Err(bad(at, "the image data URI has no payload"));
    }
    Ok(payload.to_owned())
}

/// The base64 payload of an audio URL, which must be a
/// `data:audio/<format>;base64,<payload>` URI.
fn audio_payload(url: &str, at: &str) -> ServeResult<String> {
    let url = url.trim();
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Err(bad(
            at,
            "remote audio URLs are not fetched; send the audio inline as a \
             data:audio/...;base64,... URI or input_audio part",
        ));
    }
    let Some(uri) = url.strip_prefix("data:") else {
        return Err(bad(
            at,
            "audio must be a data:audio/...;base64,... URI; the server does not read file \
             paths or other URL schemes",
        ));
    };
    let (header, payload) = uri
        .split_once(',')
        .ok_or_else(|| bad(at, "malformed data URI: no ',' before the payload"))?;
    let mut fields = header.split(';');
    let mime = fields.next().unwrap_or_default();
    if !mime.to_ascii_lowercase().starts_with("audio/") {
        return Err(bad(
            at,
            format!("a data URI for audio must have an audio/* media type, got {mime:?}"),
        ));
    }
    if !fields.any(|field| field.eq_ignore_ascii_case("base64")) {
        return Err(bad(
            at,
            "the audio data URI must be base64-encoded (;base64,)",
        ));
    }
    if payload.trim().is_empty() {
        return Err(bad(at, "the audio data URI has no payload"));
    }
    Ok(payload.to_owned())
}

/// The largest encoded audio clip the server accepts (32 MiB decoded).
pub const MAX_AUDIO_BYTES: usize = 32 * 1024 * 1024;

/// The largest image the server decodes, in pixels (50 megapixels: 7000 by
/// 7000). A PNG a few kilobytes long can declare far more, and decoding it
/// would take gigabytes.
pub const MAX_IMAGE_PIXELS: u64 = 50_000_000;

/// The most pixels all the images and video frames of one request may hold
/// together (decoded, they take three bytes each).
pub const MAX_REQUEST_PIXELS: u64 = 200_000_000;

/// The most images and video frames in one request.
pub const MAX_MEDIA_ITEMS: usize = 512;

/// An image's bytes and what its header says of its size.
struct Encoded {
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    pixels: u64,
}

/// Decode a payload's base64 and read the image's dimensions from its
/// header, refusing one over [`MAX_IMAGE_PIXELS`] before any of it is
/// decoded.
fn decode_base64_payload(payload: &str, what: &str) -> ServeResult<Vec<u8>> {
    let compact: String;
    let payload = if payload.chars().any(char::is_whitespace) {
        compact = payload.chars().filter(|c| !c.is_whitespace()).collect();
        compact.as_str()
    } else {
        payload
    };
    base64::engine::general_purpose::STANDARD
        .decode(payload.as_bytes())
        .map_err(|e| bad(what, format!("invalid base64: {e}")))
}

fn read_header(payload: &str, what: &str) -> ServeResult<Encoded> {
    let bytes = decode_base64_payload(payload, what)?;
    let (width, height) = image::ImageReader::new(std::io::Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| bad(what, format!("could not decode image: {e}")))?
        .into_dimensions()
        .map_err(|e| bad(what, format!("could not decode image: {e}")))?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(bad(
            what,
            format!(
                "the image is {width}x{height}; the server decodes images of at most \
                 {} megapixels",
                MAX_IMAGE_PIXELS / 1_000_000
            ),
        ));
    }
    Ok(Encoded {
        bytes,
        width,
        height,
        pixels,
    })
}

enum EncodedMedia {
    Image(usize, Encoded),
    Video(usize, Vec<Encoded>, Option<f64>),
    Audio(usize, Vec<u8>),
}

fn checked_media(sources: &[MediaSource]) -> ServeResult<Vec<EncodedMedia>> {
    let items: usize = sources
        .iter()
        .map(|source| match source {
            MediaSource::Image(_) => 1,
            MediaSource::Video { frames, .. } => frames.len(),
            MediaSource::Audio(_) => 1,
        })
        .sum();
    if items > MAX_MEDIA_ITEMS {
        return Err(ServeError::BadRequest(format!(
            "the request holds {items} media items; the most is {MAX_MEDIA_ITEMS}"
        )));
    }
    // Headers first: the whole request's size is known before any decode.
    let mut images = 0;
    let mut videos = 0;
    let mut audios = 0;
    let mut total_pixels = 0u64;
    let mut encoded = Vec::with_capacity(sources.len());
    for source in sources {
        match source {
            MediaSource::Image(payload) => {
                images += 1;
                let image = read_header(payload, &format!("image {images}"))?;
                total_pixels += image.pixels;
                encoded.push(EncodedMedia::Image(images, image));
            }
            MediaSource::Video { frames, fps } => {
                videos += 1;
                let mut video = Vec::with_capacity(frames.len());
                for (k, frame) in frames.iter().enumerate() {
                    let image = read_header(frame, &format!("video {videos}, frame {k}"))?;
                    total_pixels += image.pixels;
                    video.push(image);
                }
                encoded.push(EncodedMedia::Video(videos, video, *fps));
            }
            MediaSource::Audio(payload) => {
                audios += 1;
                let what = format!("audio {audios}");
                let bytes = decode_base64_payload(payload, &what)?;
                if bytes.len() > MAX_AUDIO_BYTES {
                    return Err(bad(
                        &what,
                        format!(
                            "audio payload is {} bytes; the maximum is {MAX_AUDIO_BYTES}",
                            bytes.len()
                        ),
                    ));
                }
                encoded.push(EncodedMedia::Audio(audios, bytes));
            }
        }
        if total_pixels > MAX_REQUEST_PIXELS {
            return Err(ServeError::BadRequest(format!(
                "the images and video frames of the request hold more than {} megapixels in \
                 all; the server decodes at most that",
                MAX_REQUEST_PIXELS / 1_000_000
            )));
        }
    }
    Ok(encoded)
}

/// Global bounded LRU cache of decoded RGB image buffers shared across VLM turns.
fn global_vision_cache() -> &'static std::sync::Mutex<VisionImageCache> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<VisionImageCache>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(VisionImageCache::new(VisionCacheConfig::default())))
}

/// Snapshot of the shared [`VisionImageCache`] used across VLM requests.
pub fn vision_cache_stats() -> VisionCacheStats {
    global_vision_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats()
}

fn encode_cached_rgb(img: &RgbImage) -> Vec<u8> {
    let raw = img.as_raw();
    let mut buf = Vec::with_capacity(8 + raw.len());
    buf.extend_from_slice(&img.width().to_le_bytes());
    buf.extend_from_slice(&img.height().to_le_bytes());
    buf.extend_from_slice(raw);
    buf
}

fn decode_cached_rgb(buf: &[u8]) -> Option<RgbImage> {
    if buf.len() < 8 {
        return None;
    }
    let w = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let h = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(3)?;
    if buf.len() != 8 + expected {
        return None;
    }
    RgbImage::from_raw(w, h, buf[8..].to_vec())
}

fn decode_image_cached(bytes: &[u8]) -> Result<RgbImage, String> {
    let key = VisionImageCache::key_for(bytes);
    if let Ok(mut cache) = global_vision_cache().lock()
        && let Some(hit) = cache.get(&key)
        && let Some(img) = decode_cached_rgb(hit)
    {
        return Ok(img);
    }
    let img = decode_image(bytes).map_err(|e| e.to_string())?;
    if let Ok(mut cache) = global_vision_cache().lock() {
        cache.insert(key, encode_cached_rgb(&img));
    }
    Ok(img)
}

/// Decode every image and video frame, reusing cached decoded RGB buffers
/// across VLM turns via [`VisionImageCache`]. CPU work, for the blocking pool.
///
/// What a request may ask for is bounded before anything is decoded: at most
/// [`MAX_MEDIA_ITEMS`] images and frames, each at most [`MAX_IMAGE_PIXELS`],
/// [`MAX_REQUEST_PIXELS`] in all.
pub fn decode_media(sources: &[MediaSource]) -> ServeResult<Vec<DecodedMedia>> {
    checked_media(sources)?
        .into_iter()
        .map(|source| match source {
            EncodedMedia::Image(i, image) => decode_image_cached(&image.bytes)
                .map(DecodedMedia::Image)
                .map_err(|e| bad(&format!("image {i}"), e)),
            EncodedMedia::Video(i, raw, fps) => {
                let frames = raw
                    .into_iter()
                    .enumerate()
                    .map(|(k, frame)| {
                        decode_image_cached(&frame.bytes)
                            .map_err(|e| bad(&format!("video {i}, frame {k}"), e))
                    })
                    .collect::<ServeResult<Vec<_>>>()?;
                Ok(DecodedMedia::Video(VideoFrames { frames, fps }))
            }
            EncodedMedia::Audio(i, bytes) => {
                let what = format!("audio {i}");
                #[cfg(feature = "speech")]
                {
                    let samples = pmetal_speech::stt::audio::clip_from_bytes(&bytes, 600.0)
                        .map_err(|e| bad(&what, format!("could not decode audio: {e}")))?;
                    Ok(DecodedMedia::Audio(samples))
                }
                #[cfg(not(feature = "speech"))]
                {
                    let _ = bytes;
                    Err(bad(
                        &what,
                        "audio decoding requires building pmetal-serve with --features speech",
                    ))
                }
            }
        })
        .collect()
}

/// Header-only media for context validation. Each selected frame retains
/// its original source index for diagnostics during decoding.
pub(crate) struct GlimmerMediaPlan(Vec<GlimmerMedia<(usize, Encoded)>>);

impl GlimmerMediaPlan {
    pub(crate) fn expand(&self, text: &str) -> Result<String, pmetal_runtime::compat::Exception> {
        GlimmerMedia::expand(text, &self.0)
    }
    /// Only an admitted plan can enter the blocking pixel decoder.
    pub(crate) fn admit(
        self,
        tokens: GlimmerTokens,
        ids: &[u32],
        context: usize,
    ) -> ServeResult<AdmittedGlimmerMedia> {
        GlimmerMedia::validate_prompt(&self.0, tokens, ids)
            .map_err(|e| ServeError::BadRequest(e.to_string()))?;
        crate::engine::InferenceEngine::room_after_in_context(ids.len(), context)?;
        Ok(AdmittedGlimmerMedia(self))
    }
    #[cfg(test)]
    fn selected_frame_count(&self) -> usize {
        self.0.iter().map(GlimmerMedia::frame_count).sum()
    }
}

/// Phase 1: validate every source header and request limit, select video frame
/// indices, and retain compressed bytes only for selected frames without
/// decoding any RGB pixels.
pub(crate) fn plan_glimmer_media(
    sources: &[MediaSource],
    path: &std::path::Path,
    tokens: GlimmerTokens,
) -> ServeResult<GlimmerMediaPlan> {
    let has_video = sources
        .iter()
        .any(|s| matches!(s, MediaSource::Video { .. }));
    let processor = has_video
        .then(|| GlimmerVideoProcessor::for_video(path, tokens))
        .transpose()
        .map_err(|e| bad("video", e))?;
    let mut items = Vec::with_capacity(sources.len());
    for source in checked_media(sources)? {
        let item = match source {
            EncodedMedia::Image(index, encoded) => {
                let dims = (encoded.width, encoded.height);
                GlimmerMedia::plan_image((index, encoded), dims)
                    .map_err(|e| bad(&format!("image {index}"), e))?
            }
            EncodedMedia::Video(index, raw, fps) => processor
                .as_ref()
                .expect("checked video sources")
                .plan_video(raw, fps, |frame| (frame.width, frame.height))
                .map_err(|e| bad(&format!("video {index}"), e))?,
            EncodedMedia::Audio(index, _) => {
                return Err(bad(
                    &format!("audio {index}"),
                    "audio inputs are not supported by this vision model",
                ));
            }
        };
        items.push(item);
    }
    Ok(GlimmerMediaPlan(items))
}

pub(crate) struct AdmittedGlimmerMedia(GlimmerMediaPlan);

/// Phase 2: decode RGB pixel buffers only for the frames selected by
/// [`plan_glimmer_media`].
pub(crate) fn decode_glimmer_selected(
    plan: AdmittedGlimmerMedia,
) -> ServeResult<Vec<GlimmerMedia>> {
    decode_glimmer_selected_with(plan.0, |b| decode_image(b).map_err(|e| e.to_string()))
}

fn decode_glimmer_selected_with(
    plan: GlimmerMediaPlan,
    mut decode: impl FnMut(&[u8]) -> Result<RgbImage, String>,
) -> ServeResult<Vec<GlimmerMedia>> {
    use pmetal_runtime::compat::Exception;
    let (mut images, mut videos) = (0, 0);
    plan.0
        .into_iter()
        .map(|item| {
            let video = item.is_video();
            let (kind, index) = if video {
                videos += 1;
                ("video", videos)
            } else {
                images += 1;
                ("image", images)
            };
            item.decode_pixels(|(frame_idx, frame)| {
                decode(&frame.bytes).map_err(|e| {
                    if video {
                        Exception::custom(format!("frame {frame_idx}: {e}"))
                    } else {
                        Exception::custom(e)
                    }
                })
            })
            .map_err(|e| bad(&format!("{kind} {index}"), e))
        })
        .collect()
}

/// Apply the same request limits to every source frame, including frames
/// discarded by temporal sampling. Only selected frames need RGB buffers.
#[cfg(test)]
pub(crate) fn decode_glimmer_media(
    sources: &[MediaSource],
    path: &std::path::Path,
    tokens: GlimmerTokens,
) -> ServeResult<Vec<GlimmerMedia>> {
    let plan = plan_glimmer_media(sources, path, tokens)?;
    decode_glimmer_selected(AdmittedGlimmerMedia(plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn png_base64(width: u32, height: u32) -> String {
        let image = RgbImage::from_pixel(width, height, image::Rgb([200, 10, 10]));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(image)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    fn message(value: Value) -> ChatMessage {
        serde_json::from_value(value).unwrap()
    }

    fn bad_request(result: ServeResult<ChatMedia>) -> String {
        match result {
            Err(ServeError::BadRequest(message)) => message,
            other => panic!("expected a 400, got {other:?}"),
        }
    }

    #[test]
    fn string_and_text_only_content_carry_no_parts() {
        let plain = message(json!({"role": "user", "content": "hi"}));
        assert_eq!(plain.content, "hi");
        assert!(plain.parts.is_none());
        let texts = message(json!({"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}
        ]}));
        assert_eq!(texts.content, "ab");
        assert!(texts.parts.is_none());
        let null = message(json!({"role": "assistant", "content": null}));
        assert_eq!(null.content, "");
        assert!(!has_media(&[plain, texts, null]));
    }

    #[test]
    fn images_and_videos_keep_their_place_among_the_text() {
        let png = png_base64(3, 2);
        let messages = [
            message(json!({"role": "system", "content": "be brief"})),
            message(json!({"role": "user", "content": [
                {"type": "text", "text": "compare "},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}"), "detail": "high"}},
                {"type": "text", "text": " with"},
                {"type": "video", "video": {"frames": [format!("data:image/png;base64,{png}")], "fps": 2}},
                {"type": "input_image", "image_url": format!("data:image/PNG;charset=x;base64,{png}")}
            ]})),
        ];
        assert!(has_media(&messages));
        let split = split_messages(&messages).unwrap();
        assert!(split.messages[0].parts.is_none());
        assert_eq!(
            split.messages[1].parts.as_deref().unwrap(),
            [
                ContentPart::Text("compare ".into()),
                ContentPart::Image,
                ContentPart::Text(" with".into()),
                ContentPart::Video,
                ContentPart::Image,
            ]
        );
        assert_eq!(split.messages[1].content, "compare  with");
        assert_eq!(
            split.media,
            [
                MediaSource::Image(png.clone()),
                MediaSource::Video {
                    frames: vec![png.clone()],
                    fps: Some(2.0)
                },
                MediaSource::Image(png.clone()),
            ]
        );
        let decoded = decode_media(&split.media).unwrap();
        match &decoded[0] {
            DecodedMedia::Image(image) => assert_eq!(image.dimensions(), (3, 2)),
            other => panic!("{other:?}"),
        }
        match &decoded[1] {
            DecodedMedia::Video(video) => {
                assert_eq!(video.frames.len(), 1);
                assert_eq!(video.fps, Some(2.0));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn unreadable_sources_are_refused_by_name() {
        let png = png_base64(2, 2);
        let cases = [
            (
                json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
                "remote image URLs are not fetched",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": "HTTP://example.com/a.png"}}),
                "remote image URLs are not fetched",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": "/etc/passwd"}}),
                "does not read file paths",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}),
                "does not read file paths",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": png.clone()}}),
                "does not read file paths",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": format!("data:text/plain;base64,{png}")}}),
                "image/* media type",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": "data:image/png,rawbytes"}}),
                "base64-encoded",
            ),
            (
                json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}),
                "no payload",
            ),
            (
                json!({"type": "image_url"}),
                "an image_url part needs an \"image_url\"",
            ),
            (
                json!({"type": "input_image", "file_id": "file-abc"}),
                "uploaded files are not supported",
            ),
            (
                json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}),
                "video files are not decoded",
            ),
            (
                json!({"type": "video", "video": "clip.mp4"}),
                "video files are not decoded",
            ),
            (json!({"type": "video", "video": []}), "at least one frame"),
            (
                json!({"type": "video", "video": {"frames": [format!("data:image/png;base64,{png}")], "fps": 0}}),
                "fps must be a positive number",
            ),
            (
                json!({"type": "video", "video": ["https://example.com/f.png"]}),
                "video.frames[0]: remote image URLs",
            ),
            (
                json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
                "remote audio URLs",
            ),
            (
                json!({"type": "audio_url", "audio_url": {"url": "/etc/passwd"}}),
                "data:audio/",
            ),
            (
                json!({"type": "input_audio", "input_audio": {}}),
                "input_audio",
            ),
            (
                json!({"type": "file", "file": {}}),
                "unsupported content part type \"file\"",
            ),
            (json!({"text": "untyped"}), "needs a string \"type\""),
        ];
        for (part, expected) in cases {
            let messages = [message(json!({"role": "user", "content": [part.clone()]}))];
            let error = bad_request(split_messages(&messages));
            assert!(
                error.starts_with("messages[0].content[0]") && error.contains(expected),
                "{part}: {error}"
            );
        }
    }

    #[test]
    fn parses_input_audio_and_audio_url_and_rejects_bad_base64() {
        let messages = [message(json!({
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,BBBB"}},
                {"type": "text", "text": "transcribe"}
            ]
        }))];
        let chat = split_messages(&messages).expect("valid audio parts parse");
        assert_eq!(
            chat.messages[0].parts.as_deref(),
            Some(
                &[
                    ContentPart::Audio,
                    ContentPart::Audio,
                    ContentPart::Text("transcribe".into()),
                ][..]
            )
        );
        assert_eq!(
            chat.media,
            vec![
                MediaSource::Audio("AAAA".into()),
                MediaSource::Audio("BBBB".into()),
            ]
        );

        let err = match decode_media(&[MediaSource::Audio("!!!".into())]) {
            Err(ServeError::BadRequest(message)) => message,
            other => panic!("expected bad request, got {other:?}"),
        };
        assert!(err.contains("invalid base64"), "{err}");
    }

    /// A grayscale PNG of `width` by `height`: tiny to send, large to decode.
    fn gray_png(width: u32, height: u32) -> String {
        let image = image::GrayImage::new(width, height);
        let mut bytes = Vec::new();
        image::DynamicImage::ImageLuma8(image)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    /// An image that declares more pixels than the server decodes is refused
    /// from its header, and so is a request whose images add up to more.
    #[test]
    fn media_is_bounded_before_it_is_decoded() {
        let refused = |sources: &[MediaSource]| match decode_media(sources) {
            Err(ServeError::BadRequest(message)) => message,
            other => panic!("expected a 400, got {other:?}"),
        };
        let huge = [MediaSource::Image(gray_png(9000, 9000))];
        assert!(
            refused(&huge).contains("at most 50 megapixels"),
            "{}",
            refused(&huge)
        );

        // Four images of 36 megapixels are inside every limit; six are over
        // the request's 200.
        let big = gray_png(6000, 6000);
        let four = vec![MediaSource::Image(big.clone()); 4];
        assert_eq!(decode_media(&four).unwrap().len(), 4);
        let six = vec![MediaSource::Image(big); 6];
        assert!(
            refused(&six).contains("200 megapixels"),
            "{}",
            refused(&six)
        );

        // And a request of too many frames.
        let frame = png_base64(2, 2);
        let many = [MediaSource::Video {
            frames: vec![frame; MAX_MEDIA_ITEMS + 1],
            fps: None,
        }];
        assert!(
            refused(&many).contains("the most is 512"),
            "{}",
            refused(&many)
        );
    }

    #[test]
    fn glimmer_checks_skipped_headers_and_keeps_source_timestamps() {
        let dir = tempfile::tempdir().unwrap();
        let image = png_base64(28, 28);
        let still = MediaSource::Image(image.clone());
        let tokens = pmetal_data::glimmer_image::GlimmerTokens {
            image: 30,
            video: Some(31),
        };
        let invalid = [
            MediaSource::Image("!!!".into()),
            MediaSource::Video {
                frames: vec!["!!!".into()],
                fps: None,
            },
        ];
        for (video, reason) in [
            (None, "video_token_id"),
            (Some(31), "processor_config.json"),
        ] {
            assert!(
                matches!(decode_glimmer_media(&invalid,dir.path(),pmetal_data::glimmer_image::GlimmerTokens { video,..tokens }),
                Err(ServeError::BadRequest(msg)) if msg.contains(reason))
            );
        }
        // Still-only requests do not require a video processor.
        assert!(decode_glimmer_media(std::slice::from_ref(&still), dir.path(), tokens).is_ok());
        let path = dir.path().join("processor_config.json");
        let valid =
            include_str!("../../pmetal-models/tests/fixtures/glimmer-vision/processor_config.json");
        let mut incompatible: serde_json::Value = serde_json::from_str(valid).unwrap();
        incompatible["video_processor"]["patch_size"] = json!(16);
        std::fs::write(&path, incompatible.to_string()).unwrap();
        assert!(matches!(decode_glimmer_media(&invalid,dir.path(),tokens),
            Err(ServeError::BadRequest(msg)) if msg.contains("unsupported Glimmer video processor")));
        std::fs::write(path, valid).unwrap();
        let video = |frames| MediaSource::Video {
            frames,
            fps: Some(24.),
        };
        let mut frames = vec![image.clone(); 48];
        let parts =
            decode_glimmer_media(&[still, video(frames.clone())], dir.path(), tokens).unwrap();
        assert_eq!(parts[1].groups(), 2);
        let text = GlimmerMedia::expand("<|patch|><|video|>", &parts).unwrap();
        assert!(text.contains("Time: 1.3s<|video|>"));
        frames[1] = "!!!".into();
        assert!(
            matches!(decode_glimmer_media(&[video(frames)], dir.path(),tokens),
            Err(ServeError::BadRequest(msg)) if msg.contains("video 1, frame 1: invalid base64"))
        );
        assert!(
            matches!(decode_glimmer_media(&[video(vec![image; MAX_MEDIA_ITEMS + 1])], dir.path(),tokens),
            Err(ServeError::BadRequest(msg)) if msg.contains("the most is 512"))
        );
    }

    #[test]
    fn glimmer_plan_rejects_over_context_with_zero_rgb_decodes() {
        let dir = tempfile::tempdir().unwrap();
        let valid =
            include_str!("../../pmetal-models/tests/fixtures/glimmer-vision/processor_config.json");
        std::fs::write(dir.path().join("processor_config.json"), valid).unwrap();
        let tokens = pmetal_data::glimmer_image::GlimmerTokens {
            image: 30,
            video: Some(31),
        };
        let image = png_base64(28, 28);
        let sources = [
            MediaSource::Image(image.clone()),
            MediaSource::Video {
                frames: vec![image; 48],
                fps: Some(24.),
            },
        ];

        let plan = plan_glimmer_media(&sources, dir.path(), tokens).unwrap();
        let expanded = plan.expand("<|patch|><|video|>").unwrap();
        let expected_selected = plan.selected_frame_count();
        assert_eq!(expected_selected, 5); // 1 still + 4 sampled video frames

        // Confirm header-only expansion matches full GlimmerMedia::expand verbatim.
        let full_items = decode_glimmer_media(&sources, dir.path(), tokens).unwrap();
        assert_eq!(
            expanded,
            GlimmerMedia::expand("<|patch|><|video|>", &full_items).unwrap()
        );

        // One ID per media placeholder. Real prompts also carry text.
        let mut ids = vec![tokens.image; expanded.matches("<|patch|>").count()];
        ids.extend(std::iter::repeat_n(
            tokens.video.unwrap(),
            expanded.matches("<|video|>").count(),
        ));
        let decoded = std::cell::Cell::new(0);
        let gate = |plan: GlimmerMediaPlan, context| {
            let admitted = plan.admit(tokens, &ids, context)?;
            decode_glimmer_selected_with(admitted.0, |bytes| {
                decoded.set(decoded.get() + 1);
                decode_image(bytes).map_err(|e| e.to_string())
            })
        };
        assert!(matches!(
            gate(plan, ids.len()),
            Err(ServeError::ContextLength(_))
        ));
        assert_eq!(decoded.get(), 0);
        let plan_ok = plan_glimmer_media(&sources, dir.path(), tokens).unwrap();
        let items = gate(plan_ok, ids.len() + 1).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(decoded.get(), expected_selected);
    }

    #[test]
    fn glimmer_rejects_pixels_that_disagree_with_planned_dimensions() {
        let plan = GlimmerMedia::plan_image((), (28, 28)).unwrap();
        let err = plan
            .decode_pixels(|()| Ok(RgbImage::new(56, 28)))
            .unwrap_err();
        assert!(err.to_string().contains("dimensions changed"));
    }

    #[test]
    fn undecodable_payloads_are_bad_requests() {
        let not_base64 = [MediaSource::Image("!!!".into())];
        assert!(matches!(
            decode_media(&not_base64),
            Err(ServeError::BadRequest(message)) if message.contains("image 1: invalid base64")
        ));
        let not_an_image = [MediaSource::Image(
            base64::engine::general_purpose::STANDARD.encode(b"plain text"),
        )];
        assert!(matches!(
            decode_media(&not_an_image),
            Err(ServeError::BadRequest(message)) if message.contains("could not decode image")
        ));
    }

    #[test]
    fn vision_lru_cache_enforces_bytes_and_eviction_order() {
        let mut cache = VisionImageCache::new(VisionCacheConfig {
            max_entries: 3,
            max_bytes: 10,
        });
        let k1 = VisionImageCache::key_for(b"img-1");
        let k2 = VisionImageCache::key_for(b"img-2");
        let k3 = VisionImageCache::key_for(b"img-3");
        assert!(cache.insert(k1, vec![1; 4]));
        assert!(cache.insert(k2, vec![2; 4]));
        // Oversized single item is rejected without corrupting existing entries.
        assert!(!cache.insert(k3, vec![3; 12]));
        // Touch k1 so k2 becomes least-recently used.
        assert_eq!(cache.get(&k1), Some(&[1u8; 4][..]));
        // Inserting 4 bytes evicts k2 (LRU), leaving k1 + k3 (8 bytes <= 10).
        assert!(cache.insert(k3, vec![3; 4]));
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
        let st = cache.stats();
        assert_eq!(st.entries, 2);
        assert_eq!(st.bytes, 8);
        assert_eq!(st.evictions, 1);
    }

    #[test]
    fn image_share_budget_and_tts_control_allowlist_work() {
        assert_eq!(
            parse_vision_image_share("auto").unwrap(),
            VisionImageShare::Auto
        );
        let fixed = parse_vision_image_share("fixed:0.25").unwrap();
        assert_eq!(fixed, VisionImageShare::Fixed(0.25));
        assert!(parse_vision_image_share("fixed:0").is_err());
        assert!(parse_vision_image_share("fixed:1.5").is_err());
        assert_eq!(per_image_pixel_budget(200_000_000, 4, fixed), 50_000_000);
        assert_eq!(
            per_image_pixel_budget(200_000_000, 4, VisionImageShare::Auto),
            50_000_000
        );

        let (ok, bad) = filter_tts_controls(
            &["Laugh".into(), "Shell".into(), "whisper".into()],
            &["laugh".into(), "whisper".into()],
        );
        assert_eq!(ok, vec!["laugh", "whisper"]);
        assert_eq!(bad, vec!["shell"]);
    }
}
