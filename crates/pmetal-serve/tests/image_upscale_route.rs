//! `POST /v1/images/upscale` against a stand-in upscaler: multipart upload,
//! JSON base64 upload, SSE streaming progress, `/v1/models`, and 503 readiness.

use std::io::Cursor;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine;
use image::{DynamicImage, GenericImageView as _, ImageFormat, Rgb, RgbImage};
use pmetal_image::postprocess::encode_image_bytes;
use pmetal_image::{TileProgress, UpscaleOptions, UpscaleReport};
use pmetal_serve::server::build_router_for;
use pmetal_serve::{ImageUpscaleEngine, ImageUpscaler, ModelSlot, ServeConfig, ServedModels};
use serde_json::{Value, json};
use tower::ServiceExt as _;

const MODEL: &str = "test-imagesr";

struct SeenCall {
    upscale_factor: u32,
    creativity: Option<u8>,
    format: ImageFormat,
}

struct MockUpscaler {
    seen: Arc<Mutex<Option<SeenCall>>>,
}

impl ImageUpscaler for MockUpscaler {
    fn upscale(
        &mut self,
        input_bytes: &[u8],
        format: ImageFormat,
        options: &UpscaleOptions,
        on_tile: &mut dyn FnMut(TileProgress),
    ) -> pmetal_image::Result<(Vec<u8>, UpscaleReport)> {
        *self.seen.lock().unwrap() = Some(SeenCall {
            upscale_factor: options.upscale_factor,
            creativity: options.creativity,
            format,
        });
        let img = image::load_from_memory(input_bytes).unwrap();
        let out_w = img.width() * options.upscale_factor.pow(options.recursive_passes as u32);
        let out_h = img.height() * options.upscale_factor.pow(options.recursive_passes as u32);
        on_tile(TileProgress {
            pass_index: 1,
            total_passes: options.recursive_passes,
            tile_index: 1,
            total_tiles: 2,
            elapsed_secs: 0.01,
        });
        on_tile(TileProgress {
            pass_index: options.recursive_passes,
            total_passes: options.recursive_passes,
            tile_index: 2,
            total_tiles: 2,
            elapsed_secs: 0.01,
        });
        let out = DynamicImage::ImageRgb8(RgbImage::from_pixel(out_w, out_h, Rgb([10, 20, 30])));
        let bytes = encode_image_bytes(&out, format, options.quality, None)?;
        Ok((
            bytes,
            UpscaleReport {
                input_size: (img.width(), img.height()),
                output_size: (out_w, out_h),
                upscale_factor: options.upscale_factor,
                timestep: 0.244,
                tiles: 2 * options.recursive_passes,
                passes: options.recursive_passes,
                elapsed_secs: 0.02,
                active_memory_bytes: 1024,
                profile: None,
            },
        ))
    }
}

fn tiny_png_bytes() -> Vec<u8> {
    let img = RgbImage::from_pixel(4, 4, Rgb([200, 100, 50]));
    let mut cur = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img)
        .write_to(&mut cur, ImageFormat::Png)
        .unwrap();
    cur.into_inner()
}

fn router(seen: &Arc<Mutex<Option<SeenCall>>>) -> axum::Router {
    let seen = Arc::clone(seen);
    let engine = ImageUpscaleEngine::spawn(MODEL, move || {
        Ok(Box::new(MockUpscaler { seen }) as Box<dyn ImageUpscaler>)
    })
    .unwrap();
    let models = ServedModels {
        image_upscale: Some(ModelSlot::ready(MODEL, engine)),
        ..ServedModels::default()
    };
    build_router_for(models, &ServeConfig::default())
}

#[tokio::test]
async fn json_b64_and_binary_multipart_and_sse_and_loading_503() {
    let seen = Arc::new(Mutex::new(None));
    let app = router(&seen);

    // 1. /v1/models lists our image model.
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["data"][0]["id"], MODEL);

    // 2. JSON base64 -> binary PNG + telemetry headers.
    let png = tiny_png_bytes();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let req_json = json!({
        "model": MODEL,
        "image": format!("data:image/png;base64,{b64}"),
        "upscale_factor": 2,
        "recursive": 2,
        "creativity": 5,
        "response_format": "png",
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/images/upscale")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get("content-type").unwrap(), "image/png");
    assert_eq!(resp.headers().get("x-pmetal-tiles").unwrap(), "4");
    assert_eq!(resp.headers().get("x-pmetal-passes").unwrap(), "2");
    assert_eq!(resp.headers().get("x-pmetal-timestep").unwrap(), "0.2440");
    let out_bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    let decoded = image::load_from_memory(&out_bytes).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (16, 16));
    {
        let s = seen.lock().unwrap();
        let c = s.as_ref().unwrap();
        assert_eq!(c.upscale_factor, 2);
        assert_eq!(c.creativity, Some(5));
        assert_eq!(c.format, ImageFormat::Png);
    }

    // 3. Multipart upload with b64_json output.
    let boundary = "----PMETALTESTBOUNDARY";
    let mut mp = Vec::new();
    mp.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"upscale_factor\"\r\n\r\n4\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nb64_json\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    mp.extend_from_slice(&png);
    mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/images/upscale")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let mp_body = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    let mp_json: Value = serde_json::from_slice(&mp_body).unwrap();
    assert_eq!(mp_json["meta"]["output_size"], json!([16, 16]));
    let out_b64 = mp_json["data"][0]["b64_json"]
        .as_str()
        .expect("b64_json image payload");
    let out_bytes = base64::engine::general_purpose::STANDARD
        .decode(out_b64)
        .expect("valid base64 output");
    let out_img = image::load_from_memory(&out_bytes).expect("valid encoded PNG");
    assert_eq!(out_img.dimensions(), (16, 16));
    assert_eq!(out_img.to_rgb8().get_pixel(0, 0).0, [10, 20, 30]);

    // 4. SSE streaming progress + complete event (parsed per event payload).
    let sse_json = json!({
        "model": MODEL,
        "image": b64,
        "upscale_factor": 2,
        "stream": true,
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/images/upscale")
                .header("content-type", "application/json")
                .body(Body::from(sse_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    let mut progress_frames: Vec<Value> = Vec::new();
    let mut complete_frames: Vec<Value> = Vec::new();
    let mut current_event = String::new();
    for line in sse_text.lines() {
        if let Some(ev) = line.strip_prefix("event:") {
            current_event = ev.trim().to_string();
        } else if let Some(data) = line.strip_prefix("data:") {
            let payload: Value = serde_json::from_str(data.trim()).expect("valid SSE JSON data");
            match current_event.as_str() {
                "progress" => progress_frames.push(payload),
                "complete" => complete_frames.push(payload),
                other => panic!("unexpected SSE event {other:?}: {payload}"),
            }
        }
    }
    assert_eq!(progress_frames.len(), 2, "{sse_text}");
    assert_eq!(progress_frames[0]["tile"], 1);
    assert_eq!(progress_frames[0]["total"], 2);
    assert_eq!(progress_frames[1]["tile"], 2);
    assert_eq!(complete_frames.len(), 1, "{sse_text}");
    assert_eq!(complete_frames[0]["width"], 8);
    assert_eq!(complete_frames[0]["height"], 8);
    assert!(complete_frames[0]["b64_json"].is_string());

    // 4b. Out-of-range recursive passes is rejected with 400.
    let bad_req = json!({
        "model": MODEL,
        "image": b64,
        "recursive": 99,
    });
    let bad_resp = app
        .oneshot(
            Request::post("/v1/images/upscale")
                .header("content-type", "application/json")
                .body(Body::from(bad_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

    // 5. 503 while loading.
    let loading_app = build_router_for(
        ServedModels {
            image_upscale: Some(ModelSlot::loading(MODEL)),
            ..ServedModels::default()
        },
        &ServeConfig::default(),
    );
    let resp = loading_app
        .oneshot(
            Request::post("/v1/images/upscale")
                .header("content-type", "application/json")
                .body(Body::from(sse_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}
