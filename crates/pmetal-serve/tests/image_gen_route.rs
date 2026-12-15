//! `POST /v1/images/generations` and `POST /v1/images/edits` integration tests.

use std::io::Cursor;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use pmetal_image::FluxGenerationOptions;
use pmetal_serve::server::build_router_for;
use pmetal_serve::{ImageGenEngine, ImageGenModel, ModelSlot, ServeConfig, ServedModels};
use serde_json::{Value, json};
use tower::ServiceExt as _;

const MODEL: &str = "test-flux";

struct MockFlux;

impl ImageGenModel for MockFlux {
    fn generate(
        &mut self,
        _prompt: &str,
        options: &FluxGenerationOptions,
    ) -> pmetal_image::Result<RgbImage> {
        Ok(RgbImage::from_pixel(
            options.width,
            options.height,
            Rgb([42, 84, 126]),
        ))
    }

    fn edit(
        &mut self,
        init_image: &DynamicImage,
        _prompt: &str,
        _strength: f32,
        options: &FluxGenerationOptions,
    ) -> pmetal_image::Result<RgbImage> {
        let _ = init_image.width();
        Ok(RgbImage::from_pixel(
            options.width,
            options.height,
            Rgb([99, 77, 55]),
        ))
    }
}

fn router() -> axum::Router {
    let engine = ImageGenEngine::spawn(MODEL, || Ok(Box::new(MockFlux))).unwrap();
    build_router_for(
        ServedModels {
            image_gen: Some(ModelSlot::ready(MODEL, engine)),
            ..ServedModels::default()
        },
        &ServeConfig::default(),
    )
}

#[tokio::test]
async fn generations_and_edits_routes_work() {
    let app = router();

    // 1. Listed under /v1/models
    let list_resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_bytes = axum::body::to_bytes(list_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let list: Value = serde_json::from_slice(&list_bytes).unwrap();
    assert_eq!(list["data"][0]["id"], MODEL);

    // 2. JSON base64 generation
    let gen_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/images/generations")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": MODEL,
                        "prompt": "a golden retriever on Mars",
                        "size": "64x64",
                        "n": 2,
                        "steps": 4
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), StatusCode::OK);
    let gen_bytes = axum::body::to_bytes(gen_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let gen_json: Value = serde_json::from_slice(&gen_bytes).unwrap();
    let data = gen_json["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(data[0]["b64_json"].as_str().unwrap())
        .unwrap();
    let decoded = image::load_from_memory(&png_bytes).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (64, 64));

    // 3. Binary PNG generation
    let bin_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/images/generations")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": MODEL,
                        "prompt": "mountains",
                        "size": "32x32",
                        "response_format": "png"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bin_resp.status(), StatusCode::OK);
    assert_eq!(
        bin_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "image/png"
    );

    // 4. JSON /v1/images/edits
    let mut init_png = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 32, Rgb([1, 2, 3])))
        .write_to(&mut init_png, ImageFormat::Png)
        .unwrap();
    let init_b64 = base64::engine::general_purpose::STANDARD.encode(init_png.into_inner());
    let edit_resp = app
        .oneshot(
            Request::post("/v1/images/edits")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": MODEL,
                        "image": init_b64,
                        "prompt": "make it twilight",
                        "size": "48x48",
                        "strength": 0.5
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(edit_resp.status(), StatusCode::OK);
    let edit_bytes = axum::body::to_bytes(edit_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let edit_json: Value = serde_json::from_slice(&edit_bytes).unwrap();
    let out_png = base64::engine::general_purpose::STANDARD
        .decode(edit_json["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    let edited = image::load_from_memory(&out_png).unwrap();
    assert_eq!((edited.width(), edited.height()), (48, 48));
}
