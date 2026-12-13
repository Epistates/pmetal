//! `pmetal decide`: answer one `/v1/systemone` request with a decision model.

use std::io::Read;
use std::time::Instant;

use pmetal_models::decision::{DecisionModel, MediaSources};

/// Load the decision model `model_id`, answer the request body in
/// `request_path` (`-` reads stdin), and print the response body.
pub(crate) async fn run_decide(
    model_id: &str,
    request_path: &str,
    max_length: usize,
    compact: bool,
) -> anyhow::Result<()> {
    let request_text = if request_path == "-" {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text)?;
        text
    } else {
        std::fs::read_to_string(request_path)
            .map_err(|e| anyhow::anyhow!("cannot read request {request_path}: {e}"))?
    };
    let request: serde_json::Value = serde_json::from_str(&request_text)
        .map_err(|e| anyhow::anyhow!("request is not JSON: {e}"))?;
    // Refuse a malformed request before spending a model load on it.
    pmetal_models::decision::systemone::validate_request(&request)?;

    let model_path = pmetal_hub::resolve_model_path(model_id, None, None).await?;
    if !pmetal_models::decision::is_decision_model(&model_path) {
        anyhow::bail!(
            "{model_id} is not a decision model: it has no joint_head_config.json and \
             joint_head.safetensors"
        );
    }
    let started = Instant::now();
    let mut model = DecisionModel::load(&model_path)?;
    // The request is the user's own file, so its images may be local paths.
    model.set_media_sources(MediaSources::AllowPaths);
    tracing::info!(
        "Loaded decision model {} in {:.1}s",
        model_path.display(),
        started.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    let response = model.systemone(&request, max_length)?;
    tracing::info!(
        "Answered in {:.0} ms ({} input tokens)",
        started.elapsed().as_secs_f64() * 1e3,
        response["usage"]["input_tokens"]
    );

    let text = if compact {
        serde_json::to_string(&response)?
    } else {
        serde_json::to_string_pretty(&response)?
    };
    println!("{text}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn run_decide_rejects_missing_malformed_and_non_decision_models() {
        let tmp = tempfile::tempdir().unwrap();
        let err = run_decide(
            tmp.path().to_str().unwrap(),
            tmp.path().join("missing.json").to_str().unwrap(),
            64,
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("cannot read request"), "{err}");

        let bad_json = tmp.path().join("bad.json");
        std::fs::write(&bad_json, b"{not valid json").unwrap();
        let err = run_decide(
            tmp.path().to_str().unwrap(),
            bad_json.to_str().unwrap(),
            64,
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("request is not JSON"), "{err}");

        let not_decision = tmp.path().join("req.json");
        std::fs::write(
            &not_decision,
            br#"{"model":"m","state":{},"questions":{"q1":{"type":"noul"}}}"#,
        )
        .unwrap();
        let err = run_decide(
            tmp.path().to_str().unwrap(),
            not_decision.to_str().unwrap(),
            64,
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("not a decision model"), "{err}");
    }
}
