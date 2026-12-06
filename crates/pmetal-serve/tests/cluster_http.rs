//! End-to-end HTTP and TCP loopback tests for cluster introspection endpoints
//! (`/v1/cluster/*`) and live disaggregated prefill KV streaming backed by a
//! real `InferenceEngine`.

#![cfg(feature = "distributed")]

use crate::support;

use axum::http::StatusCode;
use pmetal_distributed::{
    DisaggregatedDecodeClient, KvStreamMessage, KvWireCodec, NodeProfile, PlacementNodeState,
    PrefillJobRequest, RdmaLink,
};
use pmetal_serve::ServeConfig;
use pmetal_serve::cluster::spawn_disaggregated_prefill_server;
use pmetal_serve::models::ModelSlot;
use serde_json::json;
use support::*;

fn make_node(id: &str, ram_gb: u64, bw: f64, tflops: f64, rdma: bool) -> PlacementNodeState {
    let bytes = ram_gb * (1u64 << 30);
    let mut profile = NodeProfile::default();
    profile.total_ram = bytes;
    profile.available_ram = bytes;
    profile.cpu_cores = 16;
    profile.gpu_memory = (bytes * 3) / 4;
    profile.chip_name = "Apple M4 Max".to_owned();
    profile.unified_memory = true;
    PlacementNodeState {
        node_id: id.to_owned(),
        profile,
        gpu_working_set_bytes: Some((bytes * 3) / 4),
        resident_bytes: 0,
        pending_load_bytes: 0,
        cached_weight_fraction: 1.0,
        rdma_enabled: rdma,
        memory_bandwidth_gbps: bw,
        prefill_tflops: tflops,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cluster_rdma_previews_election_and_incompatible_peers_http() {
    let (router, _dir) = tiny(256).router(&ServeConfig::default());

    // 1. GET /v1/cluster/rdma
    let rdma = get(&router, "/v1/cluster/rdma").await;
    assert_eq!(rdma.status, StatusCode::OK, "{}", rdma.text());
    let rdma_json = rdma.json();
    assert!(rdma_json["rdma_ready"].is_boolean());
    assert!(rdma_json["wire_version"].as_u64().unwrap() >= 1);
    assert_eq!(
        rdma_json["compatibility_tag_hex"].as_str().unwrap().len(),
        24
    );

    // 2. GET /v1/cluster/incompatible-peers & /v1/cluster/election
    let incompat = get(&router, "/v1/cluster/incompatible-peers").await;
    assert_eq!(incompat.status, StatusCode::OK);
    assert_eq!(incompat.json()["peers"].as_array().unwrap().len(), 0);

    let election = get(&router, "/v1/cluster/election").await;
    assert_eq!(election.status, StatusCode::OK);
    assert_eq!(election.json()["resuming_from_sleep"], false);
    assert_eq!(election.json()["disaggregated"]["role"], "standalone");

    // 3. POST /v1/cluster/previews — default local host probe
    let local_preview = post(
        &router,
        "/v1/cluster/previews",
        &json!({
            "model_id": "qwen3-4b",
            "num_layers": 36,
            "num_heads": 32,
            "num_kv_heads": 8,
            "param_bytes": 4_000_000_000u64,
            "kv_cache_bytes": 512_000_000u64
        }),
    )
    .await;
    assert_eq!(
        local_preview.status,
        StatusCode::OK,
        "{}",
        local_preview.text()
    );
    let lp_json = local_preview.json();
    assert_eq!(lp_json["node_count"], 1);
    assert!(!lp_json["previews"].as_array().unwrap().is_empty());

    // 4. POST /v1/cluster/previews — 4-node partial RDMA mesh (two disjoint TB5 cliques)
    let nodes = vec![
        make_node("mac-0", 64, 546.0, 50.0, true),
        make_node("mac-1", 64, 546.0, 50.0, true),
        make_node("mac-2", 64, 819.0, 20.0, true),
        make_node("mac-3", 64, 819.0, 20.0, true),
    ];
    let rdma_links = vec![
        RdmaLink {
            from_node: 0,
            to_node: 1,
            source_iface: "rdma_en2".into(),
            bandwidth_gbps: 80.0,
            latency_us: 3.0,
        },
        RdmaLink {
            from_node: 1,
            to_node: 0,
            source_iface: "rdma_en2".into(),
            bandwidth_gbps: 80.0,
            latency_us: 3.0,
        },
        RdmaLink {
            from_node: 2,
            to_node: 3,
            source_iface: "rdma_en2".into(),
            bandwidth_gbps: 80.0,
            latency_us: 3.0,
        },
        RdmaLink {
            from_node: 3,
            to_node: 2,
            source_iface: "rdma_en2".into(),
            bandwidth_gbps: 80.0,
            latency_us: 3.0,
        },
    ];
    let multi = post(
        &router,
        "/v1/cluster/previews",
        &json!({
            "model_id": "llama-70b-fp16",
            "num_layers": 80,
            "num_heads": 64,
            "num_kv_heads": 8,
            "param_bytes": 140_000_000_000u64,
            "non_layer_bytes": 2_000_000_000u64,
            "kv_cache_bytes": 4_000_000_000u64,
            "limiting_fabric": "thunderbolt",
            "nodes": nodes,
            "rdma_links": rdma_links
        }),
    )
    .await;
    assert_eq!(multi.status, StatusCode::OK, "{}", multi.text());
    let previews = multi.json()["previews"].as_array().unwrap().clone();
    assert!(
        previews
            .iter()
            .any(|p| p["backend"] == "hybrid_jaccl_pp" && p["plan"]["fits"] == true),
        "expected feasible HybridJacclPp plan for partial RDMA cliques: {previews:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn disaggregated_prefill_server_streams_real_model_kv_caches() {
    let t = tiny(256);
    let slot = ModelSlot::ready(MODEL_ID.to_owned(), t.engine);

    let (addr, handle) = spawn_disaggregated_prefill_server(
        "127.0.0.1:0".parse().unwrap(),
        KvWireCodec::Raw,
        Some(slot),
    )
    .await
    .unwrap();

    // Test both Raw and SymmetricInt8 KV streaming from the real tiny Llama model.
    for codec in [
        KvWireCodec::Raw,
        KvWireCodec::SymmetricInt8 { group_size: 16 },
    ] {
        let mut stream = DisaggregatedDecodeClient::request_prefill(
            addr,
            &PrefillJobRequest {
                request_id: "req-1".into(),
                model_id: MODEL_ID.into(),
                token_ids: vec![1, 2, 3, 4],
                start_pos: 0,
                preferred_codec: codec,
                sparse_warmup: None,
            },
        )
        .await
        .unwrap();

        assert_eq!(stream.header.model_id, MODEL_ID);
        assert_eq!(stream.header.num_layers, 2);
        assert_eq!(stream.header.codec, codec);

        let mut layers_received = 0usize;
        let mut saw_done = false;
        while let Some(ev) = stream.next_message().await.unwrap() {
            match ev {
                KvStreamMessage::KvLayer(chunk) => {
                    assert_eq!(chunk.num_tokens, 4);
                    assert_eq!(chunk.n_kv_heads, 2);
                    assert_eq!(chunk.head_dim, 8);
                    assert!(!chunk.keys.is_empty());
                    assert!(!chunk.values.is_empty());
                    if matches!(codec, KvWireCodec::SymmetricInt8 { .. }) {
                        assert!(!chunk.k_scales.is_empty());
                        assert!(!chunk.v_scales.is_empty());
                    }
                    layers_received += 1;
                }
                KvStreamMessage::Done(done) => {
                    assert_eq!(done.total_tokens, 4);
                    saw_done = true;
                    break;
                }
                KvStreamMessage::RecurrentState(_) | KvStreamMessage::SparseWarmup(_) => {}
                KvStreamMessage::Error(e) => panic!("unexpected error: {e:?}"),
            }
        }
        assert_eq!(layers_received, 2);
        assert!(saw_done);
    }

    handle.abort();
}
