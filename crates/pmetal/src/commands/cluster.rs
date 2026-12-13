//! Implementations of `pmetal cluster …` subcommands.
//!
//! Each subcommand spins up its own [`AutoDiscoveryBackend`], does its job,
//! and exits. Multiple machines invoking the same subcommand at the same
//! time will discover each other via mDNS — there is no daemon.

use anyhow::{Context, Result};
use pmetal_distributed::DistributedBackend;
use pmetal_distributed::activation_codec::ActivationCodec;
use pmetal_distributed::activation_transport::DtypeTag;
use pmetal_distributed::auto::{AutoDiscoveryBackend, AutoDiscoveryConfig};
use pmetal_distributed::cluster_runtime::{
    BenchSample, ClusterStatus, join_cluster, median_gbps, run_allreduce_bench, snapshot_status,
};
use pmetal_distributed::fabric::{InterfaceKind, probe_local_fabric};
use pmetal_distributed::namespace::{CURRENT_WIRE_VERSION, WireCompatibilityTag};
use pmetal_distributed::pipeline::PipelineGenerationLoop;
use pmetal_distributed::pipeline_harness::{PipelineHarness, PipelineHarnessConfig};
use pmetal_distributed::rdma::LocalRdmaCapabilities;
use pmetal_distributed::shard_plan::{
    ModelWorkloadSpec, PlacementNodeState, preview_cluster_placements,
};
use pmetal_distributed::topology::NodeProfile;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use crate::cli::cluster::{
    BenchArgs, ClusterDiscoveryArgs, ClusterSubcommand, KeygenArgs, PipelineBenchArgs, PreviewArgs,
    RdmaArgs, StatusArgs, UpArgs,
};

fn discovery_config(discovery: &ClusterDiscoveryArgs, gradient_port: u16) -> AutoDiscoveryConfig {
    AutoDiscoveryConfig::builder()
        .gradient_port(gradient_port)
        .discovery_port(discovery.discovery_port)
        .min_peers(discovery.min_peers)
        .peer_timeout(Duration::from_secs(discovery.timeout_secs))
        .profile(NodeProfile::default())
        .build()
}

pub async fn run(cmd: ClusterSubcommand) -> Result<()> {
    match cmd {
        ClusterSubcommand::Up(args) => run_up(args).await,
        ClusterSubcommand::Status(args) => run_status(args).await,
        ClusterSubcommand::Bench(args) => run_bench(args).await,
        ClusterSubcommand::PipelineBench(args) => run_pipeline_bench(args).await,
        ClusterSubcommand::Keygen(args) => run_keygen(args),
        ClusterSubcommand::Rdma(args) => run_rdma(args),
        ClusterSubcommand::Preview(args) => run_preview(args),
    }
}

/// Create the cluster secret that authenticates and encrypts the ring.
fn run_keygen(args: KeygenArgs) -> Result<()> {
    use pmetal_distributed::ClusterSecret;

    let path = match args.output {
        Some(path) => path,
        None => ClusterSecret::default_path().context("cannot locate the default secret path")?,
    };
    if args.force && path.exists() {
        std::fs::remove_file(&path)
            .with_context(|| format!("cannot replace {}", path.display()))?;
    }
    ClusterSecret::generate().save_new(&path).with_context(|| {
        format!(
            "cannot create the cluster secret (use --force to replace an existing one at {})",
            path.display()
        )
    })?;
    println!("Wrote a new cluster secret to {}", path.display());
    println!(
        "Copy that file to ~/.pmetal/cluster_secret (mode 600) on every machine in the\n\
         cluster, over a channel you trust (scp, a password manager), or export its\n\
         contents as PMETAL_CLUSTER_SECRET. Machines without it cannot join the ring."
    );
    Ok(())
}

async fn run_up(args: UpArgs) -> Result<()> {
    let cfg = discovery_config(&args.discovery, args.gradient_port);

    println!(
        "pmetal cluster up — joining cluster on ports {} (discovery) / {} (gradient)",
        args.discovery.discovery_port, args.gradient_port
    );

    // Stand the backend up first so mDNS announcements start immediately;
    // peers can then discover *us* even while we're still waiting for them.
    let backend = std::sync::Arc::new(
        AutoDiscoveryBackend::with_config(cfg)
            .await
            .context("failed to start auto-discovery backend")?,
    );

    // Discovery retry loop. Each iteration waits up to `timeout_secs` for
    // `min_peers` peers; on timeout we don't bail — we re-announce and try
    // again. Only Ctrl+C exits without a ring. This handles the common case
    // of the user starting `cluster up` on machine A several minutes before
    // machine B comes online.
    let per_attempt = Duration::from_secs(args.discovery.timeout_secs.max(5));
    let mut attempt = 1usize;
    loop {
        tokio::select! {
            res = backend.wait_for_peers(args.discovery.min_peers, per_attempt) => {
                match res {
                    Ok(found) => {
                        println!(
                            "Found {} peer(s) (≥ {} required). Establishing ring...",
                            found, args.discovery.min_peers
                        );
                        if let Err(e) = backend.establish_ring().await {
                            eprintln!(
                                "Ring establishment failed (attempt {}): {e}. Retrying discovery...",
                                attempt
                            );
                            attempt += 1;
                            continue;
                        }
                        break;
                    }
                    Err(e) => {
                        println!(
                            "Discovery attempt {} timed out after {}s ({e}). Retrying — peers may still be coming online...",
                            attempt, per_attempt.as_secs()
                        );
                        attempt += 1;
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                println!("\nReceived Ctrl+C before ring formed, leaving.");
                return Ok(());
            }
        }
    }

    println!("Ring established. Holding connection open; press Ctrl+C to leave.\n");
    print_status_snapshot(&backend, /*json=*/ false);

    let interval = Duration::from_secs(args.status_interval_secs.max(1));
    let mut ticker = tokio::time::interval(interval);
    ticker.tick().await; // first tick is immediate

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                print_status_snapshot(&backend, /*json=*/ false);
            }
            _ = tokio::signal::ctrl_c() => {
                println!("\nReceived Ctrl+C, leaving cluster.");
                return Ok(());
            }
        }
    }
}

async fn run_status(args: StatusArgs) -> Result<()> {
    if args.no_discovery {
        let fabric = probe_local_fabric();
        let rdma = LocalRdmaCapabilities::probe();
        let wire_tag = local_wire_tag();
        if args.json {
            let local: Vec<_> = fabric
                .interfaces()
                .iter()
                .map(|i| {
                    serde_json::json!({
                        "name": i.name,
                        "kind": i.kind.tag(),
                        "addrs": i.addrs.iter().map(|a| a.to_string()).collect::<Vec<_>>(),
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "local_interfaces": local,
                    "rdma_ready": rdma.is_ready(),
                    "rdma": rdma,
                    "wire_version": wire_tag.wire_version(),
                    "build_fingerprint": wire_tag.build_fingerprint(),
                }))?
            );
        } else {
            println!("Local fabric (no discovery):");
            for i in fabric.interfaces() {
                let addrs = i
                    .addrs
                    .iter()
                    .map(|a| a.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("  {:<10} {:<12}  {}", i.name, i.kind.tag(), addrs);
            }
            println!(
                "\nRDMA / JACCL: ready={} (rdma_ctl={:?}, interfaces={:?})",
                rdma.is_ready(),
                rdma.rdma_ctl,
                rdma.rdma_interfaces
            );
            println!(
                "Wire ABI:     v{} ({})",
                wire_tag.wire_version(),
                wire_tag.build_fingerprint()
            );
        }
        return Ok(());
    }

    let cfg = AutoDiscoveryConfig::builder()
        .gradient_port(args.gradient_port)
        .discovery_port(args.discovery_port)
        .min_peers(0)
        .peer_timeout(Duration::from_secs(args.wait_secs))
        .profile(NodeProfile::default())
        .build();

    let backend = Arc::new(AutoDiscoveryBackend::with_config(cfg).await?);
    // Wait up to `--wait` seconds for at least one peer to announce itself so
    // cold mDNS clusters are actually discovered before snapshotting status.
    if args.wait_secs > 0 {
        let _ = backend
            .wait_for_peers(1, Duration::from_secs(args.wait_secs))
            .await;
    }
    // Drain the discovery queue so PeerConnected events get folded in.
    tokio::time::sleep(Duration::from_millis(200)).await;

    print_status_snapshot(&backend, args.json);
    Ok(())
}

async fn run_bench(args: BenchArgs) -> Result<()> {
    let cfg = discovery_config(&args.discovery, args.gradient_port);

    println!(
        "pmetal cluster bench — discovering peers (timeout {}s, min={})",
        args.discovery.timeout_secs, args.discovery.min_peers
    );

    let backend = join_cluster(
        cfg,
        args.discovery.min_peers,
        Duration::from_secs(args.discovery.timeout_secs),
    )
    .await
    .context("failed to join cluster for bench")?;

    let world = backend.world_size();
    println!(
        "Ring formed: rank {}/{}. Running {} all-reduce iterations of {} MiB...",
        backend.rank(),
        world,
        args.iters,
        args.payload_mb
    );

    let samples: Vec<BenchSample> =
        run_allreduce_bench(backend.as_ref(), args.payload_mb, args.iters)
            .await
            .context("all-reduce bench failed")?;

    let median = median_gbps(&samples);
    let min = samples
        .iter()
        .map(|s| s.gbps())
        .fold(f64::INFINITY, f64::min);
    let max = samples
        .iter()
        .map(|s| s.gbps())
        .fold(f64::NEG_INFINITY, f64::max);

    let median_link = if let Some(s) = samples
        .iter()
        .find(|s| (s.gbps() - median).abs() < 1e-9)
        .or(samples.first())
    {
        s.link_gbps()
    } else {
        0.0
    };

    if args.json {
        let json = serde_json::json!({
            "rank": backend.rank(),
            "world_size": world,
            "payload_mb": args.payload_mb,
            "iters": args.iters,
            "median_allreduce_gbps": median,
            "median_link_gbps": median_link,
            "min_gbps": min,
            "max_gbps": max,
            "samples": samples,
        });
        println!("{}", serde_json::to_string_pretty(&json)?);
    } else {
        println!("\nResults:");
        for (i, s) in samples.iter().enumerate() {
            println!(
                "  iter {:>3}: {:>8.2} ms   {:>8.2} Gbps all-reduce  ({:>8.2} Gbps/link)",
                i + 1,
                s.elapsed.as_secs_f64() * 1000.0,
                s.gbps(),
                s.link_gbps(),
            );
        }
        println!(
            "\nmedian {:.2} Gbps all-reduce  ({:.2} Gbps/link)\nmin {:.2} Gbps  max {:.2} Gbps",
            median, median_link, min, max
        );
    }
    Ok(())
}

async fn run_pipeline_bench(args: PipelineBenchArgs) -> Result<()> {
    let gradient_port = args.activation_port.checked_add(100).ok_or_else(|| {
        anyhow::anyhow!(
            "--activation-port {} must be <= 65435 so gradient_port does not overflow u16",
            args.activation_port
        )
    })?;
    let cfg = discovery_config(&args.discovery, gradient_port);

    println!(
        "pmetal cluster pipeline-bench — discovering peers (timeout {}s, min={})",
        args.discovery.timeout_secs, args.discovery.min_peers
    );

    let backend = join_cluster(
        cfg,
        args.discovery.min_peers,
        Duration::from_secs(args.discovery.timeout_secs),
    )
    .await
    .context("failed to join cluster for pipeline bench")?;

    let world = backend.world_size();
    if world < 2 {
        anyhow::bail!("pipeline-bench requires at least 2 ranks (got {})", world);
    }

    let harness_cfg = PipelineHarnessConfig {
        num_layers: args.num_layers,
        activation_port: args.activation_port,
        result_port: args.result_port,
        wire_dtype: DtypeTag::Float32,
        codec: ActivationCodec::None,
        connection_timeout_ms: 30_000,
        max_retries: 60,
        ..PipelineHarnessConfig::default()
    };

    let harness = PipelineHarness::start(backend.clone(), harness_cfg)
        .await
        .context("pipeline harness start")?;
    let local_rank = harness.plan.local_rank;
    let world_size = harness.plan.world_size();
    let layer_range = harness.plan.layer_range();

    println!(
        "Pipeline ready: rank {}/{}, layer_range={:?}",
        local_rank, world_size, layer_range
    );

    if local_rank == 0 {
        let mut gen_loop = PipelineGenerationLoop::new(harness.stage, args.tokens, vec![u32::MAX]);

        // Stub hidden state: zero-filled f32 [1, 1, hidden_dim].
        let hidden: Vec<u8> = vec![0u8; args.hidden_dim * 4];
        let shape = [1u32, 1, args.hidden_dim as u32];

        let start = std::time::Instant::now();
        let tokens = gen_loop
            .generate_first_shard(&hidden, &shape, args.vocab as u32)
            .await
            .context("first-shard generate")?;
        let elapsed = start.elapsed();

        let elapsed_secs = elapsed.as_secs_f64();
        let tps = if elapsed_secs > 0.0 && !tokens.is_empty() {
            tokens.len() as f64 / elapsed_secs
        } else {
            0.0
        };
        if args.json {
            let json = serde_json::json!({
                "rank": 0,
                "world_size": world_size,
                "tokens": tokens.len(),
                "elapsed_ms": elapsed.as_secs_f64() * 1000.0,
                "tokens_per_sec": tps,
                "hidden_dim": args.hidden_dim,
                "vocab": args.vocab,
            });
            println!("{}", serde_json::to_string_pretty(&json)?);
        } else {
            println!(
                "Generated {} tokens in {:.2} ms ({:.2} tok/s, stub forward)",
                tokens.len(),
                elapsed.as_secs_f64() * 1000.0,
                tps,
            );
        }
    } else {
        // Non-zero ranks: receive activation, forward hidden state to next rank,
        // or return a sampled token id from the final rank.
        let is_last = harness.plan.local_stage().is_last;
        let mut gen_loop = PipelineGenerationLoop::new(harness.stage, 0, vec![]);
        let hidden_bytes = (!is_last).then(|| vec![0u8; args.hidden_dim * 4]);

        let mut iters = 0usize;
        while iters < args.tokens {
            let msg = match gen_loop.stage.recv_from_prev().await {
                Ok(m) => m,
                Err(_) => break,
            };
            let nonce = msg.nonce;
            if is_last {
                let token: u32 = 0;
                gen_loop
                    .stage
                    .send_result(&token.to_le_bytes(), &[1], nonce)
                    .await
                    .context("send_result")?;
            } else if let Some(ref hidden) = hidden_bytes {
                let last_layer = gen_loop.stage.config().layer_range.end.saturating_sub(1) as u32;
                gen_loop
                    .stage
                    .send_to_next(hidden, &[1, 1, args.hidden_dim as u32], nonce, last_layer)
                    .await
                    .context("send_to_next")?;
            }
            iters += 1;
        }
        if !args.json {
            println!("rank {} served {} iterations", local_rank, iters);
        }
    }

    Ok(())
}

fn print_status_snapshot(backend: &Arc<AutoDiscoveryBackend>, json: bool) {
    let snap: ClusterStatus = snapshot_status(backend);
    if json {
        match serde_json::to_string_pretty(&snap) {
            Ok(s) => println!("{}", s),
            Err(e) => eprintln!("error serialising status: {}", e),
        }
    } else {
        println!("{}", snap.render_table());
    }
}

fn local_wire_tag() -> WireCompatibilityTag {
    let cluster =
        std::env::var("PMETAL_CLUSTER_NAME").unwrap_or_else(|_| "pmetal-default".to_owned());
    let fp = format!("pmetal-{}", env!("CARGO_PKG_VERSION"));
    WireCompatibilityTag::new(&cluster, CURRENT_WIRE_VERSION, &fp)
}

fn run_rdma(args: RdmaArgs) -> Result<()> {
    let caps = LocalRdmaCapabilities::probe();
    let tag = local_wire_tag();
    let tag_hex: String = tag.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "rdma_ready": caps.is_ready(),
                "capabilities": caps,
                "wire_version": tag.wire_version(),
                "build_fingerprint": tag.build_fingerprint(),
                "compatibility_tag_hex": tag_hex,
            }))?
        );
    } else {
        println!("Thunderbolt 5 RDMA / JACCL Probe");
        println!("  rdma_ctl:       {:?}", caps.rdma_ctl);
        println!("  rdma_ready:     {}", caps.is_ready());
        println!(
            "  interfaces:     {}",
            if caps.rdma_interfaces.is_empty() {
                "(none)".to_owned()
            } else {
                caps.rdma_interfaces.join(", ")
            }
        );
        println!("  fast_synch_rec: {}", caps.fast_synch_recommended);
        println!(
            "  wire_abi:       v{} ({}, tag={})",
            tag.wire_version(),
            tag.build_fingerprint(),
            tag_hex
        );
    }
    Ok(())
}

fn inspect_local_model_dir(path: &Path) -> Option<(usize, usize, usize, u64)> {
    let cfg_text = std::fs::read_to_string(path.join("config.json")).ok()?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_text).ok()?;
    let num_layers = cfg
        .get("num_hidden_layers")
        .or_else(|| {
            cfg.get("text_config")
                .and_then(|t| t.get("num_hidden_layers"))
        })
        .and_then(serde_json::Value::as_u64)? as usize;
    let num_heads = cfg
        .get("num_attention_heads")
        .or_else(|| {
            cfg.get("text_config")
                .and_then(|t| t.get("num_attention_heads"))
        })
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(32) as usize;
    let num_kv_heads = cfg
        .get("num_key_value_heads")
        .or_else(|| {
            cfg.get("text_config")
                .and_then(|t| t.get("num_key_value_heads"))
        })
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(num_heads as u64) as usize;
    let mut weight_bytes = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            {
                if let Ok(meta) = entry.metadata() {
                    weight_bytes = weight_bytes.saturating_add(meta.len());
                }
            }
        }
    }
    Some((num_layers, num_heads, num_kv_heads, weight_bytes))
}

fn run_preview(args: PreviewArgs) -> Result<()> {
    let mut num_layers = args.layers;
    let mut num_heads = args.heads;
    let mut num_kv_heads = args.kv_heads;
    let mut param_bytes = args.weight_gb.map(|gb| (gb * (1u64 << 30) as f64) as u64);

    if let Some(ref model_str) = args.model {
        let p = Path::new(model_str);
        if p.is_dir()
            && let Some((layers, heads, kv_heads, bytes)) = inspect_local_model_dir(p)
        {
            num_layers.get_or_insert(layers);
            num_heads = heads;
            num_kv_heads = kv_heads;
            if bytes > 0 {
                param_bytes.get_or_insert(bytes);
            }
        }
    }

    let num_layers = num_layers.ok_or_else(|| {
        anyhow::anyhow!("specify --layers <N> or point --model to a local checkpoint directory")
    })?;
    let param_bytes = param_bytes.ok_or_else(|| {
        anyhow::anyhow!("specify --weight-gb <GB> or point --model to a local checkpoint directory")
    })?;

    let total_ram = pmetal_runtime::memory::get_system_memory().unwrap_or(16 * (1u64 << 30));
    let active_bytes = pmetal_runtime::inline_array::get_active_memory() as u64;
    let (chip_name, gpu_ws, memory_bandwidth_gbps) = {
        #[cfg(feature = "metal")]
        {
            if let Ok(ctx) = pmetal_metal::MetalContext::global() {
                let props = ctx.properties();
                (
                    props.name.clone(),
                    props.recommended_working_set_size.max(1),
                    props.memory_bandwidth_gbps,
                )
            } else {
                ("Apple Silicon".to_owned(), (total_ram * 3) / 4, 400.0)
            }
        }
        #[cfg(not(feature = "metal"))]
        {
            ("Apple Silicon".to_owned(), (total_ram * 3) / 4, 400.0)
        }
    };
    let rdma = LocalRdmaCapabilities::probe();
    let mut profile = NodeProfile::default();
    profile.total_ram = total_ram;
    profile.available_ram = total_ram.saturating_sub(active_bytes);
    profile.cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);
    profile.gpu_memory = gpu_ws;
    let prefill_tflops = {
        let lower = chip_name.to_ascii_lowercase();
        let is_ultra = lower.contains("ultra");
        let is_max = lower.contains("max");
        let is_pro = lower.contains("pro");
        if lower.contains("m5") {
            if is_ultra {
                96.0
            } else if is_max {
                52.0
            } else if is_pro {
                26.0
            } else {
                12.0
            }
        } else if lower.contains("m4") {
            if is_ultra {
                72.0
            } else if is_max {
                36.0
            } else if is_pro {
                18.0
            } else {
                8.8
            }
        } else if lower.contains("m3") {
            if is_ultra {
                54.0
            } else if is_max {
                28.4
            } else if is_pro {
                12.8
            } else {
                7.1
            }
        } else if lower.contains("m2") {
            if is_ultra {
                54.4
            } else if is_max {
                27.2
            } else if is_pro {
                13.6
            } else {
                7.1
            }
        } else if lower.contains("m1") {
            if is_ultra {
                42.0
            } else if is_max {
                20.8
            } else if is_pro {
                10.4
            } else {
                5.2
            }
        } else {
            16.0
        }
    };
    profile.chip_name = chip_name;
    profile.unified_memory = true;
    let local_node = PlacementNodeState {
        node_id: std::env::var("HOSTNAME").unwrap_or_else(|_| "local-mac".to_owned()),
        profile,
        gpu_working_set_bytes: Some(gpu_ws),
        resident_bytes: active_bytes,
        pending_load_bytes: 0,
        cached_weight_fraction: 1.0,
        rdma_enabled: rdma.is_ready(),
        memory_bandwidth_gbps,
        prefill_tflops,
    };

    let model_dir_opt = args
        .model
        .as_deref()
        .map(Path::new)
        .filter(|p| p.is_dir())
        .map(Path::to_path_buf);

    let local_cfg_hidden = model_dir_opt.as_deref().and_then(|dir| {
        let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
        let val: serde_json::Value = serde_json::from_str(&text).ok()?;
        let text_cfg = val.get("text_config").unwrap_or(&val);
        text_cfg
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .map(|h| h as usize)
    });
    let local_streamer = model_dir_opt
        .as_deref()
        .and_then(|dir| pmetal_models::SafetensorsLayerStreamer::open(dir).ok());

    let workload = ModelWorkloadSpec {
        model_id: args.model.unwrap_or_else(|| "workload".to_owned()),
        num_layers,
        num_heads: num_heads.max(1),
        num_kv_heads: num_kv_heads.max(1),
        param_bytes,
        non_layer_bytes: local_streamer
            .as_ref()
            .map(|s| s.non_layer_bytes())
            .unwrap_or(param_bytes / 20),
        kv_cache_bytes: (args.kv_gb * (1u64 << 30) as f64) as u64,
    };
    let previews =
        preview_cluster_placements(&[local_node], InterfaceKind::Thunderbolt, &[], &workload);

    // When a local checkpoint directory is provided, also compute the exact
    // zero-duplication safetensors layer-streaming residency plan and streamed
    // LoRA training memory budget.
    let layer_stream_plan = local_streamer.as_ref().map(|streamer| {
        let plan = streamer.plan_residency(workload.kv_cache_bytes, gpu_ws);
        serde_json::json!({
            "num_layers": streamer.num_layers(),
            "resident_layers": plan.resident_layers,
            "streamed_layers": plan.streamed_layers,
            "non_layer_bytes": streamer.non_layer_bytes(),
            "peak_ram_bytes": plan.peak_working_set_bytes,
            "estimated_ssd_bytes_per_token": plan.ssd_bytes_per_pass,
        })
    });

    #[cfg(feature = "trainer")]
    let streamed_lora_estimate = {
        let per_layer = workload.bytes_per_layer().max(1);
        let hidden_size =
            local_cfg_hidden.unwrap_or_else(|| workload.num_heads.saturating_mul(128).max(512));
        // Estimate LoRA params for rank-16 across 4 attention/MLP projections per layer: ~8 * hidden_size * 16.
        let lora_per_layer = (hidden_size as u64).saturating_mul(128);
        let cfg = pmetal_trainer::StreamedLoraConfig {
            num_layers: workload.num_layers,
            hidden_size,
            bytes_per_frozen_layer: per_layer,
            non_layer_bytes: workload.non_layer_bytes,
            total_lora_params: (workload.num_layers as u64).saturating_mul(lora_per_layer),
            seq_len: 2048,
            batch_size: 1,
            activation_elem_bytes: 2,
        };
        Some(cfg.estimate_memory())
    };
    #[cfg(not(feature = "trainer"))]
    let streamed_lora_estimate: Option<serde_json::Value> = None;

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "previews": previews,
                "layer_stream_plan": layer_stream_plan,
                "streamed_lora_estimate": streamed_lora_estimate,
            }))?
        );
    } else {
        println!(
            "Placement Previews for {} ({} layers, {:.2} GiB weights + {:.2} GiB KV):",
            workload.model_id,
            workload.num_layers,
            workload.param_bytes as f64 / (1u64 << 30) as f64,
            workload.kv_cache_bytes as f64 / (1u64 << 30) as f64,
        );
        for (idx, p) in previews.iter().enumerate() {
            let status = if p.plan.fits {
                "FEASIBLE"
            } else {
                "INFEASIBLE"
            };
            println!(
                "  {}. {:<16} [{}] est {:.1} tok/s  ssd_stream_layers={}",
                idx + 1,
                format!("{:?}", p.backend),
                status,
                p.estimated_decode_tps,
                p.ssd_stream_layers,
            );
            if let Some(ref reason) = p.refusal_reason {
                println!("     reason: {reason}");
            }
        }
        if let Some(ref ls) = layer_stream_plan {
            println!(
                "\nDirect-Safetensors Layer Streaming: resident={} streamed={} peak={:.2} GiB",
                ls["resident_layers"],
                ls["streamed_layers"],
                ls["peak_ram_bytes"].as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64
            );
        }
        #[cfg(feature = "trainer")]
        if let Some(ref est) = streamed_lora_estimate {
            println!(
                "Streamed LoRA Training Estimate:    peak={:.2} GiB vs resident={:.2} GiB ({:.1}x reduction)",
                est.streamed_peak_bytes as f64 / (1u64 << 30) as f64,
                est.resident_baseline_bytes as f64 / (1u64 << 30) as f64,
                est.memory_reduction_factor,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_local_model_dir_reads_nested_text_config_and_weights() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(inspect_local_model_dir(tmp.path()).is_none());

        std::fs::write(
            tmp.path().join("config.json"),
            br#"{"text_config":{"num_hidden_layers":12,"num_attention_heads":8,"num_key_value_heads":2}}"#,
        )
        .unwrap();
        std::fs::write(tmp.path().join("model.safetensors"), [0u8; 64]).unwrap();

        let (layers, heads, kv_heads, bytes) = inspect_local_model_dir(tmp.path()).unwrap();
        assert_eq!((layers, heads, kv_heads, bytes), (12, 8, 2, 64));
        assert!(!local_wire_tag().build_fingerprint().is_empty());
    }
}
