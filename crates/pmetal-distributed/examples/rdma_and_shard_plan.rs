//! Offline Thunderbolt 5 RDMA probing, cluster sharding planner, and 2-rank loopback ring all-reduce.
//!
//! Run with:
//! `cargo run -p pmetal-distributed --example rdma_and_shard_plan`

use pmetal_distributed::{
    ClusterSecret, DistributedConfig, DistributedContext, InterfaceKind, LocalRdmaCapabilities,
    ModelWorkloadSpec, NodeProfile, ReduceOp, RingBackend, plan_cluster_sharding,
};
use std::net::{SocketAddr, TcpListener};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Safe RDMA capability probe (never panics even without rdma_ctl).
    let caps = LocalRdmaCapabilities::probe();
    println!(
        "RDMA probe: ctl={:?}, interfaces={:?}, ready={}",
        caps.rdma_ctl,
        caps.rdma_interfaces,
        caps.is_ready()
    );

    // 2. Plan cluster sharding across two M3 Ultra nodes over Thunderbolt.
    let node = |chip: &str| {
        let mut p = NodeProfile::default();
        p.total_ram = 192 * 1024 * 1024 * 1024;
        p.available_ram = 160 * 1024 * 1024 * 1024;
        p.cpu_cores = 24;
        p.gpu_memory = 160 * 1024 * 1024 * 1024;
        p.chip_name = chip.to_string();
        p.unified_memory = true;
        p
    };
    let workload = ModelWorkloadSpec {
        model_id: "Qwen/Qwen3-235B".into(),
        num_layers: 94,
        num_heads: 64,
        num_kv_heads: 4,
        param_bytes: 220 * 1024 * 1024 * 1024,
        non_layer_bytes: 4 * 1024 * 1024 * 1024,
        kv_cache_bytes: 16 * 1024 * 1024 * 1024,
    };
    let plan = plan_cluster_sharding(
        &[node("Apple M3 Ultra #0"), node("Apple M3 Ultra #1")],
        InterfaceKind::Thunderbolt,
        &workload,
    );
    println!(
        "Cluster shard plan: strategy={:?}, tp={}, pp={}, fits={} ({})",
        plan.strategy, plan.tp_degree, plan.pp_degree, plan.fits, plan.rationale
    );
    assert!(plan.fits);

    // 3. Authenticated 2-rank loopback RingBackend all-reduce on ephemeral ports.
    let l0 = TcpListener::bind("127.0.0.1:0")?;
    let l1 = TcpListener::bind("127.0.0.1:0")?;
    let addrs: Vec<SocketAddr> = vec![l0.local_addr()?, l1.local_addr()?];
    let secret = ClusterSecret::generate();

    let cfg0 = DistributedConfig::new(addrs.clone(), 0).with_secret(secret.clone());
    let cfg1 = DistributedConfig::new(addrs, 1).with_secret(secret);

    let (r0, r1) = tokio::try_join!(
        RingBackend::with_listener(cfg0, l0),
        RingBackend::with_listener(cfg1, l1)
    )?;

    let ctx0 = DistributedContext::new(Box::new(r0));
    let ctx1 = DistributedContext::new(Box::new(r1));
    let mut grad0 = vec![2.0f32, 4.0, 6.0, 8.0];
    let mut grad1 = vec![4.0f32, 8.0, 12.0, 16.0];
    tokio::try_join!(
        ctx0.all_reduce_f32(&mut grad0, ReduceOp::Mean),
        ctx1.all_reduce_f32(&mut grad1, ReduceOp::Mean)
    )?;
    assert_eq!(grad0, vec![3.0, 6.0, 9.0, 12.0]);
    assert_eq!(grad1, vec![3.0, 6.0, 9.0, 12.0]);
    println!("Loopback 2-rank ReduceOp::Mean output: {grad0:?}");

    Ok(())
}
