//! Clap argument structs for `pmetal cluster …` subcommands.
//!
//! All cluster subcommands are gated behind the `distributed` feature.
//! See `commands/cluster.rs` for the implementations.

use clap::{Args, Subcommand};

#[derive(Args, Debug)]
pub struct ClusterArgs {
    #[command(subcommand)]
    pub command: ClusterSubcommand,
}

#[derive(Subcommand, Debug)]
pub enum ClusterSubcommand {
    /// Join the cluster: probe local NICs, advertise via mDNS, wait for
    /// peers, and form a ring. Holds the connection open so other nodes
    /// can reach this node for training/inference.
    Up(UpArgs),

    /// Print local interfaces, discovered peers, and per-edge fabric
    /// classification.
    Status(StatusArgs),

    /// Run an all-reduce micro-benchmark across the ring and report
    /// throughput per fabric.
    Bench(BenchArgs),

    /// Drive the pipeline-parallel harness end-to-end across discovered
    /// peers using a stub forward function. Verifies that activation
    /// transport + result loopback work correctly across machines.
    /// (The model integration is wired separately in the inference engine.)
    PipelineBench(PipelineBenchArgs),

    /// Run real layer-sharded multi-Mac inference (pipeline-parallel, and
    /// optionally hybrid JACCL tensor-parallel inside each stage) using
    /// `DynamicModelStageExecutor` and `HybridJacclPpOrchestrator`.
    Infer(InferArgs),

    /// Create the cluster secret. Every link between ranks is authenticated
    /// and encrypted with keys derived from it, so every machine in the
    /// cluster needs the same one and no other machine can join.
    Keygen(KeygenArgs),

    /// Initialize a cluster coordinator: ensure `~/.pmetal/cluster_secret`
    /// exists (mode 600) and mint a TTL-expiring HMAC-SHA256 join token for
    /// onboarding worker nodes.
    Init(InitArgs),

    /// Verify a TTL-expiring HMAC-SHA256 join token against the cluster secret
    /// and persist the verified join state (mode 600) on this node.
    Join(JoinArgs),

    /// Probe local Thunderbolt 5 RDMA / JACCL capabilities (`rdma_ctl`,
    /// `rdma_en*` interfaces) and wire-schema compatibility fingerprint.
    Rdma(RdmaArgs),

    /// Compute ranked cluster placement previews (`LocalMetal`, `MlxJacclRdma`,
    /// `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, `SsdStreamed`) for a
    /// model footprint across the local host or discovered cluster.
    Preview(PreviewArgs),

    /// Compute a heterogeneous pipeline-parallel shard plan across unequal-RAM
    /// peers with safety headroom, graceful peer exclusion, and bottleneck
    /// throughput estimates.
    Plan(PlanArgs),
}

#[derive(Args, Debug)]
pub struct PlanArgs {
    /// Model identifier or local checkpoint directory (reads `config.json`
    /// and `.safetensors` sizes automatically when the path exists).
    #[arg(short, long = "model")]
    pub model: String,

    /// Peer memory/bandwidth specs (`id[:chip]:ram_gb[:bw_gbps[:link_gbps]]`),
    /// comma-separated or repeated (e.g. `studio:M4-Max:128:546:120,mini:M1:8:68:40`).
    #[arg(long = "peers", value_delimiter = ',', required = true)]
    pub peers: Vec<String>,

    /// KV-cache memory budget reserved per decoder layer in MiB.
    #[arg(long = "kv-mb-per-layer", default_value_t = 64)]
    pub kv_mb_per_layer: u64,

    /// Override decoder layer count (useful when planning before downloading).
    #[arg(long = "layers")]
    pub layers: Option<usize>,

    /// Override per-layer weight size in MiB (useful when planning before downloading).
    #[arg(long = "layer-bytes-mb")]
    pub layer_bytes_mb: Option<u64>,

    /// Override embedding table size in MiB.
    #[arg(long = "embedding-mb")]
    pub embedding_mb: Option<u64>,

    /// Override output head / final norm size in MiB.
    #[arg(long = "head-mb")]
    pub head_mb: Option<u64>,

    /// Output plan as JSON instead of a human-readable table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct RdmaArgs {
    /// Output as JSON instead of a human-readable summary.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct PreviewArgs {
    /// Model identifier for labeling (or local checkpoint directory whose
    /// `config.json` and `.safetensors` sizes are read automatically).
    #[arg(short, long = "model")]
    pub model: Option<String>,

    /// Number of transformer decoder layers (auto-read from `--model` if omitted).
    #[arg(long = "layers")]
    pub layers: Option<usize>,

    /// Total parameter weight footprint in GiB (auto-read from `--model` if omitted).
    #[arg(long = "weight-gb")]
    pub weight_gb: Option<f64>,

    /// Estimated KV cache + activation budget in GiB.
    #[arg(long = "kv-gb", default_value_t = 2.0)]
    pub kv_gb: f64,

    /// Number of query heads.
    #[arg(long = "heads", default_value_t = 32)]
    pub heads: usize,

    /// Number of key/value heads (for GQA tensor-parallel divisibility checks).
    #[arg(long = "kv-heads", default_value_t = 8)]
    pub kv_heads: usize,

    /// Output as JSON instead of a human-readable table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct KeygenArgs {
    /// Where to write the secret (default: ~/.pmetal/cluster_secret).
    #[arg(long, value_name = "PATH")]
    pub output: Option<std::path::PathBuf>,

    /// Replace an existing secret. Machines still holding the old one can
    /// no longer join the cluster.
    #[arg(long)]
    pub force: bool,
}

/// Default TTL for `pmetal cluster init` join tokens (15 minutes).
pub const DEFAULT_JOIN_TOKEN_TTL_SECS: u64 = 900;

#[derive(Args, Debug)]
pub struct InitArgs {
    /// Logical cluster name bound into the signed join token.
    #[arg(long = "cluster-name", default_value = "pmetal-default")]
    pub cluster_name: String,

    /// Coordinator `ip:port` advertised inside the join token (defaults to the
    /// highest-priority local interface on port 52416).
    #[arg(long)]
    pub coordinator: Option<String>,

    /// Time-to-live for the minted join token in seconds (`1..=86400`).
    #[arg(long = "ttl-secs", default_value_t = DEFAULT_JOIN_TOKEN_TTL_SECS)]
    pub ttl_secs: u64,

    /// Path to the cluster secret file (default: `~/.pmetal/cluster_secret`).
    #[arg(long = "secret-path", value_name = "PATH")]
    pub secret_path: Option<std::path::PathBuf>,

    /// Where to persist the minted join token file with mode `0600`
    /// (default: `~/.pmetal/cluster_join_token`).
    #[arg(long = "token-file", value_name = "PATH")]
    pub token_file: Option<std::path::PathBuf>,

    /// Replace an existing cluster secret before minting the join token.
    #[arg(long)]
    pub force: bool,

    /// Output onboarding summary as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct JoinArgs {
    /// Join token string (`pmetal_join_v1.<payload>.<hmac>`). May also be
    /// supplied via `--token-file` or `PMETAL_JOIN_TOKEN`.
    #[arg(long)]
    pub token: Option<String>,

    /// Path to a mode-600 file containing the join token.
    #[arg(long = "token-file", value_name = "PATH")]
    pub token_file: Option<std::path::PathBuf>,

    /// Path to the cluster secret used to verify the token's HMAC-SHA256
    /// signature (default: `PMETAL_CLUSTER_SECRET` or `~/.pmetal/cluster_secret`).
    #[arg(long = "secret-path", value_name = "PATH")]
    pub secret_path: Option<std::path::PathBuf>,

    /// Where to persist the verified node join record (mode `0600`; default:
    /// `~/.pmetal/cluster_join_token`).
    #[arg(long = "output-token-file", value_name = "PATH")]
    pub output_token_file: Option<std::path::PathBuf>,

    /// Output verification result as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Shared mDNS peer-discovery options (`cluster up`, `cluster bench`, `cluster pipeline-bench`).
#[derive(Args, Debug)]
pub struct ClusterDiscoveryArgs {
    /// Port for libp2p / mDNS discovery.
    #[arg(long = "discovery-port", default_value = "52415")]
    pub discovery_port: u16,

    /// Minimum peer count before forming a ring (excluding self).
    #[arg(long = "min-peers", default_value = "1")]
    pub min_peers: usize,

    /// Discovery timeout in seconds.
    #[arg(long = "timeout", default_value = "60")]
    pub timeout_secs: u64,
}

#[derive(Args, Debug)]
pub struct UpArgs {
    /// Port for gradient/activation exchange.
    #[arg(long = "gradient-port", default_value = "52416")]
    pub gradient_port: u16,

    #[command(flatten)]
    pub discovery: ClusterDiscoveryArgs,

    /// Print status snapshot every N seconds while running.
    #[arg(long = "status-interval", default_value = "10")]
    pub status_interval_secs: u64,
}

#[derive(Args, Debug)]
pub struct StatusArgs {
    /// Discovery port (must match the port the cluster uses).
    #[arg(long = "discovery-port", default_value = "52415")]
    pub discovery_port: u16,

    /// Gradient port (used to populate addresses in the status snapshot).
    #[arg(long = "gradient-port", default_value = "52416")]
    pub gradient_port: u16,

    /// How long to wait for peer announcements before printing.
    /// 30s gives a freshly-booted neighbour enough time to come up on
    /// Wi-Fi/Ethernet; bump higher when bringing up a cold cluster.
    #[arg(long = "wait", default_value = "30")]
    pub wait_secs: u64,

    /// Output as JSON instead of a human-readable table.
    #[arg(long)]
    pub json: bool,

    /// Skip discovery — just print local interface fabric classification.
    #[arg(long = "no-discovery")]
    pub no_discovery: bool,
}

#[derive(Args, Debug)]
pub struct PipelineBenchArgs {
    #[command(flatten)]
    pub discovery: ClusterDiscoveryArgs,

    /// Activation TCP port (next/prev ring).
    #[arg(long = "activation-port", default_value = "52417")]
    pub activation_port: u16,

    /// Result-loopback port (last-rank → first-rank tokens).
    #[arg(long = "result-port", default_value = "52418")]
    pub result_port: u16,

    /// Number of layers to spread across stages (only affects layer-range
    /// printout for the stub forward function).
    #[arg(long = "layers", default_value = "32")]
    pub num_layers: usize,

    /// Tokens to generate.
    #[arg(long = "tokens", default_value = "16")]
    pub tokens: usize,

    /// Hidden-state dimension for the stub activations.
    #[arg(long = "hidden-dim", default_value = "4096")]
    pub hidden_dim: usize,

    /// Vocabulary size for the stub logits (sets payload size last-rank → first).
    #[arg(long = "vocab", default_value = "32000")]
    pub vocab: usize,

    /// Output as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct InferArgs {
    /// Local checkpoint directory (must contain `config.json` and `.safetensors`).
    #[arg(short, long = "model")]
    pub model: std::path::PathBuf,

    /// Prompt text tokenized and driven from rank 0 (ignored on worker ranks).
    #[arg(short, long = "prompt", default_value = "Hello")]
    pub prompt: String,

    /// Maximum number of new tokens to generate.
    #[arg(long = "max-tokens", default_value_t = 64)]
    pub max_tokens: usize,

    /// Sampling temperature (omit or `<= 0` for greedy argmax).
    #[arg(long = "temperature")]
    pub temperature: Option<f32>,

    /// Nucleus (top-p) sampling threshold.
    #[arg(long = "top-p")]
    pub top_p: Option<f32>,

    /// Optional deterministic RNG seed for sampling.
    #[arg(long = "seed")]
    pub seed: Option<u64>,

    /// Intra-stage JACCL tensor-parallel clique size (`1` for pure PP).
    #[arg(long = "tp-size", default_value_t = 1)]
    pub tp_size: usize,

    /// Activation wire dtype (`f16`, `bf16`, or `f32`).
    #[arg(long = "wire-dtype", default_value = "f16", value_parser = ["f16", "bf16", "f32"])]
    pub wire_dtype: String,

    #[command(flatten)]
    pub discovery: ClusterDiscoveryArgs,

    /// Activation TCP port (next/prev ring).
    #[arg(long = "activation-port", default_value = "52417")]
    pub activation_port: u16,

    /// Result-loopback port (last-rank → first-rank tokens).
    #[arg(long = "result-port", default_value = "52418")]
    pub result_port: u16,

    /// Output final result as JSON instead of streaming tokens to stdout.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct BenchArgs {
    #[command(flatten)]
    pub discovery: ClusterDiscoveryArgs,

    /// Gradient port.
    #[arg(long = "gradient-port", default_value = "52416")]
    pub gradient_port: u16,

    /// Per-iteration payload size in MiB.
    #[arg(long = "mb", default_value = "64")]
    pub payload_mb: usize,

    /// Number of iterations.
    #[arg(long = "iters", default_value = "10")]
    pub iters: usize,

    /// Output as JSON.
    #[arg(long)]
    pub json: bool,
}
