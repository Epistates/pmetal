//! Implementations of `pmetal cluster …` subcommands.
//!
//! Each subcommand spins up its own [`AutoDiscoveryBackend`], does its job,
//! and exits. Multiple machines invoking the same subcommand at the same
//! time will discover each other via mDNS — there is no daemon.

use anyhow::{Context, Result};
use pmetal_distributed::activation_codec::ActivationCodec;
use pmetal_distributed::activation_transport::DtypeTag;
use pmetal_distributed::auto::{AutoDiscoveryBackend, AutoDiscoveryConfig};
use pmetal_distributed::cluster_runtime::{
    BenchSample, ClusterStatus, join_cluster, median_gbps, run_allreduce_bench, snapshot_status,
};
use pmetal_distributed::fabric::{InterfaceKind, probe_local_fabric};
use pmetal_distributed::heterogeneous::{
    ModelMemorySpec, parse_peer_spec, plan_heterogeneous_pipeline,
};
use pmetal_distributed::namespace::{CURRENT_WIRE_VERSION, WireCompatibilityTag};
use pmetal_distributed::pipeline::{
    HybridJacclPpConfig, HybridJacclPpOrchestrator, PipelineSamplingConfig, PipelineStageConfig,
    PipelineStageExecutor,
};
use pmetal_distributed::pipeline_harness::{PipelineHarness, PipelineHarnessConfig};
use pmetal_distributed::rdma::LocalRdmaCapabilities;
use pmetal_distributed::shard_plan::{
    ModelWorkloadSpec, PlacementNodeState, preview_cluster_placements,
};
use pmetal_distributed::topology::NodeProfile;
use pmetal_distributed::{ActivationMessage, DistributedError, DistributedResult};
use pmetal_distributed::{ClusterSecret, DistributedBackend, McdmaAvailability};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::cli::cluster::{
    BenchArgs, ClusterDiscoveryArgs, ClusterSubcommand, InferArgs, InitArgs, JoinArgs, KeygenArgs,
    PipelineBenchArgs, PlanArgs, PreviewArgs, RdmaArgs, StatusArgs, UpArgs,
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
        ClusterSubcommand::Infer(args) => run_infer(args).await,
        ClusterSubcommand::Keygen(args) => run_keygen(args),
        ClusterSubcommand::Init(args) => run_init(args),
        ClusterSubcommand::Join(args) => run_join(args),
        ClusterSubcommand::Rdma(args) => run_rdma(args),
        ClusterSubcommand::Preview(args) => run_preview(args),
        ClusterSubcommand::Plan(args) => run_plan(args),
    }
}

// ─── Cluster Onboarding Wizard (`init` & `join`, TTL-Expiring HMAC-SHA256) ──

/// Wire prefix identifying v1 TTL-expiring HMAC-SHA256 cluster join tokens.
pub const JOIN_TOKEN_PREFIX: &str = "pmetal_join_v1";

/// Environment variable optionally supplying a cluster join token.
pub const JOIN_TOKEN_ENV_VAR: &str = "PMETAL_JOIN_TOKEN";

/// Maximum permitted join-token TTL (24 hours).
pub const MAX_JOIN_TOKEN_TTL_SECS: u64 = 86_400;

const JOIN_TOKEN_KEY_DOMAIN: &[u8] = b"pmetal/cluster-join-token-hmac-key/v1";
const DEFAULT_JOIN_TOKEN_FILENAME: &str = "cluster_join_token";

/// Signed claims carried inside a TTL-expiring cluster join token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JoinTokenPayload {
    /// Join token schema version (currently `1`).
    pub version: u8,
    /// Cluster name this token admits a peer into.
    pub cluster_name: String,
    /// Coordinator `ip:port` endpoint advertised by `cluster init`.
    pub coordinator: String,
    /// Token issuance timestamp (Unix seconds).
    pub issued_at_unix: u64,
    /// Token expiration timestamp (Unix seconds, inclusive).
    pub expires_at_unix: u64,
    /// 128-bit CSPRNG nonce encoded as 32 lowercase hex characters.
    pub nonce_hex: String,
    /// Wire protocol version required for cluster compatibility.
    pub wire_version: u16,
}

/// Verified join-token claims plus remaining TTL at verification time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedJoin {
    pub payload: JoinTokenPayload,
    pub remaining_secs: u64,
}

/// RFC 2104 HMAC-SHA256 implemented over `sha2::Sha256`.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK_LEN: usize = 64;
    let mut k0 = [0u8; BLOCK_LEN];
    if key.len() > BLOCK_LEN {
        let hashed = Sha256::digest(key);
        k0[..32].copy_from_slice(&hashed);
    } else {
        k0[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_LEN];
    let mut opad = [0x5cu8; BLOCK_LEN];
    for ((ip, op), &kb) in ipad.iter_mut().zip(&mut opad).zip(&k0) {
        *ip ^= kb;
        *op ^= kb;
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let outer_digest = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&outer_digest);
    out
}

/// Constant-time byte-slice comparison (no early exit on differing bytes).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn derive_join_hmac_key(secret: &ClusterSecret) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((JOIN_TOKEN_KEY_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(JOIN_TOKEN_KEY_DOMAIN);
    hasher.update(secret.to_hex().as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex(text: &str) -> Result<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.is_ascii() {
        anyhow::bail!("invalid hex encoding in join token");
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    for pair in text.as_bytes().as_chunks::<2>().0 {
        let digits = std::str::from_utf8(pair).context("non-UTF-8 hex pair")?;
        let byte = u8::from_str_radix(digits, 16).context("invalid hex digit in join token")?;
        out.push(byte);
    }
    Ok(out)
}

fn current_unix_secs() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?
        .as_secs())
}

fn default_join_token_path() -> Result<PathBuf> {
    let secret_path = ClusterSecret::default_path().context("cannot locate ~/.pmetal directory")?;
    let parent = secret_path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("cluster secret path has no parent directory"))?;
    Ok(parent.join(DEFAULT_JOIN_TOKEN_FILENAME))
}

/// Atomically write `content` to `path` with strict owner-only `0600` (`chmod 600`)
/// permissions on Unix.
pub fn write_owner_only_file(path: &Path, content: &str) -> Result<()> {
    use std::io::Write as _;

    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("failed to create directory {}", dir.display()))?;
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("cluster_token"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);

    let result = (|| -> Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create {}", tmp_path.display()))?;
        file.write_all(content.as_bytes())
            .with_context(|| format!("failed to write {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to sync {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))
                .with_context(|| format!("failed to chmod 600 {}", tmp_path.display()))?;
        }
        std::fs::rename(&tmp_path, path)
            .with_context(|| format!("failed to persist {}", path.display()))?;
        Ok(())
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    result
}

/// Generate a TTL-expiring HMAC-SHA256 cluster join token keyed by `secret`.
pub fn mint_join_token(
    secret: &ClusterSecret,
    cluster_name: &str,
    coordinator: &str,
    ttl_secs: u64,
    now_unix: u64,
) -> Result<(String, JoinTokenPayload)> {
    let cluster_name = cluster_name.trim();
    if cluster_name.is_empty() {
        anyhow::bail!("cluster name cannot be empty");
    }
    let coordinator = coordinator.trim();
    if coordinator.is_empty() {
        anyhow::bail!("coordinator address cannot be empty");
    }
    if ttl_secs == 0 || ttl_secs > MAX_JOIN_TOKEN_TTL_SECS {
        anyhow::bail!("join token TTL {ttl_secs}s out of bounds (1..={MAX_JOIN_TOKEN_TTL_SECS}s)");
    }
    let mut nonce = [0u8; 16];
    rand::fill(&mut nonce);
    let expires_at_unix = now_unix
        .checked_add(ttl_secs)
        .ok_or_else(|| anyhow::anyhow!("join token expiration timestamp overflow"))?;

    let payload = JoinTokenPayload {
        version: 1,
        cluster_name: cluster_name.to_owned(),
        coordinator: coordinator.to_owned(),
        issued_at_unix: now_unix,
        expires_at_unix,
        nonce_hex: encode_hex_lower(&nonce),
        wire_version: CURRENT_WIRE_VERSION,
    };
    let payload_json =
        serde_json::to_vec(&payload).context("failed to serialize join token payload")?;
    let payload_hex = encode_hex_lower(&payload_json);
    let signing_input = format!("{JOIN_TOKEN_PREFIX}.{payload_hex}");
    let key = derive_join_hmac_key(secret);
    let mac = hmac_sha256(&key, signing_input.as_bytes());
    let token = format!("{signing_input}.{}", encode_hex_lower(&mac));
    Ok((token, payload))
}

/// Verify a TTL-expiring HMAC-SHA256 cluster join token using constant-time
/// MAC comparison and strict TTL & schema validation.
pub fn verify_join_token(
    token: &str,
    secret: &ClusterSecret,
    now_unix: u64,
) -> Result<VerifiedJoin> {
    let trimmed = token.trim();
    let mut parts = trimmed.split('.');
    let prefix = parts.next().unwrap_or_default();
    let payload_hex = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("malformed join token: missing payload segment"))?;
    let mac_hex = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("malformed join token: missing HMAC segment"))?;
    if parts.next().is_some() {
        anyhow::bail!("malformed join token: unexpected extra segments");
    }
    if prefix != JOIN_TOKEN_PREFIX {
        anyhow::bail!("unsupported join token prefix '{prefix}' (expected '{JOIN_TOKEN_PREFIX}')");
    }

    let provided_mac = decode_hex(mac_hex).context("malformed join token HMAC hex")?;
    if provided_mac.len() != 32 {
        anyhow::bail!(
            "malformed join token HMAC length {} (expected 32 bytes)",
            provided_mac.len()
        );
    }

    let signing_input = format!("{prefix}.{payload_hex}");
    let key = derive_join_hmac_key(secret);
    let expected_mac = hmac_sha256(&key, signing_input.as_bytes());
    if !constant_time_eq(&expected_mac, &provided_mac) {
        anyhow::bail!(
            "join token HMAC-SHA256 verification failed (forged token or wrong cluster secret)"
        );
    }

    let payload_bytes = decode_hex(payload_hex).context("malformed join token payload hex")?;
    let payload: JoinTokenPayload =
        serde_json::from_slice(&payload_bytes).context("invalid join token payload JSON")?;
    if payload.version != 1 {
        anyhow::bail!(
            "unsupported join token version {} (expected 1)",
            payload.version
        );
    }
    if payload.wire_version != CURRENT_WIRE_VERSION {
        anyhow::bail!(
            "join token wire version {} does not match local wire version {}",
            payload.wire_version,
            CURRENT_WIRE_VERSION
        );
    }
    if payload.issued_at_unix > payload.expires_at_unix {
        anyhow::bail!("join token has invalid timestamp range (issued_at > expires_at)");
    }
    if now_unix > payload.expires_at_unix {
        let expired_by = now_unix - payload.expires_at_unix;
        anyhow::bail!(
            "join token expired {expired_by}s ago (expired at unix={}); mint a fresh token with `pmetal cluster init`",
            payload.expires_at_unix
        );
    }

    let remaining_secs = payload.expires_at_unix.saturating_sub(now_unix);
    Ok(VerifiedJoin {
        payload,
        remaining_secs,
    })
}

/// Format `pmetal cluster init` output as JSON or human onboarding instructions.
pub fn format_init_output(
    token: &str,
    payload: &JoinTokenPayload,
    secret_path: &Path,
    token_path: &Path,
    json: bool,
) -> Result<String> {
    if json {
        serde_json::to_string_pretty(&serde_json::json!({
            "status": "initialized",
            "cluster_name": payload.cluster_name,
            "coordinator": payload.coordinator,
            "wire_version": payload.wire_version,
            "issued_at_unix": payload.issued_at_unix,
            "expires_at_unix": payload.expires_at_unix,
            "ttl_secs": payload.expires_at_unix.saturating_sub(payload.issued_at_unix),
            "secret_path": secret_path,
            "token_file": token_path,
            "token": token,
        }))
        .context("failed to format cluster init JSON")
    } else {
        let ttl = payload
            .expires_at_unix
            .saturating_sub(payload.issued_at_unix);
        Ok(format!(
            "Initialized PMetal cluster '{}'\n\
             \x20 coordinator: {coord}\n\
             \x20 secret file: {secret} (mode 0600)\n\
             \x20 token file:  {tok_file} (mode 0600)\n\
             \x20 expires in:  {ttl}s (unix={exp})\n\n\
             Onboarding steps for each worker Mac:\n\
             \x20 1. Copy {secret} to ~/.pmetal/cluster_secret (chmod 600) over a trusted channel.\n\
             \x20 2. Run:\n\
             \x20      pmetal cluster join --token {token}\n\
             \x20 3. Start the ring:\n\
             \x20      pmetal cluster up",
            payload.cluster_name,
            coord = payload.coordinator,
            secret = secret_path.display(),
            tok_file = token_path.display(),
            exp = payload.expires_at_unix,
        ))
    }
}

/// Format `pmetal cluster join` output as JSON or human summary.
pub fn format_join_output(
    verified: &VerifiedJoin,
    secret_path: &Path,
    token_path: &Path,
    json: bool,
) -> Result<String> {
    if json {
        serde_json::to_string_pretty(&serde_json::json!({
            "status": "joined",
            "cluster_name": verified.payload.cluster_name,
            "coordinator": verified.payload.coordinator,
            "wire_version": verified.payload.wire_version,
            "issued_at_unix": verified.payload.issued_at_unix,
            "expires_at_unix": verified.payload.expires_at_unix,
            "remaining_secs": verified.remaining_secs,
            "secret_path": secret_path,
            "token_file": token_path,
        }))
        .context("failed to format cluster join JSON")
    } else {
        Ok(format!(
            "Verified cluster join token for '{}'\n\
             \x20 coordinator: {coord}\n\
             \x20 wire ABI:    v{wire}\n\
             \x20 valid for:   {rem}s remaining\n\
             \x20 secret:      {secret}\n\
             \x20 saved token: {tok_file} (mode 0600)\n\n\
             Next step: run `pmetal cluster up` to connect to the ring.",
            verified.payload.cluster_name,
            coord = verified.payload.coordinator,
            wire = verified.payload.wire_version,
            rem = verified.remaining_secs,
            secret = secret_path.display(),
            tok_file = token_path.display(),
        ))
    }
}

fn default_coordinator_addr() -> String {
    let fabric = probe_local_fabric();
    if let Some((ip, _)) = fabric.advertised_addrs().into_iter().next() {
        std::net::SocketAddr::new(ip, 52416).to_string()
    } else {
        "127.0.0.1:52416".to_owned()
    }
}

fn run_init(args: InitArgs) -> Result<()> {
    let secret_path = match args.secret_path {
        Some(path) => path,
        None => {
            ClusterSecret::default_path().context("cannot locate default cluster secret path")?
        }
    };
    let token_path = match args.token_file {
        Some(path) => path,
        None => default_join_token_path()?,
    };

    let secret = if args.force || !secret_path.exists() {
        if args.force && secret_path.exists() {
            std::fs::remove_file(&secret_path)
                .with_context(|| format!("cannot replace {}", secret_path.display()))?;
        }
        let generated = ClusterSecret::generate();
        generated.save_new(&secret_path).with_context(|| {
            format!("cannot create cluster secret at {}", secret_path.display())
        })?;
        generated
    } else {
        ClusterSecret::load(&secret_path)
            .with_context(|| format!("cannot load existing secret at {}", secret_path.display()))?
    };

    let coordinator = args.coordinator.unwrap_or_else(default_coordinator_addr);
    let now = current_unix_secs()?;
    let (token, payload) = mint_join_token(
        &secret,
        &args.cluster_name,
        &coordinator,
        args.ttl_secs,
        now,
    )?;
    write_owner_only_file(&token_path, &format!("{token}\n"))?;
    println!(
        "{}",
        format_init_output(&token, &payload, &secret_path, &token_path, args.json)?
    );
    Ok(())
}

fn run_join(args: JoinArgs) -> Result<()> {
    let secret_path = match args.secret_path {
        Some(path) => path,
        None => {
            ClusterSecret::default_path().context("cannot locate default cluster secret path")?
        }
    };
    let secret = if secret_path.exists() {
        ClusterSecret::load(&secret_path)
            .with_context(|| format!("failed to load cluster secret {}", secret_path.display()))?
    } else {
        ClusterSecret::resolve().context(
            "no cluster secret found; copy ~/.pmetal/cluster_secret (mode 600) or set PMETAL_CLUSTER_SECRET first",
        )?
    };

    let token = if let Some(inline) = args.token {
        inline
    } else if let Some(ref path) = args.token_file {
        std::fs::read_to_string(path)
            .with_context(|| format!("failed to read join token file {}", path.display()))?
    } else if let Ok(env_token) = std::env::var(JOIN_TOKEN_ENV_VAR) {
        env_token
    } else {
        anyhow::bail!(
            "provide a join token via --token <TOKEN>, --token-file <PATH>, or {JOIN_TOKEN_ENV_VAR}"
        );
    };

    let now = current_unix_secs()?;
    let verified = verify_join_token(&token, &secret, now)?;
    let out_token_path = match args.output_token_file {
        Some(path) => path,
        None => default_join_token_path()?,
    };
    write_owner_only_file(&out_token_path, &format!("{}\n", token.trim()))?;
    println!(
        "{}",
        format_join_output(&verified, &secret_path, &out_token_path, args.json)?
    );
    Ok(())
}

/// Create the cluster secret that authenticates and encrypts the ring.
fn run_keygen(args: KeygenArgs) -> Result<()> {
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

struct BenchStageExecutor {
    config: PipelineStageConfig,
    hidden_dim: usize,
    vocab: usize,
}

impl BenchStageExecutor {
    fn synthetic_msg(&self, nonce: u64) -> ActivationMessage {
        let shape = if self.config.is_last {
            vec![1u32, 1, self.vocab.max(1) as u32]
        } else {
            vec![1u32, 1, self.hidden_dim.max(1) as u32]
        };
        let elems = shape
            .iter()
            .fold(1usize, |a, &d| a.saturating_mul(d as usize));
        ActivationMessage {
            nonce,
            layer_id: self.config.layer_range.end.saturating_sub(1) as u32,
            shape,
            dtype: DtypeTag::Float32,
            data: vec![0u8; elems * 4],
        }
    }
}

impl PipelineStageExecutor for BenchStageExecutor {
    fn stage_config(&self) -> &PipelineStageConfig {
        &self.config
    }

    fn forward_stage<'life0, 'life1, 'async_trait>(
        &'life0 mut self,
        activation: &'life1 ActivationMessage,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = DistributedResult<ActivationMessage>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let msg = self.synthetic_msg(activation.nonce);
        Box::pin(async move { Ok(msg) })
    }

    fn forward_next_token<'life0, 'async_trait>(
        &'life0 mut self,
        _token_id: u32,
        nonce: u64,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = DistributedResult<ActivationMessage>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        let msg = self.synthetic_msg(nonce);
        Box::pin(async move { Ok(msg) })
    }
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

    let local_stage = harness.plan.local_stage().clone();
    let pp_cfg = HybridJacclPpConfig::new(
        local_stage.clone(),
        0,
        1,
        local_rank,
        world_size,
        args.tokens,
        vec![u32::MAX],
        args.vocab as u32,
    )
    .map_err(|e| anyhow::anyhow!("hybrid PP config invalid: {e}"))?;
    let executor = BenchStageExecutor {
        config: local_stage,
        hidden_dim: args.hidden_dim,
        vocab: args.vocab,
    };
    let mut orchestrator = HybridJacclPpOrchestrator::new(pp_cfg, harness.stage, executor);

    if local_rank == 0 {
        let initial = ActivationMessage {
            nonce: 0,
            layer_id: 0,
            shape: vec![1u32, 1, args.hidden_dim as u32],
            dtype: DtypeTag::Float32,
            data: vec![0u8; args.hidden_dim * 4],
        };

        let start = std::time::Instant::now();
        let tokens = orchestrator
            .run_prompt(initial)
            .await
            .context("hybrid PP first-shard generate")?;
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
                "executor": "synthetic-transport-bench",
            });
            println!("{}", serde_json::to_string_pretty(&json)?);
        } else {
            println!(
                "Generated {} tokens in {:.2} ms ({:.2} tok/s, synthetic transport bench via HybridJacclPpOrchestrator)",
                tokens.len(),
                elapsed.as_secs_f64() * 1000.0,
                tps,
            );
        }
    } else {
        orchestrator
            .run_worker_loop()
            .await
            .map_err(|e| match e {
                DistributedError::Protocol(ref s) if s.contains("closed") => e,
                other => other,
            })
            .context("hybrid PP worker loop")?;
        if !args.json {
            println!(
                "rank {} finished HybridJacclPpOrchestrator worker loop",
                local_rank
            );
        }
    }

    Ok(())
}

async fn run_infer(args: InferArgs) -> Result<()> {
    use pmetal::distributed_stage::{
        DynamicModelStageExecutor, StageLoadConfig, encode_prompt_tokens,
        read_checkpoint_stage_meta,
    };
    use std::io::Write as _;

    let wire_dtype = match args.wire_dtype.as_str() {
        "f16" => DtypeTag::Float16,
        "bf16" => DtypeTag::BFloat16,
        "f32" => DtypeTag::Float32,
        other => anyhow::bail!("unsupported --wire-dtype '{other}' (expected f16, bf16, or f32)"),
    };
    let codec = match wire_dtype {
        DtypeTag::Float16 => ActivationCodec::Float16,
        _ => ActivationCodec::None,
    };
    let meta = read_checkpoint_stage_meta(&args.model)
        .map_err(|e| anyhow::anyhow!("failed to inspect checkpoint metadata: {e}"))?;

    let gradient_port = args.activation_port.checked_add(100).ok_or_else(|| {
        anyhow::anyhow!(
            "--activation-port {} must be <= 65435 so gradient_port does not overflow u16",
            args.activation_port
        )
    })?;
    let cfg = discovery_config(&args.discovery, gradient_port);
    let backend = join_cluster(
        cfg,
        args.discovery.min_peers,
        Duration::from_secs(args.discovery.timeout_secs),
    )
    .await
    .context("failed to join cluster for inference")?;

    let world = backend.world_size();
    if world < 2 {
        anyhow::bail!("cluster infer requires at least 2 ranks (got {})", world);
    }

    let harness_cfg = PipelineHarnessConfig {
        num_layers: meta.num_layers,
        activation_port: args.activation_port,
        result_port: args.result_port,
        wire_dtype,
        codec,
        connection_timeout_ms: 30_000,
        max_retries: 60,
        ..PipelineHarnessConfig::default()
    };
    let harness = PipelineHarness::start(backend, harness_cfg)
        .await
        .context("pipeline harness start")?;
    let local_rank = harness.plan.local_rank;
    let world_size = harness.plan.world_size();
    let local_stage = harness.plan.local_stage().clone();

    let tokenizer = if local_rank == 0 {
        Some(
            pmetal_data::Tokenizer::from_model_dir(&args.model)
                .map_err(|e| anyhow::anyhow!("failed to load tokenizer: {e}"))?,
        )
    } else {
        None
    };
    let prompt_ids = if let Some(ref tok) = tokenizer {
        tok.encode(&args.prompt)
            .map_err(|e| anyhow::anyhow!("failed to tokenize prompt: {e}"))?
    } else {
        Vec::new()
    };
    let max_seq_len = prompt_ids.len().saturating_add(args.max_tokens).max(16) + 64;

    let executor = DynamicModelStageExecutor::load(StageLoadConfig {
        model_dir: args.model.clone(),
        stage_config: local_stage.clone(),
        max_seq_len,
        keep_quantized: true,
        tp_group_size: args.tp_size.max(1),
        tp_group: None,
    })
    .map_err(|e| anyhow::anyhow!("failed to load pipeline stage: {e}"))?;

    let mut stop_tokens = Vec::new();
    if let Some(ref tok) = tokenizer
        && let Some(eos) = tok.eos_token_id()
    {
        stop_tokens.push(eos);
    }
    let mut pp_cfg = HybridJacclPpConfig::new(
        local_stage,
        0,
        args.tp_size.max(1),
        local_rank,
        world_size,
        args.max_tokens,
        stop_tokens,
        meta.vocab_size,
    )
    .map_err(|e| anyhow::anyhow!("hybrid PP config invalid: {e}"))?;
    if args.temperature.is_some() || args.top_p.is_some() {
        let mut sampling = PipelineSamplingConfig::new(
            args.temperature.unwrap_or(0.0),
            args.top_p.unwrap_or(1.0),
        );
        if let Some(seed) = args.seed {
            sampling = sampling.with_seed(seed);
        }
        pp_cfg = pp_cfg.with_sampling(sampling);
    }
    let mut orchestrator = HybridJacclPpOrchestrator::new(pp_cfg, harness.stage, executor);

    if local_rank == 0 {
        let init = encode_prompt_tokens(&prompt_ids, 1);
        let start = std::time::Instant::now();
        let tok_ref = tokenizer.as_ref();
        let json_mode = args.json;
        let tokens = orchestrator
            .run_prompt_streaming(init, |tok_id| {
                if !json_mode
                    && let Some(tok) = tok_ref
                    && let Ok(piece) = tok.decode(&[tok_id])
                {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            })
            .await
            .context("hybrid PP inference failed")?;
        let elapsed = start.elapsed();
        let decoded = tokenizer
            .as_ref()
            .and_then(|t| t.decode(&tokens).ok())
            .unwrap_or_default();
        if args.json {
            let tps = if elapsed.as_secs_f64() > 0.0 {
                tokens.len() as f64 / elapsed.as_secs_f64()
            } else {
                0.0
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "rank": 0,
                    "world_size": world_size,
                    "tp_size": args.tp_size.max(1),
                    "prompt_tokens": prompt_ids.len(),
                    "generated_tokens": tokens.len(),
                    "token_ids": tokens,
                    "text": decoded,
                    "elapsed_ms": elapsed.as_secs_f64() * 1000.0,
                    "tokens_per_sec": tps,
                }))?
            );
        } else {
            println!();
        }
    } else {
        orchestrator
            .run_worker_loop()
            .await
            .context("hybrid PP worker loop")?;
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
    let mcdma = McdmaAvailability::probe();
    let tag = local_wire_tag();
    let tag_hex: String = tag.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "rdma_ready": caps.is_ready(),
                "capabilities": caps,
                "mcdma_ready": mcdma.is_available(),
                "mcdma": mcdma,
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
        println!("  mcdma_ready:    {} ({:?})", mcdma.is_available(), mcdma);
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
            "fits": plan.fits(),
            "usable_budget_bytes": plan.usable_budget_bytes,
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
            if ls["fits"] == false {
                println!(
                    "No decoder split fits the available memory. Showing the lowest estimated peak."
                );
            }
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

/// Infer a rough Q4-equivalent `(layers, per_layer_mb, embed_mb, head_mb)` preset
/// from a model identifier so users can run `pmetal cluster plan` before downloading.
fn infer_model_preset_mb(model_id: &str) -> Option<(usize, u64, u64, u64)> {
    let lower = model_id.to_ascii_lowercase();
    let has_tag = |tag: &str| {
        lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
            .any(|tok| tok == tag)
    };
    if has_tag("70b") || has_tag("72b") {
        Some((80, 512, 1024, 1024))
    } else if has_tag("32b") || has_tag("30b") || has_tag("34b") {
        Some((64, 300, 768, 768))
    } else if has_tag("14b") || has_tag("13b") {
        Some((48, 192, 512, 512))
    } else if has_tag("8b") || has_tag("7b") || has_tag("9b") {
        Some((32, 160, 512, 512))
    } else if has_tag("4b") || has_tag("3b") {
        Some((36, 72, 256, 256))
    } else if has_tag("2b")
        || has_tag("1.5b")
        || has_tag("1b")
        || has_tag("0.6b")
        || has_tag("0.5b")
    {
        Some((28, 32, 128, 128))
    } else {
        None
    }
}

fn resolve_model_memory_spec(args: &PlanArgs) -> Result<ModelMemorySpec> {
    const MIB: u64 = 1u64 << 20;
    let model_path = Path::new(&args.model);
    let mut num_layers = args.layers;
    let mut per_layer_weight_bytes = args.layer_bytes_mb.map(|mb| mb.saturating_mul(MIB));
    let mut embedding_bytes = args.embedding_mb.map(|mb| mb.saturating_mul(MIB));
    let mut head_bytes = args.head_mb.map(|mb| mb.saturating_mul(MIB));

    if model_path.is_dir()
        && let Some((layers, _heads, _kv_heads, weight_bytes)) = inspect_local_model_dir(model_path)
    {
        num_layers.get_or_insert(layers);
        let non_layer = pmetal_models::SafetensorsLayerStreamer::open(model_path)
            .ok()
            .map(|s| s.non_layer_bytes())
            .unwrap_or(weight_bytes / 20);
        let half_non_layer = non_layer / 2;
        embedding_bytes.get_or_insert(half_non_layer);
        head_bytes.get_or_insert(non_layer.saturating_sub(half_non_layer));
        if weight_bytes > 0 && layers > 0 {
            let body = weight_bytes.saturating_sub(non_layer);
            per_layer_weight_bytes.get_or_insert(body / layers as u64);
        }
    }

    if (num_layers.is_none() || per_layer_weight_bytes.is_none())
        && let Some((layers, layer_mb, embed_mb, head_mb)) = infer_model_preset_mb(&args.model)
    {
        num_layers.get_or_insert(layers);
        per_layer_weight_bytes.get_or_insert(layer_mb.saturating_mul(MIB));
        embedding_bytes.get_or_insert(embed_mb.saturating_mul(MIB));
        head_bytes.get_or_insert(head_mb.saturating_mul(MIB));
    }

    let num_layers = num_layers.ok_or_else(|| {
        anyhow::anyhow!(
            "cannot infer layer count for '{}'; point --model to a local checkpoint directory or pass --layers and --layer-bytes-mb",
            args.model
        )
    })?;
    let per_layer_weight_bytes = per_layer_weight_bytes.ok_or_else(|| {
        anyhow::anyhow!(
            "cannot infer per-layer weight size for '{}'; point --model to a local checkpoint directory or pass --layer-bytes-mb",
            args.model
        )
    })?;
    let default_end = per_layer_weight_bytes.saturating_mul(2);
    Ok(ModelMemorySpec {
        num_layers,
        per_layer_weight_bytes,
        embedding_bytes: embedding_bytes.unwrap_or(default_end),
        head_bytes: head_bytes.unwrap_or(default_end),
        kv_budget_per_layer_bytes: args.kv_mb_per_layer.saturating_mul(MIB),
    })
}

fn run_plan(args: PlanArgs) -> Result<()> {
    let mut peers = Vec::with_capacity(args.peers.len());
    for raw in &args.peers {
        let spec = parse_peer_spec(raw).map_err(|e| anyhow::anyhow!("{e}"))?;
        peers.push(spec);
    }
    let model = resolve_model_memory_spec(&args)?;
    let plan = plan_heterogeneous_pipeline(&peers, &model).map_err(|e| anyhow::anyhow!("{e}"))?;

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "model": args.model,
                "model_spec": model,
                "plan": plan,
            }))?
        );
        return Ok(());
    }

    const GIB_F: f64 = (1u64 << 30) as f64;
    println!(
        "Heterogeneous Cluster Plan for {} ({} layers, {:.2} MiB/layer + {:.2} MiB KV/layer)",
        args.model,
        model.num_layers,
        model.per_layer_weight_bytes as f64 / (1u64 << 20) as f64,
        model.kv_budget_per_layer_bytes as f64 / (1u64 << 20) as f64,
    );
    println!("  ring order:         {}", plan.ring_order.join(" -> "));
    println!(
        "  est bottleneck:     {:.2} tok/s\n",
        plan.estimated_bottleneck_tok_s
    );
    println!(
        "  {:<4} {:<14} {:<10} {:<11} {:>9} {:>9} {:>9} {:>10}",
        "RANK", "NODE", "CHIP", "LAYERS", "WEIGHTS", "KV", "HEADROOM", "EST TOK/S"
    );
    for s in &plan.stages {
        println!(
            "  {:<4} {:<14} {:<10} {:>3}..{:<6} {:>7.2}Gi {:>7.2}Gi {:>7.2}Gi {:>10.2}",
            s.rank,
            s.node_id,
            s.chip_name,
            s.layer_start,
            s.layer_end,
            s.weight_bytes as f64 / GIB_F,
            s.kv_bytes as f64 / GIB_F,
            s.headroom_bytes as f64 / GIB_F,
            s.estimated_stage_tok_s,
        );
    }
    if !plan.excluded_peers.is_empty() {
        println!("\nExcluded peers:");
        for ex in &plan.excluded_peers {
            println!("  - {} ({}): {}", ex.node_id, ex.chip_name, ex.reason);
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

    #[test]
    fn hmac_sha256_matches_rfc4231_test_vector() {
        // RFC 4231 Test Case 2: Key = "Jefe", Data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            encode_hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn join_token_valid_roundtrip_chmod_600_and_output_formats() {
        let tmp = tempfile::tempdir().unwrap();
        let secret_path = tmp.path().join("cluster_secret");
        let token_path = tmp.path().join("cluster_join_token");
        let secret = ClusterSecret::generate();
        secret.save_new(&secret_path).unwrap();

        let now = 1_750_000_000u64;
        let (token, payload) =
            mint_join_token(&secret, "studio-mesh", "169.254.1.1:52416", 900, now).unwrap();
        write_owner_only_file(&token_path, &format!("{token}\n")).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&token_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "token file must be chmod 600, got {:o}", mode);
        }

        // Verify valid join at now + 120s (780s remaining).
        let verified = verify_join_token(&token, &secret, now + 120).unwrap();
        assert_eq!(verified.payload, payload);
        assert_eq!(verified.remaining_secs, 780);

        // Both JSON and human output helpers succeed and contain expected fields.
        let init_json: serde_json::Value = serde_json::from_str(
            &format_init_output(&token, &payload, &secret_path, &token_path, true).unwrap(),
        )
        .unwrap();
        assert_eq!(init_json["status"], "initialized");
        assert_eq!(init_json["cluster_name"], "studio-mesh");
        assert_eq!(init_json["token"], token);

        let init_human =
            format_init_output(&token, &payload, &secret_path, &token_path, false).unwrap();
        assert!(init_human.contains("studio-mesh"));
        assert!(init_human.contains("mode 0600"));

        let join_json: serde_json::Value = serde_json::from_str(
            &format_join_output(&verified, &secret_path, &token_path, true).unwrap(),
        )
        .unwrap();
        assert_eq!(join_json["status"], "joined");
        assert_eq!(join_json["remaining_secs"], 780);

        let join_human = format_join_output(&verified, &secret_path, &token_path, false).unwrap();
        assert!(join_human.contains("Verified cluster join token"));
    }

    #[test]
    fn join_token_rejects_expired_ttl() {
        let secret = ClusterSecret::generate();
        let issued = 1_750_000_000u64;
        let (token, payload) =
            mint_join_token(&secret, "lab-cluster", "10.0.0.1:52416", 60, issued).unwrap();

        // Exact expiry timestamp is still valid (0s remaining).
        let at_edge = verify_join_token(&token, &secret, payload.expires_at_unix).unwrap();
        assert_eq!(at_edge.remaining_secs, 0);

        // One second past TTL must be rejected.
        let err = verify_join_token(&token, &secret, payload.expires_at_unix + 1).unwrap_err();
        assert!(
            err.to_string().contains("expired"),
            "expected expiry error, got: {err}"
        );
    }

    #[test]
    fn join_token_rejects_forged_hmac_and_wrong_secret() {
        let secret = ClusterSecret::generate();
        let wrong_secret = ClusterSecret::generate();
        let now = 1_750_000_000u64;
        let (token, _) =
            mint_join_token(&secret, "prod-ring", "192.168.1.10:52416", 300, now).unwrap();

        // Wrong cluster secret rejected.
        let wrong_err = verify_join_token(&token, &wrong_secret, now).unwrap_err();
        assert!(
            wrong_err.to_string().contains("HMAC-SHA256"),
            "expected HMAC error, got: {wrong_err}"
        );

        // Flip 1 character in the HMAC hex tag -> forged MAC rejected.
        let mut forged_mac = token.clone();
        let last = forged_mac.pop().unwrap();
        forged_mac.push(if last == '0' { '1' } else { '0' });
        let forged_err = verify_join_token(&forged_mac, &secret, now).unwrap_err();
        assert!(
            forged_err.to_string().contains("HMAC-SHA256"),
            "expected forged HMAC error, got: {forged_err}"
        );

        // Tamper 1 character in the payload segment -> rejected before trusting payload.
        let parts: Vec<&str> = token.split('.').collect();
        let mut bad_payload = parts[1].to_owned();
        let last_p = bad_payload.pop().unwrap();
        bad_payload.push(if last_p == '0' { '1' } else { '0' });
        let tampered = format!("{}.{}.{}", parts[0], bad_payload, parts[2]);
        assert!(verify_join_token(&tampered, &secret, now).is_err());

        // Malformed tokens rejected cleanly.
        assert!(verify_join_token("not-a-token", &secret, now).is_err());
        assert!(verify_join_token("bad_prefix.00.00", &secret, now).is_err());
    }
}
