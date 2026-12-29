# pmetal cluster

Multi-machine operations: discover peers, form a ring (Thunderbolt links preferred), and run distributed training or inference across it.

Machines find each other over mDNS and libp2p. Every link between ranks is authenticated and encrypted with keys derived from one shared secret, so create it once with `pmetal cluster keygen` and copy it to every machine, the way an SSH key is. A machine reads its secret from the `PMETAL_CLUSTER_SECRET` environment variable (64 hex characters), else from `~/.pmetal/cluster_secret` (readable by its owner only).

`pmetal train` joins a cluster with `--distributed-auto` (discover peers over mDNS) or `--distributed-peers` (explicit `ip:port` addresses), and `--compression-strategy` for the gradient exchange. The command is included in the `product` build through the `distributed` feature. `PMETAL_CLUSTER_NAME` (default `pmetal-default`) and `PMETAL_NAMESPACE` customize discovery isolation.

## Usage

```bash
pmetal cluster keygen [OPTIONS]
pmetal cluster init [OPTIONS]
pmetal cluster join [OPTIONS]
pmetal cluster rdma [--json]
pmetal cluster preview [OPTIONS]
pmetal cluster plan --model <MODEL> --peers <SPEC,...> [OPTIONS]
pmetal cluster up [OPTIONS]
pmetal cluster status [OPTIONS]
pmetal cluster infer --model <MODEL> --prompt <PROMPT> [OPTIONS]
pmetal cluster bench [OPTIONS]
pmetal cluster pipeline-bench [OPTIONS]
```

## pmetal cluster rdma

Probe local macOS Thunderbolt 5 RDMA / JACCL readiness (macOS 26.2+, `rdma_ctl` status, active `rdma_en*` ibverbs devices, and this node's wire-schema & build-ABI compatibility fingerprint).

| Option | Default | Description |
|--------|---------|-------------|
| `--json` | `false` | Print the RDMA capability and wire ABI report as JSON |

## pmetal cluster preview

Compute ranked placement plans (`LocalMetal`, `MlxJacclRdma`, `HybridJacclPp`, `MlxRing`, `DisaggregatedPd`, and zero-copy `SsdStreamed` safetensors layer streaming + streamed LoRA memory estimates) for a model workload on this host.

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | none | Optional local checkpoint directory (auto-reads `config.json`, safetensors total bytes, and computes exact layer-streaming residency) |
| `--layers` | inferred or required | Number of decoder layers |
| `--heads` | `32` | Number of attention query heads |
| `--kv-heads` | `8` | Number of KV heads |
| `--weight-gb` | inferred or required | Total model weight footprint in GiB |
| `--kv-gb` | `2.0` | Target KV cache memory budget in GiB |
| `--json` | `false` | Print ranked plans and streaming residency estimates as JSON |

## pmetal cluster plan

Compute a heterogeneous pipeline-parallel shard plan across unequal-RAM Apple Silicon machines. Reserves `max(2.5 GiB, 18% of RAM)` safety headroom per node, excludes peers that cannot safely hold even one layer (or satisfy embedding/head placement) with explicit reasons, and minimizes bottleneck stage latency.

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | Local checkpoint directory (reads `config.json` & `.safetensors` sizes) or named model ID (supports pre-download planning for common sizes like `70B`, `32B`, `14B`, `8B`, `3B`, `1B`) |
| `--peers` | required | Comma-separated or repeated peer specs: `id[:chip]:ram_gb[:bw_gbps[:link_gbps]]` |
| `--kv-mb-per-layer` | `64` | KV-cache memory budget reserved per decoder layer in MiB |
| `--layers` | inferred | Override number of decoder layers |
| `--layer-bytes-mb` | inferred | Override per-layer weight size in MiB |
| `--embedding-mb` | inferred | Override embedding table size in MiB |
| `--head-mb` | inferred | Override final norm + output head size in MiB |
| `--json` | `false` | Print the heterogeneous plan as JSON |

## pmetal cluster keygen

Create the cluster secret.

| Option | Default | Description |
|--------|---------|-------------|
| `--output` | `~/.pmetal/cluster_secret` | Where to write the secret |
| `--force` | `false` | Replace an existing secret. Machines still holding the old one can no longer join the cluster |

## pmetal cluster init

Initialize a cluster coordinator: ensure `~/.pmetal/cluster_secret` exists (`chmod 600`) and mint a TTL-expiring HMAC-SHA256 join token persisted to `~/.pmetal/cluster_join_token` (`chmod 600`).

| Option | Default | Description |
|--------|---------|-------------|
| `--cluster-name` | `pmetal-default` | Logical cluster name bound into the signed join token |
| `--coordinator` | best local NIC `:52416` | Coordinator `ip:port` advertised inside the join token |
| `--ttl-secs` | `900` | Join token time-to-live in seconds (`1..=86400`) |
| `--secret-path` | `~/.pmetal/cluster_secret` | Path to load or create the cluster secret |
| `--token-file` | `~/.pmetal/cluster_join_token` | Path to write the minted token file (mode `0600`) |
| `--force` | `false` | Replace an existing cluster secret before minting |
| `--json` | `false` | Print onboarding summary and token as JSON |

## pmetal cluster join

Verify a TTL-expiring HMAC-SHA256 join token using constant-time MAC verification against the cluster secret and persist the verified token file with mode `0600`.

| Option | Default | Description |
|--------|---------|-------------|
| `--token` | none | Inline join token (`pmetal_join_v1.<payload>.<hmac>`) |
| `--token-file` | none | Read join token from a file (or set `PMETAL_JOIN_TOKEN`) |
| `--secret-path` | `~/.pmetal/cluster_secret` | Path to the cluster secret used to verify the HMAC |
| `--output-token-file` | `~/.pmetal/cluster_join_token` | Where to persist the verified join token (mode `0600`) |
| `--json` | `false` | Print verification result as JSON |

## pmetal cluster up

Join the cluster: probe the local network interfaces, advertise over mDNS, wait for peers and form a ring. The command keeps the connection open so other nodes can reach this one for training or inference.

| Option | Default | Description |
|--------|---------|-------------|
| `--gradient-port` | `52416` | Port for gradient and activation exchange |
| `--discovery-port` | `52415` | Port for libp2p and mDNS discovery |
| `--min-peers` | `1` | Minimum peer count before forming a ring (excluding this machine) |
| `--timeout` | `60` | Discovery timeout in seconds |
| `--status-interval` | `10` | Print a status snapshot every N seconds while running |

## pmetal cluster status

Print the local network interfaces, the discovered peers and the fabric classification of each link.

| Option | Default | Description |
|--------|---------|-------------|
| `--discovery-port` | `52415` | Discovery port (must match the cluster's) |
| `--gradient-port` | `52416` | Gradient port, used to fill in addresses in the snapshot |
| `--wait` | `30` | Seconds to wait for peer announcements before printing; raise it when bringing up a cold cluster |
| `--json` | `false` | Print JSON instead of a table |
| `--no-discovery` | `false` | Skip discovery and print only the local interfaces' fabric classification |

## pmetal cluster bench

Run an all-reduce micro-benchmark across the ring and report the throughput per fabric.

| Option | Default | Description |
|--------|---------|-------------|
| `--discovery-port` | `52415` | Discovery port |
| `--gradient-port` | `52416` | Gradient port |
| `--timeout` | `60` | Discovery timeout in seconds |
| `--min-peers` | `1` | Minimum peers to wait for |
| `--mb` | `64` | Per-iteration payload in MiB |
| `--iters` | `10` | Number of iterations |
| `--json` | `false` | Print JSON |

## pmetal cluster infer

Run real layer-sharded pipeline-parallel or hybrid JACCL tensor-parallel inference across discovered cluster peers via `DynamicModelStageExecutor`.

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | Local checkpoint directory or Hugging Face model ID |
| `--prompt` | required | Input prompt |
| `--max-tokens` | `64` | Maximum tokens to generate |
| `--temperature` | `0.0` | Sampling temperature (`0.0` is greedy) |
| `--top-p` | `1.0` | Nucleus sampling threshold |
| `--seed` | random | Optional RNG seed |
| `--tp-size` | `1` | Tensor-parallel degree per stage (`> 1` enables hybrid JACCL-TP × PP) |
| `--wire-dtype` | `f16` | Inter-stage activation wire dtype (`f16`, `bf16`, `f32`, etc.) |
| `--discovery-port` | `52415` | Discovery port |
| `--activation-port` | `52417` | Inter-stage activation TCP port |
| `--result-port` | `52418` | Result-loopback TCP port (last rank to first rank) |
| `--timeout` | `60` | Discovery timeout in seconds |
| `--min-peers` | `1` | Minimum peers to wait for (excluding this machine) |
| `--json` | `false` | Print generated text and metrics as JSON |

## pmetal cluster pipeline-bench

Drive the pipeline-parallel harness end to end across the discovered peers with a stub forward function to verify transport and loopback without loading weights (use [`pmetal cluster infer`](#pmetal-cluster-infer) for real model inference).

| Option | Default | Description |
|--------|---------|-------------|
| `--discovery-port` | `52415` | Discovery port |
| `--activation-port` | `52417` | Activation TCP port (next and previous in the ring) |
| `--result-port` | `52418` | Result-loopback port (last rank to first rank) |
| `--timeout` | `60` | Discovery timeout in seconds |
| `--min-peers` | `1` | Minimum peers to wait for (excluding this machine) |
| `--layers` | `32` | Layers to spread across the stages (only affects the printed layer ranges) |
| `--tokens` | `16` | Tokens to generate |
| `--hidden-dim` | `4096` | Hidden-state dimension of the stub activations |
| `--vocab` | `32000` | Vocabulary size of the stub logits (sets the payload size from the last rank to the first) |
| `--json` | `false` | Print JSON |

## Examples

```bash
# On one machine: initialize the cluster and mint a TTL-expiring HMAC-SHA256 join token
pmetal cluster init --cluster-name studio-mesh --ttl-secs 900

# On each worker machine (after copying ~/.pmetal/cluster_secret with chmod 600):
pmetal cluster join --token-file ~/.pmetal/cluster_join_token --json

# Or generate only the raw secret:
pmetal cluster keygen

# Plan a heterogeneous pipeline across unequal-RAM Macs (before or after downloading):
pmetal cluster plan --model meta-llama/Llama-3.1-70B-Instruct --peers studio:M4-Max:128:546:120,mini:M1:8:68:40 --json

# On every machine: look at the interfaces and who is reachable
pmetal cluster status

# On every machine: join and measure the links
pmetal cluster up --min-peers 1
pmetal cluster bench --mb 64 --iters 10

# Train across the ring
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --distributed-auto
```

## See Also

- [pmetal train](/cli/train/): `--distributed-auto`, `--distributed-peers` and `--compression-strategy`
- [Feature Flags](/configuration/feature-flags/): The `distributed` feature
