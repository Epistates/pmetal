//! Pipeline-parallel inference runtime.
//!
//! Coordinates multiple `PipelineShard` instances across a cluster,
//! routing activations between stages via [`ActivationMessage`].
//!
//! The API node (rank 0, first shard) drives generation: it embeds tokens,
//! runs its local layers, sends the hidden state to the next shard, and
//! awaits the final logits from the last shard.
//!
//! # Generation loop
//!
//! [`PipelineGenerationLoop`] wires end-to-end autoregressive generation across the
//! full pipeline.  On the first shard call [`PipelineGenerationLoop::generate_first_shard`];
//! on every middle/last shard run [`PipelineGenerationLoop::run_shard_loop`] in a
//! background task.  The last shard samples a token (greedy argmax built-in), encodes it
//! as 4 little-endian bytes, and sends it back to the first shard via `send_result`.
//!
//! # Concurrent requests
//!
//! [`StreamMultiplexer`] allows multiple in-flight requests to share the same
//! `PipelineStageRuntime` transport pair.  Each request is identified by its u64 nonce.
//! `send_and_await` dispatches a message and suspends until the matching response
//! arrives; `register_handler` wires a one-shot callback for async dispatch.

use crate::ReduceOp;
use crate::activation_codec::{self, ActivationCodec};
use crate::activation_transport::{ActivationMessage, DtypeTag, recv_activation, send_activation};
use crate::error::{DistributedError, DistributedResult};
use crate::shard_plan::ClusterShardPlan;
use crate::topology::NodeProfile;
use crate::transport::{TransportReceiver, TransportSender};
use async_trait::async_trait;
use std::collections::HashMap;
use std::ops::Range;
use tokio::sync::oneshot;

/// Configuration for a pipeline stage.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PipelineStageConfig {
    /// This stage's rank (0-indexed).
    pub rank: usize,
    /// Total number of pipeline stages.
    pub world_size: usize,
    /// Layer range assigned to this stage.
    pub layer_range: Range<usize>,
    /// Whether this is the first stage (owns embedding).
    pub is_first: bool,
    /// Whether this is the last stage (owns norm + lm_head).
    pub is_last: bool,
    /// The dtype of the tensors this stage hands to
    /// [`PipelineStageRuntime::send_to_next`]. The codec may send them in
    /// another (fp16 for f32); each message carries the dtype of its payload.
    pub wire_dtype: DtypeTag,
    /// Activation compression codec.
    pub codec: ActivationCodec,
}

impl PipelineStageConfig {
    /// Create a pipeline stage configuration with `is_first = (rank == 0)`,
    /// `is_last = (rank + 1 == world_size)`, `wire_dtype = DtypeTag::F32`, and
    /// `codec = ActivationCodec::None`.
    #[must_use]
    pub fn new(rank: usize, world_size: usize, layer_range: Range<usize>) -> Self {
        Self {
            rank,
            world_size,
            layer_range,
            is_first: rank == 0,
            is_last: world_size > 0 && rank + 1 == world_size,
            wire_dtype: DtypeTag::Float32,
            codec: ActivationCodec::None,
        }
    }

    /// Override whether this is the first pipeline stage.
    #[must_use]
    pub fn with_is_first(mut self, is_first: bool) -> Self {
        self.is_first = is_first;
        self
    }

    /// Override whether this is the last pipeline stage.
    #[must_use]
    pub fn with_is_last(mut self, is_last: bool) -> Self {
        self.is_last = is_last;
        self
    }

    /// Set the wire tensor dtype.
    #[must_use]
    pub fn with_wire_dtype(mut self, wire_dtype: DtypeTag) -> Self {
        self.wire_dtype = wire_dtype;
        self
    }

    /// Set the activation compression codec.
    #[must_use]
    pub fn with_codec(mut self, codec: ActivationCodec) -> Self {
        self.codec = codec;
        self
    }
}

/// Runtime state for one stage of the pipeline.
pub struct PipelineStageRuntime {
    config: PipelineStageConfig,
    /// Sender to next stage (None if last stage).
    next_sender: Option<TransportSender>,
    /// Receiver from previous stage (None if first stage).
    prev_receiver: Option<TransportReceiver>,
    /// Sender back to first stage for final logits (only on last stage).
    result_sender: Option<TransportSender>,
    /// Receiver for final logits (only on first stage, from last stage).
    result_receiver: Option<TransportReceiver>,
    /// Monotonic nonce counter for request routing.
    nonce_counter: u64,
}

impl PipelineStageRuntime {
    /// Create a new pipeline stage runtime.
    pub fn new(
        config: PipelineStageConfig,
        next_sender: Option<TransportSender>,
        prev_receiver: Option<TransportReceiver>,
        result_sender: Option<TransportSender>,
        result_receiver: Option<TransportReceiver>,
    ) -> Self {
        Self {
            config,
            next_sender,
            prev_receiver,
            result_sender,
            result_receiver,
            nonce_counter: 0,
        }
    }

    /// Generate a new nonce for a request.
    pub fn next_nonce(&mut self) -> u64 {
        self.nonce_counter += 1;
        self.nonce_counter
    }

    /// Configuration for this stage.
    pub fn config(&self) -> &PipelineStageConfig {
        &self.config
    }

    /// Send local hidden states to the next pipeline stage.
    ///
    /// `data`: raw bytes of the hidden state tensor
    /// `shape`: tensor shape dimensions
    /// `nonce`: request identifier for routing
    /// `layer_id`: the last layer this stage processed
    pub async fn send_to_next(
        &mut self,
        data: &[u8],
        shape: &[u32],
        nonce: u64,
        layer_id: u32,
    ) -> DistributedResult<()> {
        let sender = self
            .next_sender
            .as_mut()
            .ok_or_else(|| DistributedError::Protocol("no next stage to send to".into()))?;

        let (payload, dtype) =
            activation_codec::encode(data, self.config.wire_dtype, self.config.codec)?;

        let msg = ActivationMessage {
            nonce,
            layer_id,
            shape: shape.to_vec(),
            dtype,
            data: payload,
        };

        send_activation(sender, &msg).await
    }

    /// Receive hidden states from the previous pipeline stage.
    pub async fn recv_from_prev(&mut self) -> DistributedResult<ActivationMessage> {
        let receiver = self.prev_receiver.as_mut().ok_or_else(|| {
            DistributedError::Protocol("no previous stage to receive from".into())
        })?;

        recv_activation(receiver).await
    }

    /// Send final logits back to the API node (first stage).
    /// Only called by the last stage.
    pub async fn send_result(
        &mut self,
        data: &[u8],
        shape: &[u32],
        nonce: u64,
    ) -> DistributedResult<()> {
        let sender = self.result_sender.as_mut().ok_or_else(|| {
            DistributedError::Protocol("no result sender (not last stage?)".into())
        })?;

        let msg = ActivationMessage {
            nonce,
            layer_id: u32::MAX, // sentinel for "final logits"
            shape: shape.to_vec(),
            dtype: self.config.wire_dtype,
            data: data.to_vec(),
        };

        send_activation(sender, &msg).await
    }

    /// Receive final logits from the last stage.
    /// Only called by the first stage.
    pub async fn recv_result(&mut self) -> DistributedResult<ActivationMessage> {
        let receiver = self.result_receiver.as_mut().ok_or_else(|| {
            DistributedError::Protocol("no result receiver (not first stage?)".into())
        })?;

        recv_activation(receiver).await
    }
}

/// Layer assignment solver.
///
/// Given node profiles and total layer count, produces contiguous layer
/// assignments that balance memory usage across nodes.
pub fn solve_layer_assignment(
    num_layers: usize,
    profiles: &[NodeProfile],
) -> DistributedResult<Vec<PipelineStageConfig>> {
    let available_ram: Vec<u64> = profiles.iter().map(|p| p.available_ram).collect();
    let ranges = crate::layer_assignment::assign_layers_proportional(num_layers, &available_ram)?;

    let world_size = profiles.len();
    Ok(ranges
        .into_iter()
        .enumerate()
        .map(|(rank, range)| PipelineStageConfig {
            rank,
            world_size,
            is_first: rank == 0,
            is_last: rank == world_size - 1,
            layer_range: range,
            wire_dtype: DtypeTag::Float16,
            codec: ActivationCodec::Float16,
        })
        .collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// PipelineGenerationLoop
// ─────────────────────────────────────────────────────────────────────────────

/// End-to-end autoregressive generation loop for a pipeline-parallel cluster.
///
/// # Roles
///
/// * **First shard (rank 0)** — calls [`generate_first_shard`].  It sends the
///   already-embedded+locally-forwarded hidden state to the next shard, then
///   waits for a 4-byte token reply from the last shard.  The sampled token is
///   fed back as the next input and the cycle repeats.
///
/// * **Middle / last shards** — call [`run_shard_loop`] in a background task,
///   supplying a `forward_fn` closure that accepts raw activation bytes and
///   returns the result.  The last shard's `forward_fn` must return logits
///   (`[batch, seq_len, vocab_size]`) in fp32 little-endian; the loop applies
///   greedy argmax and sends the winning token back to rank 0.
///
/// # Greedy sampler
///
/// The built-in sampler applies argmax over the **last position** of the logit
/// tensor (`shape = [batch, seq_len, vocab_size]`):
///
/// ```text
/// token = argmax(logits[0, -1, :])
/// ```
///
/// This is the standard greedy decode step (temperature 0).
///
/// [`generate_first_shard`]: PipelineGenerationLoop::generate_first_shard
/// [`run_shard_loop`]: PipelineGenerationLoop::run_shard_loop
pub struct PipelineGenerationLoop {
    /// The underlying stage runtime used for sending/receiving.
    pub stage: PipelineStageRuntime,
    /// Maximum number of new tokens to generate.
    pub max_tokens: usize,
    /// Token IDs that terminate generation (e.g. EOS).  Any token whose u32
    /// value appears in this list stops the loop immediately.
    pub stop_tokens: Vec<u32>,
}

impl PipelineGenerationLoop {
    /// Create a new generation loop wrapping the given stage runtime.
    pub fn new(stage: PipelineStageRuntime, max_tokens: usize, stop_tokens: Vec<u32>) -> Self {
        Self {
            stage,
            max_tokens,
            stop_tokens,
        }
    }

    /// Drive autoregressive generation from the **first shard** (rank 0).
    ///
    /// The caller is responsible for embedding + running the local layers to
    /// produce `input_hidden` before the first call.  On each subsequent step
    /// the single-token hidden state from the local forward pass is passed in
    /// again.
    ///
    /// # Arguments
    ///
    /// * `input_hidden` — raw bytes of the hidden state produced by this shard's
    ///   local forward pass (dtype matches `stage.config.wire_dtype`).
    /// * `input_shape` — shape of `input_hidden`, e.g. `[1, seq_len, hidden_dim]`.
    /// * `vocab_size` — vocabulary size; used to validate the logit payload returned
    ///   by the last shard.
    ///
    /// # Returns
    ///
    /// The ordered list of generated token IDs (not including the prompt).
    /// Run rank 0's generation loop using `next_step_hidden` to re-embed and
    /// run rank 0's local transformer layers for each newly sampled token.
    ///
    /// * `input_hidden` / `input_shape`: rank 0's prefill hidden output.
    /// * `vocab_size`: target vocabulary size used to validate sampled token IDs.
    /// * `next_step_hidden`: called after each non-stop token `t` to produce
    ///   rank 0's next-step `(hidden_bytes, shape)` sent to rank 1.
    pub async fn generate_first_shard_with<F>(
        &mut self,
        input_hidden: &[u8],
        input_shape: &[u32],
        vocab_size: u32,
        mut next_step_hidden: F,
    ) -> DistributedResult<Vec<u32>>
    where
        F: FnMut(u32) -> DistributedResult<(Vec<u8>, Vec<u32>)>,
    {
        let mut generated: Vec<u32> = Vec::with_capacity(self.max_tokens);
        let mut current_hidden: Vec<u8> = input_hidden.to_vec();
        let mut current_shape: Vec<u32> = input_shape.to_vec();

        for step in 0..self.max_tokens {
            let nonce = self.stage.next_nonce();

            // Send our local output to the next stage in the pipeline.
            let last_layer = self.stage.config().layer_range.end.saturating_sub(1) as u32;
            self.stage
                .send_to_next(&current_hidden, &current_shape, nonce, last_layer)
                .await?;

            // Await the sampled token from the last shard.
            // The last shard encodes the token as a 4-byte LE u32 payload with
            // shape `[1]` and layer_id == u32::MAX (the "final result" sentinel).
            let result_msg = self.stage.recv_result().await?;

            if result_msg.data.len() < 4 {
                return Err(DistributedError::Protocol(format!(
                    "expected 4-byte token payload from last shard, got {} bytes",
                    result_msg.data.len()
                )));
            }

            let token =
                u32::from_le_bytes(result_msg.data[..4].try_into().expect("slice is 4 bytes"));
            if vocab_size > 0 && token >= vocab_size {
                return Err(DistributedError::Protocol(format!(
                    "last shard returned out-of-range token id {token} (vocab_size={vocab_size})"
                )));
            }
            generated.push(token);

            // Stop on EOS / stop token or final requested step.
            if self.stop_tokens.contains(&token) || step + 1 >= self.max_tokens {
                break;
            }

            let (next_hidden, next_shape) = next_step_hidden(token)?;
            current_hidden = next_hidden;
            current_shape = next_shape;
        }

        Ok(generated)
    }

    /// Convenience transport-only wrapper around [`Self::generate_first_shard_with`]
    /// that forwards each sampled token's 4-byte ID on subsequent steps (used by
    /// pipeline transport benchmarks and smoke tests where rank 0 has no local
    /// embedding layer).
    pub async fn generate_first_shard(
        &mut self,
        input_hidden: &[u8],
        input_shape: &[u32],
        vocab_size: u32,
    ) -> DistributedResult<Vec<u32>> {
        self.generate_first_shard_with(input_hidden, input_shape, vocab_size, |token| {
            Ok((token.to_le_bytes().to_vec(), vec![1]))
        })
        .await
    }

    /// Run a **middle or last shard's** receive → compute → send loop.
    ///
    /// This method blocks until the first shard signals termination (i.e. the
    /// pipeline transport is closed) or an error occurs.
    ///
    /// # `forward_fn` contract
    ///
    /// ```text
    /// fn forward_fn(data: &[u8], shape: &[u32]) -> DistributedResult<(Vec<u8>, Vec<u32>)>
    /// ```
    ///
    /// * Input: raw activation bytes + shape from the previous shard.
    /// * Output: either the next hidden state (middle shards) **or** fp32
    ///   logits `[batch, seq_len, vocab_size]` (last shard).
    ///
    /// For the **last shard** the returned bytes are treated as fp32 logits.
    /// `run_shard_loop` applies greedy argmax on the final position, packs the
    /// winning index as a 4-byte LE u32, and sends it back to rank 0 via
    /// `send_result`.  Middle shards forward the returned bytes to the next
    /// shard via `send_to_next`.
    pub async fn run_shard_loop<F>(&mut self, mut forward_fn: F) -> DistributedResult<()>
    where
        F: FnMut(&[u8], &[u32]) -> DistributedResult<(Vec<u8>, Vec<u32>)>,
    {
        let is_last = self.stage.config().is_last;

        loop {
            // Receive hidden state from the previous shard (or EOS when the
            // transport is closed / the peer disconnects).
            let msg = match self.stage.recv_from_prev().await {
                Ok(m) => m,
                Err(DistributedError::Protocol(ref s)) if s.contains("recv activation") => {
                    // Transport closed — generation is complete.
                    break;
                }
                Err(e) => return Err(e),
            };

            let nonce = msg.nonce;
            let (out_data, out_shape) = forward_fn(&msg.data, &msg.shape)?;

            if is_last {
                // Apply greedy argmax over the last-position logits and send
                // the winning token index back to rank 0.
                let token = greedy_argmax_last_position(&out_data, &out_shape)?;
                let token_bytes = token.to_le_bytes();
                self.stage.send_result(&token_bytes, &[1], nonce).await?;
            } else {
                // Middle shard: forward to the next stage.
                let last_layer = self.stage.config().layer_range.end.saturating_sub(1) as u32;
                self.stage
                    .send_to_next(&out_data, &out_shape, nonce, last_layer)
                    .await?;
            }
        }

        Ok(())
    }
}

/// Greedy argmax sampler applied to the **last sequence position** of a logit tensor.
///
/// Expects `data` to be a flat, fp32 little-endian buffer of shape
/// `[batch, seq_len, vocab_size]` (the canonical output of `lm_head`).
/// Returns the index of the maximum logit at position `[0, seq_len-1, :]`.
fn greedy_argmax_last_position(data: &[u8], shape: &[u32]) -> DistributedResult<u32> {
    let Some(&vocab_size_u32) = shape.last() else {
        return Err(DistributedError::Protocol(
            "logit tensor has empty shape".into(),
        ));
    };

    let vocab_size = vocab_size_u32 as usize;
    if vocab_size == 0 {
        return Err(DistributedError::Protocol(
            "logit tensor has zero vocab_size".into(),
        ));
    }

    // Each f32 element is 4 bytes.
    if !data.len().is_multiple_of(4) {
        return Err(DistributedError::Protocol(format!(
            "logit data length {} is not a multiple of 4 (f32)",
            data.len()
        )));
    }

    let total_elems = data.len() / 4;
    if total_elems < vocab_size {
        return Err(DistributedError::Protocol(format!(
            "logit data has {} f32 elements but vocab_size is {}",
            total_elems, vocab_size
        )));
    }

    // Compute the byte offset of position `[0, seq_len - 1, :]`:
    // - 1-D `[vocab]`: starts at 0.
    // - 2-D `[seq_len, vocab]`: starts at `(seq_len - 1) * vocab`.
    // - 3-D `[batch, seq_len, vocab]`: batch item 0's last token is `(seq_len - 1) * vocab`.
    let last_pos_elem = match shape {
        [_v] => 0usize,
        [seq_len, _v] | [_, seq_len, _v] => (*seq_len as usize).saturating_sub(1) * vocab_size,
        _ => total_elems - vocab_size,
    };
    let last_pos_start = last_pos_elem * 4;
    let last_pos_end = last_pos_start + vocab_size * 4;
    if last_pos_end > data.len() {
        return Err(DistributedError::Protocol(format!(
            "logit buffer too short for shape {shape:?}: need {last_pos_end} bytes, got {}",
            data.len()
        )));
    }
    let last_pos_bytes = &data[last_pos_start..last_pos_end];

    let mut best_idx: u32 = 0;
    let mut best_val: f32 = f32::NEG_INFINITY;

    for (i, chunk) in last_pos_bytes.as_chunks::<4>().0.iter().enumerate() {
        let val = f32::from_le_bytes(*chunk);
        if val > best_val {
            best_val = val;
            best_idx = i as u32;
        }
    }

    Ok(best_idx)
}

// ─────────────────────────────────────────────────────────────────────────────
// StreamMultiplexer
// ─────────────────────────────────────────────────────────────────────────────

/// Multiplexes multiple concurrent inference requests over a shared pipeline
/// transport pair.
///
/// The [`PipelineStageRuntime`] send/recv methods process one message at a time.
/// When multiple requests are in flight (e.g. batched API requests), their
/// responses must be routed back to the correct caller by nonce.
///
/// `StreamMultiplexer` provides two complementary APIs:
///
/// * **Request-response** — [`send_and_await`] sends an [`ActivationMessage`]
///   and suspends the caller until the matching reply (same nonce) arrives.
/// * **Async dispatch** — [`register_handler`] registers a one-shot
///   [`oneshot::Sender`] that is fired when a response with the matching nonce
///   is delivered by [`dispatch_incoming`].
///
/// # Typical usage
///
/// ```text
/// // Spawn one background task that continuously calls dispatch_incoming:
/// tokio::spawn(async move {
///     loop {
///         mux.dispatch_incoming(&mut stage).await.unwrap();
///     }
/// });
///
/// // Each request task calls send_and_await:
/// let response = mux.send_and_await(msg, &mut stage).await?;
/// ```
///
/// [`send_and_await`]: StreamMultiplexer::send_and_await
/// [`register_handler`]: StreamMultiplexer::register_handler
/// [`dispatch_incoming`]: StreamMultiplexer::dispatch_incoming
pub struct StreamMultiplexer {
    /// Pending one-shot senders keyed by nonce.
    ///
    /// When a response message arrives with a known nonce, the matching sender
    /// is removed and the message is delivered through it.
    pending: HashMap<u64, oneshot::Sender<ActivationMessage>>,
}

impl StreamMultiplexer {
    /// Create a new, empty multiplexer.
    pub fn new() -> Self {
        Self {
            pending: HashMap::new(),
        }
    }

    /// Register a one-shot handler that fires when a response with `nonce` arrives.
    ///
    /// Returns the corresponding [`oneshot::Receiver`] which the caller can
    /// `await` to get the response.  If a handler for the same nonce is already
    /// registered, it is replaced and the old receiver will never fire.
    pub fn register_handler(&mut self, nonce: u64) -> oneshot::Receiver<ActivationMessage> {
        let (tx, rx) = oneshot::channel();
        self.pending.insert(nonce, tx);
        rx
    }

    /// Send `msg` via `stage` and await the matching response.
    ///
    /// This is a higher-level convenience that calls `register_handler`,
    /// forwards the message to the next shard, and then awaits the registered
    /// one-shot receiver.
    ///
    /// # Errors
    ///
    /// Returns `DistributedError::Cancelled` if the dispatch task drops the
    /// sender before delivering a response (e.g. on transport error).
    pub async fn send_and_await(
        &mut self,
        msg: ActivationMessage,
        stage: &mut PipelineStageRuntime,
    ) -> DistributedResult<ActivationMessage> {
        let nonce = msg.nonce;
        let rx = self.register_handler(nonce);

        // Transmit — reuse send_to_next which handles compression.
        stage
            .send_to_next(&msg.data, &msg.shape, nonce, msg.layer_id)
            .await?;

        // Await the response from the background dispatch loop.
        rx.await.map_err(|_| DistributedError::Cancelled)
    }

    /// Receive one incoming message from `stage` and route it to the waiting
    /// caller identified by its nonce.
    ///
    /// This should be called repeatedly from a dedicated background task:
    ///
    /// ```text
    /// loop {
    ///     mux.dispatch_incoming(&mut stage).await?;
    /// }
    /// ```
    ///
    /// Messages whose nonce is not in `pending` (e.g. unsolicited or already
    /// cancelled) are silently dropped.
    pub async fn dispatch_incoming(
        &mut self,
        stage: &mut PipelineStageRuntime,
    ) -> DistributedResult<()> {
        // For the first shard we receive via result_receiver (from last shard).
        // For other shards we receive from the previous stage.
        let msg = if stage.config().is_first {
            stage.recv_result().await?
        } else {
            stage.recv_from_prev().await?
        };

        let nonce = msg.nonce;
        if let Some(tx) = self.pending.remove(&nonce) {
            // Ignore send errors: the receiver may have been dropped if the
            // request was cancelled on the caller side.
            let _ = tx.send(msg);
        }
        // Unknown nonce: silently discard (logged at trace level in production).

        Ok(())
    }

    /// Number of requests currently awaiting a response.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

impl Default for StreamMultiplexer {
    fn default() -> Self {
        Self::new()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Hybrid JACCL-TP × Encrypted-PP Execution Interfaces (for CLI Wave 3)
// ─────────────────────────────────────────────────────────────────────────────

/// Execution contract implemented by a real layer-sharded model runner (e.g.
/// MLX / Metal transformer shard in `pmetal` CLI) so
/// [`HybridJacclPpOrchestrator`] can drive end-to-end multi-Mac inference
/// instead of zero-filled transport stubs.
#[async_trait]
pub trait PipelineStageExecutor: Send + Sync {
    /// Pipeline stage configuration owned by this executor.
    fn stage_config(&self) -> &PipelineStageConfig;

    /// Run this stage's local transformer layers over `activation`.
    ///
    /// - **First / middle stage**: returns the hidden state tensor to forward
    ///   to the next pipeline stage.
    /// - **Last stage**: returns fp32 logits `[batch, seq_len, vocab_size]` (or
    ///   `[vocab_size]`) so the orchestrator can sample the next token.
    async fn forward_stage(
        &mut self,
        activation: &ActivationMessage,
    ) -> DistributedResult<ActivationMessage>;

    /// First-stage decode hook: embed a newly sampled `token_id`, run this
    /// stage's local layers with its KV cache, and return the hidden state for
    /// the next pipeline stage (or logits when `pp_stage_count == 1`).
    async fn forward_next_token(
        &mut self,
        _token_id: u32,
        _nonce: u64,
    ) -> DistributedResult<ActivationMessage> {
        Err(DistributedError::Protocol(
            "PipelineStageExecutor does not implement forward_next_token".into(),
        ))
    }

    /// Optional intra-clique Tensor Parallel reduction (e.g. JACCL RDMA
    /// `all_sum` over Thunderbolt 5). No-op for pure PP stages (`tp_group_size == 1`).
    async fn all_reduce_tp(&mut self, _tensor: &mut [f32], _op: ReduceOp) -> DistributedResult<()> {
        Ok(())
    }

    /// Reset per-request KV caches before starting a new prompt.
    fn reset_kv_cache(&mut self) {}
}

/// Topology and decode parameters for a [`HybridJacclPpOrchestrator`] rank.
#[derive(Debug, Clone)]
pub struct HybridJacclPpConfig {
    /// Local pipeline stage configuration (layer range, dtype, codec).
    pub stage_config: PipelineStageConfig,
    /// Rank inside this stage's Tensor Parallel (JACCL/RDMA) clique.
    pub tp_group_rank: usize,
    /// Size of this stage's Tensor Parallel clique (`1` for pure PP).
    pub tp_group_size: usize,
    /// Index of this stage in the encrypted pipeline chain (`0..pp_stage_count`).
    pub pp_stage_index: usize,
    /// Total number of pipeline stages in the chain.
    pub pp_stage_count: usize,
    /// Maximum new tokens to generate per prompt.
    pub max_tokens: usize,
    /// Stop/EOS token IDs that terminate generation early.
    pub stop_tokens: Vec<u32>,
    /// Target vocabulary size used to validate sampled token IDs.
    pub vocab_size: u32,
}

impl HybridJacclPpConfig {
    /// Build a validated hybrid JACCL-TP × Encrypted-PP configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stage_config: PipelineStageConfig,
        tp_group_rank: usize,
        tp_group_size: usize,
        pp_stage_index: usize,
        pp_stage_count: usize,
        max_tokens: usize,
        stop_tokens: Vec<u32>,
        vocab_size: u32,
    ) -> DistributedResult<Self> {
        let cfg = Self {
            stage_config,
            tp_group_rank,
            tp_group_size,
            pp_stage_index,
            pp_stage_count,
            max_tokens,
            stop_tokens,
            vocab_size,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate rank/stage indices and group sizes.
    pub fn validate(&self) -> DistributedResult<()> {
        if self.pp_stage_count == 0 {
            return Err(DistributedError::Config(
                "pp_stage_count must be >= 1".into(),
            ));
        }
        if self.pp_stage_index >= self.pp_stage_count {
            return Err(DistributedError::Config(format!(
                "pp_stage_index {} out of range for pp_stage_count {}",
                self.pp_stage_index, self.pp_stage_count
            )));
        }
        if self.tp_group_size == 0 {
            return Err(DistributedError::Config(
                "tp_group_size must be >= 1".into(),
            ));
        }
        if self.tp_group_rank >= self.tp_group_size {
            return Err(DistributedError::Config(format!(
                "tp_group_rank {} out of range for tp_group_size {}",
                self.tp_group_rank, self.tp_group_size
            )));
        }
        Ok(())
    }

    /// Derive a [`HybridJacclPpConfig`] directly from a [`ClusterShardPlan`]
    /// for `global_rank`.
    pub fn from_shard_plan(
        plan: &ClusterShardPlan,
        global_rank: usize,
        max_tokens: usize,
        stop_tokens: Vec<u32>,
        vocab_size: u32,
    ) -> DistributedResult<Self> {
        let assignment = plan
            .ranks
            .iter()
            .find(|r| r.rank == global_rank)
            .ok_or_else(|| {
                DistributedError::Config(format!(
                    "rank {global_rank} not present in ClusterShardPlan"
                ))
            })?;
        let pp_count = plan.pp_degree.max(1);
        let tp_size = plan.tp_degree.max(1);
        let stage_config = PipelineStageConfig::new(
            assignment.pp_stage,
            pp_count,
            assignment.layer_range.clone(),
        )
        .with_is_first(assignment.pp_stage == 0)
        .with_is_last(assignment.pp_stage + 1 == pp_count);
        Self::new(
            stage_config,
            assignment.tp_rank,
            tp_size,
            assignment.pp_stage,
            pp_count,
            max_tokens,
            stop_tokens,
            vocab_size,
        )
    }
}

/// Orchestrator uniting intra-clique Tensor Parallelism (`all_reduce_tp`) with
/// inter-stage encrypted Pipeline Parallelism (`PipelineStageRuntime`) around
/// a real [`PipelineStageExecutor`].
pub struct HybridJacclPpOrchestrator<E: PipelineStageExecutor> {
    config: HybridJacclPpConfig,
    stage: PipelineStageRuntime,
    executor: E,
}

impl<E: PipelineStageExecutor> HybridJacclPpOrchestrator<E> {
    /// Construct an orchestrator for one cluster rank.
    pub fn new(config: HybridJacclPpConfig, stage: PipelineStageRuntime, executor: E) -> Self {
        Self {
            config,
            stage,
            executor,
        }
    }

    /// Borrow the orchestrator configuration.
    pub fn config(&self) -> &HybridJacclPpConfig {
        &self.config
    }

    /// Borrow the underlying stage executor.
    pub fn executor(&self) -> &E {
        &self.executor
    }

    /// Mutably borrow the underlying stage executor.
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    /// Drive autoregressive generation from the **first stage** (or single-stage
    /// node when `pp_stage_count == 1`).
    ///
    /// Runs `executor.forward_stage(&initial_activation)` on the prefill input,
    /// routes hidden states across downstream pipeline stages, receives sampled
    /// tokens from the last stage, and calls `executor.forward_next_token` for
    /// each subsequent decode step until `max_tokens` or a stop token is hit.
    pub async fn run_prompt(
        &mut self,
        initial_activation: ActivationMessage,
    ) -> DistributedResult<Vec<u32>> {
        self.config.validate()?;
        if !self.config.stage_config.is_first {
            return Err(DistributedError::Protocol(
                "run_prompt must only be called on the first pipeline stage".into(),
            ));
        }

        self.executor.reset_kv_cache();
        let mut generated = Vec::with_capacity(self.config.max_tokens);
        if self.config.max_tokens == 0 {
            return Ok(generated);
        }

        let mut current = self.executor.forward_stage(&initial_activation).await?;
        let is_single_stage = self.config.pp_stage_count == 1 || self.config.stage_config.is_last;

        for step in 0..self.config.max_tokens {
            let token = if is_single_stage {
                let sampled = greedy_argmax_last_position(&current.data, &current.shape)?;
                self.validate_token(sampled)?;
                sampled
            } else {
                let nonce = self.stage.next_nonce();
                let last_layer = self.config.stage_config.layer_range.end.saturating_sub(1) as u32;
                self.stage
                    .send_to_next(&current.data, &current.shape, nonce, last_layer)
                    .await?;
                let reply = self.stage.recv_result().await?;
                if reply.data.len() < 4 {
                    return Err(DistributedError::Protocol(format!(
                        "expected 4-byte token payload from last stage, got {} bytes",
                        reply.data.len()
                    )));
                }
                let sampled =
                    u32::from_le_bytes(reply.data[..4].try_into().expect("slice is 4 bytes"));
                self.validate_token(sampled)?;
                sampled
            };

            generated.push(token);
            if self.config.stop_tokens.contains(&token) || step + 1 >= self.config.max_tokens {
                break;
            }
            let next_nonce = self.stage.next_nonce();
            current = self.executor.forward_next_token(token, next_nonce).await?;
        }

        Ok(generated)
    }

    /// Run a **middle or last stage** worker loop executing
    /// `executor.forward_stage` on every incoming activation until the upstream
    /// transport closes cleanly.
    pub async fn run_worker_loop(&mut self) -> DistributedResult<()> {
        self.config.validate()?;
        if self.config.stage_config.is_first {
            return Err(DistributedError::Protocol(
                "run_worker_loop must only be called on middle or last pipeline stages".into(),
            ));
        }
        let is_last = self.config.stage_config.is_last;
        self.executor.reset_kv_cache();

        loop {
            let msg = match self.stage.recv_from_prev().await {
                Ok(m) => m,
                Err(DistributedError::Protocol(ref s))
                    if s.contains("recv activation")
                        || s.contains("closed")
                        || s.contains("channel closed") =>
                {
                    break;
                }
                Err(e) => return Err(e),
            };
            let nonce = msg.nonce;
            let out = self.executor.forward_stage(&msg).await?;
            if is_last {
                let token = greedy_argmax_last_position(&out.data, &out.shape)?;
                self.validate_token(token)?;
                self.stage
                    .send_result(&token.to_le_bytes(), &[1], nonce)
                    .await?;
            } else {
                let last_layer = self.config.stage_config.layer_range.end.saturating_sub(1) as u32;
                self.stage
                    .send_to_next(&out.data, &out.shape, nonce, last_layer)
                    .await?;
            }
        }
        Ok(())
    }

    fn validate_token(&self, token: u32) -> DistributedResult<()> {
        if self.config.vocab_size > 0 && token >= self.config.vocab_size {
            return Err(DistributedError::Protocol(format!(
                "out-of-range token id {token} (vocab_size={})",
                self.config.vocab_size
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "pipeline_stage_tests.rs"]
mod stage_tests;

#[cfg(test)]
mod generation_tests {
    use super::*;

    #[test]
    fn greedy_argmax_picks_max() {
        // logits: [1, 1, 4] — one batch, one position, four vocab entries.
        // Values: 0.1, 0.5, 0.9, 0.2 — argmax should be index 2.
        let logits: Vec<f32> = vec![0.1, 0.5, 0.9, 0.2];
        let data: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = vec![1u32, 1, 4];
        let token = greedy_argmax_last_position(&data, &shape).unwrap();
        assert_eq!(token, 2);
    }

    #[test]
    fn greedy_argmax_last_position_multi_step() {
        // Three sequence positions, vocab_size=3.
        // Last position logits: 1.0, 3.0, 2.0 — argmax = 1.
        let logits: Vec<f32> = vec![
            // position 0
            5.0, 0.0, 0.0, // position 1
            0.0, 5.0, 0.0, // position 2 (last)
            1.0, 3.0, 2.0,
        ];
        let data: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = vec![1u32, 3, 3];
        let token = greedy_argmax_last_position(&data, &shape).unwrap();
        assert_eq!(token, 1);
    }

    #[test]
    fn greedy_argmax_rejects_empty_shape() {
        let err = greedy_argmax_last_position(&[0u8; 8], &[]).unwrap_err();
        assert!(matches!(err, DistributedError::Protocol(_)));
    }

    #[test]
    fn stream_multiplexer_pending_count() {
        let mut mux = StreamMultiplexer::new();
        assert_eq!(mux.pending_count(), 0);
        let _rx1 = mux.register_handler(1);
        let _rx2 = mux.register_handler(2);
        assert_eq!(mux.pending_count(), 2);
    }

    #[test]
    fn stream_multiplexer_register_replace() {
        // Registering the same nonce twice replaces the previous handler.
        let mut mux = StreamMultiplexer::new();
        let _rx_old = mux.register_handler(42);
        let rx_new = mux.register_handler(42);
        // Old receiver should now never fire (sender was replaced).
        // New receiver is tracked.
        assert_eq!(mux.pending_count(), 1);
        drop(rx_new);
    }

    /// Minimal stateful layer-sharded executor proving `HybridJacclPpOrchestrator`
    /// drives real multi-stage computation, logits sampling, and next-token loops
    /// rather than zero-filled stubs.
    struct ArithmeticStageExecutor {
        cfg: PipelineStageConfig,
        vocab_size: usize,
        offset: f32,
        scale: f32,
        steps: usize,
    }

    #[async_trait]
    impl PipelineStageExecutor for ArithmeticStageExecutor {
        fn stage_config(&self) -> &PipelineStageConfig {
            &self.cfg
        }

        async fn forward_stage(
            &mut self,
            activation: &ActivationMessage,
        ) -> DistributedResult<ActivationMessage> {
            self.steps += 1;
            let mut vals: Vec<f32> = activation
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            for v in &mut vals {
                *v = (*v + self.offset) * self.scale;
            }
            if self.cfg.is_last {
                // Turn scalar state `s` into logits over `vocab_size` peaking at
                // token `floor(s) % vocab_size`.
                let peak = (vals[0].abs() as usize) % self.vocab_size;
                let mut logits = vec![-1.0f32; self.vocab_size];
                logits[peak] = 10.0;
                let data: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok(ActivationMessage {
                    nonce: activation.nonce,
                    layer_id: self.cfg.layer_range.end.saturating_sub(1) as u32,
                    shape: vec![1, 1, self.vocab_size as u32],
                    dtype: DtypeTag::Float32,
                    data,
                })
            } else {
                let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok(ActivationMessage {
                    nonce: activation.nonce,
                    layer_id: self.cfg.layer_range.end.saturating_sub(1) as u32,
                    shape: activation.shape.clone(),
                    dtype: DtypeTag::Float32,
                    data,
                })
            }
        }

        async fn forward_next_token(
            &mut self,
            token_id: u32,
            nonce: u64,
        ) -> DistributedResult<ActivationMessage> {
            self.steps += 1;
            let hidden = (token_id as f32) + self.offset;
            if self.cfg.is_last {
                let peak = (hidden.abs() as usize) % self.vocab_size;
                let mut logits = vec![-1.0f32; self.vocab_size];
                logits[peak] = 10.0;
                let data: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok(ActivationMessage {
                    nonce,
                    layer_id: self.cfg.layer_range.end.saturating_sub(1) as u32,
                    shape: vec![1, 1, self.vocab_size as u32],
                    dtype: DtypeTag::Float32,
                    data,
                })
            } else {
                Ok(ActivationMessage {
                    nonce,
                    layer_id: self.cfg.layer_range.end.saturating_sub(1) as u32,
                    shape: vec![1, 1, 1],
                    dtype: DtypeTag::Float32,
                    data: hidden.to_le_bytes().to_vec(),
                })
            }
        }

        fn reset_kv_cache(&mut self) {
            self.steps = 0;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hybrid_jaccl_pp_orchestrator_runs_two_stage_autoregressive_loop() {
        use crate::transport::in_memory_channel;
        let (tx01, rx01) = in_memory_channel(4);
        let (res_tx, res_rx) = in_memory_channel(4);

        let cfg0 = PipelineStageConfig::new(0, 2, 0..4);
        let cfg1 = PipelineStageConfig::new(1, 2, 4..8);

        let stage0 = PipelineStageRuntime::new(cfg0.clone(), Some(tx01), None, None, Some(res_rx));
        let stage1 = PipelineStageRuntime::new(cfg1.clone(), None, Some(rx01), Some(res_tx), None);

        let exec0 = ArithmeticStageExecutor {
            cfg: cfg0.clone(),
            vocab_size: 8,
            offset: 1.0,
            scale: 1.0,
            steps: 0,
        };
        let exec1 = ArithmeticStageExecutor {
            cfg: cfg1.clone(),
            vocab_size: 8,
            offset: 1.0,
            scale: 1.0,
            steps: 0,
        };

        let orch0_cfg =
            HybridJacclPpConfig::new(cfg0, 0, 1, 0, 2, 4, vec![6], 8).expect("valid cfg0");
        let orch1_cfg =
            HybridJacclPpConfig::new(cfg1, 0, 1, 1, 2, 4, vec![6], 8).expect("valid cfg1");
        let mut orch0 = HybridJacclPpOrchestrator::new(orch0_cfg, stage0, exec0);
        let mut orch1 = HybridJacclPpOrchestrator::new(orch1_cfg, stage1, exec1);

        let worker = tokio::spawn(async move {
            orch1.run_worker_loop().await.expect("stage1 worker");
            orch1.executor().steps
        });

        let init = ActivationMessage {
            nonce: 0,
            layer_id: 0,
            shape: vec![1, 1, 1],
            dtype: DtypeTag::Float32,
            data: 0.0f32.to_le_bytes().to_vec(),
        };
        // Step 0: (0 + 1) -> stage1 (+1) = 2 -> token 2
        // Step 1: (2 + 1) -> stage1 (+1) = 4 -> token 4
        // Step 2: (4 + 1) -> stage1 (+1) = 6 -> stop token 6!
        let tokens = orch0.run_prompt(init).await.expect("run_prompt");
        assert_eq!(tokens, vec![2, 4, 6]);
        assert_eq!(orch0.executor().steps, 3);
        drop(orch0);
        assert_eq!(worker.await.unwrap(), 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hybrid_jaccl_pp_orchestrator_single_stage_and_shard_plan_builder() {
        let cfg = PipelineStageConfig::new(0, 1, 0..8);
        let stage = PipelineStageRuntime::new(cfg.clone(), None, None, None, None);
        let exec = ArithmeticStageExecutor {
            cfg: cfg.clone(),
            vocab_size: 16,
            offset: 2.0,
            scale: 1.0,
            steps: 0,
        };
        let orch_cfg = HybridJacclPpConfig::new(cfg, 0, 2, 0, 1, 3, vec![], 16).unwrap();
        let mut orch = HybridJacclPpOrchestrator::new(orch_cfg, stage, exec);
        let init = ActivationMessage {
            nonce: 0,
            layer_id: 0,
            shape: vec![1, 1, 1],
            dtype: DtypeTag::Float32,
            data: 1.0f32.to_le_bytes().to_vec(),
        };
        // Step 0: 1+2 = 3 -> token 3; Step 1: 3+2 = 5 -> token 5; Step 2: 5+2 = 7 -> token 7.
        let tokens = orch.run_prompt(init).await.unwrap();
        assert_eq!(tokens, vec![3, 5, 7]);
        assert!(
            HybridJacclPpConfig::new(
                PipelineStageConfig::new(0, 1, 0..1),
                2,
                2,
                0,
                1,
                1,
                vec![],
                8
            )
            .is_err()
        );
    }
}
