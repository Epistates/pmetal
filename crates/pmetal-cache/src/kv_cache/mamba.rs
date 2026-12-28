//! Mamba SSM state cache for hybrid architectures.

use std::sync::{Arc, Weak};

use pmetal_runtime::compat::{Array, Exception, ops};

use pmetal_runtime::nn::gated_delta_state_advance;

/// Cache for Mamba-2 SSM state during autoregressive generation.
///
/// Mamba layers require two types of state for incremental generation:
/// 1. **Conv state**: Last (kernel_size - 1) conv1d inputs for causal convolution
/// 2. **SSM state**: The hidden state matrix from the state space model
///
/// Without this cache, each generated token is processed without context from
/// previous tokens through Mamba layers, producing incoherent output.
#[derive(Debug)]
pub struct MambaCache {
    /// Per-layer cache entries.
    /// Each entry is (conv_state, ssm_state) where both may be None initially.
    layers: Vec<MambaCacheEntry>,
    /// The sequence this state belongs to; see [`SequenceKey`].
    sequence: Arc<()>,
}

/// A clone holds the same state but is a different sequence from then on, so
/// it gets its own [`SequenceKey`].
impl Clone for MambaCache {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            sequence: Arc::new(()),
        }
    }
}

/// Names the sequence a [`MambaCache`] holds state for, without keeping it
/// alive.
///
/// A model that keeps decode state of its own beside the caller's caches has
/// to keep one per sequence, or a second sequence decodes against the first
/// one's state. It keys that state with the cache's `SequenceKey`, finds it
/// again with [`belongs_to`](Self::belongs_to), and drops it once
/// [`is_live`](Self::is_live) says the cache is gone or was
/// [reset](MambaCache::reset).
#[derive(Debug, Clone)]
pub struct SequenceKey(Weak<()>);

impl SequenceKey {
    /// Whether this is the sequence `cache` currently holds.
    pub fn belongs_to(&self, cache: &MambaCache) -> bool {
        std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(&cache.sequence))
    }

    /// Whether the cache this names still exists and hasn't been reset.
    pub fn is_live(&self) -> bool {
        self.0.strong_count() > 0
    }
}

/// Two keys are equal when they name the same sequence.
impl PartialEq for SequenceKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl Eq for SequenceKey {}

/// Cache entry for a single Mamba layer.
#[derive(Debug, Clone, Default)]
pub struct MambaCacheEntry {
    /// Convolutional state - last (kernel_size - 1) inputs.
    /// Shape: [batch, kernel_size - 1, conv_dim]
    pub conv_state: Option<Array>,
    /// SSM hidden state.
    /// Shape: [batch, num_heads, head_dim, state_dim]
    pub ssm_state: Option<Array>,
}

/// Snapshot of a single Mamba/GDN layer's state, captured before a
/// speculative verify step.
///
/// `MambaSnapshot` is an immutable, cheap clone of the two state arrays; MLX
/// arrays are ref-counted so cloning here does not copy data, but any future
/// in-place update on the live cache leaves the snapshot unchanged.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MambaSnapshot {
    /// Conv state as of the snapshot, shape `[B, kernel-1, conv_dim]`.
    pub conv_state: Option<Array>,
    /// SSM state as of the snapshot, shape `[B, Hv, Dv, Dk]`.
    pub ssm_state: Option<Array>,
}

/// Per-token inputs captured during a speculative verify step so that a
/// rollback can replay the GDN recurrence from a snapshot over only the
/// accepted prefix.
///
/// All arrays should cover exactly the `T_verify` tokens that the verify
/// pass appended; a rollback with `accepted < T_verify` slices them to
/// `accepted` along axis 1.
#[derive(Debug, Clone)]
pub struct GdnVerifyInputs {
    /// Keys used by the verify pass, shape `[B, T_verify, Hk, Dk]`.
    pub keys: Array,
    /// Values used by the verify pass, shape `[B, T_verify, Hv, Dv]`.
    pub values: Array,
    /// Gating decay, shape `[B, T_verify, Hv]` (scalar gating).
    pub g: Array,
    /// Beta gate, shape `[B, T_verify, Hv]`.
    pub beta: Array,
    /// Conv1d input for this verify step (pre-conv), shape
    /// `[B, T_verify, conv_dim]`. Used to reconstruct `conv_state` on rollback.
    pub conv_input: Array,
    /// Conv1d kernel size (needed to size the rolled-back conv state).
    pub conv_kernel_size: usize,
}

impl MambaCache {
    /// Expand one prefilled sequence into independent rollout rows. Every
    /// state tensor has a leading sequence axis. Its other axes are opaque.
    pub fn repeat_batch(&self, batch: usize) -> Result<Self, Exception> {
        let rows = i32::try_from(batch)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| Exception::custom("invalid recurrent rollout width"))?;
        let mut result = self.clone();
        for entry in &mut result.layers {
            for array in [&mut entry.conv_state, &mut entry.ssm_state]
                .into_iter()
                .flatten()
            {
                let mut shape = array.shape().to_vec();
                if shape.first() != Some(&1) {
                    return Err(Exception::custom("expected one prefilled recurrent row"));
                }
                shape[0] = rows;
                *array = ops::broadcast_to(array, &shape);
            }
        }
        Ok(result)
    }

    /// Create a new Mamba cache with the specified number of layers.
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|_| MambaCacheEntry::default())
            .collect();
        Self {
            layers,
            sequence: Arc::new(()),
        }
    }

    /// The key naming the sequence this cache holds; see [`SequenceKey`].
    pub fn sequence_key(&self) -> SequenceKey {
        SequenceKey(Arc::downgrade(&self.sequence))
    }

    /// Number of layers tracked by this cache.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Get a mutable reference to a layer's cache entry.
    pub fn get_mut(&mut self, layer_idx: usize) -> Option<&mut MambaCacheEntry> {
        self.layers.get_mut(layer_idx)
    }

    /// Get an immutable reference to a layer's cache entry.
    pub fn get(&self, layer_idx: usize) -> Option<&MambaCacheEntry> {
        self.layers.get(layer_idx)
    }

    /// Reset all cache entries to None. What follows is a new sequence, with
    /// a new [`SequenceKey`].
    pub fn reset(&mut self) {
        for entry in &mut self.layers {
            entry.conv_state = None;
            entry.ssm_state = None;
        }
        self.sequence = Arc::new(());
    }

    /// Bytes of state the cache holds now.
    pub fn memory_usage(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|e| [&e.conv_state, &e.ssm_state])
            .flatten()
            .map(Array::nbytes)
            .sum()
    }

    /// Check if the cache is empty (no state stored).
    pub fn is_empty(&self) -> bool {
        self.layers
            .iter()
            .all(|e| e.conv_state.is_none() && e.ssm_state.is_none())
    }

    /// Restore every layer's state into flat `(key, Array)` pairs prefixed by `prefix`.
    pub fn export_tensors(&self, prefix: &str) -> Vec<(String, Array)> {
        let mut out = Vec::new();
        for (idx, entry) in self.layers.iter().enumerate() {
            if let Some(conv) = &entry.conv_state {
                out.push((format!("{prefix}.l{idx}.conv"), conv.clone()));
            }
            if let Some(ssm) = &entry.ssm_state {
                out.push((format!("{prefix}.l{idx}.ssm"), ssm.clone()));
            }
        }
        out
    }

    /// Materialize all lazy MLX arrays held in this cache so snapshots do not
    /// pin prefill graphs in memory.
    pub fn eval(&self) {
        for entry in &self.layers {
            if let Some(conv) = &entry.conv_state {
                conv.eval();
            }
            if let Some(ssm) = &entry.ssm_state {
                ssm.eval();
            }
        }
    }

    /// Record `(layer_idx, has_conv, has_ssm)` for every populated layer so
    /// disk deserialization can validate all expected state tensors are present.
    pub fn populated_slots(&self) -> Vec<(usize, bool, bool)> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| {
                let hc = e.conv_state.is_some();
                let hs = e.ssm_state.is_some();
                (hc || hs).then_some((idx, hc, hs))
            })
            .collect()
    }

    /// Reconstruct a [`MambaCache`] from tensors exported via [`Self::export_tensors`].
    pub fn import_tensors(
        num_layers: usize,
        prefix: &str,
        tensors: &std::collections::HashMap<String, Array>,
    ) -> Self {
        let mut cache = Self::new(num_layers);
        for (idx, entry) in cache.layers.iter_mut().enumerate() {
            entry.conv_state = tensors.get(&format!("{prefix}.l{idx}.conv")).cloned();
            entry.ssm_state = tensors.get(&format!("{prefix}.l{idx}.ssm")).cloned();
        }
        cache
    }

    /// Reconstruct a [`MambaCache`] and verify every expected layer tensor is present
    /// with valid dimensions.
    pub fn import_tensors_checked(
        num_layers: usize,
        prefix: &str,
        expected_slots: Option<&[(usize, bool, bool)]>,
        tensors: &std::collections::HashMap<String, Array>,
    ) -> Result<Self, Exception> {
        let mut cache = Self::import_tensors(num_layers, prefix, tensors);
        if let Some(slots) = expected_slots {
            for &(idx, need_conv, need_ssm) in slots {
                if idx >= num_layers {
                    return Err(Exception::custom(format!(
                        "MambaCache import: layer index {idx} out of range (num_layers={num_layers})"
                    )));
                }
                let entry = &cache.layers[idx];
                if need_conv && entry.conv_state.is_none() {
                    return Err(Exception::custom(format!(
                        "MambaCache import: missing {prefix}.l{idx}.conv"
                    )));
                }
                if need_ssm && entry.ssm_state.is_none() {
                    return Err(Exception::custom(format!(
                        "MambaCache import: missing {prefix}.l{idx}.ssm"
                    )));
                }
            }
        }
        for (idx, entry) in cache.layers.iter_mut().enumerate() {
            if let Some(conv) = &entry.conv_state
                && (conv.ndim() < 2 || conv.shape().iter().any(|&d| d <= 0))
            {
                return Err(Exception::custom(format!(
                    "MambaCache import: invalid conv shape {:?} for {prefix}.l{idx}",
                    conv.shape()
                )));
            }
            if let Some(ssm) = &entry.ssm_state
                && (ssm.ndim() < 2 || ssm.shape().iter().any(|&d| d <= 0))
            {
                return Err(Exception::custom(format!(
                    "MambaCache import: invalid ssm shape {:?} for {prefix}.l{idx}",
                    ssm.shape()
                )));
            }
        }
        Ok(cache)
    }

    /// Snapshot every layer's current state for a speculative verify step.
    ///
    /// Returns a parallel `Vec<MambaSnapshot>` that can later be replayed via
    /// [`MambaCache::rewind_from_snapshots`]. This is `O(num_layers)` and
    /// performs no data copies — MLX arrays are ref-counted.
    pub fn snapshot(&self) -> Vec<MambaSnapshot> {
        self.layers.iter().map(|entry| entry.snapshot()).collect()
    }

    /// Rewind every layer to the state implied by the accepted prefix of
    /// the verify inputs.
    ///
    /// `snapshots` must have been produced by [`MambaCache::snapshot`] on
    /// this cache prior to the verify pass. `per_layer_inputs[i]` is the
    /// verify inputs captured during the verify forward for layer `i`; it
    /// may be `None` for layers that are not GDN (pure attention layers).
    /// `accepted_tokens` is how many of the drafted tokens were accepted.
    ///
    /// When `accepted_tokens == 0` every GDN layer is restored exactly to its
    /// snapshot. Otherwise each layer's GDN state is replayed forward from
    /// its snapshot through the first `accepted_tokens` entries of its
    /// verify inputs.
    pub fn rewind_from_snapshots(
        &mut self,
        snapshots: &[MambaSnapshot],
        per_layer_inputs: &[Option<GdnVerifyInputs>],
        accepted_tokens: usize,
    ) -> Result<(), Exception> {
        if snapshots.len() != self.layers.len() {
            return Err(Exception::custom(format!(
                "snapshot count {} does not match cache layer count {}",
                snapshots.len(),
                self.layers.len()
            )));
        }
        if per_layer_inputs.len() != self.layers.len() {
            return Err(Exception::custom(format!(
                "verify input count {} does not match cache layer count {}",
                per_layer_inputs.len(),
                self.layers.len()
            )));
        }
        for (idx, entry) in self.layers.iter_mut().enumerate() {
            entry.rewind(
                &snapshots[idx],
                per_layer_inputs[idx].as_ref(),
                accepted_tokens,
            )?;
        }
        Ok(())
    }
}

impl MambaCacheEntry {
    /// Update the conv state with new input, returning the padded input for conv1d.
    ///
    /// This implements causal convolution by:
    /// 1. Concatenating stored state with new input
    /// 2. Storing the last (kernel_size - 1) values for next call
    /// 3. Returning the padded input for conv1d processing
    ///
    /// # Arguments
    /// * `input` - New input tensor [batch, seq_len, conv_dim]
    /// * `kernel_size` - Conv1d kernel size
    ///
    /// # Returns
    /// Padded input [batch, seq_len + kernel_size - 1, conv_dim]
    pub fn update_conv_state(
        &mut self,
        input: &Array,
        kernel_size: i32,
    ) -> Result<Array, Exception> {
        if kernel_size < 1 {
            return Err(Exception::custom(format!(
                "MambaCacheEntry::update_conv_state: kernel_size must be >= 1, got {kernel_size}"
            )));
        }
        if input.ndim() != 3 {
            return Err(Exception::custom(format!(
                "MambaCacheEntry::update_conv_state: expected 3D [batch, seq, conv_dim], got {:?}",
                input.shape()
            )));
        }
        let pad_len = (kernel_size - 1) as usize;
        let shape = input.shape();
        let batch = shape[0];
        let conv_dim = shape[2];

        // Get or initialize conv state with matching dtype
        let conv_state = if let Some(ref state) = self.conv_state {
            state.clone()
        } else {
            // Initialize to zeros with shape [batch, pad_len, conv_dim]
            // Match the input dtype to avoid dtype mismatch issues
            ops::zeros(&[batch, pad_len as i32, conv_dim], input.dtype())
        };

        // Concatenate state with new input along sequence dimension
        let padded = ops::concatenate_axis(&[&conv_state, input], 1);

        // Store last (kernel_size - 1) values for next call
        let seq_len = padded.dim(1) as usize;
        let start_idx = seq_len - pad_len;
        let b = padded.dim(0) as usize;
        let cd = padded.dim(2) as usize;
        self.conv_state = Some(padded.slice(
            &[0, start_idx as i32, 0],
            &[b as i32, seq_len as i32, cd as i32],
        ));

        Ok(padded)
    }

    /// Get the current SSM state, returning None if not initialized.
    pub fn get_ssm_state(&self) -> Option<&Array> {
        self.ssm_state.as_ref()
    }

    /// Update the SSM state.
    pub fn set_ssm_state(&mut self, state: Array) {
        self.ssm_state = Some(state);
    }

    /// Clone this entry's current state into an immutable snapshot.
    ///
    /// See [`MambaSnapshot`] — this is the single-layer form of
    /// [`MambaCache::snapshot`].
    pub fn snapshot(&self) -> MambaSnapshot {
        MambaSnapshot {
            conv_state: self.conv_state.clone(),
            ssm_state: self.ssm_state.clone(),
        }
    }

    /// Restore this entry exactly to the given snapshot (no replay).
    pub fn restore(&mut self, snapshot: &MambaSnapshot) {
        self.conv_state = snapshot.conv_state.clone();
        self.ssm_state = snapshot.ssm_state.clone();
    }

    /// Rewind this GDN layer to the state after `accepted_tokens` of the
    /// captured verify inputs, using the pre-verify snapshot as the base.
    ///
    /// * If `accepted_tokens == 0` the layer is restored verbatim even when
    ///   verify inputs are `None` — no replay is needed.
    /// * If `verify_inputs` is `None` and `accepted_tokens > 0`:
    ///   - Pure-attention layers with no conv or SSM state in either `self` or
    ///     `snapshot` are restored verbatim.
    ///   - Stateful layers return an error rather than silently restoring the
    ///     `t = 0` snapshot while `KVCache` stays ahead.
    /// * Otherwise the SSM state is replayed forward from
    ///   `snapshot.ssm_state` through the first `accepted_tokens` entries of
    ///   `verify_inputs.{keys,values,g,beta}`, and the conv state is rebuilt
    ///   by taking the last `kernel_size - 1` positions of
    ///   `[snapshot.conv_state || verify_inputs.conv_input[..accepted]]`.
    pub fn rewind(
        &mut self,
        snapshot: &MambaSnapshot,
        verify_inputs: Option<&GdnVerifyInputs>,
        accepted_tokens: usize,
    ) -> Result<(), Exception> {
        if accepted_tokens == 0 {
            self.restore(snapshot);
            return Ok(());
        }
        let Some(inputs) = verify_inputs else {
            let has_state = self.conv_state.is_some()
                || self.ssm_state.is_some()
                || snapshot.conv_state.is_some()
                || snapshot.ssm_state.is_some();
            if has_state {
                return Err(Exception::custom(
                    "MambaCacheEntry::rewind: verify_inputs is None for a stateful layer \
                     with accepted_tokens > 0; refusing to silently restore t=0 snapshot \
                     while KVCache stays ahead",
                ));
            }
            self.restore(snapshot);
            return Ok(());
        };

        let verify_len = inputs.keys.dim(1) as usize;
        if accepted_tokens > verify_len {
            return Err(Exception::custom(format!(
                "MambaCacheEntry::rewind: accepted_tokens ({accepted_tokens}) exceeds verify_len ({verify_len})"
            )));
        }
        let t = accepted_tokens;

        // ── SSM state replay ─────────────────────────────────────────────
        let initial_ssm = match snapshot.ssm_state.clone() {
            Some(s) => s,
            None => {
                // If no prior SSM state existed (e.g. cold uninitialized snapshot),
                // synthesize a zero state matching verify tensor geometry rather
                // than failing when replaying from sequence start.
                let b = inputs.keys.dim(0);
                let hv = inputs.values.dim(2);
                let dv = inputs.values.dim(3);
                let dk = inputs.keys.dim(3);
                ops::zeros(&[b, hv, dv, dk], inputs.values.dtype())
            }
        };
        let k_slice = slice_leading_time(&inputs.keys, t as i32);
        let v_slice = slice_leading_time(&inputs.values, t as i32);
        let g_slice = slice_leading_time(&inputs.g, t as i32);
        let beta_slice = slice_leading_time(&inputs.beta, t as i32);
        self.ssm_state = Some(gated_delta_state_advance(
            &initial_ssm,
            &k_slice,
            &v_slice,
            &g_slice,
            &beta_slice,
        )?);

        // ── Conv state rewind ────────────────────────────────────────────
        // The live conv_state after verify is the last (kernel-1) rows of
        //   [initial_conv_state || inputs.conv_input].
        // After accepting only the first `t` tokens, the rewound conv_state
        // should be the last (kernel-1) rows of
        //   [initial_conv_state || inputs.conv_input[:, :t]].
        if inputs.conv_kernel_size >= 1 {
            let keep = inputs.conv_kernel_size.saturating_sub(1);
            if keep == 0 {
                let b = inputs.conv_input.dim(0);
                let cd = inputs.conv_input.dim(2);
                self.conv_state = Some(ops::zeros(&[b, 0, cd], inputs.conv_input.dtype()));
            } else {
                let conv_input_prefix = slice_leading_time(&inputs.conv_input, t as i32);
                let initial_conv = snapshot
                    .conv_state
                    .clone()
                    .unwrap_or_else(|| zero_conv_state(&inputs.conv_input, keep));
                let extended = ops::concatenate_axis(&[&initial_conv, &conv_input_prefix], 1);
                let b = extended.dim(0);
                let ext_len = extended.dim(1);
                let cd = extended.dim(2);
                let keep_i32 = keep.min(ext_len as usize) as i32;
                let start = (ext_len - keep_i32).max(0);
                self.conv_state = Some(extended.slice(&[0, start, 0], &[b, ext_len, cd]));
            }
        } else {
            self.conv_state = snapshot.conv_state.clone();
        }

        Ok(())
    }
}

/// Slice a per-token tensor along axis 1 (time) to the first `t` entries.
fn slice_leading_time(arr: &Array, t: i32) -> Array {
    let rank = arr.shape().len();
    let mut start = vec![0i32; rank];
    let _ = &mut start; // keep zero-initialized
    let mut stop: Vec<i32> = arr.shape().to_vec();
    if rank >= 2 {
        stop[1] = t;
    }
    arr.slice(&start, &stop)
}

/// Construct a zero-initialized conv state matching the dtype/batch/channels
/// of `conv_input` when no prior state existed.
fn zero_conv_state(conv_input: &Array, keep: usize) -> Array {
    let b = conv_input.dim(0);
    let cd = conv_input.dim(2);
    ops::zeros(&[b, keep as i32, cd], conv_input.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::Dtype;

    #[test]
    fn conv_state_updates_and_rewind_preserves_accepted_prefix() {
        // B=1, conv_dim=2, kernel_size=4 -> carries last 3 timesteps in conv_state.
        let mut entry = MambaCacheEntry::default();
        let x1 = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
        let padded1 = entry.update_conv_state(&x1, 4).unwrap();
        padded1.eval();
        assert_eq!(padded1.shape(), &[1, 5, 2]);
        // First 3 timesteps zero-padded, followed by x1 = [[1,2],[3,4]].
        assert_eq!(
            padded1.as_slice::<f32>(),
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
        );

        let x2 = Array::from_f32_slice(&[5.0, 6.0], &[1, 1, 2]);
        let padded2 = entry.update_conv_state(&x2, 4).unwrap();
        padded2.eval();
        assert_eq!(padded2.shape(), &[1, 4, 2]);
        // Tail of padded1 ([0,0], [1,2], [3,4]) followed by [5,6].
        assert_eq!(
            padded2.as_slice::<f32>(),
            &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        // Prepare initial SSM state [B=1, Hv=1, Dv=2, Dk=2] and snapshot before verify.
        let init_ssm = ops::zeros(&[1, 1, 2, 2], Dtype::Float32);
        entry.set_ssm_state(init_ssm.clone());
        let snap = entry.snapshot();

        // Simulate a 3-token verify step with conv_input and rewind to accepted_tokens = 2.
        let verify_conv = Array::from_f32_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[1, 3, 2]);
        let keys = ops::ones(&[1, 3, 1, 2], Dtype::Float32);
        let values = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 3, 1, 2]);
        let g = ops::zeros(&[1, 3, 1], Dtype::Float32);
        let beta = Array::from_f32_slice(&[0.5, 0.5, 0.5], &[1, 3, 1]);
        let inputs = GdnVerifyInputs {
            keys,
            values,
            g,
            beta,
            conv_input: verify_conv,
            conv_kernel_size: 4,
        };

        // accepted_tokens = 2 -> conv_state must be last 3 of [[1,2],[3,4],[5,6],[7,8],[9,10]] = [[5,6],[7,8],[9,10]].
        entry.rewind(&snap, Some(&inputs), 2).unwrap();
        let rewound_conv = entry.conv_state.as_ref().unwrap().clone();
        rewound_conv.eval();
        assert_eq!(rewound_conv.shape(), &[1, 3, 2]);
        assert_eq!(
            rewound_conv.as_slice::<f32>(),
            &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        );

        // Ground truth SSM replay for 2 tokens via direct advance matches rewound SSM state.
        let expected_ssm = gated_delta_state_advance(
            &init_ssm,
            &inputs.keys.slice(&[0, 0, 0, 0], &[1, 2, 1, 2]),
            &inputs.values.slice(&[0, 0, 0, 0], &[1, 2, 1, 2]),
            &inputs.g.slice(&[0, 0, 0], &[1, 2, 1]),
            &inputs.beta.slice(&[0, 0, 0], &[1, 2, 1]),
        )
        .unwrap();
        let rewound_ssm = entry.get_ssm_state().unwrap().clone();
        expected_ssm.eval();
        rewound_ssm.eval();
        assert_eq!(
            rewound_ssm.as_slice::<f32>(),
            expected_ssm.as_slice::<f32>()
        );

        // accepted_tokens = 0 restores the exact snapshot without mutating state.
        entry.rewind(&snap, Some(&inputs), 0).unwrap();
        let restored_conv = entry.conv_state.as_ref().unwrap().clone();
        restored_conv.eval();
        assert_eq!(
            restored_conv.as_slice::<f32>(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn rewind_without_verify_inputs_rejects_stateful_nonzero_accept() {
        let mut entry = MambaCacheEntry {
            conv_state: Some(ops::ones(&[1, 2, 2], Dtype::Float32)),
            ssm_state: Some(ops::zeros(&[1, 1, 2, 2], Dtype::Float32)),
        };
        let snap = entry.snapshot();

        // Non-zero accept with no verify inputs must error on a stateful layer
        // instead of silently resetting to t=0 while KVCache stays ahead.
        let err = entry.rewind(&snap, None, 1).unwrap_err();
        assert!(err.to_string().contains("verify_inputs is None"), "{err}");

        // accepted_tokens == 0 still restores cleanly without verify inputs.
        entry.rewind(&snap, None, 0).unwrap();

        // Pure-attention layers with empty state continue to rewind cleanly.
        let mut empty = MambaCacheEntry::default();
        let empty_snap = empty.snapshot();
        empty.rewind(&empty_snap, None, 3).unwrap();
    }

    #[test]
    fn rewind_errors_on_accepted_exceeding_verify_len_and_handles_none_ssm_and_zero_kernel() {
        let mut entry = MambaCacheEntry::default();
        let snap = entry.snapshot(); // ssm_state == None, conv_state == None
        let inputs = GdnVerifyInputs {
            keys: ops::ones(&[1, 2, 1, 2], Dtype::Float32),
            values: ops::ones(&[1, 2, 1, 2], Dtype::Float32),
            g: ops::zeros(&[1, 2, 1], Dtype::Float32),
            beta: Array::from_f32_slice(&[0.5, 0.5], &[1, 2, 1]),
            conv_input: Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]),
            conv_kernel_size: 0,
        };

        // accepted_tokens > verify_len must error instead of silently clamping.
        let err = entry.rewind(&snap, Some(&inputs), 3).unwrap_err();
        assert!(err.to_string().contains("exceeds verify_len"), "{err}");

        // Valid replay from ssm_state == None and conv_kernel_size == 0 succeeds.
        entry.rewind(&snap, Some(&inputs), 2).unwrap();
        assert!(entry.ssm_state.is_some());
        assert!(entry.conv_state.is_none());

        // conv_kernel_size == 1 produces empty [B, 0, conv_dim] conv state cleanly.
        let inputs_k1 = GdnVerifyInputs {
            conv_kernel_size: 1,
            ..inputs
        };
        entry.rewind(&snap, Some(&inputs_k1), 1).unwrap();
        assert_eq!(entry.conv_state.as_ref().unwrap().shape(), &[1, 0, 2]);
    }
}
