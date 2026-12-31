//! Undoing the rejected tail of a speculative verify.
//!
//! A verify runs the target over a drafted block and keeps a prefix of it.
//! Attention layers forget the rest by moving their cache offset back
//! ([`super::rollback_cache`]), but a GDN layer folds every token into one
//! recurrent state. So the verify records each GDN layer's recurrence inputs
//! ([`GdnReplay`]), and [`rewind_verify`] replays them over the kept prefix
//! from the state the block started at, as the reference implementation of
//! block drafting does. The replay is [`gated_delta_state_advance`], the
//! state-only form of the recurrence the verify ran (no queries, no outputs),
//! and the convolution state is the last inputs of the kept prefix.

use crate::{RuntimeError, RuntimeResult};
use pmetal_runtime::InlineArray;

use super::cache::NativeCache;
use super::forward::rollback_cache;

/// One GDN layer's recurrence inputs over a verified block.
#[derive(Clone)]
pub struct GdnReplay {
    /// `[B, T, Hk, Dk]`, normed.
    pub keys: InlineArray,
    /// `[B, T, Hv, Dv]`.
    pub values: InlineArray,
    /// Decay, `[B, T, Hv]`.
    pub g: InlineArray,
    /// `[B, T, Hv]`.
    pub beta: InlineArray,
    /// The recurrent state before the block, `[B, Hv, Dv, Dk]`.
    pub initial_state: InlineArray,
    /// The convolution's input: the `conv_kernel - 1` inputs before the
    /// block, then the block's, `[B, conv_kernel - 1 + T, conv_dim]`.
    pub conv_input: InlineArray,
    pub conv_kernel: i32,
}

/// Leave `cache` as if only the first `accepted` of the `verified` tokens
/// recorded in `replays` (one per GDN layer, in layer order) had been run.
pub fn rewind_verify(
    cache: &mut NativeCache,
    replays: &[GdnReplay],
    verified: i32,
    accepted: i32,
) -> RuntimeResult<()> {
    if accepted >= verified {
        return Ok(());
    }
    if accepted < 0 {
        return Err(RuntimeError::Config(format!(
            "rewind_verify: accepted {accepted} of {verified}"
        )));
    }
    if replays.len() != cache.gdn_caches.len() {
        return Err(RuntimeError::Config(format!(
            "rewind_verify: {} GDN replays for {} GDN layers",
            replays.len(),
            cache.gdn_caches.len()
        )));
    }
    for replay in replays {
        let block = replay.keys.dim(1);
        if block != verified {
            return Err(RuntimeError::Config(format!(
                "rewind_verify: a replay holds {block} tokens, the verify {verified}"
            )));
        }
    }
    rollback_cache(cache, verified - accepted);
    for (layer, replay) in cache.gdn_caches.iter_mut().zip(replays) {
        let prefix = |x: &InlineArray| {
            let mut stop = x.shape().to_vec();
            stop[1] = accepted;
            x.slice(&vec![0; stop.len()], &stop)
        };
        layer.ssm_state = Some(if accepted == 0 {
            replay.initial_state.clone()
        } else {
            pmetal_runtime::nn::gated_delta_state_advance(
                &replay.initial_state,
                &prefix(&replay.keys),
                &prefix(&replay.values),
                &prefix(&replay.g),
                &prefix(&replay.beta),
            )
            .map_err(|e| RuntimeError::Config(format!("rewind_verify: {e}")))?
        });
        let (b, cd) = (replay.conv_input.dim(0), replay.conv_input.dim(2));
        layer.conv_state = Some(replay.conv_input.slice(
            &[0, accepted, 0],
            &[b, accepted + replay.conv_kernel - 1, cd],
        ));
    }
    Ok(())
}

/// One GDN layer's inputs over a topological tree-verify pass, sufficient
/// to commit ONLY the accepted path after the target walks the tree.
#[derive(Clone)]
pub struct GdnTreeReplay {
    /// `[1, N, Hk, Dk]`, normed.
    pub keys: InlineArray,
    /// `[1, N, Hv, Dv]`.
    pub values: InlineArray,
    /// Decay, `[1, N, Hv]`.
    pub g: InlineArray,
    /// `[1, N, Hv]`.
    pub beta: InlineArray,
    /// Pre-tree recurrent state, `[1, Hv, Dv, Dk]`.
    pub initial_state: InlineArray,
    /// Pre-tree convolution state, `[1, conv_kernel - 1, conv_dim]`.
    pub conv_state_in: InlineArray,
    /// Unconvolved QKV projections for all tree nodes, `[1, N, conv_dim]`.
    pub qkv_in: InlineArray,
    pub conv_kernel: i32,
}

/// Commit the accepted tree branch into every GDN layer's recurrent and
/// convolution state after a tree-verify pass left them at pre-tree values.
pub fn commit_tree_gdn(
    cache: &mut NativeCache,
    replays: &[GdnTreeReplay],
    accepted_indices: &[usize],
) -> RuntimeResult<()> {
    if accepted_indices.is_empty() || cache.gdn_caches.is_empty() {
        return Ok(());
    }
    if replays.len() != cache.gdn_caches.len() {
        return Err(RuntimeError::Config(format!(
            "commit_tree_gdn: {} GDN replays for {} GDN layers",
            replays.len(),
            cache.gdn_caches.len()
        )));
    }
    let acc_len = accepted_indices.len() as i32;
    let idx_i32: Vec<i32> = accepted_indices.iter().map(|&i| i as i32).collect();
    let idx_arr = InlineArray::from_i32_slice(&idx_i32);

    for (layer, replay) in cache.gdn_caches.iter_mut().zip(replays) {
        let k_acc = replay.keys.take_axis(&idx_arr, 1);
        let v_acc = replay.values.take_axis(&idx_arr, 1);
        let g_acc = replay.g.take_axis(&idx_arr, 1);
        let beta_acc = replay.beta.take_axis(&idx_arr, 1);

        layer.ssm_state = Some(
            pmetal_runtime::nn::gated_delta_state_advance(
                &replay.initial_state,
                &k_acc,
                &v_acc,
                &g_acc,
                &beta_acc,
            )
            .map_err(|e| RuntimeError::Config(format!("commit_tree_gdn: {e}")))?,
        );

        if replay.conv_kernel > 1 {
            let b = replay.qkv_in.dim(0);
            let cd = replay.qkv_in.dim(2);
            let qkv_acc = replay.qkv_in.take_axis(&idx_arr, 1);
            let conv_seq = replay.conv_state_in.concatenate_2(&qkv_acc, 1);
            layer.conv_state =
                Some(conv_seq.slice(&[0, acc_len, 0], &[b, acc_len + replay.conv_kernel - 1, cd]));
        } else {
            layer.conv_state = Some(replay.conv_state_in.clone());
        }
    }
    Ok(())
}

/// Outcome of grammar-bitmask subtree pruning over a topologically sorted
/// speculative candidate tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreePruneResult {
    /// Per-node liveness (`true` iff the node and every ancestor passed the grammar).
    pub alive: Vec<bool>,
    /// Original tree indices of surviving nodes in topological order.
    pub active_indices: Vec<usize>,
    /// Parent indices remapped into the compacted `0..active_indices.len()` space.
    pub compacted_parents: Vec<i32>,
}

/// Test whether `token_id` is allowed by an LSB-first packed `u32` grammar
/// bitmask (the format produced by `xgrammar` / `llguidance`).
#[inline]
pub fn token_allowed_by_bitmask(bitmask: &[u32], token_id: u32) -> bool {
    let word_idx = (token_id / 32) as usize;
    let bit = token_id % 32;
    bitmask
        .get(word_idx)
        .is_some_and(|word| (word & (1u32 << bit)) != 0)
}

fn validate_topological_parents(parents: &[i32], n: usize, op: &str) -> RuntimeResult<()> {
    if parents.len() != n {
        return Err(RuntimeError::Config(format!(
            "{op}: parents length {} does not match token count {n}",
            parents.len()
        )));
    }
    for (t, &p) in parents.iter().enumerate() {
        if p == -1 {
            continue;
        }
        if p < 0 || (p as usize) >= t {
            return Err(RuntimeError::Config(format!(
                "{op}: invalid parents[{t}]={p} (must be -1 or in 0..{t})"
            )));
        }
    }
    Ok(())
}

fn build_prune_result(parents: &[i32], alive: Vec<bool>) -> TreePruneResult {
    let mut active_indices = Vec::with_capacity(alive.len());
    let mut compacted_parents = Vec::with_capacity(alive.len());
    let mut remap = vec![-1i32; alive.len()];
    for (idx, (&is_alive, &parent)) in alive.iter().zip(parents.iter()).enumerate() {
        if !is_alive {
            continue;
        }
        let new_idx = active_indices.len() as i32;
        remap[idx] = new_idx;
        let new_parent = if parent < 0 {
            -1
        } else {
            remap[parent as usize]
        };
        active_indices.push(idx);
        compacted_parents.push(new_parent);
    }
    TreePruneResult {
        alive,
        active_indices,
        compacted_parents,
    }
}

/// Prune all root-level subtrees disallowed by `root_bitmask`, propagating
/// rejection to every descendant in topological order (`dead_until` skips
/// contiguous dead subtrees in O(1) when DFS-ordered).
pub fn prune_tree_by_root_bitmask(
    token_ids: &[u32],
    parents: &[i32],
    root_bitmask: &[u32],
) -> RuntimeResult<TreePruneResult> {
    validate_topological_parents(parents, token_ids.len(), "prune_tree_by_root_bitmask")?;
    let mut alive = vec![false; token_ids.len()];
    for (t, (&tok, &parent)) in token_ids.iter().zip(parents.iter()).enumerate() {
        alive[t] = if parent < 0 {
            token_allowed_by_bitmask(root_bitmask, tok)
        } else {
            alive[parent as usize]
        };
    }
    Ok(build_prune_result(parents, alive))
}

/// Prune a topologically sorted speculative tree against a stateful grammar
/// oracle (matching `uzu`'s grammar `next_bitmask` / `accept_token` /
/// `rollback` lifecycle).
///
/// `allow_child(parent_state, token_id)` receives the grammar state id of
/// `parents[t]` (`None` for root nodes) and returns `Some(child_state)` when
/// `token_id` is grammar-valid, or `None` to prune node `t` and its entire
/// subtree. In DFS-preordered subtrees, `dead_until` records the active dead
/// ancestor depth so rejected subtrees are skipped immediately without calling
/// the oracle again.
pub fn prune_tree_by_grammar<F>(
    token_ids: &[u32],
    parents: &[i32],
    mut allow_child: F,
) -> RuntimeResult<TreePruneResult>
where
    F: FnMut(Option<usize>, u32) -> Option<usize>,
{
    validate_topological_parents(parents, token_ids.len(), "prune_tree_by_grammar")?;
    let n = token_ids.len();
    let mut alive = vec![false; n];
    let mut states: Vec<Option<usize>> = vec![None; n];
    let mut dead_until: Option<i32> = None;

    for (t, (&tok, &parent)) in token_ids.iter().zip(parents.iter()).enumerate() {
        if let Some(dead_root) = dead_until {
            if parent >= dead_root {
                continue;
            }
            dead_until = None;
        }
        let parent_state = if parent < 0 {
            None
        } else {
            if !alive[parent as usize] {
                dead_until = Some(parent);
                continue;
            }
            states[parent as usize]
        };
        if let Some(next_state) = allow_child(parent_state, tok) {
            alive[t] = true;
            states[t] = Some(next_state);
        } else {
            dead_until = Some(t as i32);
        }
    }
    Ok(build_prune_result(parents, alive))
}

/// Mask pruned tree nodes (`alive[t] == false`) to `-inf` along both key and
/// query axes inside a `[1, 1, S, past + S]` additive tree attention mask.
pub fn apply_grammar_prune_to_tree_mask(
    attention_mask: &InlineArray,
    alive: &[bool],
) -> RuntimeResult<InlineArray> {
    if attention_mask.ndim() != 4 {
        return Err(RuntimeError::Config(format!(
            "apply_grammar_prune_to_tree_mask: expected 4D mask, got {:?}",
            attention_mask.shape()
        )));
    }
    let s = attention_mask.dim(2) as usize;
    let total = attention_mask.dim(3) as usize;
    if alive.len() != s || total < s {
        return Err(RuntimeError::Config(format!(
            "apply_grammar_prune_to_tree_mask: alive len {} incompatible with mask {:?}",
            alive.len(),
            attention_mask.shape()
        )));
    }
    if alive.iter().all(|&a| a) {
        return Ok(attention_mask.clone());
    }
    let past = total - s;
    let mut keep_cols = vec![1.0f32; total];
    for (i, &is_alive) in alive.iter().enumerate() {
        if !is_alive {
            keep_cols[past + i] = 0.0;
        }
    }
    let col_mask = InlineArray::from_f32_slice(&keep_cols, &[1, 1, 1, total as i32])
        .greater(&InlineArray::from_f32(0.0));
    let neg_inf = InlineArray::from_f32(f32::NEG_INFINITY).as_dtype(attention_mask.dtype_raw());
    Ok(col_mask.where_cond(attention_mask, &neg_inf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_native::cache::{GdnCache, KvLayerCache};
    use pmetal_runtime::compat::Dtype;

    fn empty_cache(rope_offset: i32) -> NativeCache {
        NativeCache {
            gdn_caches: vec![GdnCache {
                conv_state: None,
                ssm_state: None,
            }],
            kv_caches: vec![KvLayerCache {
                keys: None,
                values: None,
                offset: rope_offset,
                turboquant: None,
                turboquant_checkpoint: None,
                quantized_keys: None,
                quantized_values: None,
                quantized_keys_hi: None,
                quantized_values_hi: None,
                quant_config: None,
                qjl_signs: None,
                qjl_residual_norms: None,
            }],
            rope_offset,
            turboquant_state: None,
        }
    }

    #[test]
    fn rewind_verify_replays_accepted_prefix_and_handles_boundary_cases() {
        let mut cache = empty_cache(10);
        let init_ssm = InlineArray::zeros(&[1, 1, 2, 2], Dtype::Float32.as_i32());
        let replay = GdnReplay {
            keys: InlineArray::ones(&[1, 3, 1, 2], Dtype::Float32.as_i32()),
            values: InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 3, 1, 2]),
            g: InlineArray::zeros(&[1, 3, 1], Dtype::Float32.as_i32()),
            beta: InlineArray::from_f32_slice(&[0.5, 0.5, 0.5], &[1, 3, 1]),
            initial_state: init_ssm.clone(),
            // kernel=3 => 2 prefill + 3 verify = 5 steps, conv_dim=2
            conv_input: InlineArray::from_f32_slice(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                &[1, 5, 2],
            ),
            conv_kernel: 3,
        };

        // accepted >= verified is a no-op (even with mismatched replay len).
        rewind_verify(&mut cache, &[], 3, 3).unwrap();
        assert_eq!(cache.rope_offset, 10);

        // Error paths: negative accepted and wrong replay count / verify len.
        assert!(rewind_verify(&mut cache, std::slice::from_ref(&replay), 3, -1).is_err());
        assert!(rewind_verify(&mut cache, &[], 3, 1).is_err());
        assert!(rewind_verify(&mut cache, std::slice::from_ref(&replay), 4, 1).is_err());

        // Partial acceptance: accepted = 2 of 3 rolled back 1 token and replays 2.
        rewind_verify(&mut cache, std::slice::from_ref(&replay), 3, 2).unwrap();
        assert_eq!(cache.rope_offset, 9);
        assert_eq!(cache.kv_caches[0].offset, 9);
        let mut rewound_conv = cache.gdn_caches[0].conv_state.as_ref().unwrap().clone();
        assert_eq!(rewound_conv.shape(), &[1, 2, 2]);
        assert_eq!(
            rewound_conv.to_f32_vec(4).unwrap(),
            vec![5.0, 6.0, 7.0, 8.0]
        );

        let expected_ssm = pmetal_runtime::nn::gated_delta_state_advance(
            &init_ssm,
            &replay.keys.slice(&[0, 0, 0, 0], &[1, 2, 1, 2]),
            &replay.values.slice(&[0, 0, 0, 0], &[1, 2, 1, 2]),
            &replay.g.slice(&[0, 0, 0], &[1, 2, 1]),
            &replay.beta.slice(&[0, 0, 0], &[1, 2, 1]),
        )
        .unwrap();
        let mut ssm = cache.gdn_caches[0].ssm_state.as_ref().unwrap().clone();
        let mut expected_ssm = expected_ssm;
        assert_eq!(
            ssm.to_f32_vec(4).unwrap(),
            expected_ssm.to_f32_vec(4).unwrap()
        );

        // accepted == 0 restores initial_state without replay and conv tail [0..2].
        rewind_verify(&mut cache, std::slice::from_ref(&replay), 3, 0).unwrap();
        assert_eq!(cache.rope_offset, 6);
        let mut ssm0 = cache.gdn_caches[0].ssm_state.as_ref().unwrap().clone();
        assert_eq!(ssm0.to_f32_vec(4).unwrap(), vec![0.0; 4]);
        let mut conv0 = cache.gdn_caches[0].conv_state.as_ref().unwrap().clone();
        assert_eq!(conv0.to_f32_vec(4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn commit_tree_gdn_commits_accepted_branch_in_order() {
        let mut cache = empty_cache(0);
        let init_ssm = InlineArray::zeros(&[1, 1, 2, 2], Dtype::Float32.as_i32());
        let replay = GdnTreeReplay {
            keys: InlineArray::ones(&[1, 4, 1, 2], Dtype::Float32.as_i32()),
            values: InlineArray::from_f32_slice(
                &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
                &[1, 4, 1, 2],
            ),
            g: InlineArray::zeros(&[1, 4, 1], Dtype::Float32.as_i32()),
            beta: InlineArray::from_f32_slice(&[0.25, 0.25, 0.25, 0.25], &[1, 4, 1]),
            initial_state: init_ssm.clone(),
            conv_state_in: InlineArray::from_f32_slice(&[10.0, 11.0], &[1, 1, 2]),
            qkv_in: InlineArray::from_f32_slice(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                &[1, 4, 2],
            ),
            conv_kernel: 2,
        };

        // Empty accepted_indices is a no-op; wrong replay count errors.
        commit_tree_gdn(&mut cache, &[], &[]).unwrap();
        assert!(commit_tree_gdn(&mut cache, &[], &[0, 2]).is_err());

        // Accept tree branch [0, 3] (skipping 1 and 2).
        commit_tree_gdn(&mut cache, std::slice::from_ref(&replay), &[0, 3]).unwrap();
        let mut conv = cache.gdn_caches[0].conv_state.as_ref().unwrap().clone();
        assert_eq!(conv.shape(), &[1, 1, 2]);
        assert_eq!(conv.to_f32_vec(2).unwrap(), vec![7.0, 8.0]);

        let idx = InlineArray::from_i32_slice(&[0, 3]);
        let expected_ssm = pmetal_runtime::nn::gated_delta_state_advance(
            &init_ssm,
            &replay.keys.take_axis(&idx, 1),
            &replay.values.take_axis(&idx, 1),
            &replay.g.take_axis(&idx, 1),
            &replay.beta.take_axis(&idx, 1),
        )
        .unwrap();
        let mut ssm = cache.gdn_caches[0].ssm_state.as_ref().unwrap().clone();
        let mut expected_ssm = expected_ssm;
        assert_eq!(
            ssm.to_f32_vec(4).unwrap(),
            expected_ssm.to_f32_vec(4).unwrap()
        );
    }

    #[test]
    fn grammar_bitmask_pruning_kills_rejected_subtrees_and_remaps_parents() {
        // Tree:
        //   0 (tok 1) -> 1 (tok 2) -> 2 (tok 3)
        //             -> 3 (tok 33) -> 4 (tok 4)  [rejected at node 3]
        //   5 (tok 6) -> 6 (tok 7)
        let tokens = [1u32, 2, 3, 33, 4, 6, 7];
        let parents = [-1i32, 0, 1, 0, 3, -1, 5];

        // Root bitmask allows token 1 (bit 1) and denies token 6 (bit 6).
        let root_mask = [1u32 << 1, 0u32];
        let pruned_root = prune_tree_by_root_bitmask(&tokens, &parents, &root_mask).unwrap();
        assert_eq!(
            pruned_root.alive,
            vec![true, true, true, true, true, false, false]
        );
        assert_eq!(pruned_root.active_indices, vec![0, 1, 2, 3, 4]);
        assert_eq!(pruned_root.compacted_parents, vec![-1, 0, 1, 0, 3]);

        // Per-node oracle denies token 33 (bit 1 of word 1) and token 7.
        let pruned = prune_tree_by_grammar(&tokens, &parents, |parent_state, tok| {
            let allowed = if parent_state.is_none() {
                token_allowed_by_bitmask(&[0b0100_0010, 0], tok) // 1 and 6
            } else {
                !matches!(tok, 33 | 7)
            };
            allowed.then_some(tok as usize)
        })
        .unwrap();
        assert_eq!(
            pruned.alive,
            vec![true, true, true, false, false, true, false]
        );
        assert_eq!(pruned.active_indices, vec![0, 1, 2, 5]);
        assert_eq!(pruned.compacted_parents, vec![-1, 0, 1, -1]);

        // Masking pruned nodes turns their key columns into -inf.
        let mask = InlineArray::zeros(&[1, 1, 7, 9], Dtype::Float32.as_i32());
        let mut masked = apply_grammar_prune_to_tree_mask(&mask, &pruned.alive).unwrap();
        let vals = masked.to_f32_vec(7 * 9).unwrap();
        for row in 0..7 {
            assert_eq!(vals[row * 9], 0.0); // past col 0 untouched
            assert_eq!(vals[row * 9 + 2], 0.0); // node 0 alive
            assert!(vals[row * 9 + 5].is_infinite() && vals[row * 9 + 5] < 0.0); // node 3 dead
            assert!(vals[row * 9 + 6].is_infinite() && vals[row * 9 + 6] < 0.0); // node 4 dead
            assert!(vals[row * 9 + 8].is_infinite() && vals[row * 9 + 8] < 0.0); // node 6 dead
        }
    }

    #[test]
    fn affine_quantized_kv_supports_tree_verify_compaction_and_turboquant_rollback() {
        use crate::qwen3_native::forward::{compact_tree_cache, try_rollback_cache};
        use pmetal_runtime::turboquant::{TurboQuantConfig, new_cache};

        // 1. Uniform affine-quantized KV compaction over a 4-node tree with past=2.
        let b = 1;
        let h = 1;
        let d = 64;
        let total = 6;
        let group_size = 32;
        let bits = 4;
        let dt = Dtype::Bfloat16.as_i32();
        let raw_k: Vec<f32> = (0..total * d).map(|i| (i as f32) * 0.01).collect();
        let raw_v: Vec<f32> = (0..total * d).map(|i| -(i as f32) * 0.01).collect();
        let k_2d = InlineArray::from_f32_slice(&raw_k, &[total, d]).as_dtype(dt);
        let v_2d = InlineArray::from_f32_slice(&raw_v, &[total, d]).as_dtype(dt);
        let (kp, ks, kb) = k_2d.quantize_weights(group_size, bits);
        let (vp, vs, vb) = v_2d.quantize_weights(group_size, bits);
        let p_dim = (d * bits + 31) / 32;
        let s_dim = d / group_size;

        let mut aff_cache = NativeCache {
            gdn_caches: Vec::new(),
            kv_caches: vec![KvLayerCache {
                keys: None,
                values: None,
                offset: total,
                turboquant: None,
                turboquant_checkpoint: None,
                quantized_keys: Some(crate::qwen3_native::cache::QuantizedTuple {
                    packed: kp.reshape(&[b, h, total, p_dim]),
                    scales: ks.reshape(&[b, h, total, s_dim]),
                    biases: kb.reshape(&[b, h, total, s_dim]),
                }),
                quantized_values: Some(crate::qwen3_native::cache::QuantizedTuple {
                    packed: vp.reshape(&[b, h, total, p_dim]),
                    scales: vs.reshape(&[b, h, total, s_dim]),
                    biases: vb.reshape(&[b, h, total, s_dim]),
                }),
                quantized_keys_hi: None,
                quantized_values_hi: None,
                quant_config: Some(crate::qwen3_native::cache::QuantCacheConfig {
                    bits: bits as u8,
                    group_size,
                    qjl: false,
                    mixed_bit: None,
                }),
                qjl_signs: None,
                qjl_residual_norms: None,
            }],
            rope_offset: total,
            turboquant_state: None,
        };
        let orig_row5_arr = aff_cache.kv_caches[0]
            .quantized_keys
            .as_ref()
            .unwrap()
            .packed
            .slice(&[0, 0, 5, 0], &[1, 1, 6, p_dim])
            .reshape(&[p_dim]);
        orig_row5_arr.eval();
        let orig_row5 = orig_row5_arr.as_slice::<u32>().to_vec();
        // Keep tree indices [0, 3] (global positions 2 and 5).
        compact_tree_cache(&mut aff_cache, 2, 4, &[0, 3]);
        assert_eq!(aff_cache.rope_offset, 4);
        assert_eq!(aff_cache.kv_caches[0].offset, 4);
        let new_row3_arr = aff_cache.kv_caches[0]
            .quantized_keys
            .as_ref()
            .unwrap()
            .packed
            .slice(&[0, 0, 3, 0], &[1, 1, 4, p_dim])
            .reshape(&[p_dim]);
        new_row3_arr.eval();
        let new_row3 = new_row3_arr.as_slice::<u32>().to_vec();
        assert_eq!(new_row3, orig_row5);

        // 2. TurboQuant rollback via snapshot checkpoint.
        // `recent_window=8` has `eviction_chunk=16`, so `ring_capacity=24`
        // (+ 2 sinks = 26 dense slots before first eviction).
        let cfg = TurboQuantConfig::uniform(4, 4)
            .with_recent_window(Some(8))
            .with_sink_tokens(2);
        let mut tq = new_cache(cfg);
        let kv_in = InlineArray::from_f32_slice(&vec![0.25f32; 24 * 64], &[1, 1, 24, 64]);
        tq.append(&kv_in, &kv_in).unwrap();
        assert_eq!(tq.cold_len(), 0);
        let cp = tq.checkpoint();
        let kv_extra = InlineArray::from_f32_slice(&vec![-0.5f32; 6 * 64], &[1, 1, 6, 64]);
        tq.append(&kv_extra, &kv_extra).unwrap();
        assert_eq!(tq.offset, 30);
        assert!(tq.cold_len() > 0);
        let mut tq_cache = NativeCache {
            gdn_caches: Vec::new(),
            kv_caches: vec![KvLayerCache {
                keys: None,
                values: None,
                offset: 30,
                turboquant: Some(tq),
                turboquant_checkpoint: Some(cp),
                quantized_keys: None,
                quantized_values: None,
                quantized_keys_hi: None,
                quantized_values_hi: None,
                quant_config: None,
                qjl_signs: None,
                qjl_residual_norms: None,
            }],
            rope_offset: 30,
            turboquant_state: None,
        };
        try_rollback_cache(&mut tq_cache, 6).unwrap();
        assert_eq!(tq_cache.rope_offset, 24);
        assert_eq!(tq_cache.kv_caches[0].offset, 24);
        assert_eq!(
            tq_cache.kv_caches[0]
                .turboquant
                .as_ref()
                .unwrap()
                .cold_len(),
            0
        );
    }
}
