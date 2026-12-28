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

use pmetal_runtime::InlineArray;
use crate::{RuntimeError, RuntimeResult};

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

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::Dtype;
    use crate::qwen3_native::cache::{GdnCache, KvLayerCache};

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
}
