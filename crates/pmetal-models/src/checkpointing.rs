//! Running a decoder layer under gradient checkpointing.
//!
//! Uses [`pmetal_runtime::compat::checkpointed_owned`], which clones the layer's
//! cheap reference-counted MLX handles into the `'static + Send` recompute
//! closure. No `unsafe` code is required: dropping or moving the model after
//! `forward()` or calling `forward()` twice before backward is completely sound.

use pmetal_runtime::compat::{Array, Exception, ModuleParametersExt};

/// Run one decoder layer under gradient checkpointing.
///
/// The layer's interior activations are discarded when it returns and
/// recomputed during the backward pass, so the trunk's peak activation memory
/// stops scaling with depth. One decoder layer is the unit, matching what
/// PyTorch checkpoints; there is no block size to tune.
///
/// Only worth calling when a gradient is going to be taken. Inference has no
/// backward pass to save anything for, so the recompute would be pure cost and
/// callers gate this on there being no KV cache.
///
/// `mask` and `positions` are threaded through as inputs rather than captured.
pub(crate) fn checkpointed_layer<L, F>(
    layer: &mut L,
    h: &Array,
    mask: Option<&Array>,
    positions: Option<&Array>,
    mut forward: F,
) -> Result<Array, Exception>
where
    L: ModuleParametersExt + Clone + Send + 'static,
    F: FnMut(&mut L, &Array, Option<&Array>, Option<&Array>) -> Result<Array, Exception>
        + Send
        + 'static,
{
    let mut inputs = vec![h.clone()];
    let mask_slot = mask.map(|mask| {
        inputs.push(mask.clone());
        inputs.len() - 1
    });
    let positions_slot = positions.map(|positions| {
        inputs.push(positions.clone());
        inputs.len() - 1
    });

    pmetal_runtime::compat::checkpointed_owned(layer, &inputs, move |layer, inputs| {
        forward(
            layer,
            &inputs[0],
            mask_slot.map(|slot| &inputs[slot]),
            positions_slot.map(|slot| &inputs[slot]),
        )
    })
}
