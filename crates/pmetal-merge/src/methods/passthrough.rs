use crate::{MergeError, MergeMethod, MergeParameters, Result};
use pmetal_runtime::compat::Array;

/// Passthrough "merge" - copies the tensor from the first model that contains it.
///
/// This effectively implements a priority merge where the first model in the list
/// that has a specific tensor "wins". Useful for assembling models from disjoint
/// parts (Frankenmerging) or format conversion.
#[derive(Debug, Clone, Default)]
pub struct PassthroughMerge;

impl PassthroughMerge {
    /// Create a new passthrough merge instance.
    pub fn new() -> Self {
        Self
    }
}

impl MergeMethod for PassthroughMerge {
    fn name(&self) -> &'static str {
        "passthrough"
    }

    fn description(&self) -> &'static str {
        "Copy first available tensor (priority merge)"
    }

    fn requires_base_model(&self) -> bool {
        false
    }

    fn merge(
        &self,
        tensors: &[Array],
        _base_tensor: Option<&Array>,
        _params: &[MergeParameters],
        _global_params: &MergeParameters,
    ) -> Result<Array> {
        if tensors.is_empty() {
            return Err(MergeError::NotEnoughModels {
                expected: 1,
                actual: 0,
            });
        }
        // Return the first one (highest priority)
        Ok(tensors[0].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{arr, assert_close, values};

    #[test]
    fn passthrough_returns_first_tensor_unchanged() {
        let first = arr(&[1.5, -2.5, 3.0], &[3]);
        let second = arr(&[9.0, 9.0, 9.0], &[3]);
        let base = arr(&[0.0, 0.0, 0.0], &[3]);
        let out = PassthroughMerge::new()
            .merge(
                &[first, second],
                Some(&base),
                &[],
                &MergeParameters::default(),
            )
            .unwrap();
        assert_close(&values(&out), &[1.5, -2.5, 3.0], 1e-6);
    }

    #[test]
    fn passthrough_rejects_empty_models() {
        let err = PassthroughMerge::new()
            .merge(&[], None, &[], &MergeParameters::default())
            .unwrap_err();
        assert!(matches!(err, MergeError::NotEnoughModels { .. }));
    }
}
