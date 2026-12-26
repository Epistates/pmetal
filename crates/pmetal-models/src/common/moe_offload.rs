//! Uniform SSD/NVMe routed-expert offloading contract for MoE architectures.
//!
//! All 13 MoE architectures that support `pmetal pack-experts` + SSD/NVMe
//! offloading implement [`MoeOffloadable`] via [`crate::impl_moe_offloadable!`],
//! collapsing the 39 duplicated `enable_expert_offloading*` methods into a
//! single trait + macro synced at compile time with
//! [`pmetal_core::model_type::ArchitectureSpec::supports_moe_offload`].

use std::path::Path;
use std::sync::Arc;

use pmetal_runtime::compat::Exception;

use crate::expert_layout::ExpertPackKind;
use crate::expert_offload::{ExpertOffloadOptions, OffloadedExperts};

/// Uniform SSD/NVMe routed-expert offloading interface for MoE causal LMs.
///
/// Object-safe so [`crate::dispatcher::DynamicModel`] can dispatch every
/// offload query and attachment through `Option<&(mut) dyn MoeOffloadable>`
/// instead of repeating 13-arm match blocks.
pub trait MoeOffloadable {
    /// Whether any MoE layer holds placeholder routed experts awaiting offload.
    fn requires_expert_offloading(&self) -> bool;

    /// The shared SSD/NVMe expert reader, once offloading has been enabled.
    fn offloaded_experts(&self) -> Option<&Arc<OffloadedExperts>>;

    /// Serve routed experts from `experts_dir` with explicit slab and cache options.
    fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &Path,
        options: ExpertOffloadOptions,
    ) -> Result<(), Exception>;

    /// Serve routed experts from `experts_dir` on SSD/NVMe instead of RAM,
    /// using default slab and cache options.
    fn enable_expert_offloading(&mut self, experts_dir: &Path) -> Result<(), Exception> {
        self.enable_expert_offloading_with_options(experts_dir, ExpertOffloadOptions::default())
    }

    /// Serve routed experts from `experts_dir` with an explicit slab budget in bytes.
    fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        let options = ExpertOffloadOptions {
            slab_bytes,
            ..ExpertOffloadOptions::default()
        };
        self.enable_expert_offloading_with_options(experts_dir, options)
    }
}

/// Shared offload attachment helper for MoE architectures storing gated
/// (`gate_proj`, `up_proj`, `down_proj`) experts in a custom per-layer store
/// (Gemma 4, Llama 4, Granite, Inkling 2).
pub(crate) fn attach_gated_offload_with_options<T>(
    label: &str,
    experts_dir: &Path,
    options: ExpertOffloadOptions,
    expected_num_experts: usize,
    layers: Vec<(usize, T)>,
    mut attach: impl FnMut(T, usize, Arc<OffloadedExperts>),
) -> Result<(), Exception> {
    if layers.is_empty() {
        return Err(Exception::custom("no MoE layers found to offload"));
    }
    let experts = OffloadedExperts::open_shared_with_options(experts_dir, options)?;
    let count = layers.len();
    for (layer_idx, _) in &layers {
        experts.validate_layer(
            *layer_idx,
            expected_num_experts,
            ExpertPackKind::Gated,
            experts_dir,
        )?;
    }
    for (layer_idx, target) in layers {
        attach(target, layer_idx, experts.clone());
    }
    tracing::info!(
        moe_layers = count,
        expert_size_mb = experts.layout().expert_size as f64 / 1e6,
        dir = %experts_dir.display(),
        "SSD expert offloading enabled ({label})"
    );
    Ok(())
}

/// Format the error returned when expert offloading is requested on an
/// architecture whose [`pmetal_core::model_type::ArchitectureSpec`] has
/// `supports_moe_offload == false`.
pub(crate) fn unsupported_moe_offload_error() -> Exception {
    let supported: Vec<&str> = pmetal_core::model_type::moe_offload_primary_types().collect();
    Exception::custom(format!(
        "expert offloading is only supported for MoE architectures ({})",
        supported.join(", ")
    ))
}

/// Implement [`crate::common::MoeOffloadable`] and thin inherent forwarding
/// methods (`requires_expert_offloading`, `offloaded_experts`,
/// `enable_expert_offloading`, `enable_expert_offloading_with_slab_bytes`,
/// `enable_expert_offloading_with_options`) for a MoE model type.
///
/// The inherent wrappers preserve 100% backwards compatibility for callers
/// holding a concrete model type without importing [`crate::common::MoeOffloadable`],
/// while [`crate::dispatcher::DynamicModel`] dispatches uniformly through the trait.
#[macro_export]
macro_rules! impl_moe_offloadable {
    (
        $ty:ty,
        requires: |$self_req:ident| $req_body:expr,
        offloaded: |$self_off:ident| $off_body:expr,
        attach: |$self_att:ident, $dir:ident, $opts:ident| $att_body:expr $(,)?
    ) => {
        impl $crate::common::MoeOffloadable for $ty {
            fn requires_expert_offloading(&self) -> bool {
                let $self_req = self;
                $req_body
            }

            fn offloaded_experts(
                &self,
            ) -> Option<&std::sync::Arc<$crate::expert_offload::OffloadedExperts>> {
                let $self_off = self;
                $off_body
            }

            fn enable_expert_offloading_with_options(
                &mut self,
                experts_dir: &std::path::Path,
                options: $crate::expert_offload::ExpertOffloadOptions,
            ) -> std::result::Result<(), pmetal_runtime::compat::Exception> {
                let $self_att = self;
                let $dir = experts_dir;
                let $opts = options;
                $att_body
            }
        }

        impl $ty {
            /// Whether any MoE layer holds placeholder routed experts awaiting offload.
            pub fn requires_expert_offloading(&self) -> bool {
                <$ty as $crate::common::MoeOffloadable>::requires_expert_offloading(self)
            }

            /// The shared SSD/NVMe expert reader, once offloading has been enabled.
            pub fn offloaded_experts(
                &self,
            ) -> Option<&std::sync::Arc<$crate::expert_offload::OffloadedExperts>> {
                <$ty as $crate::common::MoeOffloadable>::offloaded_experts(self)
            }

            /// Serve routed experts from `experts_dir` on SSD/NVMe instead of RAM.
            pub fn enable_expert_offloading(
                &mut self,
                experts_dir: &std::path::Path,
            ) -> std::result::Result<(), pmetal_runtime::compat::Exception> {
                <$ty as $crate::common::MoeOffloadable>::enable_expert_offloading(self, experts_dir)
            }

            /// Serve routed experts from `experts_dir` with an explicit slab budget in bytes.
            pub fn enable_expert_offloading_with_slab_bytes(
                &mut self,
                experts_dir: &std::path::Path,
                slab_bytes: usize,
            ) -> std::result::Result<(), pmetal_runtime::compat::Exception> {
                <$ty as $crate::common::MoeOffloadable>::enable_expert_offloading_with_slab_bytes(
                    self,
                    experts_dir,
                    slab_bytes,
                )
            }

            /// Serve routed experts from `experts_dir` with explicit slab and cache options.
            pub fn enable_expert_offloading_with_options(
                &mut self,
                experts_dir: &std::path::Path,
                options: $crate::expert_offload::ExpertOffloadOptions,
            ) -> std::result::Result<(), pmetal_runtime::compat::Exception> {
                <$ty as $crate::common::MoeOffloadable>::enable_expert_offloading_with_options(
                    self,
                    experts_dir,
                    options,
                )
            }
        }
    };
}
