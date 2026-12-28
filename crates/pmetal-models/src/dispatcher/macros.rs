//! Internal dispatch macros shared across `dispatcher` submodules.

/// Helper expanding a `DynamicModel` variant to `Some(m as &dyn MoeOffloadable)`
/// or `None` according to its declarative `moe_offload` flag.
macro_rules! moe_offload_ref_arm {
    (true, $m:ident) => {
        Some($m as &dyn crate::common::MoeOffloadable)
    };
    (false, $m:ident) => {{
        let _ = $m;
        None
    }};
}

/// Mutable counterpart to [`moe_offload_ref_arm!`].
macro_rules! moe_offload_mut_arm {
    (true, $m:ident) => {
        Some($m as &mut dyn crate::common::MoeOffloadable)
    };
    (false, $m:ident) => {{
        let _ = $m;
        None
    }};
}

/// Dispatch grouped `DynamicModel` variant subsets that share identical arm
/// bodies, followed by any per-variant override or fallback arms.
macro_rules! dispatch_groups {
    (
        $self:expr;
        $( [ $($Variant:ident),+ $(,)? ] => |$m:ident| $body:expr ),+ $(,)?
        $( ; $($rest:tt)* )?
    ) => {
        match $self {
            $(
                $( Self::$Variant($m) => $body, )+
            )+
            $( $($rest)* )?
        }
    };
}

/// Dispatch shared/mutable access to the `grad_checkpoint` flag from one single
/// variant list so `supports_gradient_checkpointing` and
/// `set_gradient_checkpointing` cannot drift.
macro_rules! dispatch_grad_checkpoint_models {
    (ref $self:expr) => {
        dispatch_grad_checkpoint_models!(@inner $self, |f| Some(*f), &)
    };
    (mut $self:expr) => {
        dispatch_grad_checkpoint_models!(@inner $self, |f| Some(f), &mut)
    };
    (@inner $self:expr, |$f:ident| $res:expr, $($borrow:tt)+) => {
        dispatch_groups!($self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next,
                Gemma, Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss, MuseGlimmer, Nanbeige,
                Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| {
                let $f = $($borrow)+ m.model.grad_checkpoint;
                $res
            };
            Self::NemotronH(m) => {
                let $f = $($borrow)+ m.backbone.grad_checkpoint;
                $res
            }
            // Gemma 4 (cross-layer KV sharing) and Mllama have cross-layer state
            // that cannot be replayed by stateless layer checkpointing.
            _ => None,
        )
    };
}

/// Construct a model from a parsed config, with no weights to load.
///
/// The counterpart to [`simple_load!`]: same config deserialization, but the
/// architecture's *sized* constructor rather than the placeholder one, because
/// nothing is coming along afterwards to give the parameters their shapes.
macro_rules! simple_new {
    ($config_ty:ty, $new:expr, $content:expr, $variant:ident) => {{
        let config: $config_ty =
            json5::from_str($content).map_err(|e| Exception::custom(e.to_string()))?;
        Ok(Self::$variant(($new)(config)?))
    }};
}

/// Shared body for the common architecture load path:
///
/// 1. Parse config JSON into the architecture's config type.
/// 2. Construct the model via the provided constructor expression.
/// 3. Run the HuggingFace-style generic weight loader.
/// 4. Batched-eval every `ModuleParameters` so weights materialise on GPU.
/// 5. Wrap in the given `DynamicModel` variant and return.
///
/// Used for architectures that don't need config unwrapping, custom weight
/// remapping, or post-load fast-path initialisation. Replaces ~13 hand-rolled
/// copy-paste match arms in `DynamicModel::load_with_options`.
///
/// `$new` accepts any callable returning `Result<Model, Exception>` — most
/// architectures pass `TypeName::new`; Qwen3 passes `Qwen3ForCausalLM::new_for_loading`.
macro_rules! simple_load {
    ($config_ty:ty, $new:expr, $content:expr, $model_dir:expr, $variant:ident, $options:expr, $report_slot:expr) => {{
        let config: $config_ty =
            json5::from_str($content).map_err(|e| Exception::custom(e.to_string()))?;
        let mut model = ($new)(config)?;
        let policy = ModelArchitecture::$variant
            .load_policy()
            .keeping_quantized($options.keep_quantized);
        if $options.isq.is_active() {
            let mut probe = Self::$variant(model);
            let output_path = probe.output_projection_path();
            let report = match &mut probe {
                Self::$variant(inner) => {
                    crate::loader::load_generic_weights_streaming_isq(
                        inner,
                        $model_dir,
                        &policy,
                        $options.isq,
                        $options.isq_working_set_bytes,
                        output_path,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?
                }
                _ => unreachable!(),
            };
            $report_slot = report;
            eval_module_parameters_batched(&probe)?;
            Ok(probe)
        } else {
            load_generic_weights_with(&mut model, $model_dir, &policy)
                .map_err(|e| Exception::custom(e.to_string()))?;
            eval_module_parameters_batched(&model)?;
            Ok(Self::$variant(model))
        }
    }};
}
