//! LoRA as a pass over the model the inference path already builds.
//!
//! The per-architecture `*LoraForCausalLM` types this replaces each re-derive
//! their architecture from its `Config`, which is how eight of them came to
//! compute something different from the model they would be served as. An
//! [`AdaptedModel`] holds a [`DynamicModel`] — the *same* type `pmetal serve`
//! runs — and attaches [`LoraAdapter`](pmetal_runtime::compat::LoraAdapter)s to
//! its projections. There is one forward pass, so there is nothing to drift.
//!
//! This is the shape PEFT uses: build the model, then walk it and
//! adapt the layers named by `target_modules`.

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use pmetal_core::{LoraConfig, LoraInit};
use pmetal_models::dispatcher::DynamicModel;
use pmetal_models::loader::EncoderModuleNames;
use pmetal_runtime::compat::{
    Array, FlattenedModuleParam, ModuleParameters, ModuleParametersExt, NestedValue, VisitLinears,
};

use crate::init::{Quantizer, initialise};
use crate::peft::{
    ADAPTER_WEIGHTS, LEGACY_ADAPTER_WEIGHTS, PEFT_PREFIX, find_adapter_weights, hf_module_name,
    peft_tensor_name,
};
use crate::target_match::{
    self, adapter_key, canonical_module, is_adapter_key, is_scope_targeted_flags,
    native_key_from_map,
};
use crate::{
    LoraError, PackedBase, QLoraConfig, load_safetensors_map, quantize_base, save_safetensors_map,
};

fn encoder_names(model: &DynamicModel) -> Option<EncoderModuleNames> {
    match model {
        DynamicModel::Bert(m) => Some(EncoderModuleNames::new(m)),
        _ => None,
    }
}

/// How a full-parameter fine-tune differs from the default: which of the
/// model's own parameters stay as loaded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FullFineTune {
    /// Keep the input token embedding frozen. It is the largest single
    /// parameter of a small model with a big vocabulary, and holds the
    /// optimizer's state for rows no training token ever touches. A model that
    /// ties its output head to the embedding (Qwen3-0.6B does) freezes the head
    /// with it; an untied head still trains.
    pub freeze_embeddings: bool,
}

/// What an [`AdaptedModel`] trains.
#[derive(Debug, Clone)]
enum Scope {
    /// The adapters on the targeted projections, and nothing else: LoRA.
    Adapters,
    /// Every parameter of the model but the frozen ones: a full fine-tune.
    Full {
        /// Parameter paths that keep their loaded value.
        frozen: std::collections::BTreeSet<String>,
    },
}

/// A loaded model with low-rank adapters on its targeted projections, or, for
/// a full fine-tune ([`AdaptedModel::full`]), with none and every parameter
/// trainable.
pub struct AdaptedModel {
    model: DynamicModel,
    config: LoraConfig,
    /// Extended per-module options (`rank_pattern`, `alpha_pattern`,
    /// `modules_to_save`, `bias`, optional `compute_dtype`).
    options: crate::peft::AdapterOptions,
    /// Parameter paths of the projections carrying an adapter, in walk order:
    /// the `Linear`s, then the stacked expert projections.
    adapted: Vec<String>,
    /// The paths among `adapted` that are stacked expert projections, whose
    /// adapters hold one factor pair per expert.
    experts: std::collections::BTreeSet<String>,
    /// Additional trainable parameter paths selected by `modules_to_save` or
    /// bias training modes (`LoraBias::All` / `LoraBias::LoraOnly`).
    extra_trainable: std::collections::BTreeSet<String>,
    /// Effective per-expert `alpha` values whose rank was divided by `top_k`,
    /// written into `adapter_config.json`'s `alpha_pattern` so offline merging
    /// (`pmetal-merge`) and PEFT match the in-memory expert adapter scaling.
    expert_alphas: std::collections::BTreeMap<String, f32>,
    scope: Scope,
}

impl std::fmt::Debug for AdaptedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdaptedModel")
            .field("model", &self.model)
            .field("adapted_projections", &self.adapted.len())
            .finish()
    }
}

impl AdaptedModel {
    /// Attach adapters to a model that is already built and loaded.
    ///
    /// Every projection whose *name* — the last segment of its path — appears in
    /// `config.target_modules` gets one. An empty `target_modules` (the
    /// default) or `all-linear` adapts every projection except the output
    /// layer (the LM head), as PEFT's `all-linear` does; name it (`lm_head`)
    /// to adapt it. MoE routers are never adapted; routed experts on models
    /// whose experts implement `visit_experts_mut` (`Qwen3MoE`, `Qwen3Next`,
    /// `DeepSeek`, `NemotronH`) receive one adapter per expert at rank
    /// `r / top_k` when adapted.
    ///
    /// `config.init_lora_weights` says how the adapters start. PiSSA and
    /// OLoRA move part of each adapted weight into its adapter and need a
    /// dense base; LoftQ is fitted to a quantizer and goes through
    /// [`attach_quantized`](Self::attach_quantized).
    pub fn attach(model: DynamicModel, config: LoraConfig) -> Result<Self, LoraError> {
        Self::attach_fitted(model, config, crate::peft::AdapterOptions::default(), None)
    }

    /// Attach adapters with extended per-module [`AdapterOptions`](crate::peft::AdapterOptions)
    /// (`rank_pattern`, `alpha_pattern`, `modules_to_save`, `bias`, optional
    /// `compute_dtype`).
    pub fn attach_with_options(
        model: DynamicModel,
        config: LoraConfig,
        options: crate::peft::AdapterOptions,
    ) -> Result<Self, LoraError> {
        Self::attach_fitted(model, config, options, None)
    }

    /// Consume the wrapper and return the underlying [`DynamicModel`] with its
    /// attached adapters intact (e.g. for serving a LoRA-adapted model through
    /// `pmetal-serve`).
    pub fn into_inner(self) -> DynamicModel {
        self.model
    }

    /// Attach a Quantization-Aware Training (QAT) fake-quantization scheme to
    /// every eligible projection of the underlying model.
    pub fn attach_qat(
        &mut self,
        config: &crate::QatConfig,
        start_enabled: bool,
    ) -> crate::QatReport {
        crate::attach_qat_to_model(&mut self.model, config, start_enabled)
    }

    /// Detach QAT state from every projection of the underlying model.
    pub fn detach_qat(&mut self) -> usize {
        crate::detach_qat_from_model(&mut self.model)
    }

    /// Pack the base for QLoRA and attach adapters: the whole of QLoRA, in the
    /// order its initialisation needs.
    ///
    /// With the standard initialisation the base is packed first, so a DoRA
    /// magnitude is seeded from the weight each layer computes with. PiSSA and
    /// OLoRA split the *dense* weight and pack the residual they leave (QPiSSA
    /// and QOLoRA: the principal part stays out of the quantizer), and LoftQ
    /// fits the adapter to the quantizer's round trip, so for those the
    /// adapters come first and the pack second.
    pub fn attach_quantized(
        model: DynamicModel,
        config: LoraConfig,
        qlora: &QLoraConfig,
    ) -> Result<(Self, PackedBase), LoraError> {
        Self::attach_quantized_with_options(
            model,
            config,
            crate::peft::AdapterOptions::default(),
            qlora,
        )
    }

    /// [`attach_quantized`](Self::attach_quantized) with extended per-module
    /// [`AdapterOptions`](crate::peft::AdapterOptions).
    pub fn attach_quantized_with_options(
        mut model: DynamicModel,
        config: LoraConfig,
        options: crate::peft::AdapterOptions,
        qlora: &QLoraConfig,
    ) -> Result<(Self, PackedBase), LoraError> {
        qlora.validate()?;
        if config.init_lora_weights == LoraInit::Standard {
            let packed = quantize_base(&mut model, qlora)?;
            return Ok((Self::attach_with_options(model, config, options)?, packed));
        }
        let mut adapted = Self::attach_fitted(model, config, options, Some(qlora))?;
        let packed = quantize_base(&mut adapted.model, qlora)?;
        Ok((adapted, packed))
    }

    /// [`attach`](Self::attach), with extended options and the quantizer LoftQ
    /// fits its adapter to.
    fn attach_fitted(
        mut model: DynamicModel,
        config: LoraConfig,
        options: crate::peft::AdapterOptions,
        quantizer: Option<&QLoraConfig>,
    ) -> Result<Self, LoraError> {
        let rank = i32::try_from(config.r).map_err(|_| {
            LoraError::InvalidState(format!("LoRA rank {} exceeds i32::MAX", config.r))
        })?;
        if rank <= 0 {
            return Err(LoraError::InvalidState(format!(
                "LoRA rank must be positive, got {rank}"
            )));
        }
        if !config.alpha.is_finite() {
            return Err(LoraError::InvalidState(format!(
                "LoRA alpha must be finite, got {}",
                config.alpha
            )));
        }
        if !config.dropout.is_finite() || !(0.0..1.0).contains(&config.dropout) {
            return Err(LoraError::InvalidState(format!(
                "LoRA dropout must be in [0.0, 1.0), got {}",
                config.dropout
            )));
        }
        let effective_bias = if options.bias != pmetal_core::LoraBias::None {
            options.bias
        } else {
            config.bias
        };

        // `all-linear` is the spelling PEFT uses for an empty list.
        let targets: &[String] = if config.targets_all_linear() {
            &[]
        } else {
            &config.target_modules
        };
        let output = if targets.is_empty() || quantizer.is_some() {
            model.output_projection_path()
        } else {
            None
        };
        let mut adapted = Vec::new();
        let mut failure: Option<LoraError> = None;

        let use_dora = config.use_dora;
        let dropout = config.dropout;
        let alpha = config.alpha;
        let use_rslora = config.use_rslora;
        let init = config.init_lora_weights;
        let compute_dtype = options.compute_dtype;

        let names = encoder_names(&model);
        model.visit_linears_mut("", &mut |path, linear| {
            if failure.is_some()
                || !is_scope_targeted(path, &config)
                || !(is_targeted(path, targets, output.as_deref())
                    || names.is_some_and(|n| {
                        !targets.is_empty() && is_targeted(&n.checkpoint(path), targets, None)
                    }))
            {
                return;
            }
            let layer_rank = options.rank_for(path, rank);
            let layer_alpha = options.alpha_for(path, alpha);
            // A projection QLoRA leaves unpacked (the head, a narrow one) has
            // no quantization error for LoftQ to correct.
            let layer_init = match quantizer {
                Some(q) if init == LoraInit::Loftq && !q.packs(path, linear, output.as_deref()) => {
                    LoraInit::Standard
                }
                _ => init,
            };
            // For Standard init, seed DoRA magnitude from the loaded base weight
            // before attaching. For LoftQ/PiSSA/OLoRA, run `initialise` first so
            // DoRA seeds from the post-init effective weight (`Q + s*B*A` for
            // LoftQ, `residual + s*B*A` for PiSSA/OLoRA) rather than the stale
            // pre-init weight.
            let pre_weight =
                (use_dora && layer_init == LoraInit::Standard).then(|| linear.dense_weight());
            match linear.attach_lora(layer_rank, layer_alpha, use_rslora) {
                Ok(adapter) => {
                    adapter.dropout = dropout;
                    if let Some(weight) = pre_weight {
                        adapter.set_dora(&weight);
                    }
                    adapted.push(path.to_string());
                }
                Err(e) => {
                    failure = Some(LoraError::Mlx(e));
                    return;
                }
            }
            let dtype = linear.weight.value.dtype();
            let round_trip = quantizer
                .map(|q| move |dense: &Array| q.round_trip(&dense.as_dtype(dtype.as_i32())));
            if let Err(e) = initialise(
                linear,
                layer_init,
                round_trip.as_ref().map(|f| f as &Quantizer<'_>),
            ) {
                failure = Some(e);
                return;
            }
            if use_dora && layer_init != LoraInit::Standard {
                let eff_base = if layer_init == LoraInit::Loftq {
                    match round_trip
                        .as_ref()
                        .map(|f| f(&linear.weight.value))
                        .transpose()
                    {
                        Ok(Some(q)) => q,
                        Ok(None) => linear.dense_weight(),
                        Err(e) => {
                            failure = Some(e);
                            return;
                        }
                    }
                } else {
                    linear.dense_weight()
                };
                if let Some(adapter) = linear.adapter.as_deref_mut() {
                    let eff_weight = eff_base
                        .as_dtype(pmetal_runtime::compat::Dtype::Float32.as_i32())
                        .add(&adapter.delta());
                    adapter.set_dora(&eff_weight);
                }
            }
            if let Some(dt) = compute_dtype
                && let Some(adapter) = linear.adapter.as_deref_mut()
            {
                let raw = dt.as_i32();
                adapter.a = adapter.a.as_dtype(raw);
                adapter.b = adapter.b.as_dtype(raw);
            }
        });

        if let Some(e) = failure {
            return Err(e);
        }

        // The routed experts, which are stacked weights read by gather
        // matmuls and not `Linear`s. Each expert gets its own adapter, of the
        // configured rank divided by the experts a token is routed to, so the
        // rank a token sees is the configured one. Scale `alpha` proportionally
        // (`alpha * expert_rank / layer_rank`, or `sqrt(...)` for rsLoRA) so
        // the effective expert scaling matches dense layers identically.
        let mut experts = Vec::new();
        let mut expert_alphas = std::collections::BTreeMap::new();
        model.visit_experts_mut("", 1, &mut |path, top_k, projection| {
            if failure.is_some()
                || !is_scope_targeted(path, &config)
                || !is_targeted(path, targets, output.as_deref())
            {
                return;
            }
            let layer_rank = options.rank_for(path, rank);
            let layer_alpha = options.alpha_for(path, alpha);
            let expert_rank = (layer_rank / top_k.max(1) as i32).max(1);
            let ratio = expert_rank as f32 / layer_rank as f32;
            let expert_alpha = if use_rslora {
                layer_alpha * ratio.sqrt()
            } else {
                layer_alpha * ratio
            };
            match projection.attach_lora(expert_rank, expert_alpha, use_rslora) {
                Ok(adapter) => {
                    adapter.dropout = dropout;
                    if let Some(dt) = compute_dtype {
                        let raw = dt.as_i32();
                        adapter.a = adapter.a.as_dtype(raw);
                        adapter.b = adapter.b.as_dtype(raw);
                    }
                    if (expert_alpha - layer_alpha).abs() > 1e-6 {
                        expert_alphas.insert(path.replace('.', r"\."), expert_alpha);
                    }
                    experts.push(path.to_string());
                }
                Err(e) => failure = Some(LoraError::Mlx(e)),
            }
        });
        if let Some(e) = failure {
            return Err(e);
        }
        if !experts.is_empty() && (config.use_dora || init != LoraInit::Standard) {
            tracing::warn!(
                expert_layers = experts.len(),
                use_dora = config.use_dora,
                init = ?init,
                "Stacked MoE routed expert adapters use standard LoRA initialization without DoRA magnitude vectors"
            );
        }
        adapted.extend(experts.iter().cloned());
        let experts: std::collections::BTreeSet<String> = experts.into_iter().collect();

        let mut extra_trainable = std::collections::BTreeSet::new();
        if !options.modules_to_save.is_empty() || effective_bias != pmetal_core::LoraBias::None {
            let adapted_set: std::collections::BTreeSet<&str> =
                adapted.iter().map(String::as_str).collect();
            for (path, val) in model.flatten_params() {
                if is_adapter_key(&path) || !val.dtype().is_float() {
                    continue;
                }
                let save_mod = !options.modules_to_save.is_empty() && options.saves_module(&path);
                let save_bias = match effective_bias {
                    pmetal_core::LoraBias::None => false,
                    pmetal_core::LoraBias::All => path.ends_with(".bias"),
                    pmetal_core::LoraBias::LoraOnly => path
                        .strip_suffix(".bias")
                        .is_some_and(|stem| adapted_set.contains(stem)),
                    _ => false,
                };
                if save_mod || save_bias {
                    extra_trainable.insert(path.to_string());
                }
            }
        }

        if adapted.is_empty() && extra_trainable.is_empty() {
            return Err(LoraError::InvalidState(format!(
                "no projection matched target_modules {targets:?}; the model exposes \
                 none of those names"
            )));
        }

        let mut options = options;
        options.bias = effective_bias;

        Ok(Self {
            model,
            config,
            options,
            adapted,
            experts,
            extra_trainable,
            expert_alphas,
            scope: Scope::Adapters,
        })
    }

    /// A model whose every parameter trains: a full-parameter fine-tune.
    ///
    /// Nothing is attached, so the forward pass is exactly the one inference
    /// runs, and the trainer's parameters are the model's own, named as the
    /// loader named them (see [`lora_parameters`](Self::lora_parameters)). The
    /// weights must be dense: a packed (quantized) projection cannot take a
    /// gradient.
    ///
    /// # Errors
    ///
    /// [`LoraError::InvalidState`] for a model with a packed parameter.
    pub fn full(model: DynamicModel, options: FullFineTune) -> Result<Self, LoraError> {
        let mut model = model;
        let packed: Vec<String> = model
            .flatten_params()
            .into_iter()
            .filter(|(_, value)| !value.dtype().is_float())
            .map(|(path, _)| path.to_string())
            .collect();
        if !packed.is_empty() {
            let mut packed = packed;
            packed.sort_unstable();
            return Err(LoraError::InvalidState(format!(
                "a full fine-tune needs dense weights, but {} parameter(s) are packed or \
                 integer ({:?}{}): load the unquantized checkpoint",
                packed.len(),
                &packed[..packed.len().min(3)],
                if packed.len() > 3 { ", ..." } else { "" },
            )));
        }
        let mut frozen = std::collections::BTreeSet::new();
        if options.freeze_embeddings {
            let embedding: Option<*const Array> = model
                .token_embedding_mut()
                .map(|embedding| &embedding.weight.value as *const Array);
            let Some(embedding) = embedding else {
                return Err(LoraError::InvalidState(
                    "this architecture has no single token embedding to freeze".into(),
                ));
            };
            for (path, slot) in model.flatten_params_mut() {
                if std::ptr::eq(&*slot as *const Array, embedding) {
                    frozen.insert(path);
                }
            }
            if frozen.is_empty() {
                return Err(LoraError::InvalidState(
                    "the token embedding is not among the model's parameters, so it cannot be \
                     frozen"
                        .into(),
                ));
            }
        }
        Ok(Self {
            model,
            config: LoraConfig::default(),
            options: crate::peft::AdapterOptions::default(),
            adapted: Vec::new(),
            experts: std::collections::BTreeSet::new(),
            extra_trainable: std::collections::BTreeSet::new(),
            expert_alphas: std::collections::BTreeMap::new(),
            scope: Scope::Full { frozen },
        })
    }

    /// Whether this is a full fine-tune (see [`full`](Self::full)).
    pub fn is_full_finetune(&self) -> bool {
        matches!(self.scope, Scope::Full { .. })
    }

    /// The parameters that keep their loaded value in a full fine-tune: the
    /// paths [`FullFineTune::freeze_embeddings`] froze. Empty for LoRA.
    pub fn frozen_parameters(&self) -> Vec<String> {
        match &self.scope {
            Scope::Full { frozen } => frozen.iter().cloned().collect(),
            Scope::Adapters => Vec::new(),
        }
    }

    /// Load a checkpoint through the production dispatcher, then adapt it.
    pub fn from_pretrained(
        model_dir: impl AsRef<Path>,
        config: LoraConfig,
    ) -> Result<Self, LoraError> {
        let model = DynamicModel::load(model_dir.as_ref()).map_err(LoraError::Mlx)?;
        Self::attach(model, config)
    }

    /// The wrapped model, for callers that need the inference API.
    pub fn model(&self) -> &DynamicModel {
        &self.model
    }

    /// Mutable access to the wrapped model.
    pub fn model_mut(&mut self) -> &mut DynamicModel {
        &mut self.model
    }

    /// Paths of the projections carrying an adapter.
    pub fn adapted_projections(&self) -> &[String] {
        &self.adapted
    }

    /// The config the adapters were built from.
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// Turn adapter dropout on or off across the model.
    pub fn set_training(&mut self, training: bool) {
        self.model
            .visit_linears_mut("", &mut |_, linear| linear.set_adapter_training(training));
        self.model.visit_experts_mut("", 1, &mut |_, _, expert| {
            if let Some(adapter) = expert.adapter.as_mut() {
                adapter.training = training;
            }
        });
    }

    /// Enable (`true`) or temporarily bypass (`false`) every attached adapter
    /// without detaching or modifying weights.
    pub fn set_adapters_enabled(&mut self, enabled: bool) {
        self.model
            .visit_linears_mut("", &mut |_, linear| linear.set_adapter_enabled(enabled));
        self.model.visit_experts_mut("", 1, &mut |_, _, expert| {
            expert.set_adapter_enabled(enabled)
        });
    }

    /// Fold every adapter into its base weight, keeping them attached.
    ///
    /// Reversible with [`unmerge`](Self::unmerge). A merged model runs one
    /// matmul per projection instead of three, which is worth it for an
    /// evaluation pass mid-run.
    ///
    /// Fails if a routed expert's weight is packed or FP8, which an adapter
    /// cannot be folded into without unpacking the whole stack.
    pub fn merge(&mut self) -> Result<(), LoraError> {
        // Merge experts first (they are the only fallible merge path — packed
        // or FP8 stacked experts cannot be folded without unpacking), so a
        // failure never leaves Linears half-merged / half-dequantized.
        let mut merged_experts = Vec::new();
        let mut failure = None;
        self.model.visit_experts_mut("", 1, &mut |path, _, expert| {
            if failure.is_none() {
                match expert.merge_lora() {
                    Ok(()) => merged_experts.push(path.to_owned()),
                    Err(e) => {
                        failure = Some(LoraError::InvalidState(format!("merging `{path}`: {e}")));
                    }
                }
            }
        });
        if let Some(err) = failure {
            self.model.visit_experts_mut("", 1, &mut |path, _, expert| {
                if merged_experts.iter().any(|p| p == path) {
                    expert.unmerge_lora();
                }
            });
            return Err(err);
        }
        self.model
            .visit_linears_mut("", &mut |_, linear| linear.merge_lora());
        Ok(())
    }

    /// Undo [`merge`](Self::merge) and resume training.
    pub fn unmerge(&mut self) {
        self.model
            .visit_linears_mut("", &mut |_, linear| linear.unmerge_lora());
        self.model
            .visit_experts_mut("", 1, &mut |_, _, expert| expert.unmerge_lora());
    }

    /// Fold every adapter in and drop it, leaving a plain dense model.
    ///
    /// This is what `pmetal fuse` produces: servable without pmetal-lora in the
    /// picture, and not reversible. Fails as [`merge`](Self::merge) does.
    pub fn fuse(&mut self) -> Result<(), LoraError> {
        self.merge()?;
        self.model
            .visit_linears_mut("", &mut |_, linear| linear.fuse_lora());
        self.model.visit_experts_mut("", 1, &mut |_, _, expert| {
            expert.adapter = None;
        });
        self.adapted.clear();
        self.experts.clear();
        Ok(())
    }

    /// Forward pass. Identical to what inference runs, because it *is* what
    /// inference runs.
    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, LoraError> {
        self.model.forward(input_ids, mask).map_err(LoraError::Mlx)
    }

    /// What the trainer trains, keyed the way a checkpoint of it is.
    ///
    /// For LoRA, the adapter tensors, keyed as an adapter file is. For a full
    /// fine-tune, every trainable parameter of the model, under the path the
    /// loader gave it (`model.layers.0.self_attn.q_proj.weight`): checkpoints
    /// and the optimizer see the same keys.
    pub fn lora_parameters(&self) -> FlattenedModuleParam {
        match &self.scope {
            Scope::Adapters => self
                .model
                .flatten_params()
                .into_iter()
                .filter(|(path, _)| {
                    is_adapter_key(path) || self.extra_trainable.contains(path.as_ref())
                })
                .map(|(path, value)| {
                    if is_adapter_key(&path) {
                        (Rc::from(adapter_key(&path).as_str()), value)
                    } else {
                        (path, value)
                    }
                })
                .collect(),
            // The trainer's own tree, flat: a buffer is a parameter of the model
            // that no gradient trains, and weight decay would erode it.
            Scope::Full { .. } => self
                .trainable_parameters()
                .into_iter()
                .filter_map(|(path, value)| match value {
                    NestedValue::Value(array) => Some((path, array.clone())),
                    NestedValue::Map(_) => None,
                })
                .collect(),
        }
    }

    /// Overwrite adapter tensors from a map keyed as [`lora_parameters`] emits.
    ///
    /// Keys that match nothing are ignored, and keys carrying the older
    /// `model.`-prefixed form are accepted too.
    ///
    /// [`lora_parameters`]: Self::lora_parameters
    pub fn set_lora_parameters(&mut self, params: &FlattenedModuleParam) {
        if let Scope::Full { frozen } = &self.scope {
            for (path, slot) in self.model.flatten_params_mut() {
                if !frozen.contains(&path)
                    && let Some(value) = params.get(path.as_str())
                {
                    *slot = value.clone();
                }
            }
            return;
        }
        let mut tree = self.model.flatten_params_mut();
        for (path, slot) in tree.iter_mut() {
            if is_adapter_key(path) {
                let key = adapter_key(path);
                if let Some(value) = params
                    .get(key.as_str())
                    .or_else(|| params.get(path.as_str()))
                {
                    **slot = value.clone();
                }
            } else if self.extra_trainable.contains(path.as_str())
                && let Some(value) = params.get(path.as_str())
            {
                **slot = value.clone();
            }
        }
    }

    /// Trainable element count: the adapters, and nothing else; for a full
    /// fine-tune, every element of every parameter that trains.
    pub fn num_trainable_params(&self) -> usize {
        self.lora_parameters()
            .values()
            .map(|a| a.shape().iter().map(|d| *d as usize).product::<usize>())
            .sum()
    }

    fn checkpoint_module(&self, path: &str) -> String {
        encoder_names(&self.model)
            .map_or_else(|| hf_module_name(path), |names| names.checkpoint(path))
    }

    /// The adapted modules by full name in the Hugging Face model, sorted: how
    /// PEFT's own `adapter_config.json` lists what `all-linear` matched. A name
    /// is exact where a bare projection name would also match the modules a
    /// model has more of than this one adapts (a MoE layer's experts).
    pub fn adapter_target_modules(&self) -> Vec<String> {
        let names: std::collections::BTreeSet<String> = self
            .adapted
            .iter()
            .map(|path| self.checkpoint_module(path))
            .collect();
        names.into_iter().collect()
    }

    /// Write the adapters to a safetensors file in PEFT's layout
    /// (`base_model.model.<module>.lora_A.weight`, ...; see [`crate::peft`]).
    pub fn save_lora_weights(&self, path: impl AsRef<Path>) -> Result<(), LoraError> {
        if self.is_full_finetune() {
            return Err(LoraError::InvalidState(
                "a full fine-tune has no adapter to save; save the model".into(),
            ));
        }
        let params = self.lora_parameters();
        let mut out: HashMap<String, Array> = HashMap::new();
        for module in &self.adapted {
            let stem = adapter_key(module);
            let part = |suffix: &str| params.get(format!("{stem}.{suffix}").as_str());
            let missing = || LoraError::InvalidState(format!("`{module}` has no adapter tensors"));
            let (a, b) = (
                part("lora_a").ok_or_else(missing)?,
                part("lora_b").ok_or_else(missing)?,
            );
            if self.experts.contains(module) {
                // A stacked projection has a factor pair per expert, which
                // PEFT's `lora_A.weight` (one `[r, in]` matrix) cannot hold;
                // the names are ours, and `peft` leaves them alone.
                out.insert(peft_tensor_name(module, "lora_expert_A"), a.clone());
                out.insert(peft_tensor_name(module, "lora_expert_B"), b.clone());
                continue;
            }
            let name = self.checkpoint_module(module);
            out.insert(peft_tensor_name(&name, "lora_A.weight"), a.clone());
            out.insert(peft_tensor_name(&name, "lora_B.weight"), b.clone());
            if let Some(magnitude) = part("lora_magnitude") {
                // PEFT holds the DoRA magnitude as one value per output row.
                let rows = magnitude.shape().iter().product::<i32>();
                out.insert(
                    peft_tensor_name(&name, "lora_magnitude_vector"),
                    magnitude.reshape(&[rows]),
                );
            }
        }
        for path in &self.extra_trainable {
            if let Some(value) = params.get(path.as_str()) {
                out.insert(
                    format!("{PEFT_PREFIX}{}", hf_module_name(path)),
                    value.clone(),
                );
            }
        }
        save_safetensors_map(path, &out)
    }

    /// Write an adapter directory PEFT can load: `adapter_model.safetensors`
    /// and `adapter_config.json`, which names `base_model` when it is known.
    ///
    /// Both files are staged via unique sibling temporary files, fsynced, and
    /// atomically renamed into place followed by a directory fsync so a crash
    /// mid-save cannot leave a truncated adapter artifact.
    pub fn save_adapter(
        &self,
        dir: impl AsRef<Path>,
        base_model: Option<&str>,
    ) -> Result<(), LoraError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)
            .map_err(|e| LoraError::Io(format!("{}: {e}", dir.display())))?;
        let pid = std::process::id();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);

        let weights_final = dir.join(ADAPTER_WEIGHTS);
        // Preserve `.safetensors` extension so MLX's writer accepts the path.
        let weights_tmp = dir.join(format!(".adapter_model.{pid}.{seq}.tmp.safetensors"));
        let weights_res = (|| -> Result<(), LoraError> {
            self.save_lora_weights(&weights_tmp)?;
            std::fs::File::open(&weights_tmp)
                .and_then(|f| f.sync_all())
                .map_err(|e| LoraError::Io(format!("{}: {e}", weights_tmp.display())))?;
            std::fs::rename(&weights_tmp, &weights_final).map_err(|e| {
                LoraError::Io(format!(
                    "rename {} -> {}: {e}",
                    weights_tmp.display(),
                    weights_final.display()
                ))
            })?;
            Ok(())
        })();
        if weights_res.is_err() {
            let _ = std::fs::remove_file(&weights_tmp);
            return weights_res;
        }

        let targets = self.adapter_target_modules();
        let task = if let DynamicModel::Bert(encoder) = &self.model {
            if encoder.classifier_metadata().is_some() {
                "SEQ_CLS"
            } else {
                "FEATURE_EXTRACTION"
            }
        } else {
            "CAUSAL_LM"
        };
        let mut settings = crate::peft::peft_config(&self.config, &targets, base_model);
        settings["task_type"] = task.into();
        if !self.options.rank_pattern.is_empty() {
            settings["rank_pattern"] = serde_json::json!(self.options.rank_pattern);
        }
        if !self.options.alpha_pattern.is_empty() || !self.expert_alphas.is_empty() {
            let mut alpha_pattern = self.options.alpha_pattern.clone();
            for (k, v) in &self.expert_alphas {
                alpha_pattern.insert(k.clone(), *v);
            }
            settings["alpha_pattern"] = serde_json::json!(alpha_pattern);
        }
        if !self.options.modules_to_save.is_empty() {
            settings["modules_to_save"] = serde_json::json!(self.options.modules_to_save);
        }
        if self.options.bias != pmetal_core::LoraBias::None {
            settings["bias"] = match self.options.bias {
                pmetal_core::LoraBias::None => "none",
                pmetal_core::LoraBias::All => "all",
                pmetal_core::LoraBias::LoraOnly => "lora_only",
                _ => "none",
            }
            .into();
        }
        let config_text =
            serde_json::to_string_pretty(&settings).map_err(|e| LoraError::Io(e.to_string()))?;
        let config_final = dir.join(crate::peft::ADAPTER_CONFIG);
        let config_tmp = dir.join(format!(".adapter_config.{pid}.{seq}.json.tmp"));
        let config_res = (|| -> Result<(), LoraError> {
            use std::io::Write as _;
            let mut file = std::fs::File::create(&config_tmp)
                .map_err(|e| LoraError::Io(format!("{}: {e}", config_tmp.display())))?;
            file.write_all(config_text.as_bytes())
                .map_err(|e| LoraError::Io(format!("{}: {e}", config_tmp.display())))?;
            file.sync_all()
                .map_err(|e| LoraError::Io(format!("{}: {e}", config_tmp.display())))?;
            drop(file);
            std::fs::rename(&config_tmp, &config_final).map_err(|e| {
                LoraError::Io(format!(
                    "rename {} -> {}: {e}",
                    config_tmp.display(),
                    config_final.display()
                ))
            })?;
            Ok(())
        })();
        if config_res.is_err() {
            let _ = std::fs::remove_file(&config_tmp);
            return config_res;
        }

        std::fs::File::open(dir)
            .and_then(|f| f.sync_all())
            .map_err(|e| LoraError::Io(format!("sync dir {}: {e}", dir.display())))?;
        Ok(())
    }

    /// Read adapters back: a PEFT adapter directory or weights file, or one in
    /// the layout earlier releases wrote.
    ///
    /// Fails if the file holds an adapter tensor this model has no slot for,
    /// or one of another shape (a different rank): dropping or reshaping it
    /// would serve a different model than the one trained.
    pub fn load_lora_weights(&mut self, path: impl AsRef<Path>) -> Result<(), LoraError> {
        if self.is_full_finetune() {
            return Err(LoraError::InvalidState(
                "cannot load LoRA weights into a full-fine-tune model".into(),
            ));
        }
        let mut any_merged = false;
        self.model.visit_linears_mut("", &mut |_, linear| {
            if linear.adapter.as_deref().is_some_and(|a| a.merged) {
                any_merged = true;
            }
        });
        self.model.visit_experts_mut("", 1, &mut |_, _, expert| {
            if expert.adapter.as_ref().is_some_and(|a| a.merged) {
                any_merged = true;
            }
        });
        if any_merged {
            return Err(LoraError::InvalidState(
                "cannot load LoRA weights while adapters are merged; call unmerge() first".into(),
            ));
        }
        let path = path.as_ref();
        let file = find_adapter_weights(path).ok_or_else(|| {
            LoraError::Io(format!(
                "no {ADAPTER_WEIGHTS} (or {LEGACY_ADAPTER_WEIGHTS}) at {}",
                path.display()
            ))
        })?;
        let loaded = load_safetensors_map(&file)?;
        let ours = self.lora_parameters();
        let modules = self.module_index();

        let mut keyed: FlattenedModuleParam = FlattenedModuleParam::new();
        let mut unmatched: Vec<String> = Vec::new();
        let extra_map: HashMap<String, String> = self
            .extra_trainable
            .iter()
            .map(|path| (canonical_module(&hf_module_name(path)), path.clone()))
            .collect();
        for (name, value) in loaded {
            let resolved = native_key(&name, &modules, &ours).or_else(|| {
                let rest = name.strip_prefix(PEFT_PREFIX).unwrap_or(&name);
                extra_map.get(&canonical_module(rest)).cloned()
            });
            let Some(key) = resolved else {
                if name.contains("lora_") || name.starts_with(PEFT_PREFIX) {
                    unmatched.push(name);
                }
                continue;
            };
            let slot = &ours[key.as_str()];
            // PEFT's DoRA magnitude is `[out]`; ours is `[out, 1]`.
            let value = if value.shape() != slot.shape()
                && value.shape().iter().product::<i32>() == slot.shape().iter().product::<i32>()
                && key.ends_with(".lora_magnitude")
            {
                value.reshape(slot.shape())
            } else {
                value
            };
            if value.shape() != slot.shape() {
                return Err(LoraError::ShapeMismatch(format!(
                    "adapter tensor {name} is {:?}, this model's {key} is {:?}; the adapter was \
                     trained at another rank or width, so build the model with the adapter's \
                     adapter_config.json",
                    value.shape(),
                    slot.shape()
                )));
            }
            keyed.insert(Rc::from(key.as_str()), value);
        }
        if !unmatched.is_empty() {
            unmatched.sort_unstable();
            return Err(LoraError::InvalidState(format!(
                "the adapter file holds {} tensor(s) for projections this model has no \
                 adapter on ({:?}{}); name those projections in target_modules, which \
                 when empty leaves out the LM head",
                unmatched.len(),
                &unmatched[..unmatched.len().min(4)],
                if unmatched.len() > 4 { ", ..." } else { "" },
            )));
        }
        let mut missing: Vec<&str> = ours
            .keys()
            .map(|k| k.as_ref())
            .filter(|k| !keyed.contains_key(*k))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            return Err(LoraError::InvalidState(format!(
                "adapter file {} is missing {} expected tensor(s) ({:?}{})",
                file.display(),
                missing.len(),
                &missing[..missing.len().min(4)],
                if missing.len() > 4 { ", ..." } else { "" },
            )));
        }
        self.set_lora_parameters(&keyed);
        Ok(())
    }

    /// Adapted modules by their canonical Hugging Face name, to the stem of
    /// their in-memory adapter keys.
    fn module_index(&self) -> HashMap<String, String> {
        self.adapted
            .iter()
            .flat_map(|path| {
                // Accept the native names saved by earlier PMetal releases.
                [self.checkpoint_module(path), hf_module_name(path)]
                    .map(|name| (canonical_module(&name), adapter_key(path)))
            })
            .collect()
    }

    /// Materialise every parameter, so the next forward does not re-evaluate the
    /// load graph.
    pub fn eval_all(&self) -> Result<(), LoraError> {
        self.model.eval().map_err(LoraError::Mlx)
    }

    /// Which architecture is loaded.
    pub fn architecture(&self) -> pmetal_models::ModelArchitecture {
        self.model.architecture()
    }

    /// Hidden states before the LM head, for cut cross-entropy.
    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, LoraError> {
        self.model
            .forward_hidden(input_ids, mask)
            .map_err(LoraError::Mlx)
    }

    /// A KV cache sized for this architecture.
    pub fn create_cache(&self, max_seq_len: usize) -> pmetal_cache::kv_cache::KVCache {
        self.model.create_cache(max_seq_len)
    }
}

/// Filter projections by VLM component tuning toggles (`tune_vision`,
/// `tune_projector`, `tune_language`).
///
/// Checks multimodal projector/merger segments *before* `visual.` so Qwen-VL
/// `model.visual.merger.*` routes to `tune_projector` rather than `tune_vision`,
/// then delegates remaining paths to [`is_scope_targeted_flags`] (whose order
/// is pinned by the `lora-target-match` challenge probe).
fn is_scope_targeted(path: &str, config: &LoraConfig) -> bool {
    if path.contains("mm_projector")
        || path.contains("multi_modal_projector")
        || path.contains("merger")
        || path.contains("projector")
        || path.contains("aligner")
        || path.contains("embed_vision")
    {
        return config.tune_projector;
    }
    is_scope_targeted_flags(
        path,
        config.tune_vision,
        config.tune_projector,
        config.tune_language,
    )
}

/// Whether a projection at `path` should carry an adapter.
///
/// A target matches a module whose name it equals or ends, at a `.`
/// boundary: PEFT's rule, so a projection's name (`q_proj`, `gate_proj`) and a
/// full module name (`model.layers.0.mlp.down_proj`, how PEFT lists the
/// modules `all-linear` found) both work.
///
/// No targets means every projection but `output`, the model's output layer
/// (see [`DynamicModel::output_projection_path`]). MoE routers and routed
/// experts never do; see [`moe_role`].
fn is_targeted(path: &str, targets: &[String], output: Option<&str>) -> bool {
    target_match::is_targeted_path(
        path,
        targets,
        output,
        pmetal_models::moe_routing::is_router_path,
    )
}

/// What a projection does in a mixture-of-experts block that puts it out of
/// LoRA's and QLoRA's reach, if anything.
///
/// Routed experts run through stacked or gathered expert kernels that read
/// their weights directly, so an adapter on one is never applied (GPT-OSS's
/// experts are named `gate_proj`, so targeting the MLP would have adapted
/// them). A router's adapter is not reliably applied either, and its argmax
/// picks which computation runs at all. DeepSeek's router is a bare matrix, not
/// a `Linear`, so it is never visited; Granite 4's keeps its `Linear` in a
/// field named `layer`, so its path ends `router.layer`, and Gemma 4's (and
/// DiffusionGemma's) in one named `proj`, so its path ends `router.proj`.
pub(crate) fn moe_role(path: &str) -> Option<&'static str> {
    target_match::moe_role_with(path, pmetal_models::moe_routing::is_router_path)
}

/// The in-memory key (see [`AdaptedModel::lora_parameters`]) an adapter file's
/// tensor `name` is for, in PEFT's layout or the earlier one, or `None` if
/// this model has no such slot.
fn native_key(
    name: &str,
    modules: &HashMap<String, String>,
    ours: &FlattenedModuleParam,
) -> Option<String> {
    native_key_from_map(name, modules, |key| ours.contains_key(key))
}

/// Everything the trainer asks of a model it is fine-tuning.
///
/// Every method here already exists as an inherent method, because they are
/// operations on the adapters rather than on the architecture. That is the
/// point: the per-architecture types had to reimplement all of this thirty
/// times over.
impl crate::TrainableModel for AdaptedModel {
    fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, LoraError> {
        AdaptedModel::forward(self, input_ids, mask)
    }

    fn num_trainable_params(&self) -> usize {
        AdaptedModel::num_trainable_params(self)
    }

    fn lora_parameters(&self) -> FlattenedModuleParam {
        AdaptedModel::lora_parameters(self)
    }

    fn set_lora_parameters(&mut self, params: &FlattenedModuleParam) {
        AdaptedModel::set_lora_parameters(self, params)
    }

    fn save_lora_weights(&self, path: impl AsRef<Path>) -> Result<(), LoraError> {
        AdaptedModel::save_lora_weights(self, path)
    }

    fn load_lora_weights(&mut self, path: impl AsRef<Path>) -> Result<(), LoraError> {
        AdaptedModel::load_lora_weights(self, path)
    }

    fn adapter_target_modules(&self) -> Vec<String> {
        AdaptedModel::adapter_target_modules(self)
    }

    fn supports_varlen_packed_sdpa(&self) -> bool {
        self.model.supports_varlen_packed_sdpa()
    }

    fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut pmetal_cache::kv_cache::KVCache>,
    ) -> Result<Array, LoraError> {
        self.model
            .forward_with_cache(input_ids, mask, cache)
            .map_err(LoraError::Mlx)
    }

    fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut pmetal_cache::kv_cache::KVCache>,
    ) -> Result<Array, LoraError> {
        self.model
            .forward_with_cache_last(input_ids, mask, cache)
            .map_err(LoraError::Mlx)
    }

    fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        position_ids: &Array,
    ) -> Result<Array, LoraError> {
        self.model
            .forward_with_positions(input_ids, mask, Some(position_ids))
            .map_err(LoraError::Mlx)
    }

    fn supports_packed_positions(&self) -> bool {
        self.model.supports_packed_positions()
    }

    /// An architecture with recurrent layers is one whose decoding needs a
    /// recurrent cache beside the KV cache, which is what the dispatcher's
    /// `create_mamba_cache` answers for every such model; the ones whose
    /// layers reset at a packed boundary on their own are not counted.
    fn has_recurrent_layers(&self) -> bool {
        self.model.has_unresettable_recurrent_layers()
    }

    fn output_projection_path(&mut self) -> Option<String> {
        self.model.output_projection_path()
    }

    /// `pixel_values` here means vision features already projected to the text
    /// hidden size, which is what the VLM adapter path computes once and
    /// reuses. Running the tower from raw pixels needs the processor's tile
    /// geometry, which no uniform batch carries; see
    /// [`DynamicModel::forward_with_cross_states`].
    ///
    /// A model with no cross-attention errors rather than quietly running
    /// text-only, so a VLM run that was handed images and could not use them
    /// stops instead of reporting a loss that ignored them.
    fn forward_with_images(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        pixel_values: Option<&Array>,
    ) -> Result<Array, LoraError> {
        match pixel_values {
            Some(cross_states) => self
                .model
                .forward_with_cross_states(input_ids, mask, cross_states)
                .map_err(LoraError::Mlx),
            None => AdaptedModel::forward(self, input_ids, mask),
        }
    }

    fn is_multimodal(&self) -> bool {
        self.model.supports_cross_attention()
    }

    fn supports_kv_cache(&self) -> bool {
        true
    }

    /// Recurrent state carried alongside the KV cache during policy rollouts.
    fn rollout_state(&self) -> Option<pmetal_cache::kv_cache::MambaCache> {
        self.model.create_mamba_cache()
    }

    /// Return last-position logits and advance both parts of the rollout state.
    fn rollout_step(
        &mut self,
        input: &Array,
        cache: &mut pmetal_cache::kv_cache::KVCache,
        state: Option<&mut pmetal_cache::kv_cache::MambaCache>,
    ) -> Result<Array, LoraError> {
        self.model
            .forward_with_hybrid_cache_last(input, None, Some(cache), state)
            .map_err(LoraError::Mlx)
    }

    fn create_cache(&self, max_seq_len: usize) -> Option<pmetal_cache::kv_cache::KVCache> {
        Some(AdaptedModel::create_cache(self, max_seq_len))
    }

    /// `layers_per_block` is accepted and ignored.
    ///
    /// One decoder layer is the checkpoint unit, which is what PyTorch
    /// uses. The parameter stays on the trait because the CLI still
    /// carries the flag; it never selected anything.
    fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.set_gradient_checkpointing(true);
    }

    fn disable_gradient_checkpointing(&mut self) {
        self.model.set_gradient_checkpointing(false);
    }

    fn supports_gradient_checkpointing(&self) -> bool {
        self.model.supports_gradient_checkpointing()
    }

    /// Hidden states before the LM head, so cut cross-entropy never has to
    /// materialise `[batch, seq, vocab]` logits.
    ///
    /// `None` only when this architecture has no trunk forward to call, which
    /// is what the dispatcher reports by erroring.
    fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
    ) -> Option<Result<Array, LoraError>> {
        Some(
            self.model
                .forward_hidden(input_ids, mask)
                .map_err(LoraError::Mlx),
        )
    }

    /// The same for a packed batch, through the trunk
    /// [`forward_with_positions`](crate::TrainableModel::forward_with_positions)
    /// runs, so cut cross-entropy covers packed training too.
    fn forward_hidden_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        position_ids: &Array,
    ) -> Option<Result<Array, LoraError>> {
        Some(
            self.model
                .forward_hidden_with_positions(input_ids, mask, Some(position_ids))
                .map_err(LoraError::Mlx),
        )
    }

    fn set_training(&mut self, training: bool) {
        AdaptedModel::set_training(self, training);
    }

    fn supports_adapter_bypass(&self) -> bool {
        true
    }

    fn set_adapters_enabled(&mut self, enabled: bool) {
        AdaptedModel::set_adapters_enabled(self, enabled);
    }

    fn lm_head(&self) -> Option<pmetal_models::dispatcher::LmHead> {
        self.model.lm_head()
    }

    fn set_neftune_alpha(&mut self, alpha: Option<f32>) -> bool {
        self.model.set_neftune_alpha(alpha)
    }

    fn set_qat_enabled(&mut self, enabled: bool) -> usize {
        crate::set_model_qat_enabled(&mut self.model, enabled)
    }

    /// Forward with NEFTune noise on the embedding output.
    ///
    /// The alpha is set on the embedding for the duration of the call and
    /// cleared afterwards, so nothing else that shares this model (an eval
    /// pass, a generation) inherits it.
    fn forward_noised(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        noise_alpha: f32,
    ) -> Result<Array, LoraError> {
        if !self.model.set_neftune_alpha(Some(noise_alpha)) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    noise_alpha,
                    "Model embedding does not support NEFTune noise; running un-noised forward"
                );
            });
            return AdaptedModel::forward(self, input_ids, mask);
        }
        let out = AdaptedModel::forward(self, input_ids, mask);
        self.model.set_neftune_alpha(None);
        out
    }
}

/// Delegates straight through to the wrapped model, so the optimizer and the
/// checkpointer see the same parameter tree the loader wrote.
impl ModuleParameters for AdaptedModel {
    fn num_parameters(&self) -> usize {
        self.model.num_parameters()
    }

    fn parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
        self.model.parameters()
    }

    fn parameters_mut(&mut self) -> pmetal_runtime::compat::ModuleParamMut<'_> {
        self.model.parameters_mut()
    }

    /// The adapters, and nothing else.
    ///
    /// An adapted `Linear` already withholds its frozen weight, but a projection
    /// that `target_modules` skipped is still an ordinary trainable layer as far
    /// as it knows, and so are the norms and embeddings. Freezing the base is
    /// the adapted model's decision, not the layer's -- the same split PEFT
    /// makes when it calls `freeze()` on the model and then unfreezes the
    /// adapters.
    ///
    /// Returned flat, with dotted paths, which is how a consumer sees it after
    /// flattening anyway.
    fn trainable_parameters(&self) -> pmetal_runtime::compat::ModuleParamRef<'_> {
        fn collect<'a>(
            tree: &pmetal_runtime::compat::ModuleParamRef<'a>,
            prefix: &str,
            trains: &dyn Fn(&str) -> bool,
            out: &mut pmetal_runtime::compat::ModuleParamRef<'a>,
        ) {
            for (name, value) in tree {
                let path = pmetal_runtime::compat::child_path(prefix, name);
                match value {
                    pmetal_runtime::compat::NestedValue::Value(array) => {
                        if trains(&path) {
                            out.insert(Rc::from(path.as_str()), NestedValue::Value(array));
                        }
                    }
                    pmetal_runtime::compat::NestedValue::Map(inner) => {
                        collect(inner, &path, trains, out)
                    }
                }
            }
        }

        let mut out = pmetal_runtime::compat::ModuleParamRef::new();
        match &self.scope {
            Scope::Adapters => collect(
                &self.model.parameters(),
                "",
                &|path| is_adapter_key(path) || self.extra_trainable.contains(path),
                &mut out,
            ),
            Scope::Full { frozen } => collect(
                &self.model.trainable_parameters_with_routers(),
                "",
                &|path| !frozen.contains(path),
                &mut out,
            ),
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::is_targeted;

    #[test]
    fn encoder_peft_export_names_the_checkpoint_projections_and_round_trips() {
        use super::*;
        let make = || {
            DynamicModel::from_config(
                r#"{
            "model_type":"bert","vocab_size":32,"hidden_size":32,
            "num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":64,
            "max_position_embeddings":32
        }"#,
            )
            .unwrap()
        };
        let target = "encoder.layer.0.attention.self.query";
        let model = AdaptedModel::attach(
            make(),
            LoraConfig::builder()
                .r(4)
                .target_modules(vec![target.into()])
                .build(),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        model.save_adapter(dir.path(), None).unwrap();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("adapter_config.json")).unwrap())
                .unwrap();
        assert_eq!(config["task_type"], "FEATURE_EXTRACTION");
        assert_eq!(config["target_modules"], serde_json::json!([target]));
        let tensors = load_safetensors_map(dir.path().join(ADAPTER_WEIGHTS)).unwrap();
        assert!(tensors.contains_key(&format!("base_model.model.{target}.lora_A.weight")));
        let mut loaded =
            AdaptedModel::attach(make(), crate::peft::lora_config_from_peft(&config).unwrap())
                .unwrap();
        loaded.load_lora_weights(dir.path()).unwrap();
        assert_eq!(loaded.num_trainable_params(), model.num_trainable_params());
    }

    /// The output layer is left out by identity, not by name: a model whose
    /// head is `embed_out` loses that, and keeps an adapter on a projection
    /// that happens to be called `lm_head` but is not its output.
    #[test]
    fn empty_targets_leave_out_the_output_layer_whatever_it_is_called() {
        let none: &[String] = &[];
        assert!(!is_targeted("embed_out", none, Some("embed_out")));
        assert!(is_targeted("lm_head", none, Some("embed_out")));
        assert!(is_targeted(
            "model.layers.0.self_attn.q_proj",
            none,
            Some("embed_out")
        ));
        // A tied model has no output projection to leave out.
        assert!(is_targeted("model.layers.0.mlp.down_proj", none, None));
        // Routers stay out whatever the targets.
        assert!(!is_targeted("model.layers.0.mlp.gate", none, None));
        // Named, the output layer is adapted.
        assert!(is_targeted("embed_out", &["embed_out".to_string()], None));
        assert!(is_targeted("lm_head", &["lm_head".to_string()], None));
    }

    #[test]
    fn vlm_scope_toggles_filter_vision_projector_and_language() {
        use super::is_scope_targeted;
        use pmetal_core::LoraConfig;

        let mut cfg = LoraConfig::default();
        assert!(is_scope_targeted(
            "model.vision_tower.encoder.layers.0.q_proj",
            &cfg
        ));
        assert!(is_scope_targeted("visual.blocks.0.attn.qkv", &cfg));
        assert!(is_scope_targeted("multi_modal_projector.linear_1", &cfg));
        assert!(is_scope_targeted("model.mm_projector.0", &cfg));
        assert!(is_scope_targeted("model.visual.merger.mlp.0", &cfg));
        assert!(is_scope_targeted("model.embed_vision.proj", &cfg));
        assert!(is_scope_targeted(
            "model.language_model.layers.0.self_attn.q_proj",
            &cfg
        ));
        assert!(is_scope_targeted("model.layers.0.mlp.gate_proj", &cfg));
        assert!(is_scope_targeted("layers.0.self_attn.v_proj", &cfg));

        // Disable vision only
        cfg.tune_vision = false;
        assert!(!is_scope_targeted("model.vision_tower.blocks.0.q", &cfg));
        assert!(!is_scope_targeted("vision_model.encoder.layers.0.k", &cfg));
        assert!(!is_scope_targeted("visual.blocks.0.proj", &cfg));
        // Qwen-VL merger sits under `visual.` but MUST route to `tune_projector`.
        assert!(is_scope_targeted("model.visual.merger.mlp.0", &cfg));
        assert!(is_scope_targeted("multi_modal_projector.linear_1", &cfg));
        assert!(is_scope_targeted(
            "model.language_model.layers.0.self_attn.q_proj",
            &cfg
        ));

        // Disable projector only
        cfg.tune_vision = true;
        cfg.tune_projector = false;
        assert!(!is_scope_targeted("model.mm_projector.0", &cfg));
        assert!(!is_scope_targeted("multi_modal_projector.linear_1", &cfg));
        assert!(!is_scope_targeted("model.visual.merger.mlp.0", &cfg));
        assert!(!is_scope_targeted("model.merger.mlp.0", &cfg));
        assert!(!is_scope_targeted("model.aligner.proj", &cfg));
        assert!(!is_scope_targeted("model.embed_vision.proj", &cfg));
        assert!(is_scope_targeted("model.vision_tower.blocks.0.q", &cfg));
        assert!(is_scope_targeted("model.layers.0.self_attn.q_proj", &cfg));

        // Disable language only
        cfg.tune_projector = true;
        cfg.tune_language = false;
        assert!(!is_scope_targeted(
            "model.language_model.layers.0.self_attn.q_proj",
            &cfg
        ));
        assert!(!is_scope_targeted("model.layers.0.mlp.gate_proj", &cfg));
        assert!(!is_scope_targeted("layers.0.self_attn.q_proj", &cfg));
        assert!(is_scope_targeted("model.vision_tower.blocks.0.q", &cfg));
        assert!(is_scope_targeted("multi_modal_projector.linear_1", &cfg));
    }

    #[test]
    fn moe_expert_lora_scaling_matches_dense_layers() {
        use super::*;
        use pmetal_runtime::compat::VisitLinears;

        let make = || {
            DynamicModel::from_config(
                r#"{
                    "model_type": "qwen3_moe",
                    "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
                    "moe_intermediate_size": 64, "num_hidden_layers": 2,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                    "num_experts": 4, "num_experts_per_tok": 2,
                    "max_position_embeddings": 64, "tie_word_embeddings": false
                }"#,
            )
            .unwrap()
        };

        for use_rslora in [false, true] {
            let cfg = LoraConfig::builder()
                .r(8)
                .alpha(16.0)
                .use_rslora(use_rslora)
                .build();
            let expected_scale = cfg.scaling();
            let mut adapted = AdaptedModel::attach(make(), cfg).unwrap();

            let mut dense_scales = Vec::new();
            adapted.model_mut().visit_linears_mut("", &mut |_, linear| {
                if let Some(a) = linear.adapter.as_deref() {
                    dense_scales.push(a.scale);
                }
            });
            let mut expert_scales = Vec::new();
            adapted
                .model_mut()
                .visit_experts_mut("", 1, &mut |_, _, expert| {
                    if let Some(a) = expert.adapter.as_ref() {
                        expert_scales.push(a.scale);
                    }
                });
            assert!(!dense_scales.is_empty());
            assert!(!expert_scales.is_empty());
            for s in dense_scales.iter().chain(&expert_scales) {
                assert!(
                    (s - expected_scale).abs() < 1e-5,
                    "use_rslora={use_rslora}: scale {s} != expected {expected_scale}"
                );
            }
        }
    }

    #[test]
    fn options_support_rank_alpha_patterns_modules_to_save_and_bias() {
        use super::*;
        let make = || {
            DynamicModel::from_config(
                r#"{
                    "model_type": "bert", "vocab_size": 32, "hidden_size": 32,
                    "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64,
                    "max_position_embeddings": 32
                }"#,
            )
            .unwrap()
        };
        let mut opts = crate::peft::AdapterOptions::default()
            .with_bias(pmetal_core::LoraBias::LoraOnly)
            .with_modules_to_save(vec!["layer_norm".into()]);
        opts.rank_pattern.insert("query".into(), 2);
        opts.alpha_pattern.insert("query".into(), 6.0);

        let cfg = LoraConfig::builder()
            .r(4)
            .alpha(8.0)
            .target_modules(vec!["query".into(), "key".into()])
            .build();
        let adapted = AdaptedModel::attach_with_options(make(), cfg, opts).unwrap();
        let params = adapted.lora_parameters();
        let q_a = params
            .iter()
            .find(|(k, _)| k.contains("query") && k.ends_with(".lora_a"))
            .unwrap()
            .1;
        assert_eq!(q_a.dim(0), 2);
        let k_a = params
            .iter()
            .find(|(k, _)| k.contains("key") && k.ends_with(".lora_a"))
            .unwrap()
            .1;
        assert_eq!(k_a.dim(0), 4);
        assert!(params.keys().any(|k| k.ends_with("query.bias")));
        assert!(params.keys().any(|k| k.contains("layer_norm")));

        let dir = tempfile::tempdir().unwrap();
        adapted.save_adapter(dir.path(), None).unwrap();
        let handle = crate::peft::AdapterHandle::from_dir("test", dir.path()).unwrap();
        assert_eq!(handle.options.rank_pattern.get("query"), Some(&2));
        assert_eq!(handle.options.bias, pmetal_core::LoraBias::LoraOnly);
    }

    #[test]
    fn dora_loftq_seeds_magnitude_from_post_init_effective_weight() {
        use super::*;
        use crate::QLoraScheme;
        use pmetal_runtime::compat::{Dtype, VisitLinears, random};

        random::seed(17);
        let base = DynamicModel::from_config(
            r#"{
                "model_type": "llama", "vocab_size": 128, "hidden_size": 64,
                "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 32,
                "tie_word_embeddings": false
            }"#,
        )
        .unwrap();
        let cfg = LoraConfig::builder()
            .r(4)
            .alpha(8.0)
            .use_dora(true)
            .init_lora_weights(LoraInit::Loftq)
            .build();
        let qlora = QLoraConfig {
            scheme: QLoraScheme::Nf4,
            group_size: 64,
            double_quant: false,
        };
        let (mut adapted, _) = AdaptedModel::attach_quantized(base, cfg, &qlora).unwrap();
        let mut checked = 0usize;
        adapted.model_mut().visit_linears_mut("", &mut |_, linear| {
            if let Some(adapter) = linear.adapter.as_deref()
                && let Some(mag) = adapter.magnitude.as_ref()
            {
                let eff = linear
                    .dense_weight()
                    .as_dtype(Dtype::Float32.as_i32())
                    .add(&adapter.delta());
                let want = crate::peft::dora_row_norms(&eff);
                let diff = mag.subtract(&want).abs_val().max(None).item_f32();
                assert!(
                    diff < 1e-4,
                    "DoRA+LoftQ magnitude mismatch: max diff {diff}"
                );
                checked += 1;
            }
        });
        assert!(checked > 0);
    }
}
