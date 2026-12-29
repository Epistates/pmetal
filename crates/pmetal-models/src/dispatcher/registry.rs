//! `ModelArchitecture` and `DynamicModel` enum definitions and core trait impls.

use crate::architectures::*;
use pmetal_runtime::compat::{Array, Exception, Module, ModuleParameters, VisitLinears};

use super::load_helpers::eval_module_parameters_batched;

/// Single source-of-truth macro defining [`ModelArchitecture`], [`DynamicModel`],
/// their 1-to-1 registry link to [`pmetal_core::model_type::ARCHITECTURE_REGISTRY`],
/// uniform 27-arm trait delegations (`VisitLinears`, `ModuleParameters`),
/// `MoeOffloadable` downcasting, and compile-time registry sync assertions.
macro_rules! define_dynamic_model {
    (
        $(
            $(#[$meta:meta])*
            $Variant:ident ( $Inner:ty ) { moe_offload: $moe:tt }
        ),+ $(,)?
    ) => {
        /// Model architecture types supported by PMetal.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        #[non_exhaustive]
        pub enum ModelArchitecture {
            $(
                $(#[$meta])*
                $Variant,
            )+
        }

        impl ModelArchitecture {
            /// Every architecture the dispatcher routes to, in exact
            /// [`pmetal_core::model_type::ARCHITECTURE_REGISTRY`] order.
            pub const ALL: [Self; pmetal_core::model_type::ARCHITECTURE_REGISTRY.len()] = [
                $( Self::$Variant, )+
            ];

            /// Declarative [`pmetal_core::model_type::ArchitectureSpec`] for this architecture.
            pub const fn spec(self) -> &'static pmetal_core::model_type::ArchitectureSpec {
                &pmetal_core::model_type::ARCHITECTURE_REGISTRY[self as usize]
            }

            /// Look up a [`ModelArchitecture`] from its canonical
            /// [`ArchitectureSpec::id`](pmetal_core::model_type::ArchitectureSpec::id).
            pub fn from_spec_id(id: &str) -> Option<Self> {
                match id {
                    $( stringify!($Variant) => Some(Self::$Variant), )+
                    _ => None,
                }
            }

            /// Whether the loader of this architecture honours
            /// [`DynamicModelLoadOptions::keep_quantized`](crate::dispatcher::DynamicModelLoadOptions::keep_quantized), keeping an MLX-quantized
            /// checkpoint's weights packed. The others unpack every quantized tensor to
            /// dense, and say so when they were asked not to.
            pub const fn keeps_quantized_packed(self) -> bool {
                self.spec().keeps_quantized_packed
            }

            /// Whether this architecture supports SSD/NVMe routed-expert offloading
            /// via [`crate::common::MoeOffloadable`].
            pub const fn supports_moe_offload(self) -> bool {
                self.spec().supports_moe_offload
            }

            /// Whether this architecture family supports vision / multimodal inputs.
            pub const fn supports_vision(self) -> bool {
                self.spec().supports_vision
            }

            /// Whether LoRA / QLoRA adapter attachment is supported on this architecture.
            pub const fn supports_lora(self) -> bool {
                self.spec().supports_lora
            }

            /// Static capability metadata declared for this architecture in the registry.
            pub const fn capabilities(self) -> pmetal_core::model_type::ArchitectureCapabilities {
                self.spec().capabilities
            }

            /// The variant's name as a bare identifier, with no spacing or branding.
            ///
            /// Distinct from `Display`, which is prose for a human ("Qwen 3.5 / 3.6").
            /// Callers compare this against a literal, so a spelling here is part of
            /// the contract rather than a label.
            pub const fn identifier(self) -> &'static str {
                self.spec().id
            }
        }

        impl std::fmt::Display for ModelArchitecture {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.spec().display_name)
            }
        }

        const _: () = {
            let mut i = 0usize;
            $(
                assert!(
                    ModelArchitecture::$Variant as usize == i,
                    "ModelArchitecture discriminant out of sync with registry index"
                );
                let spec = &pmetal_core::model_type::ARCHITECTURE_REGISTRY[i];
                assert!(
                    pmetal_core::model_type::const_str_eq(spec.id, stringify!($Variant)),
                    "ARCHITECTURE_REGISTRY id mismatch with define_dynamic_model! variant order"
                );
                assert!(
                    spec.supports_moe_offload == $moe,
                    "ARCHITECTURE_REGISTRY supports_moe_offload mismatch with define_dynamic_model!"
                );
                i += 1;
            )+
            assert!(
                i == pmetal_core::model_type::ARCHITECTURE_REGISTRY.len(),
                "define_dynamic_model! variant count mismatch with ARCHITECTURE_REGISTRY"
            );
        };

        /// A model whose architecture is dispatched at runtime.
        #[expect(
            clippy::large_enum_variant,
            reason = "one per loaded model; the size difference is irrelevant next to its weights"
        )]
        #[non_exhaustive]
        pub enum DynamicModel {
            $(
                $(#[$meta])*
                $Variant($Inner),
            )+
        }

        impl DynamicModel {
            /// The runtime architecture variant of this loaded model.
            pub fn architecture(&self) -> ModelArchitecture {
                match self {
                    $( Self::$Variant(_) => ModelArchitecture::$Variant, )+
                }
            }

            /// Access this model as a [`crate::common::MoeOffloadable`] when its
            /// architecture supports SSD/NVMe routed-expert offloading.
            pub fn as_moe_offloadable(&self) -> Option<&dyn crate::common::MoeOffloadable> {
                match self {
                    $( Self::$Variant(m) => moe_offload_ref_arm!($moe, m), )+
                }
            }

            /// Mutably access this model as a [`crate::common::MoeOffloadable`] when
            /// its architecture supports SSD/NVMe routed-expert offloading.
            pub fn as_moe_offloadable_mut(
                &mut self,
            ) -> Option<&mut dyn crate::common::MoeOffloadable> {
                match self {
                    $( Self::$Variant(m) => moe_offload_mut_arm!($moe, m), )+
                }
            }

            /// Quantize every eligible linear projection in the model to FP8.
            pub fn quantize_fp8(&mut self) -> Result<(), Exception> {
                match self {
                    $( Self::$Variant(m) => crate::fp8_utils::quantize_model_linears(m), )+
                }
            }

            /// Materialise every parameter on the compute device.
            pub fn eval(&self) -> Result<(), Exception> {
                if let Self::Inkling2(m) = self {
                    return m.eval();
                }
                match self {
                    $( Self::$Variant(m) => eval_module_parameters_batched(m), )+
                }
            }

            /// Every parameter a gradient can move, a MoE router's included: what a
            /// full fine-tune trains. Buffers (a router's load-balancing bias) are
            /// absent, as they are from [`trainable_parameters`], which also leaves
            /// out the routers.
            ///
            /// [`trainable_parameters`]: ModuleParameters::trainable_parameters
            pub fn trainable_parameters_with_routers(
                &self,
            ) -> pmetal_runtime::compat::module::ModuleParamRef<'_> {
                match self {
                    $( Self::$Variant(m) => m.trainable_parameters(), )+
                }
            }
        }

        /// Walk every projection in whichever architecture is loaded.
        ///
        /// This is what lets `pmetal-lora` attach adapters to a model it did not build
        /// and does not have the concrete type of.
        impl pmetal_runtime::compat::VisitLinears for DynamicModel {
            fn visit_linears_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::Linear),
            ) {
                match self {
                    $( Self::$Variant(m) => m.visit_linears_mut(prefix, f), )+
                }
            }

            fn visit_embeddings_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn FnMut(&str, &mut pmetal_runtime::compat::Embedding),
            ) {
                match self {
                    $( Self::$Variant(m) => m.visit_embeddings_mut(prefix, f), )+
                }
            }

            fn visit_experts_mut(
                &mut self,
                prefix: &str,
                top_k: usize,
                f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
            ) {
                match self {
                    $( Self::$Variant(m) => m.visit_experts_mut(prefix, top_k, f), )+
                }
            }
        }

        impl ModuleParameters for DynamicModel {
            fn parameters(&self) -> pmetal_runtime::compat::module::ModuleParamRef<'_> {
                match self {
                    $( Self::$Variant(m) => m.parameters(), )+
                }
            }

            /// Everything an optimizer may move, which is every parameter but a MoE
            /// router's: its argmax picks which computation runs, and a gradient step
            /// (or weight decay) on it reroutes tokens the experts were never tuned
            /// for. Buffers and parameter-free layers are absent from the tree already.
            fn trainable_parameters(&self) -> pmetal_runtime::compat::module::ModuleParamRef<'_> {
                let mut tree = self.trainable_parameters_with_routers();
                drop_routers(&mut tree, "");
                tree
            }

            fn parameters_mut(&mut self) -> pmetal_runtime::compat::module::ModuleParamMut<'_> {
                match self {
                    $( Self::$Variant(m) => m.parameters_mut(), )+
                }
            }

            fn num_parameters(&self) -> usize {
                match self {
                    $( Self::$Variant(m) => m.num_parameters(), )+
                }
            }

            fn freeze_parameters(&mut self, recurse: bool) {
                match self {
                    $( Self::$Variant(m) => m.freeze_parameters(recurse), )+
                }
            }

            fn unfreeze_parameters(&mut self, recurse: bool) {
                match self {
                    $( Self::$Variant(m) => m.unfreeze_parameters(recurse), )+
                }
            }

            fn all_frozen(&self) -> Option<bool> {
                match self {
                    $( Self::$Variant(m) => m.all_frozen(), )+
                }
            }

            fn any_frozen(&self) -> Option<bool> {
                match self {
                    $( Self::$Variant(m) => m.any_frozen(), )+
                }
            }
        }
    };
}

define_dynamic_model! {
    Llama(LlamaForCausalLM) { moe_offload: false },
    Llama4(Llama4ForCausalLM) { moe_offload: true },
    Qwen2(Qwen2ForCausalLM) { moe_offload: false },
    Qwen3(Qwen3ForCausalLM) { moe_offload: false },
    Qwen3MoE(Qwen3MoE) { moe_offload: true },
    Mixtral(MixtralForCausalLM) { moe_offload: true },
    Olmoe(OlmoeForCausalLM) { moe_offload: true },
    Glm4Moe(Glm4MoeForCausalLM) { moe_offload: true },
    Gemma(GemmaForCausalLM) { moe_offload: false },
    Mistral(MistralForCausalLM) { moe_offload: false },
    Phi(PhiForCausalLM) { moe_offload: false },
    Phi4(PhiForCausalLM) { moe_offload: false },
    DeepSeek(DeepSeek) { moe_offload: true },
    Cohere(CohereForCausalLM) { moe_offload: false },
    Granite(GraniteForCausalLM) { moe_offload: true },
    NemotronH(NemotronHForCausalLM) { moe_offload: true },
    Qwen3Next(Qwen3NextForCausalLM) { moe_offload: true },
    GptOss(GptOssForCausalLM) { moe_offload: false },
    Gemma4(Gemma4ForCausalLM) { moe_offload: true },
    /// BERT / RoBERTa / DistilBERT encoder-only model.
    Bert(EncoderModel) { moe_offload: false },
    /// DiffusionGemma block-autoregressive discrete-diffusion encoder–decoder LM.
    DiffusionGemma(DiffusionGemmaForBlockDiffusion) { moe_offload: false },
    /// Mllama (Llama 3.2 Vision) — tiled vision tower + cross-attending text decoder.
    Mllama(MllamaForConditionalGeneration) { moe_offload: false },
    /// Qwen4-Exp (Qwen3.8-Flash-Next): hybrid GDN / indexed attention with
    /// hyper-connections and PLE n-gram embeddings. Text tower.
    Qwen4Exp(Qwen4ExpForCausalLM) { moe_offload: true },
    /// Thinking Machines Inkling 2 / Inkling 2 Loop (`inkling2`, `inkling2_loop`).
    Inkling2(Inkling2ForCausalLM) { moe_offload: true },
    /// Muse Glimmer text tower.
    MuseGlimmer(MuseGlimmerForCausalLM) { moe_offload: false },
    /// Nanbeige looped GQA decoder (`nanbeige`).
    Nanbeige(NanbeigeForCausalLM) { moe_offload: false },
    /// Liquid AI LFM3 hybrid short-convolution and sliding/full attention (`lfm3`).
    Lfm3(Lfm3ForCausalLM) { moe_offload: false },
    /// OpenBMB MiniCPM5-MoE gated-attention sparse MoE decoder (`minicpm5_moe`).
    MiniCpm5MoE(MiniCpm5MoeForCausalLM) { moe_offload: true },
    /// Dense LFM2 and LFM2.5 share the conv/GQA stack without routers.
    Lfm2(Lfm2MoeForCausalLM) { moe_offload: false },
    /// Liquid AI LFM2-MoE / LFM2.5-24B-A2B hybrid conv/attention + sparse MoE (`lfm2_moe`).
    Lfm2Moe(Lfm2MoeForCausalLM) { moe_offload: true },
    /// Flint 40B-A2.5B sparse MoE + GQA decoder (`flint`).
    Flint(FlintForCausalLM) { moe_offload: true },
    /// MiniMax-M3 / M3.1-Flash hybrid lightning/GQA attention + MoE + QK-norm (`minimax_m3`).
    MiniMaxM3(MiniMaxM3ForCausalLM) { moe_offload: true },
    /// StepFun Step-5-Preview GQA + sparse MoE + optional sliding window (`step5`).
    Step5(Step5ForCausalLM) { moe_offload: true },
    /// DeepSeek-V4 / V4.1 Flash with mHC, Engram, sparse MLA / shared-KV MQA, and MoE.
    DeepSeekV4(DeepSeekV4ForCausalLM) { moe_offload: true },
    /// Kimi-Linear / Kimi-K3 / K3.1 hybrid KDA + MLA + MoE with optional BlockAttnRes and MoonViT.
    KimiLinear(KimiLinearForCausalLM) { moe_offload: true },
    /// Mistral 4 / Mistral Large 4 (MLA + DSA sparse indexer or GQA + MoE + optional Pixtral).
    Mistral4(Mistral4ForCausalLM) { moe_offload: true },
}

impl std::fmt::Debug for DynamicModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DynamicModel::{}", self.architecture().identifier())
    }
}

/// Remove the router parameters from a parameter tree, in place.
fn drop_routers(tree: &mut pmetal_runtime::compat::module::ModuleParamRef<'_>, prefix: &str) {
    use pmetal_runtime::compat::{NestedValue, child_path};
    tree.retain(|name, value| {
        let path = child_path(prefix, name);
        if crate::moe_routing::is_router_path(&path) {
            return false;
        }
        if let NestedValue::Map(inner) = value {
            drop_routers(inner, &path);
        }
        true
    });
}

impl Module<Array> for DynamicModel {
    type Error = Exception;
    type Output = Array;

    fn forward(&mut self, input: Array) -> Result<Self::Output, Self::Error> {
        self.forward(&input, None)
    }

    fn training_mode(&mut self, mode: bool) {
        self.visit_linears_mut("", &mut |_, linear| linear.set_adapter_training(mode));
        self.visit_experts_mut("", 1, &mut |_, _, expert| {
            if let Some(adapter) = expert.adapter.as_mut() {
                adapter.training = mode;
            }
        });
    }
}
