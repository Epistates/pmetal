//! A layer's routed experts, stacked: the `switch_mlp` of an MLX checkpoint.
//!
//! DeepSeek and Qwen3-MoE route a token to its top-k experts and run each as a
//! SwiGLU MLP. The experts are held as three weights stacked over a leading
//! expert axis, `[experts, out, in]`, which is how an MLX conversion stores
//! them (`mlp.switch_mlp.{gate,up,down}_proj.weight`). A checkpoint that names
//! an expert per key, or fuses gate and up, is brought to this layout at load
//! by [`crate::loader::experts::stack_experts`].
//!
//! Stacked, not a `Linear` per expert, so a layer holds three arrays whatever
//! the expert count, the gather matmuls read them as they are (a transposed
//! view, no copy), and nothing is kept twice. Plain weights, not `Linear`s:
//! the experts are read through the gather kernels, so an adapter has to be
//! applied by them too. A stacked projection carries its own per-expert
//! low-rank adapter ([`pmetal_runtime::nn::moe::ExpertLora`]), and the gather
//! kernels add it beside the weight.

use std::path::Path;
use std::sync::Arc;

use pmetal_runtime::activation_stats::{observe_experts_per_slot, observe_experts_per_token};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, ModuleParamMut, ModuleParamRef, ModuleParameters, NestedValue, nn,
};
use pmetal_runtime::native_moe::{self, ExpertAdapters};
use pmetal_runtime::native_weight::LayerWeight;
use pmetal_runtime::nn::moe::{ExpertLora, Linear as MoeLinear};

use crate::expert_layout::ExpertPackKind;
use crate::expert_offload::OffloadedExperts;
use crate::fp8_utils::dequantize_fp8_weight_for_compute;

/// A randomly initialised stack of `experts` projections `[out, in]`
/// (lazily: a checkpoint's weights replace the draw before anything computes
/// it).
fn init_stack(experts: i32, in_features: i32, out_features: i32) -> MoeLinear {
    let bound = (in_features as f32).sqrt().recip();
    MoeLinear::stacked(pmetal_runtime::compat::random::uniform_range(
        -bound,
        bound,
        &[experts, out_features, in_features],
        Dtype::Float32,
    ))
}

/// The projection as the gather matmuls take it: dense `[experts, in, out]`
/// (with optional STE fake-quantization during active QAT), or the packed
/// words as stored for quantized gather. When QAT is active and an unmerged
/// adapter is attached, its delta is folded before STE fake-quantization so
/// gradients flow through the adapter without applying it twice.
fn gather_weight_and_adapter(
    linear: &MoeLinear,
) -> Result<(LayerWeight, Option<&ExpertLora>), Exception> {
    if let Some(qat) = linear.qat.as_ref().filter(|q| q.enabled) {
        let base = if linear.quant.is_some() {
            linear.dense_weight()
        } else {
            dequantize_fp8_weight_for_compute(&linear.weight)?
        };
        let eff = if let Some(adapter) = linear.adapter.as_ref().filter(|a| a.enabled && !a.merged)
        {
            let dtype = base.dtype_raw();
            base.add(&adapter.delta().as_dtype(dtype))
        } else {
            base
        };
        let w_q_t = if eff.ndim() == 3 {
            let [e, o, i] = [eff.dim(0), eff.dim(1), eff.dim(2)];
            qat.scheme
                .fake_quant_ste(&eff.reshape(&[e * o, i]))
                .reshape(&[e, o, i])
                .swap_axes(-1, -2)
        } else {
            qat.scheme.fake_quant_ste(&eff).swap_axes(-1, -2)
        };
        return Ok((LayerWeight::Dense(w_q_t), None));
    }
    if let Some(packed) = linear.packed_weight() {
        return Ok((packed, linear.adapter.as_ref()));
    }
    Ok((
        LayerWeight::Dense(dequantize_fp8_weight_for_compute(&linear.weight)?.swap_axes(-1, -2)),
        linear.adapter.as_ref(),
    ))
}

/// The named stacked projections of a block, as a parameter tree: each one's
/// weight (and adapter) under its own name.
fn named_parameters<'a>(
    projections: &[(&'static str, &'a MoeLinear)],
    trainable: bool,
) -> ModuleParamRef<'a> {
    let mut out = ModuleParamRef::new();
    for (name, linear) in projections {
        let tree = if trainable {
            linear.trainable_parameters()
        } else {
            linear.parameters()
        };
        if !tree.is_empty() {
            out.insert((*name).into(), NestedValue::Map(tree));
        }
    }
    out
}

fn named_parameters_mut<'a>(
    projections: Vec<(&'static str, &'a mut MoeLinear)>,
) -> ModuleParamMut<'a> {
    let mut out = ModuleParamMut::new();
    for (name, linear) in projections {
        out.insert(name.into(), NestedValue::Map(linear.parameters_mut()));
    }
    out
}

/// The routed experts of one MoE layer, each projection a weight
/// `[experts, out, in]`.
#[derive(Debug, Clone)]
pub struct SwitchMlp {
    /// `[experts, moe_intermediate, hidden]`.
    pub gate_proj: MoeLinear,
    /// `[experts, moe_intermediate, hidden]`.
    pub up_proj: MoeLinear,
    /// `[experts, hidden, moe_intermediate]`.
    pub down_proj: MoeLinear,
    /// How many experts a token is routed to: what sizes a per-expert adapter
    /// (the rank a token sees is the per-expert rank times this).
    pub top_k: usize,
    /// Resident expert weights were skipped (`prefer_expert_offload`) and await
    /// `attach_offload`.
    placeholder: bool,
    /// Attached SSD/NVMe offloaded expert reader (`(layer_idx, reader)`).
    offloaded: Option<(usize, Arc<OffloadedExperts>)>,
}

impl ModuleParameters for SwitchMlp {
    fn num_parameters(&self) -> usize {
        self.gate_proj.num_parameters()
            + self.up_proj.num_parameters()
            + self.down_proj.num_parameters()
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        named_parameters(
            &[
                ("gate_proj", &self.gate_proj),
                ("up_proj", &self.up_proj),
                ("down_proj", &self.down_proj),
            ],
            false,
        )
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        named_parameters(
            &[
                ("gate_proj", &self.gate_proj),
                ("up_proj", &self.up_proj),
                ("down_proj", &self.down_proj),
            ],
            true,
        )
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        named_parameters_mut(vec![
            ("gate_proj", &mut self.gate_proj),
            ("up_proj", &mut self.up_proj),
            ("down_proj", &mut self.down_proj),
        ])
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        self.gate_proj.freeze_parameters(recursive);
        self.up_proj.freeze_parameters(recursive);
        self.down_proj.freeze_parameters(recursive);
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        self.gate_proj.unfreeze_parameters(recursive);
        self.up_proj.unfreeze_parameters(recursive);
        self.down_proj.unfreeze_parameters(recursive);
    }

    fn all_frozen(&self) -> Option<bool> {
        use pmetal_runtime::compat::combine_all_frozen;
        let acc = combine_all_frozen(self.gate_proj.all_frozen(), self.up_proj.all_frozen());
        combine_all_frozen(acc, self.down_proj.all_frozen())
    }

    fn any_frozen(&self) -> Option<bool> {
        use pmetal_runtime::compat::combine_any_frozen;
        let acc = combine_any_frozen(self.gate_proj.any_frozen(), self.up_proj.any_frozen());
        combine_any_frozen(acc, self.down_proj.any_frozen())
    }
}

impl pmetal_runtime::compat::VisitLinears for SwitchMlp {
    fn visit_linears_mut(&mut self, _prefix: &str, _f: &mut dyn FnMut(&str, &mut nn::Linear)) {}

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        _top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut MoeLinear),
    ) {
        use pmetal_runtime::compat::child_path;
        let top_k = self.top_k;
        f(&child_path(prefix, "gate_proj"), top_k, &mut self.gate_proj);
        f(&child_path(prefix, "up_proj"), top_k, &mut self.up_proj);
        f(&child_path(prefix, "down_proj"), top_k, &mut self.down_proj);
    }
}

impl SwitchMlp {
    /// Randomly initialised experts (lazily: a checkpoint's weights replace
    /// the draw before anything computes it), `top_k` of which a token is
    /// routed to.
    pub fn new(num_experts: i32, hidden_size: i32, intermediate_size: i32, top_k: usize) -> Self {
        Self {
            gate_proj: init_stack(num_experts, hidden_size, intermediate_size),
            up_proj: init_stack(num_experts, hidden_size, intermediate_size),
            down_proj: init_stack(num_experts, intermediate_size, hidden_size),
            top_k,
            placeholder: false,
            offloaded: None,
        }
    }

    /// Minimal `[1, 1, 1]` placeholder experts when `prefer_expert_offload`
    /// skips resident routed experts at load time.
    pub fn new_placeholder(top_k: usize) -> Self {
        let tiny = || MoeLinear::stacked(Array::zeros_f32(&[1, 1, 1]));
        Self {
            gate_proj: tiny(),
            up_proj: tiny(),
            down_proj: tiny(),
            top_k,
            placeholder: true,
            offloaded: None,
        }
    }

    /// Attach an SSD/NVMe expert reader for `layer_idx` and free resident arrays.
    pub fn attach_offload(&mut self, layer_idx: usize, experts: Arc<OffloadedExperts>) {
        self.offloaded = Some((layer_idx, experts));
        self.placeholder = false;
        for proj in [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj] {
            proj.weight = Array::zeros_f32(&[1, 1, 1]);
            proj.quant = None;
        }
    }

    /// Whether routed experts are served from SSD/NVMe offload.
    pub fn is_offloaded(&self) -> bool {
        self.offloaded.is_some()
    }

    /// Whether routed experts are placeholders awaiting `attach_offload`.
    pub fn is_placeholder(&self) -> bool {
        self.placeholder && self.offloaded.is_none()
    }

    /// The attached SSD/NVMe expert reader, if offloaded.
    pub fn offloaded_experts(&self) -> Option<&Arc<OffloadedExperts>> {
        self.offloaded.as_ref().map(|(_, e)| e)
    }

    /// Layer index passed to `OffloadedExperts::routed` when offloaded.
    pub fn offload_layer_index(&self) -> Option<usize> {
        self.offloaded.as_ref().map(|(idx, _)| *idx)
    }

    /// How many experts the layer holds.
    pub fn num_experts(&self) -> i32 {
        match &self.offloaded {
            Some((_, ex)) => ex.layout().num_experts as i32,
            None => self.gate_proj.weight.dim(0),
        }
    }

    /// `Σ_k scores[s, k] · down(silu(gate(x_s)) · up(x_s))` over each row's
    /// experts `inds[s, k]`: `x_flat` is `[S, hidden]`, `inds` and `scores`
    /// `[S, top_k]` (`scores` in the dtype of `x_flat`), the result `[S, hidden]`.
    ///
    /// Through grouped gather matmuls, the shared
    /// [`native_moe::switch_glu`] the native engines run too, with each
    /// projection's per-expert adapter added where one is attached.
    pub fn forward(
        &self,
        x_flat: &Array,
        inds: &Array,
        scores: &Array,
    ) -> Result<Array, Exception> {
        if let Some((layer_idx, ref experts)) = self.offloaded {
            let (routed, _) = experts.routed(layer_idx, x_flat, inds, scores)?;
            return Ok(routed);
        }
        let (gate_w, gate_lora) = gather_weight_and_adapter(&self.gate_proj)?;
        let (up_w, up_lora) = gather_weight_and_adapter(&self.up_proj)?;
        let (down_w, down_lora) = gather_weight_and_adapter(&self.down_proj)?;
        let adapters = ExpertAdapters {
            gate: gate_lora,
            up: up_lora,
            down: down_lora,
        };
        // Calibration: gate and up read the layer's input; down reads what
        // each (token, expert) pair's activation made.
        observe_experts_per_token(&self.gate_proj.weight, x_flat, inds);
        observe_experts_per_token(&self.up_proj.weight, x_flat, inds);
        Ok(native_moe::switch_glu_adapted(
            x_flat,
            &gate_w,
            &up_w,
            &down_w,
            adapters,
            inds,
            scores,
            |gate, up, expert_ids| {
                let activated = nn::silu(gate).multiply(up);
                observe_experts_per_slot(&self.down_proj.weight, &activated, expert_ids);
                activated
            },
        ))
    }
}

/// The routed experts of a layer whose experts have no gate: an up projection,
/// an activation and a down projection, as Nemotron-H's squared-ReLU experts
/// are. Stacked like [`SwitchMlp`], under the names an MLX conversion gives
/// them (`switch_mlp.fc1`, `switch_mlp.fc2`).
#[derive(Debug, Clone)]
pub struct PlainSwitchMlp {
    /// The up projection, `[experts, intermediate, in]`.
    pub fc1: MoeLinear,
    /// The down projection, `[experts, in, intermediate]`.
    pub fc2: MoeLinear,
    /// How many experts a token is routed to; see [`SwitchMlp::top_k`].
    pub top_k: usize,
    placeholder: bool,
    offloaded: Option<(usize, Arc<OffloadedExperts>)>,
}

impl ModuleParameters for PlainSwitchMlp {
    fn num_parameters(&self) -> usize {
        self.fc1.num_parameters() + self.fc2.num_parameters()
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        named_parameters(&[("fc1", &self.fc1), ("fc2", &self.fc2)], false)
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        named_parameters(&[("fc1", &self.fc1), ("fc2", &self.fc2)], true)
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        named_parameters_mut(vec![("fc1", &mut self.fc1), ("fc2", &mut self.fc2)])
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        self.fc1.freeze_parameters(recursive);
        self.fc2.freeze_parameters(recursive);
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        self.fc1.unfreeze_parameters(recursive);
        self.fc2.unfreeze_parameters(recursive);
    }

    fn all_frozen(&self) -> Option<bool> {
        pmetal_runtime::compat::combine_all_frozen(self.fc1.all_frozen(), self.fc2.all_frozen())
    }

    fn any_frozen(&self) -> Option<bool> {
        pmetal_runtime::compat::combine_any_frozen(self.fc1.any_frozen(), self.fc2.any_frozen())
    }
}

impl pmetal_runtime::compat::VisitLinears for PlainSwitchMlp {
    fn visit_linears_mut(&mut self, _prefix: &str, _f: &mut dyn FnMut(&str, &mut nn::Linear)) {}

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        _top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut MoeLinear),
    ) {
        use pmetal_runtime::compat::child_path;
        let top_k = self.top_k;
        f(&child_path(prefix, "fc1"), top_k, &mut self.fc1);
        f(&child_path(prefix, "fc2"), top_k, &mut self.fc2);
    }
}

impl PlainSwitchMlp {
    /// Randomly initialised experts (lazily: a checkpoint's weights replace
    /// the draw before anything computes it).
    pub fn new(num_experts: i32, in_features: i32, intermediate_size: i32, top_k: usize) -> Self {
        Self {
            fc1: init_stack(num_experts, in_features, intermediate_size),
            fc2: init_stack(num_experts, intermediate_size, in_features),
            top_k,
            placeholder: false,
            offloaded: None,
        }
    }

    /// Minimal `[1, 1, 1]` placeholder experts when `prefer_expert_offload`
    /// skips resident routed experts at load time.
    pub fn new_placeholder(top_k: usize) -> Self {
        let tiny = || MoeLinear::stacked(Array::zeros_f32(&[1, 1, 1]));
        Self {
            fc1: tiny(),
            fc2: tiny(),
            top_k,
            placeholder: true,
            offloaded: None,
        }
    }

    /// Attach an SSD/NVMe expert reader for `layer_idx` and free resident arrays.
    pub fn attach_offload(&mut self, layer_idx: usize, experts: Arc<OffloadedExperts>) {
        self.offloaded = Some((layer_idx, experts));
        self.placeholder = false;
        for proj in [&mut self.fc1, &mut self.fc2] {
            proj.weight = Array::zeros_f32(&[1, 1, 1]);
            proj.quant = None;
        }
    }

    /// Whether routed experts are served from SSD/NVMe offload.
    pub fn is_offloaded(&self) -> bool {
        self.offloaded.is_some()
    }

    /// Whether routed experts are placeholders awaiting `attach_offload`.
    pub fn is_placeholder(&self) -> bool {
        self.placeholder && self.offloaded.is_none()
    }

    /// The attached SSD/NVMe expert reader, if offloaded.
    pub fn offloaded_experts(&self) -> Option<&Arc<OffloadedExperts>> {
        self.offloaded.as_ref().map(|(_, e)| e)
    }

    /// Layer index passed to `OffloadedExperts::routed` when offloaded.
    pub fn offload_layer_index(&self) -> Option<usize> {
        self.offloaded.as_ref().map(|(idx, _)| *idx)
    }

    /// How many experts the layer holds.
    pub fn num_experts(&self) -> i32 {
        match &self.offloaded {
            Some((_, ex)) => ex.layout().num_experts as i32,
            None => self.fc1.weight.dim(0),
        }
    }

    /// `Σ_k scores[s, k] · fc2(act(fc1(x_s)))` over each row's experts
    /// `inds[s, k]`: `x_flat` is `[S, in]`, `inds` and `scores` `[S, top_k]`
    /// (`scores` in the dtype of `x_flat`), the result `[S, in]`.
    pub fn forward(
        &self,
        x_flat: &Array,
        inds: &Array,
        scores: &Array,
        activation: impl Fn(&Array) -> Array,
    ) -> Result<Array, Exception> {
        if let Some((layer_idx, ref experts)) = self.offloaded {
            let (routed, _) =
                experts.routed_plain_with(layer_idx, x_flat, inds, scores, activation)?;
            return Ok(routed);
        }
        let (fc1_w, fc1_lora) = gather_weight_and_adapter(&self.fc1)?;
        let (fc2_w, fc2_lora) = gather_weight_and_adapter(&self.fc2)?;
        let adapters = ExpertAdapters {
            gate: fc1_lora,
            up: None,
            down: fc2_lora,
        };
        observe_experts_per_token(&self.fc1.weight, x_flat, inds);
        Ok(native_moe::switch_mlp_adapted(
            x_flat,
            &fc1_w,
            &fc2_w,
            adapters,
            inds,
            scores,
            |projected, expert_ids| {
                let activated = activation(projected);
                observe_experts_per_slot(&self.fc2.weight, &activated, expert_ids);
                activated
            },
        ))
    }
}

/// Shared offload attachment helper for models storing routed experts in
/// [`SwitchMlp`].
pub(crate) fn attach_switch_mlp_offload<'a>(
    experts_dir: &Path,
    slab_bytes: Option<usize>,
    expected_num_experts: usize,
    blocks: impl IntoIterator<Item = (usize, &'a mut SwitchMlp)>,
) -> Result<(), Exception> {
    let mut opts = crate::expert_offload::ExpertOffloadOptions::default();
    if let Some(bytes) = slab_bytes {
        opts.slab_bytes = bytes;
    }
    attach_switch_mlp_offload_with_options(experts_dir, opts, expected_num_experts, blocks)
}

/// Shared offload attachment helper for models storing routed experts in
/// [`SwitchMlp`], with explicit slab and LRU cache options.
pub(crate) fn attach_switch_mlp_offload_with_options<'a>(
    experts_dir: &Path,
    options: crate::expert_offload::ExpertOffloadOptions,
    expected_num_experts: usize,
    blocks: impl IntoIterator<Item = (usize, &'a mut SwitchMlp)>,
) -> Result<(), Exception> {
    let blocks: Vec<(usize, &mut SwitchMlp)> = blocks.into_iter().collect();
    if blocks.is_empty() {
        return Err(Exception::custom("no MoE layers found to offload"));
    }
    let experts = OffloadedExperts::open_shared_with_options(experts_dir, options)?;
    let layers = blocks.len();
    for (layer_idx, switch_mlp) in blocks {
        experts.validate_layer(
            layer_idx,
            expected_num_experts,
            ExpertPackKind::Gated,
            experts_dir,
        )?;
        switch_mlp.attach_offload(layer_idx, experts.clone());
    }
    tracing::info!(
        moe_layers = layers,
        expert_size_mb = experts.layout().expert_size as f64 / 1e6,
        dir = %experts_dir.display(),
        "SSD expert offloading enabled (SwitchMlp)"
    );
    Ok(())
}

/// Shared offload attachment helper for models storing routed experts in
/// [`PlainSwitchMlp`].
pub(crate) fn attach_plain_switch_mlp_offload<'a>(
    experts_dir: &Path,
    slab_bytes: Option<usize>,
    expected_num_experts: usize,
    blocks: impl IntoIterator<Item = (usize, &'a mut PlainSwitchMlp)>,
) -> Result<(), Exception> {
    let mut opts = crate::expert_offload::ExpertOffloadOptions::default();
    if let Some(bytes) = slab_bytes {
        opts.slab_bytes = bytes;
    }
    attach_plain_switch_mlp_offload_with_options(experts_dir, opts, expected_num_experts, blocks)
}

/// Shared offload attachment helper for models storing routed experts in
/// [`PlainSwitchMlp`], with explicit slab and LRU cache options.
pub(crate) fn attach_plain_switch_mlp_offload_with_options<'a>(
    experts_dir: &Path,
    options: crate::expert_offload::ExpertOffloadOptions,
    expected_num_experts: usize,
    blocks: impl IntoIterator<Item = (usize, &'a mut PlainSwitchMlp)>,
) -> Result<(), Exception> {
    let blocks: Vec<(usize, &mut PlainSwitchMlp)> = blocks.into_iter().collect();
    if blocks.is_empty() {
        return Err(Exception::custom("no MoE layers found to offload"));
    }
    let experts = OffloadedExperts::open_shared_with_options(experts_dir, options)?;
    let layers = blocks.len();
    for (layer_idx, switch_mlp) in blocks {
        experts.validate_layer(
            layer_idx,
            expected_num_experts,
            ExpertPackKind::Plain,
            experts_dir,
        )?;
        switch_mlp.attach_offload(layer_idx, experts.clone());
    }
    tracing::info!(
        moe_layers = layers,
        expert_size_mb = experts.layout().expert_size as f64 / 1e6,
        dir = %experts_dir.display(),
        "SSD expert offloading enabled (PlainSwitchMlp)"
    );
    Ok(())
}

#[cfg(test)]
mod calibration_tests {
    use super::*;
    use pmetal_runtime::activation_stats::{ChannelStats, Collector};

    const EXPERTS: usize = 4;
    const HIDDEN: usize = 6;
    const INTER: usize = 8;

    fn host(a: &Array) -> Vec<f32> {
        let n = a.size();
        let mut a = a.as_dtype(Dtype::Float32.as_i32());
        a.to_f32_vec(n).expect("read array")
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// `y[o] = sum_i w[e][o][i] * x[i]` for the stacked weight `w [E, out, in]`.
    fn project(w: &[f32], e: usize, out: usize, inp: usize, x: &[f32]) -> Vec<f32> {
        (0..out)
            .map(|o| {
                (0..inp)
                    .map(|i| w[(e * out + o) * inp + i] * x[i])
                    .sum::<f32>()
            })
            .collect()
    }

    /// Runs the layer over `tokens` rows routed as `routes` says and checks that
    /// the statistics are what the routed tokens give, worked out on the host
    /// from the layer's own weights.
    fn check(tokens: usize, routes: impl Fn(usize) -> [i32; 2]) {
        let mlp = SwitchMlp::new(EXPERTS as i32, HIDDEN as i32, INTER as i32, 2);
        let x: Vec<f32> = (0..tokens * HIDDEN)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) / 4.0)
            .collect();
        let ids: Vec<i32> = (0..tokens).flat_map(&routes).collect();
        let x_arr = Array::from_f32_slice(&x, &[tokens as i32, HIDDEN as i32]);
        let ids_arr = Array::from_slice(&ids, &[tokens as i32, 2]);
        let scores = Array::from_f32_slice(&vec![0.5; tokens * 2], &[tokens as i32, 2]);

        let collector = Collector::install([
            ("gate".to_string(), &mlp.gate_proj.weight),
            ("up".to_string(), &mlp.up_proj.weight),
            ("down".to_string(), &mlp.down_proj.weight),
        ])
        .unwrap();
        let y = mlp.forward(&x_arr, &ids_arr, &scores).expect("forward");
        assert_eq!(y.shape(), &[tokens as i32, HIDDEN as i32]);
        let stats: Vec<ChannelStats> = collector.finish();
        let by = |n: &str| {
            stats
                .iter()
                .find(|s| s.name == n)
                .unwrap_or_else(|| panic!("{n}"))
        };

        let (wg, wu) = (host(&mlp.gate_proj.weight), host(&mlp.up_proj.weight));
        let mut gate_sums = vec![0.0f32; EXPERTS * HIDDEN];
        let mut down_sums = vec![0.0f32; EXPERTS * INTER];
        let mut counts = vec![0.0f64; EXPERTS];
        for t in 0..tokens {
            let row = &x[t * HIDDEN..(t + 1) * HIDDEN];
            for e in routes(t) {
                let e = e as usize;
                counts[e] += 1.0;
                for j in 0..HIDDEN {
                    gate_sums[e * HIDDEN + j] += row[j] * row[j];
                }
                let gate = project(&wg, e, INTER, HIDDEN, row);
                let up = project(&wu, e, INTER, HIDDEN, row);
                for i in 0..INTER {
                    let h = silu(gate[i]) * up[i];
                    down_sums[e * INTER + i] += h * h;
                }
            }
        }

        for name in ["gate", "up"] {
            let s = by(name);
            assert_eq!(
                (s.experts, s.in_features),
                (Some(EXPERTS), HIDDEN),
                "{name}"
            );
            assert_eq!(s.counts, counts, "{name} counts");
            for (j, (g, w)) in s.sum_sq.iter().zip(&gate_sums).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * w.abs().max(1e-2),
                    "{name}[{j}]: {g} vs {w}"
                );
            }
        }
        let s = by("down");
        assert_eq!((s.experts, s.in_features), (Some(EXPERTS), INTER));
        assert_eq!(s.counts, counts, "down counts");
        for (j, (g, w)) in s.sum_sq.iter().zip(&down_sums).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * w.abs().max(1e-2),
                "down[{j}]: {g} vs {w}"
            );
        }
    }

    /// In router order: a handful of tokens, one gather matmul per slot.
    #[test]
    fn routed_experts_are_measured_in_router_order() {
        // Expert 3 is never picked, and the others are picked by two tokens each.
        check(3, |t| [[0, 2], [2, 1], [0, 1]][t]);
    }

    /// Grouped by expert, as a prefill runs: from 64 (token, expert) pairs up.
    #[test]
    fn routed_experts_are_measured_when_the_pairs_are_grouped() {
        check(40, |t| [(t % 3) as i32, (t % 3) as i32 + 1]);
    }

    #[test]
    fn switch_mlp_qat_flows_ste_gradients_into_expert_lora() {
        use pmetal_runtime::compat::{Int4SymmetricScheme, nn, random};
        use std::sync::Arc;

        random::seed(11);
        let mut mlp = SwitchMlp::new(4, 32, 64, 2);
        mlp.gate_proj.attach_lora(4, 8.0, false).expect("gate lora");
        mlp.up_proj.attach_lora(4, 8.0, false).expect("up lora");
        mlp.down_proj.attach_lora(4, 8.0, false).expect("down lora");

        let x = random::normal(&[3, 32], Dtype::Float32);
        let inds = Array::from_slice(&[0i32, 2, 1, 3, 0, 1], &[3, 2]);
        let scores = Array::from_f32_slice(&[0.6f32, 0.4, 0.5, 0.5, 0.7, 0.3], &[3, 2]);

        let baseline = mlp.forward(&x, &inds, &scores).expect("baseline");
        baseline.eval();

        let scheme: Arc<dyn pmetal_runtime::compat::QuantScheme> =
            Arc::new(Int4SymmetricScheme { group_size: 32 });
        mlp.gate_proj.attach_qat(Arc::clone(&scheme), true);
        mlp.up_proj.attach_qat(Arc::clone(&scheme), true);
        mlp.down_proj.attach_qat(scheme, true);

        let qat_out = mlp.forward(&x, &inds, &scores).expect("qat forward");
        qat_out.eval();
        let diff = qat_out.subtract(&baseline).abs().max(None).item_f32();
        assert!(diff > 1e-5, "QAT must perturb SwitchMlp output: {diff}");

        let mut vg = nn::value_and_grad(
            |m: &mut SwitchMlp, (inp, idxs, w): (&Array, &Array, &Array)| {
                let y = m.forward(inp, idxs, w)?;
                Ok(y.square().mean(None))
            },
        );
        let (loss, grads) =
            vg(&mut mlp, (&x, &inds, &scores)).expect("SwitchMlp QAT value_and_grad");
        loss.eval();
        assert!(loss.item_f32().is_finite());

        let mut nonzero_b = 0usize;
        for (name, g) in &grads {
            g.eval();
            let norm = g.square().sum(None).item_f32().sqrt();
            assert!(norm.is_finite(), "non-finite grad on {name}");
            if name.ends_with(".lora_b") && norm > 1e-6 {
                nonzero_b += 1;
            }
        }
        pmetal_runtime::check_unobserved_error().unwrap();
        assert_eq!(nonzero_b, 3, "all 3 ExpertLora lora_b should receive grads");
    }
}
