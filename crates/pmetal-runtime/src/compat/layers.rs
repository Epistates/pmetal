use super::{
    Array, Exception, LoraAdapter, ModuleParamMut, ModuleParamRef, ModuleParameters, NestedValue,
    Param, Parameter, QatState, QuantScheme, ops, random,
};
use crate::QuantizedMode;
use crate::native_weight::QuantParams;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

pub(super) fn fp8_weight_for_compute(weight: &Array) -> Array {
    if weight.dtype() == super::Dtype::Uint8 {
        ops::from_fp8(weight, super::Dtype::Bfloat16).expect("failed to dequantize FP8 weight")
    } else {
        weight.clone()
    }
}

pub(super) fn linear_forward_array(x: &Array, weight: &Array, bias: Option<&Array>) -> Array {
    let weight = fp8_weight_for_compute(weight);
    let x = if weight.dtype() == super::Dtype::Bfloat16 && x.dtype() != super::Dtype::Bfloat16 {
        x.as_dtype(super::Dtype::Bfloat16.as_i32())
    } else {
        x.clone()
    };

    let output = x.matmul(&weight.t());
    if let Some(bias) = bias {
        output.add(bias)
    } else {
        output
    }
}

// ── Linear ────────────────────────────────────────────────────────────────

/// How a [`Linear`]'s weight is packed for MLX's quantized matmul: the packed
/// `uint32` weight sits in `weight` as usual, `[out, in·bits/32]`, and its
/// scales (and, for affine quantization, biases) beside it. This is
/// `mlx.nn.QuantizedLinear`'s layout, and the parameter tree names them the
/// same way (`scales`, `biases`).
#[derive(Debug, Clone)]
pub struct LinearQuant {
    pub scales: Array,
    pub biases: Option<Array>,
    pub params: QuantParams,
    /// The weight's dtype before packing, which the layer keeps computing
    /// in. The floating-point modes' scales are `uint8` (E8M0, E4M3), so
    /// they can't stand in for it the way affine scales do.
    pub dtype: super::Dtype,
    /// NVFP4's per-tensor FP32 scale, which the product is multiplied by.
    /// See [`Linear::quantize`].
    pub tensor_scale: Option<Array>,
    /// Set for a codebook format such as NF4, where `weight` holds 4-bit
    /// indices into a table rather than affine levels. See
    /// [`Linear::quantize_codebook`].
    pub codebook: Option<Codebook>,
}

impl LinearQuant {
    fn project(&self, x: &Array, weight: &Array) -> Array {
        let product = |w: &Array, scales: &Array, biases: Option<&Array>| {
            x.quantized_matmul_mode(
                w,
                scales,
                biases,
                true,
                self.params.group_size,
                self.params.bits,
                self.params.mode,
            )
        };
        // Keep independent decode requests on MLX's batch axis. A 2-D
        // weight lets MLX flatten [B, 1, K] into [B, K] and switch reduction
        // kernels as requests join. Singleton axes are broadcast views.
        if self.params.mode == QuantizedMode::Affine
            && matches!(x.shape(), [b, 1, _] if *b > 1)
            && !crate::nn::training::is_training()
        {
            return product(
                &weight.expand_dims(0),
                &self.scales.expand_dims(0),
                self.biases.as_ref().map(|b| b.expand_dims(0)).as_ref(),
            );
        }
        product(weight, &self.scales, self.biases.as_ref())
    }
}

/// A 4-bit codebook weight format: each weight is `values[code] · absmax`
/// over its group, the scheme NF4 (Dettmers et al., 2023, §3) uses.
///
/// The codes are packed in MLX's 4-bit layout, so MLX's own dequantize, run
/// with unit scales and zero biases, unpacks them; the table lookup and the
/// absmax scale follow on the GPU. MLX has no codebook mode of its own.
///
/// [`LinearQuant::scales`] holds the per-group absmax, `[out, in / group]`,
/// unless it is itself packed (`absmax_packing`): QLoRA's double
/// quantization, here 8-bit affine over runs of 64 absmax values.
#[derive(Debug, Clone)]
pub struct Codebook {
    /// The 16 code values, in ascending order, in `[-1, 1]`. A value may
    /// repeat (E2M1 has a negative zero).
    pub values: Array,
    /// When the absmax is packed: its scales and biases, and the shape it
    /// unpacks to.
    pub absmax_packing: Option<(Array, Array)>,
}

/// Group size of the 8-bit affine packing double quantization applies to
/// the absmax values.
const ABSMAX_GROUP: i32 = 64;

/// Group size the packed codes are unpacked over, independent of the absmax
/// group: the smallest MLX's affine dequantize takes.
const CODE_GROUP: i32 = 32;

/// Pack `dense` (`[out, in]`) as indices into `codebook`, by absmax over
/// groups of `group_size`. Returns the packed codes `[out, in / 8]` and the
/// absmax `[out, in / group_size]` in f32.
fn codebook_pack(
    dense: &Array,
    codebook: &[f32],
    group_size: i32,
) -> Result<(Array, Array), Exception> {
    let (out, inp) = (dense.dim(0), dense.dim(1));
    if codebook.len() != 16 || codebook.windows(2).any(|w| w[0] > w[1]) {
        return Err(Exception::custom(
            "Linear::quantize_codebook: the codebook must hold 16 values in ascending order",
        ));
    }
    if group_size <= 0 || inp % group_size != 0 || inp % CODE_GROUP != 0 {
        return Err(Exception::custom(format!(
            "Linear::quantize_codebook: {inp} input features don't divide into groups of \
             {group_size} and words of {CODE_GROUP}"
        )));
    }
    let f32_ = super::Dtype::Float32.as_i32();
    let u32_ = super::Dtype::Uint32.as_i32();
    let groups = inp / group_size;
    let w = dense.as_dtype(f32_).reshape(&[out, groups, group_size]);
    let absmax = w
        .abs()
        .max_axis(-1, true)
        .maximum(&Array::from_f32(f32::MIN_POSITIVE));
    let normalized = w.divide(&absmax);
    // The nearest code is the number of midpoints below the value.
    let mut codes = ops::zeros(&[out, groups, group_size], super::Dtype::Uint32);
    for pair in codebook.windows(2) {
        let midpoint = Array::from_f32((pair[0] + pair[1]) / 2.0);
        codes = codes.add(&normalized.greater(&midpoint).as_dtype(u32_));
    }
    // Eight codes to a word, lowest bits first: MLX's 4-bit layout.
    let places: Vec<u32> = (0..8).map(|j| 1u32 << (4 * j)).collect();
    let packed = codes
        .reshape(&[out, inp / 8, 8])
        .multiply(&Array::from_u32_slice(&places, &[8]))
        .sum_axis(-1, false);
    Ok((packed, absmax.reshape(&[out, groups])))
}

/// Prepare `(absmax, table)` in `dtype` for codebook dequantization or fused GEMV.
fn unpack_codebook_tables(
    scales: &Array,
    codebook: &Codebook,
    out: i32,
    inp: i32,
    group_size: i32,
    dtype: super::Dtype,
) -> (Array, Array) {
    let groups = inp / group_size;
    let absmax = match &codebook.absmax_packing {
        Some((abs_scales, abs_biases)) => scales
            .dequantize(abs_scales, abs_biases, ABSMAX_GROUP, 8)
            .reshape(&[out, groups]),
        None => scales.clone(),
    }
    .as_dtype(dtype.as_i32());
    let table = codebook.values.as_dtype(dtype.as_i32());
    (absmax, table)
}

/// Unpack a codebook weight to dense `[out, in]` in `dtype`.
fn codebook_dense(
    packed: &Array,
    absmax: &Array,
    codebook: &Codebook,
    group_size: i32,
    dtype: super::Dtype,
) -> Array {
    let (out, inp) = (packed.dim(0), packed.dim(1) * 8);
    let groups = inp / group_size;
    // Everything at the layer's own width: a dense f32 copy per layer is
    // twice the transient memory, and the table's values lose nothing that
    // four bits had kept.
    let (absmax, table) = unpack_codebook_tables(absmax, codebook, out, inp, group_size, dtype);

    // Single-dispatch fused Metal kernel: avoids 6 MLX ops and 4 full [out, in]
    // transient buffers on both NF4 inference and frozen-base QLoRA training.
    if crate::codebook_kernel::can_use(packed, &absmax, &table, group_size, dtype)
        && let Ok(dense) =
            crate::codebook_kernel::dequantize_4bit(packed, &absmax, &table, group_size, dtype)
    {
        return dense;
    }

    // Op-based fallback when inputs are traced by autograd or dtype is exotic.
    // Unit scales and zero biases dequantize each code to its own value,
    // exactly: the codes are 0..15, which bf16 holds exactly.
    let code_groups = inp / CODE_GROUP;
    let bf16 = super::Dtype::Bfloat16;
    let codes = packed.dequantize(
        &ops::ones(&[out, code_groups], bf16),
        &ops::zeros(&[out, code_groups], bf16),
        CODE_GROUP,
        4,
    );
    table
        .take_axis(&codes.as_dtype(super::Dtype::Uint32.as_i32()), 0)
        .reshape(&[out, groups, group_size])
        .multiply(&absmax.expand_dims(-1))
        .reshape(&[out, inp])
}

/// Tensor-parallel sharding strategy attached to a [`Linear`] layer.
#[derive(Debug, Clone)]
pub enum TpShard {
    /// Column-parallel (`[out/N, in]`): inserts `sum_gradients` on input so backward
    /// reduces input gradients across all tensor-parallel ranks.
    Column(Arc<crate::distributed::Group>),
    /// Row-parallel (`[out, in/N]`): runs `all_sum` on partial outputs across all
    /// tensor-parallel ranks before adding any local bias once.
    Row(Arc<crate::distributed::Group>),
}

/// Affine linear layer: `y = x @ W^T + b`, optionally low-rank adapted.
///
/// `adapter` is the seam that makes every architecture in the workspace
/// fine-tunable without knowing it. See [`LoraAdapter`] for why it lives here
/// rather than in a parallel `LoraLinear` type.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Param<Array>,
    pub bias: Param<Option<Array>>,
    /// Low-rank adapter, when one has been attached. `None` is a plain dense
    /// layer and costs one predictable branch per forward.
    pub adapter: Option<Box<LoraAdapter>>,
    /// Set when `weight` is packed for MLX's quantized matmul
    /// ([`quantize`](Self::quantize)). An adapter works the same on a packed
    /// weight, which is QLoRA: the base stays packed and frozen, the adapter
    /// trains.
    pub quant: Option<LinearQuant>,
    /// Optional Quantization-Aware Training (QAT) fake-quantization hook.
    ///
    /// When `Some(qat)` and `qat.enabled`, [`forward`](Self::forward) and
    /// [`effective_weight`](Self::effective_weight) simulate the target format's
    /// quantization grid via Straight-Through Estimation (`fake_quant_ste`) so
    /// weights and LoRA adapters compensate for quantization error before export.
    pub qat: Option<QatState>,
    /// Optional tensor-parallel sharding mode across an MLX distributed group.
    pub tp: Option<TpShard>,
    /// Optional pre-packed multi-LoRA projection for zero-mutation batched serving.
    pub multi_adapter: Option<Arc<super::multi_lora::MultiLoraProjection>>,
}

impl Linear {
    pub const DEFAULT_BIAS: bool = true;

    /// Attach a low-rank adapter, replacing any existing one.
    ///
    /// The layer's output is unchanged until the adapter is trained: `B` is
    /// zero-initialised.
    pub fn attach_lora(
        &mut self,
        rank: i32,
        alpha: f32,
        use_rslora: bool,
    ) -> Result<&mut LoraAdapter, super::Exception> {
        let (out_features, in_features) = self.shape();
        let adapter = LoraAdapter::new(in_features, out_features, rank, alpha, use_rslora)?;
        Ok(self.adapter.insert(Box::new(adapter)))
    }

    /// Drop the adapter, leaving the frozen base weight as it stands.
    ///
    /// Returns the adapter so a caller can keep it. This does *not* fold it in;
    /// use [`merge_lora`](Self::merge_lora) for that.
    pub fn detach_lora(&mut self) -> Option<Box<LoraAdapter>> {
        self.adapter.take()
    }

    /// Fold the adapter into the base weight, keeping it attached.
    ///
    /// Reversible with [`unmerge_lora`](Self::unmerge_lora): a merged layer runs
    /// one matmul instead of three, which is worth it for evaluation mid-run,
    /// and training can resume afterwards. Use [`fuse_lora`](Self::fuse_lora)
    /// when the fold should be permanent.
    ///
    /// A packed weight is unpacked first: the merged weight isn't the packed
    /// one plus a delta, so the layer is dense from then on.
    pub fn merge_lora(&mut self) {
        if self.adapter.as_ref().is_some_and(|a| !a.merged) {
            self.dequantize();
            // An FP8 weight is stored as its bytes: unpack before adding to it.
            self.weight.value = fp8_weight_for_compute(&self.weight.value);
        }
        if let Some(adapter) = self.adapter.as_mut() {
            adapter.merge_into(&mut self.weight.value);
        }
    }

    /// Undo [`merge_lora`](Self::merge_lora).
    pub fn unmerge_lora(&mut self) {
        if let Some(adapter) = self.adapter.as_mut() {
            adapter.unmerge_from(&mut self.weight.value);
        }
    }

    /// Fold the adapter in and drop it, leaving an ordinary dense layer.
    ///
    /// This is what `pmetal fuse` produces: a model that serves without
    /// pmetal-lora in the picture, and cannot be un-fused.
    pub fn fuse_lora(&mut self) {
        self.merge_lora();
        self.adapter = None;
    }

    /// Whether a low-rank adapter is attached.
    pub fn is_adapted(&self) -> bool {
        self.adapter.is_some()
    }

    /// Put any attached adapter into training mode, enabling its dropout.
    pub fn set_adapter_training(&mut self, training: bool) {
        if let Some(adapter) = self.adapter.as_mut() {
            adapter.training = training;
        }
    }

    /// Enable or temporarily bypass any attached adapter without detaching it.
    pub fn set_adapter_enabled(&mut self, enabled: bool) {
        if let Some(adapter) = self.adapter.as_mut() {
            adapter.enabled = enabled;
        }
    }

    /// Attach a Quantization-Aware Training (QAT) fake-quantization scheme to
    /// this layer. Set `enabled = false` to arm delayed QAT and activate it
    /// later via [`set_qat_enabled`](Self::set_qat_enabled).
    pub fn attach_qat(&mut self, scheme: Arc<dyn QuantScheme>, enabled: bool) {
        self.qat = Some(QatState::new(scheme, enabled));
    }

    /// Toggle an attached QAT scheme on or off without detaching it.
    pub fn set_qat_enabled(&mut self, enabled: bool) {
        if let Some(qat) = self.qat.as_mut() {
            qat.enabled = enabled;
        }
    }

    /// Detach any QAT state from this layer.
    pub fn detach_qat(&mut self) -> Option<QatState> {
        self.qat.take()
    }

    /// Whether QAT fake-quantization is currently active on this layer.
    pub fn is_qat_active(&self) -> bool {
        self.qat.as_ref().is_some_and(|q| q.enabled)
    }

    pub fn new(in_dims: i32, out_dims: i32, with_bias: bool) -> Result<Self, super::Exception> {
        let scale = f32::sqrt(1.0 / in_dims as f32);
        let weight =
            random::uniform_range(-scale, scale, &[out_dims, in_dims], super::Dtype::Float32);
        let bias = if with_bias {
            Some(random::uniform_range(
                -scale,
                scale,
                &[out_dims],
                super::Dtype::Float32,
            ))
        } else {
            None
        };
        Ok(Self {
            weight: Param::new(weight),
            bias: Param::new(bias),
            adapter: None,
            quant: None,
            qat: None,
            tp: None,
            multi_adapter: None,
        })
    }

    /// Construct a plain dense [`Linear`] from pre-built weight and optional bias arrays.
    pub fn from_weight(weight: Array, bias: Option<Array>) -> Self {
        Self {
            weight: Param::new(weight),
            bias: Param::new(bias),
            adapter: None,
            quant: None,
            qat: None,
            tp: None,
            multi_adapter: None,
        }
    }

    /// Minimal 1x1 placeholder layer for weight-loader construction.
    pub fn placeholder() -> Self {
        Self::from_weight(Array::zeros_f32(&[1, 1]), None)
    }

    /// Infallible constructor variant for internal use.
    pub fn create(in_dims: i32, out_dims: i32, with_bias: bool) -> Self {
        Self::new(in_dims, out_dims, with_bias)
            .expect("invariant: Linear::new failed in infallible Linear::create")
    }

    pub fn forward(&self, x: &Array) -> Array {
        let x = match &self.tp {
            Some(TpShard::Column(group)) => crate::distributed::sum_gradients(x, Some(group))
                .expect("Linear TP column sum_gradients"),
            _ => x.clone(),
        };
        let bias = match &self.tp {
            Some(TpShard::Row(_)) => None,
            _ => self.bias.value.as_ref(),
        };
        let y = self.forward_local(&x, bias);
        if let Some(TpShard::Row(group)) = &self.tp {
            let y = crate::distributed::all_sum(&y, Some(group)).expect("Linear TP row all_sum");
            match self.bias.value.as_ref() {
                Some(b) => y.add(b),
                None => y,
            }
        } else {
            y
        }
    }

    fn forward_local(&self, x: &Array, bias: Option<&Array>) -> Array {
        crate::activation_stats::observe_matmul(&self.weight.value, x);
        if let Some(qat) = self.qat.as_ref().filter(|q| q.enabled) {
            let base = self.dense_weight();
            match self.adapter.as_deref() {
                Some(adapter)
                    if adapter.enabled
                        && !adapter.merged
                        && adapter.training
                        && adapter.dropout > 0.0 =>
                {
                    // Preserve LoRA input dropout during QAT by applying STE
                    // fake-quantization to the base projection and running the
                    // dropout-enabled low-rank branch on `x`.
                    let w_q = qat.scheme.fake_quant_ste(&base);
                    let y = linear_forward_array(x, &w_q, None);
                    return adapter.apply_to_product(x, y, &|| w_q.clone(), bias);
                }
                Some(adapter) if adapter.enabled && !adapter.merged => {
                    let eff = adapter.merged_weight(&base);
                    let w_q = qat.scheme.fake_quant_ste(&eff);
                    return linear_forward_array(x, &w_q, bias);
                }
                _ => {
                    let w_q = qat.scheme.fake_quant_ste(&base);
                    return linear_forward_array(x, &w_q, bias);
                }
            }
        }
        let quant = match &self.quant {
            Some(quant) if quant.codebook.is_none() => quant,
            // Codebook weights use fused register-dequant GEMV for small
            // non-traced batches (`M <= 8`) and fall back to dense unpacking
            // for prefill or autograd traces.
            Some(quant) => {
                if let Some(codebook) = &quant.codebook {
                    let out = self.weight.value.dim(0);
                    let inp = self.weight.value.dim(1) * 8;
                    let (absmax, table) = unpack_codebook_tables(
                        &quant.scales,
                        codebook,
                        out,
                        inp,
                        quant.params.group_size,
                        quant.dtype,
                    );
                    let x_t = if x.dtype() == quant.dtype {
                        x.clone()
                    } else {
                        x.as_dtype(quant.dtype.as_i32())
                    };
                    if x_t.is_tracer()
                        && crate::codebook_kernel::can_use_linear_fused(
                            &x_t,
                            &self.weight.value,
                            &absmax,
                            &table,
                            quant.params.group_size,
                            quant.dtype,
                        )
                        && let Ok(y) = crate::codebook_kernel::linear_fused(
                            &x_t,
                            &self.weight.value,
                            &absmax,
                            &table,
                            quant.params.group_size,
                            quant.dtype,
                        )
                    {
                        return self.apply_post_product(&x_t, y, &|| self.dense_weight(), bias);
                    }
                    if crate::codebook_kernel::can_use_gemv(
                        &x_t,
                        &self.weight.value,
                        &absmax,
                        &table,
                        quant.params.group_size,
                        quant.dtype,
                    ) && let Ok(y) = crate::codebook_kernel::gemv_4bit(
                        &x_t,
                        &self.weight.value,
                        &absmax,
                        &table,
                        quant.params.group_size,
                        quant.dtype,
                    ) {
                        return self.apply_post_product(&x_t, y, &|| self.dense_weight(), bias);
                    }
                    if crate::codebook_kernel::can_use_gemm(
                        &x_t,
                        &self.weight.value,
                        &absmax,
                        &table,
                        quant.params.group_size,
                        quant.dtype,
                    ) && let Ok(y) = crate::codebook_kernel::gemm_4bit(
                        &x_t,
                        &self.weight.value,
                        &absmax,
                        &table,
                        quant.params.group_size,
                        quant.dtype,
                    ) {
                        return self.apply_post_product(&x_t, y, &|| self.dense_weight(), bias);
                    }
                }
                let weight = self.dense_weight();
                let y = linear_forward_array(x, &weight, None);
                return self.apply_post_product(x, y, &|| weight.clone(), bias);
            }
            None => {
                let can_use_external = !x.is_tracer()
                    && !self.weight.value.is_tracer()
                    && !crate::nn::is_training();
                if can_use_external
                    && let Some(y) = crate::external_linear::try_external_matmul(x, &self.weight.value)
                {
                    return self.apply_post_product(x, y, &|| self.weight.value.clone(), bias);
                }
                if self.multi_adapter.is_some() {
                    let y = linear_forward_array(x, &self.weight.value, None);
                    return self.apply_post_product(x, y, &|| self.weight.value.clone(), bias);
                }
                return match self.adapter.as_deref() {
                    None => linear_forward_array(x, &self.weight.value, bias),
                    Some(adapter) => adapter.apply(x, &self.weight.value, bias),
                };
            }
        };
        // The kernel takes the activations in the dtype the weight had.
        let x = if x.dtype() == quant.dtype {
            x.clone()
        } else {
            x.as_dtype(quant.dtype.as_i32())
        };
        let can_use_external = !x.is_tracer()
            && !self.weight.value.is_tracer()
            && !crate::nn::is_training();
        let y = if can_use_external
            && quant.params.mode == QuantizedMode::Affine
            && let Some(biases) = quant.biases.as_ref()
            && let Some(y_ext) = crate::external_linear::try_external_quant_gemv(
                &x,
                &self.weight.value,
                &quant.scales,
                biases,
                quant.params.bits,
                quant.params.group_size,
            ) {
            y_ext
        } else {
            quant.project(&x, &self.weight.value)
        };
        let y = match &quant.tensor_scale {
            Some(scale) => y.multiply(&scale.as_dtype(y.dtype().as_i32())),
            None => y,
        };
        self.apply_post_product(&x, y, &|| self.dense_weight(), bias)
    }

    fn apply_post_product(
        &self,
        x: &Array,
        y: Array,
        dense_weight: &dyn Fn() -> Array,
        bias: Option<&Array>,
    ) -> Array {
        if let Some(multi) = self.multi_adapter.as_ref()
            && let Some(out) = super::multi_lora::with_active_lora_batch(|batch| {
                batch.map(|b| multi.apply(x, y.clone(), bias, b))
            })
        {
            return out;
        }
        match self.adapter.as_deref() {
            None => match bias {
                Some(b) => y.add(b),
                None => y,
            },
            Some(adapter) => adapter.apply_to_product(x, y, dense_weight, bias),
        }
    }

    /// `(out_features, in_features)`, whether the weight is packed or not.
    pub fn shape(&self) -> (i32, i32) {
        let s = self.weight.value.shape();
        match &self.quant {
            Some(quant) => (s[0], (s[1] * 32) / quant.params.bits),
            None => (s[0], s[1]),
        }
    }

    /// Pack the weight for MLX's quantized matmul, as
    /// `mlx.nn.QuantizedLinear.from_linear` does. Smaller and, where reading
    /// the weight is the cost (decode), faster; the layer's parameters stop
    /// training, though an adapter on it still does.
    ///
    /// Refused while an adapter is merged in, which a packed weight couldn't
    /// unmerge.
    pub fn quantize(&mut self, params: QuantParams) -> Result<(), Exception> {
        if self.quant.is_some() {
            return Ok(());
        }
        if self.adapter.as_ref().is_some_and(|a| a.merged) {
            return Err(Exception::custom(
                "Linear::quantize: unmerge the adapter before packing the weight",
            ));
        }
        let dense = fp8_weight_for_compute(&self.weight.value);
        let dtype = dense.dtype();
        // NVFP4 is two-level: an FP32 scale per tensor, so that each block's
        // E4M3 scale lands in E4M3's normal range, then E2M1 values over
        // blocks of 16. One level alone puts a typical weight's block scales
        // (absmax / 6, around 1e-3) among E4M3's subnormals, which hold two
        // bits or fewer: Qwen3-0.6B lost 0.10 nats instead of 0.06. The scale
        // is MLX's: the tensor's amax over 448 · 6, the largest product of an
        // E4M3 scale and an E2M1 value.
        let tensor_scale = (params.mode == QuantizedMode::Nvfp4).then(|| {
            dense
                .as_dtype(super::Dtype::Float32.as_i32())
                .abs()
                .max(None)
                .maximum(&Array::from_f32(f32::MIN_POSITIVE))
                .divide(&Array::from_f32(448.0 * 6.0))
        });
        let dense = match &tensor_scale {
            Some(scale) => dense
                .as_dtype(super::Dtype::Float32.as_i32())
                .divide(scale)
                .as_dtype(dtype.as_i32()),
            None => dense,
        };
        let (weight, scales, biases) = match params.mode {
            QuantizedMode::Affine => {
                let (w, s, b) = dense.quantize_weights(params.group_size, params.bits);
                (w, s, Some(b))
            }
            mode => {
                let (w, s) = dense.quantize_weights_mode(params.group_size, params.bits, mode);
                (w, s, None)
            }
        };
        crate::check_unobserved_error()
            .map_err(|e| Exception::custom(format!("Linear::quantize: {e}")))?;
        self.weight.value = weight;
        self.quant = Some(LinearQuant {
            scales,
            biases,
            params,
            dtype,
            tensor_scale,
            codebook: None,
        });
        Ok(())
    }

    /// Pack the weight as 4-bit indices into `codebook` (16 ascending values
    /// in `[-1, 1]`), scaled by each group's absmax: NF4 when `codebook` is
    /// NF4's table. `double_quant` packs the absmax values themselves to 8
    /// bits, QLoRA's double quantization.
    ///
    /// Same contract as [`quantize`](Self::quantize): the layer stops
    /// training, an adapter on it still trains, and merging unpacks it.
    pub fn quantize_codebook(
        &mut self,
        codebook: &[f32],
        group_size: i32,
        double_quant: bool,
    ) -> Result<(), Exception> {
        if self.quant.is_some() {
            return Ok(());
        }
        if self.adapter.as_ref().is_some_and(|a| a.merged) {
            return Err(Exception::custom(
                "Linear::quantize_codebook: unmerge the adapter before packing the weight",
            ));
        }
        let dense = fp8_weight_for_compute(&self.weight.value);
        let dtype = dense.dtype();
        let (packed, absmax) = codebook_pack(&dense, codebook, group_size)?;
        let count = absmax.dim(0) * absmax.dim(1);
        let (scales, absmax_packing) = if double_quant && count % ABSMAX_GROUP == 0 {
            // bf16 first, so the packing's scales and biases are bf16 too.
            let (q, s, b) = absmax
                .reshape(&[count / ABSMAX_GROUP, ABSMAX_GROUP])
                .as_dtype(super::Dtype::Bfloat16.as_i32())
                .quantize_weights(ABSMAX_GROUP, 8);
            (q, Some((s, b)))
        } else {
            (absmax.as_dtype(super::Dtype::Bfloat16.as_i32()), None)
        };
        crate::check_unobserved_error()
            .map_err(|e| Exception::custom(format!("Linear::quantize_codebook: {e}")))?;
        self.weight.value = packed;
        self.quant = Some(LinearQuant {
            scales,
            biases: None,
            params: QuantParams {
                group_size,
                bits: 4,
                mode: QuantizedMode::Affine,
            },
            dtype,
            tensor_scale: None,
            codebook: Some(Codebook {
                values: Array::from_f32_slice(codebook, &[16]),
                absmax_packing,
            }),
        });
        Ok(())
    }

    /// The weight as a dense `[out, in]` array, unpacked if it's packed.
    pub fn dense_weight(&self) -> Array {
        let Some(quant) = &self.quant else {
            return fp8_weight_for_compute(&self.weight.value);
        };
        if let Some(codebook) = &quant.codebook {
            return codebook_dense(
                &self.weight.value,
                &quant.scales,
                codebook,
                quant.params.group_size,
                quant.dtype,
            );
        }
        let dense = self.weight.value.dequantize_mode(
            &quant.scales,
            quant.biases.as_ref(),
            quant.params.group_size,
            quant.params.bits,
            quant.params.mode,
        );
        let dense = match &quant.tensor_scale {
            Some(scale) => dense
                .as_dtype(super::Dtype::Float32.as_i32())
                .multiply(scale),
            None => dense,
        };
        if dense.dtype() == quant.dtype {
            dense
        } else {
            dense.as_dtype(quant.dtype.as_i32())
        }
    }

    /// The weight as stored, for a fast path that multiplies by it itself
    /// (concatenated with its neighbours', flattened for decode, handed to a
    /// fused kernel) instead of calling [`forward`](Self::forward).
    ///
    /// `Some` only when that computes what `forward` does and stays in
    /// autograd's view: no adapter that isn't merged into the weight (a fast
    /// path would skip it), the weight not packed (it would be read as its
    /// packed words), and the weight not being differentiated (a fast path
    /// caches what it builds from it). An FP8 weight comes back as stored, for
    /// the caller to dequantize. Every fast path asks this, rather than
    /// checking the layer's fields itself, so a new way for a layer to compute
    /// something other than `x·Wᵀ + b` has one place to be declared.
    pub fn plain_weight(&self) -> Option<&Array> {
        let adapted = self.adapter.as_ref().is_some_and(|a| !a.merged);
        let plain = !adapted
            && self.quant.is_none()
            && !self.is_qat_active()
            && self.tp.is_none()
            && !self.weight.value.is_tracer();
        plain.then_some(&self.weight.value)
    }

    /// The dense `[out, in]` weight `W` for which [`forward`](Self::forward)
    /// computes `x·Wᵀ + b`: unpacked, with an attached adapter folded in.
    ///
    /// For a caller that multiplies by the whole matrix in its own way, cut
    /// cross-entropy over an LM head for one. Folding is exact, gradients
    /// included: `x·(W + s·B·A)ᵀ` is the same function of `A` and `B` as the
    /// adapter's own two small matmuls. `None` while the adapter applies
    /// dropout, which acts on the input and no single weight reproduces, or
    /// while the layer is tensor-parallel sharded (whose forward carries rank
    /// collectives).
    pub fn effective_weight(&self) -> Option<Array> {
        if self.tp.is_some() {
            return None;
        }
        let dense = self.dense_weight();
        let eff = match self.adapter.as_deref() {
            Some(adapter) if adapter.enabled && !adapter.merged => {
                if adapter.training && adapter.dropout > 0.0 && !self.is_qat_active() {
                    return None;
                }
                adapter.merged_weight(&dense)
            }
            _ => dense,
        };
        if let Some(qat) = self.qat.as_ref().filter(|q| q.enabled) {
            Some(qat.scheme.fake_quant_ste(&eff))
        } else {
            Some(eff)
        }
    }

    /// Validate read-only whether column-parallel sharding succeeds for `rank` of `world_size`.
    pub fn validate_shard_column(&self, rank: i32, world_size: i32) -> Result<(), Exception> {
        if self.adapter.is_some() {
            return Err(Exception::custom(
                "Linear::shard_column: cannot shard a layer with an attached adapter",
            ));
        }
        if self.tp.is_some() {
            return Err(Exception::custom(
                "Linear::shard_column: layer is already tensor-parallel sharded",
            ));
        }
        if world_size <= 0 || rank < 0 || rank >= world_size {
            return Err(Exception::custom(format!(
                "Linear::shard_column: invalid rank {rank} for world_size {world_size}"
            )));
        }
        let (out_dim, _) = self.shape();
        if out_dim % world_size != 0 {
            return Err(Exception::custom(format!(
                "Linear::shard_column: out_features={out_dim} is not divisible by world_size={world_size}"
            )));
        }
        if let Some(quant) = &self.quant
            && quant
                .codebook
                .as_ref()
                .is_some_and(|c| c.absmax_packing.is_some())
        {
            return Err(Exception::custom(
                "Linear::shard_column: double-quantized codebook sharding is not supported",
            ));
        }
        Ok(())
    }

    /// Slice weight/bias/quant metadata for rank `rank` of `world_size` along
    /// the output axis (`AllToSharded` / column-parallel), without attaching
    /// communication collectives.
    pub fn shard_column_slice(&mut self, rank: i32, world_size: i32) -> Result<(), Exception> {
        self.validate_shard_column(rank, world_size)?;
        if world_size == 1 {
            return Ok(());
        }
        let (out_dim, _) = self.shape();
        let chunk_out = out_dim / world_size;
        let start = rank * chunk_out;
        let end = start + chunk_out;

        if let Some(quant) = &mut self.quant {
            let w_cols = self.weight.value.dim(1);
            self.weight.value = self.weight.value.slice(&[start, 0], &[end, w_cols]);
            let s_cols = quant.scales.dim(1);
            quant.scales = quant.scales.slice(&[start, 0], &[end, s_cols]);
            if let Some(biases) = quant.biases.as_mut() {
                let b_cols = biases.dim(1);
                *biases = biases.slice(&[start, 0], &[end, b_cols]);
            }
        } else {
            let in_dim = self.weight.value.dim(1);
            self.weight.value = self.weight.value.slice(&[start, 0], &[end, in_dim]);
        }
        if let Some(bias) = self.bias.value.as_mut() {
            *bias = bias.slice(&[start], &[end]);
        }
        Ok(())
    }

    /// Validate read-only whether row-parallel sharding succeeds for `rank` of `world_size`.
    pub fn validate_shard_row(&self, rank: i32, world_size: i32) -> Result<(), Exception> {
        if self.adapter.is_some() {
            return Err(Exception::custom(
                "Linear::shard_row: cannot shard a layer with an attached adapter",
            ));
        }
        if self.tp.is_some() {
            return Err(Exception::custom(
                "Linear::shard_row: layer is already tensor-parallel sharded",
            ));
        }
        if world_size <= 0 || rank < 0 || rank >= world_size {
            return Err(Exception::custom(format!(
                "Linear::shard_row: invalid rank {rank} for world_size {world_size}"
            )));
        }
        let (_, in_dim) = self.shape();
        if in_dim % world_size != 0 {
            return Err(Exception::custom(format!(
                "Linear::shard_row: in_features={in_dim} is not divisible by world_size={world_size}"
            )));
        }
        let chunk_in = in_dim / world_size;
        if let Some(quant) = &self.quant {
            if quant
                .codebook
                .as_ref()
                .is_some_and(|c| c.absmax_packing.is_some())
            {
                return Err(Exception::custom(
                    "Linear::shard_row: double-quantized codebook sharding is not supported",
                ));
            }
            let bits = quant.params.bits;
            let group_size = quant.params.group_size;
            if chunk_in % group_size != 0 || (chunk_in * bits) % 32 != 0 {
                return Err(Exception::custom(format!(
                    "Linear::shard_row: sharded in_features={chunk_in} must align to group_size={group_size} and 32-bit packing (bits={bits})"
                )));
            }
        }
        Ok(())
    }

    /// Slice weight/quant metadata for rank `rank` of `world_size` along the
    /// input axis (`ShardedToAll` / row-parallel), without attaching
    /// communication collectives.
    pub fn shard_row_slice(&mut self, rank: i32, world_size: i32) -> Result<(), Exception> {
        self.validate_shard_row(rank, world_size)?;
        if world_size == 1 {
            return Ok(());
        }
        let (out_dim, in_dim) = self.shape();
        let chunk_in = in_dim / world_size;

        if let Some(quant) = &mut self.quant {
            let bits = quant.params.bits;
            let group_size = quant.params.group_size;
            let w_start = ((i64::from(rank) * i64::from(chunk_in) * i64::from(bits)) / 32) as i32;
            let w_end = ((i64::from(rank + 1) * i64::from(chunk_in) * i64::from(bits)) / 32) as i32;
            let s_start = (rank * chunk_in) / group_size;
            let s_end = s_start + chunk_in / group_size;
            self.weight.value = self.weight.value.slice(&[0, w_start], &[out_dim, w_end]);
            quant.scales = quant.scales.slice(&[0, s_start], &[out_dim, s_end]);
            if let Some(biases) = quant.biases.as_mut() {
                *biases = biases.slice(&[0, s_start], &[out_dim, s_end]);
            }
        } else {
            let start = rank * chunk_in;
            let end = start + chunk_in;
            self.weight.value = self.weight.value.slice(&[0, start], &[out_dim, end]);
        }
        Ok(())
    }

    /// Shard this layer column-parallel (`AllToSharded`) across `group` and
    /// register `sum_gradients` backward synchronization on forward calls.
    pub fn shard_column(&mut self, group: Arc<crate::distributed::Group>) -> Result<(), Exception> {
        self.shard_column_slice(group.rank(), group.size())?;
        self.tp = Some(TpShard::Column(group));
        Ok(())
    }

    /// Shard this layer row-parallel (`ShardedToAll`) across `group` and
    /// register `all_sum` output reduction across ranks before bias addition.
    pub fn shard_row(&mut self, group: Arc<crate::distributed::Group>) -> Result<(), Exception> {
        self.shard_row_slice(group.rank(), group.size())?;
        self.tp = Some(TpShard::Row(group));
        Ok(())
    }

    /// Undo [`quantize`](Self::quantize), leaving the unpacked weight (with
    /// the rounding packing introduced).
    pub fn dequantize(&mut self) {
        if self.quant.is_some() {
            self.weight.value = self.dense_weight();
            self.quant = None;
        }
    }

    #[inline]
    pub fn unwrap(self) -> Self {
        self
    }

    #[inline]
    pub fn expect(self, _msg: &str) -> Self {
        self
    }
}

// Hand-written rather than `impl_module_params!` because the adapter must
// flatten *beside* the weight, not under it. The generated impl would nest the
// adapter's own map and produce `q_proj.adapter.lora_a`; every adapter file ever
// written by pmetal says `q_proj.lora_a`.
impl ModuleParameters for Linear {
    fn num_parameters(&self) -> usize {
        Parameter::count_params(&self.weight)
            + Parameter::count_params(&self.bias)
            + self.quant.as_ref().map_or(0, |q| {
                1 + usize::from(q.biases.is_some())
                    + usize::from(q.tensor_scale.is_some())
                    + q.codebook
                        .as_ref()
                        .map_or(0, |c| 1 + 2 * usize::from(c.absmax_packing.is_some()))
            })
            + self
                .adapter
                .as_ref()
                .map_or(0, |a| 2 + usize::from(a.magnitude.is_some()))
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut out = BTreeMap::new();
        Parameter::collect_params(&self.weight, "weight", &mut out);
        Parameter::collect_params(&self.bias, "bias", &mut out);
        if let Some(quant) = &self.quant {
            out.insert(Rc::from("scales"), NestedValue::Value(&quant.scales));
            if let Some(biases) = &quant.biases {
                out.insert(Rc::from("biases"), NestedValue::Value(biases));
            }
            if let Some(scale) = &quant.tensor_scale {
                out.insert(Rc::from("tensor_scale"), NestedValue::Value(scale));
            }
            if let Some(codebook) = &quant.codebook {
                out.insert(Rc::from("codebook"), NestedValue::Value(&codebook.values));
                if let Some((scales, biases)) = &codebook.absmax_packing {
                    out.insert(Rc::from("absmax_scales"), NestedValue::Value(scales));
                    out.insert(Rc::from("absmax_biases"), NestedValue::Value(biases));
                }
            }
        }
        if let Some(adapter) = self.adapter.as_deref() {
            out.insert(Rc::from("lora_a"), NestedValue::Value(&adapter.a));
            out.insert(Rc::from("lora_b"), NestedValue::Value(&adapter.b));
            if let Some(magnitude) = adapter.magnitude.as_ref() {
                out.insert(Rc::from("lora_magnitude"), NestedValue::Value(magnitude));
            }
        }
        out
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut out = BTreeMap::new();
        Parameter::collect_params_mut(&mut self.weight, "weight", &mut out);
        Parameter::collect_params_mut(&mut self.bias, "bias", &mut out);
        if let Some(quant) = &mut self.quant {
            out.insert(Rc::from("scales"), NestedValue::Value(&mut quant.scales));
            if let Some(biases) = &mut quant.biases {
                out.insert(Rc::from("biases"), NestedValue::Value(biases));
            }
            if let Some(scale) = &mut quant.tensor_scale {
                out.insert(Rc::from("tensor_scale"), NestedValue::Value(scale));
            }
            if let Some(codebook) = &mut quant.codebook {
                out.insert(
                    Rc::from("codebook"),
                    NestedValue::Value(&mut codebook.values),
                );
                if let Some((scales, biases)) = &mut codebook.absmax_packing {
                    out.insert(Rc::from("absmax_scales"), NestedValue::Value(scales));
                    out.insert(Rc::from("absmax_biases"), NestedValue::Value(biases));
                }
            }
        }
        if let Some(adapter) = self.adapter.as_deref_mut() {
            out.insert(Rc::from("lora_a"), NestedValue::Value(&mut adapter.a));
            out.insert(Rc::from("lora_b"), NestedValue::Value(&mut adapter.b));
            if let Some(magnitude) = adapter.magnitude.as_mut() {
                out.insert(Rc::from("lora_magnitude"), NestedValue::Value(magnitude));
            }
        }
        out
    }

    /// An adapted layer trains its adapter and nothing else: that is what makes
    /// it LoRA rather than a full fine-tune. An unadapted one is ordinary and
    /// trains its unfrozen parameters, unless its weight is packed, which can't
    /// train (`mlx.nn.QuantizedLinear` freezes itself the same way).
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let Some(adapter) = self.adapter.as_deref() else {
            if self.quant.is_some() {
                return BTreeMap::new();
            }
            let mut out = BTreeMap::new();
            Parameter::collect_trainable_params(&self.weight, "weight", &mut out);
            Parameter::collect_trainable_params(&self.bias, "bias", &mut out);
            return out;
        };
        if adapter.frozen {
            return BTreeMap::new();
        }
        let mut out = BTreeMap::new();
        out.insert(Rc::from("lora_a"), NestedValue::Value(&adapter.a));
        out.insert(Rc::from("lora_b"), NestedValue::Value(&adapter.b));
        if let Some(magnitude) = adapter.magnitude.as_ref() {
            out.insert(Rc::from("lora_magnitude"), NestedValue::Value(magnitude));
        }
        out
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        Parameter::freeze_params(&mut self.weight, recursive);
        Parameter::freeze_params(&mut self.bias, recursive);
        if let Some(adapter) = self.adapter.as_deref_mut() {
            adapter.frozen = true;
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        Parameter::unfreeze_params(&mut self.weight, recursive);
        Parameter::unfreeze_params(&mut self.bias, recursive);
        if let Some(adapter) = self.adapter.as_deref_mut() {
            adapter.frozen = false;
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        let base = super::combine_all_frozen(
            Parameter::all_params_frozen(&self.weight),
            Parameter::all_params_frozen(&self.bias),
        );
        match self.adapter.as_deref() {
            Some(adapter) => super::combine_all_frozen(base, Some(adapter.frozen)),
            None => base,
        }
    }

    fn any_frozen(&self) -> Option<bool> {
        let base = super::combine_any_frozen(
            Parameter::any_param_frozen(&self.weight),
            Parameter::any_param_frozen(&self.bias),
        );
        match self.adapter.as_deref() {
            Some(adapter) => super::combine_any_frozen(base, Some(adapter.frozen)),
            None => base,
        }
    }
}

/// Builder for [`Linear`].
pub struct LinearBuilder {
    in_dims: i32,
    out_dims: i32,
    bias: bool,
}

impl LinearBuilder {
    pub fn new(in_dims: i32, out_dims: i32) -> Self {
        Self {
            in_dims,
            out_dims,
            bias: Linear::DEFAULT_BIAS,
        }
    }
    pub fn bias(mut self, b: bool) -> Self {
        self.bias = b;
        self
    }
    pub fn build(self) -> Result<Linear, Exception> {
        Linear::new(self.in_dims, self.out_dims, self.bias)
    }
}

// ── RmsNorm ───────────────────────────────────────────────────────────────

/// RMS layer normalization.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    pub weight: Param<Array>,
    pub eps: f32,
}

impl RmsNorm {
    pub const DEFAULT_EPS: f32 = 1e-5;

    pub fn new(dims: i32) -> Result<Self, Exception> {
        Ok(Self::with_eps(dims, Self::DEFAULT_EPS))
    }

    pub fn with_eps(dims: i32, eps: f32) -> Self {
        let weight = ops::ones(&[dims], super::Dtype::Float32);
        Self {
            weight: Param::new(weight),
            eps,
        }
    }

    pub fn forward(&self, x: &Array) -> Array {
        let weight = fp8_weight_for_compute(&self.weight.value);
        x.rms_norm(Some(&weight), self.eps)
    }
}

crate::impl_module_params!(RmsNorm; weight);

/// An RMS norm with no weight: `x / sqrt(mean(x²) + eps)`, the parameter-free
/// L2 norm some architectures put on queries and keys (Llama 4).
///
/// Holding it as an [`RmsNorm`] whose weight sits at one would work in the
/// forward pass and make the one a trainable parameter, which a full
/// fine-tune then moves off the identity (weight decay alone does it) and
/// saves in a checkpoint whose architecture has no such tensor.
#[derive(Debug, Clone)]
pub struct WeightlessRmsNorm {
    pub eps: f32,
}

impl WeightlessRmsNorm {
    pub fn new(eps: f32) -> Self {
        Self { eps }
    }

    pub fn forward(&self, x: &Array) -> Array {
        x.rms_norm(None, self.eps)
    }
}

crate::impl_module_params!(WeightlessRmsNorm;);

/// Builder for [`RmsNorm`].
pub struct RmsNormBuilder {
    dims: i32,
    eps: f32,
}

impl RmsNormBuilder {
    pub fn new(dims: i32) -> Self {
        Self {
            dims,
            eps: RmsNorm::DEFAULT_EPS,
        }
    }
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }
    pub fn build(self) -> Result<RmsNorm, Exception> {
        Ok(RmsNorm::with_eps(self.dims, self.eps))
    }
}

// ── LayerNorm ─────────────────────────────────────────────────────────────

/// Layer normalization.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub dimensions: i32,
    pub eps: f32,
    pub weight: Param<Option<Array>>,
    pub bias: Param<Option<Array>>,
}

impl LayerNorm {
    pub const DEFAULT_EPS: f32 = 1e-5;
    pub const DEFAULT_AFFINE: bool = true;

    pub fn with_affine(dims: i32, eps: f32, affine: bool) -> Self {
        let (w, b) = if affine {
            (
                Some(ops::ones(&[dims], super::Dtype::Float32)),
                Some(ops::zeros(&[dims], super::Dtype::Float32)),
            )
        } else {
            (None, None)
        };
        Self {
            dimensions: dims,
            eps,
            weight: Param::new(w),
            bias: Param::new(b),
        }
    }

    /// Drop the bias: a scale-only layer norm, for an architecture whose norm
    /// has none. The parameter does not exist, so it cannot be trained or
    /// saved.
    #[must_use]
    pub fn without_bias(mut self) -> Self {
        self.bias = Param::new(None);
        self
    }

    pub fn forward(&self, x: &Array) -> Array {
        let w = self.weight.value.as_ref().map(fp8_weight_for_compute);
        let b = self.bias.value.as_ref().map(fp8_weight_for_compute);
        x.layer_norm(w.as_ref(), b.as_ref(), self.eps)
    }
}

crate::impl_module_params!(LayerNorm; weight, bias);

/// Builder for [`LayerNorm`].
pub struct LayerNormBuilder {
    dims: i32,
    eps: f32,
    affine: bool,
    bias: bool,
}

impl LayerNormBuilder {
    pub fn new(dims: i32) -> Self {
        Self {
            dims,
            eps: LayerNorm::DEFAULT_EPS,
            affine: LayerNorm::DEFAULT_AFFINE,
            bias: true,
        }
    }
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }
    pub fn affine(mut self, a: bool) -> Self {
        self.affine = a;
        self
    }
    /// Whether an affine layer norm has a bias (default yes).
    pub fn bias(mut self, b: bool) -> Self {
        self.bias = b;
        self
    }
    pub fn build(self) -> Result<LayerNorm, Exception> {
        let norm = LayerNorm::with_affine(self.dims, self.eps, self.affine);
        Ok(if self.bias { norm } else { norm.without_bias() })
    }
}

// ── GroupNorm ─────────────────────────────────────────────────────────────

/// Group normalization over a channels-last `[batch, spatial..., channels]`
/// input, as `torch.nn.GroupNorm` does over channels-first.
///
/// Group `g` is the consecutive channels `g·C/G ..< (g+1)·C/G`, normalized
/// over those channels at every spatial position, which is how every
/// PyTorch-trained checkpoint's groups are laid out. (MLX's own default
/// layout interleaves them instead, channel `c` in group `c % G`, and would
/// normalize such a network's activations over the wrong sets.) The
/// statistics are taken in f32, and the output has the input's dtype.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub group_count: i32,
    pub dimensions: i32,
    pub eps: f32,
    pub weight: Param<Option<Array>>,
    pub bias: Param<Option<Array>>,
}

impl GroupNorm {
    pub const DEFAULT_EPS: f32 = 1e-5;
    pub const DEFAULT_AFFINE: bool = true;

    pub fn new(group_count: i32, dims: i32, eps: f32, affine: bool) -> Self {
        let (w, b) = if affine {
            (
                Some(ops::ones(&[dims], super::Dtype::Float32)),
                Some(ops::zeros(&[dims], super::Dtype::Float32)),
            )
        } else {
            (None, None)
        };
        Self {
            group_count,
            dimensions: dims,
            eps,
            weight: Param::new(w),
            bias: Param::new(b),
        }
    }

    pub fn forward(&self, x: &Array) -> Array {
        let batch = x.dim(0);
        let dims = x.dim(-1);
        let group_size = dims / self.group_count;
        let out_dtype = x.dtype_raw();

        // [B, spatial, G, C/G] → [B, G, spatial·C/G]: one row per group.
        let rows = x
            .reshape(&[batch, -1, self.group_count, group_size])
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[batch, self.group_count, -1]);
        let rows = rows.layer_norm(None, None, self.eps);
        let x = rows
            .reshape(&[batch, self.group_count, -1, group_size])
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(x.shape());
        let y = self.apply_affine(x);
        if y.dtype_raw() == out_dtype {
            y
        } else {
            y.as_dtype(out_dtype)
        }
    }

    fn apply_affine(&self, x: Array) -> Array {
        match (&self.weight.value, &self.bias.value) {
            (Some(w), Some(b)) => {
                let w = fp8_weight_for_compute(w);
                let b = fp8_weight_for_compute(b);
                x.multiply(&w).add(&b)
            }
            (Some(w), None) => {
                let w = fp8_weight_for_compute(w);
                x.multiply(&w)
            }
            (None, Some(b)) => {
                let b = fp8_weight_for_compute(b);
                x.add(&b)
            }
            (None, None) => x,
        }
    }
}

crate::impl_module_params!(GroupNorm; weight, bias);

/// Builder for [`GroupNorm`].
pub struct GroupNormBuilder {
    group_count: i32,
    dims: i32,
    eps: f32,
    affine: bool,
}

impl GroupNormBuilder {
    pub fn new(group_count: i32, dims: i32) -> Self {
        Self {
            group_count,
            dims,
            eps: GroupNorm::DEFAULT_EPS,
            affine: GroupNorm::DEFAULT_AFFINE,
        }
    }
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }
    pub fn affine(mut self, a: bool) -> Self {
        self.affine = a;
        self
    }
    pub fn build(self) -> Result<GroupNorm, Exception> {
        Ok(GroupNorm::new(
            self.group_count,
            self.dims,
            self.eps,
            self.affine,
        ))
    }
}

// ── Embedding ─────────────────────────────────────────────────────────────

/// Simple embedding lookup table.
///
/// Carries the NEFTune noise scale as a property, the same way [`Linear`]
/// carries its adapter: it is a thing that happens to this layer's output, and
/// putting it here keeps every architecture from having to know about it.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Param<Array>,
    /// NEFTune noise scale, when training with it. See [`Embedding::forward`].
    pub neftune_alpha: Option<f32>,
    /// Set when `weight` is packed for MLX's quantized matmul, as a
    /// [`Linear`]'s is: a lookup unpacks only the rows it gathers, and a tied
    /// head ([`Embedding::as_linear`]) runs the quantized matmul over the
    /// packed words, a quarter of the bytes a dense table reads each step.
    ///
    /// Boxed: a table is a handful per model, and the embedding encoders
    /// hold several inline.
    pub quant: Option<Box<LinearQuant>>,
}

impl Embedding {
    pub fn new(num_embeddings: i32, dims: i32) -> Result<Self, Exception> {
        let scale = f32::sqrt(1.0 / dims as f32);
        let weight = random::uniform_range(
            -scale,
            scale,
            &[num_embeddings, dims],
            super::Dtype::Float32,
        );
        Ok(Self {
            weight: Param::new(weight),
            neftune_alpha: None,
            quant: None,
        })
    }

    /// Look up `x`, adding NEFTune noise when [`Embedding::neftune_alpha`] is set.
    ///
    /// NEFTune (Jain et al., 2023) adds `U(-mag, mag)` to the embedding output
    /// during training, with `mag = alpha / sqrt(seq_len * dims)`. This is the
    /// same point the method's reference implementation injects at, on the
    /// embedding module's output: for Gemma that means the noise goes in *before* the
    /// `sqrt(hidden_size)` scale and gets multiplied up with everything else.
    ///
    /// Only the token-embedding layer should carry an alpha. A tied LM head
    /// goes through [`Embedding::as_linear`], which never adds noise.
    pub fn forward(&self, x: &Array) -> Array {
        // MLX >= 0.32 raises "[gather] Cannot calculate VJP with respect to
        // indices" when token indices sit inside the grad trace; the lookup
        // must never be differentiated w.r.t. its indices.
        let indices = x.stop_gradient();
        let embedded = match &self.quant {
            Some(quant) => {
                // Gather the packed rows with their scales, unpack just those.
                let rows = self.weight.value.take_axis(&indices, 0);
                let scales = quant.scales.take_axis(&indices, 0);
                let biases = quant.biases.as_ref().map(|b| b.take_axis(&indices, 0));
                rows.dequantize_mode(
                    &scales,
                    biases.as_ref(),
                    quant.params.group_size,
                    quant.params.bits,
                    quant.params.mode,
                )
                .as_dtype(quant.dtype.as_i32())
            }
            None => fp8_weight_for_compute(&self.weight.value).take_axis(&indices, 0),
        };
        match self.neftune_alpha {
            Some(alpha) if alpha > 0.0 => add_neftune_noise(&embedded, alpha),
            _ => embedded,
        }
    }

    pub fn as_linear(&self, x: &Array) -> Array {
        let Some(quant) = &self.quant else {
            crate::activation_stats::observe_matmul(&self.weight.value, x);
            return linear_forward_array(x, &self.weight.value, None);
        };
        // The kernel takes the activations in the dtype the table had.
        let x = if x.dtype() == quant.dtype {
            x.clone()
        } else {
            x.as_dtype(quant.dtype.as_i32())
        };
        quant.project(&x, &self.weight.value)
    }

    /// The table as a dense `[rows, dims]` array, unpacked if it is packed.
    pub fn dense_weight(&self) -> Array {
        match &self.quant {
            Some(quant) => self
                .weight
                .value
                .dequantize_mode(
                    &quant.scales,
                    quant.biases.as_ref(),
                    quant.params.group_size,
                    quant.params.bits,
                    quant.params.mode,
                )
                .as_dtype(quant.dtype.as_i32()),
            None => fp8_weight_for_compute(&self.weight.value),
        }
    }
}

/// Add NEFTune uniform noise to an embedding output.
///
/// The noise is drawn in `embedded`'s own dtype. Drawing it in f32 against a
/// bf16 checkpoint promotes the sum, and MLX carries that promotion through
/// every op downstream, so the whole forward silently runs in f32 for the rest
/// of the model.
fn add_neftune_noise(embedded: &Array, alpha: f32) -> Array {
    let shape = embedded.shape();
    let dims = shape[shape.len() - 1] as f32;
    let seq_len = shape[shape.len() - 2] as f32;
    let magnitude = alpha / (seq_len * dims).sqrt();
    let noise = random::uniform_range(-magnitude, magnitude, shape, embedded.dtype());
    embedded.add(&noise)
}

// The parameter tree is the table alone (`weight`); a packed table's scales
// travel with it in `quant`, as a `Linear`'s do. Written out, not generated by
// `impl_module_params!`, because the walk for embeddings ends here: an
// embedding is the leaf [`VisitLinears::visit_embeddings_mut`] reports.
impl super::ModuleParameters for Embedding {
    fn num_parameters(&self) -> usize {
        super::Parameter::count_params(&self.weight)
    }

    fn parameters(&self) -> super::ModuleParamRef<'_> {
        let mut out = std::collections::BTreeMap::new();
        super::Parameter::collect_params(&self.weight, "weight", &mut out);
        out
    }

    fn trainable_parameters(&self) -> super::ModuleParamRef<'_> {
        let mut out = std::collections::BTreeMap::new();
        super::Parameter::collect_trainable_params(&self.weight, "weight", &mut out);
        out
    }

    fn parameters_mut(&mut self) -> super::ModuleParamMut<'_> {
        let mut out = std::collections::BTreeMap::new();
        super::Parameter::collect_params_mut(&mut self.weight, "weight", &mut out);
        out
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        super::Parameter::freeze_params(&mut self.weight, recursive);
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        super::Parameter::unfreeze_params(&mut self.weight, recursive);
    }

    fn all_frozen(&self) -> Option<bool> {
        super::Parameter::all_params_frozen(&self.weight)
    }

    fn any_frozen(&self) -> Option<bool> {
        super::Parameter::any_param_frozen(&self.weight)
    }
}

impl super::VisitLinears for Embedding {
    fn visit_linears_mut(&mut self, _prefix: &str, _f: &mut dyn FnMut(&str, &mut Linear)) {}

    fn visit_embeddings_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut Embedding)) {
        f(prefix, self);
    }
}

// ── Conv1d ────────────────────────────────────────────────────────────────

/// 1D convolution layer.
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Param<Array>,
    pub bias: Param<Option<Array>>,
    pub stride: i32,
    pub padding: i32,
    pub dilation: i32,
    pub groups: i32,
}

impl Conv1d {
    pub const DEFAULT_BIAS: bool = true;
    pub const DEFAULT_STRIDE: i32 = 1;
    pub const DEFAULT_PADDING: i32 = 0;
    pub const DEFAULT_DILATION: i32 = 1;
    pub const DEFAULT_GROUPS: i32 = 1;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: i32,
        out_channels: i32,
        kernel_size: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
        with_bias: bool,
    ) -> Self {
        let scale = f32::sqrt(1.0 / (in_channels * kernel_size) as f32);
        // weight shape: [out_channels, kernel_size, in_channels/groups]
        let weight = random::uniform_range(
            -scale,
            scale,
            &[out_channels, kernel_size, in_channels / groups],
            super::Dtype::Float32,
        );
        let bias = if with_bias {
            Some(ops::zeros(&[out_channels], super::Dtype::Float32))
        } else {
            None
        };
        Self {
            weight: Param::new(weight),
            bias: Param::new(bias),
            stride,
            padding,
            dilation,
            groups,
        }
    }

    pub fn forward(&self, x: &Array) -> Array {
        let y = ops::conv1d(
            x,
            &self.weight.value,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        );
        match &self.bias.value {
            Some(b) => y.add(b),
            None => y,
        }
    }
}

crate::impl_module_params!(Conv1d; weight, bias);

/// Builder for [`Conv1d`].
pub struct Conv1dBuilder {
    in_ch: i32,
    out_ch: i32,
    kernel: i32,
    bias: bool,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
}

impl Conv1dBuilder {
    pub fn new(in_ch: i32, out_ch: i32, kernel: i32) -> Self {
        Self {
            in_ch,
            out_ch,
            kernel,
            bias: Conv1d::DEFAULT_BIAS,
            stride: Conv1d::DEFAULT_STRIDE,
            padding: Conv1d::DEFAULT_PADDING,
            dilation: Conv1d::DEFAULT_DILATION,
            groups: Conv1d::DEFAULT_GROUPS,
        }
    }
    pub fn bias(mut self, b: bool) -> Self {
        self.bias = b;
        self
    }
    pub fn stride(mut self, s: i32) -> Self {
        self.stride = s;
        self
    }
    pub fn padding(mut self, p: i32) -> Self {
        self.padding = p;
        self
    }
    pub fn dilation(mut self, d: i32) -> Self {
        self.dilation = d;
        self
    }
    pub fn groups(mut self, g: i32) -> Self {
        self.groups = g;
        self
    }
    pub fn build(self) -> Result<Conv1d, Exception> {
        Ok(Conv1d::new(
            self.in_ch,
            self.out_ch,
            self.kernel,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.bias,
        ))
    }
}

// ── Vec<T> where T: ModuleParameters ─────────────────────────────────────

impl<T: ModuleParameters> ModuleParameters for Vec<T> {
    fn num_parameters(&self) -> usize {
        self.iter().map(|m| m.num_parameters()).sum()
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut out = BTreeMap::new();
        for (i, m) in self.iter().enumerate() {
            for (k, v) in m.parameters() {
                let full: Rc<str> = format!("{i}.{k}").into();
                out.insert(full, v);
            }
        }
        out
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut out = BTreeMap::new();
        for (i, m) in self.iter_mut().enumerate() {
            for (k, v) in m.parameters_mut() {
                let full: Rc<str> = format!("{i}.{k}").into();
                out.insert(full, v);
            }
        }
        out
    }

    /// Each element's own trainable set. The default would be every
    /// parameter, a frozen or packed base weight included, and a checkpointed
    /// layer differentiates whatever this reports.
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let mut out = BTreeMap::new();
        for (i, m) in self.iter().enumerate() {
            for (k, v) in m.trainable_parameters() {
                let full: Rc<str> = format!("{i}.{k}").into();
                out.insert(full, v);
            }
        }
        out
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        for m in self.iter_mut() {
            m.freeze_parameters(recursive);
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        for m in self.iter_mut() {
            m.unfreeze_parameters(recursive);
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        self.iter().fold(None, |acc, m| {
            super::combine_all_frozen(acc, m.all_frozen())
        })
    }

    fn any_frozen(&self) -> Option<bool> {
        self.iter().fold(None, |acc, m| {
            super::combine_any_frozen(acc, m.any_frozen())
        })
    }
}

// Boxing a large optional module changes its storage only. Preserve its
// parameter names and trainable subset just as VisitLinears does for Box.
impl<T: ModuleParameters> ModuleParameters for Box<T> {
    fn num_parameters(&self) -> usize {
        (**self).num_parameters()
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        (**self).parameters()
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        (**self).parameters_mut()
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        (**self).trainable_parameters()
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        (**self).freeze_parameters(recursive);
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        (**self).unfreeze_parameters(recursive);
    }

    fn all_frozen(&self) -> Option<bool> {
        (**self).all_frozen()
    }

    fn any_frozen(&self) -> Option<bool> {
        (**self).any_frozen()
    }
}

// ── Option<T> where T: ModuleParameters ──────────────────────────────────

impl<T: ModuleParameters> ModuleParameters for Option<T> {
    fn num_parameters(&self) -> usize {
        self.as_ref().map_or(0, |m| m.num_parameters())
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        self.as_ref().map_or(BTreeMap::new(), |m| m.parameters())
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        self.as_mut()
            .map_or(BTreeMap::new(), |m| m.parameters_mut())
    }

    /// The module's own trainable set; see `Vec<T>`'s.
    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        self.as_ref()
            .map_or(BTreeMap::new(), |m| m.trainable_parameters())
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        if let Some(m) = self.as_mut() {
            m.freeze_parameters(recursive);
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        if let Some(m) = self.as_mut() {
            m.unfreeze_parameters(recursive);
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        self.as_ref().and_then(|m| m.all_frozen())
    }

    fn any_frozen(&self) -> Option<bool> {
        self.as_ref().and_then(|m| m.any_frozen())
    }
}

// ── Module<&Array> impls for layer types ──────────────────────────────────
//
// These allow `Module::forward(&mut self.layer, x)?`, the call pattern used
// throughout the architecture files.

impl super::Module<&Array> for Linear {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(Linear::forward(self, x))
    }
    fn training_mode(&mut self, mode: bool) {
        self.set_adapter_training(mode);
    }
}

impl super::Module<&Array> for RmsNorm {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(RmsNorm::forward(self, x))
    }
    fn training_mode(&mut self, _mode: bool) {}
}

impl super::Module<&Array> for LayerNorm {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(LayerNorm::forward(self, x))
    }
    fn training_mode(&mut self, _mode: bool) {}
}

impl super::Module<&Array> for GroupNorm {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(GroupNorm::forward(self, x))
    }
    fn training_mode(&mut self, _mode: bool) {}
}

impl super::Module<&Array> for Embedding {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(Embedding::forward(self, x))
    }
    fn training_mode(&mut self, _mode: bool) {}
}

impl super::Module<&Array> for Conv1d {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(Conv1d::forward(self, x))
    }
    fn training_mode(&mut self, _mode: bool) {}
}

// ── Conv2d ────────────────────────────────────────────────────────────────

/// 2D convolution layer: `y = conv2d(x, W) + b`.
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Param<Array>,
    pub bias: Param<Option<Array>>,
    pub stride: [i32; 2],
    pub padding: [i32; 2],
    pub dilation: [i32; 2],
    pub groups: i32,
}

impl Conv2d {
    pub fn new(
        in_channels: i32,
        out_channels: i32,
        kernel_size: i32,
        stride: i32,
        padding: i32,
        with_bias: bool,
    ) -> Self {
        let scale = f32::sqrt(1.0 / (in_channels * kernel_size * kernel_size) as f32);
        let weight = random::uniform_range(
            -scale,
            scale,
            &[out_channels, kernel_size, kernel_size, in_channels],
            super::Dtype::Float32,
        );
        let bias = if with_bias {
            Some(random::uniform_range(
                -scale,
                scale,
                &[out_channels],
                super::Dtype::Float32,
            ))
        } else {
            None
        };
        Self {
            weight: Param::new(weight),
            bias: Param::new(bias),
            stride: [stride, stride],
            padding: [padding, padding],
            dilation: [1, 1],
            groups: 1,
        }
    }

    pub fn forward(&self, x: &Array) -> Array {
        let out = x.conv2d(
            &self.weight.value,
            self.stride[0],
            self.stride[1],
            self.padding[0],
            self.padding[1],
            self.dilation[0],
            self.dilation[1],
            self.groups,
        );
        match &self.bias.value {
            Some(b) => out.add(b),
            None => out,
        }
    }
}

crate::impl_module_params!(Conv2d; weight, bias);

impl super::Module<&Array> for Conv2d {
    type Output = Array;
    type Error = super::Exception;
    fn forward(&mut self, x: &Array) -> Result<Array, super::Exception> {
        Ok(Conv2d::forward(self, x))
    }
    fn training_mode(&mut self, _mode: bool) {}
}

/// Builder for [`Conv2d`].
pub struct Conv2dBuilder {
    in_channels: i32,
    out_channels: i32,
    kernel_size: i32,
    stride: i32,
    padding: i32,
    with_bias: bool,
}

impl Conv2dBuilder {
    pub fn new(in_channels: i32, out_channels: i32, kernel_size: i32) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride: 1,
            padding: 0,
            with_bias: true,
        }
    }
    pub fn stride(mut self, s: i32) -> Self {
        self.stride = s;
        self
    }
    pub fn padding(mut self, p: i32) -> Self {
        self.padding = p;
        self
    }
    pub fn bias(mut self, b: bool) -> Self {
        self.with_bias = b;
        self
    }
    pub fn build(self) -> Result<Conv2d, super::Exception> {
        Ok(Conv2d::new(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.with_bias,
        ))
    }
}

impl super::builder::Builder<Conv2d> for Conv2dBuilder {
    type Error = super::Exception;
    fn build(self) -> Result<Conv2d, Self::Error> {
        Conv2dBuilder::build(self)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Dtype, random};
    use super::*;

    fn values(a: &Array) -> Vec<f32> {
        let mut a = a.as_dtype(super::super::Dtype::Float32.as_i32());
        a.eval();
        let n = a.size();
        let v = a.to_f32_vec(n).expect("readable");
        crate::check_unobserved_error().expect("no bridge error");
        v
    }

    /// `torch.nn.GroupNorm(groups, channels)` over a channels-last
    /// `[batch, spatial..., channels]` input, in f64: group `g` is the
    /// consecutive channels `g·C/G ..< (g+1)·C/G`, normalized over those
    /// channels at every spatial position, then scaled per channel.
    fn torch_group_norm(
        x: &[f32],
        (batch, spatial, channels, groups): (usize, usize, usize, usize),
        eps: f64,
        weight: &[f32],
        bias: &[f32],
    ) -> Vec<f64> {
        let per = channels / groups;
        let mut out = vec![0.0; x.len()];
        for b in 0..batch {
            for g in 0..groups {
                let idx = |s: usize, c: usize| (b * spatial + s) * channels + g * per + c;
                let n = (spatial * per) as f64;
                let mean: f64 = (0..spatial)
                    .flat_map(|s| (0..per).map(move |c| (s, c)))
                    .map(|(s, c)| x[idx(s, c)] as f64)
                    .sum::<f64>()
                    / n;
                let var: f64 = (0..spatial)
                    .flat_map(|s| (0..per).map(move |c| (s, c)))
                    .map(|(s, c)| (x[idx(s, c)] as f64 - mean).powi(2))
                    .sum::<f64>()
                    / n;
                for s in 0..spatial {
                    for c in 0..per {
                        let ch = g * per + c;
                        out[idx(s, c)] = (x[idx(s, c)] as f64 - mean) / (var + eps).sqrt()
                            * weight[ch] as f64
                            + bias[ch] as f64;
                    }
                }
            }
        }
        out
    }

    /// Loaded checkpoints are PyTorch's, and PyTorch's groups are consecutive
    /// channels. MLX's own default layout interleaves them (channel `c`
    /// joins group `c % G`), which normalizes a PyTorch-trained network's
    /// activations over the wrong sets.
    #[test]
    fn group_norm_groups_consecutive_channels() {
        random::seed(21);
        let (batch, h, w, channels, groups) = (2usize, 3usize, 4usize, 8usize, 4usize);
        let x = random::uniform_range(
            -2.0,
            3.0,
            &[batch as i32, h as i32, w as i32, channels as i32],
            Dtype::Float32,
        );
        let weight: Vec<f32> = (0..channels).map(|c| 0.5 + 0.25 * c as f32).collect();
        let bias: Vec<f32> = (0..channels).map(|c| 0.1 * c as f32 - 0.3).collect();

        let mut norm = GroupNormBuilder::new(groups as i32, channels as i32)
            .build()
            .expect("build");
        norm.weight.value = Some(Array::from_f32_slice(&weight, &[channels as i32]));
        norm.bias.value = Some(Array::from_f32_slice(&bias, &[channels as i32]));
        let want = torch_group_norm(
            &values(&x),
            (batch, h * w, channels, groups),
            1e-5,
            &weight,
            &bias,
        );
        let got = values(&norm.forward(&x));
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!((w - *g as f64).abs() < 1e-4, "element {i}: {g} vs {w}");
        }
    }

    #[test]
    fn packed_decode_matches_individual_rows_for_linear_and_tied_head() {
        random::seed(3201);
        for (dtype, bits) in [(Dtype::Bfloat16, 4), (Dtype::Float16, 8)] {
            let mut layer = Linear::new(1024, 2048, false).unwrap();
            layer.weight.value = layer.weight.value.as_dtype(dtype.as_i32());
            layer
                .quantize(QuantParams {
                    bits,
                    ..QuantParams::defaults_for(QuantizedMode::Affine)
                })
                .unwrap();
            let table = Embedding {
                weight: layer.weight.clone(),
                quant: layer.quant.clone().map(Box::new),
                neftune_alpha: None,
            };
            let x = random::normal(&[8, 1, 1024], dtype);
            let expected: Vec<_> = (0..8)
                .flat_map(|i| {
                    let row = x.slice(&[i, 0, 0], &[i + 1, 1, 1024]);
                    values(&layer.forward(&row))
                })
                .collect();
            assert!(expected.iter().all(|v| v.is_finite()));
            for batch in [2, 3, 4, 8] {
                let input = x.slice(&[0, 0, 0], &[batch, 1, 1024]);
                for out in [layer.forward(&input), table.as_linear(&input)] {
                    assert_eq!(out.shape(), &[batch, 1, 2048]);
                    let actual = values(&out);
                    let error = actual.iter().zip(&expected).position(|(a, b)| a != b);
                    assert_eq!(
                        error, None,
                        "{bits}-bit batch {batch} first differing logit"
                    );
                }
            }
        }
    }

    #[test]
    fn tp_shard_column_and_row_match_dense_and_quantized() {
        random::seed(71);
        let group = Arc::new(
            crate::distributed::Group::init(false)
                .expect("single-rank distributed group initializes"),
        );
        let x = random::normal(&[2, 128], Dtype::Float32);

        // 1. Dense + quantized 2-rank simulated Column + Row parity (MLP pattern).
        let w1 = Linear::new(128, 256, true).unwrap();
        let w2 = Linear::new(256, 128, true).unwrap();
        let ref_out = w2.forward(&w1.forward(&x));
        ref_out.eval();

        for quantize in [false, true] {
            let mut full_w1 = w1.clone();
            let mut full_w2 = w2.clone();
            if quantize {
                full_w1
                    .quantize(QuantParams::defaults_for(QuantizedMode::Affine))
                    .unwrap();
                full_w2
                    .quantize(QuantParams::defaults_for(QuantizedMode::Affine))
                    .unwrap();
            }
            let q_ref = full_w2.forward(&full_w1.forward(&x));
            q_ref.eval();

            let mut w1_r0 = full_w1.clone();
            let mut w1_r1 = full_w1.clone();
            w1_r0.shard_column_slice(0, 2).unwrap();
            w1_r1.shard_column_slice(1, 2).unwrap();

            let mut w2_r0 = full_w2.clone();
            let mut w2_r1 = full_w2.clone();
            w2_r0.shard_row_slice(0, 2).unwrap();
            w2_r1.shard_row_slice(1, 2).unwrap();

            let h0 = w1_r0.forward(&x);
            let h1 = w1_r1.forward(&x);
            // Row-parallel outputs partial matmuls (bias only added once after all_sum).
            let p0 = w2_r0.forward_local(&h0, None);
            let p1 = w2_r1.forward_local(&h1, None);
            let mut combined = p0.add(&p1);
            if let Some(b) = w2_r0.bias.value.as_ref() {
                combined = combined.add(b);
            }
            combined.eval();

            let diff = combined.subtract(&q_ref).abs().max(None).item_f32();
            assert!(
                diff <= 1e-4,
                "quantize={quantize} 2-rank TP parity max diff={diff}"
            );

            // Single-rank Group::init(false) attachment preserves exact output and disables weight shortcuts.
            let mut s1 = full_w1.clone();
            let mut s2 = full_w2.clone();
            s1.shard_column(Arc::clone(&group)).unwrap();
            s2.shard_row(Arc::clone(&group)).unwrap();
            assert!(s1.plain_weight().is_none());
            assert!(s1.effective_weight().is_none());
            assert!(s2.plain_weight().is_none());
            assert!(s2.effective_weight().is_none());
            let g_out = s2.forward(&s1.forward(&x));
            g_out.eval();
            let g_diff = g_out.subtract(&q_ref).abs().max(None).item_f32();
            assert!(g_diff <= 1e-5, "single-rank Group TP diff={g_diff}");
        }

        // 2. Non-power-of-two 3-bit packing row/column sharding parity across 2 ranks.
        let params_3bit = QuantParams {
            group_size: 64,
            bits: 3,
            mode: QuantizedMode::Affine,
        };
        let mut q3_w1 = w1.clone();
        let mut q3_w2 = w2.clone();
        q3_w1.quantize(params_3bit).unwrap();
        q3_w2.quantize(params_3bit).unwrap();
        assert_eq!(q3_w2.shape(), (128, 256));
        let q3_ref = q3_w2.forward(&q3_w1.forward(&x));
        q3_ref.eval();

        let mut w1_r0 = q3_w1.clone();
        let mut w1_r1 = q3_w1;
        w1_r0.shard_column_slice(0, 2).unwrap();
        w1_r1.shard_column_slice(1, 2).unwrap();
        let mut w2_r0 = q3_w2.clone();
        let mut w2_r1 = q3_w2;
        w2_r0.shard_row_slice(0, 2).unwrap();
        w2_r1.shard_row_slice(1, 2).unwrap();
        let h0 = w1_r0.forward(&x);
        let h1 = w1_r1.forward(&x);
        let p0 = w2_r0.forward_local(&h0, None);
        let p1 = w2_r1.forward_local(&h1, None);
        let mut combined = p0.add(&p1);
        if let Some(b) = w2_r0.bias.value.as_ref() {
            combined = combined.add(b);
        }
        combined.eval();
        let q3_diff = combined.subtract(&q3_ref).abs().max(None).item_f32();
        assert!(q3_diff <= 1e-4, "3-bit 2-rank TP parity diff={q3_diff}");
    }

    /// A half-precision activation stays half precision through the layer,
    /// with the statistics taken in f32 and values matching an f32 reference.
    #[test]
    fn group_norm_keeps_a_half_precision_dtype() {
        random::seed(22);
        let x_f32 = random::uniform_range(-2.0, 3.0, &[2, 3, 4, 8], Dtype::Float32);
        let x_bf16 = x_f32.as_dtype(Dtype::Bfloat16.as_i32());
        // Fresh parameters are f32, a loaded checkpoint's are the activations'.
        for params in [Dtype::Float32, Dtype::Bfloat16] {
            let mut norm = GroupNorm::new(4, 8, 1e-5, true);
            let mut ref_norm = GroupNorm::new(4, 8, 1e-5, true);
            let w_f32 = norm
                .weight
                .value
                .as_ref()
                .unwrap()
                .as_dtype(Dtype::Float32.as_i32());
            let b_f32 = norm
                .bias
                .value
                .as_ref()
                .unwrap()
                .as_dtype(Dtype::Float32.as_i32());
            ref_norm.weight.value = Some(w_f32);
            ref_norm.bias.value = Some(b_f32);
            norm.weight.value = norm
                .weight
                .value
                .take()
                .map(|w| w.as_dtype(params.as_i32()));
            norm.bias.value = norm.bias.value.take().map(|b| b.as_dtype(params.as_i32()));

            let y = norm.forward(&x_bf16);
            assert_eq!(y.dtype(), Dtype::Bfloat16, "{params:?} parameters");
            let y_ref = ref_norm.forward(&x_f32);
            let got = values(&y);
            let expected = values(&y_ref);
            assert_eq!(got.len(), expected.len());
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 0.05,
                "{params:?} parameters: group_norm bf16 vs f32 max_diff={max_diff}"
            );
        }
    }
}
