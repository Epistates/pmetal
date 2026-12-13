#![allow(unsafe_code)]

// Layer types, activations and autograd, under one `nn` path.
pub use super::layers::{
    Conv1d, Conv1dBuilder, Conv2d, Conv2dBuilder, Embedding, GroupNorm, GroupNormBuilder,
    LayerNorm, LayerNormBuilder, Linear, LinearBuilder, RmsNorm, RmsNormBuilder, WeightlessRmsNorm,
};

use super::{Array, Exception};

pub fn softplus(a: &Array) -> Array {
    a.softplus()
}
pub fn sigmoid(a: &Array) -> Array {
    a.sigmoid()
}
pub fn relu(a: &Array) -> Array {
    a.relu()
}
/// **Exact** GELU, `x·Φ(x)`:
///
/// ```text
///     0.5 * x * (1 + erf(x / √2))
/// ```
///
/// What MLX's `nn.gelu`, PyTorch's `nn.GELU()` and HuggingFace's
/// `ACT2FN["gelu"]` (`GELUActivation`) compute, so this is the one a reference
/// config saying `hidden_act: "gelu"` means. The two approximations are not
/// substitutes at parity tolerances: [`gelu_tanh_approximate`] is ~1.5e-4 off
/// and [`gelu_fast_approximate`] ~1.9e-2. Configs name those explicitly
/// (`"gelu_pytorch_tanh"`, `"quick_gelu"`).
///
/// All three GELUs here are evaluated in f32, and a bf16/f16 input comes back
/// as f32.
pub fn gelu(a: &Array) -> Array {
    a.gelu()
}
/// Exact GELU under the name the GELU audit gave it; identical to [`gelu`].
pub fn gelu_erf(a: &Array) -> Array {
    a.gelu()
}
/// GELU tanh approximation, MLX's `nn.gelu_approx` and PyTorch's
/// `GELU(approximate="tanh")`; HuggingFace's `"gelu_pytorch_tanh"` /
/// `"gelu_new"`:
///
/// ```text
///     0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
/// ```
pub fn gelu_tanh_approximate(a: &Array) -> Array {
    a.gelu_approx()
}
/// GELU sigmoid approximation, MLX's `nn.gelu_fast_approx` and HuggingFace's
/// `"quick_gelu"` (`QuickGELUActivation`, OpenAI CLIP):
///
/// ```text
///     x * sigmoid(1.702 * x)
/// ```
pub fn gelu_fast_approximate(a: &Array) -> Array {
    a.gelu_fast_approx()
}
pub fn silu(a: &Array) -> Array {
    a.silu()
}
/// Log-sigmoid: `log(sigmoid(x)) = -softplus(-x)`.
pub fn log_sigmoid(a: &Array) -> Array {
    a.negative().softplus().negative()
}
pub fn log_softmax(a: &Array, axis: i32) -> Array {
    a.log_softmax(axis)
}
pub fn softmax(a: &Array, axis: i32) -> Array {
    a.softmax(axis)
}
pub fn leaky_relu(a: &Array, neg_slope: f32) -> Array {
    a.leaky_relu(neg_slope)
}

/// Compute `(loss, gradients)` via callback-based autograd — explicit-array form.
///
/// `loss_fn` receives `[params..., inputs...]` as a flat slice and must
/// return a scalar loss array.  Gradients are computed w.r.t. the first
/// `params.len()` arrays.
///
/// This is a thin shim over the bridge `value_and_grad` function; it never
/// returns `Err`.
pub fn value_and_grad_explicit<F>(
    loss_fn: F,
    params: &[Array],
    inputs: &[Array],
) -> Result<(Array, Vec<Array>), Exception>
where
    F: FnMut(&[Array]) -> Array,
{
    Ok(crate::inline_array::value_and_grad(loss_fn, params, inputs))
}

/// Closure-returning form of `value_and_grad` over a module's parameters.
///
/// ```
/// use pmetal_runtime::compat::{Array, Exception, ModuleParameters, Param, nn};
/// use pmetal_runtime::impl_module_params;
///
/// struct Linear {
///     w: Param<Array>,
/// }
/// impl_module_params!(Linear; w);
///
/// fn loss_fn(m: &mut Linear, x: &Array) -> Result<Array, Exception> {
///     Ok(m.w.multiply(x).sum(None))
/// }
///
/// let mut model = Linear {
///     w: Param::new(Array::from_slice(&[3.0f32], &[1])),
/// };
/// let inputs = Array::from_slice(&[2.0f32], &[1]);
/// let mut vag = nn::value_and_grad(loss_fn);
/// let (loss, grads) = vag(&mut model, &inputs)?;
/// assert!((loss.item::<f32>() - 6.0).abs() < 1e-5);
/// assert!((grads["w"].item::<f32>() - 2.0).abs() < 1e-5);
/// # Ok::<(), Exception>(())
/// ```
///
/// - `loss_fn` takes `(&mut M, T)` and returns `Result<Array, Exception>`.
/// - The returned closure accepts `(&mut M, T)` and returns
///   `Result<(Array, FlattenedModuleParam), Exception>`.
///
/// Trainable parameters are extracted from `M` before autograd, the
/// bridge computes gradients, and the result is re-keyed into a
/// `FlattenedModuleParam` with the same names.
pub fn value_and_grad<M, T, F>(
    mut loss_fn: F,
) -> impl FnMut(&mut M, T) -> Result<(Array, super::FlattenedModuleParam), super::Exception>
where
    M: super::ModuleParameters,
    F: FnMut(&mut M, T) -> Result<Array, super::Exception>,
{
    move |model: &mut M, inputs: T| {
        use super::FlattenedModuleParam;
        use std::rc::Rc;

        // 1. Snapshot trainable parameter values — stable key order.
        let flat: FlattenedModuleParam = {
            let tree = model.trainable_parameters();
            let mut out = FlattenedModuleParam::new();
            super::flatten_nested_ref_owned(&tree, "", &mut out);
            out
        };
        let keys: Vec<Rc<str>> = flat.keys().cloned().collect();
        let param_arrays: Vec<Array> = keys.iter().map(|k| flat[k].clone()).collect();
        let n_params = param_arrays.len();

        // 2. Wrap inputs in an Option so the inner closure can move them out
        //    exactly once (MLX calls the callback once per value_and_grad call).
        let mut inputs_slot: Option<T> = Some(inputs);

        // SAFETY: both `model` and `loss_fn` outlive the `flat_loss` closure —
        // they all live on the same call frame.  `flat_loss` is consumed
        // synchronously by `value_and_grad` before this function returns.
        let model_ptr: *mut M = model as *mut M;
        let loss_fn_ptr: *mut F = &mut loss_fn as *mut F;
        let keys_snap: Vec<Rc<str>> = keys.clone();
        // The loss function's error, handed back once autograd returns: the
        // callback has to produce an array, and a NaN in its place would
        // reach the caller as a loss with the reason gone.
        let mut failure: Option<super::Exception> = None;
        let failure_ptr: *mut Option<super::Exception> = &mut failure;

        let flat_loss = move |all_arrays: &[Array]| -> Array {
            let model_mut = unsafe { &mut *model_ptr };
            let loss_fn_mut = unsafe { &mut *loss_fn_ptr };

            // Update the model's trainable params with the autograd arrays.
            {
                let mut pm = model_mut.parameters_mut();
                for (key, arr) in keys_snap.iter().zip(all_arrays[..n_params].iter()) {
                    super::update_trainable_param(&mut pm, key, arr.clone());
                }
            }

            // Consume inputs from the slot (called exactly once by bridge).
            let inp = inputs_slot
                .take()
                .expect("value_and_grad callback called more than once");
            match loss_fn_mut(model_mut, inp) {
                Ok(loss) => loss,
                Err(e) => {
                    unsafe { *failure_ptr = Some(e) };
                    Array::from_f32(f32::NAN)
                }
            }
        };

        // 3. Run bridge autograd (no extra "input" arrays — all captured).
        let (loss, grad_arrays) =
            crate::inline_array::value_and_grad(flat_loss, &param_arrays, &[]);
        if let Some(e) = failure {
            return Err(e);
        }

        // 4. Re-key gradients into FlattenedModuleParam.
        let grads: FlattenedModuleParam = keys.into_iter().zip(grad_arrays).collect();

        Ok((loss, grads))
    }
}

/// `value_and_grad` over a flattened, named parameter map.
///
/// Takes a closure `loss_fn(params: FlattenedModuleParam, inputs: T) -> Result<Vec<Array>>`
/// and returns a closure that computes `(values, grad_map)` via autograd over
/// the flattened param map.
///
/// The returned closure signature:
/// ```
/// use pmetal_runtime::compat::{Array, Exception, FlattenedModuleParam, nn::keyed_value_and_grad};
/// use std::rc::Rc;
///
/// fn loss_fn(params: FlattenedModuleParam, x: Array) -> Result<Vec<Array>, Exception> {
///     Ok(vec![params["w"].multiply(&x).sum(None)])
/// }
///
/// let mut params = FlattenedModuleParam::new();
/// params.insert(Rc::from("w"), Array::from_slice(&[3.0f32], &[1]));
/// let inputs = Array::from_slice(&[2.0f32], &[1]);
/// let mut vg = keyed_value_and_grad(loss_fn);
/// let (values, grads_map) = vg(params, inputs)?;
/// assert!((values[0].item::<f32>() - 6.0).abs() < 1e-5);
/// assert!((grads_map["w"].item::<f32>() - 2.0).abs() < 1e-5);
/// # Ok::<(), Exception>(())
/// ```
pub fn keyed_value_and_grad<T, F>(
    mut loss_fn: F,
) -> impl FnMut(
    super::FlattenedModuleParam,
    T,
) -> Result<(Vec<super::Array>, super::FlattenedModuleParam), super::Exception>
where
    T: 'static,
    F: FnMut(super::FlattenedModuleParam, T) -> Result<Vec<super::Array>, super::Exception>,
{
    move |params: super::FlattenedModuleParam, inputs: T| {
        use super::FlattenedModuleParam;
        use std::rc::Rc;

        // Stable key order.
        let keys: Vec<Rc<str>> = params.keys().cloned().collect();
        let param_arrays: Vec<super::Array> = keys.iter().map(|k| params[k].clone()).collect();
        let n_params = param_arrays.len();

        let mut inputs_slot: Option<T> = Some(inputs);

        // SAFETY: params_ptr and loss_fn_ptr live for the duration of the
        // synchronous call to crate::inline_array::value_and_grad.
        let loss_fn_ptr: *mut F = &mut loss_fn as *mut F;
        let keys_snap: Vec<Rc<str>> = keys.clone();
        // As in `value_and_grad`: the loss function's error, returned after.
        let mut failure: Option<super::Exception> = None;
        let failure_ptr: *mut Option<super::Exception> = &mut failure;
        // Preserve any auxiliary outputs returned alongside the scalar loss.
        let mut aux_outputs: Vec<super::Array> = Vec::new();
        let aux_ptr: *mut Vec<super::Array> = &mut aux_outputs;

        let flat_loss = move |all_arrays: &[super::Array]| -> super::Array {
            let loss_fn_mut = unsafe { &mut *loss_fn_ptr };

            // Re-build keyed param map from autograd arrays.
            let param_map: FlattenedModuleParam = keys_snap
                .iter()
                .cloned()
                .zip(all_arrays[..n_params].iter().cloned())
                .collect();

            let inp = inputs_slot
                .take()
                .expect("keyed_value_and_grad callback called more than once");

            match loss_fn_mut(param_map, inp) {
                Ok(mut vals) => {
                    if vals.is_empty() {
                        unsafe {
                            *failure_ptr = Some(super::Exception::custom(
                                "keyed_value_and_grad: loss function returned empty output vec",
                            ));
                        }
                        super::Array::from_f32(f32::NAN)
                    } else {
                        let loss = vals.remove(0);
                        if !vals.is_empty() {
                            unsafe { *aux_ptr = vals };
                        }
                        loss
                    }
                }
                Err(e) => {
                    unsafe { *failure_ptr = Some(e) };
                    super::Array::from_f32(f32::NAN)
                }
            }
        };

        // Bridge autograd: gradients w.r.t. param_arrays.
        let (loss_val, grad_arrays) =
            crate::inline_array::value_and_grad(flat_loss, &param_arrays, &[]);
        if let Some(e) = failure {
            return Err(e);
        }

        // Re-key gradients.
        let grads: FlattenedModuleParam = keys.into_iter().zip(grad_arrays).collect();

        let mut outputs = Vec::with_capacity(1 + aux_outputs.len());
        outputs.push(loss_val);
        outputs.extend(aux_outputs);
        Ok((outputs, grads))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::Dtype;

    /// `0.5·x·(1 + erf(x/√2))` at f64 precision, from
    /// `0.5*x*(1+math.erf(x/math.sqrt(2)))`.
    const GELU_ERF_TABLE: [(f32, f64); 10] = [
        (-4.0, -0.000_126_685),
        (-2.0, -0.045_500_264),
        (-1.0, -0.158_655_254),
        (-0.5, -0.154_268_769),
        (0.0, 0.0),
        (0.5, 0.345_731_231),
        (1.0, 0.841_344_746),
        (2.0, 1.954_499_736),
        (4.0, 3.999_873_315),
        (7.0, 7.0),
    ];

    fn probe() -> (Array, usize) {
        let xs: Vec<f32> = GELU_ERF_TABLE.iter().map(|&(x, _)| x).collect();
        let n = xs.len();
        (Array::from_f32_slice(&xs, &[n as i32]), n)
    }

    fn values(mut a: Array, n: usize) -> Vec<f32> {
        a.eval();
        let out = a.to_f32_vec(n).expect("to_f32_vec");
        crate::check_unobserved_error().expect("bridge error");
        out
    }

    /// `gelu` is MLX's `nn.gelu` / PyTorch's `nn.GELU()`: the exact erf
    /// definition. It used to be the sigmoid approximation, which is what
    /// `quick_gelu` means, not `gelu`.
    #[test]
    fn gelu_is_the_exact_erf_definition() {
        let (x, n) = probe();
        for (name, f) in [
            ("gelu", gelu as fn(&Array) -> Array),
            ("gelu_erf", gelu_erf),
        ] {
            let got = values(f(&x), n);
            for (i, &(x, want)) in GELU_ERF_TABLE.iter().enumerate() {
                assert!(
                    (got[i] as f64 - want).abs() < 1e-6,
                    "{name}({x}) = {}, want {want}",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn gelu_tanh_approximate_is_the_tanh_formula() {
        let (x, n) = probe();
        let got = values(gelu_tanh_approximate(&x), n);
        for (i, &(x, _)) in GELU_ERF_TABLE.iter().enumerate() {
            let x = x as f64;
            let k = (2.0 / std::f64::consts::PI).sqrt();
            let want = 0.5 * x * (1.0 + (k * (x + 0.044_715 * x.powi(3))).tanh());
            assert!(
                (got[i] as f64 - want).abs() < 1e-6,
                "gelu_tanh_approximate({x}) = {}, want {want}",
                got[i]
            );
        }
    }

    #[test]
    fn gelu_fast_approximate_is_the_sigmoid_formula() {
        let (x, n) = probe();
        let got = values(gelu_fast_approximate(&x), n);
        for (i, &(x, _)) in GELU_ERF_TABLE.iter().enumerate() {
            let x = x as f64;
            let want = x / (1.0 + (-1.702 * x).exp());
            assert!(
                (got[i] as f64 - want).abs() < 1e-6,
                "gelu_fast_approximate({x}) = {}, want {want}",
                got[i]
            );
        }
    }

    /// The two approximations are *not* interchangeable with exact GELU at
    /// parity tolerances. The sigmoid one is ~1.9e-2 off at x = -2 and the tanh
    /// one ~1.5e-4 off at x = -1, both orders of magnitude above the 1e-5 band a
    /// forward-pass parity test runs at. If this ever starts failing, one of
    /// these functions changed meaning and every `hidden_act` mapping needs
    /// re-checking.
    #[test]
    fn the_gelu_approximations_are_not_parity_substitutes() {
        let (x, n) = probe();
        for (name, approx, min_gap) in [
            ("gelu_fast_approximate", gelu_fast_approximate(&x), 1e-2_f64),
            ("gelu_tanh_approximate", gelu_tanh_approximate(&x), 1e-4),
        ] {
            let approx = values(approx, n);
            let worst = GELU_ERF_TABLE
                .iter()
                .zip(&approx)
                .map(|(&(_, want), &got)| (got as f64 - want).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                worst > min_gap,
                "{name} is within {worst:.3e} of exact gelu, closer than the \
                 documented {min_gap:.0e}; the doc comments on these functions \
                 are now misleading"
            );
        }
    }

    /// Activations that are not GELU keep a half-precision input's dtype: an
    /// f32 constant in the op would promote the layer's output, and MLX
    /// carries that through the rest of the model.
    #[test]
    fn the_other_activations_keep_a_half_precision_dtype() {
        let n = 33;
        let xs: Vec<f32> = (0..n).map(|i| -4.0 + 0.25 * i as f32).collect();
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            let x = Array::from_f32_slice(&xs, &[n as i32]).as_dtype(dtype.as_i32());
            for (name, f) in [
                ("relu", relu as fn(&Array) -> Array),
                ("silu", silu),
                ("sigmoid", sigmoid),
                ("softplus", softplus),
                ("log_sigmoid", log_sigmoid),
                ("leaky_relu", |a: &Array| leaky_relu(a, 0.1)),
            ] {
                let y = f(&x);
                assert_eq!(y.dtype(), dtype, "{name} on {dtype:?}");
                values(y, n);
            }
        }
    }

    /// `x` where positive, `slope·x` elsewhere, for any slope: `max(x,
    /// slope·x)` is that only up to a slope of 1.
    #[test]
    fn leaky_relu_is_x_above_zero_and_slope_times_x_below() {
        let xs = [-2.0_f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];
        let x = Array::from_f32_slice(&xs, &[7]);
        for slope in [0.01_f32, 0.2, 1.0, 2.5] {
            let got = values(leaky_relu(&x, slope), 7);
            for (&v, &g) in xs.iter().zip(&got) {
                let want = if v > 0.0 { v } else { slope * v };
                assert_eq!(g, want, "leaky_relu({v}, slope {slope})");
            }
        }
    }

    /// A bf16/f16 input is evaluated in f32 and comes back as f32, as these
    /// activations always have (their f32 constants promoted it). Keeping the
    /// input's dtype instead is a deliberate, separate decision: it moves Gemma
    /// 3 off transformers (see `gelu_family` in the bridge). The probe is dense
    /// so that computing in the input's dtype would differ somewhere.
    #[test]
    fn the_gelus_evaluate_a_half_precision_input_in_f32() {
        let n = 321;
        let xs: Vec<f32> = (0..n).map(|i| -8.0 + 0.05 * i as f32).collect();
        let x = Array::from_f32_slice(&xs, &[n as i32]);
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            let half = x.as_dtype(dtype.as_i32());
            let upcast = half.as_dtype(Dtype::Float32.as_i32());
            for (name, f) in [
                ("gelu", gelu as fn(&Array) -> Array),
                ("gelu_tanh_approximate", gelu_tanh_approximate),
                ("gelu_fast_approximate", gelu_fast_approximate),
            ] {
                let out = f(&half);
                assert_eq!(out.dtype(), Dtype::Float32, "{name} on {dtype:?}");
                assert_eq!(values(out, n), values(f(&upcast), n), "{name} on {dtype:?}");
            }
        }
    }

    #[test]
    fn keyed_value_and_grad_preserves_aux_and_errors_on_empty() {
        use std::collections::BTreeMap;
        use std::rc::Rc;

        let mut params = BTreeMap::new();
        params.insert(Rc::<str>::from("w"), Array::from_f32(3.0));

        let mut vg = keyed_value_and_grad(|p, ()| {
            let w = &p[&Rc::<str>::from("w")];
            let loss = w.multiply(w); // d/dw = 2w = 6
            let aux = w.mul_scalar(10.0);
            Ok(vec![loss, aux])
        });
        let (outs, grads) = vg(params.clone(), ()).expect("aux outputs preserved");
        assert_eq!(outs.len(), 2);
        outs[0].eval();
        outs[1].eval();
        assert!((outs[0].item_f32() - 9.0).abs() < 1e-5);
        assert!((outs[1].item_f32() - 30.0).abs() < 1e-5);
        let dw = &grads[&Rc::<str>::from("w")];
        dw.eval();
        assert!((dw.item_f32() - 6.0).abs() < 1e-5);

        let mut empty_vg = keyed_value_and_grad(|_p, ()| Ok(Vec::new()));
        assert!(empty_vg(params, ()).is_err());
    }

    #[test]
    fn dtype_promote_with_handles_signed_unsigned_pairs() {
        assert_eq!(Dtype::Uint8.promote_with(Dtype::Int8), Dtype::Int16);
        assert_eq!(Dtype::Uint16.promote_with(Dtype::Int16), Dtype::Int32);
        assert_eq!(Dtype::Uint32.promote_with(Dtype::Int32), Dtype::Int64);
        assert_eq!(Dtype::Uint64.promote_with(Dtype::Int64), Dtype::Float32);
        assert_eq!(Dtype::Float16.promote_with(Dtype::Bfloat16), Dtype::Float32);
        assert_eq!(Dtype::Int32.promote_with(Dtype::Float16), Dtype::Float16);
    }

    #[test]
    fn linear_training_mode_and_freeze_propagate_to_lora_adapter() {
        use crate::compat::{Linear, LoraAdapter, Module, ModuleParameters};

        let mut lin = Linear::new(4, 4, false).expect("linear");
        let mut adapter = LoraAdapter::new(4, 4, 2, 4.0, false).expect("adapter");
        adapter.dropout = 0.2;
        lin.adapter = Some(Box::new(adapter));

        lin.training_mode(false);
        assert!(!lin.adapter.as_ref().unwrap().training);
        lin.training_mode(true);
        assert!(lin.adapter.as_ref().unwrap().training);

        assert!(!lin.all_frozen().unwrap());
        assert_eq!(lin.trainable_parameters().len(), 2);
        lin.freeze_parameters(true);
        assert!(lin.all_frozen().unwrap());
        assert_eq!(lin.trainable_parameters().len(), 0);
        lin.unfreeze_parameters(true);
        assert!(!lin.any_frozen().unwrap());
        assert_eq!(lin.trainable_parameters().len(), 2);
    }
}
