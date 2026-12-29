//! Compiled step helpers for SFT / LoRA training loops.
//!
//! Two tiers wrap [`pmetal_runtime::CompiledFn`] (always constructed locally
//! inside [`TrainingLoop::run`](super::TrainingLoop::run) — never stored in a
//! `static`/`OnceLock` or on `TrainingLoop`, preserving `Send` moveability and
//! avoiding cross-DSO atexit hazards):
//!
//! - **Level 1 ([`CompiledStepOps`])**: shapeless fused elementwise/reduction
//!   kernels (`accum_add`, `sq_norm_step`, `clip_scalars`, `scale_grad`,
//!   `adamw_update`) reused across parameter shapes with automatic per-op eager
//!   fallback on any compile or runtime error.
//! - **Level 2 (`CompiledStepCache`)**: opt-in fixed-shape step compilation
//!   (`compile_step: true`) fusing the full post-backward optimization step
//!   (`norm_sq -> clip_scalars -> scale -> AdamW`) into a single MLX compiled
//!   graph (`shapeless = false`) in 100% safe Rust, automatically invalidated
//!   whenever `qat_activated` or `neftune_alpha` changes (or parameter shapes /
//!   groupings differ), with clean eager fallback on any trace error.
//!
//! Note: wrapping `value_and_grad(model_forward)` inside `CompiledFn` requires
//! a scoped (non-`'static`) `CompiledFn` constructor in `pmetal-runtime` since
//! `pmetal-trainer` enforces `-D unsafe-code`.

use pmetal_runtime::compat::{Dtype, Exception, ops};
use pmetal_runtime::optimizer::AdamWStepScalars;
use pmetal_runtime::{CompiledFn, InlineArray};

/// Reusable Level 1 shapeless compiled helpers for gradient accumulation,
/// global-norm clipping, scaling, and AdamW parameter updates.
pub struct CompiledStepOps {
    accum_add: Option<CompiledFn>,
    sq_norm_step: Option<CompiledFn>,
    clip_scalars: Option<CompiledFn>,
    scale_grad: Option<CompiledFn>,
    adamw_update: Option<CompiledFn>,
    last_adamw_scalars: Option<(AdamWStepScalars, [InlineArray; 7])>,
}

impl CompiledStepOps {
    /// Create a new set of Level 1 shapeless compiled step ops.
    pub fn new() -> Result<Self, Exception> {
        let f32_ = Dtype::Float32.as_i32();

        let accum_add = CompiledFn::new(1, true, move |inputs| {
            // inputs[0] = accumulated f32 grad, inputs[1] = micro-batch grad
            vec![inputs[0].add(&inputs[1].as_dtype(f32_))]
        })?;

        let sq_norm_step = CompiledFn::new(1, true, move |inputs| {
            // inputs[0] = running f32 norm_sq scalar, inputs[1] = grad tensor
            let sq = inputs[1].as_dtype(f32_).square().sum_all();
            vec![inputs[0].add(&sq)]
        })?;

        let clip_scalars = CompiledFn::new(3, true, |inputs| {
            // inputs[0] = count, inputs[1] = norm_sq, inputs[2] = max_norm
            let zero = InlineArray::from_f32(0.0);
            let one = InlineArray::from_f32(1.0);
            let eps = InlineArray::from_f32(1e-12);
            let has_tokens = inputs[0].gt(&zero);
            let safe_count = inputs[0].maximum(&one);
            let inv = ops::where_fn(&has_tokens, &one.divide(&safe_count), &zero);
            let norm_sum = inputs[1].sqrt();
            let safe_norm = norm_sum.maximum(&eps);
            let clip = inputs[2].divide(&safe_norm);
            let scale = inv.minimum(&clip);
            let grad_norm = norm_sum.multiply(&inv);
            vec![inv, scale, grad_norm]
        })?;

        let scale_grad = CompiledFn::new(1, true, |inputs| {
            // inputs[0] = gradient tensor, inputs[1] = scalar scale factor
            vec![inputs[0].multiply(&inputs[1])]
        })?;

        let adamw_update = CompiledFn::new(3, true, move |inputs| {
            // inputs: [weight, grad, m, v, decay, one_minus_beta1, beta2,
            //          one_minus_beta2, bias_correction2_sqrt, eps, step_size]
            let weight = inputs[0].as_dtype(f32_);
            let grad = inputs[1].as_dtype(f32_);
            let m = &inputs[2];
            let v = &inputs[3];
            let decay = &inputs[4];
            let one_minus_beta1 = &inputs[5];
            let beta2 = &inputs[6];
            let one_minus_beta2 = &inputs[7];
            let bc2_sqrt = &inputs[8];
            let eps = &inputs[9];
            let step_size = &inputs[10];

            let w_decayed = weight.multiply(decay);
            let m_new = m.add(&grad.subtract(m).multiply(one_minus_beta1));
            let v_new = v
                .multiply(beta2)
                .add(&grad.square().multiply(one_minus_beta2));
            let denom = v_new.sqrt().divide(bc2_sqrt).add(eps);
            let w_new = w_decayed.subtract(&m_new.divide(&denom).multiply(step_size));
            vec![w_new, m_new, v_new]
        })?;

        Ok(Self {
            accum_add: Some(accum_add),
            sq_norm_step: Some(sq_norm_step),
            clip_scalars: Some(clip_scalars),
            scale_grad: Some(scale_grad),
            adamw_update: Some(adamw_update),
            last_adamw_scalars: None,
        })
    }

    fn call_checked(
        slot: &mut Option<CompiledFn>,
        name: &str,
        inputs: &[&InlineArray],
        expected: usize,
    ) -> Result<Vec<InlineArray>, Exception> {
        let Some(compiled) = slot.as_mut() else {
            return Err(Exception::custom(format!(
                "CompiledStepOps::{name} disabled after previous failure"
            )));
        };
        match compiled.call(inputs) {
            Ok(out) if out.len() == expected => Ok(out),
            Ok(out) => {
                let err = Exception::custom(format!(
                    "CompiledStepOps::{name} expected {expected} outputs, got {}",
                    out.len()
                ));
                tracing::warn!("{err}; falling back to eager");
                *slot = None;
                Err(err)
            }
            Err(e) => {
                tracing::warn!("CompiledStepOps::{name} failed ({e}); falling back to eager");
                *slot = None;
                Err(Exception::custom(e.to_string()))
            }
        }
    }

    /// Accumulate `grad` (cast to f32) into `held` using the compiled kernel.
    pub fn accum_add(
        &mut self,
        held: &InlineArray,
        grad: &InlineArray,
    ) -> Result<InlineArray, Exception> {
        let mut out = Self::call_checked(&mut self.accum_add, "accum_add", &[held, grad], 1)?;
        out.pop()
            .ok_or_else(|| Exception::custom("CompiledStepOps::accum_add returned no output"))
    }

    /// Add `sum(grad.as_f32()^2)` to `acc_norm_sq` using the compiled kernel.
    pub fn sq_norm_step(
        &mut self,
        acc_norm_sq: &InlineArray,
        grad: &InlineArray,
    ) -> Result<InlineArray, Exception> {
        let mut out = Self::call_checked(
            &mut self.sq_norm_step,
            "sq_norm_step",
            &[acc_norm_sq, grad],
            1,
        )?;
        out.pop()
            .ok_or_else(|| Exception::custom("CompiledStepOps::sq_norm_step returned no output"))
    }

    /// Compute `(inv_count, combined_scale, grad_norm)` from
    /// `(count, norm_sq, max_norm)` using the compiled kernel.
    pub fn clip_scalars(
        &mut self,
        count: &InlineArray,
        norm_sq: &InlineArray,
        max_norm: &InlineArray,
    ) -> Result<(InlineArray, InlineArray, InlineArray), Exception> {
        let mut out = Self::call_checked(
            &mut self.clip_scalars,
            "clip_scalars",
            &[count, norm_sq, max_norm],
            3,
        )?;
        let (Some(grad_norm), Some(scale), Some(inv)) = (out.pop(), out.pop(), out.pop()) else {
            return Err(Exception::custom(
                "CompiledStepOps::clip_scalars returned fewer than 3 outputs",
            ));
        };
        Ok((inv, scale, grad_norm))
    }

    /// Scale a gradient tensor on device using the compiled kernel.
    pub fn scale(
        &mut self,
        grad: &InlineArray,
        factor: &InlineArray,
    ) -> Result<InlineArray, Exception> {
        self.scale_grad(grad, factor)
    }

    /// Scale a gradient tensor on device using the compiled kernel.
    pub fn scale_grad(
        &mut self,
        grad: &InlineArray,
        factor: &InlineArray,
    ) -> Result<InlineArray, Exception> {
        let mut out = Self::call_checked(&mut self.scale_grad, "scale_grad", &[grad, factor], 1)?;
        out.pop()
            .ok_or_else(|| Exception::custom("CompiledStepOps::scale_grad returned no output"))
    }

    /// Apply one fused elementwise AdamW update returning `(weight, m, v)` in f32.
    pub fn adamw_update(
        &mut self,
        weight: &InlineArray,
        grad: &InlineArray,
        m: &InlineArray,
        v: &InlineArray,
        scalars: &AdamWStepScalars,
    ) -> Result<(InlineArray, InlineArray, InlineArray), Exception> {
        let arrs = if let Some((cached, arrs)) = &self.last_adamw_scalars
            && cached == scalars
        {
            arrs.clone()
        } else {
            let built = [
                InlineArray::from_f32(scalars.decay),
                InlineArray::from_f32(scalars.one_minus_beta1),
                InlineArray::from_f32(scalars.beta2),
                InlineArray::from_f32(scalars.one_minus_beta2),
                InlineArray::from_f32(scalars.bias_correction2_sqrt),
                InlineArray::from_f32(scalars.eps),
                InlineArray::from_f32(scalars.step_size),
            ];
            self.last_adamw_scalars = Some((*scalars, built.clone()));
            built
        };
        let mut out = Self::call_checked(
            &mut self.adamw_update,
            "adamw_update",
            &[
                weight, grad, m, v, &arrs[0], &arrs[1], &arrs[2], &arrs[3], &arrs[4], &arrs[5],
                &arrs[6],
            ],
            3,
        )?;
        let (Some(v_new), Some(m_new), Some(w_new)) = (out.pop(), out.pop(), out.pop()) else {
            return Err(Exception::custom(
                "CompiledStepOps::adamw_update returned fewer than 3 outputs",
            ));
        };
        Ok((w_new, m_new, v_new))
    }

    /// Whether each Level 1 op is currently active (not disabled by fallback).
    #[cfg(test)]
    pub(crate) fn all_active(&self) -> bool {
        self.accum_add.is_some()
            && self.sq_norm_step.is_some()
            && self.clip_scalars.is_some()
            && self.scale_grad.is_some()
            && self.adamw_update.is_some()
    }
}

/// Updated `(weight, m, v)` tensors for one parameter from a fused AdamW step.
pub(crate) type AdamWUpdateTriple = (InlineArray, InlineArray, InlineArray);

/// Output of [`CompiledStepCache::run_adamw_step`]: `(loss_mean, grad_norm, updates)`.
pub(crate) type CompiledAdamWStepOutput = (InlineArray, InlineArray, Vec<AdamWUpdateTriple>);

/// Cache key for a Level 2 fixed-shape compiled optimizer step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledStepKey {
    pub(crate) param_shapes: Vec<(Vec<i32>, i32)>,
    pub(crate) grad_dtypes: Vec<i32>,
    pub(crate) group_of_param: Vec<usize>,
    pub(crate) n_groups: usize,
    pub(crate) clip_enabled: bool,
    pub(crate) neftune_alpha_bits: Option<u32>,
    pub(crate) qat_activated: bool,
}

/// Local (non-`Send`) cache for opt-in Level 2 fixed-shape compiled training
/// steps. Must live on the stack inside [`TrainingLoop::run`](super::TrainingLoop::run).
pub(crate) struct CompiledStepCache {
    mode: Option<(bool, Option<u32>)>,
    entry: Option<(CompiledStepKey, CompiledFn)>,
    compile_count: usize,
    replay_count: usize,
    invalidation_count: usize,
    fallback_count: usize,
    disabled_on_error: bool,
}

impl CompiledStepCache {
    pub(crate) fn new() -> Self {
        Self {
            mode: None,
            entry: None,
            compile_count: 0,
            replay_count: 0,
            invalidation_count: 0,
            fallback_count: 0,
            disabled_on_error: false,
        }
    }

    /// Invalidate the cached trace if `qat_activated` or `neftune_alpha` changed.
    pub(crate) fn invalidate_if_mode_changed(
        &mut self,
        qat_activated: bool,
        neftune_alpha: Option<f32>,
    ) {
        let next_mode = (qat_activated, neftune_alpha.map(f32::to_bits));
        if let Some(prev) = self.mode
            && prev != next_mode
        {
            if self.entry.take().is_some() {
                self.invalidation_count += 1;
                tracing::info!(
                    prev_qat = prev.0,
                    next_qat = next_mode.0,
                    prev_neftune = prev.1,
                    next_neftune = next_mode.1,
                    "Invalidated Level 2 compiled step trace due to QAT/NEFTune mode change"
                );
            }
            // Allow re-compiling after a deliberate mode transition.
            self.disabled_on_error = false;
        }
        self.mode = Some(next_mode);
    }

    /// Compile (once per fixed key) and execute a fused post-backward AdamW step:
    /// `(loss_sum, count, max_norm, [w_i, g_i, m_i, v_i]..., [scalars_g]...)`
    /// -> `(loss_mean, grad_norm, [w_new_i, m_new_i, v_new_i]...)`.
    ///
    /// On any compile or runtime error, invalidates the cached entry and returns
    /// `Err` so the caller can fall back cleanly to Level 1 / eager execution.
    pub(crate) fn run_adamw_step(
        &mut self,
        key: CompiledStepKey,
        loss_sum: &InlineArray,
        count: &InlineArray,
        max_norm: f32,
        param_quads: &[(&InlineArray, &InlineArray, &InlineArray, &InlineArray)],
        group_scalars: &[AdamWStepScalars],
    ) -> Result<CompiledAdamWStepOutput, Exception> {
        self.invalidate_if_mode_changed(
            key.qat_activated,
            key.neftune_alpha_bits.map(f32::from_bits),
        );
        if self.disabled_on_error {
            return Err(Exception::custom(
                "Level 2 compile_step disabled after previous trace error",
            ));
        }

        let n_params = param_quads.len();
        let n_groups = group_scalars.len();
        if key.group_of_param.len() != n_params || key.n_groups != n_groups {
            self.fallback_count += 1;
            return Err(Exception::custom("Level 2 compile_step key shape mismatch"));
        }

        let expected_outputs = 2 + 3 * n_params;
        let max_norm_arr = InlineArray::from_f32(max_norm);
        let scalar_arrs: Vec<[InlineArray; 7]> = group_scalars
            .iter()
            .map(|s| {
                [
                    InlineArray::from_f32(s.decay),
                    InlineArray::from_f32(s.one_minus_beta1),
                    InlineArray::from_f32(s.beta2),
                    InlineArray::from_f32(s.one_minus_beta2),
                    InlineArray::from_f32(s.bias_correction2_sqrt),
                    InlineArray::from_f32(s.eps),
                    InlineArray::from_f32(s.step_size),
                ]
            })
            .collect();

        let mut inputs: Vec<&InlineArray> = Vec::with_capacity(3 + 4 * n_params + 7 * n_groups);
        inputs.push(loss_sum);
        inputs.push(count);
        inputs.push(&max_norm_arr);
        for &(w, g, m, v) in param_quads {
            inputs.push(w);
            inputs.push(g);
            inputs.push(m);
            inputs.push(v);
        }
        for s in &scalar_arrs {
            for arr in s {
                inputs.push(arr);
            }
        }

        let is_hit = self
            .entry
            .as_ref()
            .is_some_and(|(cached_key, _)| *cached_key == key);

        if !is_hit {
            if self.entry.take().is_some() {
                self.invalidation_count += 1;
            }
            let f32_ = Dtype::Float32.as_i32();
            let clip_enabled = key.clip_enabled;
            let group_of_param = key.group_of_param.clone();
            let compiled = match CompiledFn::new(expected_outputs, false, move |args| {
                let zero = InlineArray::from_f32(0.0);
                let one = InlineArray::from_f32(1.0);
                let eps_norm = InlineArray::from_f32(1e-12);
                let loss_sum = &args[0];
                let count = &args[1];
                let max_norm = &args[2];

                let has_tokens = count.gt(&zero);
                let safe_count = count.maximum(&one);
                let inv = ops::where_fn(&has_tokens, &one.divide(&safe_count), &zero);
                let (scale, grad_norm) = if clip_enabled {
                    let mut norm_sq = InlineArray::from_f32(0.0);
                    for i in 0..n_params {
                        let g = args[3 + 4 * i + 1].as_dtype(f32_);
                        norm_sq = norm_sq.add(&g.square().sum_all());
                    }
                    let norm_sum = norm_sq.sqrt();
                    let safe_norm = norm_sum.maximum(&eps_norm);
                    let clip = max_norm.divide(&safe_norm);
                    (inv.minimum(&clip), norm_sum.multiply(&inv))
                } else {
                    (inv.clone(), InlineArray::from_f32(0.0))
                };

                let mut outs = Vec::with_capacity(2 + 3 * n_params);
                outs.push(loss_sum.multiply(&inv));
                outs.push(grad_norm);

                let sc_base = 3 + 4 * n_params;
                for (i, &g_idx) in group_of_param.iter().enumerate() {
                    let w = args[3 + 4 * i].as_dtype(f32_);
                    let g = args[3 + 4 * i + 1].as_dtype(f32_).multiply(&scale);
                    let m = &args[3 + 4 * i + 2];
                    let v = &args[3 + 4 * i + 3];
                    let sb = sc_base + 7 * g_idx;
                    let w_decayed = w.multiply(&args[sb]);
                    let m_new = m.add(&g.subtract(m).multiply(&args[sb + 1]));
                    let v_new = v
                        .multiply(&args[sb + 2])
                        .add(&g.square().multiply(&args[sb + 3]));
                    let denom = v_new.sqrt().divide(&args[sb + 4]).add(&args[sb + 5]);
                    let w_new = w_decayed.subtract(&m_new.divide(&denom).multiply(&args[sb + 6]));
                    outs.push(w_new);
                    outs.push(m_new);
                    outs.push(v_new);
                }
                outs
            }) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(
                        "Level 2 compile_step failed to create CompiledFn ({e}); using eager"
                    );
                    self.fallback_count += 1;
                    self.disabled_on_error = true;
                    return Err(Exception::custom(e.to_string()));
                }
            };
            self.entry = Some((key, compiled));
        }

        let Some((_, compiled)) = self.entry.as_mut() else {
            unreachable!("entry just populated");
        };
        let mut outs = match compiled.call(&inputs) {
            Ok(out) if out.len() == expected_outputs => out,
            Ok(out) => {
                let err = Exception::custom(format!(
                    "Level 2 compile_step expected {expected_outputs} outputs, got {}",
                    out.len()
                ));
                tracing::warn!("{err}; invalidating trace and falling back to eager");
                self.entry = None;
                self.fallback_count += 1;
                self.disabled_on_error = true;
                return Err(err);
            }
            Err(e) => {
                tracing::warn!(
                    "Level 2 compile_step failed ({e}); invalidating trace and falling back to eager"
                );
                self.entry = None;
                self.fallback_count += 1;
                self.disabled_on_error = true;
                return Err(Exception::custom(e.to_string()));
            }
        };

        if is_hit {
            self.replay_count += 1;
        } else {
            self.compile_count += 1;
        }

        let rest = outs.split_off(2);
        let (Some(grad_norm), Some(loss_mean)) = (outs.pop(), outs.pop()) else {
            return Err(Exception::custom(
                "Level 2 compile_step returned fewer than 2 scalar outputs",
            ));
        };
        let mut updated = Vec::with_capacity(n_params);
        let mut drain = rest.into_iter();
        for _ in 0..n_params {
            let (Some(w_new), Some(m_new), Some(v_new)) =
                (drain.next(), drain.next(), drain.next())
            else {
                return Err(Exception::custom(
                    "Level 2 compile_step returned incomplete parameter updates",
                ));
            };
            updated.push((w_new, m_new, v_new));
        }
        Ok((loss_mean, grad_norm, updated))
    }

    #[cfg(test)]
    pub(crate) fn compile_count(&self) -> usize {
        self.compile_count
    }

    #[cfg(test)]
    pub(crate) fn replay_count(&self) -> usize {
        self.replay_count
    }

    #[cfg(test)]
    pub(crate) fn invalidation_count(&self) -> usize {
        self.invalidation_count
    }

    #[cfg(test)]
    pub(crate) fn fallback_count(&self) -> usize {
        self.fallback_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_step_ops_scales_gradients() {
        let mut ops = CompiledStepOps::new().unwrap();
        let g = InlineArray::from_f32_slice(&[2.0, -4.0, 6.0], &[3]);
        let s = InlineArray::from_f32(0.5);
        let mut out = ops.scale(&g, &s).unwrap();
        out.eval().unwrap();
        assert_eq!(out.to_f32_vec(3).unwrap(), vec![1.0, -2.0, 3.0]);
    }

    #[test]
    fn compiled_step_ops_level1_parity_across_shapes() {
        let mut ops = CompiledStepOps::new().unwrap();

        // accum_add across 1D and 2D shapes (shapeless)
        let h1 = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0], &[3]);
        let g1 = InlineArray::from_f32_slice(&[0.5, -1.0, 2.5], &[3]);
        let mut a1 = ops.accum_add(&h1, &g1).unwrap();
        a1.eval().unwrap();
        assert_eq!(a1.to_f32_vec(3).unwrap(), vec![1.5, 1.0, 5.5]);

        let h2 = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let g2 = InlineArray::from_f32_slice(&[-0.5, 0.25, 1.0, -2.0], &[2, 2]);
        let mut a2 = ops.accum_add(&h2, &g2).unwrap();
        a2.eval().unwrap();
        assert_eq!(a2.to_f32_vec(4).unwrap(), vec![0.5, 2.25, 4.0, 2.0]);

        // sq_norm_step across 1D and 2D shapes
        let acc = InlineArray::from_f32(0.0);
        let acc = ops
            .sq_norm_step(&acc, &InlineArray::from_f32_slice(&[3.0, 4.0], &[2]))
            .unwrap();
        let acc = ops
            .sq_norm_step(
                &acc,
                &InlineArray::from_f32_slice(&[0.0, 12.0, 0.0, 0.0], &[2, 2]),
            )
            .unwrap();
        acc.eval().unwrap();
        // 3^2 + 4^2 + 12^2 = 169 -> sqrt = 13
        assert!((acc.item_f32() - 169.0).abs() < 1e-5);

        // clip_scalars
        let (inv, scale, norm) = ops
            .clip_scalars(
                &InlineArray::from_f32(2.0),
                &acc,
                &InlineArray::from_f32(6.5),
            )
            .unwrap();
        pmetal_runtime::compat::transforms::eval([&inv, &scale, &norm]).unwrap();
        assert!((inv.item_f32() - 0.5).abs() < 1e-6);
        assert!((norm.item_f32() - 6.5).abs() < 1e-5);
        assert!((scale.item_f32() - 0.5).abs() < 1e-6);

        // adamw_update parity vs AdamW::step_single
        let scalars = AdamWStepScalars::new(1e-3, 0.01, 0.9, 0.999, 1e-8, 1);
        let w = InlineArray::from_f32_slice(&[1.0, -2.0, 0.5, 3.0], &[2, 2]);
        let g = InlineArray::from_f32_slice(&[0.2, -0.4, 1.5, -0.1], &[2, 2]);
        let m = InlineArray::zeros(&[2, 2], Dtype::Float32.as_i32());
        let v = InlineArray::zeros(&[2, 2], Dtype::Float32.as_i32());
        let (mut cw, mut cm, mut cv) = ops.adamw_update(&w, &g, &m, &v, &scalars).unwrap();
        pmetal_runtime::compat::transforms::eval([&cw, &cm, &cv]).unwrap();

        let mut eager_opt = pmetal_runtime::optimizer::AdamW::new(1e-3, 0.01);
        let mut ew = w.clone();
        eager_opt.advance_step();
        eager_opt.step_single("layer.weight", &g, &mut ew);
        let st = eager_opt.states.get_mut("layer.weight").unwrap();
        pmetal_runtime::compat::transforms::eval([&ew, &st.m, &st.v]).unwrap();

        for (got, want) in cw
            .to_f32_vec(4)
            .unwrap()
            .iter()
            .zip(ew.to_f32_vec(4).unwrap())
        {
            assert!(
                (got - want).abs() < 1e-6,
                "weight mismatch: {got} vs {want}"
            );
        }
        for (got, want) in cm
            .to_f32_vec(4)
            .unwrap()
            .iter()
            .zip(st.m.to_f32_vec(4).unwrap())
        {
            assert!((got - want).abs() < 1e-7, "m mismatch: {got} vs {want}");
        }
        for (got, want) in cv
            .to_f32_vec(4)
            .unwrap()
            .iter()
            .zip(st.v.to_f32_vec(4).unwrap())
        {
            assert!((got - want).abs() < 1e-7, "v mismatch: {got} vs {want}");
        }
        assert!(ops.all_active());
    }

    #[test]
    fn compiled_step_cache_invalidates_on_mode_change_and_replays() {
        let mut cache = CompiledStepCache::new();
        let scalars = [AdamWStepScalars::new(1e-3, 0.01, 0.9, 0.999, 1e-8, 1)];
        let f32_ = Dtype::Float32.as_i32();
        let w = InlineArray::from_f32_slice(&[1.0, -1.0, 2.0, -2.0], &[2, 2]);
        let g = InlineArray::from_f32_slice(&[0.5, 0.5, -0.5, -0.5], &[2, 2]);
        let m = InlineArray::zeros(&[2, 2], f32_);
        let v = InlineArray::zeros(&[2, 2], f32_);
        let loss_sum = InlineArray::from_f32(4.0);
        let count = InlineArray::from_f32(2.0);
        let base_key = CompiledStepKey {
            param_shapes: vec![(vec![2, 2], f32_)],
            grad_dtypes: vec![f32_],
            group_of_param: vec![0],
            n_groups: 1,
            clip_enabled: true,
            neftune_alpha_bits: None,
            qat_activated: false,
        };

        let (_, _, _) = cache
            .run_adamw_step(
                base_key.clone(),
                &loss_sum,
                &count,
                1.0,
                &[(&w, &g, &m, &v)],
                &scalars,
            )
            .unwrap();
        assert_eq!(cache.compile_count(), 1);
        assert_eq!(cache.replay_count(), 0);
        assert_eq!(cache.invalidation_count(), 0);

        // Same key replays without re-tracing.
        let (_, _, _) = cache
            .run_adamw_step(
                base_key.clone(),
                &loss_sum,
                &count,
                1.0,
                &[(&w, &g, &m, &v)],
                &scalars,
            )
            .unwrap();
        assert_eq!(cache.compile_count(), 1);
        assert_eq!(cache.replay_count(), 1);

        // qat_activated change invalidates and re-traces.
        let mut qat_key = base_key.clone();
        qat_key.qat_activated = true;
        let (_, _, _) = cache
            .run_adamw_step(
                qat_key,
                &loss_sum,
                &count,
                1.0,
                &[(&w, &g, &m, &v)],
                &scalars,
            )
            .unwrap();
        assert_eq!(cache.invalidation_count(), 1);
        assert_eq!(cache.compile_count(), 2);

        // neftune_alpha change invalidates and re-traces.
        let mut neftune_key = base_key;
        neftune_key.qat_activated = true;
        neftune_key.neftune_alpha_bits = Some(5.0f32.to_bits());
        let (_, _, _) = cache
            .run_adamw_step(
                neftune_key,
                &loss_sum,
                &count,
                1.0,
                &[(&w, &g, &m, &v)],
                &scalars,
            )
            .unwrap();
        assert_eq!(cache.invalidation_count(), 2);
        assert_eq!(cache.compile_count(), 3);
    }

    #[test]
    fn compiled_step_cache_falls_back_on_key_mismatch() {
        let mut cache = CompiledStepCache::new();
        let f32_ = Dtype::Float32.as_i32();
        let w = InlineArray::from_f32_slice(&[1.0, 2.0], &[2]);
        let g = InlineArray::from_f32_slice(&[0.5, 0.5], &[2]);
        let m = InlineArray::zeros(&[2], f32_);
        let v = InlineArray::zeros(&[2], f32_);
        let bad_key = CompiledStepKey {
            param_shapes: vec![(vec![2], f32_)],
            grad_dtypes: vec![f32_],
            group_of_param: vec![0, 0], // mismatched length
            n_groups: 1,
            clip_enabled: true,
            neftune_alpha_bits: None,
            qat_activated: false,
        };
        let res = cache.run_adamw_step(
            bad_key,
            &InlineArray::from_f32(1.0),
            &InlineArray::from_f32(1.0),
            1.0,
            &[(&w, &g, &m, &v)],
            &[AdamWStepScalars::new(1e-3, 0.01, 0.9, 0.999, 1e-8, 1)],
        );
        assert!(res.is_err());
        assert_eq!(cache.fallback_count(), 1);
    }
}
