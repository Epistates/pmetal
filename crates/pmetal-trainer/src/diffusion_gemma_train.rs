//! DiffusionGemma block-diffusion training objective primitives.
//!
//! DiffusionGemma is a *block-autoregressive discrete-diffusion* model: a causal
//! encoder commits a prompt to a read-only KV cache, and a bidirectional decoder
//! denoises a fixed-length canvas conditioned on that cache. The released
//! modeling and generation code has **no training loop** (the top-level
//! `forward` returns logits, never a loss), so the objective here is derived
//! from the architecture, mirroring how the generation sampler was.
//!
//! Two differences from LLaDA-style masked diffusion:
//!
//! 1. **Corruption kernel is uniform-categorical, not masking.** A corrupted
//!    canvas position is replaced by a *uniformly random vocabulary token*
//!    (there is no `[MASK]`/absorbing state), matching the generation loop's
//!    uniform noise init + renoise.
//! 2. **The forward is `DiffusionGemmaForBlockDiffusion::forward_train`** — an
//!    encoder→decoder→tied-head pass over a `(context, noised canvas)` pair,
//!    not a single causal `forward(ids)`.
//!
//! The objective is the decoder **denoising cross-entropy** (predict the clean
//! canvas from its corrupted version), optionally restricted to corrupted
//! positions, plus an optional **encoder autoregressive** next-token loss (the
//! encoder is causal, and its hidden states are exposed "to compute an
//! autoregressive loss on the encoder during training"). The full training step
//! (t-schedule sampling, self-conditioning dropout, optimiser) lives in the
//! training loop that consumes these primitives.

use pmetal_runtime::compat::FlattenedModuleParam;
use std::rc::Rc;

use pmetal_lora::{AdaptedModel, PackedBase, QLoraConfig, QLoraScheme, quantize_base};
#[cfg(doc)]
use pmetal_models::architectures::diffusion_gemma::DiffusionGemmaForBlockDiffusion;
use pmetal_models::dispatcher::DynamicModel;
use pmetal_runtime::compat::nn::value_and_grad_explicit;
use pmetal_runtime::compat::{Array, Dtype, Exception, eval, ops, random};
use pmetal_runtime::decode::{draw_bits, draw_key};
use pmetal_runtime::optimizer::{AdamW, ParamClass};
use pmetal_runtime::training::per_token_cross_entropy_loss;
use rand::{RngExt as _, SeedableRng, rngs::StdRng};

/// Corrupt a clean canvas with the uniform-categorical forward kernel.
///
/// Each position is kept with probability `keep_prob` (= `alpha_t`) and
/// otherwise replaced by a uniformly random token in `[0, vocab)`. Returns
/// `(x_t, corrupted_mask)` where `x_t` is `[B, S]` int32 and `corrupted_mask`
/// is `[B, S]` f32 (1.0 at replaced positions, 0.0 where the original was kept).
///
/// With a `seed` the corruption is a function of it alone: the keep draws take
/// the key [`draw_key`]`(seed, 0)` and the replacement tokens
/// [`draw_key`]`(seed, 1)`, so the same seed corrupts the same way whatever
/// else draws on the thread, and the thread's key is left alone. Without one
/// both draws take the thread's key.
pub fn uniform_categorical_noise(
    x0: &Array,
    keep_prob: f32,
    vocab: i32,
    seed: Option<u64>,
) -> (Array, Array) {
    let shape = x0.shape();
    let keep_key = seed.map(|seed| draw_key(seed, 0));
    let token_key = seed.map(|seed| draw_key(seed, 1));
    let uniform = random::uniform_keyed(shape, Dtype::Float32, keep_key.as_ref());
    // keep where u < keep_prob; corrupt otherwise.
    let keep_bool = uniform.lt(&Array::from_f32(keep_prob));
    let random_tokens = random::randint(0, vocab, shape, Dtype::Int32, token_key.as_ref());
    let x0_i32 = x0.as_dtype(Dtype::Int32.as_i32());
    let x_t = ops::r#where(&keep_bool, &x0_i32, &random_tokens);
    let corrupted_mask = Array::from_f32(1.0).subtract(&keep_bool.as_type::<f32>());
    (x_t, corrupted_mask)
}

/// Decoder denoising cross-entropy: predict the clean canvas `targets` from the
/// decoder `logits` `[B, S, V]`.
///
/// When `corrupted_mask` is `Some`, the loss is averaged over corrupted
/// positions only (the standard denoising ELBO term counts the reconstruction
/// of noised tokens); when `None`, it is the mean over all canvas positions.
/// `ignore_index` positions in `targets` never contribute.
pub fn diffusion_denoising_loss(
    logits: &Array,
    targets: &Array,
    corrupted_mask: Option<&Array>,
    ignore_index: i32,
) -> Array {
    let v = logits.dim(logits.ndim() - 1);
    let n = targets.dim(0) * targets.dim(1);
    let flat_targets = targets.reshape(&[n]);
    let per_token =
        per_token_cross_entropy_loss(&logits.reshape(&[n, v]), &flat_targets, ignore_index);
    let valid_mask = flat_targets
        .ne(&Array::from_int(ignore_index))
        .as_type::<f32>();

    let eff_mask = match corrupted_mask {
        Some(mask) => mask.reshape(&[n]).as_type::<f32>().multiply(&valid_mask),
        None => valid_mask,
    };
    let weighted = per_token.multiply(&eff_mask);
    // Guard the all-ignored / all-uncorrupted case against divide-by-zero.
    let denom = eff_mask.sum(None).maximum(&Array::from_f32(1.0));
    weighted.sum(None).divide(&denom)
}

/// Encoder autoregressive (next-token) cross-entropy over the prompt.
///
/// `encoder_logits` `[B, S, V]` are the tied-head logits of the causal encoder;
/// this shifts by one (`logits[:, :-1]` predict `input_ids[:, 1:]`) and returns
/// the mean CE over non-ignored positions. Optional auxiliary term — the
/// primary objective is the decoder denoising loss.
pub fn encoder_ar_loss(encoder_logits: &Array, input_ids: &Array, ignore_index: i32) -> Array {
    let b = encoder_logits.dim(0);
    let s = encoder_logits.dim(1);
    let v = encoder_logits.dim(2);
    debug_assert!(s >= 2, "encoder AR loss needs at least 2 positions");
    let shifted = ops::slice_axis(encoder_logits, 1, 0, s - 1);
    let labels = ops::slice_axis(input_ids, 1, 1, s);
    let n = b * (s - 1);
    let flat_labels = labels.reshape(&[n]);
    let per_token =
        per_token_cross_entropy_loss(&shifted.reshape(&[n, v]), &flat_labels, ignore_index);
    let valid_mask = flat_labels
        .ne(&Array::from_int(ignore_index))
        .as_type::<f32>();
    let denom = valid_mask.sum(None).maximum(&Array::from_f32(1.0));
    per_token.multiply(&valid_mask).sum(None).divide(&denom)
}

/// Hyperparameters for the DiffusionGemma LoRA training loop.
///
/// The optimiser is decoupled-weight-decay AdamW applied *only* to the LoRA
/// adapters, which are a property of the model's `Linear` projections, as
/// for every other architecture ([`AdaptedModel`]). Gradients are taken with
/// [`value_and_grad_explicit`] over the adapter arrays alone, so the frozen
/// base weights never receive gradients.
#[derive(Debug, Clone, pmetal_core::ConfigBuilder)]
#[non_exhaustive]
pub struct DiffusionGemmaTrainConfig {
    /// AdamW learning rate.
    pub learning_rate: f32,
    /// AdamW β₁ (first-moment decay).
    pub beta1: f32,
    /// AdamW β₂ (second-moment decay).
    pub beta2: f32,
    /// AdamW ε (denominator floor).
    pub eps: f32,
    /// Decoupled weight decay (0.0 = none; LoRA is typically trained without it).
    pub weight_decay: f32,
    /// Lowest noise level sampled per step; `t ~ U(min_noise_level, 1]`.
    pub min_noise_level: f32,
    /// Label id excluded from the denoising cross-entropy.
    pub ignore_index: i32,
    /// Restrict the denoising loss to corrupted canvas positions (standard ELBO
    /// reconstruction term). When `false`, average over the whole canvas.
    pub corrupted_only: bool,
    /// Global gradient-norm clip threshold (0.0 disables clipping).
    pub max_grad_norm: f32,
    /// Seed of every step's noise: the noise level and the corruption of
    /// step `n` are functions of this seed and `n` alone.
    pub seed: u64,
}

impl Default for DiffusionGemmaTrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 2e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            min_noise_level: 1e-3,
            ignore_index: -100,
            corrupted_only: true,
            max_grad_norm: 1.0,
            seed: 42,
        }
    }
}

impl DiffusionGemmaTrainConfig {
    /// Check the hyperparameters for a model of vocabulary size `vocab`,
    /// naming every one that cannot work.
    pub fn validate(&self, vocab: i32) -> Result<(), Exception> {
        let mut problems = Vec::new();
        if vocab < 2 {
            problems.push(format!(
                "the vocabulary must have at least 2 tokens, got {vocab}"
            ));
        }
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            problems.push(format!(
                "learning_rate must be positive, got {}",
                self.learning_rate
            ));
        }
        for (name, beta) in [("beta1", self.beta1), ("beta2", self.beta2)] {
            if !(0.0..1.0).contains(&beta) {
                problems.push(format!("{name} must be in [0, 1), got {beta}"));
            }
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            problems.push(format!("eps must be positive, got {}", self.eps));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            problems.push(format!(
                "weight_decay must not be negative, got {}",
                self.weight_decay
            ));
        }
        // t ~ U(min, 1]: the lowest noise level must leave a range.
        if !(0.0..1.0).contains(&self.min_noise_level) {
            problems.push(format!(
                "min_noise_level must be in [0, 1), got {}",
                self.min_noise_level
            ));
        }
        if !(self.max_grad_norm.is_finite() && self.max_grad_norm >= 0.0) {
            problems.push(format!(
                "max_grad_norm must not be negative, got {}",
                self.max_grad_norm
            ));
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(Exception::custom(format!(
                "invalid DiffusionGemma training configuration: {}",
                problems.join("; ")
            )))
        }
    }
}

/// Statistics for a single DiffusionGemma LoRA training step.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DiffusionGemmaStepStats {
    /// 1-based optimiser step counter.
    pub step: u64,
    /// Denoising loss at the parameters used to compute the gradient.
    pub loss: f32,
    /// Pre-clip global gradient norm (`None` when clipping is disabled).
    pub grad_norm: Option<f32>,
}

/// Pack a DiffusionGemma's base for QLoRA: every projection as
/// [`pmetal_lora::quantize_base`] packs any model's, and the routed experts,
/// which are fused 3-D tensors rather than `Linear`s, through
/// [`DiffusionGemmaForBlockDiffusion::quantize_experts`].
///
/// MLX's gather kernel has no codebook format, so the experts are affine:
/// 8-bit for `int8`, 4-bit for `nf4` and `fp4`, over the config's group (64
/// for `fp4`, whose own block is 16).
pub fn quantize_diffusion_gemma_base(
    model: &mut DynamicModel,
    qlora: &QLoraConfig,
) -> Result<PackedBase, Exception> {
    let packed = quantize_base(model, qlora).map_err(|e| Exception::custom(e.to_string()))?;
    let (bits, group) = match qlora.scheme {
        QLoraScheme::Int8 => (8, qlora.group_size),
        QLoraScheme::Nf4 => (4, qlora.group_size),
        QLoraScheme::Fp4 | QLoraScheme::Mxfp4 => (4, 64),
    };
    model
        .as_diffusion_gemma_mut()
        .ok_or_else(|| Exception::custom("not a DiffusionGemma model"))?
        .quantize_experts(group, bits)?;
    Ok(packed)
}

/// DiffusionGemma block-diffusion LoRA trainer.
///
/// Owns the AdamW optimizer (its moments keyed by adapter parameter name).
/// Call [`Self::train_step`] with a clean canvas to run the
/// full stochastic objective (sample `t`, corrupt, denoise, update), or
/// [`Self::train_on_batch`] with a caller-supplied corruption for a
/// deterministic step (reproducible runs, curriculum, overfit checks).
///
/// The model is an [`AdaptedModel`] over a DiffusionGemma checkpoint: the
/// same adapters, parameter names and adapter files as `pmetal train`
/// produces, so `infer --lora` and `fuse` read what this writes.
pub struct DiffusionGemmaTrainer {
    config: DiffusionGemmaTrainConfig,
    vocab: i32,
    /// AdamW over the adapters, every one decayed alike.
    optimizer: AdamW,
    /// Completed optimiser steps.
    step: u64,
}

impl DiffusionGemmaTrainer {
    /// Create a trainer for a model whose vocabulary size is `vocab`; the
    /// configuration is validated.
    pub fn new(config: DiffusionGemmaTrainConfig, vocab: i32) -> Result<Self, Exception> {
        config.validate(vocab)?;
        let optimizer = AdamW::new(config.learning_rate, config.weight_decay)
            .with_betas(config.beta1, config.beta2)
            .with_eps(config.eps)
            .with_classifier(|_| ParamClass::Regular);
        Ok(Self {
            config,
            vocab,
            optimizer,
            step: 0,
        })
    }

    /// Completed optimiser steps.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// The noisy canvas and corruption mask the next step trains on: a noise
    /// level `t ~ U(min, 1]` and a uniform-categorical corruption of
    /// `canvas_x0` at it.
    ///
    /// Both are functions of the config's seed and the step alone, through
    /// the step's seed [`draw_bits`]`(seed, step)`, as every seeded sampler's
    /// draws are: the same seed trains on the same noise at every step
    /// whatever else draws random numbers meanwhile, and a run resumed at a
    /// step draws what the uninterrupted run did there.
    fn step_noise(&self, canvas_x0: &Array) -> (Array, Array) {
        let step_seed = draw_bits(self.config.seed, self.step);
        let t: f32 =
            StdRng::seed_from_u64(step_seed).random_range(self.config.min_noise_level..=1.0);
        uniform_categorical_noise(canvas_x0, 1.0 - t, self.vocab, Some(step_seed))
    }

    /// Full stochastic training step: sample a noise level `t ~ U(min, 1]`,
    /// corrupt `canvas_x0` with the uniform-categorical kernel, denoise it
    /// conditioned on `context_ids`, and take one AdamW step on the adapters.
    /// The noise is the step's own (`Self::step_noise`).
    pub fn train_step(
        &mut self,
        model: &mut AdaptedModel,
        context_ids: &Array,
        canvas_x0: &Array,
    ) -> Result<DiffusionGemmaStepStats, Exception> {
        let (x_t, mask) = self.step_noise(canvas_x0);
        // Realise the corruption before it feeds the differentiable forward.
        x_t.eval();
        mask.eval();
        let corrupted_mask = if self.config.corrupted_only {
            Some(&mask)
        } else {
            None
        };
        self.train_on_batch(model, context_ids, &x_t, canvas_x0, corrupted_mask)
    }

    /// Deterministic training step over a caller-supplied corruption.
    ///
    /// Computes the denoising loss of `noised_canvas` against the clean
    /// `targets` (both `[B, canvas]` int ids), differentiates it w.r.t. the
    /// attached LoRA adapters, clips the global gradient norm, and applies one
    /// decoupled-AdamW update. `corrupted_mask` (`Some` = ELBO reconstruction
    /// over corrupted positions only) mirrors [`diffusion_denoising_loss`].
    pub fn train_on_batch(
        &mut self,
        model: &mut AdaptedModel,
        context_ids: &Array,
        noised_canvas: &Array,
        targets: &Array,
        corrupted_mask: Option<&Array>,
    ) -> Result<DiffusionGemmaStepStats, Exception> {
        // Adapter parameters in name order (the map's own).
        let live = model.lora_parameters();
        let keys: Vec<Rc<str>> = live.keys().cloned().collect();
        if keys.is_empty() {
            return Err(Exception::custom(
                "DiffusionGemmaTrainer: the model carries no LoRA adapters",
            ));
        }
        let param_arrays: Vec<Array> = keys.iter().map(|k| live[k].clone()).collect();
        let ignore_index = self.config.ignore_index;

        // Loss closure: `all` are the traced adapter leaves. Put them in the
        // model's adapters so `forward_train` computes from the differentiated
        // arrays, then denoise + CE. An error is handed back after autograd
        // returns rather than becoming a NaN loss.
        let mut failure: Option<Exception> = None;
        let loss_fn = |all: &[Array]| -> Array {
            let restored: FlattenedModuleParam =
                keys.iter().cloned().zip(all.iter().cloned()).collect();
            model.set_lora_parameters(&restored);
            let logits = model
                .model_mut()
                .as_diffusion_gemma_mut()
                .ok_or_else(|| Exception::custom("not a DiffusionGemma model"))
                .and_then(|m| m.forward_train(context_ids, noised_canvas, None));
            match logits {
                Ok(logits) => {
                    diffusion_denoising_loss(&logits, targets, corrupted_mask, ignore_index)
                }
                Err(e) => {
                    failure = Some(e);
                    Array::from_f32(f32::NAN)
                }
            }
        };
        let (loss, grads) = value_and_grad_explicit(loss_fn, &param_arrays, &[])?;
        // Always restore the concrete live parameters before returning early on
        // error so traced autograd leaves never remain attached to `model`.
        if let Some(e) = failure {
            model.set_lora_parameters(&live);
            return Err(e);
        }
        // Compute global L2 norm in f32 to avoid fp16/bf16 squaring overflow,
        // and evaluate alongside loss so NaN/Inf gradients abort before update.
        let norm = (self.config.max_grad_norm > 0.0).then(|| {
            let mut norm_sq = Array::from_f32(0.0);
            for g in &grads {
                let gf = g.as_type::<f32>();
                norm_sq = norm_sq.add(&gf.multiply(&gf).sum(None));
            }
            ops::sqrt(&norm_sq)
        });
        eval(std::iter::once(&loss).chain(norm.iter()))?;
        let loss_val = match crate::step_check::check_step(self.step as usize + 1, loss.item_f32())
        {
            Ok(v) => v,
            Err(e) => {
                model.set_lora_parameters(&live);
                return Err(e);
            }
        };

        // Global-norm gradient clipping (with explicit non-finite rejection).
        let (grads, grad_norm) = if let Some(norm) = norm {
            let total =
                match crate::step_check::check_grad_norm(self.step as usize + 1, norm.item_f32()) {
                    Ok(v) => v,
                    Err(e) => {
                        model.set_lora_parameters(&live);
                        return Err(e);
                    }
                };
            let max_norm = self.config.max_grad_norm;
            if total > max_norm {
                let scale = Array::from_f32(max_norm / (total + 1e-6));
                let clipped = grads.iter().map(|g| g.multiply(&scale)).collect();
                (clipped, Some(total))
            } else {
                (grads, Some(total))
            }
        } else {
            (grads, None)
        };

        // AdamW update on the adapter arrays, then write the new values back.
        self.step += 1;
        self.optimizer.advance_step();
        let mut new_params = param_arrays;
        for ((key, param), grad) in keys.iter().zip(&mut new_params).zip(&grads) {
            self.optimizer.step_single(key, grad, param);
        }
        // Evaluate the whole update in one pass so the graph does not grow
        // across steps.
        let moments = keys
            .iter()
            .filter_map(|k| self.optimizer.states.get(k.as_ref()))
            .flat_map(|s| [&s.m, &s.v]);
        eval(new_params.iter().chain(moments))?;
        model.set_lora_parameters(&keys.iter().cloned().zip(new_params).collect());

        Ok(DiffusionGemmaStepStats {
            step: self.step,
            loss: loss_val,
            grad_norm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn item(a: &Array) -> f32 {
        let mut a = a.clone();
        a.to_f32_vec(1).expect("scalar vec")[0]
    }

    #[test]
    fn the_training_configuration_is_validated_at_construction() {
        assert!(DiffusionGemmaTrainer::new(DiffusionGemmaTrainConfig::default(), 32).is_ok());
        for bad in [
            DiffusionGemmaTrainConfig {
                learning_rate: 0.0,
                ..Default::default()
            },
            DiffusionGemmaTrainConfig {
                beta2: 1.0,
                ..Default::default()
            },
            DiffusionGemmaTrainConfig {
                min_noise_level: 1.0,
                ..Default::default()
            },
            DiffusionGemmaTrainConfig {
                max_grad_norm: f32::NAN,
                ..Default::default()
            },
        ] {
            assert!(DiffusionGemmaTrainer::new(bad, 32).is_err());
        }
        assert!(DiffusionGemmaTrainer::new(DiffusionGemmaTrainConfig::default(), 1).is_err());
    }

    #[test]
    #[serial]
    fn noise_rate_matches_keep_prob() {
        random::seed(7);
        let vocab = 32;
        let x0 = random::randint(0, vocab, &[4, 64], Dtype::Int32, None);

        // keep_prob = 1.0 -> nothing corrupted, x_t == x0.
        let (x_t, mask) = uniform_categorical_noise(&x0, 1.0, vocab, None);
        assert_eq!(
            item(&mask.sum(None)),
            0.0,
            "keep_prob=1 must corrupt nothing"
        );
        let same = x_t.as_type::<f32>().subtract(&x0.as_type::<f32>());
        assert_eq!(item(&same.abs().sum(None)), 0.0, "x_t must equal x0");

        // keep_prob = 0.0 -> everything corrupted.
        let (_x_t0, mask0) = uniform_categorical_noise(&x0, 0.0, vocab, None);
        assert_eq!(
            item(&mask0.sum(None)),
            4.0 * 64.0,
            "keep_prob=0 corrupts all"
        );

        // keep_prob = 0.5 -> ~half corrupted (256 positions, generous band).
        let (_x_th, maskh) = uniform_categorical_noise(&x0, 0.5, vocab, None);
        let corrupted = item(&maskh.sum(None));
        assert!(
            (96.0..160.0).contains(&corrupted),
            "keep_prob=0.5 corrupted {corrupted}/256, expected ~128"
        );
    }

    fn ints(a: &Array) -> Vec<i32> {
        let a = a.as_type::<i32>();
        a.eval();
        a.as_slice::<i32>().to_vec()
    }

    /// A seeded corruption is a function of its seed alone: other draws on
    /// the thread don't change it, and it neither reseeds nor advances the
    /// thread's key.
    #[test]
    #[serial]
    fn a_seeded_corruption_is_independent_of_the_thread_key() {
        let vocab = 1000;
        let x0 = Array::from_slice(&vec![3i32; 4 * 64], &[4, 64]);
        let corrupt = |seed| {
            let (x_t, mask) = uniform_categorical_noise(&x0, 0.5, vocab, Some(seed));
            (ints(&x_t), ints(&mask))
        };
        let thread_draw = || ints(&random::randint(0, 1 << 30, &[8], Dtype::Int32, None));

        random::seed(1);
        let a = corrupt(42);
        let after_a = thread_draw();
        random::seed(99);
        let _ = thread_draw();
        assert_eq!(a, corrupt(42), "the same seed corrupted differently");

        // The thread's key went on from where it was, untouched.
        random::seed(1);
        assert_eq!(
            thread_draw(),
            after_a,
            "the corruption moved the thread's key"
        );

        let b = corrupt(43);
        assert_ne!(a.0, b.0, "another seed drew the same tokens");
        assert_ne!(a.1, b.1, "another seed kept the same positions");
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    /// Each step's noise is a function of the config's seed and the step:
    /// two trainers with one seed draw the same noise at every step, whatever
    /// else draws in between, and different steps and seeds draw differently.
    #[test]
    #[serial]
    fn each_step_draws_its_own_noise_from_the_seed() {
        let vocab = 1000;
        let x0 = Array::from_slice(&vec![3i32; 64], &[1, 64]);
        let noise = |trainer: &DiffusionGemmaTrainer| {
            let (x_t, mask) = trainer.step_noise(&x0);
            (ints(&x_t), ints(&mask))
        };
        let config = DiffusionGemmaTrainConfig {
            seed: 7,
            ..Default::default()
        };
        let mut a = DiffusionGemmaTrainer::new(config.clone(), vocab).unwrap();
        let mut b = DiffusionGemmaTrainer::new(config.clone(), vocab).unwrap();

        random::seed(1);
        let a0 = noise(&a);
        a.step = 1;
        let a1 = noise(&a);
        random::seed(99);
        let _ = ints(&random::randint(0, vocab, &[8], Dtype::Int32, None));
        b.step = 1;
        assert_eq!(noise(&b), a1, "step 1 drew different noise");
        b.step = 0;
        assert_eq!(noise(&b), a0, "step 0 drew different noise");
        assert_ne!(a0, a1, "steps 0 and 1 drew the same noise");

        let other =
            DiffusionGemmaTrainer::new(DiffusionGemmaTrainConfig { seed: 8, ..config }, vocab)
                .unwrap();
        assert_ne!(noise(&other), a0, "seeds 7 and 8 drew the same noise");
        pmetal_runtime::check_unobserved_error().expect("no bridge op failed");
    }

    #[test]
    #[serial]
    fn denoising_loss_zero_for_perfect_logits() {
        let targets = Array::from_slice(&[0i32, 1, 2, 3], &[1, 4]);
        // One-hot-ish logits: huge at the target class, ~0 elsewhere (V=4).
        let mut data = vec![0.0f32; 4 * 4];
        for (pos, &t) in [0, 1, 2, 3].iter().enumerate() {
            data[pos * 4 + t as usize] = 30.0;
        }
        let logits = Array::from_slice(&data, &[1, 4, 4]);
        let loss = diffusion_denoising_loss(&logits, &targets, None, -100);
        assert!(item(&loss) < 1e-3, "perfect logits should give ~0 loss");
    }

    #[test]
    #[serial]
    fn denoising_loss_uniform_is_ln_vocab() {
        let targets = Array::from_slice(&[0i32, 1, 2, 3], &[1, 4]);
        let logits = Array::from_slice(&[0.0f32; 4 * 4], &[1, 4, 4]); // uniform over V=4
        let loss = diffusion_denoising_loss(&logits, &targets, None, -100);
        let expected = (4.0f32).ln();
        assert!(
            (item(&loss) - expected).abs() < 1e-3,
            "uniform logits loss {} != ln(4) {expected}",
            item(&loss)
        );
    }

    use pmetal_core::LoraConfig;
    use pmetal_models::architectures::diffusion_gemma::{
        DiffusionGemmaForBlockDiffusion, DiffusionGemmaTextConfig,
    };
    use pmetal_runtime::compat::ModuleParametersExt;

    fn lora_config() -> LoraConfig {
        LoraConfig::builder()
            .r(4)
            .alpha(8.0)
            .target_modules(
                ["q_proj", "k_proj", "v_proj", "o_proj"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            )
            .build()
    }

    /// Tiny DiffusionGemma, mirroring the model crate's `tiny_config` so the
    /// trainer exercises the real architecture. The same seed gives the same
    /// base weights.
    fn tiny_base(moe_intermediate: i32) -> (DynamicModel, i32, i32) {
        let cfg = DiffusionGemmaTextConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 48,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            global_head_dim: 16,
            num_global_key_value_heads: Some(1),
            sliding_window: 8,
            sliding_window_pattern: 3,
            num_experts: 4,
            top_k_experts: 2,
            moe_intermediate_size: moe_intermediate,
            canvas_length: 8,
            ..Default::default()
        };
        let vocab = cfg.vocab_size;
        let canvas = cfg.canvas_length;
        random::seed(17);
        let model = DiffusionGemmaForBlockDiffusion::new(cfg).unwrap();
        (DynamicModel::DiffusionGemma(model), vocab, canvas)
    }

    /// The tiny model with q/k/v/o adapters in the encoder and the decoder.
    fn tiny_model_with_lora(moe_intermediate: i32) -> (AdaptedModel, i32, i32) {
        let (base, vocab, canvas) = tiny_base(moe_intermediate);
        (
            AdaptedModel::attach(base, lora_config()).unwrap(),
            vocab,
            canvas,
        )
    }

    fn logits_vec(model: &mut AdaptedModel, ctx: &Array, canvas: &Array) -> Vec<f32> {
        let mut l = model
            .model_mut()
            .as_diffusion_gemma_mut()
            .unwrap()
            .forward_train(ctx, canvas, None)
            .unwrap();
        let n = (l.dim(1) * l.dim(2)) as usize;
        l.to_f32_vec(n).unwrap()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// A context, a clean canvas, and the canvas with `corrupt` positions
    /// replaced.
    fn batch(vocab: i32, canvas: i32, corrupt: &[usize]) -> (Array, Array, Array) {
        let ctx_ids: Vec<i32> = (0..5).map(|i| (i * 3 + 1) % vocab).collect();
        let clean: Vec<i32> = (0..canvas).map(|i| (i * 7 + 2) % vocab).collect();
        let mut noised = clean.clone();
        for &p in corrupt {
            noised[p] = (noised[p] + 17) % vocab;
        }
        (
            Array::from_slice(&ctx_ids, &[1, 5]),
            Array::from_slice(&clean, &[1, canvas]),
            Array::from_slice(&noised, &[1, canvas]),
        )
    }

    fn overfit(model: &mut AdaptedModel, vocab: i32, canvas: i32, steps: usize) -> (f32, f32) {
        let (context, targets, x_t) = batch(vocab, canvas, &[1, 3, 6]);
        let config = DiffusionGemmaTrainConfig {
            learning_rate: 3e-3,
            corrupted_only: false, // full-canvas loss ⇒ deterministic, monotone signal
            ..Default::default()
        };
        let mut trainer = DiffusionGemmaTrainer::new(config, vocab).unwrap();
        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for i in 0..steps {
            let stats = trainer
                .train_on_batch(model, &context, &x_t, &targets, None)
                .unwrap();
            assert!(stats.loss.is_finite(), "step {i} produced non-finite loss");
            if i == 0 {
                first = stats.loss;
            }
            last = stats.loss;
        }
        pmetal_runtime::check_unobserved_error().expect("a bridge op threw");
        (first, last)
    }

    #[test]
    #[serial]
    fn train_on_batch_reduces_overfit_loss() {
        let (mut model, vocab, canvas) = tiny_model_with_lora(16);
        // q, k and o on every layer, v where the layer has one, in the
        // encoder and the decoder.
        assert!(model.adapted_projections().len() >= 3 * 2 * 3);
        let (first, last) = overfit(&mut model, vocab, canvas, 60);
        assert!(
            last < first,
            "overfit loss did not decrease: first={first}, last={last}"
        );
        // Expect a clear reduction, not just numerical drift.
        assert!(
            first - last > 0.05,
            "overfit loss barely moved: first={first}, last={last}"
        );
    }

    #[test]
    #[serial]
    fn trains_lora_on_quantized_base() {
        // QLoRA: the frozen base packed (projections and MoE experts) and f32
        // adapters. The gradients flow only to the adapters, so the loss must
        // still decrease. moe_intermediate = 32 to satisfy the minimum group
        // size.
        let (mut base, vocab, canvas) = tiny_base(32);
        let qlora = QLoraConfig {
            scheme: QLoraScheme::Nf4,
            group_size: 32,
            double_quant: false,
        };
        let packed = quantize_diffusion_gemma_base(&mut base, &qlora).unwrap();
        // Every attention projection in both towers, and none of the routers.
        assert!(packed.packed >= 3 * 2 * 3, "{packed:?}");
        assert!(
            packed.kept.iter().any(|(p, _)| p.ends_with("router.proj")),
            "the routers were packed: {packed:?}"
        );
        let mut model = AdaptedModel::attach(base, lora_config()).unwrap();
        assert!(
            model
                .model()
                .flatten_params()
                .keys()
                .any(|k| k.ends_with("self_attn.q_proj.scales")),
            "the projections are not packed"
        );

        let (first, last) = overfit(&mut model, vocab, canvas, 60);
        assert!(
            last < first && first - last > 0.02,
            "LoRA-on-quantized-base did not train: first={first}, last={last}"
        );
    }

    /// The adapter file holds PEFT's keys,
    /// `base_model.model.{encoder|decoder}.layers.{i}.self_attn.{proj}.lora_{A,B}.weight`,
    /// and loads the way `pmetal infer --lora` loads one: attach to a fresh
    /// copy of the base, read the file, merge.
    #[test]
    #[serial]
    fn adapters_round_trip_through_the_inference_path() {
        let (mut model, vocab, canvas) = tiny_model_with_lora(16);
        overfit(&mut model, vocab, canvas, 8);
        let (context, _, x_t) = batch(vocab, canvas, &[2]);
        let trained = logits_vec(&mut model, &context, &x_t);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lora_weights.safetensors");
        model.save_lora_weights(&path).unwrap();

        let saved = pmetal_lora::load_safetensors_map(&path).unwrap();
        assert!(!saved.is_empty());
        for key in saved.keys() {
            let parts: Vec<&str> = key.split('.').collect();
            assert!(
                matches!(
                    parts.as_slice(),
                    [
                        "base_model",
                        "model",
                        "encoder" | "decoder",
                        "layers",
                        _,
                        "self_attn",
                        "q_proj" | "k_proj" | "v_proj" | "o_proj",
                        "lora_A" | "lora_B",
                        "weight"
                    ]
                ),
                "unexpected adapter key {key}"
            );
        }

        let (base, _, _) = tiny_base(16);
        let mut fresh = AdaptedModel::attach(base, lora_config()).unwrap();
        let untrained = logits_vec(&mut fresh, &context, &x_t);
        assert!(
            max_diff(&trained, &untrained) > 1e-5,
            "training did not change the forward"
        );
        fresh.load_lora_weights(&path).unwrap();
        fresh.merge().unwrap();
        let restored = logits_vec(&mut fresh, &context, &x_t);
        let diff = max_diff(&trained, &restored);
        assert!(
            diff < 1e-5,
            "the saved adapters did not restore the trained forward (diff={diff})"
        );
    }

    #[test]
    #[serial]
    fn corrupted_mask_restricts_loss_to_corrupted_positions() {
        // Position 0 perfect, position 1 wrong; mask counts only position 1.
        let targets = Array::from_slice(&[0i32, 1], &[1, 2]);
        let logits = Array::from_slice(
            &[
                30.0f32, 0.0, 0.0, 0.0, // pos 0: perfect for class 0
                0.0, 0.0, 0.0, 0.0, // pos 1: uniform (loss ln 4)
            ],
            &[1, 2, 4],
        );
        let mask = Array::from_slice(&[0.0f32, 1.0], &[1, 2]);
        let loss = diffusion_denoising_loss(&logits, &targets, Some(&mask), -100);
        assert!(
            (item(&loss) - (4.0f32).ln()).abs() < 1e-3,
            "masked loss should equal the corrupted position's ln(4), got {}",
            item(&loss)
        );
    }
}
