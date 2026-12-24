//! Flow-matching Euler discrete scheduler (`FlowMatchEulerDiscreteScheduler`)
//! compatible with FLUX.1 (static and dynamic `mu` shifting) and SD3.

use pmetal_runtime::compat::Array;
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};

fn default_num_train_timesteps() -> usize {
    1000
}
fn default_shift() -> f32 {
    1.0
}
fn default_base_shift() -> f32 {
    0.5
}
fn default_max_shift() -> f32 {
    1.15
}
fn default_base_image_seq_len() -> usize {
    256
}
fn default_max_image_seq_len() -> usize {
    4096
}

/// Configuration for [`FlowMatchEulerDiscreteScheduler`], matching Diffusers `scheduler_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowMatchEulerDiscreteConfig {
    /// Total discrete training timesteps (`1000`).
    #[serde(default = "default_num_train_timesteps")]
    pub num_train_timesteps: usize,
    /// Static flow-matching time shift (`1.0` for unshifted, `3.0` for SD3 / schnell).
    #[serde(default = "default_shift")]
    pub shift: f32,
    /// Enable resolution-dependent `mu` exponential shifting (`true` for FLUX.1-dev).
    #[serde(default)]
    pub use_dynamic_shifting: bool,
    /// Lower bound shift for dynamic shifting (`0.5`).
    #[serde(default = "default_base_shift")]
    pub base_shift: f32,
    /// Upper bound shift for dynamic shifting (`1.15`).
    #[serde(default = "default_max_shift")]
    pub max_shift: f32,
    /// Reference low sequence length (`256`, i.e. 512px latent patches).
    #[serde(default = "default_base_image_seq_len")]
    pub base_image_seq_len: usize,
    /// Reference high sequence length (`4096`, i.e. 1024px latent patches).
    #[serde(default = "default_max_image_seq_len")]
    pub max_image_seq_len: usize,
}

impl Default for FlowMatchEulerDiscreteConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: default_num_train_timesteps(),
            shift: default_shift(),
            use_dynamic_shifting: false,
            base_shift: default_base_shift(),
            max_shift: default_max_shift(),
            base_image_seq_len: default_base_image_seq_len(),
            max_image_seq_len: default_max_image_seq_len(),
        }
    }
}

/// Compute Diffusers resolution-dependent log-SNR shift `mu`.
pub fn calculate_dynamic_shift(image_seq_len: usize, cfg: &FlowMatchEulerDiscreteConfig) -> f32 {
    let denom = (cfg.max_image_seq_len.saturating_sub(cfg.base_image_seq_len)).max(1) as f32;
    let m = (cfg.max_shift - cfg.base_shift) / denom;
    let b = cfg.base_shift - m * (cfg.base_image_seq_len as f32);
    (image_seq_len as f32) * m + b
}

/// Rectified-flow Euler discrete scheduler for multi-step latent denoising.
#[derive(Debug, Clone)]
pub struct FlowMatchEulerDiscreteScheduler {
    config: FlowMatchEulerDiscreteConfig,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
}

impl FlowMatchEulerDiscreteScheduler {
    /// Construct a scheduler from configuration.
    pub fn new(config: FlowMatchEulerDiscreteConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
        }
    }

    /// Return scheduler configuration.
    pub fn config(&self) -> &FlowMatchEulerDiscreteConfig {
        &self.config
    }

    /// Configure the active inference schedule for `num_inference_steps` (and optional `mu` shift).
    pub fn set_timesteps(&mut self, num_inference_steps: usize, mu: Option<f32>) -> Result<()> {
        if num_inference_steps == 0 {
            return Err(ImageError::InvalidInput(
                "num_inference_steps must be positive".to_string(),
            ));
        }

        let max_t = self.config.num_train_timesteps as f32;
        let min_sigma = 1.0 / max_t;
        let shift = if self.config.use_dynamic_shifting {
            mu.unwrap_or(self.config.base_shift).exp()
        } else {
            self.config.shift
        };
        if max_t == 0.0 || !shift.is_finite() || shift <= 0.0 {
            return Err(ImageError::InvalidInput(
                "training timestep count and effective shift must be finite and positive".into(),
            ));
        }
        let mut sigmas = Vec::new();
        sigmas
            .try_reserve_exact(num_inference_steps.saturating_add(1))
            .map_err(|e| {
                ImageError::InvalidInput(format!(
                    "cannot allocate {num_inference_steps} Euler steps: {e}"
                ))
            })?;
        for i in 0..num_inference_steps {
            let frac = if num_inference_steps == 1 {
                0.0
            } else {
                i as f32 / (num_inference_steps - 1) as f32
            };
            let t_norm = 1.0 - frac * (1.0 - min_sigma);
            // Static and exponential shifting have the same rational form.
            let numerator = shift * t_norm;
            let shifted = numerator / ((1.0 - t_norm) + numerator);
            if !shifted.is_finite()
                || shifted <= 0.0
                || sigmas.last().is_some_and(|&prev| prev <= shifted)
            {
                return Err(ImageError::InvalidInput(
                    "Euler sigmas must decrease strictly to zero".into(),
                ));
            }
            sigmas.push(shifted);
        }
        sigmas.push(0.0);

        self.timesteps = sigmas[..num_inference_steps]
            .iter()
            .map(|&s| s * max_t)
            .collect();
        self.sigmas = sigmas;
        Ok(())
    }

    /// Return noise-level schedule (`len == timesteps.len() + 1`, ending in `0.0`).
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// Return discrete timesteps (`sigma * num_train_timesteps`).
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Interpolate clean `sample` with Gaussian `noise` at `step_index`: `sigma * noise + (1 - sigma) * sample`.
    pub fn scale_noise(&self, sample: &Array, step_index: usize, noise: &Array) -> Result<Array> {
        let sigma = *self.sigmas.get(step_index).ok_or_else(|| {
            ImageError::InvalidInput(format!(
                "step_index {step_index} out of bounds for schedule len {}",
                self.sigmas.len()
            ))
        })?;
        let s = Array::from_f32(sigma);
        let one_minus = Array::from_f32(1.0 - sigma);
        Ok(noise.multiply(&s).add(&sample.multiply(&one_minus)))
    }

    /// Advance one Euler flow step: `sample + (sigmas[step + 1] - sigmas[step]) * model_output`.
    pub fn step(&self, model_output: &Array, step_index: usize, sample: &Array) -> Result<Array> {
        if step_index >= self.timesteps.len() {
            return Err(ImageError::InvalidInput(format!(
                "step_index {step_index} out of bounds for sigmas len {}",
                self.sigmas.len()
            )));
        }
        let dt = self.sigmas[step_index + 1] - self.sigmas[step_index];
        Ok(sample.add(&model_output.multiply(&Array::from_f32(dt))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_and_dynamic_schedules_decrease_monotonically_to_zero() {
        let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig {
            shift: 3.0,
            ..FlowMatchEulerDiscreteConfig::default()
        });
        sched.set_timesteps(4, None).unwrap();
        let sig = sched.sigmas();
        assert_eq!(sig.len(), 5);
        assert!((sig[0] - 1.0).abs() < 1e-5);
        assert!((sig[4] - 0.0).abs() < 1e-6);
        assert!(sig.windows(2).all(|w| w[0] > w[1]));

        let dyn_cfg = FlowMatchEulerDiscreteConfig {
            use_dynamic_shifting: true,
            ..FlowMatchEulerDiscreteConfig::default()
        };
        let mu = calculate_dynamic_shift(4096, &dyn_cfg);
        assert!((mu - 1.15).abs() < 1e-4);
        let mut d_sched = FlowMatchEulerDiscreteScheduler::new(dyn_cfg);
        d_sched.set_timesteps(10, Some(mu)).unwrap();
        assert!(d_sched.sigmas().windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn invalid_schedule_does_not_replace_a_working_one() {
        let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig {
            use_dynamic_shifting: true,
            ..Default::default()
        });
        sched.set_timesteps(4, None).unwrap();
        let initial = sched.sigmas().to_vec();
        for mu in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(sched.set_timesteps(4, Some(mu)).is_err());
        }
        assert!(sched.set_timesteps(usize::MAX, None).is_err());
        assert_eq!(sched.sigmas(), initial);
    }

    #[test]
    fn euler_step_and_scale_noise_match_linear_flow() {
        let mut sched =
            FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig::default());
        sched.set_timesteps(2, None).unwrap();
        // sigma[0] = 1.0, sigma[1] ~ 0.001, sigma[2] = 0.0
        let sample = Array::from_f32_slice(&[2.0, 4.0], &[1, 2]);
        let noise = Array::from_f32_slice(&[10.0, 20.0], &[1, 2]);
        let noisy = sched.scale_noise(&sample, 0, &noise).unwrap();
        noisy.eval();
        assert!((noisy.as_slice::<f32>()[0] - 10.0).abs() < 1e-4);

        let velocity = Array::from_f32_slice(&[8.0, 16.0], &[1, 2]); // noise - sample
        let next = sched.step(&velocity, 0, &noisy).unwrap();
        let out = sched.step(&velocity, 1, &next).unwrap();
        out.eval();
        // Integrating from sigma=1 -> 0 with exact velocity (noise - sample) recovers sample.
        assert!((out.as_slice::<f32>()[0] - 2.0).abs() < 1e-3);
        assert!((out.as_slice::<f32>()[1] - 4.0).abs() < 1e-3);
    }
}
