//! Flow-matching diffusion schedulers for Wan2.1 / Wan2.2 pipelines.
//!
//! Implements Diffusers `UniPCMultistepScheduler` (`flow_prediction`,
//! `flow_shift`, `bh1`/`bh2`, `solver_order`, `lower_order_final`) and wraps
//! [`pmetal_image::FlowMatchEulerDiscreteScheduler`] behind a common interface.

use pmetal_image::{FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler};
use pmetal_runtime::compat::{Array, Dtype};
use serde::{Deserialize, Serialize};

use crate::error::{Result, VideoError};

fn default_num_train_timesteps() -> usize {
    1000
}
fn default_flow_shift() -> f32 {
    5.0
}
fn default_solver_order() -> usize {
    2
}
fn default_solver_type() -> String {
    "bh2".to_string()
}
fn default_prediction_type() -> String {
    "flow_prediction".to_string()
}
fn default_final_sigmas_type() -> String {
    "zero".to_string()
}
fn default_true() -> bool {
    true
}

/// Configuration for [`UniPCMultistepScheduler`], matching `scheduler/scheduler_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniPCMultistepConfig {
    /// Total training timesteps (`1000`).
    #[serde(default = "default_num_train_timesteps")]
    pub num_train_timesteps: usize,
    /// Flow-matching time shift (`5.0` for TI2V-5B, `3.0` for A14B).
    #[serde(default = "default_flow_shift")]
    pub flow_shift: f32,
    /// Predictor/corrector multistep order (`2`).
    #[serde(default = "default_solver_order")]
    pub solver_order: usize,
    /// Convert network output to clean sample estimate `x0` before integration.
    #[serde(default = "default_true")]
    pub predict_x0: bool,
    /// Solver kernel variant (`"bh1"` or `"bh2"`).
    #[serde(default = "default_solver_type")]
    pub solver_type: String,
    /// Network output parameterization (`"flow_prediction"`).
    #[serde(default = "default_prediction_type")]
    pub prediction_type: String,
    /// Lower solver order at final steps (`true`).
    #[serde(default = "default_true")]
    pub lower_order_final: bool,
    /// Terminal sigma behavior (`"zero"` or `"sigma_min"`).
    #[serde(default = "default_final_sigmas_type")]
    pub final_sigmas_type: String,
    /// Use rectified flow sigmas (`true` for Wan).
    #[serde(default = "default_true")]
    pub use_flow_sigmas: bool,
    /// Optional dynamic shifting (`false` for standard Wan).
    #[serde(default)]
    pub use_dynamic_shifting: bool,
    /// Indices where corrector update is skipped.
    #[serde(default)]
    pub disable_corrector: Vec<usize>,
}

impl Default for UniPCMultistepConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: default_num_train_timesteps(),
            flow_shift: default_flow_shift(),
            solver_order: default_solver_order(),
            predict_x0: true,
            solver_type: default_solver_type(),
            prediction_type: default_prediction_type(),
            lower_order_final: true,
            final_sigmas_type: default_final_sigmas_type(),
            use_flow_sigmas: true,
            use_dynamic_shifting: false,
            disable_corrector: Vec::new(),
        }
    }
}

/// Flow-matching `UniPCMultistepScheduler` matching Diffusers `WanPipeline` / `WanImageToVideoPipeline`.
#[derive(Debug, Clone)]
pub struct UniPCMultistepScheduler {
    config: UniPCMultistepConfig,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    model_outputs: Vec<Option<Array>>,
    timestep_list: Vec<f32>,
    last_sample: Option<Array>,
    lower_order_nums: usize,
    this_order: usize,
    step_index: usize,
}

impl UniPCMultistepScheduler {
    /// Construct a new scheduler from config.
    pub fn new(config: UniPCMultistepConfig) -> Self {
        let order = config.solver_order.max(1);
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            model_outputs: vec![None; order],
            timestep_list: vec![0.0; order],
            last_sample: None,
            lower_order_nums: 0,
            this_order: 1,
            step_index: 0,
        }
    }

    /// Initialize sigma/timestep schedules for `num_inference_steps`.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> Result<()> {
        if num_inference_steps == 0 {
            return Err(VideoError::InvalidInput(
                "num_inference_steps must be >= 1".into(),
            ));
        }
        let n = num_inference_steps;
        let t_max = self.config.num_train_timesteps.max(1) as f32;
        let start = 1.0f32;
        let end = 1.0f32 / t_max;

        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            // Matches np.linspace(1, 1/T, n + 1)[:-1]
            let s = start + (end - start) * (i as f32) / (n as f32);
            let shifted = self.config.flow_shift * s / (1.0 + (self.config.flow_shift - 1.0) * s);
            sigmas.push(shifted);
        }
        if let Some(first) = sigmas.first_mut()
            && (*first - 1.0).abs() < 1e-6
        {
            *first -= 1e-6;
        }
        let timesteps: Vec<f32> = sigmas.iter().map(|&s| (s * t_max).round()).collect();
        let sigma_last = if self.config.final_sigmas_type == "sigma_min" {
            *sigmas.last().unwrap_or(&0.0)
        } else {
            0.0
        };
        sigmas.push(sigma_last);

        let order = self.config.solver_order.max(1);
        self.sigmas = sigmas;
        self.timesteps = timesteps;
        self.model_outputs = vec![None; order];
        self.timestep_list = vec![0.0; order];
        self.last_sample = None;
        self.lower_order_nums = 0;
        self.this_order = 1;
        self.step_index = 0;
        Ok(())
    }

    /// Discrete timesteps along the denoising trajectory.
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Current sigma schedule (`timesteps().len() + 1` elements).
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    fn alpha_sigma(sigma: f64) -> (f64, f64) {
        (1.0 - sigma, sigma)
    }

    fn lambda_of(sigma: f64) -> f64 {
        let (alpha, sig) = Self::alpha_sigma(sigma);
        alpha.ln() - sig.ln()
    }

    fn bh_factor(&self, hh: f64) -> Result<f64> {
        match self.config.solver_type.as_str() {
            "bh1" => Ok(hh),
            "bh2" => Ok(hh.exp_m1()),
            other => Err(VideoError::InvalidConfig(format!(
                "unsupported UniPC solver_type '{other}'"
            ))),
        }
    }

    fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
        let n = b.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        for col in 0..n {
            let mut piv = col;
            let mut best = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                let v = row[col].abs();
                if v > best {
                    best = v;
                    piv = r;
                }
            }
            if best < 1e-18 {
                return Err(VideoError::InvalidInput(
                    "singular system in UniPC linear solve".into(),
                ));
            }
            if piv != col {
                a.swap(col, piv);
                b.swap(col, piv);
            }
            let diag = a[col][col];
            for val in a[col].iter_mut().take(n).skip(col) {
                *val /= diag;
            }
            b[col] /= diag;
            for r in 0..n {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor != 0.0 {
                    for j in col..n {
                        a[r][j] -= factor * a[col][j];
                    }
                    b[r] -= factor * b[col];
                }
            }
        }
        Ok(b)
    }

    fn convert_model_output(&self, model_output: &Array, sample: &Array) -> Result<Array> {
        let s = sample.as_dtype(Dtype::Float32.as_i32());
        let out = model_output.as_dtype(Dtype::Float32.as_i32());
        let sigma_t = self.sigmas[self.step_index];
        let (alpha_t, _) = Self::alpha_sigma(f64::from(sigma_t));
        if self.config.predict_x0 {
            match self.config.prediction_type.as_str() {
                "flow_prediction" => Ok(s.subtract(&out.multiply(&Array::from_f32(sigma_t)))),
                "epsilon" => Ok(s
                    .subtract(&out.multiply(&Array::from_f32(sigma_t)))
                    .divide(&Array::from_f32(alpha_t as f32))),
                "sample" => Ok(out),
                other => Err(VideoError::InvalidConfig(format!(
                    "unsupported UniPC prediction_type '{other}'"
                ))),
            }
        } else {
            Ok(out)
        }
    }

    fn uni_c_update(
        &self,
        this_model_output: &Array,
        last_sample: &Array,
        this_sample: &Array,
        order: usize,
    ) -> Result<Array> {
        let m0 = self
            .model_outputs
            .last()
            .and_then(|o| o.as_ref())
            .ok_or_else(|| VideoError::InvalidInput("missing m0 in UniC".into()))?;
        let sigma_t = f64::from(self.sigmas[self.step_index]);
        let sigma_s0 = f64::from(self.sigmas[self.step_index - 1]);
        if sigma_t <= 0.0 && self.config.predict_x0 {
            return Ok(m0.clone());
        }
        let (alpha_t, sigma_t) = Self::alpha_sigma(sigma_t);
        let lambda_t = Self::lambda_of(sigma_t);
        let lambda_s0 = Self::lambda_of(sigma_s0);
        let h = lambda_t - lambda_s0;

        let mut rks = Vec::with_capacity(order);
        let mut d1s = Vec::with_capacity(order.saturating_sub(1));
        for i in 1..order {
            let si = self.step_index - (i + 1);
            let mi = self.model_outputs[self.model_outputs.len() - 1 - i]
                .as_ref()
                .ok_or_else(|| VideoError::InvalidInput("missing history in UniC".into()))?;
            let lambda_si = Self::lambda_of(f64::from(self.sigmas[si]));
            let rk = (lambda_si - lambda_s0) / h;
            rks.push(rk);
            d1s.push(mi.subtract(m0).divide(&Array::from_f32(rk as f32)));
        }
        rks.push(1.0);

        let hh = if self.config.predict_x0 { -h } else { h };
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let b_h = self.bh_factor(hh)?;
        let mut r_mat: Vec<Vec<f64>> = Vec::with_capacity(order);
        let mut b_vec = Vec::with_capacity(order);
        let mut fact = 1.0f64;
        for i in 1..=order {
            r_mat.push(rks.iter().map(|&r| r.powi((i - 1) as i32)).collect());
            b_vec.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
        let rhos_c = if order == 1 {
            vec![0.5]
        } else {
            Self::solve_linear(r_mat, b_vec)?
        };

        let x = last_sample.as_dtype(Dtype::Float32.as_i32());
        let x_t_ = x
            .multiply(&Array::from_f32((sigma_t / sigma_s0) as f32))
            .subtract(&m0.multiply(&Array::from_f32((alpha_t * h_phi_1) as f32)));
        let mut corr_res = this_model_output
            .subtract(m0)
            .multiply(&Array::from_f32(rhos_c[order - 1] as f32));
        for (k, d1) in d1s.iter().enumerate() {
            corr_res = corr_res.add(&d1.multiply(&Array::from_f32(rhos_c[k] as f32)));
        }
        let res = x_t_.subtract(&corr_res.multiply(&Array::from_f32((alpha_t * b_h) as f32)));
        Ok(res.as_dtype(this_sample.dtype().as_i32()))
    }

    fn uni_p_update(&self, sample: &Array, order: usize) -> Result<Array> {
        let m0 = self
            .model_outputs
            .last()
            .and_then(|o| o.as_ref())
            .ok_or_else(|| VideoError::InvalidInput("missing m0 in UniP".into()))?;
        let sigma_t_raw = f64::from(self.sigmas[self.step_index + 1]);
        let sigma_s0_raw = f64::from(self.sigmas[self.step_index]);

        // Final step reaches sigma_t = 0.0: in flow-matching x0-prediction, the exact
        // analytical limit (h -> +inf, hh -> -inf, expm1(hh) -> -1, sigma_t / sigma_s0 -> 0)
        // is `m0` (clean prediction).
        if sigma_t_raw <= 0.0 && self.config.predict_x0 {
            return Ok(m0.as_dtype(sample.dtype().as_i32()));
        }

        let (alpha_t, sigma_t) = Self::alpha_sigma(sigma_t_raw);
        let lambda_t = Self::lambda_of(sigma_t);
        let lambda_s0 = Self::lambda_of(sigma_s0_raw);
        let h = lambda_t - lambda_s0;

        let mut rks = Vec::with_capacity(order);
        let mut d1s = Vec::with_capacity(order.saturating_sub(1));
        for i in 1..order {
            let si = self.step_index - i;
            let mi = self.model_outputs[self.model_outputs.len() - 1 - i]
                .as_ref()
                .ok_or_else(|| VideoError::InvalidInput("missing history in UniP".into()))?;
            let lambda_si = Self::lambda_of(f64::from(self.sigmas[si]));
            let rk = (lambda_si - lambda_s0) / h;
            rks.push(rk);
            d1s.push(mi.subtract(m0).divide(&Array::from_f32(rk as f32)));
        }
        rks.push(1.0);

        let hh = if self.config.predict_x0 { -h } else { h };
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let b_h = self.bh_factor(hh)?;
        let mut r_mat: Vec<Vec<f64>> = Vec::with_capacity(order);
        let mut b_vec = Vec::with_capacity(order);
        let mut fact = 1.0f64;
        for i in 1..=order {
            r_mat.push(rks.iter().map(|&r| r.powi((i - 1) as i32)).collect());
            b_vec.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
        let rhos_p = if d1s.is_empty() {
            Vec::new()
        } else if order == 2 {
            vec![0.5]
        } else {
            let n_sub = order - 1;
            let r_sub: Vec<Vec<f64>> = r_mat[..n_sub]
                .iter()
                .map(|row| row[..n_sub].to_vec())
                .collect();
            Self::solve_linear(r_sub, b_vec[..n_sub].to_vec())?
        };

        let x = sample.as_dtype(Dtype::Float32.as_i32());
        let x_t_ = x
            .multiply(&Array::from_f32((sigma_t / sigma_s0_raw) as f32))
            .subtract(&m0.multiply(&Array::from_f32((alpha_t * h_phi_1) as f32)));
        let out = if d1s.is_empty() {
            x_t_
        } else {
            let mut pred_res = d1s[0].multiply(&Array::from_f32(rhos_p[0] as f32));
            for (k, d1) in d1s.iter().enumerate().skip(1) {
                pred_res = pred_res.add(&d1.multiply(&Array::from_f32(rhos_p[k] as f32)));
            }
            x_t_.subtract(&pred_res.multiply(&Array::from_f32((alpha_t * b_h) as f32)))
        };
        Ok(out.as_dtype(sample.dtype().as_i32()))
    }

    /// Perform one UniPC predictor (+ optional corrector) step on `sample`.
    pub fn step(&mut self, model_output: &Array, sample: &Array) -> Result<Array> {
        if self.step_index >= self.timesteps.len() {
            return Err(VideoError::InvalidInput(
                "UniPC step called beyond configured timesteps".into(),
            ));
        }

        let mut working_sample = sample.clone();
        let use_corrector = self.step_index > 0
            && !self
                .config
                .disable_corrector
                .contains(&(self.step_index - 1))
            && self.last_sample.is_some();

        let model_output_convert = self.convert_model_output(model_output, sample)?;
        if use_corrector {
            let last = self
                .last_sample
                .as_ref()
                .ok_or_else(|| VideoError::InvalidInput("missing last_sample".into()))?;
            working_sample =
                self.uni_c_update(&model_output_convert, last, sample, self.this_order)?;
        }

        let len = self.model_outputs.len();
        for i in 0..len - 1 {
            self.model_outputs[i] = self.model_outputs[i + 1].take();
            self.timestep_list[i] = self.timestep_list[i + 1];
        }
        self.model_outputs[len - 1] = Some(model_output_convert);
        self.timestep_list[len - 1] = self.timesteps[self.step_index];

        let max_order = self.config.solver_order.max(1);
        let this_order = if self.config.lower_order_final {
            max_order.min(self.timesteps.len() - self.step_index)
        } else {
            max_order
        };
        self.this_order = this_order.min(self.lower_order_nums + 1).max(1);

        self.last_sample = Some(working_sample.clone());
        let prev_sample = self.uni_p_update(&working_sample, self.this_order)?;

        if self.lower_order_nums < max_order {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
        Ok(prev_sample)
    }
}

/// Unified scheduler supporting both [`UniPCMultistepScheduler`] and [`FlowMatchEulerDiscreteScheduler`].
#[derive(Debug, Clone)]
pub enum WanScheduler {
    /// Default Wan flow-matching UniPC multistep solver.
    UniPc(Box<UniPCMultistepScheduler>),
    /// First-order rectified-flow Euler solver (e.g. distilled checkpoints).
    Euler {
        /// Underlying FLUX/SD3/Wan Euler scheduler.
        inner: FlowMatchEulerDiscreteScheduler,
        /// Current step cursor.
        step_index: usize,
    },
}

impl WanScheduler {
    /// Initialize from `scheduler_config.json` or explicit kind + flow shift.
    pub fn from_config(
        kind: crate::config::WanSchedulerKind,
        flow_shift_override: Option<f32>,
        scheduler_json: Option<&serde_json::Value>,
    ) -> Result<Self> {
        let inferred_euler = scheduler_json
            .and_then(|v| v.get("_class_name"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.contains("Euler"));

        let use_euler = match kind {
            crate::config::WanSchedulerKind::Auto => inferred_euler,
            crate::config::WanSchedulerKind::Euler => true,
            crate::config::WanSchedulerKind::UniPc => false,
        };

        if use_euler {
            let mut cfg = if let Some(val) = scheduler_json {
                serde_json::from_value::<FlowMatchEulerDiscreteConfig>(val.clone())
                    .unwrap_or_default()
            } else {
                FlowMatchEulerDiscreteConfig::default()
            };
            cfg.shift = flow_shift_override.unwrap_or_else(|| {
                scheduler_json
                    .and_then(|v| v.get("flow_shift").or_else(|| v.get("shift")))
                    .and_then(|v| v.as_f64())
                    .map(|s| s as f32)
                    .unwrap_or(5.0)
            });
            Ok(Self::Euler {
                inner: FlowMatchEulerDiscreteScheduler::new(cfg),
                step_index: 0,
            })
        } else {
            let mut cfg = if let Some(val) = scheduler_json {
                serde_json::from_value::<UniPCMultistepConfig>(val.clone()).unwrap_or_default()
            } else {
                UniPCMultistepConfig::default()
            };
            if let Some(shift) = flow_shift_override {
                cfg.flow_shift = shift;
            }
            Ok(Self::UniPc(Box::new(UniPCMultistepScheduler::new(cfg))))
        }
    }

    /// Initialize discrete timesteps (`0..=1000` scale).
    pub fn set_timesteps(&mut self, steps: usize) -> Result<()> {
        match self {
            Self::UniPc(u) => u.set_timesteps(steps),
            Self::Euler { inner, step_index } => {
                inner.set_timesteps(steps, None)?;
                *step_index = 0;
                Ok(())
            }
        }
    }

    /// Return timestep values in `[0, num_train_timesteps]` scale.
    pub fn timesteps(&self) -> Vec<f32> {
        match self {
            Self::UniPc(u) => u.timesteps().to_vec(),
            Self::Euler { inner, .. } => inner
                .sigmas()
                .iter()
                .take(inner.timesteps().len())
                .map(|s| (s * (inner.config().num_train_timesteps as f32)).round())
                .collect(),
        }
    }

    /// Return current sigma schedule.
    pub fn sigmas(&self) -> &[f32] {
        match self {
            Self::UniPc(u) => u.sigmas(),
            Self::Euler { inner, .. } => inner.sigmas(),
        }
    }

    /// Advance one denoising step from `sample`.
    pub fn step(&mut self, model_output: &Array, sample: &Array) -> Result<Array> {
        match self {
            Self::UniPc(u) => u.step(model_output, sample),
            Self::Euler { inner, step_index } => {
                let out = inner.step(model_output, *step_index, sample)?;
                *step_index += 1;
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unipc_schedule_and_linear_flow_ode_converges() {
        let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            flow_shift: 5.0,
            ..Default::default()
        });
        sched.set_timesteps(8).unwrap();
        assert_eq!(sched.timesteps().len(), 8);
        assert_eq!(sched.sigmas().len(), 9);
        assert!((sched.sigmas()[0] - (1.0 - 1e-6)).abs() < 1e-5);
        assert_eq!(*sched.sigmas().last().unwrap(), 0.0);

        // Straight-line rectified flow trajectory: x(t) = (1 - t)*x0 + t*noise,
        // constant velocity v = noise - x0.
        let x0 = Array::from_slice(&[0.25f32, -0.5, 0.75, -0.1], &[1, 4]);
        let noise = Array::from_slice(&[1.2f32, 0.4, -0.9, 0.6], &[1, 4]);
        let v = noise.subtract(&x0);
        let sigma0 = sched.sigmas()[0];
        let mut x = x0
            .multiply(&Array::from_f32(1.0 - sigma0))
            .add(&noise.multiply(&Array::from_f32(sigma0)));
        for _ in 0..sched.timesteps().len() {
            x = sched.step(&v, &x).unwrap();
        }
        x.eval();
        let got = x.as_slice::<f32>();
        let want = [0.25f32, -0.5, 0.75, -0.1];
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-3, "got {g} vs want {w}");
        }
    }
}
