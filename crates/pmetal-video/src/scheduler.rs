//! Flow-matching diffusion schedulers for Wan2.1 / Wan2.2 pipelines.
//!
//! Implements Diffusers `UniPCMultistepScheduler` (`flow_prediction`,
//! `flow_shift`, `bh1`/`bh2`, `solver_order`, `lower_order_final`) and wraps
//! [`pmetal_image::FlowMatchEulerDiscreteScheduler`] behind a common interface.

use pmetal_image::{FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler};
use pmetal_runtime::compat::{Array, Dtype};
use serde::{Deserialize, Serialize};

use crate::error::{Result, VideoError};
use crate::unipc_schedule::{self, UniPPlan, UnipcScheduleError, UnipcScheduleParams};

impl From<UnipcScheduleError> for VideoError {
    fn from(err: UnipcScheduleError) -> Self {
        match err {
            UnipcScheduleError::InvalidConfig(msg) => Self::InvalidConfig(msg),
            UnipcScheduleError::InvalidInput(msg) => Self::InvalidInput(msg),
        }
    }
}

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
    /// Network output parameterization (`"flow_prediction"`, `"epsilon"`, `"sample"` or `"v_prediction"`).
    #[serde(default = "default_prediction_type")]
    pub prediction_type: String,
    /// Lower solver order at final steps (`true`).
    #[serde(default = "default_true")]
    pub lower_order_final: bool,
    /// Terminal sigma behavior (`"zero"` or `"sigma_min"`).
    #[serde(default = "default_final_sigmas_type")]
    pub final_sigmas_type: String,
    /// Wan requires rectified flow sigmas. Beta schedules are unsupported.
    #[serde(default = "default_true")]
    pub use_flow_sigmas: bool,
    /// Optional dynamic shifting via [`UniPCMultistepScheduler::set_timesteps_with_mu`].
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
    last_sample: Option<Array>,
    lower_order_nums: usize,
    this_order: usize,
    step_index: usize,
}

impl UniPCMultistepScheduler {
    /// Construct a new scheduler from config.
    pub fn new(config: UniPCMultistepConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            model_outputs: Vec::new(),
            last_sample: None,
            lower_order_nums: 0,
            this_order: 1,
            step_index: 0,
        }
    }

    /// Initialize sigma/timestep schedules for `num_inference_steps`.
    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> Result<()> {
        self.set_timesteps_with_mu(num_inference_steps, None)
    }

    /// Configure an exponential time shift with the caller's resolution-dependent
    /// log shift `mu` when `use_dynamic_shifting` is enabled.
    pub fn set_timesteps_with_mu(
        &mut self,
        num_inference_steps: usize,
        mu: Option<f32>,
    ) -> Result<()> {
        let params = UnipcScheduleParams {
            num_train_timesteps: self.config.num_train_timesteps,
            flow_shift: self.config.flow_shift,
            solver_order: self.config.solver_order,
            final_sigmas_type: self.config.final_sigmas_type.as_str(),
            use_flow_sigmas: self.config.use_flow_sigmas,
            use_dynamic_shifting: self.config.use_dynamic_shifting,
        };
        let sched = unipc_schedule::build_unipc_schedule(&params, num_inference_steps, mu)?;
        self.sigmas = sched.sigmas;
        self.timesteps = sched.timesteps;
        self.model_outputs = vec![None; sched.history_len];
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

    #[cfg(test)]
    fn lambda_of(sigma: f64) -> f64 {
        unipc_schedule::lambda_of(sigma)
    }

    #[cfg(test)]
    fn bh_factor(&self, hh: f64) -> Result<f64> {
        Ok(unipc_schedule::bh_factor(
            self.config.solver_type.as_str(),
            hh,
        )?)
    }

    fn convert_model_output(&self, model_output: &Array, sample: &Array) -> Result<Array> {
        let s = sample.as_dtype(Dtype::Float32.as_i32());
        let out = model_output.as_dtype(Dtype::Float32.as_i32());
        let sigma_t = self.sigmas[self.step_index];
        let (alpha_t, _) = unipc_schedule::alpha_sigma(f64::from(sigma_t));
        let alpha = || Array::from_f32(alpha_t as f32);
        let sigma = || Array::from_f32(sigma_t);
        // For rectified flow, x = alpha*x0 + sigma*epsilon and
        // v = epsilon - x0. Either solver can consume a flow velocity.
        match (self.config.predict_x0, self.config.prediction_type.as_str()) {
            (true, "flow_prediction") => Ok(s.subtract(&out.multiply(&sigma()))),
            (false, "flow_prediction") => Ok(s.add(&out.multiply(&alpha()))),
            (true, "epsilon") => Ok(s.subtract(&out.multiply(&sigma())).divide(&alpha())),
            (false, "sample") => Ok(s.subtract(&out.multiply(&alpha())).divide(&sigma())),
            (true, "sample") | (false, "epsilon") => Ok(out),
            (true, "v_prediction") => Ok(s.multiply(&alpha()).subtract(&out.multiply(&sigma()))),
            (false, "v_prediction") => Ok(out.multiply(&alpha()).add(&s.multiply(&sigma()))),
            (_, other) => Err(VideoError::InvalidConfig(format!(
                "unsupported UniPC prediction_type '{other}'"
            ))),
        }
    }

    #[cfg(test)]
    fn coefficients(&self, source: f64, target: f64) -> (f64, f64) {
        unipc_schedule::coefficients(self.config.predict_x0, source, target)
    }

    #[cfg(test)]
    fn h_phi_k_taylor(hh: f64, k: usize) -> f64 {
        unipc_schedule::h_phi_k_taylor(hh, k)
    }

    #[cfg(test)]
    fn phi_rhs(&self, hh: f64, order: usize, b_h: f64) -> Vec<f64> {
        unipc_schedule::phi_rhs(hh, order, b_h)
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
        let Some(coeffs) = unipc_schedule::compute_uni_c_coeffs(
            &self.sigmas,
            self.step_index,
            order,
            self.config.predict_x0,
            self.config.solver_type.as_str(),
        )?
        else {
            return Ok(this_sample.clone());
        };
        let mut d1s = Vec::with_capacity(order.saturating_sub(1));
        for i in 1..order {
            let mi = self.model_outputs[self.model_outputs.len() - 1 - i]
                .as_ref()
                .ok_or_else(|| VideoError::InvalidInput("missing history in UniC".into()))?;
            d1s.push(
                mi.subtract(m0)
                    .divide(&Array::from_f32(coeffs.rks[i - 1] as f32)),
            );
        }

        let x = last_sample.as_dtype(Dtype::Float32.as_i32());
        let x_t_ = x
            .multiply(&Array::from_f32(coeffs.sample_scale as f32))
            .subtract(&m0.multiply(&Array::from_f32(
                (coeffs.model_scale * coeffs.h_phi_1) as f32,
            )));
        let mut corr_res = this_model_output
            .subtract(m0)
            .multiply(&Array::from_f32(coeffs.rhos[order - 1] as f32));
        for (k, d1) in d1s.iter().enumerate() {
            corr_res = corr_res.add(&d1.multiply(&Array::from_f32(coeffs.rhos[k] as f32)));
        }
        let res = x_t_.subtract(
            &corr_res.multiply(&Array::from_f32((coeffs.model_scale * coeffs.b_h) as f32)),
        );
        Ok(res.as_dtype(this_sample.dtype().as_i32()))
    }

    fn uni_p_update(&self, sample: &Array, order: usize) -> Result<Array> {
        let m0 = self
            .model_outputs
            .last()
            .and_then(|o| o.as_ref())
            .ok_or_else(|| VideoError::InvalidInput("missing m0 in UniP".into()))?;
        let coeffs = match unipc_schedule::compute_uni_p_coeffs(
            &self.sigmas,
            self.step_index,
            order,
            self.config.predict_x0,
            self.config.solver_type.as_str(),
        )? {
            UniPPlan::Identity => return Ok(sample.clone()),
            UniPPlan::CleanSample => {
                let sigma_s0_raw = f64::from(self.sigmas[self.step_index]);
                let clean = if self.config.predict_x0 {
                    m0.clone()
                } else {
                    sample
                        .as_dtype(Dtype::Float32.as_i32())
                        .subtract(&m0.multiply(&Array::from_f32(sigma_s0_raw as f32)))
                        .divide(&Array::from_f32((1.0 - sigma_s0_raw) as f32))
                };
                return Ok(clean.as_dtype(sample.dtype().as_i32()));
            }
            UniPPlan::Update(coeffs) => coeffs,
        };
        let mut d1s = Vec::with_capacity(order.saturating_sub(1));
        for i in 1..order {
            let mi = self.model_outputs[self.model_outputs.len() - 1 - i]
                .as_ref()
                .ok_or_else(|| VideoError::InvalidInput("missing history in UniP".into()))?;
            d1s.push(
                mi.subtract(m0)
                    .divide(&Array::from_f32(coeffs.rks[i - 1] as f32)),
            );
        }

        let x = sample.as_dtype(Dtype::Float32.as_i32());
        let x_t_ = x
            .multiply(&Array::from_f32(coeffs.sample_scale as f32))
            .subtract(&m0.multiply(&Array::from_f32(
                (coeffs.model_scale * coeffs.h_phi_1) as f32,
            )));
        let out = if d1s.is_empty() {
            x_t_
        } else {
            let mut pred_res = d1s[0].multiply(&Array::from_f32(coeffs.rhos[0] as f32));
            for (k, d1) in d1s.iter().enumerate().skip(1) {
                pred_res = pred_res.add(&d1.multiply(&Array::from_f32(coeffs.rhos[k] as f32)));
            }
            x_t_.subtract(
                &pred_res.multiply(&Array::from_f32((coeffs.model_scale * coeffs.b_h) as f32)),
            )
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
        }
        self.model_outputs[len - 1] = Some(model_output_convert);

        let max_order = len;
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
                serde_json::from_value::<FlowMatchEulerDiscreteConfig>(val.clone())?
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
            if flow_shift_override.is_some() {
                cfg.use_dynamic_shifting = false;
            }
            Ok(Self::Euler {
                inner: FlowMatchEulerDiscreteScheduler::new(cfg),
                step_index: 0,
            })
        } else {
            let mut cfg = if let Some(val) = scheduler_json {
                serde_json::from_value::<UniPCMultistepConfig>(val.clone())?
            } else {
                UniPCMultistepConfig::default()
            };
            if let Some(shift) = flow_shift_override {
                cfg.flow_shift = shift;
                cfg.use_dynamic_shifting = false;
            }
            Ok(Self::UniPc(Box::new(UniPCMultistepScheduler::new(cfg))))
        }
    }

    /// Build the schedule for a Wan latent patch sequence. A dynamic
    /// checkpoint must specify both reference lengths and their log shifts.
    /// Image defaults would extrapolate far beyond the video training grid.
    pub fn for_sequence(
        kind: crate::config::WanSchedulerKind,
        flow_shift_override: Option<f32>,
        scheduler_json: Option<&serde_json::Value>,
        steps: usize,
        patches: usize,
    ) -> Result<Self> {
        let mut scheduler = Self::from_config(kind, flow_shift_override, scheduler_json)?;
        let dynamic = match &scheduler {
            Self::UniPc(u) => u.config.use_dynamic_shifting,
            Self::Euler { inner, .. } => inner.config().use_dynamic_shifting,
        };
        let mu = if dynamic {
            let json = scheduler_json.ok_or_else(|| {
                VideoError::InvalidConfig("missing dynamic shift parameters".into())
            })?;
            let cfg: FlowMatchEulerDiscreteConfig = serde_json::from_value(json.clone())?;
            if [
                "base_image_seq_len",
                "max_image_seq_len",
                "base_shift",
                "max_shift",
            ]
            .iter()
            .any(|key| json.get(key).is_none())
                || cfg.base_image_seq_len == 0
                || cfg.max_image_seq_len <= cfg.base_image_seq_len
                || patches == 0
                || json
                    .get("time_shift_type")
                    .is_some_and(|v| v != "exponential")
            {
                return Err(VideoError::InvalidConfig(
                    "dynamic Wan shifting needs exponential base_shift and max_shift with increasing base_image_seq_len and max_image_seq_len, or an explicit flow_shift override".into(),
                ));
            }
            Some(pmetal_image::calculate_dynamic_shift(patches, &cfg))
        } else {
            None
        };
        scheduler.set_timesteps_with_mu(steps, mu)?;
        Ok(scheduler)
    }

    /// Initialize discrete timesteps (`0..=1000` scale).
    pub fn set_timesteps(&mut self, steps: usize) -> Result<()> {
        self.set_timesteps_with_mu(steps, None)
    }

    /// Configure the inference grid with a resolution-dependent log shift.
    pub fn set_timesteps_with_mu(&mut self, steps: usize, mu: Option<f32>) -> Result<()> {
        match self {
            Self::UniPc(u) => u.set_timesteps_with_mu(steps, mu),
            Self::Euler { inner, step_index } => {
                inner.set_timesteps(steps, mu)?;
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
    fn minimum_sigma_repeats_the_last_step_and_history_is_bounded() {
        let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            final_sigmas_type: "sigma_min".into(),
            solver_order: usize::MAX,
            ..Default::default()
        });
        sched.set_timesteps(3).unwrap();
        assert_eq!(sched.model_outputs.len(), 3);
        assert!(sched.sigmas()[..3].windows(2).all(|s| s[0] > s[1]));
        assert_eq!(sched.sigmas()[3], sched.sigmas()[2]);
        assert!(sched.set_timesteps(usize::MAX).is_err());
        assert_eq!(sched.timesteps().len(), 3);
    }

    #[test]
    fn wan_sequence_grid_uses_video_anchors_or_an_explicit_override() {
        use crate::config::WanSchedulerKind::{Euler, UniPc};
        for kind in [Euler, UniPc] {
            let mut config = serde_json::json!({
                "use_dynamic_shifting":true,
                "base_image_seq_len":1024, "max_image_seq_len":3072,
                "base_shift":0.0, "max_shift":2.0
            });
            let grid = |cfg: &serde_json::Value, shift| {
                WanScheduler::for_sequence(kind, shift, Some(cfg), 5, 2048)
            };
            let dynamic = grid(&config, None).unwrap();
            let fixed = grid(&config, Some(1_f32.exp())).unwrap();
            assert_eq!(dynamic.sigmas(), fixed.sigmas());
            config["max_image_seq_len"] = 1024.into();
            assert!(grid(&config, None).is_err());
            assert_eq!(
                grid(&config, Some(1_f32.exp())).unwrap().sigmas(),
                fixed.sigmas()
            );
            assert!(grid(&serde_json::json!({"use_dynamic_shifting": true}), None).is_err());
        }
    }

    #[test]
    fn dynamic_shift_matches_the_equivalent_static_grid() {
        let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            use_dynamic_shifting: true,
            ..Default::default()
        });
        assert!(sched.set_timesteps(5).is_err());
        sched.set_timesteps_with_mu(5, Some(2.0_f32.ln())).unwrap();
        let mut fixed = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            flow_shift: 2.0,
            ..Default::default()
        });
        fixed.set_timesteps(5).unwrap();
        assert_eq!(sched.sigmas(), fixed.sigmas());
        let mut non_flow = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            use_flow_sigmas: false,
            ..Default::default()
        });
        assert!(non_flow.set_timesteps(5).is_err());
    }

    #[test]
    fn noise_and_data_updates_use_dual_coefficients() {
        // sigma_s=3/4, sigma_t=1/2 gives exp(h)=3. For bh2 the
        // model and correction multipliers both equal scale * expm1(±h).
        for (predict_x0, ratio, weight) in [(false, 2.0, 1.0), (true, 2.0 / 3.0, -1.0 / 3.0)] {
            let sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
                predict_x0,
                ..Default::default()
            });
            let (sample_scale, model_scale) = sched.coefficients(0.75, 0.5);
            let h =
                UniPCMultistepScheduler::lambda_of(0.5) - UniPCMultistepScheduler::lambda_of(0.75);
            let bh = sched.bh_factor(if predict_x0 { -h } else { h }).unwrap();
            assert!((sample_scale - ratio).abs() < 1e-12);
            assert!((model_scale * bh - weight).abs() < 1e-12);
        }
    }

    #[test]
    fn noise_solver_tracks_a_known_flow_through_both_endpoints() {
        // x0 = 1 and epsilon = 0 give x(sigma) = 1 - sigma, velocity -1.
        for terminal in ["zero", "sigma_min"] {
            for (prediction, value) in
                [("epsilon", 0.0), ("sample", 1.0), ("flow_prediction", -1.0)]
            {
                let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
                    predict_x0: false,
                    prediction_type: prediction.into(),
                    final_sigmas_type: terminal.into(),
                    ..Default::default()
                });
                sched.set_timesteps(6).unwrap();
                let mut x = Array::from_f32_slice(&[1.0 - sched.sigmas()[0]], &[1]);
                let output = Array::from_f32_slice(&[value], &[1]);
                for i in 1..=6 {
                    x = sched.step(&output, &x).unwrap();
                    x.eval();
                    let actual = x.as_slice::<f32>()[0];
                    let expected = 1.0 - sched.sigmas()[i];
                    assert!(
                        (actual - expected).abs() < 1e-5,
                        "{terminal} {prediction} step {i}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn malformed_scheduler_json_is_not_silently_defaulted() {
        let cfg = serde_json::json!({"num_train_timesteps": "bad"});
        use crate::config::WanSchedulerKind;
        for kind in [WanSchedulerKind::Euler, WanSchedulerKind::UniPc] {
            assert!(WanScheduler::from_config(kind, None, Some(&cfg)).is_err());
        }
    }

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

    #[test]
    fn unipc_uni_c_guards_equal_sigmas_and_tiny_hh_taylor() {
        let mut sched = UniPCMultistepScheduler::new(UniPCMultistepConfig {
            solver_order: 2,
            ..Default::default()
        });
        sched.sigmas = vec![0.5, 0.5, 0.25];
        sched.timesteps = vec![500.0, 500.0];
        sched.model_outputs = vec![
            Some(Array::from_f32_slice(&[1.0], &[1])),
            Some(Array::from_f32_slice(&[0.5], &[1])),
        ];
        sched.step_index = 1;
        let sample = Array::from_f32_slice(&[0.75], &[1]);
        let last = Array::from_f32_slice(&[0.8], &[1]);
        let m_now = Array::from_f32_slice(&[0.4], &[1]);
        let out = sched.uni_c_update(&m_now, &last, &sample, 2).unwrap();
        out.eval();
        assert_eq!(out.as_slice::<f32>(), &[0.75]);

        // Zero rk guard (repeated earlier sigma in history).
        sched.sigmas = vec![0.6, 0.6, 0.4];
        sched.step_index = 2;
        assert!(sched.uni_c_update(&m_now, &last, &sample, 2).is_err());

        // Tiny |hh| Taylor expansion matches analytic limits without cancellation.
        let hh = 1e-8_f64;
        let p1 = UniPCMultistepScheduler::h_phi_k_taylor(hh, 1);
        let p2 = UniPCMultistepScheduler::h_phi_k_taylor(hh, 2);
        let p3 = UniPCMultistepScheduler::h_phi_k_taylor(hh, 3);
        assert!((p1 - (hh / 2.0 + hh * hh / 6.0)).abs() < 1e-22);
        assert!((p2 - (hh / 6.0 + hh * hh / 24.0)).abs() < 1e-22);
        assert!((p3 - (hh / 24.0 + hh * hh / 120.0)).abs() < 1e-22);
        let rhs = sched.phi_rhs(hh, 3, hh.exp_m1());
        assert!((rhs[0] - 0.5).abs() < 1e-7);
        assert!((rhs[1] - 1.0 / 3.0).abs() < 1e-7);
        assert!((rhs[2] - 0.25).abs() < 1e-7);
    }
}
