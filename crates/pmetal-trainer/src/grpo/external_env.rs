//! External subprocess [`RolloutEnvironment`](crate::rollout::RolloutEnvironment)
//! for multi-turn agentic RLVR over newline-delimited JSON.
//!
//! Protocol over stdin / stdout:
//!
//! ```text
//! -> {"op":"reset","trajectory_index":0}
//! <- {"ok":true}
//! -> {"op":"step","turn":0,"assistant_tokens":[...],"assistant_text":"..."}
//! <- {"status":"continue","observation_text":"..."}   # or "observation_tokens":[...]
//! -> {"op":"step","turn":1,"assistant_tokens":[...],"assistant_text":"..."}
//! <- {"status":"done","reward":1.0}
//! ```
//!
//! Any protocol violation, non-finite reward, timeout, or explicit `{"error":"..."}`
//! response kills the child process group and fails the rollout loudly rather than
//! silently returning a zero reward.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use pmetal_runtime::compat::Exception;
use serde_json::{Value, json};

use super::subprocess::{JsonSubprocess, quote};
use super::{GrpoError, GrpoResult};
use crate::rollout::{EnvStep, RolloutEnvironment};

/// Configuration for an external multi-turn rollout environment process.
#[derive(Debug, Clone)]
pub struct ExternalEnvConfig {
    /// Program and arguments.
    pub command: Vec<String>,
    /// Maximum wait for a single `reset` or `step` response.
    pub timeout: Duration,
    /// Grace period after closing stdin before killing the process group on drop.
    pub shutdown_grace: Duration,
}

impl ExternalEnvConfig {
    /// Create a config for `command` with a 120s step timeout and 2s shutdown grace.
    pub fn new(command: Vec<String>) -> Self {
        Self {
            command,
            timeout: Duration::from_secs(120),
            shutdown_grace: Duration::from_secs(2),
        }
    }

    /// Parse a command line cleanly using shell-style splitting (no shell execution).
    pub fn from_command_line(line: &str) -> GrpoResult<Self> {
        let command = shlex::split(line).ok_or_else(|| {
            GrpoError::Config(format!(
                "the environment command `{line}` has an unclosed quote"
            ))
        })?;
        if command.is_empty() {
            return Err(GrpoError::Config("the environment command is empty".into()));
        }
        Ok(Self::new(command))
    }

    /// Set per-request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set graceful shutdown wait on drop.
    pub fn with_shutdown_grace(mut self, grace: Duration) -> Self {
        self.shutdown_grace = grace;
        self
    }
}

/// Persistent subprocess-backed [`RolloutEnvironment`] for multi-turn GRPO.
pub struct ExternalRolloutEnvironment<'a> {
    name: String,
    timeout: Duration,
    tokenizer: &'a pmetal_data::Tokenizer,
    process: Mutex<JsonSubprocess>,
}

impl<'a> ExternalRolloutEnvironment<'a> {
    /// Spawn the external environment command in its own process group.
    pub fn spawn(
        config: ExternalEnvConfig,
        tokenizer: &'a pmetal_data::Tokenizer,
    ) -> GrpoResult<Self> {
        let process = JsonSubprocess::spawn("env", &config.command, config.shutdown_grace)?;
        Ok(Self {
            name: process.name.clone(),
            timeout: config.timeout,
            tokenizer,
            process: Mutex::new(process),
        })
    }

    fn fail_protocol(&self, message: String) -> Exception {
        let mut process = self.process.lock().unwrap_or_else(PoisonError::into_inner);
        Exception::custom(process.fail(message))
    }

    fn send_json(&self, payload: Value) -> Result<Value, Exception> {
        let mut line = serde_json::to_vec(&payload)
            .map_err(|e| Exception::custom(format!("encode env request: {e}")))?;
        line.push(b'\n');

        let mut process = self.process.lock().unwrap_or_else(PoisonError::into_inner);
        let raw = process
            .exchange(line, self.timeout, "env")
            .map_err(Exception::custom)?;
        let value: Value = serde_json::from_str(&raw).map_err(|e| {
            let msg = process.fail(format!(
                "the env command `{}` answered with non-JSON ({e}): {}",
                self.name,
                quote(&raw)
            ));
            Exception::custom(msg)
        })?;
        if let Some(err) = value.get("error") {
            let reason = err.as_str().map_or_else(|| err.to_string(), str::to_string);
            let msg = process.fail(format!(
                "the env command `{}` returned an error: {reason}",
                self.name
            ));
            return Err(Exception::custom(msg));
        }
        Ok(value)
    }
}

impl RolloutEnvironment for ExternalRolloutEnvironment<'_> {
    fn reset(&mut self, trajectory_index: usize) -> Result<(), Exception> {
        let answer = self.send_json(json!({
            "op": "reset",
            "trajectory_index": trajectory_index,
        }))?;
        match answer.get("ok").and_then(Value::as_bool) {
            Some(true) => Ok(()),
            _ => Err(self.fail_protocol(format!(
                "the env command `{}` must answer reset with `{{\"ok\": true}}`, got {}",
                self.name, answer
            ))),
        }
    }

    fn step(&mut self, turn: usize, assistant_tokens: &[u32]) -> Result<EnvStep, Exception> {
        let assistant_text = self
            .tokenizer
            .decode(assistant_tokens)
            .map_err(|e| Exception::custom(format!("decode assistant_tokens: {e}")))?;
        let answer = self.send_json(json!({
            "op": "step",
            "turn": turn,
            "assistant_tokens": assistant_tokens,
            "assistant_text": assistant_text,
        }))?;

        match answer.get("status").and_then(Value::as_str) {
            Some("continue") => {
                let observation_tokens = if let Some(arr) =
                    answer.get("observation_tokens").and_then(Value::as_array)
                {
                    arr.iter()
                        .enumerate()
                        .map(|(i, v)| {
                            v.as_u64()
                                .and_then(|n| u32::try_from(n).ok())
                                .ok_or_else(|| {
                                    self.fail_protocol(format!(
                                        "env `{}` invalid observation_tokens[{i}]: {v}",
                                        self.name
                                    ))
                                })
                        })
                        .collect::<Result<Vec<u32>, _>>()?
                } else if let Some(text) = answer.get("observation_text").and_then(Value::as_str) {
                    self.tokenizer
                        .encode(text)
                        .map_err(|e| Exception::custom(format!("encode observation_text: {e}")))?
                } else {
                    return Err(self.fail_protocol(format!(
                        "env `{}` `continue` response missing observation_tokens/observation_text: {}",
                        self.name, answer
                    )));
                };
                Ok(EnvStep::Continue { observation_tokens })
            }
            Some("done") => {
                let reward = answer
                    .get("reward")
                    .and_then(Value::as_f64)
                    .filter(|r| r.is_finite())
                    .ok_or_else(|| {
                        self.fail_protocol(format!(
                            "env `{}` `done` response requires finite `reward`: {}",
                            self.name, answer
                        ))
                    })?;
                Ok(EnvStep::Done { reward })
            }
            other => Err(self.fail_protocol(format!(
                "env `{}` expected `status` = `continue` | `done`, got {:?}: {}",
                self.name, other, answer
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grpo::{GrpoConfig, GrpoPrompt, GrpoTrainer};
    use serial_test::serial;

    fn mock_env_script() -> String {
        r#"
import json, sys
traj = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "reset":
        traj = req["trajectory_index"]
        print(json.dumps({"ok": True}), flush=True)
    elif op == "step":
        turn = req["turn"]
        if req.get("assistant_tokens") == [99]:
            print(json.dumps({"error": "bad token"}), flush=True)
        elif turn == 0:
            print(json.dumps({"status": "continue", "observation_text": "w10 w11"}), flush=True)
        else:
            reward = 1.0 if (traj % 2 == 0) else 0.0
            print(json.dumps({"status": "done", "reward": reward}), flush=True)
"#
        .to_string()
    }

    fn word_tokenizer() -> pmetal_data::Tokenizer {
        let mut vocab = serde_json::Map::new();
        for i in 0..63 {
            vocab.insert(format!("w{i}"), serde_json::json!(i));
        }
        vocab.insert("</s>".into(), serde_json::json!(63));
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}
        });
        pmetal_data::Tokenizer::from_bytes(tokenizer.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn external_rollout_env_protocol_tokenizes_observations_and_reports_errors() {
        let tok = word_tokenizer();
        let cfg = ExternalEnvConfig::new(vec![
            "python3".into(),
            "-u".into(),
            "-c".into(),
            mock_env_script(),
        ]);
        let mut env = ExternalRolloutEnvironment::spawn(cfg, &tok).unwrap();

        env.reset(0).unwrap();
        let step0 = env.step(0, &[1, 2]).unwrap();
        assert_eq!(
            step0,
            EnvStep::Continue {
                observation_tokens: vec![10, 11]
            }
        );
        let step1 = env.step(1, &[3, 4]).unwrap();
        assert_eq!(step1, EnvStep::Done { reward: 1.0 });

        env.reset(1).unwrap();
        let _ = env.step(0, &[1]).unwrap();
        let odd_done = env.step(1, &[2]).unwrap();
        assert_eq!(odd_done, EnvStep::Done { reward: 0.0 });

        let err = env.step(0, &[99]).unwrap_err();
        assert!(err.to_string().contains("bad token"), "err={err}");
    }

    #[test]
    fn external_rollout_env_poisons_subprocess_on_schema_violation() {
        let tok = word_tokenizer();
        let bad_schema_script = r#"
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "reset":
        print(json.dumps({"ok": True}), flush=True)
    else:
        print(json.dumps({"status": "done", "reward": None}), flush=True)
"#;
        let cfg = ExternalEnvConfig::new(vec![
            "python3".into(),
            "-u".into(),
            "-c".into(),
            bad_schema_script.into(),
        ]);
        let mut env = ExternalRolloutEnvironment::spawn(cfg, &tok).unwrap();
        env.reset(0).unwrap();

        let err1 = env.step(0, &[1]).unwrap_err();
        assert!(err1.to_string().contains("finite `reward`"), "err1={err1}");

        // Sticky poison: child process was killed so subsequent ops immediately fail with same reason.
        let err2 = env.reset(1).unwrap_err();
        assert!(err2.to_string().contains("finite `reward`"), "err2={err2}");
    }

    #[test]
    #[serial]
    fn external_rollout_env_trains_via_grpo_run_multiturn() {
        pmetal_runtime::compat::random::seed(31);
        let tok = word_tokenizer();
        let cfg = ExternalEnvConfig::new(vec![
            "python3".into(),
            "-u".into(),
            "-c".into(),
            mock_env_script(),
        ]);
        let mut env = ExternalRolloutEnvironment::spawn(cfg, &tok).unwrap();
        let mut model = super::super::tests::small_policy();

        let grpo_config = GrpoConfig::builder()
            .num_generations(2)
            .max_prompt_length(8)
            .max_completion_length(16)
            .beta(0.05)
            .temperature(0.7)
            .build();
        let training_config = pmetal_core::TrainingConfig::builder()
            .learning_rate(1e-2)
            .num_epochs(1)
            .warmup_steps(0)
            .lr_scheduler(pmetal_core::LrSchedulerType::Constant)
            .weight_decay(0.0)
            .build();
        let mut trainer = GrpoTrainer::new(grpo_config, training_config).unwrap();
        let mut optimizer = crate::TrainOptimizer::from_config(&trainer.training_config);

        let snapshot = |m: &pmetal_lora::AdaptedModel| -> Vec<f32> {
            m.lora_parameters()
                .values()
                .flat_map(|v| {
                    let mut v = v.clone();
                    let n = v.size();
                    v.to_f32_vec(n).unwrap()
                })
                .collect()
        };
        let before = snapshot(&model);
        trainer
            .run_multiturn(
                &mut model,
                None::<&mut pmetal_models::DynamicModel>,
                &tok,
                &[GrpoPrompt::new(vec![1u32, 2, 3])],
                &mut env,
                2,
                2,
                &mut optimizer,
                |opt: &mut crate::TrainOptimizer, lr| opt.set_lr(lr),
            )
            .unwrap();
        let after = snapshot(&model);

        assert_eq!(trainer.step, 1);
        assert_ne!(
            before, after,
            "external env rollout must update policy weights"
        );
    }
}
