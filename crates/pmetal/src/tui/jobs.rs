//! The interface's jobs: what is running, and who asked for it.
//!
//! The processes belong to the shared [`pmetal_supervisor::Supervisor`] (the
//! same one the MCP server runs its jobs under): their process groups, their
//! bounded output, their metrics, their shutdown. This module adds what is the
//! interface's own: which tab (or background action) each job belongs to, so an
//! event for a job reaches the right place, and the pump that turns the
//! supervisor's events into interface messages.

use std::collections::HashMap;
use std::path::PathBuf;

use pmetal_supervisor::{Event, JobId, Limits, ProcessStatus, Supervisor};
use tokio::sync::{broadcast, mpsc};

use crate::tui::event::AppMsg;
use crate::tui::tabs::Tab;

/// Who a job belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Owner {
    /// A tab's own job (its form's Start, the inference chat).
    Tab(Tab),
    /// A model download started from the Models tab.
    Download(String),
    /// A dataset conversion started from the Datasets tab.
    Convert,
    /// Fusing a LoRA adapter, started from the Models tab.
    Fuse,
    /// A short check/report command (`verify`, `dataset analyze/validate`) whose stdout opens in a modal.
    Report(String),
}

pub use pmetal_supervisor::LaunchPlan;

/// Why this binary cannot run the command, if it cannot: `pmetal` is built with
/// only the commands its features include, and the interface shows a form for
/// every one of them.
pub fn missing_command(plan: &LaunchPlan) -> Option<String> {
    use clap::CommandFactory;
    crate::cli::Cli::command()
        .find_subcommand(&plan.subcommand)
        .is_none()
        .then(|| {
            format!(
                "This build of pmetal has no `{}` command. Rebuild with the cargo feature that includes it (for the server, `--features serve`).",
                plan.subcommand
            )
        })
}

/// Jobs the interface lets run at once.
pub const MAX_RUNNING: usize = 8;

/// The interface's view of the supervisor.
pub struct JobHub {
    supervisor: Supervisor,
    owners: HashMap<JobId, Owner>,
}

impl JobHub {
    /// A hub that runs `binary`, delivering the jobs' events to `tx`.
    /// Must be called from within a tokio runtime.
    pub fn new(binary: impl Into<PathBuf>, tx: mpsc::Sender<AppMsg>) -> Self {
        // A person at a terminal may train, serve, evaluate and chat at once;
        // the machine's memory is the real limit, and the jobs report when it
        // is reached.
        let supervisor = Supervisor::new(
            binary,
            Limits {
                max_running: MAX_RUNNING,
                ..Limits::default()
            },
        );
        spawn_pump(supervisor.subscribe(), tx);
        Self {
            supervisor,
            owners: HashMap::new(),
        }
    }

    pub fn supervisor(&self) -> &Supervisor {
        &self.supervisor
    }

    /// Start a job for `owner`.
    pub fn launch(&mut self, plan: &LaunchPlan, owner: Owner) -> Result<JobId, String> {
        self.launch_with_env(plan, Vec::new(), owner)
    }

    /// Start a job for `owner` with extra environment variables (e.g.
    /// `PMETAL_API_KEY` so secrets stay out of argv).
    pub fn launch_with_env(
        &mut self,
        plan: &LaunchPlan,
        env: Vec<(String, String)>,
        owner: Owner,
    ) -> Result<JobId, String> {
        let mut job_spec: pmetal_supervisor::JobRequest = plan.clone().into();
        job_spec.env.extend(env);
        let id = self.supervisor.spawn(job_spec).map_err(|e| e.to_string())?;
        self.owners.insert(id.clone(), owner);
        // The supervisor forgets old finished jobs; so do we.
        let supervisor = &self.supervisor;
        self.owners.retain(|id, _| supervisor.summary(id).is_ok());
        Ok(id)
    }

    /// Who a job belongs to.
    pub fn owner(&self, id: &str) -> Option<&Owner> {
        self.owners.get(id)
    }

    /// Snapshot of all tracked background (non-tab) job owners.
    pub fn background_owners(&self) -> Vec<(JobId, Owner)> {
        self.owners
            .iter()
            .filter(|(_, owner)| !matches!(owner, Owner::Tab(_)))
            .map(|(id, owner)| (id.clone(), owner.clone()))
            .collect()
    }

    /// Remove and return the owner of a settled job so exit handling runs once.
    pub fn take_owner(&mut self, id: &str) -> Option<Owner> {
        self.owners.remove(id)
    }

    /// Ask a job to stop (SIGTERM to its group; SIGKILL after a grace period).
    pub fn stop(&self, id: &str) {
        // A job that already ended, or is already stopping, needs nothing.
        let _ = self.supervisor.stop(id);
    }

    /// Whether the job's process is still alive.
    pub fn is_active(&self, id: &str) -> bool {
        self.supervisor
            .summary(id)
            .is_ok_and(|s| s.status.is_active())
    }

    /// How the job's process ended, if it has.
    pub fn outcome(&self, id: &str) -> Option<ProcessStatus> {
        self.supervisor
            .summary(id)
            .ok()
            .map(|s| s.status)
            .filter(|s| !s.is_active())
    }

    /// Jobs whose process is still alive.
    pub fn running(&self) -> usize {
        self.supervisor.running()
    }
}

/// Forward the supervisor's events as interface messages. If the interface
/// falls behind, the broadcast tells the pump how many it missed, and the
/// interface is told to read the jobs' state instead.
fn spawn_pump(mut events: broadcast::Receiver<Event>, tx: mpsc::Sender<AppMsg>) {
    tokio::spawn(async move {
        loop {
            let message = match events.recv().await {
                Ok(event) => AppMsg::Job(event),
                Err(broadcast::error::RecvError::Lagged(_)) => AppMsg::JobsLagged,
                Err(broadcast::error::RecvError::Closed) => return,
            };
            if tx.send(message).await.is_err() {
                return;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn fake_pmetal(dir: &std::path::Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("fake-pmetal");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    fn plan(sub: &str) -> LaunchPlan {
        LaunchPlan {
            subcommand: sub.into(),
            ..LaunchPlan::default()
        }
    }

    #[tokio::test]
    async fn a_jobs_events_reach_the_interface_and_know_their_owner() {
        let dir = tempfile::tempdir().unwrap();
        let (tx, mut rx) = mpsc::channel(64);
        let mut hub = JobHub::new(fake_pmetal(dir.path(), "echo hello"), tx);
        let id = hub
            .launch(&plan("train"), Owner::Tab(Tab::Training))
            .unwrap();
        assert_eq!(hub.owner(&id), Some(&Owner::Tab(Tab::Training)));
        let mut saw_output = false;
        let mut exited = false;
        while !exited {
            let msg = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            let AppMsg::Job(event) = msg else { continue };
            assert_eq!(event.job, id);
            match event.kind {
                pmetal_supervisor::EventKind::Output(line) => {
                    saw_output |= line.text == "hello";
                }
                pmetal_supervisor::EventKind::Exited(status) => {
                    assert_eq!(status, ProcessStatus::Completed { exit_code: 0 });
                    exited = true;
                }
                _ => {}
            }
        }
        assert!(saw_output);
        assert_eq!(
            hub.outcome(&id),
            Some(ProcessStatus::Completed { exit_code: 0 })
        );
    }

    #[tokio::test]
    async fn a_starting_failure_is_a_message_not_a_panic() {
        let (tx, _rx) = mpsc::channel(8);
        let mut hub = JobHub::new("/no/such/pmetal", tx);
        let err = hub
            .launch(&plan("train"), Owner::Tab(Tab::Training))
            .unwrap_err();
        assert!(err.contains("/no/such/pmetal"), "{err}");
        assert_eq!(hub.running(), 0);
    }

    #[tokio::test]
    async fn the_limit_is_explained_in_the_interfaces_words() {
        let dir = tempfile::tempdir().unwrap();
        let (tx, _rx) = mpsc::channel(8192);
        let mut hub = JobHub::new(fake_pmetal(dir.path(), "sleep 300"), tx);
        for _ in 0..MAX_RUNNING {
            hub.launch(&plan("train"), Owner::Tab(Tab::Training))
                .unwrap();
        }
        let err = hub
            .launch(&plan("train"), Owner::Tab(Tab::Grpo))
            .unwrap_err();
        assert!(err.contains("already running"), "{err}");
        hub.supervisor().shutdown().await;
    }

    /// The metrics the interface shows are read from what the trainer's own
    /// writers write: its JSONL metrics callback (`--log-metrics`) and its
    /// event sink (`--log-events`), not from a copy of their schema.
    #[cfg(feature = "trainer")]
    #[test]
    fn what_the_trainers_writers_write_is_what_the_interface_reads() {
        use pmetal_core::events::{JobEvent, MetricPayload};
        use pmetal_core::{
            EvalMetrics, JsonlSink, StepMetrics, TrainingCallback, TrainingCallbackToSink,
        };
        use pmetal_supervisor::{JobMetrics, parse_record};

        let dir = tempfile::tempdir().unwrap();
        let metrics_path = dir.path().join("metrics.jsonl");
        let events_path = dir.path().join("events.jsonl");
        let mut flat = pmetal_trainer::callbacks::MetricsJsonCallback::new(&metrics_path).unwrap();
        let mut events = TrainingCallbackToSink::new(
            "run",
            JsonlSink::new(std::fs::File::create(&events_path).unwrap()),
        );

        let steps: Vec<StepMetrics> = (1..=3)
            .map(|n| {
                let mut step = StepMetrics::default();
                step.step = n;
                step.epoch = 1;
                step.total_epochs = 3;
                step.total_steps = 30;
                step.loss = 3.0 / n as f64;
                step.lr = 2e-4;
                step.tok_sec = 1500.0 + n as f64;
                step.total_ms = 90.0;
                step.gpu_fwd_bwd_ms = 70.0;
                step.optimizer_ms = 12.0;
                step.grad_norm = Some(0.5);
                step
            })
            .collect();
        let mut eval = EvalMetrics::default();
        eval.loss = 1.25;
        eval.perplexity = 3.49;
        for writer in [&mut flat as &mut dyn TrainingCallback, &mut events] {
            writer.on_train_start();
            for step in &steps {
                writer.on_step_end_with_metrics(step);
            }
            writer.on_epoch_end(1, &eval);
            writer.on_train_end();
        }
        drop(flat);
        drop(events);

        let read = |path: &std::path::Path| {
            let mut metrics = JobMetrics::default();
            let mut read_steps = Vec::new();
            for line in std::fs::read_to_string(path).unwrap().lines() {
                if let Some(event) = parse_record(line, "job") {
                    metrics.apply(&event);
                    if let JobEvent::Metric {
                        payload: MetricPayload::Step(step),
                        ..
                    } = event
                    {
                        read_steps.push(step);
                    }
                }
            }
            (metrics, read_steps)
        };
        for (what, path) in [
            ("metrics file", &metrics_path),
            ("event file", &events_path),
        ] {
            let (metrics, read_steps) = read(path);
            assert_eq!(read_steps.len(), 3, "{what}");
            assert_eq!(metrics.last_step, Some(3), "{what}");
            assert_eq!(metrics.total_steps, Some(30), "{what}");
            assert_eq!(metrics.last_loss, Some(1.0), "{what}");
            assert_eq!(metrics.last_lr, Some(2e-4), "{what}");
            assert_eq!(metrics.tokens_per_second, Some(1503.0), "{what}");
            assert_eq!(metrics.grad_norm, Some(0.5), "{what}");
            assert_eq!(metrics.eval_loss, Some(1.25), "{what}");
            // The trainer counts epochs from 0; the summary from 1.
            assert_eq!(metrics.epoch, Some(2.0), "{what}");
            assert_eq!(metrics.total_epochs, Some(3), "{what}");
            assert_eq!(read_steps[0].step, 1, "{what}");
        }
        // The event stream carries the timing the metrics file never had.
        let (_, from_events) = read(&events_path);
        assert_eq!(from_events[0].gpu_fwd_bwd_ms, 70.0);
        assert_eq!(from_events[0].optimizer_ms, 12.0);
    }

    #[test]
    fn a_command_this_build_lacks_is_named_as_missing() {
        let mut plan = plan("train");
        // `train` needs the trainer feature, `info` is always there.
        plan.subcommand = "info".into();
        assert_eq!(missing_command(&plan), None);
        plan.subcommand = "no-such-command".into();
        let why = missing_command(&plan).unwrap();
        assert!(why.contains("`no-such-command`"), "{why}");
    }
}
