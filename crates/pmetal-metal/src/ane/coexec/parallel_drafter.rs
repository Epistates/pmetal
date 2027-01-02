//! Concurrent ANE-resident speculative drafter scheduler (`AneParallelDraftScheduler`).
//!
//! Runs an ANE-resident speculative drafter (e.g. a compiled DFlash / MTP /
//! small-LM [`crate::ane::lm::AneLm`]) on a dedicated passive-wait worker
//! thread **simultaneously** while the Metal GPU verifies the current target
//! block.
//!
//! Key guarantees:
//! - **Zero GPU contention**: ANE drafting executes on Apple Neural Engine
//!   hardware while Metal GPU pipelines verify target tokens.
//! - **Zero CPU spin-wait**: Worker coordination uses pure
//!   passive `Condvar` waits (`Mutex` + `Condvar`), never busy-spinning, so
//!   Apple Silicon's unified SoC power envelope never throttles GPU clocks.
//! - **Generation-tagged invalidation / rollback**: Submitting a new anchor or
//!   calling [`AneParallelDraftScheduler::invalidate`] advances an atomic epoch
//!   so stale speculative lookahead drafts are discarded cleanly without
//!   corrupting target verification.
//! - **Thermal-envelope safety**: Automatically pauses ANE drafting under
//!   [`ThermalState::Critical`] (and trims horizon under `Serious`) so the GPU
//!   target path remains thermally protected.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};

use super::power_controller::ThermalState;

/// Request submitted to the ANE drafter worker for a speculative lookahead round.
#[derive(Debug, Clone)]
pub struct AneDraftRequest {
    /// Monotonic epoch identifying this verification state; stale results are discarded.
    pub epoch: u64,
    /// Accepted context / newly committed tokens to ingest before drafting.
    pub committed_tokens: Vec<u32>,
    /// Anchor token from which the ANE drafter proposes continuations.
    pub anchor_token: u32,
    /// Target number of draft tokens to propose (`1..=max_draft_tokens`).
    pub draft_count: usize,
    /// Absolute KV position to truncate/rewind the ANE drafter to before ingesting
    /// `committed_tokens` (used on speculative mismatch rollback).
    pub rewind_to_pos: Option<usize>,
}

/// Completed speculative draft proposal produced by the ANE worker.
#[derive(Debug, Clone)]
pub struct AneDraftOutcome {
    /// Epoch of the request that generated these proposals.
    pub epoch: u64,
    /// Anchor token these proposals continue from.
    pub anchor_token: u32,
    /// Drafted token IDs (`len <= draft_count`).
    pub tokens: Vec<u32>,
    /// Optional per-token confidence scores in `[0.0, 1.0]` for `AdaptiveSpecGate`.
    pub confidences: Vec<f32>,
    /// Wall-clock duration of the ANE draft forward pass.
    pub draft_duration: Duration,
    /// Whether this proposal was generated while overlapping with GPU target work.
    pub overlapped: bool,
}

/// Trait implemented by any ANE-resident draft runner (e.g. `AneLm`, DFlash-on-ANE,
/// or deterministic test runners).
pub trait AneDraftRunner: Send + 'static {
    /// Execute one ANE draft step for `req`, returning drafted tokens and optional confidences.
    fn draft(&mut self, req: &AneDraftRequest) -> Result<(Vec<u32>, Vec<f32>)>;

    /// Reset internal KV / recurrent state for a fresh sequence.
    fn reset(&mut self) {}
}

/// Configuration for [`AneParallelDraftScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AneParallelDraftConfig {
    /// Maximum tokens drafted per ANE round.
    pub max_draft_tokens: usize,
    /// Maximum time the GPU thread will passively wait for an in-flight ANE draft
    /// before proceeding without it (fallback to GPU-only / Markov draft).
    pub wait_timeout: Duration,
    /// Pause ANE drafting automatically when thermal state reaches `Critical`.
    pub thermal_throttle: bool,
}

impl Default for AneParallelDraftConfig {
    fn default() -> Self {
        Self {
            max_draft_tokens: 8,
            wait_timeout: Duration::from_millis(25),
            thermal_throttle: true,
        }
    }
}

/// Cumulative telemetry for [`AneParallelDraftScheduler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AneParallelDraftStats {
    /// Total draft jobs submitted to the ANE worker.
    pub submitted_rounds: u64,
    /// Total ANE draft proposals consumed by the target verifier.
    pub completed_rounds: u64,
    /// Proposals discarded because an epoch rollback / re-anchor invalidated them.
    pub discarded_stale_rounds: u64,
    /// Rounds where the ANE draft finished before or during GPU verification (overlap hit).
    pub overlapped_rounds: u64,
    /// Rounds skipped or degraded due to thermal throttling (`Serious`/`Critical`).
    pub thermal_throttled_rounds: u64,
    /// Rounds where the GPU timed out waiting on ANE and took the fallback path.
    pub timeout_fallbacks: u64,
    /// Total draft tokens proposed across completed rounds.
    pub total_drafted_tokens: u64,
    /// Cumulative ANE draft time in microseconds.
    pub total_ane_draft_us: u64,
    /// Cumulative GPU-side passive wait time in microseconds.
    pub total_gpu_wait_us: u64,
}

enum WorkerCommand {
    Draft(AneDraftRequest),
    Reset,
    Shutdown,
}

struct SharedSlot {
    pending_cmd: Option<WorkerCommand>,
    ready_outcome: Option<Result<AneDraftOutcome>>,
    in_flight_epoch: Option<u64>,
}

struct SchedulerShared {
    slot: Mutex<SharedSlot>,
    worker_wake: Condvar,
    host_wake: Condvar,
    epoch: AtomicU64,
    shutdown: AtomicBool,
    thermal_override: Mutex<Option<ThermalState>>,
    submitted_rounds: AtomicU64,
    completed_rounds: AtomicU64,
    discarded_stale_rounds: AtomicU64,
    overlapped_rounds: AtomicU64,
    thermal_throttled_rounds: AtomicU64,
    timeout_fallbacks: AtomicU64,
    total_drafted_tokens: AtomicU64,
    total_ane_draft_us: AtomicU64,
    total_gpu_wait_us: AtomicU64,
}

/// Asynchronous, passive-wait scheduler overlapping ANE drafting with Metal GPU verification.
pub struct AneParallelDraftScheduler {
    config: AneParallelDraftConfig,
    shared: Arc<SchedulerShared>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for AneParallelDraftScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AneParallelDraftScheduler")
            .field("config", &self.config)
            .field("epoch", &self.shared.epoch.load(Ordering::Acquire))
            .field("stats", &self.stats())
            .finish()
    }
}

impl AneParallelDraftScheduler {
    /// Spawn a dedicated passive-wait ANE drafter worker thread wrapping `runner`.
    pub fn spawn<R: AneDraftRunner>(runner: R, config: AneParallelDraftConfig) -> Result<Self> {
        let shared = Arc::new(SchedulerShared {
            slot: Mutex::new(SharedSlot {
                pending_cmd: None,
                ready_outcome: None,
                in_flight_epoch: None,
            }),
            worker_wake: Condvar::new(),
            host_wake: Condvar::new(),
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            thermal_override: Mutex::new(None),
            submitted_rounds: AtomicU64::new(0),
            completed_rounds: AtomicU64::new(0),
            discarded_stale_rounds: AtomicU64::new(0),
            overlapped_rounds: AtomicU64::new(0),
            thermal_throttled_rounds: AtomicU64::new(0),
            timeout_fallbacks: AtomicU64::new(0),
            total_drafted_tokens: AtomicU64::new(0),
            total_ane_draft_us: AtomicU64::new(0),
            total_gpu_wait_us: AtomicU64::new(0),
        });

        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("pmetal-ane-parallel-drafter".to_string())
            .spawn(move || Self::worker_loop(runner, worker_shared))
            .map_err(|e| {
                MetalError::Internal(format!("failed to spawn ANE parallel drafter thread: {e}"))
            })?;

        Ok(Self {
            config,
            shared,
            worker: Some(handle),
        })
    }

    fn worker_loop<R: AneDraftRunner>(mut runner: R, shared: Arc<SchedulerShared>) {
        loop {
            let cmd = {
                let mut guard = shared.slot.lock().unwrap_or_else(|e| e.into_inner());
                // Passive Condvar wait — zero CPU spin!
                while guard.pending_cmd.is_none() && !shared.shutdown.load(Ordering::Acquire) {
                    guard = shared
                        .worker_wake
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                match guard.pending_cmd.take() {
                    Some(cmd) => {
                        if let WorkerCommand::Draft(ref req) = cmd {
                            guard.in_flight_epoch = Some(req.epoch);
                        }
                        cmd
                    }
                    None => WorkerCommand::Shutdown,
                }
            };

            match cmd {
                WorkerCommand::Shutdown => break,
                WorkerCommand::Reset => {
                    runner.reset();
                    let mut guard = shared.slot.lock().unwrap_or_else(|e| e.into_inner());
                    guard.in_flight_epoch = None;
                    guard.ready_outcome = None;
                    shared.host_wake.notify_all();
                }
                WorkerCommand::Draft(req) => {
                    let started = Instant::now();
                    let res = runner.draft(&req);
                    let elapsed = started.elapsed();

                    let current_epoch = shared.epoch.load(Ordering::Acquire);
                    let mut guard = shared.slot.lock().unwrap_or_else(|e| e.into_inner());
                    guard.in_flight_epoch = None;

                    if req.epoch != current_epoch {
                        shared
                            .discarded_stale_rounds
                            .fetch_add(1, Ordering::Relaxed);
                    } else {
                        let outcome = res.map(|(tokens, confidences)| AneDraftOutcome {
                            epoch: req.epoch,
                            anchor_token: req.anchor_token,
                            tokens,
                            confidences,
                            draft_duration: elapsed,
                            overlapped: true,
                        });
                        guard.ready_outcome = Some(outcome);
                    }
                    shared.host_wake.notify_all();
                }
            }
        }
    }

    /// Override thermal state for testing or external power-governor integration.
    pub fn set_thermal_override(&self, state: Option<ThermalState>) {
        let mut ov = self
            .shared
            .thermal_override
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *ov = state;
    }

    fn current_thermal(&self) -> ThermalState {
        let ov = self
            .shared
            .thermal_override
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ov.unwrap_or_else(ThermalState::current_macos)
    }

    /// Current generation epoch.
    #[inline]
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.shared.epoch.load(Ordering::Acquire)
    }

    /// Invalidate any in-flight speculative draft and advance the epoch.
    pub fn invalidate(&self) -> u64 {
        let next = self.shared.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let mut guard = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard.ready_outcome.take().is_some() {
            self.shared
                .discarded_stale_rounds
                .fetch_add(1, Ordering::Relaxed);
        }
        next
    }

    /// Reset the ANE drafter's sequence state for a brand new prompt.
    pub fn reset(&self) {
        let _ = self.invalidate();
        let mut guard = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());
        guard.pending_cmd = Some(WorkerCommand::Reset);
        self.shared.worker_wake.notify_one();
    }

    /// Asynchronously schedule an ANE draft pass to execute concurrently with
    /// Metal GPU verification.
    ///
    /// Returns `Some(epoch)` when scheduled, or `None` if skipped due to
    /// `ThermalState::Critical` (or `draft_count == 0`).
    pub fn schedule_draft(
        &self,
        committed_tokens: Vec<u32>,
        anchor_token: u32,
        draft_count: usize,
        rewind_to_pos: Option<usize>,
    ) -> Option<u64> {
        let mut effective_count = draft_count.min(self.config.max_draft_tokens);
        if effective_count == 0 {
            return None;
        }
        if self.config.thermal_throttle {
            match self.current_thermal() {
                ThermalState::Critical => {
                    self.shared
                        .thermal_throttled_rounds
                        .fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                ThermalState::Serious => {
                    self.shared
                        .thermal_throttled_rounds
                        .fetch_add(1, Ordering::Relaxed);
                    effective_count = (effective_count / 2).max(1);
                }
                ThermalState::Nominal | ThermalState::Fair => {}
            }
        }

        let epoch = self.shared.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let req = AneDraftRequest {
            epoch,
            committed_tokens,
            anchor_token,
            draft_count: effective_count,
            rewind_to_pos,
        };
        let mut guard = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard.ready_outcome.take().is_some() {
            self.shared
                .discarded_stale_rounds
                .fetch_add(1, Ordering::Relaxed);
        }
        guard.pending_cmd = Some(WorkerCommand::Draft(req));
        self.shared.submitted_rounds.fetch_add(1, Ordering::Relaxed);
        self.shared.worker_wake.notify_one();
        Some(epoch)
    }

    /// Collect the scheduled ANE draft for `expected_epoch`, passively waiting
    /// up to `self.config.wait_timeout` if the ANE is still finishing.
    ///
    /// Returns `Ok(Some(outcome))` when ready, `Ok(None)` on timeout or stale
    /// epoch (caller falls back cleanly without blocking GPU pipelines), or
    /// `Err(e)` if the ANE drafter reported a hardware/runtime error.
    pub fn take_draft(&self, expected_epoch: u64) -> Result<Option<AneDraftOutcome>> {
        let wait_start = Instant::now();
        let deadline = wait_start + self.config.wait_timeout;
        let mut guard = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            if let Some(res) = guard.ready_outcome.take() {
                let wait_us = wait_start.elapsed().as_micros() as u64;
                self.shared
                    .total_gpu_wait_us
                    .fetch_add(wait_us, Ordering::Relaxed);
                match res {
                    Ok(mut outcome) if outcome.epoch == expected_epoch => {
                        let draft_us = outcome.draft_duration.as_micros() as u64;
                        let was_overlapped = wait_us < draft_us;
                        outcome.overlapped = was_overlapped;
                        self.shared.completed_rounds.fetch_add(1, Ordering::Relaxed);
                        if was_overlapped {
                            self.shared
                                .overlapped_rounds
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        self.shared
                            .total_drafted_tokens
                            .fetch_add(outcome.tokens.len() as u64, Ordering::Relaxed);
                        self.shared
                            .total_ane_draft_us
                            .fetch_add(draft_us, Ordering::Relaxed);
                        return Ok(Some(outcome));
                    }
                    Ok(_) => {
                        self.shared
                            .discarded_stale_rounds
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok(None);
                    }
                    Err(e) => return Err(e),
                }
            }

            let pending_matches = matches!(
                guard.pending_cmd,
                Some(WorkerCommand::Draft(ref r)) if r.epoch == expected_epoch
            );
            let inflight_matches = guard.in_flight_epoch == Some(expected_epoch);
            if !pending_matches && !inflight_matches {
                return Ok(None);
            }

            let now = Instant::now();
            if now >= deadline {
                self.shared
                    .timeout_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                self.shared
                    .total_gpu_wait_us
                    .fetch_add(wait_start.elapsed().as_micros() as u64, Ordering::Relaxed);
                return Ok(None);
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_guard, wait_res) = self
                .shared
                .host_wake
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && guard.ready_outcome.is_none() {
                self.shared
                    .timeout_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                self.shared
                    .total_gpu_wait_us
                    .fetch_add(wait_start.elapsed().as_micros() as u64, Ordering::Relaxed);
                return Ok(None);
            }
        }
    }

    /// Snapshot cumulative parallel ANE drafting telemetry.
    #[must_use]
    pub fn stats(&self) -> AneParallelDraftStats {
        AneParallelDraftStats {
            submitted_rounds: self.shared.submitted_rounds.load(Ordering::Relaxed),
            completed_rounds: self.shared.completed_rounds.load(Ordering::Relaxed),
            discarded_stale_rounds: self.shared.discarded_stale_rounds.load(Ordering::Relaxed),
            overlapped_rounds: self.shared.overlapped_rounds.load(Ordering::Relaxed),
            thermal_throttled_rounds: self.shared.thermal_throttled_rounds.load(Ordering::Relaxed),
            timeout_fallbacks: self.shared.timeout_fallbacks.load(Ordering::Relaxed),
            total_drafted_tokens: self.shared.total_drafted_tokens.load(Ordering::Relaxed),
            total_ane_draft_us: self.shared.total_ane_draft_us.load(Ordering::Relaxed),
            total_gpu_wait_us: self.shared.total_gpu_wait_us.load(Ordering::Relaxed),
        }
    }
}

impl Drop for AneParallelDraftScheduler {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut guard = self.shared.slot.lock().unwrap_or_else(|e| e.into_inner());
            guard.pending_cmd = Some(WorkerCommand::Shutdown);
        }
        self.shared.worker_wake.notify_all();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    struct SyntheticAneDrafter {
        step_delay: Duration,
        reset_count: Arc<AtomicU64>,
        on_enter: Option<Arc<Barrier>>,
        on_ready: Option<Arc<Barrier>>,
    }

    impl AneDraftRunner for SyntheticAneDrafter {
        fn draft(&mut self, req: &AneDraftRequest) -> Result<(Vec<u32>, Vec<f32>)> {
            if let Some(ref b) = self.on_enter {
                b.wait();
            }
            if !self.step_delay.is_zero() {
                std::thread::sleep(self.step_delay);
            }
            let tokens: Vec<u32> = (0..req.draft_count)
                .map(|i| req.anchor_token.wrapping_add(i as u32 + 1))
                .collect();
            let confs = vec![0.88f32; tokens.len()];
            if let Some(ref b) = self.on_ready {
                b.wait();
            }
            Ok((tokens, confs))
        }

        fn reset(&mut self) {
            self.reset_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn parallel_ane_drafter_overlaps_with_gpu_verification() {
        let resets = Arc::new(AtomicU64::new(0));
        let on_enter = Arc::new(Barrier::new(2));
        let on_ready = Arc::new(Barrier::new(2));
        let runner = SyntheticAneDrafter {
            step_delay: Duration::from_millis(15),
            reset_count: Arc::clone(&resets),
            on_enter: Some(Arc::clone(&on_enter)),
            on_ready: Some(Arc::clone(&on_ready)),
        };
        let sched = AneParallelDraftScheduler::spawn(
            runner,
            AneParallelDraftConfig {
                max_draft_tokens: 4,
                wait_timeout: Duration::from_secs(2),
                thermal_throttle: true,
            },
        )
        .unwrap();
        sched.set_thermal_override(Some(ThermalState::Nominal));

        let epoch = sched.schedule_draft(vec![10, 11], 11, 4, None).unwrap();
        // Rendezvous proves the ANE worker started executing concurrently while
        // the host/GPU thread is still running target verification (serial execution
        // would deadlock here).
        on_enter.wait();
        // Rendezvous after the worker completes its draft delay so GPU verification
        // overlaps the full ANE draft duration without relying on fragile VM sleep
        // wall-clock bounds.
        on_ready.wait();
        let outcome = sched.take_draft(epoch).unwrap().expect("draft ready");

        assert_eq!(outcome.tokens, vec![12, 13, 14, 15]);
        assert!(
            outcome.overlapped,
            "ANE draft should have overlapped GPU work"
        );
        let st = sched.stats();
        assert_eq!(st.completed_rounds, 1);
        assert_eq!(st.overlapped_rounds, 1);
        assert_eq!(st.total_drafted_tokens, 4);
    }

    #[test]
    fn thermal_critical_pauses_and_epoch_invalidate_discards_stale_drafts() {
        let resets = Arc::new(AtomicU64::new(0));
        let runner = SyntheticAneDrafter {
            step_delay: Duration::from_millis(10),
            reset_count: Arc::clone(&resets),
            on_enter: None,
            on_ready: None,
        };
        let sched = AneParallelDraftScheduler::spawn(
            runner,
            AneParallelDraftConfig {
                max_draft_tokens: 6,
                wait_timeout: Duration::from_secs(2),
                thermal_throttle: true,
            },
        )
        .unwrap();

        // Critical thermal state skips scheduling immediately.
        sched.set_thermal_override(Some(ThermalState::Critical));
        assert!(sched.schedule_draft(vec![1], 1, 6, None).is_none());
        assert_eq!(sched.stats().thermal_throttled_rounds, 1);

        // Serious thermal state halves draft count.
        sched.set_thermal_override(Some(ThermalState::Serious));
        let ep = sched.schedule_draft(vec![1], 1, 6, None).unwrap();
        let out = sched.take_draft(ep).unwrap().unwrap();
        assert_eq!(out.tokens.len(), 3);

        // Epoch invalidation discards stale in-flight draft.
        sched.set_thermal_override(Some(ThermalState::Nominal));
        let stale_ep = sched.schedule_draft(vec![2], 2, 4, None).unwrap();
        let _new_ep = sched.invalidate();
        assert!(sched.take_draft(stale_ep).unwrap().is_none());
    }
}
