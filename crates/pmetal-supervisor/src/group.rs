//! Signalling a job's process group.
//!
//! A job is started as the leader of its own group, so a signal to the group
//! reaches everything the job spawned (data loaders, helper processes) and not
//! only the process the supervisor holds. `rustix` makes the call without
//! `unsafe` and without a `kill(1)` child.

use rustix::process::{Pid, Signal, kill_process, kill_process_group};

/// Ask the group led by `pid` to finish.
pub(crate) fn terminate_group(pid: u32) -> bool {
    signal_group(pid, Signal::TERM)
}

/// End the group led by `pid` (SIGKILL) without asking. For a command the
/// caller runs itself; jobs are stopped through [`crate::Supervisor::stop`].
/// Whether anything was signalled.
pub fn kill_group(pid: u32) -> bool {
    signal_group(pid, Signal::KILL)
}

/// Signal ONLY the process group `-pid` (never falling back to signalling
/// `pid` individually). Safe to call after the group leader has been reaped
/// to clean up surviving helpers without risking a recycled-PID collision.
pub(crate) fn kill_group_only(pid: u32) -> bool {
    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return false;
    };
    kill_process_group(pid, Signal::KILL).is_ok()
}

/// Send `signal` to the group led by `pid`; if there is no such group (the
/// child never formed one), to the process itself. Whether anything was
/// signalled.
fn signal_group(pid: u32, signal: Signal) -> bool {
    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return false;
    };
    kill_process_group(pid, signal).is_ok() || kill_process(pid, signal).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_pids_return_false_without_signalling() {
        assert!(!terminate_group(0));
        assert!(!kill_group(0));
        assert!(!kill_group_only(0));
        assert!(!kill_group_only(u32::MAX));
        assert!(!terminate_group(u32::MAX));
    }
}
