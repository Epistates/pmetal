//! Sandboxed Python and Bash execution for local tool-calling and RLVR.
//!
//! On macOS, commands run inside Apple's kernel-enforced Seatbelt sandbox
//! (`/usr/bin/sandbox-exec`) with a restrictive SBPL profile:
//!
//! - Default-deny for filesystem writes and network access unless explicitly
//!   permitted by [`SandboxPolicy`].
//! - Only an isolated per-invocation scratch directory (`HOME` / `TMPDIR`) is
//!   writable by default.
//! - `/dev` is restricted to `/dev/{null,zero,urandom,random,fd}`.
//! - Sensitive environment variables (`HF_TOKEN`, API keys, SSH sockets, etc.)
//!   are stripped via `env_clear()` before launch.
//! - Configurable `setrlimit` caps (`RLIMIT_NPROC`, `RLIMIT_AS`,
//!   `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CPU`) are applied in `pre_exec`.
//! - Child processes run in their own process group, are guarded by a
//!   kill-on-drop handle, and pipes are drained with non-blocking `poll()` so
//!   `setsid()`-detached grandchildren never leak OS threads or pipe FDs.

use std::io::Read;
use std::os::fd::AsFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default maximum wall-clock duration for a sandboxed command (15 s).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);
/// Hard upper bound for a single sandboxed tool invocation (120 s).
pub const MAX_TIMEOUT: Duration = Duration::from_secs(120);
/// Default output capture cap per stream (64 KiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum output capture cap (1 MiB).
pub const MAX_OUTPUT_BYTES: usize = 1024 * 1024;
/// Default maximum writable file size inside the sandbox (64 MiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Default maximum open file descriptors inside the sandbox.
pub const DEFAULT_MAX_OPEN_FILES: u64 = 256;
/// Grace period for draining stdout/stderr pipes after the child exits or is
/// killed on timeout, preventing `setsid()`-detached grandchildren from hanging
/// the caller (mirrors `supervisor::DRAIN_GRACE`).
const DRAIN_GRACE: Duration = Duration::from_secs(2);
/// Poll slice while waiting for the child process to exit.
const POLL_SLICE: Duration = Duration::from_millis(15);

/// Errors raised while configuring or running a sandboxed command.
#[derive(Debug, Error)]
pub enum SandboxError {
    /// A policy path contains characters that are illegal in an SBPL rule.
    #[error("unsafe sandbox path `{path}`: {reason}")]
    InvalidPath {
        /// Offending path string.
        path: String,
        /// Explanation of why the path was rejected.
        reason: &'static str,
    },
    /// Sandbox runtime or child process I/O failed.
    #[error("sandbox execution failed: {0}")]
    Io(#[from] std::io::Error),
    /// The platform sandbox binary is unavailable or the request is invalid.
    #[error("{0}")]
    Unavailable(String),
}

/// Optional POSIX resource limits applied in `pre_exec` before executing a
/// sandboxed command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceLimits {
    /// `RLIMIT_NPROC`: maximum processes for the effective UID.
    /// Defaults to `None` because on macOS `RLIMIT_NPROC` counts across the
    /// entire user session (not just the sandbox).
    pub max_processes: Option<u64>,
    /// `RLIMIT_AS`: maximum virtual address space in bytes.
    /// Defaults to `None` because dyld / Python reservations on arm64 vary.
    pub address_space_bytes: Option<u64>,
    /// `RLIMIT_FSIZE`: maximum size of any created file in bytes.
    pub file_size_bytes: Option<u64>,
    /// `RLIMIT_NOFILE`: maximum number of open file descriptors.
    pub open_files: Option<u64>,
    /// `RLIMIT_CPU`: maximum CPU seconds. When `None`, derived from
    /// `SandboxPolicy::timeout.as_secs().saturating_add(5)`.
    pub cpu_seconds: Option<u64>,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_processes: None,
            address_space_bytes: None,
            file_size_bytes: Some(DEFAULT_MAX_FILE_BYTES),
            open_files: Some(DEFAULT_MAX_OPEN_FILES),
            cpu_seconds: None,
        }
    }
}

/// Execution constraints for [`run_python`], [`run_bash`], and
/// [`wrap_command_args`].
#[derive(Debug, Clone)]
pub struct SandboxPolicy {
    /// Allow outbound network access (disabled by default).
    pub allow_network: bool,
    /// Extra directories/files permitted for read-only access.
    pub read_paths: Vec<PathBuf>,
    /// Extra directories permitted for read/write access (in addition to the
    /// isolated temporary scratch directory).
    pub write_paths: Vec<PathBuf>,
    /// Wall-clock timeout before the child process group is killed.
    pub timeout: Duration,
    /// Per-stream byte cap for captured `stdout` and `stderr`.
    pub max_output_bytes: usize,
    /// POSIX resource limits applied in `pre_exec`.
    pub rlimits: ResourceLimits,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            allow_network: false,
            read_paths: Vec::new(),
            write_paths: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            rlimits: ResourceLimits::default(),
        }
    }
}

/// Captured result of a sandboxed execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SandboxOutput {
    /// Standard output (UTF-8 lossy, capped at `max_output_bytes`).
    pub stdout: String,
    /// Standard error (UTF-8 lossy, capped at `max_output_bytes`).
    pub stderr: String,
    /// Process exit status (`None` if killed by signal or timed out).
    pub exit_code: Option<i32>,
    /// Whether execution was terminated for exceeding [`SandboxPolicy::timeout`].
    pub timed_out: bool,
    /// Whether either `stdout` or `stderr` was truncated by the byte limit.
    pub truncated: bool,
    /// Elapsed wall-clock runtime in milliseconds.
    pub duration_ms: u64,
}

fn validate_sbpl_path(path: &Path) -> Result<String, SandboxError> {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let raw = resolved.to_string_lossy().into_owned();
    if raw.is_empty() {
        return Err(SandboxError::InvalidPath {
            path: raw,
            reason: "path is empty",
        });
    }
    if raw.contains(['"', '\\', '\n', '\r', '\0', ')']) {
        return Err(SandboxError::InvalidPath {
            path: raw,
            reason: "contains characters forbidden in SBPL profiles",
        });
    }
    Ok(raw)
}

/// Render an Apple Seatbelt (`.sb`) profile for `policy` and `scratch_dir`.
///
/// Paths containing `"`, `\`, newlines, NUL bytes, or `)` are rejected to
/// prevent SBPL injection.
pub fn build_sbpl_profile(
    policy: &SandboxPolicy,
    scratch_dir: &Path,
) -> Result<String, SandboxError> {
    let scratch = validate_sbpl_path(scratch_dir)?;

    let mut rules = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process-exec)\n\
         (allow process-fork)\n\
         (allow signal (target self))\n\
         (allow sysctl-read)\n\
         (allow mach-lookup\n\
           (global-name \"com.apple.system.logger\")\n\
           (global-name \"com.apple.system.notification_center\")\n\
           (global-name \"com.apple.system.opendirectoryd.libinfo\")\n\
           (global-name \"com.apple.system.opendirectoryd.membership\")\n\
           (global-name \"com.apple.bsd.dirhelper\"))\n\
         (allow file-map-executable)\n\
         (allow file-read*\n\
           (literal \"/\")\n\
           (literal \"/var\")\n\
           (literal \"/etc\")\n\
           (literal \"/tmp\")\n\
           (literal \"/private\")\n\
           (literal \"/private/var\")\n\
           (literal \"/private/tmp\")\n\
           (literal \"/dev/null\")\n\
           (literal \"/dev/zero\")\n\
           (literal \"/dev/urandom\")\n\
           (literal \"/dev/random\")\n\
           (subpath \"/dev/fd\")\n\
           (subpath \"/usr\")\n\
           (subpath \"/bin\")\n\
           (subpath \"/System\")\n\
           (subpath \"/Library/Apple\")\n\
           (subpath \"/Library/Developer\")\n\
           (subpath \"/Library/Frameworks\")\n\
           (subpath \"/Library/Python\")\n\
           (subpath \"/opt/homebrew\")\n\
           (subpath \"/private/var/db/timezone\")\n\
           (subpath \"/private/var/db/dyld\")\n\
           (subpath \"/private/etc\")\n\
           (subpath \"/Applications/Xcode.app/Contents/Developer\"))\n\
         (allow file-read-metadata\n\
           (literal \"/\")\n\
           (literal \"/opt\")\n\
           (literal \"/var\")\n\
           (literal \"/etc\")\n\
           (literal \"/tmp\")\n\
           (literal \"/private\")\n\
           (literal \"/private/var\")\n\
           (literal \"/private/tmp\")\n\
           (subpath \"/usr\")\n\
           (subpath \"/bin\")\n\
           (subpath \"/System\")\n\
           (subpath \"/Library/Frameworks\")\n\
           (subpath \"/Library/Python\")\n\
           (subpath \"/opt/homebrew\")\n\
           (subpath \"/private/etc\")\n\
           (subpath \"/private/var/db/dyld\")\n",
    );
    rules.push_str(&format!("  (subpath \"{scratch}\")\n"));
    for path in &policy.write_paths {
        let valid = validate_sbpl_path(path)?;
        rules.push_str(&format!("  (subpath \"{valid}\")\n"));
    }
    for path in &policy.read_paths {
        let valid = validate_sbpl_path(path)?;
        rules.push_str(&format!("  (subpath \"{valid}\")\n"));
    }
    rules.push_str(")\n");

    rules.push_str(
        "(allow file-read* file-write*\n\
           (literal \"/dev/null\")\n\
           (literal \"/dev/zero\")\n",
    );
    rules.push_str(&format!("  (subpath \"{scratch}\")\n"));
    for path in &policy.write_paths {
        let valid = validate_sbpl_path(path)?;
        rules.push_str(&format!("  (subpath \"{valid}\")\n"));
    }
    rules.push_str(")\n");

    if !policy.read_paths.is_empty() {
        rules.push_str("(allow file-read*\n");
        for path in &policy.read_paths {
            let valid = validate_sbpl_path(path)?;
            rules.push_str(&format!("  (subpath \"{valid}\")\n"));
        }
        rules.push_str(")\n");
    }

    if policy.allow_network {
        rules.push_str("(allow network*)\n");
    }

    Ok(rules)
}

/// Wrap `program` and `args` with `/usr/bin/sandbox-exec` on macOS using a
/// generated Seatbelt profile for `policy` and `scratch_dir`.
pub fn wrap_command_args(
    program: &str,
    args: &[String],
    policy: &SandboxPolicy,
    scratch_dir: &Path,
) -> Result<(String, Vec<String>), SandboxError> {
    if program.trim().is_empty() {
        return Err(SandboxError::Unavailable(
            "cannot execute an empty program name".into(),
        ));
    }
    #[cfg(target_os = "macos")]
    {
        let sbpl = build_sbpl_profile(policy, scratch_dir)?;
        let mut wrapped = Vec::with_capacity(args.len() + 4);
        wrapped.push("-p".to_owned());
        wrapped.push(sbpl);
        wrapped.push("--".to_owned());
        wrapped.push(program.to_owned());
        wrapped.extend(args.iter().cloned());
        Ok(("/usr/bin/sandbox-exec".to_owned(), wrapped))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (policy, scratch_dir);
        Err(SandboxError::Unavailable(
            "Seatbelt sandbox execution is only available on macOS".into(),
        ))
    }
}

/// Run `code` inside an isolated Python 3 interpreter (`python3 -I`) under
/// Apple Seatbelt.
pub fn run_python(code: &str, policy: &SandboxPolicy) -> Result<SandboxOutput, SandboxError> {
    let scratch = tempfile::Builder::new()
        .prefix("pmetal-sandbox-py-")
        .tempdir()?;
    let script_path = scratch.path().join("script.py");
    std::fs::write(&script_path, code)?;
    let script_arg = script_path
        .canonicalize()
        .unwrap_or(script_path)
        .to_string_lossy()
        .into_owned();
    let args = vec!["-I".to_owned(), script_arg];
    run_wrapped("python3", &args, policy, scratch.path())
}

/// Run `script` inside an isolated shell (`/bin/bash --noprofile --norc`)
/// under Apple Seatbelt.
pub fn run_bash(script: &str, policy: &SandboxPolicy) -> Result<SandboxOutput, SandboxError> {
    let scratch = tempfile::Builder::new()
        .prefix("pmetal-sandbox-sh-")
        .tempdir()?;
    let args = vec![
        "--noprofile".to_owned(),
        "--norc".to_owned(),
        "-c".to_owned(),
        script.to_owned(),
    ];
    run_wrapped("/bin/bash", &args, policy, scratch.path())
}

/// Kill-on-drop guard for a spawned sandboxed process group.
struct ChildGuard {
    child: Child,
    pid: u32,
    reaped: bool,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        let pid = child.id();
        Self {
            child,
            pid,
            reaped: false,
        }
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        let res = self.child.try_wait()?;
        if res.is_some() {
            self.reaped = true;
        }
        Ok(res)
    }

    fn kill_and_wait(&mut self) -> Option<ExitStatus> {
        if !self.reaped {
            let _ = crate::kill_group(self.pid);
            let status = self.child.wait().ok();
            self.reaped = true;
            status
        } else {
            None
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = crate::kill_group(self.pid);
            let _ = self.child.wait();
            self.reaped = true;
        } else {
            let _ = crate::group::kill_group_only(self.pid);
        }
    }
}

fn set_nonblocking<F: AsFd>(fd: &F) -> std::io::Result<()> {
    let flags = fcntl_getfl(fd).map_err(|e| std::io::Error::from_raw_os_error(e.raw_os_error()))?;
    fcntl_setfl(fd, flags | OFlags::NONBLOCK)
        .map_err(|e| std::io::Error::from_raw_os_error(e.raw_os_error()))
}

struct PipeState {
    bytes: Vec<u8>,
    truncated: bool,
    eof: bool,
    cap: usize,
}

impl PipeState {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::new(),
            truncated: false,
            eof: false,
            cap,
        }
    }

    fn drain_available<R: Read>(&mut self, reader: &mut R) {
        let mut buf = [0u8; 4096];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => {
                    if self.bytes.len() < self.cap {
                        let take = (self.cap - self.bytes.len()).min(n);
                        self.bytes.extend_from_slice(&buf[..take]);
                        if take < n {
                            self.truncated = true;
                        }
                    } else {
                        self.truncated = true;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    self.eof = true;
                    break;
                }
            }
        }
    }
}

/// Apply POSIX resource limits, clamping each requested soft/hard limit to
/// the parent process's existing hard limit so containers with stricter caps
/// do not fail with `EPERM`/`EINVAL`.
///
/// Async-signal-safe (calls only `getrlimit(2)` and `setrlimit(2)`).
pub fn apply_rlimits(limits: &[(Resource, u64)]) -> std::io::Result<()> {
    for &(resource, value) in limits {
        let existing = getrlimit(resource);
        let clamped = match existing.maximum {
            Some(hard) => value.min(hard),
            None => value,
        };
        let rlim = Rlimit {
            current: Some(clamped),
            maximum: Some(clamped),
        };
        setrlimit(resource, rlim)
            .map_err(|e| std::io::Error::from_raw_os_error(e.raw_os_error()))?;
    }
    Ok(())
}

/// Collect the POSIX `(Resource, u64)` limits implied by `policy` and `timeout`.
pub fn collect_rlimits(policy: &SandboxPolicy, timeout: Duration) -> Vec<(Resource, u64)> {
    let mut out = Vec::with_capacity(5);
    let cpu_secs = policy
        .rlimits
        .cpu_seconds
        .unwrap_or_else(|| timeout.as_secs().saturating_add(5));
    out.push((Resource::Cpu, cpu_secs));
    if let Some(fsize) = policy.rlimits.file_size_bytes {
        out.push((Resource::Fsize, fsize));
    }
    if let Some(nofile) = policy.rlimits.open_files {
        out.push((Resource::Nofile, nofile));
    }
    if let Some(as_bytes) = policy.rlimits.address_space_bytes {
        out.push((Resource::As, as_bytes));
    }
    if let Some(nproc) = policy.rlimits.max_processes {
        out.push((Resource::Nproc, nproc));
    }
    out
}

fn poll_pipes(
    stdout: &mut Option<ChildStdout>,
    stderr: &mut Option<ChildStderr>,
    out_state: &mut PipeState,
    err_state: &mut PipeState,
    wait: Duration,
) {
    let (out_ready, err_ready) = {
        let mut fds = Vec::with_capacity(2);
        let out_idx = stdout.as_ref().filter(|_| !out_state.eof).map(|fd| {
            let idx = fds.len();
            fds.push(PollFd::new(fd, PollFlags::IN));
            idx
        });
        let err_idx = stderr.as_ref().filter(|_| !err_state.eof).map(|fd| {
            let idx = fds.len();
            fds.push(PollFd::new(fd, PollFlags::IN));
            idx
        });
        if fds.is_empty() {
            return;
        }
        let ts = Timespec::try_from(wait).ok();
        let _ = poll(&mut fds, ts.as_ref());
        let mask = PollFlags::IN | PollFlags::HUP | PollFlags::ERR;
        (
            out_idx.is_some_and(|i| fds[i].revents().intersects(mask)),
            err_idx.is_some_and(|i| fds[i].revents().intersects(mask)),
        )
    };
    if out_ready && let Some(r) = stdout.as_mut() {
        out_state.drain_available(r);
    }
    if err_ready && let Some(r) = stderr.as_mut() {
        err_state.drain_available(r);
    }
}

/// Attach `policy`'s POSIX resource limits to `cmd` via `pre_exec`.
///
/// The limit vector is collected before `fork()`. Inside `pre_exec`,
/// [`apply_rlimits`] invokes only the async-signal-safe `getrlimit(2)` and
/// `setrlimit(2)` syscalls without allocating, locking, or panicking.
pub fn attach_rlimits(cmd: &mut Command, policy: &SandboxPolicy, timeout: Duration) {
    let rlimits = collect_rlimits(policy, timeout);
    // SAFETY: `rlimits` is pre-allocated before `fork()`, and `apply_rlimits`
    // performs only async-signal-safe `getrlimit(2)` / `setrlimit(2)` calls.
    #[allow(unsafe_code)]
    unsafe {
        cmd.pre_exec(move || apply_rlimits(&rlimits));
    }
}

fn run_wrapped(
    program: &str,
    args: &[String],
    policy: &SandboxPolicy,
    scratch_dir: &Path,
) -> Result<SandboxOutput, SandboxError> {
    let (launcher, launcher_args) = wrap_command_args(program, args, policy, scratch_dir)?;
    let work_dir = scratch_dir
        .canonicalize()
        .unwrap_or_else(|_| scratch_dir.to_path_buf());
    let timeout = policy.timeout.clamp(Duration::from_millis(50), MAX_TIMEOUT);
    let output_cap = policy.max_output_bytes.clamp(1024, MAX_OUTPUT_BYTES);

    let mut cmd = Command::new(&launcher);
    cmd.args(&launcher_args)
        .current_dir(&work_dir)
        .env_clear()
        .env(
            "PATH",
            "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        )
        .env("HOME", &work_dir)
        .env("TMPDIR", &work_dir)
        .env("LANG", "C.UTF-8")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);

    attach_rlimits(&mut cmd, policy, timeout);

    let start = Instant::now();
    let mut guard = ChildGuard::new(cmd.spawn()?);
    let mut stdout = guard.child.stdout.take();
    let mut stderr = guard.child.stderr.take();
    if let Some(ref s) = stdout {
        set_nonblocking(s)?;
    }
    if let Some(ref s) = stderr {
        set_nonblocking(s)?;
    }

    let mut out_state = PipeState::new(output_cap);
    let mut err_state = PipeState::new(output_cap);
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = guard.try_wait()? {
            break Some(status);
        }
        let elapsed = start.elapsed();
        if elapsed >= timeout {
            timed_out = true;
            break guard.kill_and_wait();
        }
        let remaining = timeout.saturating_sub(elapsed).min(POLL_SLICE);
        if !out_state.eof || !err_state.eof {
            poll_pipes(
                &mut stdout,
                &mut stderr,
                &mut out_state,
                &mut err_state,
                remaining,
            );
        } else {
            std::thread::sleep(remaining);
        }
    };

    // Drain any remaining buffered output without blocking indefinitely on
    // `setsid()`-detached grandchildren holding stdout/stderr open.
    let drain_deadline = Instant::now() + DRAIN_GRACE;
    while (!out_state.eof || !err_state.eof) && Instant::now() < drain_deadline {
        let remaining = drain_deadline
            .saturating_duration_since(Instant::now())
            .min(POLL_SLICE);
        poll_pipes(
            &mut stdout,
            &mut stderr,
            &mut out_state,
            &mut err_state,
            remaining,
        );
    }
    // Explicitly drop pipe FDs right away (no leaked reader threads or FDs).
    drop(stdout);
    drop(stderr);

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(SandboxOutput {
        stdout: String::from_utf8_lossy(&out_state.bytes).into_owned(),
        stderr: String::from_utf8_lossy(&err_state.bytes).into_owned(),
        exit_code: if timed_out {
            None
        } else {
            status.and_then(|s| s.code())
        },
        timed_out,
        truncated: out_state.truncated || err_state.truncated,
        duration_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sbpl_profile_is_hardened_and_rejects_injection() {
        let dir = tempfile::tempdir().unwrap();
        let policy = SandboxPolicy::default();
        let sbpl = build_sbpl_profile(&policy, dir.path()).unwrap();
        assert!(sbpl.contains("(deny default)"));
        assert!(!sbpl.contains("(allow network*)"));
        assert!(!sbpl.contains("(allow mach-lookup)\n"));
        assert!(!sbpl.contains("(allow file-read-metadata)\n"));
        assert!(!sbpl.contains("com.apple.cfprefsd"));
        assert!(!sbpl.contains("(subpath \"/dev\")"));
        assert!(sbpl.contains("(literal \"/dev/urandom\")"));
        assert!(sbpl.contains("(subpath \"/dev/fd\")"));
        assert!(!sbpl.contains("(subpath \"/Library\")"));
        assert!(!sbpl.contains("(subpath \"/private/var/run\")"));

        let mut bad = SandboxPolicy::default();
        bad.read_paths
            .push(PathBuf::from("/tmp/evil\") (allow file-write*"));
        let err = build_sbpl_profile(&bad, dir.path()).unwrap_err();
        assert!(matches!(err, SandboxError::InvalidPath { .. }));

        let mut bad_backslash = SandboxPolicy::default();
        bad_backslash.read_paths.push(PathBuf::from("/tmp/evil\\"));
        let err = build_sbpl_profile(&bad_backslash, dir.path()).unwrap_err();
        assert!(matches!(err, SandboxError::InvalidPath { .. }));

        for rejected in ["/tmp/a\nb", "/tmp/a\rb", "/tmp/a\0b", "/tmp/a)b"] {
            let mut p = SandboxPolicy::default();
            p.write_paths.push(PathBuf::from(rejected));
            assert!(
                matches!(
                    build_sbpl_profile(&p, dir.path()),
                    Err(SandboxError::InvalidPath { .. })
                ),
                "expected InvalidPath for {rejected:?}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn seatbelt_executes_python_and_bash_and_blocks_outside_writes_and_secrets() {
        let allowlist = [
            "PATH",
            "HOME",
            "TMPDIR",
            "LANG",
            "PYTHONNOUSERSITE",
            "PYTHONDONTWRITEBYTECODE",
        ];
        let sentinel = std::env::var_os("CARGO_PKG_NAME")
            .map(|_| "CARGO_PKG_NAME".to_owned())
            .or_else(|| {
                std::env::vars().map(|(k, _)| k).find(|k| {
                    !allowlist.contains(&k.as_str())
                        && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                })
            })
            .expect("parent process should have a non-allowlisted environment variable");
        assert!(std::env::var_os(&sentinel).is_some());
        let py = run_python(
            &format!("import os\nprint(21 * 2, os.environ.get({sentinel:?}, 'clean'))"),
            &SandboxPolicy::default(),
        )
        .unwrap();
        assert!(
            py.exit_code == Some(0),
            "python failed: code={:?} stderr={}",
            py.exit_code,
            py.stderr
        );
        assert_eq!(py.stdout.trim(), "42 clean");

        // Test Bash execution.
        let sh = run_bash("echo hello-seatbelt", &SandboxPolicy::default()).unwrap();
        assert_eq!(sh.exit_code, Some(0));
        assert_eq!(sh.stdout.trim(), "hello-seatbelt");

        // Writing outside the scratch directory is blocked by Seatbelt.
        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("blocked.txt");
        let deny = run_python(
            &format!(
                "open({:?}, 'w').write('nope')",
                outside_file.to_string_lossy()
            ),
            &SandboxPolicy::default(),
        )
        .unwrap();
        assert_ne!(deny.exit_code, Some(0));
        assert!(!outside_file.exists());

        // Timeout terminates runaway process group cleanly.
        let slow = run_bash(
            "sleep 10",
            &SandboxPolicy {
                timeout: Duration::from_millis(120),
                ..SandboxPolicy::default()
            },
        )
        .unwrap();
        assert!(slow.timed_out);
        assert!(slow.exit_code.is_none());

        // Large output is truncated cleanly and sets `truncated = true`.
        let capped = run_bash(
            "head -c 2048 /dev/zero | tr '\\0' a",
            &SandboxPolicy {
                max_output_bytes: 128,
                ..SandboxPolicy::default()
            },
        )
        .unwrap();
        assert_eq!(capped.exit_code, Some(0));
        assert!(capped.truncated);
        assert_eq!(capped.stdout.len(), 1024);

        // Configurable RLIMIT_FSIZE rejects writes larger than the limit.
        let fsize_limited = run_python(
            "f = open('big.bin', 'wb'); f.write(b'x' * 65536); f.flush()",
            &SandboxPolicy {
                rlimits: ResourceLimits {
                    file_size_bytes: Some(1024),
                    ..ResourceLimits::default()
                },
                ..SandboxPolicy::default()
            },
        )
        .unwrap();
        assert_ne!(fsize_limited.exit_code, Some(0));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn detached_setsid_grandchild_cannot_hang_run_bash() {
        let start = Instant::now();
        let out = run_bash(
            "echo before-detach; python3 -c 'import os,time; os.setsid() if os.fork()==0 else os._exit(0); time.sleep(8)'",
            &SandboxPolicy {
                timeout: Duration::from_millis(200),
                ..SandboxPolicy::default()
            },
        )
        .unwrap();
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "run_bash hung for {elapsed:?} waiting on detached grandchild"
        );
        assert!(
            out.stdout.contains("before-detach"),
            "expected pre-detach stdout to survive drain, got {:?}",
            out.stdout
        );
    }
}
