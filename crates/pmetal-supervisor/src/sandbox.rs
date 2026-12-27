//! Sandboxed Python and Bash execution for local tool-calling and RLVR.
//!
//! On macOS, commands run inside Apple's kernel-enforced Seatbelt sandbox
//! (`/usr/bin/sandbox-exec`) with a restrictive SBPL profile:
//!
//! - Default-deny for filesystem writes and network access unless explicitly
//!   permitted by [`SandboxPolicy`].
//! - Only an isolated per-invocation scratch directory (`HOME` / `TMPDIR`) is
//!   writable by default.
//! - Sensitive environment variables (`HF_TOKEN`, API keys, SSH sockets, etc.)
//!   are stripped via `env_clear()` before launch.
//! - Child processes run in their own process group and are terminated via
//!   [`crate::kill_group`] when the execution timeout expires.

use std::io::{BufReader, Read};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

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
/// Grace period for draining stdout/stderr pipes after the child exits or is
/// killed on timeout, preventing `setsid()`-detached grandchildren from hanging
/// the caller (mirrors `supervisor::DRAIN_GRACE`).
const DRAIN_GRACE: Duration = Duration::from_secs(2);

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
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            allow_network: false,
            read_paths: Vec::new(),
            write_paths: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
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
           (global-name \"com.apple.cfprefsd.daemon\")\n\
           (global-name \"com.apple.cfprefsd.agent\")\n\
           (global-name \"com.apple.bsd.dirhelper\"))\n\
         (allow file-map-executable)\n\
         (allow file-read-metadata)\n\
         (allow file-read*\n\
           (literal \"/\")\n\
           (literal \"/var\")\n\
           (literal \"/etc\")\n\
           (literal \"/tmp\")\n\
           (literal \"/private\")\n\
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
           (subpath \"/Applications/Xcode.app/Contents/Developer\")\n\
           (subpath \"/dev\"))\n\
         (allow file-read* file-write*\n\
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

type PipeCapture = Arc<Mutex<(Vec<u8>, bool)>>;

fn read_bounded_into<R: Read>(reader: R, cap: usize, shared: &Mutex<(Vec<u8>, bool)>) {
    let mut reader = BufReader::new(reader);
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                let (out, truncated) = &mut *guard;
                if out.len() < cap {
                    let take = (cap - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                    if take < n {
                        *truncated = true;
                    }
                } else {
                    *truncated = true;
                }
            }
            Err(_) => break,
        }
    }
}

fn spawn_bounded_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
    cap: usize,
) -> (PipeCapture, mpsc::Receiver<()>) {
    let buf = Arc::new(Mutex::new((Vec::new(), false)));
    let (done_tx, done_rx) = mpsc::channel();
    let shared = Arc::clone(&buf);
    thread::spawn(move || {
        if let Some(reader) = pipe {
            read_bounded_into(reader, cap, &shared);
        }
        let _ = done_tx.send(());
    });
    (buf, done_rx)
}

fn drain_bounded(
    buf: &PipeCapture,
    done: &mpsc::Receiver<()>,
    deadline: Instant,
) -> (Vec<u8>, bool) {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let _ = done.recv_timeout(remaining);
    let mut guard = buf.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *guard)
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

    let start = Instant::now();
    let mut child: Child = cmd.spawn()?;
    let pid = child.id();

    let (stdout_buf, stdout_done) = spawn_bounded_reader(child.stdout.take(), output_cap);
    let (stderr_buf, stderr_done) = spawn_bounded_reader(child.stderr.take(), output_cap);

    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if start.elapsed() >= timeout {
            timed_out = true;
            let _ = crate::kill_group(pid);
            break child.wait().ok();
        }
        thread::sleep(Duration::from_millis(15));
    };

    let drain_deadline = Instant::now() + DRAIN_GRACE;
    let (stdout_bytes, out_trunc) = drain_bounded(&stdout_buf, &stdout_done, drain_deadline);
    let (stderr_bytes, err_trunc) = drain_bounded(&stderr_buf, &stderr_done, drain_deadline);
    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(SandboxOutput {
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        exit_code: if timed_out {
            None
        } else {
            status.and_then(|s| s.code())
        },
        timed_out,
        truncated: out_trunc || err_trunc,
        duration_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sbpl_profile_denies_network_by_default_and_rejects_injection() {
        let dir = tempfile::tempdir().unwrap();
        let policy = SandboxPolicy::default();
        let sbpl = build_sbpl_profile(&policy, dir.path()).unwrap();
        assert!(sbpl.contains("(deny default)"));
        assert!(!sbpl.contains("(allow network*)"));
        assert!(!sbpl.contains("(allow mach-lookup)\n"));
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
        // Test Python execution + env scrubbing against a variable guaranteed
        // to exist in the parent process (not in run_wrapped's minimal allowlist),
        // so the assertion would fail if env_clear() were removed.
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
