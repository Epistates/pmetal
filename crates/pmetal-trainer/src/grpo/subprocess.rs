//! Shared persistent newline-delimited JSON subprocess helper for GRPO
//! external reward scorers and external multi-turn rollout environments.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::{GrpoError, GrpoResult};

/// Lines of the command's standard error kept for an error message.
const STDERR_TAIL_LINES: usize = 20;
/// Characters of a bad answer quoted in an error message.
const QUOTE_CHARS: usize = 200;

/// Truncate `text` for concise diagnostic messages.
pub(super) fn quote(text: &str) -> String {
    let mut quoted: String = text.chars().take(QUOTE_CHARS).collect();
    if text.chars().count() > QUOTE_CHARS {
        quoted.push_str("...");
    }
    quoted
}

/// Persistent child process communicating over newline-delimited JSON on stdin/stdout.
///
/// Spawned in its own process group (`process_group(0)`) and terminated with
/// its entire process group on failure or [`Drop`].
pub(super) struct JsonSubprocess {
    pub name: String,
    child: Child,
    /// Lines for the command's stdin; `None` once closed.
    requests: Option<mpsc::Sender<Vec<u8>>>,
    /// Lines from its stdout; disconnected when it closes the pipe.
    responses: mpsc::Receiver<String>,
    stderr: Arc<Mutex<VecDeque<String>>>,
    shutdown_grace: Duration,
    /// Sticky failure message once the command fails or exits unexpectedly.
    failed: Option<String>,
}

impl JsonSubprocess {
    /// Start a command described by `[program, args...]`.
    pub fn spawn(
        role_noun: &'static str,
        command: &[String],
        shutdown_grace: Duration,
    ) -> GrpoResult<Self> {
        let Some((program, args)) = command.split_first() else {
            return Err(GrpoError::Config(format!(
                "the {role_noun} command is empty"
            )));
        };
        let name = std::path::Path::new(program)
            .file_name()
            .map_or_else(|| program.clone(), |n| n.to_string_lossy().into_owned());
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|e| {
                GrpoError::Config(format!(
                    "cannot start the {role_noun} command `{program}`: {e}"
                ))
            })?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(GrpoError::Config(format!(
                "the {role_noun} command `{program}` has no standard streams"
            )));
        };

        let (request_tx, request_rx) = mpsc::channel::<Vec<u8>>();
        thread::Builder::new()
            .name(format!("{role_noun}-{name}-stdin"))
            .spawn(move || {
                let mut stdin = stdin;
                while let Ok(line) = request_rx.recv() {
                    if stdin.write_all(&line).and_then(|()| stdin.flush()).is_err() {
                        break;
                    }
                }
            })?;
        let (response_tx, response_rx) = mpsc::channel::<String>();
        thread::Builder::new()
            .name(format!("{role_noun}-{name}-stdout"))
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if response_tx.send(line).is_err() {
                        break;
                    }
                }
            })?;
        let tail = Arc::new(Mutex::new(VecDeque::new()));
        let logged = Arc::clone(&tail);
        let log_name = name.clone();
        thread::Builder::new()
            .name(format!("{role_noun}-{name}-stderr"))
            .spawn(move || {
                for line in BufReader::new(stderr).lines() {
                    let Ok(line) = line else { break };
                    eprintln!("[{role_noun} {log_name}] {line}");
                    let mut tail = logged.lock().unwrap_or_else(PoisonError::into_inner);
                    if tail.len() == STDERR_TAIL_LINES {
                        tail.pop_front();
                    }
                    tail.push_back(line);
                }
            })?;

        Ok(Self {
            name,
            child,
            requests: Some(request_tx),
            responses: response_rx,
            stderr: tail,
            shutdown_grace,
            failed: None,
        })
    }

    /// Send one serialized JSON line (including trailing `\n`) and wait for one response line.
    pub fn exchange(
        &mut self,
        line: Vec<u8>,
        timeout: Duration,
        role_noun: &str,
    ) -> std::result::Result<String, String> {
        if let Some(failed) = &self.failed {
            return Err(failed.clone());
        }
        let sent = self
            .requests
            .as_ref()
            .is_some_and(|requests| requests.send(line).is_ok());
        if !sent {
            let status = self.exit_status();
            let why = format!("the {role_noun} command `{}` {status}", self.name);
            return Err(self.fail(why));
        }
        match self.responses.recv_timeout(timeout) {
            Ok(line) => Ok(line),
            Err(RecvTimeoutError::Timeout) => {
                let why = format!(
                    "the {role_noun} command `{}` did not answer within {timeout:?} (killed)",
                    self.name
                );
                Err(self.fail(why))
            }
            Err(RecvTimeoutError::Disconnected) => {
                let status = self.exit_status();
                let why = format!(
                    "the {role_noun} command `{}` {status} before it answered",
                    self.name
                );
                Err(self.fail(why))
            }
        }
    }

    fn stderr_tail(&self) -> String {
        thread::sleep(Duration::from_millis(50));
        let tail = self.stderr.lock().unwrap_or_else(PoisonError::into_inner);
        tail.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    /// Kill the child process group, record the failure message with any stderr tail, and return it.
    pub fn fail(&mut self, why: String) -> String {
        let tail = self.stderr_tail();
        let message = if tail.is_empty() {
            why
        } else {
            format!("{why}; its last output on stderr:\n{tail}")
        };
        self.kill();
        self.failed = Some(message.clone());
        message
    }

    fn kill(&mut self) {
        self.requests = None;
        pmetal_supervisor::kill_group(self.child.id());
        let _ = self.child.wait();
    }

    fn exit_status(&mut self) -> String {
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => return format!("exited with {status}"),
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                _ => return "closed its output".into(),
            }
        }
    }
}

impl Drop for JsonSubprocess {
    fn drop(&mut self) {
        self.requests = None;
        let deadline = Instant::now() + self.shutdown_grace;
        while Instant::now() < deadline && matches!(self.child.try_wait(), Ok(None)) {
            thread::sleep(Duration::from_millis(10));
        }
        pmetal_supervisor::kill_group(self.child.id());
        let _ = self.child.wait();
    }
}
