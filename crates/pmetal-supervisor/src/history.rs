//! Crash-visible process outcomes and orphan recovery metadata. Keep arguments,
//! paths, logs and credentials out of these records, even when they would
//! normally be redacted.

use crate::ProcessStatus;
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ActiveHistoryRecord {
    pub id: String,
    pub pid: Option<u32>,
    pub pgid: Option<u32>,
    pub started_at: Option<DateTime<Utc>>,
    #[allow(dead_code)]
    pub command: Option<String>,
    pub state: String,
}

#[derive(Clone)]
pub(crate) struct History {
    file: PathBuf,
    id: String,
    requested_at: DateTime<Utc>,
    pid: Option<u32>,
    pgid: Option<u32>,
    started_at: Option<DateTime<Utc>>,
    command: Option<String>,
}

impl History {
    pub(crate) fn begin(dir: &Path, id: &str, command: &str) -> io::Result<Self> {
        if dir.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty history directory",
            ));
        }
        std::fs::create_dir_all(dir)?;
        let record = Self {
            file: dir.canonicalize()?.join(format!("{id}.json")),
            id: id.to_owned(),
            requested_at: Utc::now(),
            pid: None,
            pgid: None,
            started_at: None,
            command: Some(command.to_owned()),
        };
        // Never present a stale record as proof of a live process.
        record.publish("pending", None, None, true)?;
        Ok(record)
    }

    pub(crate) fn record_spawn(
        &mut self,
        pid: u32,
        pgid: u32,
        started_at: DateTime<Utc>,
    ) -> io::Result<()> {
        self.pid = Some(pid);
        self.pgid = Some(pgid);
        self.started_at = Some(started_at);
        self.publish("running", None, None, false)
    }

    pub(crate) fn spawn_failed(&self) -> io::Result<()> {
        self.publish("spawn_failed", None, Some(Utc::now()), false)
    }

    pub(crate) fn finish(&self, status: &ProcessStatus, at: DateTime<Utc>) -> io::Result<()> {
        let code = match status {
            ProcessStatus::Completed { exit_code } | ProcessStatus::Failed { exit_code, .. } => {
                Some(*exit_code)
            }
            _ => None,
        };
        self.publish(status.state(), code, Some(at), false)
    }

    pub(crate) fn list_active(dir: &Path) -> io::Result<Vec<ActiveHistoryRecord>> {
        if !dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut active = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(rec) = serde_json::from_slice::<ActiveHistoryRecord>(&bytes) else {
                continue;
            };
            if matches!(rec.state.as_str(), "running" | "stopping") {
                active.push(rec);
            }
        }
        Ok(active)
    }

    pub(crate) fn mark_orphan_recovered(dir: &Path, rec: &ActiveHistoryRecord) -> io::Result<()> {
        let file = dir.canonicalize()?.join(format!("{}.json", rec.id));
        let history = Self {
            file,
            id: rec.id.clone(),
            requested_at: rec.started_at.unwrap_or_else(Utc::now),
            pid: rec.pid,
            pgid: rec.pgid,
            started_at: rec.started_at,
            command: rec.command.clone(),
        };
        history.publish("recovered_orphan", None, Some(Utc::now()), false)
    }

    fn publish(
        &self,
        state: &str,
        code: Option<i32>,
        end: Option<DateTime<Utc>>,
        noclobber: bool,
    ) -> io::Result<()> {
        let dir = self
            .file
            .parent()
            .ok_or_else(|| io::Error::other("missing history parent"))?;
        let mut staged = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer(
            &mut staged,
            &serde_json::json!({
                "schema": "pmetal.job.v1",
                "id": self.id,
                "requested_at": self.requested_at,
                "started_at": self.started_at,
                "pid": self.pid,
                "pgid": self.pgid,
                "command": self.command,
                "state": state,
                "exit_code": code,
                "finished_at": end,
            }),
        )?;
        staged.flush()?;
        // On macOS, std::fs::File::sync_all() calls fcntl(F_FULLFSYNC).
        staged.as_file().sync_all()?;
        if noclobber {
            staged.persist_noclobber(&self.file)?;
        } else {
            staged.persist(&self.file)?;
        }
        #[cfg(unix)]
        std::fs::File::open(dir)?.sync_all()?;
        Ok(())
    }
}
