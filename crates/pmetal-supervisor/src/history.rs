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
    #[serde(skip)]
    pub path: PathBuf,
}

fn validate_history_id(id: &str) -> io::Result<()> {
    if id.is_empty()
        || id == "."
        || id == ".."
        || id.contains('/')
        || id.contains('\\')
        || id.contains("..")
        || id.contains('\0')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid history record id {id:?}"),
        ));
    }
    Ok(())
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
        let dir_canon = dir.canonicalize()?;
        let mut active = Vec::new();
        for entry in std::fs::read_dir(&dir_canon)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(canon_path) = path.canonicalize() else {
                continue;
            };
            if canon_path.parent() != Some(dir_canon.as_path()) {
                continue;
            }
            let Ok(bytes) = std::fs::read(&canon_path) else {
                continue;
            };
            let Ok(mut rec) = serde_json::from_slice::<ActiveHistoryRecord>(&bytes) else {
                continue;
            };
            if validate_history_id(&rec.id).is_err() {
                continue;
            }
            if matches!(rec.state.as_str(), "running" | "stopping") {
                rec.path = canon_path;
                active.push(rec);
            }
        }
        Ok(active)
    }

    pub(crate) fn mark_orphan_recovered(dir: &Path, rec: &ActiveHistoryRecord) -> io::Result<()> {
        validate_history_id(&rec.id)?;
        let dir_canon = dir.canonicalize()?;
        if rec.path.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "missing canonical history record path",
            ));
        }
        let file = rec.path.canonicalize()?;
        if file.parent() != Some(dir_canon.as_path())
            || file.extension().and_then(|s| s.to_str()) != Some("json")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("history record path escapes {}", dir_canon.display()),
            ));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orphan_recovery_rejects_path_traversal_ids_and_escaping_paths() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("history");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = root.path().join("outside.json");
        std::fs::write(&outside, r#"{"id":"outside","state":"running"}"#).unwrap();

        for bad_id in ["", ".", "..", "../outside", "sub/job", r"sub\job", "a..b"] {
            let bad_rec = ActiveHistoryRecord {
                id: bad_id.to_owned(),
                pid: None,
                pgid: None,
                started_at: None,
                command: None,
                state: "running".to_owned(),
                path: dir.join("valid.json"),
            };
            assert!(
                History::mark_orphan_recovered(&dir, &bad_rec).is_err(),
                "expected traversal id {bad_id:?} to be rejected"
            );
        }

        // Write a valid-looking JSON file whose embedded id attempts traversal.
        let poisoned = dir.join("poisoned.json");
        std::fs::write(&poisoned, r#"{"id":"../outside","state":"running"}"#).unwrap();
        assert!(History::list_active(&dir).unwrap().is_empty());

        // Valid id pointing to an outside canonical path is rejected too.
        let escaped = ActiveHistoryRecord {
            id: "legit".to_owned(),
            pid: None,
            pgid: None,
            started_at: None,
            command: None,
            state: "running".to_owned(),
            path: outside.clone(),
        };
        assert!(History::mark_orphan_recovered(&dir, &escaped).is_err());

        // A legitimate record discovered by `list_active` updates its canonical file.
        let good = dir.join("job-1.json");
        std::fs::write(&good, r#"{"id":"job-1","state":"running"}"#).unwrap();
        let active = History::list_active(&dir).unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].path, good.canonicalize().unwrap());
        History::mark_orphan_recovered(&dir, &active[0]).unwrap();
        let updated: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&good).unwrap()).unwrap();
        assert_eq!(updated["state"], "recovered_orphan");
    }
}
