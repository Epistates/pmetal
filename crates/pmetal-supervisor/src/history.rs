//! Crash-visible process outcomes. Keep arguments, paths, logs and credentials
//! out of these records, even when they would normally be redacted.

use crate::ProcessStatus;
use chrono::{DateTime, Utc};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub(crate) struct History {
    file: PathBuf,
    id: String,
    requested_at: DateTime<Utc>,
}

impl History {
    pub(crate) fn begin(dir: &Path, id: &str) -> io::Result<Self> {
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
        };
        // Never present a stale record as proof of a live process.
        record.publish("pending", None, None)?;
        Ok(record)
    }

    pub(crate) fn spawn_failed(&self) -> io::Result<()> {
        self.publish("spawn_failed", None, Some(Utc::now()))
    }

    pub(crate) fn finish(&self, status: &ProcessStatus, at: DateTime<Utc>) -> io::Result<()> {
        let code = match status {
            ProcessStatus::Completed { exit_code } | ProcessStatus::Failed { exit_code, .. } => {
                Some(*exit_code)
            }
            _ => None,
        };
        self.publish(status.state(), code, Some(at))
    }

    fn publish(
        &self,
        state: &str,
        code: Option<i32>,
        end: Option<DateTime<Utc>>,
    ) -> io::Result<()> {
        let dir = self
            .file
            .parent()
            .ok_or_else(|| io::Error::other("missing history parent"))?;
        let mut staged = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer(
            &mut staged,
            &serde_json::json!({
                "schema":"pmetal.job.v1", "id":self.id, "requested_at":self.requested_at,
                "state":state, "exit_code":code, "finished_at":end,
            }),
        )?;
        staged.flush()?;
        staged.as_file().sync_all()?;
        if end.is_none() {
            staged.persist_noclobber(&self.file)?;
        } else {
            staged.persist(&self.file)?;
        }
        #[cfg(unix)]
        std::fs::File::open(dir)?.sync_all()?;
        Ok(())
    }
}
