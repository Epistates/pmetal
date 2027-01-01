//! Writable local APFS volume selector enforcing a 10% free-space headroom floor.

use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::preflight::PreflightError;

/// Required free-space headroom fraction after writing a store (10%).
pub const SSS_VOLUME_KEEP_FREE_FRACTION: f64 = 0.10;

/// Capacity snapshot for one candidate writable local volume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeInfo {
    pub path: PathBuf,
    pub label: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub writable: bool,
}

impl VolumeInfo {
    /// True iff `writable` and at least `10%` of `total_bytes` stays free after `required_bytes`.
    pub fn qualifies(&self, required_bytes: u64) -> bool {
        if !self.writable {
            return false;
        }
        if required_bytes == 0 {
            return true;
        }
        match self.free_bytes.checked_sub(required_bytes) {
            Some(remaining) => (remaining as u128) * 10 >= self.total_bytes as u128,
            None => false,
        }
    }
}

/// Selects the best writable local APFS volume satisfying the 10% headroom floor.
#[derive(Debug, Default, Clone, Copy)]
pub struct StoreVolumeSelector;

impl StoreVolumeSelector {
    /// Enumerate writable local volumes using `statvfs`, deduplicated by device ID.
    pub fn enumerate_local_volumes() -> Vec<VolumeInfo> {
        let mut candidates = Vec::new();
        if let Some(home) = std::env::var_os("HOME") {
            candidates.push((PathBuf::from(home), "internal".to_owned()));
        }
        for mount in mounted_local_apfs_volumes() {
            let label = mount
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| mount.display().to_string());
            candidates.push((mount, label));
        }

        let mut seen_devs = HashSet::new();
        let mut out = Vec::new();
        for (path, label) in candidates {
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if !seen_devs.insert(meta.dev()) {
                continue;
            }
            let Ok(stat) = rustix::fs::statvfs(&path) else {
                continue;
            };
            let writable = is_dir_writable(&path);
            out.push(VolumeInfo {
                path,
                label,
                total_bytes: stat.f_blocks.saturating_mul(stat.f_frsize),
                free_bytes: stat.f_bavail.saturating_mul(stat.f_frsize),
                writable,
            });
        }
        out
    }

    /// Select the best qualifying volume from `volumes`, or return
    /// [`PreflightError::InsufficientDisk`].
    pub fn select_best(
        volumes: &[VolumeInfo],
        required_bytes: u64,
    ) -> Result<VolumeInfo, PreflightError> {
        let best_free_bytes = volumes
            .iter()
            .filter(|v| v.writable)
            .map(|v| v.free_bytes)
            .max()
            .unwrap_or(0);
        volumes
            .iter()
            .filter(|v| v.qualifies(required_bytes))
            .max_by(|a, b| {
                let rem_a = a.free_bytes.saturating_sub(required_bytes);
                let rem_b = b.free_bytes.saturating_sub(required_bytes);
                rem_a.cmp(&rem_b).then_with(|| b.path.cmp(&a.path))
            })
            .cloned()
            .ok_or(PreflightError::InsufficientDisk {
                required_bytes,
                best_free_bytes,
                checked_volumes: volumes.len(),
            })
    }

    /// Enumerate live local volumes and select the best qualifying target.
    pub fn select_local_volume(required_bytes: u64) -> Result<VolumeInfo, PreflightError> {
        let vols = Self::enumerate_local_volumes();
        Self::select_best(&vols, required_bytes)
    }
}

fn is_dir_writable(path: &Path) -> bool {
    rustix::fs::access(path, rustix::fs::Access::WRITE_OK).is_ok()
}

fn mounted_local_apfs_volumes() -> Vec<PathBuf> {
    let Ok(output) = std::process::Command::new("/sbin/mount").output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let Ok(text) = String::from_utf8(output.stdout) else {
        return Vec::new();
    };
    parse_local_apfs_mounts(&text)
}

fn parse_local_apfs_mounts(mount_output: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for line in mount_output.lines() {
        let Some((_, rest)) = line.split_once(" on /Volumes/") else {
            continue;
        };
        let Some((vol_name, opts_tail)) = rest.split_once(" (") else {
            continue;
        };
        if vol_name.contains('/') {
            continue;
        }
        let opts_str = opts_tail.trim_end_matches(')');
        let opts: HashSet<&str> = opts_str.split(',').map(str::trim).collect();
        if opts.contains("apfs")
            && opts.contains("local")
            && !opts.contains("read-only")
            && !opts.contains("nobrowse")
        {
            out.push(PathBuf::from("/Volumes").join(vol_name));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_selector_enforces_ten_percent_headroom() {
        let vols = vec![
            VolumeInfo {
                path: PathBuf::from("/small"),
                label: "small".into(),
                total_bytes: 200,
                free_bytes: 130,
                writable: true,
            },
            VolumeInfo {
                path: PathBuf::from("/ro"),
                label: "ro".into(),
                total_bytes: 1000,
                free_bytes: 900,
                writable: false,
            },
            VolumeInfo {
                path: PathBuf::from("/good"),
                label: "good".into(),
                total_bytes: 1000,
                free_bytes: 200,
                writable: true,
            },
        ];
        // Need 100: /good leaves 100 (10%), /small leaves 30 (15%) -> picks /good (most free).
        let picked = StoreVolumeSelector::select_best(&vols, 100).unwrap();
        assert_eq!(picked.label, "good");

        // Need 101: /good leaves 99 (<10%), /small leaves 29 (14.5% >= 10%) -> picks /small.
        let picked = StoreVolumeSelector::select_best(&vols, 101).unwrap();
        assert_eq!(picked.label, "small");

        // Need 190: /good leaves 10 (<10%), /small cannot fit -> InsufficientDisk.
        let err = StoreVolumeSelector::select_best(&vols, 190).unwrap_err();
        assert!(matches!(
            err,
            PreflightError::InsufficientDisk {
                required_bytes: 190,
                best_free_bytes: 200,
                checked_volumes: 3
            }
        ));
    }

    #[test]
    fn parse_mounts_filters_apfs_local_writable() {
        let sample = concat!(
            "/dev/disk3s1 on / (apfs, local, read-only, journaled)\n",
            "/dev/disk5s1 on /Volumes/FastNVMe (apfs, local, journaled)\n",
            "/dev/disk6s1 on /Volumes/Hidden (apfs, local, nobrowse)\n",
            "//user@host/share on /Volumes/Net (smbfs, nodev)\n",
            "/dev/disk7s1 on /Volumes/RO (apfs, local, read-only)\n",
        );
        assert_eq!(
            parse_local_apfs_mounts(sample),
            vec![PathBuf::from("/Volumes/FastNVMe")]
        );
    }
}
