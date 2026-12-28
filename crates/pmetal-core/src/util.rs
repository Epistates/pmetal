//! Shared utility helpers used across PMetal crates.
//!
//! Canonical implementations of small recurring helpers:
//! - [`default_true`] — serde `#[serde(default = "pmetal_core::util::default_true")]` helper
//! - [`read_json_file`] — read and deserialize a JSON file with path context
//! - [`max_abs_diff`] — maximum absolute elementwise difference between two `f32` slices
//! - [`format_bytes_iec`] — base-1024 byte formatting (`B`, `KiB`, `MiB`, `GiB`, `TiB`)
//! - [`format_bytes_si`] — base-1000 byte formatting (`B`, `KB`, `MB`, `GB`, `TB`)

use std::fs;
use std::io;
use std::path::Path;

use serde::de::DeserializeOwned;

/// Returns `true`. Useful with `#[serde(default = "pmetal_core::util::default_true")]`.
#[inline]
#[must_use]
pub const fn default_true() -> bool {
    true
}

/// Read `path` as UTF-8 text and deserialize it from JSON as `T`.
///
/// Errors include the path in the message to aid diagnostics.
pub fn read_json_file<T: DeserializeOwned>(path: impl AsRef<Path>) -> io::Result<T> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("failed to read JSON file {}: {e}", path.display()),
        )
    })?;
    serde_json::from_str(&text).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to parse JSON file {}: {e}", path.display()),
        )
    })
}

/// Maximum absolute elementwise difference between two `f32` slices.
///
/// Compares up to `min(a.len(), b.len())` elements. Returns `0.0` when either
/// slice is empty. Propagates `NaN` if any compared pair contains `NaN`.
#[inline]
#[must_use]
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut max_diff = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        if diff.is_nan() || diff > max_diff {
            max_diff = diff;
        }
    }
    max_diff
}

/// Format a byte count using IEC binary units (base 1024): `B`, `KiB`, `MiB`, `GiB`, `TiB`.
#[must_use]
pub fn format_bytes_iec(bytes: u64) -> String {
    format_bytes_with_base(bytes, 1024.0, &["B", "KiB", "MiB", "GiB", "TiB"])
}

/// Format a byte count using SI decimal units (base 1000): `B`, `KB`, `MB`, `GB`, `TB`.
#[must_use]
pub fn format_bytes_si(bytes: u64) -> String {
    format_bytes_with_base(bytes, 1000.0, &["B", "KB", "MB", "GB", "TB"])
}

/// Shared unit-scaling helper used by both [`crate::util`] and [`crate::format`].
pub(crate) fn scale_bytes(bytes: u64, base: f64) -> (f64, usize) {
    let mut value = bytes as f64;
    let mut idx = 0usize;
    while value >= base && idx < 4 {
        value /= base;
        idx += 1;
    }
    (value, idx)
}

fn format_bytes_with_base(bytes: u64, base: f64, units: &[&str; 5]) -> String {
    let (value, idx) = scale_bytes(bytes, base);
    if idx == 0 {
        format!("{bytes} {}", units[0])
    } else {
        format!("{value:.2} {}", units[idx])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[test]
    fn default_true_returns_true() {
        assert!(default_true());
    }

    #[test]
    fn read_json_file_roundtrips_and_reports_path() {
        #[derive(Debug, Deserialize, PartialEq, Eq)]
        struct Sample {
            name: String,
            count: usize,
        }

        let dir = tempfile::tempdir().unwrap();
        let ok_path = dir.path().join("sample.json");
        fs::write(&ok_path, r#"{"name":"pmetal","count":42}"#).unwrap();
        let parsed: Sample = read_json_file(&ok_path).unwrap();
        assert_eq!(
            parsed,
            Sample {
                name: "pmetal".to_string(),
                count: 42
            }
        );

        let bad_path = dir.path().join("bad.json");
        fs::write(&bad_path, "{not-json").unwrap();
        let err = read_json_file::<Sample>(&bad_path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("bad.json"), "{err}");

        let missing_path = dir.path().join("missing.json");
        let err = read_json_file::<Sample>(&missing_path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("missing.json"), "{err}");
    }

    #[test]
    fn max_abs_diff_handles_empty_normal_and_nan() {
        assert_eq!(max_abs_diff(&[], &[]), 0.0);
        assert_eq!(max_abs_diff(&[1.0, 2.0], &[]), 0.0);
        assert!((max_abs_diff(&[1.0, -2.5, 4.0], &[1.25, -2.0, 3.0]) - 1.0).abs() < 1e-6);
        assert!(max_abs_diff(&[f32::NAN, 1.0], &[0.0, 1.0]).is_nan());
    }

    #[test]
    fn format_bytes_iec_and_si() {
        assert_eq!(format_bytes_iec(0), "0 B");
        assert_eq!(format_bytes_iec(512), "512 B");
        assert_eq!(format_bytes_iec(1024), "1.00 KiB");
        assert_eq!(format_bytes_iec(1536), "1.50 KiB");
        assert_eq!(format_bytes_iec(1024 * 1024), "1.00 MiB");
        assert_eq!(format_bytes_iec(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(format_bytes_iec(1024_u64.pow(4)), "1.00 TiB");

        assert_eq!(format_bytes_si(0), "0 B");
        assert_eq!(format_bytes_si(999), "999 B");
        assert_eq!(format_bytes_si(1000), "1.00 KB");
        assert_eq!(format_bytes_si(1500), "1.50 KB");
        assert_eq!(format_bytes_si(1_000_000), "1.00 MB");
        assert_eq!(format_bytes_si(2_000_000_000), "2.00 GB");
        assert_eq!(format_bytes_si(1000_u64.pow(4)), "1.00 TB");
    }
}
