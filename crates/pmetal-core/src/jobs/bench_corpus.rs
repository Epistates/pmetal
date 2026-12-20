//! `pmetal bench-corpus` — structured Metal / MLX kernel benchmark corpus.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal bench-corpus`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JobSpec)]
#[spec(kind = "BenchCorpus", subcommand = "bench-corpus")]
#[serde(rename_all = "snake_case")]
pub struct BenchCorpusSpec {
    #[job(
        label = "Quick Run",
        group = "Benchmark",
        help = "Short run with fewer iterations and smaller tier-scaled shapes",
        argv = "--quick",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub quick: bool,

    #[job(
        label = "JSON Report",
        group = "Output",
        help = "Emit machine-readable JSON metrics",
        argv = "--json",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub json: bool,

    #[job(
        label = "Output JSON",
        group = "Output",
        help = "Optional path for the JSON benchmark report",
        argv = "--output",
        kind = "path"
    )]
    #[serde(default)]
    pub output: Option<String>,
}

impl BenchCorpusSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}
