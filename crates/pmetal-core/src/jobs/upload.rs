//! `pmetal upload` — push a trained adapter or merged/quantized model to HuggingFace Hub.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal upload`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JobSpec)]
#[spec(kind = "Upload", subcommand = "upload")]
#[serde(rename_all = "snake_case")]
pub struct UploadSpec {
    #[job(
        label = "Local Directory",
        group = "Source",
        help = "Local checkpoint or adapter directory",
        kind = "path",
        positional,
        required
    )]
    #[serde(default)]
    pub path: String,

    #[job(
        label = "Target Repo",
        group = "Destination",
        help = "Destination Hugging Face repository (owner/name)",
        positional,
        required
    )]
    #[serde(default)]
    pub repo: String,

    #[job(
        label = "Private Repository",
        group = "Destination",
        argv = "--private",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub private: bool,

    #[job(label = "Revision", group = "Destination", argv = "--revision")]
    #[serde(default)]
    pub revision: Option<String>,

    #[job(label = "Commit Message", group = "Destination", argv = "--message")]
    #[serde(default)]
    pub message: Option<String>,

    #[job(
        label = "Open Pull Request",
        group = "Destination",
        argv = "--create-pr",
        flag,
        default_bool = false
    )]
    #[serde(default)]
    pub create_pr: bool,

    #[job(
        label = "Exclude Globs",
        group = "Source",
        help = "Glob of files to leave out, relative to the local directory (repeatable)",
        argv = "--exclude",
        repeat
    )]
    #[serde(default)]
    pub exclude: Vec<String>,
}

impl UploadSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}
