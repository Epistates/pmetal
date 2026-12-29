//! Model downloads from the HuggingFace Hub.
//!
//! A download resolves the revision to one commit, lists that commit's files,
//! chooses the ones the model needs (see [`crate::select`]), fetches exactly
//! those concurrently into the standard cache, and checks what arrived. The
//! snapshot directory it returns is complete and from a single commit, or the
//! call failed.

use std::path::{Path, PathBuf};

use hf_hub::progress::Progress;
use pmetal_core::{PMetalError, Result, SecretString};

use crate::cache::{find_cached_model_in, is_commit_sha, write_ref};
use crate::client::HubOptions;
use crate::progress::{CallbackHandler, ProgressCallback};
use crate::repo::{RepoHandle, is_network_unavailable};
use crate::select::{
    ModelPlan, RepoFile, SelectedWeights, WeightFormat, index_files_to_read, plan_model,
    shards_in_index,
};
use crate::verify::verify_model_dir;

/// How thoroughly to check downloaded files against what the Hub listed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Verification {
    /// Trust the transfer.
    None,
    /// Every file is present and exactly the size the Hub lists. Cheap.
    Size,
    /// As `Size`, and every file with a digest is hashed against what the Hub
    /// lists: SHA-256 for LFS/Xet files and git blob SHA-1 OID for non-LFS
    /// JSON/tokenizer/config files.
    #[default]
    Sha256,
}

/// How to download a model.
#[derive(Clone, Default)]
pub struct DownloadOptions {
    /// Connection settings: token, endpoint, cache directory, offline mode.
    pub hub: HubOptions,
    /// Branch, tag or commit to fetch. `None` takes what is already cached,
    /// and the default branch if nothing is; name `"main"` to check the Hub
    /// for a newer commit.
    pub revision: Option<String>,
    /// Which weight format to fetch.
    pub weights: WeightFormat,
    /// For GGUF weights, the quantization to fetch (`Q4_K_M`, `Q8_0`, ...);
    /// `None` picks a sensible default.
    pub gguf_quant: Option<String>,
    /// Checks to run on the downloaded files.
    pub verify: Verification,
    /// Files fetched at the same time (eight when `None`).
    pub max_workers: Option<usize>,
    /// Called with progress snapshots (bytes, rate, ETA) while files transfer.
    pub progress: Option<ProgressCallback>,
}

impl std::fmt::Debug for DownloadOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DownloadOptions")
            .field("hub", &self.hub)
            .field("revision", &self.revision)
            .field("weights", &self.weights)
            .field("gguf_quant", &self.gguf_quant)
            .field("verify", &self.verify)
            .field("max_workers", &self.max_workers)
            .field("progress", &self.progress.as_ref().map(|_| "<callback>"))
            .finish()
    }
}

impl DownloadOptions {
    /// Options from the positional arguments of the plain download functions.
    pub fn new(revision: Option<&str>, token: Option<&SecretString>) -> Self {
        Self {
            hub: HubOptions::from_token(token),
            revision: revision.map(str::to_owned),
            ..Self::default()
        }
    }

    /// Whether a cached snapshot can be served without asking the Hub: the
    /// caller wants no particular weights or quantization, and no particular
    /// branch (or one that is a commit, which never changes).
    fn cache_may_answer(&self) -> bool {
        self.weights == WeightFormat::Auto
            && self.gguf_quant.is_none()
            && self.revision.as_deref().is_none_or(is_commit_sha)
    }
}

/// The most a weight index (`*.index.json`) may be; real ones are well under a
/// few megabytes.
const MAX_INDEX_BYTES: usize = 64 * 1024 * 1024;

/// What a model download would fetch: the commit, the files, their size.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DownloadPlan {
    /// The repository.
    pub repo_id: String,
    /// The commit the revision resolved to.
    pub commit: String,
    /// The files chosen.
    pub model: ModelPlan,
}

/// Download a model from HuggingFace Hub.
///
/// Fetches what is needed to run the model: configs and tokenizer files plus
/// one set of weights (safetensors; or one GGUF quantization when that is all
/// the repository has). Everything comes from the same commit. See
/// [`download_model_with`] to choose the format, quantization, endpoint and
/// more.
///
/// # Arguments
/// * `model_id` - Model identifier (e.g., "meta-llama/Llama-3.2-1B")
/// * `revision` - Optional revision/branch (e.g., "main"); `None` serves a
///   cached copy without contacting the Hub
/// * `token` - Optional authentication token (as SecretString for security)
pub async fn download_model(
    model_id: &str,
    revision: Option<&str>,
    token: Option<&SecretString>,
) -> Result<PathBuf> {
    download_model_with(model_id, &DownloadOptions::new(revision, token)).await
}

/// Download a model with explicit [`DownloadOptions`]; the snapshot directory.
///
/// With `options.hub.offline` (or `HF_HUB_OFFLINE`) nothing touches the
/// network: the cache answers or the call fails. Online, a cached copy is
/// served without a request when no revision is named; a named branch is
/// resolved first, and if the Hub cannot be reached the copy last cached for
/// that name is used.
///
/// A model published only as PyTorch pickles is converted to safetensors in
/// the snapshot directory (see [`crate::torch`]), so the directory returned
/// always holds weights that load.
pub async fn download_model_with(model_id: &str, options: &DownloadOptions) -> Result<PathBuf> {
    let (snapshot, pending) = fetch_model(model_id, options).await?;
    // Keep the snapshot lock and `.pmetal-incomplete` marker active throughout
    // PyTorch->safetensors conversion; only publish the ref and remove the
    // marker once the snapshot is genuinely loadable.
    let snapshot = ensure_loadable(snapshot).await?;
    if let Some(pending) = pending {
        pending.finish();
    }
    Ok(snapshot)
}

struct PendingSnapshot {
    in_progress: crate::cache::InProgress,
    cache_root: PathBuf,
    repo_folder: String,
    ref_name: Option<String>,
    commit: String,
    model_id: String,
}

impl PendingSnapshot {
    fn finish(self) {
        if let Some(name) = self.ref_name {
            if let Err(e) = write_ref(&self.cache_root, &self.repo_folder, &name, &self.commit) {
                tracing::warn!("Could not record {name} for {}: {e}", self.model_id);
            }
        }
        self.in_progress.finish();
    }
}

/// If `snapshot` holds PyTorch pickles and no safetensors, write the
/// safetensors (a no-op when they are already there).
async fn ensure_loadable(snapshot: PathBuf) -> Result<PathBuf> {
    if verify_model_dir(&snapshot).format != Some(WeightFormat::PyTorch) {
        return Ok(snapshot);
    }
    tracing::info!(
        "Converting PyTorch weights in {} to safetensors",
        snapshot.display()
    );
    let dir = snapshot.clone();
    tokio::task::spawn_blocking(move || crate::torch::convert_pytorch_dir(&dir))
        .await
        .map_err(|e| PMetalError::Hub(format!("the weight conversion was interrupted: {e}")))??;
    let report = verify_model_dir(&snapshot);
    if report.is_complete() {
        Ok(snapshot)
    } else {
        Err(PMetalError::Hub(format!(
            "converted the PyTorch weights in {} but the result is not a complete model: {}",
            snapshot.display(),
            report.problems.join("; ")
        )))
    }
}

async fn fetch_model(
    model_id: &str,
    options: &DownloadOptions,
) -> Result<(PathBuf, Option<PendingSnapshot>)> {
    crate::repo::validate_repo_id(model_id)?;
    let cache_root = options.hub.resolved_cache_dir();
    let revision = options.revision.as_deref();

    if options.hub.is_offline() {
        return cached_or_offline_error(&cache_root, model_id, revision, options)
            .map(|p| (p, None));
    }
    if options.cache_may_answer() {
        if let Some(path) = find_cached_model_in(&cache_root, model_id, revision) {
            tracing::info!("Model {model_id} found in cache: {}", path.display());
            return Ok((path, None));
        }
    }

    let repo = RepoHandle::model(&options.hub, model_id)?;
    let plan = match plan_for_with_oids(&repo, options).await {
        Ok(plan) => plan,
        Err(PlanError::Unreachable(e)) => {
            // The Hub cannot be reached: the last copy cached for this name
            // beats failing.
            if let Some(path) = find_cached_model_in(&cache_root, model_id, revision) {
                tracing::warn!("The Hub is unreachable ({e}); using the cached copy of {model_id}");
                return Ok((path, None));
            }
            return Err(e);
        }
        Err(PlanError::Failed(e)) => return Err(e),
    };
    let (plan, git_oids) = plan;

    let short_commit: String = plan.commit.chars().take(8).collect();
    tracing::info!(
        "Downloading {} files ({}) of {model_id} at {short_commit}",
        plan.model.files.len(),
        pmetal_core::format::human_size(plan.model.total_bytes()),
    );
    let progress = options
        .progress
        .clone()
        .map(|cb| Progress::new(CallbackHandler::new(cb)));
    let paths: Vec<String> = plan.model.files.iter().map(|f| f.path.clone()).collect();
    let (snapshot, in_progress) = repo
        .download_snapshot(&plan.commit, &paths, options.max_workers, progress)
        .await?;

    check_downloaded_async(
        &snapshot,
        &plan.model.files,
        Some(&git_oids),
        options.verify,
    )
    .await?;
    if let SelectedWeights::Gguf { .. } = plan.model.weights {
        ensure_gguf_config(&snapshot, &plan.model);
    }
    verify_downloaded_weights(&snapshot, &plan.model, model_id)?;

    // Ref publication and marker removal wait until `ensure_loadable` finishes.
    let ref_name = match revision {
        Some(r) if is_commit_sha(r) => None,
        Some(r) => Some(r.to_owned()),
        None => Some("main".to_owned()),
    };
    Ok((
        snapshot,
        Some(PendingSnapshot {
            in_progress,
            cache_root,
            repo_folder: repo.folder(),
            ref_name,
            commit: plan.commit,
            model_id: model_id.to_owned(),
        }),
    ))
}

fn verify_downloaded_weights(snapshot: &Path, model: &ModelPlan, model_id: &str) -> Result<()> {
    if model.weight_files().all(|f| !f.path.contains('/')) {
        let report = verify_model_dir(snapshot);
        if !report.is_complete() {
            return Err(PMetalError::Hub(format!(
                "downloaded {model_id} but the result is not a complete model: {}",
                report.problems.join("; ")
            )));
        }
        return Ok(());
    }
    verify_nested_weight_headers(snapshot, model, model_id)
}

/// Verify safetensors and GGUF headers even when weight files live inside
/// subdirectories (e.g. `weights/model.safetensors` or component folders).
fn verify_nested_weight_headers(snapshot: &Path, model: &ModelPlan, model_id: &str) -> Result<()> {
    let mut problems = Vec::new();
    let mut opened_gguf_sets = std::collections::HashSet::new();
    for file in model.weight_files() {
        let path = snapshot.join(&file.path);
        if file.path.ends_with(".safetensors") {
            if let Err(e) = crate::tensors::summarize_safetensors(&path) {
                discard_cached_file(snapshot, &path);
                problems.push(format!("{}: {e}", file.path));
            }
        } else if file.path.ends_with(".gguf") {
            let entry = pmetal_gguf::first_shard_path(&path).unwrap_or_else(|| path.clone());
            if !opened_gguf_sets.insert(entry.clone()) {
                continue;
            }
            if let Err(e) = pmetal_gguf::GgufModel::open(&entry) {
                discard_cached_file(snapshot, &path);
                problems.push(format!("{}: {e}", file.path));
            }
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(PMetalError::Hub(format!(
            "downloaded {model_id} but weight header verification failed: {}",
            problems.into_iter().take(10).collect::<Vec<_>>().join("; ")
        )))
    }
}

/// Download an ACE-Music multi-component bundle, fetching only the requested LM
/// variant (`lm-mlx-4bit`, `lm-mlx-8bit`, `lm`), `dit`, `decoder`, and
/// optionally `drafter`.
pub async fn download_ace_music_model(
    model_id: &str,
    preferred_lm_dir: Option<&str>,
    include_drafter: bool,
    options: &DownloadOptions,
) -> Result<PathBuf> {
    crate::repo::validate_repo_id(model_id)?;
    if let Some(dir) = preferred_lm_dir
        && !crate::select::is_safe_relative_path(dir)
    {
        return Err(PMetalError::InvalidArgument(format!(
            "unsafe ACE-Music LM directory {dir:?}"
        )));
    }
    let cache_root = options.hub.resolved_cache_dir();
    let revision = options.revision.as_deref();

    let has_components = |snap: &Path| {
        let has_dit = snap.join("dit").join("weights.safetensors").is_file();
        let has_decoder = snap.join("decoder").join("weights.safetensors").is_file();
        let has_drafter =
            !include_drafter || snap.join("drafter").join("model.safetensors").is_file();
        let has_lm = match preferred_lm_dir {
            Some(dir) => snap.join(dir).join("model.safetensors").is_file(),
            None => ["lm-mlx-4bit", "lm-mlx-8bit", "lm"]
                .iter()
                .any(|dir| snap.join(dir).join("model.safetensors").is_file()),
        };
        has_dit && has_decoder && has_drafter && has_lm
    };

    if options.cache_may_answer()
        && let Some(path) = find_cached_model_in(&cache_root, model_id, revision)
        && has_components(&path)
    {
        return Ok(path);
    }

    if options.hub.is_offline() {
        return find_cached_model_in(&cache_root, model_id, revision)
            .filter(|p| has_components(p))
            .ok_or_else(|| {
                PMetalError::Hub(format!(
                    "{model_id} (with requested ACE-Music components) is not in the local cache ({}) \
                     and offline mode is on",
                    cache_root.display()
                ))
            });
    }

    let repo = RepoHandle::model(&options.hub, model_id)?;
    let commit = repo
        .resolve_commit(revision)
        .await
        .map_err(|e| repo.error(&e))?;
    let (files, git_oids) = repo
        .list_files_with_oids(&commit)
        .await
        .map_err(|e| e.error)?;
    let model = crate::select::plan_ace_music_model(&files, preferred_lm_dir, include_drafter)?;
    for f in &model.files {
        if !crate::select::is_safe_relative_path(&f.path) {
            return Err(PMetalError::Hub(format!(
                "refusing unsafe ACE-Music file path {:?}",
                f.path
            )));
        }
    }

    let progress = options
        .progress
        .clone()
        .map(|cb| Progress::new(CallbackHandler::new(cb)));
    let paths: Vec<String> = model.files.iter().map(|f| f.path.clone()).collect();
    let (snapshot, in_progress) = repo
        .download_snapshot(&commit, &paths, options.max_workers, progress)
        .await?;
    check_downloaded_async(&snapshot, &model.files, Some(&git_oids), options.verify).await?;
    verify_nested_weight_headers(&snapshot, &model, model_id)?;
    let ref_name = match revision {
        Some(r) if is_commit_sha(r) => None,
        Some(r) => Some(r),
        None => Some("main"),
    };
    if let Some(name) = ref_name
        && let Err(e) = write_ref(&cache_root, &repo.folder(), name, &commit)
    {
        tracing::warn!("Could not record {name} for {model_id}: {e}");
    }
    in_progress.finish();
    Ok(snapshot)
}

/// Work out what a download of `model_id` would fetch, without fetching it:
/// the resolved commit, the files and their total size. Contacts the Hub (the
/// listing and the weight indexes, a few kilobytes).
pub async fn plan_model_download(
    model_id: &str,
    options: &DownloadOptions,
) -> Result<DownloadPlan> {
    if options.hub.is_offline() {
        return Err(PMetalError::Hub(
            "cannot plan a download in offline mode: the file listing comes from the Hub".into(),
        ));
    }
    let repo = RepoHandle::model(&options.hub, model_id)?;
    plan_for(&repo, options).await.map_err(|e| match e {
        PlanError::Unreachable(e) | PlanError::Failed(e) => e,
    })
}

enum PlanError {
    /// The Hub could not be reached or is overloaded.
    Unreachable(PMetalError),
    /// The Hub answered and the answer is a failure (no such repository, no
    /// access, no usable weights).
    Failed(PMetalError),
}

async fn plan_for(
    repo: &RepoHandle,
    options: &DownloadOptions,
) -> std::result::Result<DownloadPlan, PlanError> {
    plan_for_with_oids(repo, options)
        .await
        .map(|(plan, _)| plan)
}

async fn plan_for_with_oids(
    repo: &RepoHandle,
    options: &DownloadOptions,
) -> std::result::Result<(DownloadPlan, std::collections::HashMap<String, String>), PlanError> {
    let classify = |e: hf_hub::HFError| {
        if is_network_unavailable(&e) {
            PlanError::Unreachable(repo.error(&e))
        } else {
            PlanError::Failed(repo.error(&e))
        }
    };
    let commit = repo
        .resolve_commit(options.revision.as_deref())
        .await
        .map_err(classify)?;
    let (files, git_oids) = repo.list_files_with_oids(&commit).await.map_err(|e| {
        if e.unreachable {
            PlanError::Unreachable(e.error)
        } else {
            PlanError::Failed(e.error)
        }
    })?;

    // Which shards belong to the model is written in the weight indexes.
    let mut indexes = std::collections::HashMap::new();
    for path in index_files_to_read(&files, options.weights) {
        let bytes = repo
            .read_file(&commit, &path, MAX_INDEX_BYTES)
            .await
            .map_err(PlanError::Failed)?;
        let shards = shards_in_index(&bytes)
            .map_err(|e| PlanError::Failed(PMetalError::Hub(format!("{path}: {e}"))))?;
        indexes.insert(path, shards);
    }
    let model = plan_model(
        &files,
        &indexes,
        options.weights,
        options.gguf_quant.as_deref(),
    )
    .map_err(|e| PlanError::Failed(PMetalError::Hub(format!("{}: {e}", repo.id))))?;
    Ok((
        DownloadPlan {
            repo_id: repo.id.clone(),
            commit,
            model,
        },
        git_oids,
    ))
}

fn cached_or_offline_error(
    cache_root: &Path,
    model_id: &str,
    revision: Option<&str>,
    options: &DownloadOptions,
) -> Result<PathBuf> {
    // Offline, the cache must hold the weights asked for: a quantization or
    // format named explicitly is checked against what the snapshot contains.
    let found = find_cached_model_in(cache_root, model_id, revision).filter(|snap| {
        let report = verify_model_dir(snap);
        let format_ok = match (options.weights, report.format) {
            (WeightFormat::Auto, _) => true,
            (wanted, got) => got == Some(wanted),
        };
        let quant_ok = options.gguf_quant.as_deref().is_none_or(|q| {
            report.weight_files.iter().any(|f| {
                f.file_name()
                    .and_then(|n| n.to_str())
                    .and_then(crate::select::gguf_quant_label)
                    .is_some_and(|label| label.eq_ignore_ascii_case(q.trim()))
            })
        });
        format_ok && quant_ok
    });
    found.ok_or_else(|| {
        PMetalError::Hub(format!(
            "{model_id}{} is not in the local cache ({}) and offline mode is on: download it \
             once with network access",
            revision.map(|r| format!("@{r}")).unwrap_or_default(),
            cache_root.display()
        ))
    })
}

/// Check every planned file arrived with the size (and, if asked, the hash)
/// the Hub listed, running disk reads and digest calculations on a blocking
/// thread so Tokio worker threads never stall.
pub(crate) async fn check_downloaded_async(
    snapshot: &Path,
    planned: &[RepoFile],
    git_oids: Option<&std::collections::HashMap<String, String>>,
    verify: Verification,
) -> Result<()> {
    if verify == Verification::None {
        return Ok(());
    }
    let snapshot = snapshot.to_path_buf();
    let planned = planned.to_vec();
    let git_oids = git_oids.cloned();
    tokio::task::spawn_blocking(move || {
        check_downloaded_with_oids(&snapshot, &planned, git_oids.as_ref(), verify)
    })
    .await
    .map_err(|e| PMetalError::Hub(format!("download verification was interrupted: {e}")))?
}

/// Check every planned file arrived with the size (and, if asked, the hash)
/// the Hub listed.
#[cfg(test)]
pub(crate) fn check_downloaded(
    snapshot: &Path,
    planned: &[RepoFile],
    verify: Verification,
) -> Result<()> {
    check_downloaded_with_oids(snapshot, planned, None, verify)
}

fn check_downloaded_with_oids(
    snapshot: &Path,
    planned: &[RepoFile],
    git_oids: Option<&std::collections::HashMap<String, String>>,
    verify: Verification,
) -> Result<()> {
    if verify == Verification::None {
        return Ok(());
    }
    let mut problems = Vec::new();
    for file in planned {
        let path = snapshot.join(&file.path);
        let problem = match std::fs::metadata(&path) {
            Err(_) => Some(format!("{} is missing", file.path)),
            Ok(meta) if meta.len() != file.size => Some(format!(
                "{} is {} bytes, the Hub lists {}",
                file.path,
                meta.len(),
                file.size
            )),
            Ok(meta) => {
                if verify == Verification::Sha256 {
                    if let Some(expected) = &file.sha256 {
                        match sha256_of(&path) {
                            Ok(actual) if actual.eq_ignore_ascii_case(expected) => None,
                            Ok(actual) => Some(format!(
                                "{} has SHA-256 {actual}, the Hub lists {expected}",
                                file.path
                            )),
                            Err(e) => Some(format!("{}: {e}", file.path)),
                        }
                    } else if let Some(expected_oid) = git_oids.and_then(|m| m.get(&file.path)) {
                        match git_blob_oid_of(&path, meta.len()) {
                            Ok(actual) if actual.eq_ignore_ascii_case(expected_oid) => None,
                            Ok(actual) => Some(format!(
                                "{} has git blob OID {actual}, the Hub lists {expected_oid}",
                                file.path
                            )),
                            Err(e) => Some(format!("{}: {e}", file.path)),
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        if let Some(problem) = problem {
            // A file that is not what the Hub listed (a transfer that stored
            // an error page, a bit flipped on disk) must not stay in the cache:
            // later calls would take it for the file and never fetch it again.
            if path.exists() {
                discard_cached_file(snapshot, &path);
            }
            problems.push(problem);
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(PMetalError::Hub(format!(
            "the download is not what the Hub listed: {}",
            problems.into_iter().take(10).collect::<Vec<_>>().join("; ")
        )))
    }
}

fn blob_referenced_by_any_snapshot(snapshots: &Path, blob: &Path) -> bool {
    for entry in walkdir::WalkDir::new(snapshots).follow_links(false) {
        let Ok(entry) = entry else {
            // If any entry cannot be inspected, keep the blob.
            return true;
        };
        if entry.file_type().is_symlink() {
            match entry.path().canonicalize() {
                Ok(target) if target != blob => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                _ => return true,
            }
        }
    }
    false
}

/// Remove a bad file from a cache snapshot: the snapshot's link and, when the
/// link leads into the repository's `blobs/` directory and no sibling snapshot
/// still links to that blob, the blob it points at, so the next download
/// fetches the file again without destroying another snapshot.
fn discard_cached_file(snapshot: &Path, path: &Path) {
    // Follow directory components, but unlink only the snapshot entry itself.
    // An intermediate symlink must never turn cleanup into an external delete.
    let (Ok(root), Some(parent)) = (snapshot.canonicalize(), path.parent()) else {
        return;
    };
    if !parent
        .canonicalize()
        .is_ok_and(|dir| dir.starts_with(&root))
    {
        tracing::warn!(path = %path.display(), "Skipping cleanup outside the snapshot");
        return;
    }
    let blob = path
        .is_symlink()
        .then(|| path.canonicalize().ok())
        .flatten();
    if let Err(error) = std::fs::remove_file(path) {
        tracing::warn!(path = %path.display(), %error, "Could not discard cached file");
        return;
    }
    tracing::warn!(path = %path.display(), "Discarded invalid snapshot entry");

    // Derive the only eligible blob directory from the owning snapshot.
    // A target in another repository may also have a parent named "blobs".
    if let Some(blob) = blob
        && let Some(snapshots) = root.parent()
        && snapshots
            .file_name()
            .is_some_and(|name| name == "snapshots")
        && let Some(repo) = snapshots.parent()
        && blob.parent() == Some(repo.join("blobs").as_path())
        && !blob_referenced_by_any_snapshot(snapshots, &blob)
        && let Err(error) = std::fs::remove_file(&blob)
    {
        tracing::warn!(path = %blob.display(), %error, "Could not discard unreferenced blob");
    }
}

/// Minimal streaming RFC 3174 SHA-1 hasher for git blob OID verification
/// (no extra external crate required).
struct Sha1Hasher {
    state: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha1Hasher {
    fn new() -> Self {
        Self {
            state: [
                0x6745_2301,
                0xefcd_ab89,
                0x98ba_dcfe,
                0x1032_5476,
                0xc3d2_e1f0,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(state: &mut [u32; 5], block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for (i, slot) in w[..16].iter_mut().enumerate() {
            let b = i * 4;
            *slot = u32::from_be_bytes([block[b], block[b + 1], block[b + 2], block[b + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc_u32),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finish_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.state, &self.buf);
        let mut out = String::with_capacity(40);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

/// Git blob SHA-1 OID (`SHA-1("blob <size>\0" || content)`) of a file, as lowercase hex.
pub(crate) fn git_blob_oid_of(path: &Path, size: u64) -> std::io::Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha1Hasher::new();
    let header = format!("blob {size}\0");
    hasher.update(header.as_bytes());
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finish_hex())
}

/// SHA-256 of a file, as lowercase hex.
pub(crate) fn sha256_of(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// A GGUF-only repository has no `config.json`; derive one from the GGUF's
/// metadata so the directory loads like any other model.
fn ensure_gguf_config(snapshot: &Path, plan: &ModelPlan) {
    if snapshot.join("config.json").exists() {
        return;
    }
    let Some(first) = plan.weight_files().next() else {
        return;
    };
    match pmetal_gguf::GgufModel::open(snapshot.join(&first.path)) {
        Ok(model) => match pmetal_gguf::config::write_config_from_gguf(&model, snapshot) {
            Ok(path) => tracing::info!("Generated config.json from GGUF: {}", path.display()),
            Err(e) => tracing::warn!("Could not generate config.json from the GGUF: {e}"),
        },
        Err(e) => tracing::warn!("Could not read GGUF metadata for config generation: {e}"),
    }
}

/// Download a specific file from a model repository.
///
/// # Arguments
/// * `model_id` - Model identifier
/// * `filename` - File to download
/// * `revision` - Optional revision/branch
/// * `token` - Optional authentication token (as SecretString for security)
pub async fn download_file(
    model_id: &str,
    filename: &str,
    revision: Option<&str>,
    token: Option<&SecretString>,
) -> Result<PathBuf> {
    download_file_with(model_id, filename, &DownloadOptions::new(revision, token)).await
}

/// [`download_file`] with explicit [`DownloadOptions`] (only the connection
/// settings, revision, worker count, verification and progress apply).
/// Offline, the cached copy or an error.
pub async fn download_file_with(
    model_id: &str,
    filename: &str,
    options: &DownloadOptions,
) -> Result<PathBuf> {
    if !crate::select::is_safe_relative_path(filename) {
        return Err(PMetalError::InvalidArgument(format!(
            "unsafe file path {filename:?}"
        )));
    }
    let repo = RepoHandle::model(&options.hub, model_id)?;
    if options.hub.is_offline() {
        return repo
            .download_file(options.revision.as_deref(), filename, true)
            .await
            .map_err(|e| repo.error(&e));
    }
    let commit = repo
        .resolve_commit(options.revision.as_deref())
        .await
        .map_err(|e| repo.error(&e))?;
    let (files, git_oids) = repo
        .list_files_with_oids(&commit)
        .await
        .map_err(|e| e.error)?;
    let Some(planned) = files.into_iter().find(|f| f.path == filename) else {
        return Err(PMetalError::Hub(format!(
            "file '{filename}' was not found in {model_id} at {commit}"
        )));
    };
    let (snapshot, in_progress) = repo
        .download_snapshot_additive(
            &commit,
            &[filename.to_owned()],
            options.max_workers,
            progress_handle(&options.progress),
        )
        .await?;
    check_downloaded_async(&snapshot, &[planned], Some(&git_oids), options.verify).await?;
    let ref_name = match options.revision.as_deref() {
        Some(r) if is_commit_sha(r) => None,
        Some(r) => Some(r),
        None => Some("main"),
    };
    if let Some(name) = ref_name
        && let Err(e) = write_ref(
            &options.hub.resolved_cache_dir(),
            &repo.folder(),
            name,
            &commit,
        )
    {
        tracing::warn!("Could not record {name} for {model_id}: {e}");
    }
    in_progress.finish();
    Ok(snapshot.join(filename))
}

/// Tokenizer and chat template paths relative to a model repository.
/// These paths are also recognized under `tokenizer-compat/`.
/// Only `tokenizer.json` has to exist in either location.
pub const TOKENIZER_FILES: [&str; 6] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_templates/tool_use.jinja",
    "chat_template.json",
];

fn tokenizer_path(path: &str) -> &str {
    path.strip_prefix("tokenizer-compat/").unwrap_or(path)
}

/// Download a model's tokenizer and chat template, and nothing else: the files
/// of [`TOKENIZER_FILES`] the repository has, a few megabytes where the model
/// is gigabytes. The snapshot directory, which a tokenizer loads from but
/// which holds no weights.
///
/// For a tool that measures or formats text against a model (dataset
/// preparation, token counts) without running it. A cached snapshot with a
/// tokenizer in it answers without a request unless a branch is named, as for
/// [`download_model_with`]; offline, the cache answers or the call fails.
pub async fn download_tokenizer_with(model_id: &str, options: &DownloadOptions) -> Result<PathBuf> {
    crate::repo::validate_repo_id(model_id)?;
    let cache_root = options.hub.resolved_cache_dir();
    let revision = options.revision.as_deref();
    let cached = || {
        crate::cache::find_snapshot(
            &cache_root,
            crate::cache::RepoKind::Model,
            model_id,
            revision,
            |snapshot| {
                snapshot.join("tokenizer.json").is_file()
                    || snapshot.join("tokenizer-compat/tokenizer.json").is_file()
            },
        )
    };

    if options.hub.is_offline() {
        return cached().ok_or_else(|| {
            PMetalError::Hub(format!(
                "{model_id} has no cached tokenizer in {} and the Hub is offline",
                cache_root.display()
            ))
        });
    }
    if revision.is_none_or(is_commit_sha) {
        if let Some(path) = cached() {
            return Ok(path);
        }
    }

    let repo = RepoHandle::model(&options.hub, model_id)?;
    // The error, and whether it means the Hub could not be reached.
    let listed = async {
        let commit = repo
            .resolve_commit(revision)
            .await
            .map_err(|e| (repo.error(&e), is_network_unavailable(&e)))?;
        let (files, git_oids) = repo
            .list_files_with_oids(&commit)
            .await
            .map_err(|e| (e.error, e.unreachable))?;
        Ok::<_, (PMetalError, bool)>((commit, files, git_oids))
    }
    .await;
    let (commit, files, git_oids) = match listed {
        Ok(listed) => listed,
        Err((e, true)) => {
            // The Hub cannot be reached: a tokenizer already cached beats failing.
            return cached().ok_or(e);
        }
        Err((e, false)) => return Err(e),
    };
    let wanted: Vec<RepoFile> = files
        .into_iter()
        .filter(|f| TOKENIZER_FILES.contains(&tokenizer_path(&f.path)))
        .collect();
    if !wanted
        .iter()
        .any(|f| tokenizer_path(&f.path) == "tokenizer.json")
    {
        return Err(PMetalError::Hub(format!(
            "{model_id} has no tokenizer.json"
        )));
    }
    let paths: Vec<String> = wanted.iter().map(|f| f.path.clone()).collect();
    let (snapshot, in_progress) = repo
        .download_snapshot(
            &commit,
            &paths,
            options.max_workers,
            progress_handle(&options.progress),
        )
        .await?;
    check_downloaded_async(&snapshot, &wanted, Some(&git_oids), options.verify).await?;
    let ref_name = match revision {
        Some(r) if is_commit_sha(r) => None,
        Some(r) => Some(r),
        None => Some("main"),
    };
    if let Some(name) = ref_name {
        if let Err(e) = write_ref(&cache_root, &repo.folder(), name, &commit) {
            tracing::warn!("Could not record {name} for {model_id}: {e}");
        }
    }
    in_progress.finish();
    Ok(snapshot)
}

/// Download all safetensors files for a model.
///
/// Exactly the shards the weight index names (or the single `model.safetensors`),
/// from one commit. The paths are in shard-name order.
///
/// # Arguments
/// * `model_id` - Model identifier
/// * `revision` - Optional revision/branch
/// * `token` - Optional authentication token (as SecretString for security)
pub async fn download_safetensors(
    model_id: &str,
    revision: Option<&str>,
    token: Option<&SecretString>,
) -> Result<Vec<PathBuf>> {
    let options = DownloadOptions {
        weights: WeightFormat::Safetensors,
        ..DownloadOptions::new(revision, token)
    };
    let dir = download_model_with(model_id, &options).await?;
    let report = verify_model_dir(&dir);
    if report.weight_files.is_empty() {
        return Err(PMetalError::Hub(format!(
            "No safetensors weights found for {model_id}"
        )));
    }
    Ok(report.weight_files)
}

/// Shared by the dataset downloads.
pub(crate) fn progress_handle(callback: &Option<ProgressCallback>) -> Option<Progress> {
    callback
        .clone()
        .map(|cb| Progress::new(CallbackHandler::new(cb)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot_with(files: &[(&str, &[u8])]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, bytes) in files {
            let path = dir.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }
        dir
    }

    fn listed(path: &str, size: u64, sha256: Option<&str>) -> RepoFile {
        RepoFile {
            path: path.into(),
            size,
            sha256: sha256.map(str::to_owned),
        }
    }

    fn sha256_of_bytes(bytes: &[u8]) -> String {
        let dir = snapshot_with(&[("x", bytes)]);
        sha256_of(&dir.path().join("x")).unwrap()
    }

    #[test]
    fn files_of_the_listed_size_pass() {
        let dir = snapshot_with(&[("a.bin", b"12345"), ("sub/b.json", b"{}")]);
        let planned = [listed("a.bin", 5, None), listed("sub/b.json", 2, None)];
        check_downloaded(dir.path(), &planned, Verification::Size).unwrap();
    }

    #[test]
    fn a_missing_or_short_file_fails_naming_it() {
        let dir = snapshot_with(&[("a.bin", b"123")]);
        let planned = [listed("a.bin", 5, None), listed("gone.json", 2, None)];
        let err = check_downloaded(dir.path(), &planned, Verification::Size)
            .unwrap_err()
            .to_string();
        assert!(err.contains("a.bin is 3 bytes, the Hub lists 5"), "{err}");
        assert!(err.contains("gone.json is missing"), "{err}");
    }

    #[test]
    fn no_verification_trusts_the_transfer() {
        let dir = snapshot_with(&[]);
        check_downloaded(dir.path(), &[listed("a.bin", 5, None)], Verification::None).unwrap();
    }

    #[test]
    fn hashing_catches_a_flipped_byte_that_size_cannot() {
        let content = b"the weights";
        let digest = sha256_of_bytes(content);
        let good = snapshot_with(&[("w.bin", content)]);
        let planned = [listed("w.bin", content.len() as u64, Some(&digest))];
        check_downloaded(good.path(), &planned, Verification::Sha256).unwrap();

        let corrupt = snapshot_with(&[("w.bin", b"the weighTs")]);
        check_downloaded(corrupt.path(), &planned, Verification::Size).unwrap();
        let err = check_downloaded(corrupt.path(), &planned, Verification::Sha256)
            .unwrap_err()
            .to_string();
        assert!(err.contains("SHA-256"), "{err}");
    }

    #[test]
    fn sha256_matches_the_known_digest() {
        assert_eq!(
            sha256_of_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn the_cache_answers_only_for_requests_it_can_satisfy() {
        let plain = DownloadOptions::default();
        assert!(plain.cache_may_answer());
        let pinned = DownloadOptions {
            revision: Some("a".repeat(40)),
            ..Default::default()
        };
        assert!(pinned.cache_may_answer(), "a commit never changes");
        let branch = DownloadOptions {
            revision: Some("main".into()),
            ..Default::default()
        };
        assert!(!branch.cache_may_answer(), "a branch moves; ask the Hub");
        let quant = DownloadOptions {
            gguf_quant: Some("Q8_0".into()),
            ..Default::default()
        };
        assert!(!quant.cache_may_answer());
        let format = DownloadOptions {
            weights: WeightFormat::Gguf,
            ..Default::default()
        };
        assert!(!format.cache_may_answer());
    }

    #[test]
    fn options_debug_does_not_show_the_token() {
        let options =
            DownloadOptions::new(None, Some(&SecretString::new("hf_secret_value_0123456789")));
        assert!(!format!("{options:?}").contains("hf_secret_value"));
    }

    #[cfg(unix)]
    #[test]
    fn discard_cached_file_keeps_blob_referenced_by_sibling_snapshot() {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("models--o--m");
        let blobs = repo.join("blobs");
        let snap1 = repo.join("snapshots/1111111111111111111111111111111111111111");
        let snap2 = repo.join("snapshots/2222222222222222222222222222222222222222");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap1).unwrap();
        std::fs::create_dir_all(&snap2).unwrap();

        let shared_blob = blobs.join("deadbeef");
        std::fs::write(&shared_blob, b"shared weights").unwrap();
        let link1 = snap1.join("model.safetensors");
        let link2 = snap2.join("model.safetensors");
        std::os::unix::fs::symlink("../../blobs/deadbeef", &link1).unwrap();
        std::os::unix::fs::symlink("../../blobs/deadbeef", &link2).unwrap();

        // Removing link1 must keep the blob because link2 still references it.
        discard_cached_file(&snap1, &link1);
        assert!(!link1.exists());
        assert!(shared_blob.exists(), "shared blob must not be unlinked");
        assert!(link2.exists() && std::fs::read(&link2).unwrap() == b"shared weights");

        // Removing the last remaining symlink should unlink the blob too.
        discard_cached_file(&snap2, &link2);
        assert!(!link2.exists());
        assert!(!shared_blob.exists(), "unreferenced blob should be removed");
    }

    #[cfg(unix)]
    #[test]
    fn cache_cleanup_is_confined_to_the_owning_repository() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let snapshot = root.path().join("first/snapshots/revision");
        let other = root.path().join("second/blobs");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let external = other.join("weights");
        std::fs::write(&external, b"other model").unwrap();

        let link = snapshot.join("weights");
        symlink(&external, &link).unwrap();
        discard_cached_file(&snapshot, &link);
        assert!(!link.is_symlink());
        assert_eq!(std::fs::read(&external).unwrap(), b"other model");

        let nested = snapshot.join("component");
        symlink(&other, &nested).unwrap();
        discard_cached_file(&snapshot, &nested.join("weights"));
        assert_eq!(std::fs::read(&external).unwrap(), b"other model");
    }

    #[test]
    fn verify_downloaded_weights_checks_nested_safetensors_and_gguf_headers() {
        let dir = snapshot_with(&[
            ("weights/model.safetensors", b"not a valid safetensors file"),
            ("config.json", b"{}"),
        ]);
        let st_file = listed("weights/model.safetensors", 28, None);
        let plan_st = ModelPlan {
            weights: SelectedWeights::Safetensors,
            files: vec![st_file],
        };
        let err = verify_downloaded_weights(dir.path(), &plan_st, "o/m")
            .unwrap_err()
            .to_string();
        assert!(err.contains("weights/model.safetensors"), "{err}");
        assert!(
            !dir.path().join("weights/model.safetensors").exists(),
            "corrupt nested safetensors should be discarded"
        );

        let gguf_dir = snapshot_with(&[("gguf/bad.gguf", b"not a gguf header")]);
        let gguf_file = listed("gguf/bad.gguf", 17, None);
        let plan_gguf = ModelPlan {
            weights: SelectedWeights::Gguf {
                quant: "Q4_K_M".into(),
            },
            files: vec![gguf_file],
        };
        let err = verify_downloaded_weights(gguf_dir.path(), &plan_gguf, "o/m")
            .unwrap_err()
            .to_string();
        assert!(err.contains("gguf/bad.gguf"), "{err}");
        assert!(!gguf_dir.path().join("gguf/bad.gguf").exists());
    }

    #[test]
    fn default_verification_is_sha256_and_git_blob_oid_catches_non_lfs_corruption() {
        assert_eq!(Verification::default(), Verification::Sha256);

        // Known git hash-object vectors and multi-block SHA-1 vector.
        let mut h_abc = Sha1Hasher::new();
        h_abc.update(b"abc");
        assert_eq!(
            h_abc.finish_hex(),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        let mut h_long = Sha1Hasher::new();
        h_long.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h_long.finish_hex(),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );

        let content = b"hello\n";
        let dir = snapshot_with(&[("config.json", content)]);
        let expected_oid = "ce013625030ba8dba906f756967f9e9ca394464a";
        assert_eq!(
            git_blob_oid_of(&dir.path().join("config.json"), content.len() as u64).unwrap(),
            expected_oid
        );

        let planned = [listed("config.json", content.len() as u64, None)];
        let oids =
            std::collections::HashMap::from([("config.json".to_owned(), expected_oid.to_owned())]);
        check_downloaded_with_oids(dir.path(), &planned, Some(&oids), Verification::Sha256)
            .unwrap();

        let bad_dir = snapshot_with(&[("config.json", b"Hello\n")]);
        let err =
            check_downloaded_with_oids(bad_dir.path(), &planned, Some(&oids), Verification::Sha256)
                .unwrap_err()
                .to_string();
        assert!(err.contains("git blob OID"), "{err}");
        assert!(!bad_dir.path().join("config.json").exists());
    }

    #[tokio::test]
    async fn download_file_with_rejects_unsafe_relative_path() {
        let err = download_file_with("o/m", "../etc/passwd", &DownloadOptions::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsafe"), "{err}");
    }
}
