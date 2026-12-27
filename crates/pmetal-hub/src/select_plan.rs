//! Pure-`std` repository file selection and download planning rules.
//!
//! This module contains no I/O, JSON parsing, or external crate dependencies so
//! selection rules can be verified and benchmarked standalone.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;

/// A file of a repository at one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RepoFile {
    /// Path relative to the repository root, `/`-separated.
    pub path: String,
    /// Size in bytes.
    pub size: u64,
    /// SHA-256 of the content, for files stored in large-file storage (the
    /// weights); `None` for small files, which the Hub identifies by git id.
    pub sha256: Option<String>,
}

impl RepoFile {
    /// A file with a known size and no content hash.
    pub fn new(path: impl Into<String>, size: u64) -> Self {
        Self {
            path: path.into(),
            size,
            sha256: None,
        }
    }

    #[inline]
    fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }

    #[inline]
    fn dir(&self) -> &str {
        self.path.rsplit_once('/').map_or("", |(d, _)| d)
    }
}

/// Which weight format a download should fetch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WeightFormat {
    /// Safetensors when the repository has them, else GGUF, else PyTorch
    /// pickles.
    #[default]
    Auto,
    /// Safetensors only.
    Safetensors,
    /// One GGUF quantization (see [`DownloadOptions::gguf_quant`]).
    ///
    /// [`DownloadOptions::gguf_quant`]: crate::DownloadOptions::gguf_quant
    Gguf,
    /// PyTorch `pytorch_model*.bin` pickles. After the download they are read
    /// with a restricted unpickler (no code in them runs) and written as
    /// safetensors next to them, which is what loads.
    PyTorch,
}

/// What kind of weights a plan selected.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SelectedWeights {
    /// Safetensors files.
    Safetensors,
    /// One GGUF quantization, possibly split over several files.
    Gguf {
        /// The quantization label, e.g. `Q4_K_M`.
        quant: String,
    },
    /// PyTorch pickles.
    PyTorch,
}

/// The files a model download fetches.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelPlan {
    /// The weight format selected.
    pub weights: SelectedWeights,
    /// Every file to fetch, in path order: weights, indexes, configs,
    /// tokenizers.
    pub files: Vec<RepoFile>,
}

impl ModelPlan {
    /// Total bytes to fetch.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// The weight files of the plan (not indexes or configs), in path order.
    pub fn weight_files(&self) -> impl Iterator<Item = &RepoFile> {
        self.files.iter().filter(|f| is_weight_file(&f.path))
    }
}

/// A GGUF quantization available in a repository.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GgufVariant {
    /// The quantization label, e.g. `Q4_K_M`, `IQ4_XS`, `BF16`.
    pub quant: String,
    /// The file or, for a split model, all its shards in order.
    pub files: Vec<RepoFile>,
}

impl GgufVariant {
    /// Total size in bytes.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// Errors produced by pure-`std` file selection and download planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectPlanError {
    /// No matching weight files were found in the repository.
    NoWeights {
        /// Human-readable reason matching the hub error message.
        message: &'static str,
    },
    /// An index file needed to choose shards was not supplied.
    MissingIndex {
        /// Repository-relative path of the missing index.
        index_path: String,
    },
    /// An index referenced a shard path that escapes the model directory.
    UnsafeShardPath {
        /// The rejected shard path string.
        shard: String,
    },
    /// An index listed a shard missing from the repository listing.
    MissingShard {
        /// Repository-relative path of the index.
        index_path: String,
        /// The missing shard name.
        shard: String,
    },
    /// A requested GGUF quantization was not available.
    MissingGgufQuant {
        /// Upper-cased requested quantization label.
        wanted: String,
        /// Comma-separated available quantization labels.
        available: String,
    },
    /// No requested or default ACE-Music LM component directory exists.
    MissingAceMusicLm {
        /// Explicit directory requested by the caller, if any.
        preferred: Option<String>,
    },
}

impl fmt::Display for SelectPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoWeights { message } => f.write_str(message),
            Self::MissingIndex { index_path } => {
                write!(
                    f,
                    "{index_path} must be read to choose its shards, but was not provided"
                )
            }
            Self::UnsafeShardPath { shard } => {
                write!(
                    f,
                    "weight index names a shard outside the model directory: {shard:?}"
                )
            }
            Self::MissingShard { index_path, shard } => {
                write!(
                    f,
                    "{index_path} lists the shard {shard}, which the repository does not contain"
                )
            }
            Self::MissingGgufQuant { wanted, available } => {
                write!(
                    f,
                    "no {wanted} quantization in this repository; available: {available}"
                )
            }
            Self::MissingAceMusicLm {
                preferred: Some(dir),
            } => write!(f, "ACE-Music repository has no `{dir}` LM component"),
            Self::MissingAceMusicLm { preferred: None } => {
                f.write_str("ACE-Music repository has no supported LM weights directory")
            }
        }
    }
}

impl std::error::Error for SelectPlanError {}

/// Files never worth fetching for running a model: other frameworks' weights,
/// archives, media, notebooks.
const SKIP_EXTENSIONS: &[&str] = &[
    ".onnx",
    ".onnx_data",
    ".ot",
    ".msgpack",
    ".h5",
    ".keras",
    ".pb",
    ".tflite",
    ".mlmodel",
    ".ckpt",
    ".npz",
    ".npy",
    ".pkl",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".7z",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".mp4",
    ".mov",
    ".wav",
    ".mp3",
    ".flac",
    ".pdf",
    ".ipynb",
];

/// Directories that hold alternative exports or checkpoints of the same model.
const SKIP_DIRS: &[&str] = &["onnx", "original", "openvino", "coreml", "assets"];

/// Anything else bigger than this is not a config or a tokenizer.
const MAX_AUX_BYTES: u64 = 512 * 1024 * 1024;

const STACK_PICK_CAP: usize = 64;
const STACK_DIR_CAP: usize = 8;
const STACK_GGUF_CAP: usize = 32;

/// Small stack-backed pick list matching `BTreeMap` semantics (weight picks
/// overwrite last-wins; aux picks insert first-wins) with zero heap allocation
/// for typical repository listings.
#[allow(clippy::large_enum_variant)]
enum PickList {
    Stack {
        buf: [(bool, usize); STACK_PICK_CAP],
        len: usize,
    },
    Heap(Vec<(bool, usize)>),
}

impl PickList {
    #[inline]
    fn new() -> Self {
        Self::Stack {
            buf: [(false, 0); STACK_PICK_CAP],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, is_aux: bool, idx: usize) {
        match self {
            Self::Stack { buf, len } if *len < STACK_PICK_CAP => {
                buf[*len] = (is_aux, idx);
                *len += 1;
            }
            Self::Stack { buf, len } => {
                let mut v = Vec::with_capacity(*len * 2);
                v.extend_from_slice(&buf[..*len]);
                v.push((is_aux, idx));
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push((is_aux, idx)),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [(bool, usize)] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    fn finalize(mut self, files: &[RepoFile]) -> Vec<RepoFile> {
        let slice = self.as_mut_slice();
        slice.sort_unstable_by(|&(aux_a, idx_a), &(aux_b, idx_b)| {
            files[idx_a]
                .path
                .cmp(&files[idx_b].path)
                .then_with(|| aux_a.cmp(&aux_b))
                .then_with(|| {
                    if aux_a {
                        idx_a.cmp(&idx_b)
                    } else {
                        idx_b.cmp(&idx_a)
                    }
                })
        });
        let mut unique = 0usize;
        let mut prev: Option<&str> = None;
        for &(_, idx) in slice.iter() {
            let p = files[idx].path.as_str();
            if prev != Some(p) {
                unique += 1;
                prev = Some(p);
            }
        }
        let mut out = Vec::with_capacity(unique);
        let mut prev: Option<&str> = None;
        for &(_, idx) in slice.iter() {
            let p = files[idx].path.as_str();
            if prev != Some(p) {
                out.push(files[idx].clone());
                prev = Some(p);
            }
        }
        out
    }
}

/// Whether `path` is a file path a repository (or an index file) may name:
/// relative, `/`-separated, no empty, `.` or `..` component, no backslash or
/// NUL. Anything else could point out of the directory it is joined onto.
pub fn is_safe_relative_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains(['\\', '\0'])
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Whether `path` is a weight file in some format.
pub(crate) fn is_weight_file(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.ends_with(".safetensors")
        || name.ends_with(".gguf")
        || is_pytorch_weight(name)
        || name.ends_with(".pth")
        || name.ends_with(".pt")
}

/// `pytorch_model.bin`, `pytorch_model-00001-of-00003.bin`, `adapter_model.bin`,
/// `model.bin`: the pickled state dicts, not training state like `optimizer.bin`.
#[inline]
fn is_pytorch_weight(name: &str) -> bool {
    name.ends_with(".bin")
        && (name.starts_with("pytorch_model")
            || name.starts_with("adapter_model")
            || name == "model.bin")
}

#[inline]
fn ends_with_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    hb.len() >= nb.len() && hb[hb.len() - nb.len()..].eq_ignore_ascii_case(nb)
}

#[inline]
fn has_dir_prefix(path: &str, dir: &str) -> bool {
    path.strip_prefix(dir).is_some_and(|r| r.starts_with('/'))
}

#[inline]
fn path_matches_dir_shard(path: &str, dir: &str, shard: &str) -> bool {
    if dir.is_empty() {
        path == shard
    } else {
        path.strip_prefix(dir)
            .and_then(|r| r.strip_prefix('/'))
            .is_some_and(|r| r == shard)
    }
}

/// Whether a file that is not weights should come along (configs, tokenizers,
/// the README).
fn wanted_aux(file: &RepoFile) -> bool {
    let name = file.name();
    if name.starts_with('.') {
        return false;
    }
    if is_weight_file(&file.path) || name.ends_with(".bin") {
        // Weights are chosen by the format rules; stray `.bin` files are
        // training state.
        return false;
    }
    if file.dir().split('/').any(|d| SKIP_DIRS.contains(&d)) {
        return false;
    }
    if SKIP_EXTENSIONS
        .iter()
        .any(|ext| ends_with_ignore_ascii_case(name, ext))
    {
        return false;
    }
    file.size <= MAX_AUX_BYTES
}

struct RepoSummary {
    has_safetensors: bool,
    has_pytorch: bool,
    has_model_index: bool,
    has_top_safetensors: bool,
    has_component_safetensors: bool,
    has_gguf_candidate: bool,
}

impl RepoSummary {
    fn scan(files: &[RepoFile]) -> Self {
        let mut s = Self {
            has_safetensors: false,
            has_pytorch: false,
            has_model_index: false,
            has_top_safetensors: false,
            has_component_safetensors: false,
            has_gguf_candidate: false,
        };
        for f in files {
            let name = f.name();
            if name.ends_with(".safetensors") {
                s.has_safetensors = true;
                if f.path.contains('/') {
                    s.has_component_safetensors = true;
                } else {
                    s.has_top_safetensors = true;
                }
            } else if name.ends_with(".gguf") {
                if !is_gguf_auxiliary(name) {
                    s.has_gguf_candidate = true;
                }
            } else if is_pytorch_weight(name) {
                s.has_pytorch = true;
            } else if f.path == "model_index.json" {
                s.has_model_index = true;
            }
        }
        s
    }

    #[inline]
    fn could_be_hybrid(&self) -> bool {
        self.has_model_index
            && self.has_component_safetensors
            && !self.has_top_safetensors
            && self.has_gguf_candidate
    }
}

/// Fast zero-alloc check (for single-file or small split GGUF repos) for
/// whether `files` contains at least one complete GGUF quantization.
fn has_complete_gguf(files: &[RepoFile]) -> bool {
    let mut stack = [("", "", 0u32, 0u32); STACK_GGUF_CAP];
    let mut stack_len = 0usize;
    let mut heap: Option<Vec<(&str, &str, u32, u32)>> = None;

    for file in files {
        let name = file.name();
        let Some(stem) = name.strip_suffix(".gguf") else {
            continue;
        };
        if is_gguf_auxiliary(name) {
            continue;
        }
        match shard_parts(stem) {
            None => return true,
            Some((base, no, count)) => {
                if count == 1 && no == 1 {
                    return true;
                }
                let item = (file.dir(), base, no, count);
                if let Some(v) = &mut heap {
                    v.push(item);
                } else if stack_len < STACK_GGUF_CAP {
                    stack[stack_len] = item;
                    stack_len += 1;
                } else {
                    let mut v = Vec::with_capacity(STACK_GGUF_CAP * 2);
                    v.extend_from_slice(&stack);
                    v.push(item);
                    heap = Some(v);
                }
            }
        }
    }
    let slice = match &mut heap {
        Some(v) => v.as_mut_slice(),
        None => &mut stack[..stack_len],
    };
    if slice.is_empty() {
        return false;
    }
    slice.sort_unstable_by_key(|&(dir, base, no, _)| (dir, base, no));
    let mut i = 0;
    while i < slice.len() {
        let (dir, base, _, count) = slice[i];
        let mut j = i + 1;
        while j < slice.len() && slice[j].0 == dir && slice[j].1 == base {
            j += 1;
        }
        let group = &slice[i..j];
        if group.len() as u32 == count
            && group
                .iter()
                .enumerate()
                .all(|(k, &(_, _, no, c))| no == k as u32 + 1 && c == count)
        {
            return true;
        }
        i = j;
    }
    false
}

/// The paths of the index files that decide which shards of `files` to fetch:
/// the ones the plan must read before it can be completed.
pub fn index_files_to_read(files: &[RepoFile], format: WeightFormat) -> Vec<String> {
    let summary = RepoSummary::scan(files);
    let suffix = match format {
        WeightFormat::Safetensors => Some(".safetensors.index.json"),
        WeightFormat::PyTorch => Some(".bin.index.json"),
        WeightFormat::Gguf => {
            if summary.could_be_hybrid() && has_complete_gguf(files) {
                Some(".safetensors.index.json")
            } else {
                None
            }
        }
        WeightFormat::Auto => {
            if summary.has_safetensors {
                Some(".safetensors.index.json")
            } else if summary.has_gguf_candidate && has_complete_gguf(files) {
                None
            } else {
                Some(".bin.index.json")
            }
        }
    };
    let Some(suffix) = suffix else {
        return Vec::new();
    };
    let count = files.iter().filter(|f| f.name().ends_with(suffix)).count();
    let mut out = Vec::with_capacity(count);
    for f in files {
        if f.name().ends_with(suffix) {
            out.push(f.path.clone());
        }
    }
    out
}

/// Choose the files of a model download.
///
/// `files` is the repository listing; `indexes` maps the path of each
/// `*.index.json` returned by [`index_files_to_read`] to the shard names it
/// lists. `gguf_quant` picks a GGUF quantization by label (case-insensitive);
/// `None` picks the best general-purpose one.
pub fn plan_model(
    files: &[RepoFile],
    indexes: &HashMap<String, Vec<String>>,
    format: WeightFormat,
    gguf_quant: Option<&str>,
) -> std::result::Result<ModelPlan, SelectPlanError> {
    let summary = RepoSummary::scan(files);
    let mut hybrid_diffusers_gguf = false;

    let chosen = match format {
        WeightFormat::Safetensors => WeightFormat::Safetensors,
        WeightFormat::Gguf => {
            if summary.could_be_hybrid() && has_complete_gguf(files) {
                hybrid_diffusers_gguf = true;
            }
            WeightFormat::Gguf
        }
        WeightFormat::PyTorch => WeightFormat::PyTorch,
        WeightFormat::Auto => {
            if summary.could_be_hybrid() && has_complete_gguf(files) {
                hybrid_diffusers_gguf = true;
                WeightFormat::Gguf
            } else if summary.has_safetensors {
                WeightFormat::Safetensors
            } else if summary.has_gguf_candidate && has_complete_gguf(files) {
                WeightFormat::Gguf
            } else if summary.has_pytorch {
                WeightFormat::PyTorch
            } else {
                return Err(SelectPlanError::NoWeights {
                    message: "this repository has no model weights (no .safetensors, .gguf or pytorch_model*.bin)",
                });
            }
        }
    };

    if chosen == WeightFormat::Safetensors && is_ace_music_repo(files) {
        return plan_ace_music_model(files, None, true);
    }

    let mut picks = PickList::new();

    let weights = match chosen {
        WeightFormat::Safetensors => {
            if !summary.has_safetensors {
                return Err(SelectPlanError::NoWeights {
                    message: "this repository has no .safetensors files",
                });
            }
            select_sharded(
                files,
                indexes,
                ".safetensors.index.json",
                |n| n.ends_with(".safetensors"),
                &mut picks,
            )?;
            SelectedWeights::Safetensors
        }
        WeightFormat::PyTorch => {
            if !summary.has_pytorch {
                return Err(SelectPlanError::NoWeights {
                    message: "this repository has no pytorch_model*.bin files",
                });
            }
            select_sharded(
                files,
                indexes,
                ".bin.index.json",
                is_pytorch_weight,
                &mut picks,
            )?;
            SelectedWeights::PyTorch
        }
        WeightFormat::Gguf => {
            if hybrid_diffusers_gguf {
                select_sharded(
                    files,
                    indexes,
                    ".safetensors.index.json",
                    |n| n.ends_with(".safetensors"),
                    &mut picks,
                )?;
            }
            let quant = pick_gguf_into(files, gguf_quant, &mut picks)?;
            SelectedWeights::Gguf { quant }
        }
        WeightFormat::Auto => unreachable!("resolved above"),
    };

    for (idx, file) in files.iter().enumerate() {
        if wanted_aux(file) {
            picks.push(true, idx);
        }
    }
    Ok(ModelPlan {
        weights,
        files: picks.finalize(files),
    })
}

/// Add the weight files of one sharded format to `picks`: with an index in
/// a directory, exactly the shards it names (a repository can hold a second
/// copy of the weights in another layout next to them); without one, every
/// weight file of the directory.
fn select_sharded(
    files: &[RepoFile],
    indexes: &HashMap<String, Vec<String>>,
    index_suffix: &str,
    is_shard: impl Fn(&str) -> bool,
    picks: &mut PickList,
) -> std::result::Result<(), SelectPlanError> {
    let mut dir_stack = [""; STACK_DIR_CAP];
    let mut dir_stack_len = 0usize;
    let mut dir_heap: Option<Vec<&str>> = None;
    let mut by_path: Option<Vec<(&str, usize)>> = None;
    let use_linear = files.len() <= STACK_PICK_CAP;

    for (idx, file) in files.iter().enumerate() {
        if !file.name().ends_with(index_suffix) {
            continue;
        }
        let Some(shards) = indexes.get(&file.path) else {
            return Err(SelectPlanError::MissingIndex {
                index_path: file.path.clone(),
            });
        };
        let dir = file.dir();
        let has_dir = match &dir_heap {
            Some(v) => v.contains(&dir),
            None => dir_stack[..dir_stack_len].contains(&dir),
        };
        if !has_dir {
            if let Some(v) = &mut dir_heap {
                v.push(dir);
            } else if dir_stack_len < STACK_DIR_CAP {
                dir_stack[dir_stack_len] = dir;
                dir_stack_len += 1;
            } else {
                let mut v = Vec::with_capacity(STACK_DIR_CAP * 2);
                v.extend_from_slice(&dir_stack);
                v.push(dir);
                dir_heap = Some(v);
            }
        }
        picks.push(false, idx);

        let lookup = if use_linear {
            None
        } else {
            Some(by_path.get_or_insert_with(|| {
                let mut v = Vec::with_capacity(files.len());
                for (i, f) in files.iter().enumerate() {
                    v.push((f.path.as_str(), i));
                }
                v.sort_unstable_by_key(|&(p, _)| p);
                v
            }))
        };
        for shard in shards {
            if !is_safe_relative_path(shard) {
                return Err(SelectPlanError::UnsafeShardPath {
                    shard: shard.clone(),
                });
            }
            let found_idx = if let Some(lookup) = &lookup {
                if dir.is_empty() {
                    lookup
                        .binary_search_by_key(&shard.as_str(), |&(p, _)| p)
                        .ok()
                        .map(|pos| lookup[pos].1)
                } else {
                    lookup
                        .binary_search_by(|&(p, _)| cmp_path_dir_shard(p, dir, shard.as_str()))
                        .ok()
                        .map(|pos| lookup[pos].1)
                }
            } else {
                files
                    .iter()
                    .position(|f| path_matches_dir_shard(&f.path, dir, shard))
            };
            let found_idx = found_idx.ok_or_else(|| SelectPlanError::MissingShard {
                index_path: file.path.clone(),
                shard: shard.clone(),
            })?;
            picks.push(false, found_idx);
        }
    }
    let indexed_dirs = match &dir_heap {
        Some(v) => v.as_slice(),
        None => &dir_stack[..dir_stack_len],
    };
    for (idx, file) in files.iter().enumerate() {
        if is_shard(file.name()) && !indexed_dirs.contains(&file.dir()) {
            picks.push(false, idx);
        }
    }
    Ok(())
}

#[inline]
fn cmp_path_dir_shard(path: &str, dir: &str, shard: &str) -> Ordering {
    let pb = path.as_bytes();
    let db = dir.as_bytes();
    let sb = shard.as_bytes();
    let dlen = db.len();
    let prefix_cmp = pb[..pb.len().min(dlen)].cmp(db);
    if prefix_cmp != Ordering::Equal {
        return prefix_cmp;
    }
    if pb.len() <= dlen {
        return Ordering::Less;
    }
    let sep_cmp = pb[dlen].cmp(&b'/');
    if sep_cmp != Ordering::Equal {
        return sep_cmp;
    }
    pb[dlen + 1..].cmp(sb)
}

/// Split `stem` of `name-00001-of-00004` into `(base, number, count)`.
fn shard_parts(stem: &str) -> Option<(&str, u32, u32)> {
    let (head, count) = stem.rsplit_once("-of-")?;
    let (base, no) = head.rsplit_once('-')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    (no.len() == count.len() && digits(no) && digits(count))
        .then(|| Some((base, no.parse().ok()?, count.parse().ok()?)))
        .flatten()
}

/// Borrowed quantization token inside `name`, before upper-casing.
fn gguf_quant_token_slice(name: &str) -> Option<&str> {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    stem.split(['-', '.', ' '])
        .rev()
        .find(|tok| is_quant_token_ci(tok))
}

/// The quantization label in a GGUF file or directory name, upper-cased:
/// `Qwen3-0.6B-Q4_K_M` is `Q4_K_M`, `UD-Q4_K_XL` is `Q4_K_XL`, `…-BF16` is `BF16`.
pub fn gguf_quant_label(name: &str) -> Option<String> {
    gguf_quant_token_slice(name).map(str::to_ascii_uppercase)
}

#[inline]
fn is_quant_token_ci(tok: &str) -> bool {
    if tok.eq_ignore_ascii_case("F32")
        || tok.eq_ignore_ascii_case("F16")
        || tok.eq_ignore_ascii_case("BF16")
        || tok.eq_ignore_ascii_case("MXFP4")
        || tok.eq_ignore_ascii_case("NVFP4")
    {
        return true;
    }
    let bytes = tok.as_bytes();
    let rest = if bytes.len() > 2
        && (bytes[..2].eq_ignore_ascii_case(b"IQ") || bytes[..2].eq_ignore_ascii_case(b"TQ"))
    {
        &bytes[2..]
    } else if bytes.len() > 1 && bytes[0].eq_ignore_ascii_case(&b'Q') {
        &bytes[1..]
    } else {
        return false;
    };
    rest[0].is_ascii_digit()
        && rest
            .iter()
            .all(|&b| b.is_ascii_alphabetic() || b.is_ascii_digit() || b == b'_')
}

/// Whether a GGUF file is a multimodal projector or an importance matrix, not
/// the language model.
#[inline]
fn is_gguf_auxiliary(name: &str) -> bool {
    let nb = name.as_bytes();
    if nb.len() >= 6 && nb[..6].eq_ignore_ascii_case(b"mmproj") {
        return true;
    }
    nb.len() >= 7 && nb.windows(7).any(|w| w.eq_ignore_ascii_case(b"imatrix"))
}

#[derive(Clone, Copy)]
struct GgufGroup<'a> {
    quant_src: &'a str,
    total_bytes: u64,
    start: usize,
    len: usize,
}

type GgufShard<'a> = (&'a str, &'a str, u32, u32, usize);

fn with_gguf_groups<'a, R>(
    files: &'a [RepoFile],
    f: impl FnOnce(&[GgufShard<'a>], &[GgufGroup<'a>]) -> R,
) -> R {
    let mut shard_stack = [("", "", 0u32, 0u32, 0usize); STACK_GGUF_CAP];
    let mut shard_stack_len = 0usize;
    let mut shard_heap: Option<Vec<GgufShard<'a>>> = None;

    for (idx, file) in files.iter().enumerate() {
        let name = file.name();
        let Some(stem) = name.strip_suffix(".gguf") else {
            continue;
        };
        if is_gguf_auxiliary(name) {
            continue;
        }
        let (base, no, count) = shard_parts(stem).unwrap_or((stem, 1, 1));
        let item = (file.dir(), base, no, count, idx);
        if let Some(v) = &mut shard_heap {
            v.push(item);
        } else if shard_stack_len < STACK_GGUF_CAP {
            shard_stack[shard_stack_len] = item;
            shard_stack_len += 1;
        } else {
            let mut v = Vec::with_capacity(STACK_GGUF_CAP * 2);
            v.extend_from_slice(&shard_stack);
            v.push(item);
            shard_heap = Some(v);
        }
    }
    let shards = match &mut shard_heap {
        Some(v) => v.as_mut_slice(),
        None => &mut shard_stack[..shard_stack_len],
    };
    if shards.is_empty() {
        return f(&[], &[]);
    }
    shards.sort_unstable_by_key(|&(dir, base, no, _, _)| (dir, base, no));

    let mut group_stack = [GgufGroup {
        quant_src: "",
        total_bytes: 0,
        start: 0,
        len: 0,
    }; STACK_GGUF_CAP];
    let mut group_stack_len = 0usize;
    let mut group_heap: Option<Vec<GgufGroup<'a>>> = None;

    let mut i = 0;
    while i < shards.len() {
        let (dir, base, _, count, _) = shards[i];
        let mut j = i + 1;
        while j < shards.len() && shards[j].0 == dir && shards[j].1 == base {
            j += 1;
        }
        let slice = &shards[i..j];
        let complete = slice.len() as u32 == count
            && slice
                .iter()
                .enumerate()
                .all(|(k, &(_, _, no, c, _))| no == k as u32 + 1 && c == count);
        if complete {
            let quant_src = gguf_quant_token_slice(base)
                .or_else(|| {
                    dir.rsplit('/')
                        .filter(|s| !s.is_empty() && *s != ".")
                        .find_map(gguf_quant_token_slice)
                })
                .unwrap_or(base);
            let total_bytes: u64 = slice.iter().map(|&(_, _, _, _, idx)| files[idx].size).sum();
            let g = GgufGroup {
                quant_src,
                total_bytes,
                start: i,
                len: j - i,
            };
            if let Some(v) = &mut group_heap {
                v.push(g);
            } else if group_stack_len < STACK_GGUF_CAP {
                group_stack[group_stack_len] = g;
                group_stack_len += 1;
            } else {
                let mut v = Vec::with_capacity(STACK_GGUF_CAP * 2);
                v.extend_from_slice(&group_stack);
                v.push(g);
                group_heap = Some(v);
            }
        }
        i = j;
    }
    let groups = match &mut group_heap {
        Some(v) => v.as_mut_slice(),
        None => &mut group_stack[..group_stack_len],
    };
    groups.sort_unstable_by(|a, b| {
        a.total_bytes
            .cmp(&b.total_bytes)
            .then_with(|| cmp_ascii_upper(a.quant_src, b.quant_src))
    });
    f(shards, groups)
}

#[inline]
fn cmp_ascii_upper(a: &str, b: &str) -> Ordering {
    for (&x, &y) in a.as_bytes().iter().zip(b.as_bytes()) {
        let ord = x.to_ascii_uppercase().cmp(&y.to_ascii_uppercase());
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

/// Every complete GGUF quantization in `files`, smallest first. A split model
/// counts once, with all its shards; a set with a shard missing from the
/// listing is left out (it could not be loaded).
pub fn gguf_variants(files: &[RepoFile]) -> Vec<GgufVariant> {
    with_gguf_groups(files, |shards, groups| {
        if groups.is_empty() {
            return Vec::new();
        }
        let mut variants = Vec::with_capacity(groups.len());
        for g in groups {
            let mut group_files = Vec::with_capacity(g.len);
            for &(_, _, _, _, idx) in &shards[g.start..g.start + g.len] {
                group_files.push(files[idx].clone());
            }
            variants.push(GgufVariant {
                quant: g.quant_src.to_ascii_uppercase(),
                files: group_files,
            });
        }
        variants
    })
}

/// Quantizations in order of preference when the caller names none: the usual
/// quality/size sweet spots first.
const GGUF_PREFERENCE: &[&str] = &[
    "Q4_K_M", "Q5_K_M", "Q4_K_S", "Q5_K_S", "Q6_K", "Q4_K_XL", "Q5_K_XL", "IQ4_XS", "IQ4_NL",
    "Q3_K_M", "Q4_0", "Q8_0", "F16", "BF16",
];

fn pick_gguf_into(
    files: &[RepoFile],
    wanted: Option<&str>,
    picks: &mut PickList,
) -> std::result::Result<String, SelectPlanError> {
    with_gguf_groups(files, |shards, groups| {
        if groups.is_empty() {
            return Err(SelectPlanError::NoWeights {
                message: "this repository has no complete .gguf model",
            });
        }
        let chosen = if let Some(wanted) = wanted {
            let trimmed = wanted.trim();
            match groups
                .iter()
                .find(|g| g.quant_src.eq_ignore_ascii_case(trimmed))
            {
                Some(found) => found,
                None => {
                    let cap: usize = groups.iter().map(|g| g.quant_src.len() + 2).sum();
                    let mut available = String::with_capacity(cap);
                    for (i, g) in groups.iter().enumerate() {
                        if i > 0 {
                            available.push_str(", ");
                        }
                        for b in g.quant_src.bytes() {
                            available.push(b.to_ascii_uppercase() as char);
                        }
                    }
                    return Err(SelectPlanError::MissingGgufQuant {
                        wanted: trimmed.to_ascii_uppercase(),
                        available,
                    });
                }
            }
        } else {
            GGUF_PREFERENCE
                .iter()
                .find_map(|pref| {
                    groups
                        .iter()
                        .find(|g| g.quant_src.eq_ignore_ascii_case(pref))
                })
                .or_else(|| groups.first())
                .ok_or(SelectPlanError::NoWeights {
                    message: "no GGUF model to choose",
                })?
        };
        for &(_, _, _, _, idx) in &shards[chosen.start..chosen.start + chosen.len] {
            picks.push(false, idx);
        }
        Ok(chosen.quant_src.to_ascii_uppercase())
    })
}

/// Preference order for ACE-Music LM component directories on Apple Silicon.
const ACE_MUSIC_LM_PREFERENCE: &[&str] = &["lm-mlx-4bit", "lm-mlx-8bit", "lm"];

/// Whether `files` matches the multi-component ACE-Music-V1-Flash layout
/// (`dit/weights.safetensors`, `decoder/weights.safetensors`, and at least one
/// `lm*/` component directory).
pub fn is_ace_music_repo(files: &[RepoFile]) -> bool {
    let mut has_top_config = false;
    let mut has_dit = false;
    let mut has_decoder = false;
    let mut has_lm = false;
    for f in files {
        let p = f.path.as_str();
        if p == "config.json" {
            has_top_config = true;
        } else if p == "dit/weights.safetensors" {
            has_dit = true;
        } else if p == "decoder/weights.safetensors" {
            has_decoder = true;
        } else if !has_lm
            && f.name().ends_with(".safetensors")
            && p.split('/')
                .next()
                .is_some_and(|top| top == "lm" || top.starts_with("lm-"))
        {
            has_lm = true;
        }
        if has_top_config && has_dit && has_decoder && has_lm {
            return true;
        }
    }
    false
}

fn find_ace_music_lm_dir<'a>(
    files: &[RepoFile],
    preferred: Option<&'a str>,
) -> std::result::Result<&'a str, SelectPlanError> {
    let has_dir = |dir: &str| {
        files
            .iter()
            .any(|f| has_dir_prefix(&f.path, dir) && f.name().ends_with(".safetensors"))
    };
    if let Some(dir) = preferred {
        if has_dir(dir) {
            return Ok(dir);
        }
        return Err(SelectPlanError::MissingAceMusicLm {
            preferred: Some(dir.to_owned()),
        });
    }
    ACE_MUSIC_LM_PREFERENCE
        .iter()
        .copied()
        .find(|dir| has_dir(dir))
        .ok_or(SelectPlanError::MissingAceMusicLm { preferred: None })
}

/// Choose the LM directory in an ACE-Music repository, preferring Apple
/// Silicon MLX-quantized weights (`lm-mlx-4bit`, `lm-mlx-8bit`) then `lm`.
pub fn pick_ace_music_lm_dir(
    files: &[RepoFile],
    preferred: Option<&str>,
) -> std::result::Result<String, SelectPlanError> {
    find_ace_music_lm_dir(files, preferred).map(str::to_owned)
}

/// Plan the minimal file set for an ACE-Music bundle: top-level metadata,
/// `dit/`, `decoder/`, optional `drafter/`, and one chosen `lm` component
/// (including its `loop/` weights).
pub fn plan_ace_music_model(
    files: &[RepoFile],
    preferred_lm_dir: Option<&str>,
    include_drafter: bool,
) -> std::result::Result<ModelPlan, SelectPlanError> {
    let lm_dir = find_ace_music_lm_dir(files, preferred_lm_dir)?;
    let mut picks = PickList::new();

    for (idx, file) in files.iter().enumerate() {
        let p = file.path.as_str();
        let top = p.split('/').next().unwrap_or("");
        let in_selected_component = p.starts_with("dit/")
            || p.starts_with("decoder/")
            || (include_drafter && p.starts_with("drafter/"))
            || has_dir_prefix(p, lm_dir)
            || (!p.contains('/') && top != ".gitattributes");

        if !in_selected_component {
            continue;
        }
        if is_weight_file(p) || wanted_aux(file) {
            picks.push(false, idx);
        }
    }

    Ok(ModelPlan {
        weights: SelectedWeights::Safetensors,
        files: picks.finalize(files),
    })
}
