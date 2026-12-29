//! Finding a checkpoint's weight files and reading their tensors.
//!
//! A checkpoint directory holds its weights as safetensors (one file, or shards
//! named by `model.safetensors.index.json`) or, for models only ever published
//! that way, as PyTorch pickles (`pytorch_model.bin`, or shards named by
//! `pytorch_model.bin.index.json`). [`Checkpoint`] resolves which, validates
//! where each shard lives, and reads tensors without caring which it was.
//! Everything above it (quantization unpacking, assignment) sees one
//! `name -> Array` map.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use pmetal_core::safetensors_index::ShardIndex;
use pmetal_core::torch::{TorchArchive, TorchDtype, TorchTensor};
use pmetal_runtime::compat::Array;

use super::LoadError;

/// How a checkpoint's tensors are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileFormat {
    Safetensors,
    PyTorch,
}

/// Where a checkpoint's tensors are.
#[derive(Debug)]
enum Layout {
    /// All of them in one file.
    Single(PathBuf),
    /// Spread over the shards `weight_map` names, relative to the directory.
    Sharded(ShardIndex),
}

/// The weight files of a checkpoint directory.
#[derive(Debug)]
pub(crate) struct Checkpoint {
    dir: PathBuf,
    format: FileFormat,
    layout: Layout,
}

/// The files that name a checkpoint, in the order they are preferred.
///
/// `diffusion_pytorch_model.*` is what `diffusers` names the weights of a
/// pipeline's transformer, UNet and VAE; the text encoders next to them are
/// `model.*`.
const CANDIDATES: [(&str, &str, FileFormat); 4] = [
    (
        "model.safetensors",
        "model.safetensors.index.json",
        FileFormat::Safetensors,
    ),
    (
        "diffusion_pytorch_model.safetensors",
        "diffusion_pytorch_model.safetensors.index.json",
        FileFormat::Safetensors,
    ),
    (
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        FileFormat::PyTorch,
    ),
    (
        "diffusion_pytorch_model.bin",
        "diffusion_pytorch_model.bin.index.json",
        FileFormat::PyTorch,
    ),
];

fn no_weights(dir: &Path) -> LoadError {
    LoadError::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!(
            "No weights found in {}: expected model.safetensors, \
             model.safetensors.index.json, diffusion_pytorch_model.safetensors, \
             diffusion_pytorch_model.safetensors.index.json, pytorch_model.bin or \
             pytorch_model.bin.index.json",
            dir.display()
        ),
    ))
}

/// Header-only metadata for one tensor inside a safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorHeaderMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub nbytes: u64,
}

/// Header-only metadata aggregated across all shards of a checkpoint.
#[derive(Debug, Clone, Default)]
pub(crate) struct CheckpointMetadata {
    pub tensors: HashMap<String, TensorHeaderMeta>,
    pub total_bytes: u64,
}

impl Checkpoint {
    /// Find the weights in `model_dir`: safetensors if there are any, else a
    /// PyTorch checkpoint.
    pub(crate) fn open(model_dir: &Path) -> Result<Self, LoadError> {
        for (single, index, format) in CANDIDATES {
            let single_path = model_dir.join(single);
            if single_path.exists() {
                return Ok(Self {
                    dir: model_dir.to_path_buf(),
                    format,
                    layout: Layout::Single(single_path),
                });
            }
            let index_path = model_dir.join(index);
            if index_path.exists() {
                let index = ShardIndex::read(&index_path)?;
                return Ok(Self {
                    dir: model_dir.to_path_buf(),
                    format,
                    layout: Layout::Sharded(index),
                });
            }
        }
        Err(no_weights(model_dir))
    }

    /// Whether this checkpoint is stored as safetensors (single or sharded).
    pub(crate) fn is_safetensors(&self) -> bool {
        self.format == FileFormat::Safetensors
    }

    /// Read only the safetensors JSON headers (never tensor payloads) across
    /// all shards in the checkpoint.
    pub(crate) fn inspect_metadata(&self) -> Result<CheckpointMetadata, LoadError> {
        if self.format != FileFormat::Safetensors {
            return Err(LoadError::SafeTensors(
                "inspect_metadata only supports safetensors checkpoints".to_string(),
            ));
        }
        let mut meta = CheckpointMetadata::default();
        let shard_paths: Vec<PathBuf> = match &self.layout {
            Layout::Single(path) => vec![path.clone()],
            Layout::Sharded(index) => {
                let mut shards: Vec<&String> = index.weight_map.values().collect();
                shards.sort_unstable();
                shards.dedup();
                shards
                    .into_iter()
                    .map(|shard| validate_shard_path(&self.dir, shard))
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        for path in shard_paths {
            read_safetensors_header(&path, &mut meta)?;
        }
        Ok(meta)
    }

    /// Stream tensors one shard at a time in sorted shard order.
    ///
    /// Each shard is filtered by `keep`, materialized in bounded batches (for
    /// safetensors), handed to `on_shard`, and dropped before the next shard is
    /// read so peak memory stays bounded by roughly one shard plus live state.
    pub(crate) fn for_each_shard(
        &self,
        mut keep: impl FnMut(&str) -> bool,
        mut on_shard: impl FnMut(HashMap<String, Array>) -> Result<(), LoadError>,
    ) -> Result<(), LoadError> {
        match &self.layout {
            Layout::Single(path) => {
                let filtered = read_file(path, self.format, keep)?;
                if self.format == FileFormat::Safetensors {
                    eval_loaded_safetensors(filtered.values())?;
                }
                on_shard(filtered)
            }
            Layout::Sharded(index) => {
                let wanted: HashSet<&str> = index
                    .weight_map
                    .keys()
                    .map(String::as_str)
                    .filter(|key| keep(key))
                    .collect();
                let mut shards: Vec<&String> = index
                    .weight_map
                    .iter()
                    .filter(|(key, _)| wanted.contains(key.as_str()))
                    .map(|(_, shard)| shard)
                    .collect();
                shards.sort_unstable();
                shards.dedup();

                for shard in shards {
                    let path = validate_shard_path(&self.dir, shard)?;
                    let filtered = read_file(&path, self.format, |key| {
                        wanted.contains(key) && index.shard_of(key) == Some(shard.as_str())
                    })?;
                    if self.format == FileFormat::Safetensors {
                        eval_loaded_safetensors(filtered.values())?;
                    }
                    on_shard(filtered)?;
                }
                Ok(())
            }
        }
    }

    /// Read the tensors `keep` accepts. A sharded checkpoint opens only the
    /// shards that hold one.
    pub(crate) fn read(
        &self,
        keep: impl FnMut(&str) -> bool,
    ) -> Result<HashMap<String, Array>, LoadError> {
        let mut tensors = HashMap::new();
        self.for_each_shard(keep, |shard| {
            tensors.extend(shard);
            Ok(())
        })?;
        Ok(tensors)
    }
}

fn read_safetensors_header(path: &Path, out: &mut CheckpointMetadata) -> Result<(), LoadError> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(LoadError::Io)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(LoadError::Io)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > 256 * 1024 * 1024 {
        return Err(LoadError::SafeTensors(format!(
            "{}: safetensors header exceeds 256 MiB ({header_len} bytes)",
            path.display()
        )));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes).map_err(LoadError::Io)?;
    let value: serde_json::Value = serde_json::from_slice(&header_bytes).map_err(|e| {
        LoadError::SafeTensors(format!("{}: invalid header JSON: {e}", path.display()))
    })?;
    let Some(obj) = value.as_object() else {
        return Err(LoadError::SafeTensors(format!(
            "{}: safetensors header is not a JSON object",
            path.display()
        )));
    };
    for (name, info) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().unwrap_or("").to_string();
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .map(|dims| {
                dims.iter()
                    .filter_map(|d| d.as_u64().map(|v| v as usize))
                    .collect()
            })
            .unwrap_or_default();
        let nbytes = info["data_offsets"]
            .as_array()
            .and_then(|pair| {
                let start = pair.first()?.as_u64()?;
                let end = pair.get(1)?.as_u64()?;
                Some(end.saturating_sub(start))
            })
            .unwrap_or(0);
        out.total_bytes = out.total_bytes.saturating_add(nbytes);
        out.tensors.insert(
            name.clone(),
            TensorHeaderMeta {
                dtype,
                shape,
                nbytes,
            },
        );
    }
    Ok(())
}

const SAFETENSORS_EVAL_MAX_BYTES: usize = 256 * 1024 * 1024;
const SAFETENSORS_EVAL_MAX_ARRAYS: usize = 64;

fn eval_loaded_safetensors<'a>(
    arrays: impl IntoIterator<Item = &'a Array>,
) -> Result<(), LoadError> {
    let mut batch: Vec<&'a Array> = Vec::with_capacity(SAFETENSORS_EVAL_MAX_ARRAYS);
    let mut batch_bytes = 0usize;
    for arr in arrays {
        let arr_bytes = arr.nbytes();
        if !batch.is_empty()
            && (batch.len() >= SAFETENSORS_EVAL_MAX_ARRAYS
                || batch_bytes.saturating_add(arr_bytes) > SAFETENSORS_EVAL_MAX_BYTES)
        {
            pmetal_runtime::compat::transforms::eval(batch.iter().copied())
                .map_err(|e| LoadError::Mlx(e.to_string()))?;
            batch.clear();
            batch_bytes = 0;
        }
        batch.push(arr);
        batch_bytes = batch_bytes.saturating_add(arr_bytes);
    }
    if !batch.is_empty() {
        pmetal_runtime::compat::transforms::eval(batch.iter().copied())
            .map_err(|e| LoadError::Mlx(e.to_string()))?;
    }
    Ok(())
}

fn read_file(
    path: &Path,
    format: FileFormat,
    mut keep: impl FnMut(&str) -> bool,
) -> Result<HashMap<String, Array>, LoadError> {
    match format {
        FileFormat::Safetensors => pmetal_runtime::inline_array::try_load_safetensors_filtered(
            path.to_str()
                .ok_or_else(|| LoadError::SafeTensors(format!("Non-UTF8 path: {path:?}")))?,
            keep,
        )
        .map(|pairs| pairs.into_iter().collect())
        .map_err(|e| LoadError::SafeTensors(e.to_string())),
        FileFormat::PyTorch => Ok(read_torch(path)?
            .into_iter()
            .filter(|(k, _)| keep(k))
            .collect()),
    }
}

/// Read one safetensors file into a name → array map, as stored (no
/// dequantization or renaming).
pub fn load_safetensors_file(
    path: impl AsRef<std::path::Path>,
) -> Result<HashMap<String, Array>, LoadError> {
    load_shard(path.as_ref())
}

/// Load a safetensors shard file into a `HashMap<String, Array>`.
fn load_shard(path: &Path) -> Result<HashMap<String, Array>, LoadError> {
    let path_str = path.to_str().ok_or_else(|| {
        LoadError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Non-UTF8 path: {path:?}"),
        ))
    })?;
    pmetal_runtime::inline_array::try_load_safetensors_shard(path_str)
        .map(|pairs| pairs.into_iter().collect())
        .map_err(|e| LoadError::SafeTensors(e.to_string()))
}

fn open_torch(path: &Path) -> Result<TorchArchive, LoadError> {
    TorchArchive::open(path).map_err(torch_error)
}

fn torch_error(e: pmetal_core::PMetalError) -> LoadError {
    LoadError::SafeTensors(format!("PyTorch checkpoint: {e}"))
}

/// Read every tensor of a PyTorch checkpoint file.
///
/// `pmetal_core::torch` maps the file and runs the pickle through a restricted
/// interpreter that refuses anything outside a short allow-list, so opening an
/// untrusted file executes nothing. The tensors keep their stored dtype.
fn read_torch(path: &Path) -> Result<HashMap<String, Array>, LoadError> {
    let archive = open_torch(path)?;
    archive
        .tensors(None)
        .map_err(torch_error)?
        .into_iter()
        .map(|tensor| {
            let array = torch_tensor_to_array(&tensor, path)?;
            Ok((tensor.name, array))
        })
        .collect()
}

/// A torch tensor's bytes as an array of the same dtype and shape.
fn torch_tensor_to_array(tensor: &TorchTensor<'_>, path: &Path) -> Result<Array, LoadError> {
    let unsupported = || {
        LoadError::SafeTensors(format!(
            "{}: tensor {} has dtype {:?}, which pmetal does not load",
            path.display(),
            tensor.name,
            tensor.dtype
        ))
    };
    let shape = tensor
        .shape
        .iter()
        .map(|&d| i32::try_from(d))
        .collect::<Result<Vec<i32>, _>>()
        .map_err(|_| {
            LoadError::SafeTensors(format!(
                "{}: tensor {} has a dimension beyond i32",
                path.display(),
                tensor.name
            ))
        })?;
    let data = tensor.data;
    let u16s = || -> Vec<u16> {
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    };
    Ok(match tensor.dtype {
        TorchDtype::F32 => {
            let values: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            Array::from_f32_slice(&values, &shape)
        }
        TorchDtype::F64 => {
            let values: Vec<f32> = data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b) as f32)
                .collect();
            Array::from_f32_slice(&values, &shape)
        }
        TorchDtype::F16 => Array::from_u16_bits_slice(&u16s(), &shape, pmetal_runtime::dtype::F16),
        TorchDtype::Bf16 => {
            Array::from_u16_bits_slice(&u16s(), &shape, pmetal_runtime::dtype::BF16)
        }
        // MLX holds an FP8 payload in a uint8 array, as the safetensors reader does.
        TorchDtype::F8E4M3 | TorchDtype::U8 => Array::from_u8_slice(data, &shape),
        TorchDtype::I32 => {
            let values: Vec<i32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            Array::from_i32_slice_shaped(&values, &shape)
        }
        TorchDtype::I64 => {
            let values = data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .map(|v| i32::try_from(v).map_err(|_| unsupported()))
                .collect::<Result<Vec<i32>, _>>()?;
            Array::from_i32_slice_shaped(&values, &shape)
        }
        // F8E5M2, I16, I8 and Bool, and any dtype the reader learns later:
        // the error names the dtype.
        _ => return Err(unsupported()),
    })
}

/// Validate that a shard path does not escape the model directory (path traversal protection).
///
/// HuggingFace cache uses symlinks: snapshot files point to `../../blobs/`.
/// We validate that the canonical shard path stays within the repository's
/// cache folder or the cache-wide blob store (see
/// [`pmetal_core::paths::CacheLocation::stores`]), not just the snapshot directory.
pub(crate) fn validate_shard_path(
    model_dir: &Path,
    shard_file: &str,
) -> Result<PathBuf, LoadError> {
    // Reject path traversal in the shard filename itself
    if shard_file.contains("..") || shard_file.starts_with('/') {
        return Err(LoadError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("Shard filename contains path traversal: {shard_file}"),
        )));
    }
    let shard_path = model_dir.join(shard_file);
    let canonical_dir = model_dir.canonicalize().map_err(LoadError::Io)?;
    let canonical_shard = shard_path.canonicalize().map_err(|e| {
        LoadError::Io(std::io::Error::new(
            e.kind(),
            format!(
                "Shard file not found: {} (in {})",
                shard_file,
                model_dir.display()
            ),
        ))
    })?;
    // Return the original path, not the canonical one, so the file extension
    // is kept.
    if canonical_shard.starts_with(&canonical_dir) {
        return Ok(shard_path);
    }
    if pmetal_core::paths::locate_in_cache(&canonical_dir)
        .is_some_and(|cache| cache.stores(&canonical_shard))
    {
        return Ok(shard_path);
    }
    Err(LoadError::Io(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!("Shard path escapes model directory: {shard_path:?}"),
    )))
}
