//! EXLR8 v2/v4 Trellis Quantization SafeTensors reader, fail-closed integrity
//! validation, and [`Exlr8Linear`] inference wrapper.
//!
//! ## SafeTensors Schema
//!
//! An EXLR8 SafeTensors checkpoint carries strict `__metadata__` entries:
//! - `"exlr8.format"`: must be `"exlr8"`
//! - `"exlr8.version"`: `"2"` / `"v2"` (2-bit trellis) or `"4"` / `"v4"` (4-bit trellis)
//! - `"exlr8.manifest"`: JSON map of `layer_name -> Exlr8LayerMeta` declaring
//!   `version`, `out_features`, `in_features`, `group_size`, `has_bias`, and a
//!   64-character lowercase hex SHA-256 checksum over metadata + raw tensor bytes.
//!
//! Each layer stores:
//! - `"{layer}.packed"` (`U32`, `[out_features, words_per_row]`)
//! - `"{layer}.scales"` (`F32` / `F16` / `BF16`, `[out_features, in_features / group_size]`)
//! - `"{layer}.codebook"` (`F32` / `F16` / `BF16`, `[64]` for v2 or `[256]` for v4)
//! - Optional `"{layer}.bias"` (`F32` / `F16` / `BF16`, `[out_features]`)
//!
//! Every load path is **fail-closed**: bad format tags, unsupported versions,
//! missing tensors, mismatched dtypes/shapes, non-finite payloads, or corrupted
//! checksums fail immediately before any GPU kernel executes.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, Exception};
use pmetal_runtime::exlr8_kernel::{
    EXLR8_TILE_SIZE, Exlr8Version, default_codebook, exlr8_dequant, exlr8_gemv, exlr8_matmul,
    exlr8_payload_sha256, exlr8_quantize_cpu,
};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::{SafeTensors, serialize};
use serde::{Deserialize, Serialize};

/// SafeTensors `__metadata__` key identifying the EXLR8 container format.
pub const EXLR8_META_FORMAT_KEY: &str = "exlr8.format";
/// Required value of [`EXLR8_META_FORMAT_KEY`].
pub const EXLR8_META_FORMAT_VALUE: &str = "exlr8";
/// SafeTensors `__metadata__` key identifying the EXLR8 trellis version (`"2"` or `"4"`).
pub const EXLR8_META_VERSION_KEY: &str = "exlr8.version";
/// SafeTensors `__metadata__` key holding the JSON layer manifest.
pub const EXLR8_META_MANIFEST_KEY: &str = "exlr8.manifest";

/// Typed fail-closed errors raised when validating or executing EXLR8 checkpoints.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Exlr8Error {
    #[error("EXLR8 I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("EXLR8 SafeTensors error: {0}")]
    SafeTensors(String),
    #[error("EXLR8 invalid header: {0}")]
    InvalidHeader(String),
    #[error("EXLR8 unsupported version: {0}")]
    UnsupportedVersion(String),
    #[error("EXLR8 missing tensor: {0}")]
    MissingTensor(String),
    #[error("EXLR8 invalid dtype for {tensor}: expected {expected}, got {actual}")]
    InvalidDtype {
        tensor: String,
        expected: &'static str,
        actual: String,
    },
    #[error("EXLR8 invalid shape for {tensor}: expected {expected:?}, got {actual:?}")]
    InvalidShape {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("EXLR8 tensor {tensor} contains non-finite (NaN/Inf) values")]
    NonFinitePayload { tensor: String },
    #[error("EXLR8 checksum mismatch for layer {layer}: expected {expected}, actual {actual}")]
    ChecksumMismatch {
        layer: String,
        expected: String,
        actual: String,
    },
    #[error("EXLR8 runtime error: {0}")]
    Runtime(String),
}

impl From<Exlr8Error> for Exception {
    fn from(err: Exlr8Error) -> Self {
        Exception::custom(err.to_string())
    }
}

/// Per-layer manifest entry stored in SafeTensors `__metadata__["exlr8.manifest"]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exlr8LayerMeta {
    /// Wire version (`2` for v2, `4` for v4).
    pub version: u8,
    /// Output projection width (rows of weight matrix).
    pub out_features: usize,
    /// Input projection width (columns of weight matrix).
    pub in_features: usize,
    /// Scale group size along `in_features` (must be a positive multiple of 16).
    pub group_size: usize,
    /// Whether an additive `{layer}.bias` tensor is present.
    #[serde(default)]
    pub has_bias: bool,
    /// 64-character lowercase hex SHA-256 digest computed by [`exlr8_payload_sha256`].
    pub sha256: String,
}

impl Exlr8LayerMeta {
    /// Validate static header invariants for this layer before reading tensor payloads.
    pub fn validate(
        &self,
        layer_name: &str,
        expected_version: Exlr8Version,
    ) -> Result<(), Exlr8Error> {
        if layer_name.trim().is_empty() {
            return Err(Exlr8Error::InvalidHeader(
                "EXLR8 manifest contains an empty layer name".to_string(),
            ));
        }
        let ver = Exlr8Version::from_u8(self.version)
            .map_err(|e| Exlr8Error::UnsupportedVersion(e.to_string()))?;
        if ver != expected_version {
            return Err(Exlr8Error::UnsupportedVersion(format!(
                "layer {layer_name:?} declares version {} but header declares version {}",
                ver.as_u8(),
                expected_version.as_u8()
            )));
        }
        if self.group_size == 0 || !self.group_size.is_multiple_of(EXLR8_TILE_SIZE) {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{layer_name}.scales"),
                expected: vec![self.out_features, EXLR8_TILE_SIZE],
                actual: vec![self.out_features, self.group_size],
            });
        }
        if self.out_features == 0
            || self.in_features == 0
            || !self.in_features.is_multiple_of(self.group_size)
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{layer_name}.packed"),
                expected: vec![self.out_features.max(1), self.group_size],
                actual: vec![self.out_features, self.in_features],
            });
        }
        validate_hex_sha256(layer_name, &self.sha256)?;
        Ok(())
    }
}

fn validate_hex_sha256(layer_name: &str, digest: &str) -> Result<(), Exlr8Error> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(Exlr8Error::InvalidHeader(format!(
            "layer {layer_name:?} has malformed sha256 digest {digest:?} (expected 64 lowercase hex chars)"
        )));
    }
    Ok(())
}

/// Validated EXLR8 SafeTensors header parsed from `__metadata__`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exlr8Header {
    /// Format identifier (`"exlr8"`).
    pub format: String,
    /// Format version (`V2` or `V4`).
    pub version: Exlr8Version,
    /// Declared quantized layers keyed by canonical layer path.
    pub layers: BTreeMap<String, Exlr8LayerMeta>,
}

impl Exlr8Header {
    /// Parse and validate an EXLR8 header from raw SafeTensors bytes without
    /// loading tensor payloads.
    pub fn read_from_bytes(bytes: &[u8]) -> Result<Self, Exlr8Error> {
        let (_header_len, meta) = SafeTensors::read_metadata(bytes)
            .map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;
        let user_meta = meta.metadata().as_ref().ok_or_else(|| {
            Exlr8Error::InvalidHeader("SafeTensors file is missing __metadata__ header".to_string())
        })?;

        let format = user_meta
            .get(EXLR8_META_FORMAT_KEY)
            .ok_or_else(|| {
                Exlr8Error::InvalidHeader(format!("missing metadata key {EXLR8_META_FORMAT_KEY:?}"))
            })?
            .clone();
        if format != EXLR8_META_FORMAT_VALUE {
            return Err(Exlr8Error::InvalidHeader(format!(
                "unexpected {EXLR8_META_FORMAT_KEY:?} value {format:?} (expected {EXLR8_META_FORMAT_VALUE:?})"
            )));
        }

        let version_raw = user_meta.get(EXLR8_META_VERSION_KEY).ok_or_else(|| {
            Exlr8Error::InvalidHeader(format!("missing metadata key {EXLR8_META_VERSION_KEY:?}"))
        })?;
        let version = Exlr8Version::parse_tag(version_raw)
            .map_err(|e| Exlr8Error::UnsupportedVersion(e.to_string()))?;

        let manifest_raw = user_meta.get(EXLR8_META_MANIFEST_KEY).ok_or_else(|| {
            Exlr8Error::InvalidHeader(format!("missing metadata key {EXLR8_META_MANIFEST_KEY:?}"))
        })?;
        let layers: BTreeMap<String, Exlr8LayerMeta> =
            serde_json::from_str(manifest_raw).map_err(|e| {
                Exlr8Error::InvalidHeader(format!(
                    "malformed {EXLR8_META_MANIFEST_KEY:?} JSON: {e}"
                ))
            })?;
        if layers.is_empty() {
            return Err(Exlr8Error::InvalidHeader(
                "EXLR8 manifest declares zero layers".to_string(),
            ));
        }
        for (name, layer_meta) in &layers {
            layer_meta.validate(name, version)?;
        }

        Ok(Self {
            format,
            version,
            layers,
        })
    }

    /// Parse and validate an EXLR8 header from a SafeTensors file on disk.
    pub fn read_from_file(path: impl AsRef<Path>) -> Result<Self, Exlr8Error> {
        let bytes = std::fs::read(path)?;
        Self::read_from_bytes(&bytes)
    }
}

fn check_float_tensor_view(
    tensor_name: &str,
    view: &TensorView<'_>,
    expected_shape: &[usize],
) -> Result<(), Exlr8Error> {
    if !matches!(view.dtype(), StDtype::F32 | StDtype::F16 | StDtype::BF16) {
        return Err(Exlr8Error::InvalidDtype {
            tensor: tensor_name.to_string(),
            expected: "F32 | F16 | BF16",
            actual: format!("{:?}", view.dtype()),
        });
    }
    if view.shape() != expected_shape {
        return Err(Exlr8Error::InvalidShape {
            tensor: tensor_name.to_string(),
            expected: expected_shape.to_vec(),
            actual: view.shape().to_vec(),
        });
    }
    let data = view.data();
    match view.dtype() {
        StDtype::F32 => {
            if !data.len().is_multiple_of(4) {
                return Err(Exlr8Error::SafeTensors(format!(
                    "tensor {tensor_name} byte length {} not divisible by 4",
                    data.len()
                )));
            }
            for &chunk in data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: tensor_name.to_string(),
                    });
                }
            }
        }
        StDtype::F16 => {
            if !data.len().is_multiple_of(2) {
                return Err(Exlr8Error::SafeTensors(format!(
                    "tensor {tensor_name} byte length {} not divisible by 2",
                    data.len()
                )));
            }
            for &chunk in data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if (bits & 0x7C00) == 0x7C00 {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: tensor_name.to_string(),
                    });
                }
            }
        }
        StDtype::BF16 => {
            if !data.len().is_multiple_of(2) {
                return Err(Exlr8Error::SafeTensors(format!(
                    "tensor {tensor_name} byte length {} not divisible by 2",
                    data.len()
                )));
            }
            for &chunk in data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if (bits & 0x7F80) == 0x7F80 {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: tensor_name.to_string(),
                    });
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn tensor_view_to_array(tensor_name: &str, view: &TensorView<'_>) -> Result<Array, Exlr8Error> {
    let shape: Vec<i32> = view
        .shape()
        .iter()
        .map(|&d| {
            i32::try_from(d).map_err(|_| {
                Exlr8Error::InvalidHeader(format!("tensor {tensor_name} dim {d} exceeds i32::MAX"))
            })
        })
        .collect::<Result<_, _>>()?;
    let data = view.data();
    match view.dtype() {
        StDtype::U32 => {
            let vals: Vec<u32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            Ok(Array::from_u32_slice(&vals, &shape))
        }
        StDtype::F32 => {
            let vals: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            Ok(Array::from_f32_slice(&vals, &shape))
        }
        StDtype::F16 => {
            let bits: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(Array::from_u16_bits_slice(
                &bits,
                &shape,
                Dtype::Float16.as_i32(),
            ))
        }
        StDtype::BF16 => {
            let bits: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(Array::from_u16_bits_slice(
                &bits,
                &shape,
                Dtype::Bfloat16.as_i32(),
            ))
        }
        other => Err(Exlr8Error::InvalidDtype {
            tensor: tensor_name.to_string(),
            expected: "U32 | F32 | F16 | BF16",
            actual: format!("{other:?}"),
        }),
    }
}

/// Validated EXLR8 v2/v4 SafeTensors checkpoint reader.
///
/// Construction validates the EXLR8 header, version, all tensor dtypes/shapes,
/// finiteness, and per-layer SHA-256 digests fail-closed before any layer can
/// be materialized onto Metal.
#[derive(Debug, Clone)]
pub struct Exlr8Checkpoint {
    header: Exlr8Header,
    bytes: Vec<u8>,
}

impl Exlr8Checkpoint {
    /// Open and fully validate an EXLR8 SafeTensors checkpoint from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Exlr8Error> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(bytes)
    }

    /// Parse and fully validate an EXLR8 SafeTensors checkpoint from bytes.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Exlr8Error> {
        let header = Exlr8Header::read_from_bytes(&bytes)?;
        let st =
            SafeTensors::deserialize(&bytes).map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;

        for (layer_name, meta) in &header.layers {
            let packed_key = format!("{layer_name}.packed");
            let scales_key = format!("{layer_name}.scales");
            let cb_key = format!("{layer_name}.codebook");
            let bias_key = format!("{layer_name}.bias");

            let packed_view = st
                .tensor(&packed_key)
                .map_err(|_| Exlr8Error::MissingTensor(packed_key.clone()))?;
            let scales_view = st
                .tensor(&scales_key)
                .map_err(|_| Exlr8Error::MissingTensor(scales_key.clone()))?;
            let cb_view = st
                .tensor(&cb_key)
                .map_err(|_| Exlr8Error::MissingTensor(cb_key.clone()))?;
            let bias_view = if meta.has_bias {
                Some(
                    st.tensor(&bias_key)
                        .map_err(|_| Exlr8Error::MissingTensor(bias_key.clone()))?,
                )
            } else {
                None
            };

            let expected_words = header
                .version
                .expected_words_per_row(meta.in_features)
                .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
            if packed_view.dtype() != StDtype::U32 {
                return Err(Exlr8Error::InvalidDtype {
                    tensor: packed_key,
                    expected: "U32",
                    actual: format!("{:?}", packed_view.dtype()),
                });
            }
            if packed_view.shape() != [meta.out_features, expected_words] {
                return Err(Exlr8Error::InvalidShape {
                    tensor: packed_key,
                    expected: vec![meta.out_features, expected_words],
                    actual: packed_view.shape().to_vec(),
                });
            }

            let expected_groups = meta.in_features / meta.group_size;
            check_float_tensor_view(
                &scales_key,
                &scales_view,
                &[meta.out_features, expected_groups],
            )?;
            check_float_tensor_view(&cb_key, &cb_view, &[header.version.codebook_len()])?;
            if let Some(ref bv) = bias_view {
                check_float_tensor_view(&bias_key, bv, &[meta.out_features])?;
            }

            let actual_sha = exlr8_payload_sha256(
                header.version,
                meta.out_features,
                meta.in_features,
                meta.group_size,
                packed_view.data(),
                scales_view.data(),
                cb_view.data(),
                bias_view.as_ref().map(TensorView::data),
            );
            if actual_sha != meta.sha256 {
                return Err(Exlr8Error::ChecksumMismatch {
                    layer: layer_name.clone(),
                    expected: meta.sha256.clone(),
                    actual: actual_sha,
                });
            }
        }

        Ok(Self { header, bytes })
    }

    /// Validated EXLR8 checkpoint header.
    pub fn header(&self) -> &Exlr8Header {
        &self.header
    }

    /// Iterate over every validated layer name in the checkpoint.
    pub fn layer_names(&self) -> impl Iterator<Item = &str> {
        self.header.layers.keys().map(String::as_str)
    }

    /// Materialize a validated [`Exlr8Linear`] layer onto the compute device.
    pub fn load_linear(
        &self,
        layer_name: &str,
        compute_dtype: Dtype,
    ) -> Result<Exlr8Linear, Exlr8Error> {
        let meta = self.header.layers.get(layer_name).ok_or_else(|| {
            Exlr8Error::MissingTensor(format!("layer {layer_name:?} not found in EXLR8 manifest"))
        })?;
        let st = SafeTensors::deserialize(&self.bytes)
            .map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;

        let packed_key = format!("{layer_name}.packed");
        let scales_key = format!("{layer_name}.scales");
        let cb_key = format!("{layer_name}.codebook");
        let bias_key = format!("{layer_name}.bias");

        let packed = tensor_view_to_array(
            &packed_key,
            &st.tensor(&packed_key)
                .map_err(|_| Exlr8Error::MissingTensor(packed_key.clone()))?,
        )?;
        let scales = tensor_view_to_array(
            &scales_key,
            &st.tensor(&scales_key)
                .map_err(|_| Exlr8Error::MissingTensor(scales_key.clone()))?,
        )?;
        let codebook = tensor_view_to_array(
            &cb_key,
            &st.tensor(&cb_key)
                .map_err(|_| Exlr8Error::MissingTensor(cb_key.clone()))?,
        )?;
        let bias = if meta.has_bias {
            Some(tensor_view_to_array(
                &bias_key,
                &st.tensor(&bias_key)
                    .map_err(|_| Exlr8Error::MissingTensor(bias_key.clone()))?,
            )?)
        } else {
            None
        };

        Exlr8Linear::new(
            self.header.version,
            meta.out_features,
            meta.in_features,
            meta.group_size,
            packed,
            scales,
            codebook,
            bias,
            compute_dtype,
        )
    }
}

/// Host payload for serializing one EXLR8 layer into SafeTensors.
#[derive(Debug, Clone)]
pub struct Exlr8LayerPayload {
    pub name: String,
    pub version: Exlr8Version,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub packed: Vec<u32>,
    pub scales: Vec<f32>,
    pub codebook: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl Exlr8LayerPayload {
    /// Quantize a dense FP32 `[out_features, in_features]` matrix into an
    /// EXLR8 v2 or v4 layer payload ready for SafeTensors serialization.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dense_f32(
        name: impl Into<String>,
        version: Exlr8Version,
        weights: &[f32],
        out_features: usize,
        in_features: usize,
        group_size: usize,
        codebook: Option<Vec<f32>>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, Exlr8Error> {
        let name = name.into();
        let cb = codebook.unwrap_or_else(|| default_codebook(version));
        let (packed, scales) =
            exlr8_quantize_cpu(version, weights, out_features, in_features, group_size, &cb)
                .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        if let Some(ref b) = bias {
            if b.len() != out_features {
                return Err(Exlr8Error::InvalidShape {
                    tensor: format!("{name}.bias"),
                    expected: vec![out_features],
                    actual: vec![b.len()],
                });
            }
            if b.iter().any(|v| !v.is_finite()) {
                return Err(Exlr8Error::NonFinitePayload {
                    tensor: format!("{name}.bias"),
                });
            }
        }
        Ok(Self {
            name,
            version,
            out_features,
            in_features,
            group_size,
            packed,
            scales,
            codebook: cb,
            bias,
        })
    }
}

/// Serialize one or more EXLR8 v2/v4 layers into a self-validating SafeTensors
/// byte buffer with per-layer SHA-256 checksums in `__metadata__`.
pub fn serialize_exlr8_safetensors(
    version: Exlr8Version,
    layers: &[Exlr8LayerPayload],
) -> Result<Vec<u8>, Exlr8Error> {
    if layers.is_empty() {
        return Err(Exlr8Error::InvalidHeader(
            "cannot serialize an EXLR8 SafeTensors file with zero layers".to_string(),
        ));
    }

    struct OwnedTensor {
        name: String,
        dtype: StDtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let mut manifest = BTreeMap::<String, Exlr8LayerMeta>::new();
    let mut owned = Vec::<OwnedTensor>::with_capacity(layers.len() * 4);

    for layer in layers {
        if layer.version != version {
            return Err(Exlr8Error::UnsupportedVersion(format!(
                "layer {:?} has version {} but file version is {}",
                layer.name,
                layer.version.as_u8(),
                version.as_u8()
            )));
        }
        let words_per_row = version
            .expected_words_per_row(layer.in_features)
            .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        if layer.group_size == 0
            || !layer.group_size.is_multiple_of(EXLR8_TILE_SIZE)
            || !layer.in_features.is_multiple_of(layer.group_size)
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.scales", layer.name),
                expected: vec![layer.out_features, EXLR8_TILE_SIZE],
                actual: vec![layer.out_features, layer.group_size],
            });
        }
        let groups_per_row = layer.in_features / layer.group_size;
        if layer.packed.len() != layer.out_features * words_per_row {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.packed", layer.name),
                expected: vec![layer.out_features, words_per_row],
                actual: vec![layer.packed.len()],
            });
        }
        if layer.scales.len() != layer.out_features * groups_per_row {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.scales", layer.name),
                expected: vec![layer.out_features, groups_per_row],
                actual: vec![layer.scales.len()],
            });
        }
        if layer.codebook.len() != version.codebook_len() {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.codebook", layer.name),
                expected: vec![version.codebook_len()],
                actual: vec![layer.codebook.len()],
            });
        }
        if layer.scales.iter().any(|v| !v.is_finite()) {
            return Err(Exlr8Error::NonFinitePayload {
                tensor: format!("{}.scales", layer.name),
            });
        }
        if layer.codebook.iter().any(|v| !v.is_finite()) {
            return Err(Exlr8Error::NonFinitePayload {
                tensor: format!("{}.codebook", layer.name),
            });
        }

        let packed_bytes: Vec<u8> = layer.packed.iter().flat_map(|w| w.to_le_bytes()).collect();
        let scales_bytes: Vec<u8> = layer.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let cb_bytes: Vec<u8> = layer
            .codebook
            .iter()
            .flat_map(|c| c.to_le_bytes())
            .collect();
        let bias_bytes = match layer.bias.as_ref() {
            Some(b) => {
                if b.len() != layer.out_features {
                    return Err(Exlr8Error::InvalidShape {
                        tensor: format!("{}.bias", layer.name),
                        expected: vec![layer.out_features],
                        actual: vec![b.len()],
                    });
                }
                if b.iter().any(|v| !v.is_finite()) {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: format!("{}.bias", layer.name),
                    });
                }
                Some(b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
            }
            None => None,
        };

        let sha256 = exlr8_payload_sha256(
            version,
            layer.out_features,
            layer.in_features,
            layer.group_size,
            &packed_bytes,
            &scales_bytes,
            &cb_bytes,
            bias_bytes.as_deref(),
        );
        manifest.insert(
            layer.name.clone(),
            Exlr8LayerMeta {
                version: version.as_u8(),
                out_features: layer.out_features,
                in_features: layer.in_features,
                group_size: layer.group_size,
                has_bias: bias_bytes.is_some(),
                sha256,
            },
        );

        owned.push(OwnedTensor {
            name: format!("{}.packed", layer.name),
            dtype: StDtype::U32,
            shape: vec![layer.out_features, words_per_row],
            bytes: packed_bytes,
        });
        owned.push(OwnedTensor {
            name: format!("{}.scales", layer.name),
            dtype: StDtype::F32,
            shape: vec![layer.out_features, groups_per_row],
            bytes: scales_bytes,
        });
        owned.push(OwnedTensor {
            name: format!("{}.codebook", layer.name),
            dtype: StDtype::F32,
            shape: vec![version.codebook_len()],
            bytes: cb_bytes,
        });
        if let Some(bb) = bias_bytes {
            owned.push(OwnedTensor {
                name: format!("{}.bias", layer.name),
                dtype: StDtype::F32,
                shape: vec![layer.out_features],
                bytes: bb,
            });
        }
    }

    let manifest_json = serde_json::to_string(&manifest)
        .map_err(|e| Exlr8Error::InvalidHeader(format!("failed to serialize manifest: {e}")))?;
    let mut metadata = HashMap::new();
    metadata.insert(
        EXLR8_META_FORMAT_KEY.to_string(),
        EXLR8_META_FORMAT_VALUE.to_string(),
    );
    metadata.insert(
        EXLR8_META_VERSION_KEY.to_string(),
        version.as_u8().to_string(),
    );
    metadata.insert(EXLR8_META_MANIFEST_KEY.to_string(), manifest_json);

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|t| {
            let tv = TensorView::new(t.dtype, t.shape.clone(), &t.bytes)
                .map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;
            Ok((t.name.as_str(), tv))
        })
        .collect::<Result<_, Exlr8Error>>()?;

    serialize(views, Some(metadata)).map_err(|e| Exlr8Error::SafeTensors(e.to_string()))
}

/// Write an EXLR8 v2/v4 SafeTensors file to `path`.
pub fn write_exlr8_safetensors(
    path: impl AsRef<Path>,
    version: Exlr8Version,
    layers: &[Exlr8LayerPayload],
) -> Result<(), Exlr8Error> {
    let bytes = serialize_exlr8_safetensors(version, layers)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Linear projection backed by EXLR8 v2/v4 trellis-quantized weights executing
/// via `pmetal_runtime::exlr8_kernel`'s fused Metal kernels.
#[derive(Debug, Clone)]
pub struct Exlr8Linear {
    pub version: Exlr8Version,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub packed: Array,
    pub scales: Array,
    pub codebook: Array,
    pub bias: Option<Array>,
    pub compute_dtype: Dtype,
}

impl Exlr8Linear {
    /// Construct and validate an [`Exlr8Linear`] layer from device arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        version: Exlr8Version,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        packed: Array,
        scales: Array,
        codebook: Array,
        bias: Option<Array>,
        compute_dtype: Dtype,
    ) -> Result<Self, Exlr8Error> {
        if !matches!(
            compute_dtype,
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        ) {
            return Err(Exlr8Error::InvalidDtype {
                tensor: "compute_dtype".to_string(),
                expected: "Float32 | Float16 | Bfloat16",
                actual: format!("{compute_dtype:?}"),
            });
        }
        if group_size == 0
            || !group_size.is_multiple_of(EXLR8_TILE_SIZE)
            || out_features == 0
            || in_features == 0
            || !in_features.is_multiple_of(group_size)
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: "exlr8_linear".to_string(),
                expected: vec![out_features.max(1), group_size.max(EXLR8_TILE_SIZE)],
                actual: vec![out_features, in_features],
            });
        }
        let words_per_row = version
            .expected_words_per_row(in_features)
            .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        let groups_per_row = in_features / group_size;

        if packed.dtype() != Dtype::Uint32 {
            return Err(Exlr8Error::InvalidDtype {
                tensor: "packed".to_string(),
                expected: "Uint32",
                actual: format!("{:?}", packed.dtype()),
            });
        }
        if packed.shape() != [out_features as i32, words_per_row as i32] {
            return Err(Exlr8Error::InvalidShape {
                tensor: "packed".to_string(),
                expected: vec![out_features, words_per_row],
                actual: packed.shape().iter().map(|&d| d.max(0) as usize).collect(),
            });
        }
        if scales.shape() != [out_features as i32, groups_per_row as i32] {
            return Err(Exlr8Error::InvalidShape {
                tensor: "scales".to_string(),
                expected: vec![out_features, groups_per_row],
                actual: scales.shape().iter().map(|&d| d.max(0) as usize).collect(),
            });
        }
        if codebook.shape() != [version.codebook_len() as i32] {
            return Err(Exlr8Error::InvalidShape {
                tensor: "codebook".to_string(),
                expected: vec![version.codebook_len()],
                actual: codebook
                    .shape()
                    .iter()
                    .map(|&d| d.max(0) as usize)
                    .collect(),
            });
        }
        if let Some(ref b) = bias
            && b.shape() != [out_features as i32]
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: "bias".to_string(),
                expected: vec![out_features],
                actual: b.shape().iter().map(|&d| d.max(0) as usize).collect(),
            });
        }

        Ok(Self {
            version,
            out_features,
            in_features,
            group_size,
            packed,
            scales,
            codebook,
            bias,
            compute_dtype,
        })
    }

    /// Quantize a dense FP32 weight matrix `[out_features, in_features]` into an
    /// executable [`Exlr8Linear`] layer.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dense_f32(
        version: Exlr8Version,
        weights: &[f32],
        out_features: usize,
        in_features: usize,
        group_size: usize,
        codebook: Option<&[f32]>,
        bias: Option<&[f32]>,
        compute_dtype: Dtype,
    ) -> Result<Self, Exlr8Error> {
        let cb_owned;
        let cb = match codebook {
            Some(c) => c,
            None => {
                cb_owned = default_codebook(version);
                &cb_owned
            }
        };
        let (packed_vec, scales_vec) =
            exlr8_quantize_cpu(version, weights, out_features, in_features, group_size, cb)
                .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        let words_per_row = version
            .expected_words_per_row(in_features)
            .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        let groups_per_row = in_features / group_size;

        let packed =
            Array::from_u32_slice(&packed_vec, &[out_features as i32, words_per_row as i32]);
        let scales =
            Array::from_f32_slice(&scales_vec, &[out_features as i32, groups_per_row as i32]);
        let cb_arr = Array::from_f32_slice(cb, &[cb.len() as i32]);
        let bias_arr = match bias {
            Some(b) => {
                if b.len() != out_features {
                    return Err(Exlr8Error::InvalidShape {
                        tensor: "bias".to_string(),
                        expected: vec![out_features],
                        actual: vec![b.len()],
                    });
                }
                if b.iter().any(|v| !v.is_finite()) {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: "bias".to_string(),
                    });
                }
                Some(Array::from_f32_slice(b, &[out_features as i32]))
            }
            None => None,
        };

        Self::new(
            version,
            out_features,
            in_features,
            group_size,
            packed,
            scales,
            cb_arr,
            bias_arr,
            compute_dtype,
        )
    }

    /// Materialize the dequantized `[out_features, in_features]` matrix on Metal.
    pub fn dequantize(&self) -> Result<Array, Exception> {
        exlr8_dequant(
            self.version,
            &self.packed,
            &self.scales,
            &self.codebook,
            self.group_size as i32,
            self.compute_dtype,
        )
        .map_err(|e| Exception::custom(e.to_string()))
    }

    /// Execute the linear projection (`x @ W^T + bias`), dispatching fused
    /// register-dequantizing GEMV for decode / small batches and fused dequant +
    /// matmul for large prefill batches.
    pub fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let mut out = exlr8_matmul(
            self.version,
            x,
            &self.packed,
            &self.scales,
            &self.codebook,
            self.group_size as i32,
            self.compute_dtype,
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        if let Some(ref b) = self.bias {
            let b_cast = if b.dtype() == self.compute_dtype {
                b.clone()
            } else {
                b.as_dtype(self.compute_dtype.as_i32())
            };
            out = out.add(&b_cast);
        }
        Ok(out)
    }

    /// Execute unconditionally through the fused register-dequantizing GEMV kernel.
    pub fn forward_gemv(&self, x: &Array) -> Result<Array, Exception> {
        let mut out = exlr8_gemv(
            self.version,
            x,
            &self.packed,
            &self.scales,
            &self.codebook,
            self.group_size as i32,
            self.compute_dtype,
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
        if let Some(ref b) = self.bias {
            let b_cast = if b.dtype() == self.compute_dtype {
                b.clone()
            } else {
                b.as_dtype(self.compute_dtype.as_i32())
            };
            out = out.add(&b_cast);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::exlr8_kernel::{exlr8_dequant_cpu_f64, exlr8_gemv_cpu_f64};

    fn test_signal(len: usize, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32) * 0.31 + offset).sin() * 0.75 + ((i % 7) as f32 - 3.0) * 0.08)
            .collect()
    }

    #[test]
    #[serial_test::serial]
    fn exlr8_v2_and_v4_safetensors_roundtrip_and_linear_forward_parity() {
        for version in [Exlr8Version::V2, Exlr8Version::V4] {
            let out_features = 16usize;
            let in_features = 64usize;
            let group_size = 32usize;
            let weights = test_signal(out_features * in_features, 0.2);
            let bias = test_signal(out_features, 1.1);

            let payload = Exlr8LayerPayload::from_dense_f32(
                "model.layers.0.self_attn.q_proj",
                version,
                &weights,
                out_features,
                in_features,
                group_size,
                None,
                Some(bias.clone()),
            )
            .expect("quantize layer payload");

            let dir = tempfile::tempdir().unwrap();
            let path = dir
                .path()
                .join(format!("exlr8_v{}.safetensors", version.as_u8()));
            write_exlr8_safetensors(&path, version, std::slice::from_ref(&payload))
                .expect("write safetensors");

            // Header-only read validates metadata without materializing weights.
            let header = Exlr8Header::read_from_file(&path).expect("read header");
            assert_eq!(header.version, version);
            assert_eq!(header.format, EXLR8_META_FORMAT_VALUE);
            assert!(
                header
                    .layers
                    .contains_key("model.layers.0.self_attn.q_proj")
            );

            // Full validated checkpoint load + Exlr8Linear execution.
            let ckpt = Exlr8Checkpoint::open(&path).expect("open validated checkpoint");
            let linear = ckpt
                .load_linear("model.layers.0.self_attn.q_proj", Dtype::Float32)
                .expect("load Exlr8Linear");

            let scales_f64: Vec<f64> = payload.scales.iter().map(|&v| f64::from(v)).collect();
            let cb_f64: Vec<f64> = payload.codebook.iter().map(|&v| f64::from(v)).collect();
            let expected_w = exlr8_dequant_cpu_f64(
                version,
                &payload.packed,
                &scales_f64,
                &cb_f64,
                out_features,
                in_features,
                group_size,
            )
            .unwrap();
            let mut got_w = linear.dequantize().expect("dequantize");
            let got_w_vals = got_w.to_f32_vec(out_features * in_features).unwrap();
            for (a, b) in got_w_vals.iter().zip(expected_w.iter()) {
                assert!((f64::from(*a) - *b).abs() < 1e-5);
            }

            // 3D batch `[2, 3, in_features]` forward parity including bias.
            let x_host = test_signal(2 * 3 * in_features, -0.4);
            let x_f64: Vec<f64> = x_host.iter().map(|&v| f64::from(v)).collect();
            let expected_y = exlr8_gemv_cpu_f64(
                version,
                &x_f64,
                6,
                &payload.packed,
                &scales_f64,
                &cb_f64,
                out_features,
                in_features,
                group_size,
            )
            .unwrap();
            let x_arr = Array::from_f32_slice(&x_host, &[2, 3, in_features as i32]);
            let mut y = linear.forward(&x_arr).expect("forward");
            assert_eq!(y.shape(), &[2, 3, out_features as i32]);
            let y_vals = y.to_f32_vec(6 * out_features).unwrap();
            for token in 0..6 {
                for row in 0..out_features {
                    let want = expected_y[token * out_features + row] + f64::from(bias[row]);
                    let got = f64::from(y_vals[token * out_features + row]);
                    assert!(
                        (got - want).abs() < 1e-4,
                        "v{} token={token} row={row}: got={got} want={want}",
                        version.as_u8()
                    );
                }
            }
        }
    }

    #[test]
    fn fail_closed_rejects_corrupt_header_version_shape_nan_and_checksum() {
        // 1) Corrupt non-safetensors bytes.
        assert!(matches!(
            Exlr8Checkpoint::from_bytes(b"not-a-safetensors-file".to_vec()),
            Err(Exlr8Error::SafeTensors(_))
        ));

        // Build a valid v4 baseline file for mutation testing.
        let weights = test_signal(8 * 32, 0.5);
        let payload = Exlr8LayerPayload::from_dense_f32(
            "proj",
            Exlr8Version::V4,
            &weights,
            8,
            32,
            16,
            None,
            None,
        )
        .unwrap();
        let valid_bytes =
            serialize_exlr8_safetensors(Exlr8Version::V4, std::slice::from_ref(&payload)).unwrap();

        // 2) Bit-flip in tensor payload MUST trip ChecksumMismatch!
        let mut tampered = valid_bytes.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x80;
        assert!(matches!(
            Exlr8Checkpoint::from_bytes(tampered),
            Err(Exlr8Error::ChecksumMismatch { .. })
        ));

        // 3) Unsupported version "3" in header MUST trip UnsupportedVersion.
        let bad_ver_meta = HashMap::from([
            (
                EXLR8_META_FORMAT_KEY.to_string(),
                EXLR8_META_FORMAT_VALUE.to_string(),
            ),
            (EXLR8_META_VERSION_KEY.to_string(), "3".to_string()),
            (EXLR8_META_MANIFEST_KEY.to_string(), "{}".to_string()),
        ]);
        let dummy = [0u8; 4];
        let tv = TensorView::new(StDtype::U32, vec![1], &dummy).unwrap();
        let bad_ver_bytes = serialize([("x", tv)], Some(bad_ver_meta)).unwrap();
        assert!(matches!(
            Exlr8Header::read_from_bytes(&bad_ver_bytes),
            Err(Exlr8Error::UnsupportedVersion(_))
        ));

        // 4) Wrong format tag MUST trip InvalidHeader.
        let bad_fmt_meta = HashMap::from([
            (EXLR8_META_FORMAT_KEY.to_string(), "gguf".to_string()),
            (EXLR8_META_VERSION_KEY.to_string(), "4".to_string()),
            (EXLR8_META_MANIFEST_KEY.to_string(), "{}".to_string()),
        ]);
        let tv2 = TensorView::new(StDtype::U32, vec![1], &dummy).unwrap();
        let bad_fmt_bytes = serialize([("x", tv2)], Some(bad_fmt_meta)).unwrap();
        assert!(matches!(
            Exlr8Header::read_from_bytes(&bad_fmt_bytes),
            Err(Exlr8Error::InvalidHeader(_))
        ));

        // 5) NaN payload even with a recomputed valid SHA-256 MUST trip NonFinitePayload.
        let packed_bytes: Vec<u8> = payload
            .packed
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let mut nan_scales = payload.scales.clone();
        nan_scales[0] = f32::NAN;
        let scales_bytes: Vec<u8> = nan_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let cb_bytes: Vec<u8> = payload
            .codebook
            .iter()
            .flat_map(|c| c.to_le_bytes())
            .collect();
        let sha = exlr8_payload_sha256(
            Exlr8Version::V4,
            8,
            32,
            16,
            &packed_bytes,
            &scales_bytes,
            &cb_bytes,
            None,
        );
        let manifest = BTreeMap::from([(
            "proj".to_string(),
            Exlr8LayerMeta {
                version: 4,
                out_features: 8,
                in_features: 32,
                group_size: 16,
                has_bias: false,
                sha256: sha,
            },
        )]);
        let nan_meta = HashMap::from([
            (
                EXLR8_META_FORMAT_KEY.to_string(),
                EXLR8_META_FORMAT_VALUE.to_string(),
            ),
            (EXLR8_META_VERSION_KEY.to_string(), "4".to_string()),
            (
                EXLR8_META_MANIFEST_KEY.to_string(),
                serde_json::to_string(&manifest).unwrap(),
            ),
        ]);
        let nan_bytes = serialize(
            [
                (
                    "proj.packed",
                    TensorView::new(StDtype::U32, vec![8, 4], &packed_bytes).unwrap(),
                ),
                (
                    "proj.scales",
                    TensorView::new(StDtype::F32, vec![8, 2], &scales_bytes).unwrap(),
                ),
                (
                    "proj.codebook",
                    TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
                ),
            ],
            Some(nan_meta.clone()),
        )
        .unwrap();
        assert!(matches!(
            Exlr8Checkpoint::from_bytes(nan_bytes),
            Err(Exlr8Error::NonFinitePayload { .. })
        ));

        // 6) Missing required tensor MUST trip MissingTensor.
        let missing_bytes = serialize(
            [
                (
                    "proj.packed",
                    TensorView::new(StDtype::U32, vec![8, 4], &packed_bytes).unwrap(),
                ),
                (
                    "proj.codebook",
                    TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
                ),
            ],
            Some(nan_meta.clone()),
        )
        .unwrap();
        assert!(matches!(
            Exlr8Checkpoint::from_bytes(missing_bytes),
            Err(Exlr8Error::MissingTensor(_))
        ));

        // 7) Wrong dtype for packed tensor (F32 instead of U32) MUST trip InvalidDtype.
        let clean_scales_bytes: Vec<u8> = payload
            .scales
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let bad_dtype_bytes = serialize(
            [
                (
                    "proj.packed",
                    TensorView::new(StDtype::F32, vec![8, 4], &packed_bytes).unwrap(),
                ),
                (
                    "proj.scales",
                    TensorView::new(StDtype::F32, vec![8, 2], &clean_scales_bytes).unwrap(),
                ),
                (
                    "proj.codebook",
                    TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
                ),
            ],
            Some(nan_meta.clone()),
        )
        .unwrap();
        assert!(matches!(
            Exlr8Checkpoint::from_bytes(bad_dtype_bytes),
            Err(Exlr8Error::InvalidDtype { .. })
        ));

        // 8) Wrong shape for scales tensor MUST trip InvalidShape.
        let bad_shape_bytes = serialize(
            [
                (
                    "proj.packed",
                    TensorView::new(StDtype::U32, vec![8, 4], &packed_bytes).unwrap(),
                ),
                (
                    "proj.scales",
                    TensorView::new(StDtype::F32, vec![4, 4], &clean_scales_bytes).unwrap(),
                ),
                (
                    "proj.codebook",
                    TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
                ),
            ],
            Some(nan_meta),
        )
        .unwrap();
        assert!(matches!(
            Exlr8Checkpoint::from_bytes(bad_shape_bytes),
            Err(Exlr8Error::InvalidShape { .. })
        ));

        // 9) Shape mismatch in Exlr8Linear::new MUST fail closed.
        assert!(matches!(
            Exlr8Linear::from_dense_f32(
                Exlr8Version::V2,
                &weights,
                8,
                32,
                12, // not multiple of 16
                None,
                None,
                Dtype::Float32,
            ),
            Err(Exlr8Error::Runtime(_))
        ));
    }
}
