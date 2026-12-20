use std::collections::BTreeMap;
use std::path::Path;

use pmetal_runtime::compat::Exception;
use pmetal_runtime::exlr8_kernel::{EXLR8_TILE_SIZE, Exlr8Version};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use super::{
    EXLR8_META_FORMAT_KEY, EXLR8_META_FORMAT_VALUE, EXLR8_META_MANIFEST_KEY, EXLR8_META_VERSION_KEY,
};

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
    /// 64-character lowercase hex SHA-256 digest computed by [`pmetal_runtime::exlr8_kernel::exlr8_payload_sha256`].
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
